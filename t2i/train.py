"""Train four-step students from a local Diffusers pipeline and text prompts."""

import argparse
import json
import os
import random
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, MixedPrecision, StateDictType
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, DistributedSampler

from .backbone import Backbone
from .config import DEFAULT, resolve
from .objectives import Distillation, apply_ida
from .processor import student_update_due


def load_prompts(path, limit):
    prompts = []
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            text = line.strip()
            if not text:
                continue
            if path.suffix.lower() in {".jsonl", ".json"}:
                item = json.loads(text)
                text = (item.get("prompt") or item.get("ori_prompt") or "").strip()
            if text:
                prompts.append(text)
            if len(prompts) == limit:
                break
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts


def batches(prompts, cfg, rank, world_size):
    sampler = DistributedSampler(
        prompts, num_replicas=world_size, rank=rank, seed=cfg.seed, shuffle=True
    )
    loader = DataLoader(prompts, batch_size=cfg.batch, sampler=sampler, drop_last=True)
    if not len(loader):
        raise ValueError("Too few prompts for one batch across all ranks")
    epoch = 0
    while True:
        sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def load_model(base, path, trainable, distributed):
    dtype = torch.float32 if trainable else base.dtype
    model = base.model_class().from_pretrained(
        path, subfolder="transformer", torch_dtype=dtype
    )
    model.requires_grad_(trainable).train(trainable)
    if trainable:
        model.enable_gradient_checkpointing()
        for param in model.parameters():
            param.register_hook(
                lambda grad: grad.contiguous() if grad is not None else grad
            )
    if not distributed:
        return model.to(base.device)
    wrap = partial(
        transformer_auto_wrap_policy, transformer_layer_cls=base.block_types()
    )
    precision = MixedPrecision(
        param_dtype=dtype, reduce_dtype=dtype, buffer_dtype=base.dtype
    )
    return FSDP(
        model,
        auto_wrap_policy=wrap,
        mixed_precision=precision,
        device_id=base.device,
        use_orig_params=True,
        limit_all_gathers=True,
    )


def save_student(student, cfg, step, output, rank, max_shard_size="4GB"):
    """Gather the full student on rank zero and save as a Diffusers transformer."""
    if isinstance(student, FSDP):
        options = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(student, StateDictType.FULL_STATE_DICT, options):
            state = student.state_dict()
        model = student.module
    else:
        state = student.state_dict()
        model = student
    if rank == 0:
        path = output / f"step-{step:06d}"
        path.mkdir(parents=True, exist_ok=True)
        model.save_config(path / "transformer")
        # Write shards so loading a 9B model does not require a second fp32 copy.
        from huggingface_hub import split_torch_state_dict_into_shards
        from safetensors.torch import save_file

        pattern = "diffusion_pytorch_model{suffix}.safetensors"
        shards = split_torch_state_dict_into_shards(
            state, filename_pattern=pattern, max_shard_size=max_shard_size
        )
        for filename, keys in shards.filename_to_tensors.items():
            tensors = {k: state[k].detach().cpu().contiguous() for k in keys}
            save_file(
                tensors, str(path / "transformer" / filename), metadata={"format": "pt"}
            )
        if shards.is_sharded:
            index = {
                "metadata": shards.metadata,
                "weight_map": shards.tensor_to_filename,
            }
            (
                path / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
            ).write_text(json.dumps(index, indent=2), encoding="utf-8")
        (path / "recipe.json").write_text(
            json.dumps(vars(cfg) | {"completed_steps": step}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved {path}", flush=True)
    if dist.is_initialized():
        dist.barrier()


def adam(model, lr):
    return torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.0, 0.999), weight_decay=1e-4, eps=1e-8
    )


def optimize(loss, model, optimizer, max_norm):
    loss.backward()
    if isinstance(model, FSDP):
        model.clip_grad_norm_(max_norm)
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def train_step(trainer, noise, kwargs, student_opt, fake_opt, completed):
    cfg = trainer.cfg
    trainer.student.eval()
    latents, velocities = trainer.p.student_generate(trainer.student, noise, kwargs)
    if trainer.fake is not None:
        fake_loss = trainer.fake_loss(latents, velocities, kwargs)
        optimize(fake_loss, trainer.fake, fake_opt, cfg.max_grad_norm)
    if not student_update_due(completed, cfg.ttur):
        return None
    loss = trainer.student_loss(latents, kwargs)
    optimize(loss, trainer.student, student_opt, cfg.max_grad_norm)
    if cfg.ida is not None:
        apply_ida(trainer.student, trainer.fake, cfg.ida)
    return loss.detach()


def train(args, cfg, rank, world_size, device):
    prompts = load_prompts(args.prompts, cfg.max_prompts)
    if len(prompts) < world_size * cfg.batch:
        raise ValueError(
            "Provide at least one full global batch of prompts or lower --batch"
        )
    stream = batches(prompts, cfg, rank, world_size)
    torch.manual_seed(cfg.seed)
    base = Backbone(cfg, args.model, device)
    load = partial(load_model, base, args.model, distributed=world_size > 1)
    teacher = load(trainable=False)
    student = load(trainable=True)
    fake = load(trainable=True) if cfg.w_dm else None
    trainer = Distillation(cfg, base.processor, teacher, student, fake)
    student_opt = adam(student, cfg.student_lr)
    fake_opt = adam(fake, cfg.fake_lr) if fake is not None else None
    torch.manual_seed(cfg.seed + rank)
    random.seed(cfg.seed + rank)
    step = 0
    for completed in range(cfg.steps * cfg.ttur):
        noise, kwargs = base.training_inputs(next(stream))
        loss = train_step(trainer, noise, kwargs, student_opt, fake_opt, completed)
        if loss is None:
            continue
        step += 1
        if step == 1 or step % 10 == 0 or step == cfg.steps:
            if world_size > 1:
                dist.all_reduce(loss)
            if rank == 0:
                print(
                    f"student {step}/{cfg.steps}  loss={loss.item() / world_size:.6g}",
                    flush=True,
                )
        if step == cfg.steps or (args.save_every and step % args.save_every == 0):
            save_student(
                student, cfg, step, args.output / cfg.backbone / cfg.method, rank
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument(
        "--model", help="Diffusers directory for the selected base model"
    )
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/t2i"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Student updates between saves. Default saves only the last update",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print merged settings without loading weights",
    )
    args = parser.parse_args()
    cfg = resolve(
        args.backbone, args.method, args.config, steps=args.steps, batch=args.batch
    )
    if args.dry_run:
        print(json.dumps(vars(cfg), indent=2))
        return
    if not args.model or not args.prompts or args.save_every < 0:
        parser.error("Provide --model and --prompts and a nonnegative --save-every")
    if not torch.cuda.is_available():
        parser.error("T2I training requires CUDA")
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl")
    try:
        train(args, cfg, dist.get_rank() if world_size > 1 else 0, world_size, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
