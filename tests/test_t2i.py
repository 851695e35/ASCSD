"""Offline CPU checks on randomly initialised Diffusers transformers."""

import random
from copy import deepcopy

import pytest
import torch
import yaml
from diffusers import Flux2Transformer2DModel, SD3Transformer2DModel

from t2i.config import DEFAULT, resolve
from t2i.objectives import Distillation, apply_ida
from t2i.processor import DistillProcessor
from t2i.train import adam, batches, load_prompts, save_student, train_step

METHODS = ["ca", "vel", "traj", "cons", "dm", "dm_ida", "dm_vel"]
MODELS = ["sd35m", "sd35l", "flux4b", "flux9b"]
torch.set_num_threads(1)


def test_recipe_coverage():
    recipes = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
    assert set(recipes["methods"]) == set(METHODS)
    assert set(recipes["backbones"]) == set(MODELS)
    for backbone in recipes["backbones"].values():
        assert set(backbone.get("overrides", {})) <= set(METHODS)


def test_custom_settings_reject_unknown_method(tmp_path):
    recipes = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
    recipes["methods"]["unknown"] = recipes["methods"]["ca"]
    recipes["defaults"]["steps"] = 12
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(recipes), encoding="utf-8")
    assert resolve("flux4b", "ca", path).steps == 12
    with pytest.raises(ValueError, match="Unknown recipe"):
        resolve("flux4b", "unknown", path)


def test_noise_levels_stay_in_selected_intervals():
    processor = DistillProcessor(3.0, torch.device("cpu"), torch.float32, [4])
    random.seed(12)
    info = processor.sample_sigmas(128)
    assert set(info.sample_step_indices) == set(range(4))
    assert torch.all(info.random_sigmas <= info.sample_sigmas)
    assert torch.all(info.random_sigmas > info.sample_next_sigmas)


@pytest.mark.parametrize("shape", [(2, 4, 8), (2, 4, 4, 4)])
def test_student_path_uses_only_initial_noise(shape):
    processor = DistillProcessor(3.0, torch.device("cpu"), torch.float32, [4])
    initial = torch.randn(shape)
    velocity = torch.randn_like(initial)

    def constant_velocity(hidden_states, timestep):
        return (velocity,)

    state = torch.random.get_rng_state()
    path, _ = processor.student_generate(constant_velocity, initial, {})
    assert torch.equal(state, torch.random.get_rng_state())
    sigmas = processor.student_sample_info.sigmas
    assert len(path) == len(sigmas)
    for x, sigma in zip(path, sigmas):
        torch.testing.assert_close(x, initial + (sigma - sigmas[0]) * velocity)


def tiny_model(flux):
    if flux:
        model = Flux2Transformer2DModel(
            in_channels=8,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=16,
            timestep_guidance_channels=16,
            axes_dims_rope=(2, 2, 2, 2),
            guidance_embeds=False,
        )
        x = torch.randn(2, 4, 8)
        kwargs = dict(
            img_ids=torch.zeros(2, 4, 4), txt_ids=torch.zeros(2, 3, 4), guidance=None
        )
    else:
        model = SD3Transformer2DModel(
            sample_size=4,
            patch_size=2,
            in_channels=4,
            out_channels=4,
            num_layers=1,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=16,
            caption_projection_dim=16,
            pooled_projection_dim=16,
            pos_embed_max_size=4,
        )
        x = torch.randn(2, 4, 4, 4)
        kwargs = dict(pooled_projections=torch.randn(2, 16))
    kwargs.update(encoder_hidden_states=torch.randn(2, 3, 16), return_dict=False)
    return model, x, kwargs


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("method", METHODS)
def test_train_cycle(model, method):
    random.seed(12)
    torch.manual_seed(12)
    cfg = resolve(model, method)
    flux = model.startswith("flux")
    dm = method.startswith("dm")
    assert cfg.ttur == (5 if method in ("dm", "dm_ida") and model != "sd35m" else 1)
    assert bool(cfg.w_dm) == dm
    assert cfg.batch == dict(sd35m=32, sd35l=16, flux4b=16, flux9b=8)[model]
    student, x, kwargs = tiny_model(flux)
    teacher = deepcopy(student)
    student.enable_gradient_checkpointing()
    fake = deepcopy(student) if dm else None
    uncond = dict(
        kwargs, encoder_hidden_states=torch.zeros_like(kwargs["encoder_hidden_states"])
    )
    p = DistillProcessor(
        3.0,
        torch.device("cpu"),
        torch.float32,
        [4],
        uncond_model_kwargs=uncond,
        model_timestep_scale=0.001 if flux else 1.0,
        ca_interval=cfg.ca_interval,
    )
    trainer = Distillation(cfg, p, teacher, student, fake)
    opt = adam(student, cfg.student_lr)
    fake_opt = adam(fake, cfg.fake_lr) if dm else None
    before = [v.detach().clone() for v in student.parameters()]
    for idx in range(cfg.ttur):
        loss = train_step(trainer, x, kwargs, opt, fake_opt, idx)
        if idx < cfg.ttur - 1:
            assert loss is None and not opt.state
    assert torch.isfinite(loss)
    assert any(not torch.equal(a, b) for a, b in zip(before, student.parameters()))
    assert all(p.grad is None for p in teacher.parameters())
    if dm:
        assert max(int(s["step"]) for s in fake_opt.state.values()) == cfg.ttur
        assert all(p.requires_grad and p.grad is None for p in fake.parameters())


@pytest.mark.parametrize("flux", [True, False])
def test_save_load(tmp_path, flux):
    model, _, _ = tiny_model(flux)
    cfg = resolve("flux4b" if flux else "sd35m", "vel")
    save_student(model, cfg, 4, tmp_path, 0, max_shard_size=16000)
    assert (
        tmp_path
        / "step-000004"
        / "transformer"
        / "diffusion_pytorch_model.safetensors.index.json"
    ).exists()
    restored = type(model).from_pretrained(tmp_path / "step-000004" / "transformer")
    for a, b in zip(model.parameters(), restored.parameters()):
        assert torch.equal(a, b)


def test_ida_direction():
    student, fake = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    before = fake.weight.detach().clone()
    apply_ida(student, fake, 0.97)
    torch.testing.assert_close(fake.weight, 0.97 * before + 0.03 * student.weight)


def test_prompt_inputs(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(
        '{"prompt": "a"}\n{"ori_prompt":"b"}\n{"prompt":""}\n', encoding="utf-8"
    )
    assert load_prompts(path, 100) == ["a", "b"]
    path = tmp_path / "train.txt"
    path.write_text("a\nb\n\nc\nd\ne\n", encoding="utf-8")
    prompts = load_prompts(path, 4)
    cfg = resolve("sd35m", "ca", batch=2)
    streams = [batches(prompts, cfg, rank, 2) for rank in (0, 1)]
    for _ in range(2):
        assert sorted(next(streams[0]) + next(streams[1])) == ["a", "b", "c", "d"]
