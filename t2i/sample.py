"""Decode a distilled transformer using its recorded student schedule."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .backbone import Backbone


@torch.no_grad()
def sample(base, student, prompt, seed):
    generator = torch.Generator(device=base.device).manual_seed(seed)
    noise, ids = base.build_noise(1, generator)
    kwargs = base.build_model_kwargs([prompt], img_ids=ids)
    latents, _ = base.processor.student_generate(student, noise, kwargs)
    return base.decode_latents_to_pil(latents[-1], img_ids=ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Original Diffusers pipeline directory"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Step directory containing recipe.json",
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/sample.png"))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    cfg = SimpleNamespace(
        **json.loads((args.checkpoint / "recipe.json").read_text(encoding="utf-8"))
    )
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base = Backbone(cfg, args.model, device, dtype=dtype, sampling=True)
    student = (
        base.model_class()
        .from_pretrained(args.checkpoint / "transformer", torch_dtype=dtype)
        .to(device)
        .eval()
    )
    image = sample(base, student, args.prompt, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)


if __name__ == "__main__":
    main()
