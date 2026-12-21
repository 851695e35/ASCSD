"""Sample a learned teacher or a one-step student to a NumPy archive."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .model import StudentGenerator, sample_edm
from .train import score_model


def generate(path, count, seed, device, label=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    groups, cfg = saved["groups"], saved["config"]
    if count < 1 or (label is not None and not 0 <= label < groups):
        raise ValueError(f"Choose a positive count and a label in [0, {groups})")
    teacher = saved["method"] == "teacher"
    model = (
        score_model(groups, cfg, device)
        if teacher
        else StudentGenerator(num_classes=groups).to(device)
    )
    model.load_state_dict(saved["state"])
    model.eval().requires_grad_(False)
    torch.manual_seed(seed)
    labels = torch.arange(count, device=device) % groups
    if label is not None:
        labels.fill_(label)
    if teacher:
        x = sample_edm(
            model,
            count,
            c=labels,
            device=device,
            sigma_max=cfg["sigma_max"],
            sigma_min=cfg["sigma_min"],
            rho=cfg["rho"],
        )
    else:
        x = model(torch.randn(count, 2, device=device) * cfg["sigma_max"], labels)
    return x.cpu().numpy(), labels.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/toy/samples.npz"))
    parser.add_argument("--count", type=int, default=2048)
    parser.add_argument("--label", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    x, labels = generate(
        args.checkpoint, args.count, args.seed, args.device, args.label
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, x=x, labels=labels)


if __name__ == "__main__":
    main()
