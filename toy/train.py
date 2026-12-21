"""Fit one conditional teacher per grouping and distill one-step students."""

import argparse
from copy import deepcopy
from math import sqrt
from pathlib import Path

import torch
import yaml

from .dataset import Ring16GMM
from .model import CondToyModel, StudentGenerator

DEFAULT = Path(__file__).with_name("ring16.yaml")


def optimizer(model, rate, cfg):
    opt = torch.optim.Adam(model.parameters(), lr=rate, betas=(0.9, 0.99))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: 1 / sqrt(max(step / cfg["lr_decay_start"], 1))
    )
    return opt, schedule


def update(loss, opt, model=None, ema=None, decay=None):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if ema is not None:
        with torch.no_grad():
            for p, avg in zip(model.parameters(), ema.parameters()):
                avg.lerp_(p, 1 - decay)


def report(name, step, steps, loss):
    if (step + 1) % 100 == 0 or step + 1 == steps:
        print(f"{name} {step + 1}/{steps}  loss={loss.item():.6g}", flush=True)


def score_model(groups, cfg, device):
    return CondToyModel(num_classes=groups, sigma_data=cfg["radius"] / sqrt(2)).to(
        device
    )


def perturb(x, cfg):
    sigma = (torch.randn(len(x), device=x.device) * cfg["p_std"] + cfg["p_mean"]).exp()
    return x + sigma[:, None] * torch.randn_like(x), sigma


def fit_teacher(groups, cfg, device):
    torch.manual_seed(cfg["seed"])
    ds = Ring16GMM(K=groups, R=cfg["radius"], sigma_data=cfg["mode_std"], device=device)
    model = score_model(groups, cfg, device)
    ema = deepcopy(model).eval().requires_grad_(False)
    opt, schedule = optimizer(model, cfg["teacher_lr"], cfg)
    for step in range(cfg["teacher_steps"]):
        x, _, labels = ds.sample(cfg["teacher_batch"])
        noisy, sigma = perturb(x, cfg)
        labels[torch.rand(len(x), device=device) < cfg["label_dropout"]] = groups
        target = torch.empty_like(x)
        for c in range(groups + 1):
            mask = labels == c
            if mask.any():
                if c == groups:
                    target[mask] = ds.uncond_score(noisy[mask], sigma[mask])
                else:
                    target[mask] = ds.cond_score(noisy[mask], c, sigma[mask])
        pred = model.score(noisy, sigma, labels, graph=True)
        loss = (sigma.square() * (target - pred).square().mean(-1)).mean()
        update(loss, opt, model, ema, cfg["ema_decay"])
        schedule.step()
        report(f"G={groups} teacher", step, cfg["teacher_steps"], loss)
    return ema


def sigma_grid(depth, cfg, device):
    rho = cfg["rho"]
    positive = (
        torch.linspace(
            cfg["sigma_max"] ** (1 / rho),
            cfg["sigma_min"] ** (1 / rho),
            depth,
            device=device,
        )
        ** rho
    )
    return torch.cat([positive, positive.new_zeros(1)])


def rollout(teacher, z, labels, grid):
    for sigma, delta in zip(grid[:-1], grid.diff()):
        # A frozen energy model still needs the input gradient to compute its score.
        with torch.enable_grad():
            score = teacher.score(z, sigma, labels)
        z = z - delta * sigma * score.detach()
    return z


@torch.no_grad()
def replay_paper_stream(student, method, z, labels, step):
    """Preserve the training state left by omitted work in the original sweep."""
    if method == "ca":
        # The zero-weight DM branch ran the student in train mode once more.
        # MPLinear normalises its weights in place on each such forward pass.
        student(z, labels)
        torch.randn(len(labels), device=z.device)
        torch.randn_like(z)

    # The original W2 checks drew one noise batch and two sets of ring samples
    # from the training RNG. TA already used an isolated evaluation RNG.
    interval = {"ca": 128, "ca_dm": 512}.get(method)
    if interval and step % interval == 0:
        torch.randn(2048, 2, device=z.device)
        for _ in range(2):
            torch.randint(16, (2048,), device=z.device)
            torch.randn(2048, 2, device=z.device)


def distill(teacher, groups, method, cfg, device, depth=None):
    torch.manual_seed(cfg["seed"])
    # Restore the teacher before initialising the student to preserve the
    # initialisation order of the per-method experiments.
    state = teacher.state_dict()
    teacher = score_model(groups, cfg, device)
    teacher.load_state_dict(state)
    teacher.eval().requires_grad_(False)
    student = StudentGenerator(num_classes=groups).to(device)
    opt, schedule = optimizer(student, cfg["student_lr"], cfg)
    settings = cfg[method]
    if method == "ca_dm":
        fake = deepcopy(teacher).train().requires_grad_(True)
        fake_ema = deepcopy(teacher)
        fake_opt, fake_schedule = optimizer(fake, cfg["fake_lr"], cfg)
    elif method == "ca_ta":
        grid = sigma_grid(depth, cfg, device)
    for step in range(settings["steps"]):
        labels = torch.randint(groups, (cfg["batch"],), device=device)
        z = torch.randn(len(labels), 2, device=device) * cfg["sigma_max"]
        pred = student(z, labels)
        t = torch.rand(len(labels), device=device).clamp(1e-4, 1 - 1e-4)
        sigma = t / (1 - t)
        noisy = pred.detach() + sigma[:, None] * torch.randn_like(pred)
        conditional = teacher.score(noisy, sigma, labels)
        delta = conditional - teacher.score(
            noisy, sigma, torch.full_like(labels, groups)
        )
        if method == "ca_dm":
            delta = delta + (conditional - fake_ema.score(noisy, sigma, labels))
        loss = (pred - (pred.detach() + delta.detach())).square().mean()
        if method == "ca_ta":
            anchor = rollout(teacher, z, labels, grid)
            loss = loss + settings["weight"] * (pred - anchor).square().mean()
        update(loss, opt)
        schedule.step()
        if method == "ca_dm":
            # Toy DM fits the updated generator on this same batch. Its LR clock
            # advances once per student update, independently of TTUR.
            for _ in range(settings["ttur"]):
                with torch.no_grad():
                    x = student(z, labels)
                noisy, sigma = perturb(x, cfg)
                target = (x - noisy) / sigma[:, None].square()
                score = fake.score(noisy, sigma, labels, graph=True)
                fake_loss = (sigma.square() * (target - score).square().mean(-1)).mean()
                update(fake_loss, fake_opt, fake, fake_ema, cfg["ema_decay"])
            fake_schedule.step()
        if cfg.get("replay_paper_stream", True) and method != "ca_ta":
            replay_paper_stream(student, method, z, labels, step + 1)
        report(f"G={groups} {method} K={depth}", step, settings["steps"], loss)
    return student.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=Path("outputs/toy"))
    parser.add_argument("--groups", type=int, nargs="+", choices=[2, 4, 8, 16])
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["ca", "ca_ta", "ca_dm"],
        default=["ca", "ca_ta", "ca_dm"],
    )
    parser.add_argument("--depths", type=int, nargs="+", choices=[1, 2, 4, 8])
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--steps", type=int, help="Override all student update counts")
    parser.add_argument("--teacher-steps", type=int)
    parser.add_argument("--batch", type=int, help="Override both batch sizes")
    parser.add_argument("--teacher-only", action="store_true")
    parser.add_argument("--reuse-teacher", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for value in (args.steps, args.teacher_steps, args.batch):
        if value is not None and value < 1:
            parser.error("Step counts and batch sizes must be positive")
    if args.steps:
        for method in args.methods:
            cfg[method]["steps"] = args.steps
    if args.teacher_steps:
        cfg["teacher_steps"] = args.teacher_steps
    if args.batch:
        cfg["teacher_batch"] = cfg["batch"] = args.batch
    if args.device == "cpu":
        torch.set_num_threads(1)
    for groups in args.groups or cfg["groups"]:
        folder = args.output / f"g{groups}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "teacher.pt"
        if args.reuse_teacher:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint["groups"] != groups or any(
                checkpoint["config"][key] != cfg[key] for key in ("radius", "mode_std")
            ):
                raise ValueError(f"Incompatible teacher in {path}")
            teacher = score_model(groups, cfg, args.device)
            teacher.load_state_dict(checkpoint["state"])
            teacher.eval().requires_grad_(False)
        else:
            teacher = fit_teacher(groups, cfg, args.device)
            torch.save(
                dict(
                    groups=groups,
                    method="teacher",
                    config=cfg,
                    state=teacher.state_dict(),
                ),
                path,
            )
        if args.teacher_only:
            continue
        for method in args.methods:
            depths = (
                (args.depths or cfg["ca_ta"]["depths"]) if method == "ca_ta" else [None]
            )
            for depth in depths:
                model = distill(teacher, groups, method, cfg, args.device, depth)
                name = f"{method}_k{depth}" if depth else method
                torch.save(
                    dict(
                        groups=groups,
                        method=method,
                        depth=depth,
                        config=cfg,
                        state=model.state_dict(),
                    ),
                    folder / f"{name}.pt",
                )


if __name__ == "__main__":
    main()
