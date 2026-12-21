"""CA, transition anchoring and distribution matching."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def apply_ida(student, fake, decay):
    # FSDP uses the same wrapping and sharding for both transformers.
    fake_params = dict(fake.named_parameters())
    for name, param in student.named_parameters():
        if param.requires_grad:
            fake_params[name].mul_(decay).add_(param, alpha=1 - decay)


class Distillation:
    def __init__(self, cfg, processor, teacher, student, fake=None):
        if bool(cfg.w_dm) != (fake is not None):
            raise ValueError("Only DM objectives use a fake model")
        self.cfg = cfg
        self.p = processor
        self.teacher = teacher.eval().requires_grad_(False)
        self.student, self.fake = student, fake

    def velocity(self, model, x, sigma, kwargs):
        t = self.p._model_timestep_values(sigma, x)
        with torch.autocast(
            self.p.device.type,
            dtype=self.p.dtype,
            enabled=self.p.dtype != torch.float32,
        ):
            return model(hidden_states=x, timestep=t, **kwargs)[0]

    def clean(self, model, x, sigma, kwargs):
        v = self.velocity(model, x, sigma, kwargs)
        return (x - self.p._expand_sigmas_like(sigma, x) * v).to(x.dtype)

    @torch.no_grad()
    def anchor(self, interval, kwargs):
        p, cfg = self.p, self.cfg
        x, start, end = (
            interval.start_latents,
            interval.start_sigmas,
            interval.end_sigmas,
        )
        if cfg.consistency:
            # Sample inside the interval in unshifted time. The second leg is
            # the current student with its gradient stopped.
            lo, hi = p._sigma_to_time(end), p._sigma_to_time(start)
            margin = torch.clamp(
                0.45 * (hi - lo), max=cfg.ct_midpoint_margin / p.teacher_training_steps
            )
            middle = (
                lo
                + margin
                + torch.rand_like(lo) * (hi - lo - 2 * margin).clamp_min(1e-8)
            )
            mid = p._time_to_sigma(middle).to(start.dtype)
            _, x = p.model_sample(
                self.teacher, x, start, mid, kwargs, cfg=cfg.trajectory_guidance_scale
            )
            return p._step(x, self.velocity(self.student, x, mid, kwargs), mid, end)
        grid = p.make_interval_sigmas(start, end, cfg.trajectory_K)
        for i in range(cfg.trajectory_K):
            _, x = p.model_sample(
                self.teacher,
                x,
                grid[:, i],
                grid[:, i + 1],
                kwargs,
                cfg=cfg.trajectory_guidance_scale,
            )
        return x

    def fake_loss(self, latents, velocities, kwargs):
        self.fake.train()
        x, sigma, target = self.p.sample_for_train_fake_model(
            len(latents[0]), latents, velocities
        )
        prediction = self.velocity(self.fake, x, sigma, kwargs)
        if target.shape != prediction.shape:
            raise ValueError("Fake regression must preserve the latent shape")
        return F.mse_loss(prediction.float(), target.float())

    def student_loss(self, latents, kwargs):
        self.student.train()
        if self.fake is not None:
            self.fake.eval()
        cfg, p = self.cfg, self.p
        endpoint, noisy, sigma, _, interval = p.sample_for_train_student_model(
            self.student,
            len(latents[0]),
            latents,
            kwargs,
            return_interval_info=True,
        )
        with torch.no_grad():
            cond = endpoint - self.clean(self.teacher, noisy, sigma, kwargs)
            null = endpoint - self.clean(
                self.teacher, noisy, sigma, p.uncond_model_kwargs
            )
            ca = cond - null
            grad = (cfg.w_ca - 1) * ca
            if self.fake is not None:
                fake_residual = endpoint - self.clean(self.fake, noisy, sigma, kwargs)
                grad = grad + cfg.w_dm * (cond - fake_residual)
            dims = tuple(range(1, endpoint.ndim))
            norm = (null + cfg.w_ca * ca).abs().mean(dim=dims, keepdim=True) + 1e-8
            target = endpoint - torch.nan_to_num(grad / norm)

        loss = 0.5 * F.mse_loss(endpoint.float(), target.float())
        if cfg.path_weight:
            anchor = self.anchor(interval, kwargs)
            loss = loss + 0.5 * cfg.path_weight * F.mse_loss(
                endpoint.float(), anchor.float()
            )
        return loss
