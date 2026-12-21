import random
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch


def student_update_due(sync_gradients_step: int, ttur: int) -> bool:
    """Return whether the upcoming synchronised step should update the student.

    ``sync_gradients_step`` counts synchronised optimiser steps that have
    already completed. The fake branch runs first on the upcoming step. The
    student runs after the ``ttur``-th fake update in each cycle. Thus a
    ``ttur=5`` schedule is ``F, F, F, F, F+S, ...``.
    """
    if isinstance(ttur, bool) or not isinstance(ttur, int) or ttur < 1:
        raise ValueError(f"ttur must be a positive integer, got {ttur!r}")
    if isinstance(sync_gradients_step, bool) or not isinstance(
        sync_gradients_step, int
    ):
        raise TypeError(
            "sync_gradients_step must be an integer count of completed optimiser steps"
        )
    return (sync_gradients_step + 1) % ttur == 0


@dataclass
class StudentSampleInfo:
    sigmas: torch.Tensor
    window_start_indices: List[int]
    window_end_indices: List[int]


@dataclass
class SampleSigmasInfo:
    sample_step_indices: List[int]
    sample_sigmas: torch.Tensor
    sample_next_sigmas: torch.Tensor
    random_sigmas: torch.Tensor


@dataclass
class StudentIntervalInfo:
    start_latents: torch.Tensor
    start_sigmas: torch.Tensor
    end_sigmas: torch.Tensor
    sample_step_indices: torch.Tensor | None = None


class DistillProcessor:
    def __init__(
        self,
        shift: float,
        device: torch.device,
        dtype: torch.dtype,
        sampling_steps_list: List[int],
        teacher_training_steps: int = 1000,
        teacher_sigmas_override: Optional[list] = None,
        student_shift: Optional[float] = None,
        student_sigmas: Optional[list] = None,
        student_sigmas_map: Optional[Dict[int, list]] = None,
        uncond_model_kwargs: Optional[dict] = None,
        ca_interval: float = 1.0,
        model_timestep_scale: float = 1.0,
    ):
        self.device = device
        self.dtype = dtype
        self.teacher_training_steps = teacher_training_steps
        self.uncond_model_kwargs = uncond_model_kwargs
        self.ca_interval = ca_interval
        self.model_timestep_scale = float(model_timestep_scale)
        if isinstance(sampling_steps_list, int):
            sampling_steps_list = [sampling_steps_list]
        sampling_steps_list = sorted(list(set(sampling_steps_list)))
        self.sampling_steps_list: List[int] = sampling_steps_list
        self.student_sigmas_map = {
            int(k): v for k, v in (student_sigmas_map or {}).items()
        }
        # Time axis / sigma axis for teacher
        self.teacher_shift = shift
        if teacher_sigmas_override is not None:
            self.teacher_sigmas = torch.tensor(
                teacher_sigmas_override, device=device, dtype=self.dtype
            )
            self.teacher_training_steps = len(teacher_sigmas_override) - 1
        else:
            sigmas = torch.linspace(1.0, 0, teacher_training_steps + 1, device=device)
            self.teacher_sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        if student_shift is None:
            student_shift = shift
        self.student_shift = student_shift
        self.student_sample_info_dict: Dict[int, StudentSampleInfo] = {}
        self.build_student_sample_info(student_shift, student_sigmas)
        # Set default info
        self.sampling_steps = sampling_steps_list[0]
        self.student_sample_info = self.student_sample_info_dict[self.sampling_steps]

    @staticmethod
    def _expand_sigmas_like(
        sigmas: torch.Tensor, latents: torch.Tensor
    ) -> torch.Tensor:
        if not isinstance(sigmas, torch.Tensor):
            sigmas = torch.as_tensor(sigmas, device=latents.device, dtype=latents.dtype)
        sigmas = sigmas.to(device=latents.device, dtype=latents.dtype)
        if sigmas.ndim == 0:
            sigmas = sigmas.reshape(1)
        if sigmas.numel() == 1 and latents.shape[0] > 1:
            sigmas = sigmas.expand(latents.shape[0])
        return sigmas.reshape(-1, *([1] * (latents.ndim - 1)))

    def _model_timestep_values(
        self, sigmas: torch.Tensor, latents: torch.Tensor
    ) -> torch.Tensor:
        timestep = sigmas.reshape([-1]) * self.teacher_training_steps
        if timestep.numel() == 1 and latents.shape[0] > 1:
            timestep = timestep.expand(latents.shape[0])
        return timestep * self.model_timestep_scale

    def _sigma_to_time(
        self, sigmas: torch.Tensor, shift: Optional[float] = None
    ) -> torch.Tensor:
        if shift is None:
            shift = self.student_shift
        sigmas = sigmas.to(torch.float32)
        denom = shift - (shift - 1.0) * sigmas
        return sigmas / denom.clamp_min(1e-8)

    def _time_to_sigma(
        self, timesteps: torch.Tensor, shift: Optional[float] = None
    ) -> torch.Tensor:
        if shift is None:
            shift = self.student_shift
        timesteps = timesteps.to(torch.float32)
        return shift * timesteps / (1.0 + (shift - 1.0) * timesteps)

    def make_interval_sigmas(
        self,
        start_sigmas: torch.Tensor,
        end_sigmas: torch.Tensor,
        num_steps: int,
        shift: Optional[float] = None,
    ) -> torch.Tensor:
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        if shift is None:
            shift = self.student_shift

        start_times = self._sigma_to_time(start_sigmas, shift=shift)
        end_times = self._sigma_to_time(end_sigmas, shift=shift)
        fractions = torch.linspace(
            0.0,
            1.0,
            num_steps + 1,
            device=self.device,
            dtype=torch.float32,
        ).reshape(1, num_steps + 1, 1, 1, 1)
        interval_times = start_times.unsqueeze(1) + fractions * (
            end_times.unsqueeze(1) - start_times.unsqueeze(1)
        )
        return self._time_to_sigma(interval_times, shift=shift).to(self.dtype)

    def build_student_sample_info(
        self, student_shift: float = None, student_sigmas: Optional[list] = None
    ):
        if student_shift is None:
            student_shift = self.teacher_shift
        self.student_shift = student_shift
        base_student_sigmas = student_sigmas
        for sampling_steps in self.sampling_steps_list:
            custom_sigmas = self.student_sigmas_map.get(sampling_steps)
            if custom_sigmas is not None:
                sigmas = torch.tensor(
                    custom_sigmas, device=self.device, dtype=self.dtype
                )
            elif base_student_sigmas is None:
                sigmas = torch.linspace(1.0, 0, sampling_steps + 1, device=self.device)
                sigmas = student_shift * sigmas / (1 + (student_shift - 1) * sigmas)
            else:
                sigmas = torch.tensor(
                    base_student_sigmas, device=self.device, dtype=self.dtype
                )
            indices = (
                (self.teacher_sigmas.unsqueeze(0) - sigmas.unsqueeze(1))
                .abs()
                .argmin(dim=1)
            )
            student_sigmas_tensor = self.teacher_sigmas[indices]
            window_start_indices: List[int] = indices[:sampling_steps].tolist()
            window_end_indices: List[int] = indices[-sampling_steps:].tolist()

            self.student_sample_info_dict[sampling_steps] = StudentSampleInfo(
                student_sigmas_tensor,
                window_start_indices,
                window_end_indices,
            )

    def sample_student_cut_step(
        self,
        bsz: int,
    ) -> List[int]:
        return [random.randint(0, self.sampling_steps - 1) for _ in range(bsz)]

    def _step(
        self,
        latents: torch.Tensor,
        velocity: torch.Tensor,
        current_sigmas: torch.Tensor,
        next_sigmas: torch.Tensor,
    ) -> torch.Tensor:
        """Take a deterministic Euler step on the predicted flow line."""
        dtype = latents.dtype
        latents, velocity = latents.float(), velocity.float()
        start = self._expand_sigmas_like(current_sigmas, latents)
        end = self._expand_sigmas_like(next_sigmas, latents)
        # Keep the original FP32 interpolation order for both latent formats.
        clean = latents - start * velocity
        noise = latents + (1.0 - start) * velocity
        return ((1.0 - end) * clean + end * noise).to(dtype)

    def model_sample(
        self,
        model,
        latents: torch.Tensor,
        sigmas: torch.Tensor,
        next_sigmas: torch.Tensor,
        model_kwargs: dict,
        *,
        cfg: Optional[float] = None,
    ):
        """Predict a velocity and take one optionally guided step."""
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.dtype,
            enabled=self.dtype != torch.float32,
        ):
            timestep = self._model_timestep_values(sigmas, latents)
            pred = model(
                hidden_states=latents,
                timestep=timestep,
                **model_kwargs,
            )[0]

        if cfg is not None and cfg != 1.0:
            # Under FSDP every rank must execute the same forward/all-gather pattern.
            # Do not gate the unconditional branch on a rank-local mask.any(), because
            # different sigma samples across ranks can otherwise desynchronise NCCL.
            mask = self._expand_sigmas_like(sigmas, pred) <= self.ca_interval
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.dtype,
                enabled=self.dtype != torch.float32,
            ):
                uncond_timestep = self._model_timestep_values(sigmas, latents)
                uncond_pred = model(
                    hidden_states=latents,
                    timestep=uncond_timestep,
                    **self.uncond_model_kwargs,
                )[0]
            pred = torch.where(mask, uncond_pred + cfg * (pred - uncond_pred), pred)

        latents = self._step(latents, pred, sigmas, next_sigmas)
        return pred, latents

    @torch.no_grad()
    def student_generate(
        self,
        model,
        noises: torch.Tensor,
        model_kwargs: dict,
    ):
        """
        Cache student endpoints and velocities along the sampling path.
        SD3 uses [B,C,H,W] grids and FLUX uses [B,N,C] token sequences.
        """
        latents = noises
        noisy_latent_list = []
        velocity_list = []
        student_sigmas = self.student_sample_info.sigmas  # [T+1]
        for step in range(self.sampling_steps):
            noisy_latent_list.append(latents)
            pred_v, latents = self.model_sample(
                model=model,
                latents=latents,
                sigmas=student_sigmas[step],
                next_sigmas=student_sigmas[step + 1],
                model_kwargs=model_kwargs,
            )
            velocity_list.append(pred_v)
        noisy_latent_list.append(latents)
        return noisy_latent_list, velocity_list

    def add_noise(
        self,
        latents: torch.Tensor,
        sigmas1: torch.Tensor,
        sigmas2: torch.Tensor,
    ) -> torch.Tensor:
        """Re-noise an interval endpoint for score estimation during training."""
        noise = torch.randn_like(latents)
        sigmas1 = self._expand_sigmas_like(sigmas1, latents)
        sigmas2 = self._expand_sigmas_like(sigmas2, latents)
        alphas = (1 - sigmas2) / (1 - sigmas1)
        beta = (sigmas2**2 - (sigmas1 * alphas) ** 2) ** 0.5
        latents = latents * alphas + beta * noise
        return latents

    def sample_sigmas(self, bsz: int) -> SampleSigmasInfo:
        """Sample a teacher noise level inside each selected student interval."""
        student_sigmas = self.student_sample_info.sigmas  # [T+1]
        window_start_indices = self.student_sample_info.window_start_indices
        window_end_indices = self.student_sample_info.window_end_indices

        sample_step_indices = self.sample_student_cut_step(bsz=bsz)

        sample_step_indices_tensor = torch.tensor(
            sample_step_indices, dtype=torch.int64, device=self.device
        )
        # [B, 1, 1, 1] for broadcasting with latents
        sample_sigmas = student_sigmas[sample_step_indices_tensor].reshape(
            [-1, 1, 1, 1]
        )
        sample_next_sigmas = student_sigmas[sample_step_indices_tensor + 1].reshape(
            [-1, 1, 1, 1]
        )
        random_sigma_indices = [
            random.randint(window_start_indices[idx], window_end_indices[idx] - 1)
            for idx in sample_step_indices
        ]

        random_sigma_indices_tensor = torch.as_tensor(
            random_sigma_indices, dtype=torch.int64, device=self.device
        )
        random_sigmas = self.teacher_sigmas[random_sigma_indices_tensor].reshape(
            [-1, 1, 1, 1]
        )
        return SampleSigmasInfo(
            sample_step_indices, sample_sigmas, sample_next_sigmas, random_sigmas
        )

    @torch.no_grad()
    def sample_for_train_fake_model(
        self,
        bsz: int,
        noisy_latent_list: List[torch.Tensor],
        velocity_list: List[torch.Tensor],
        *,
        return_sample_step_indices: bool = False,
    ):
        """
        Returns:
            Noised latent samples, corresponding sigmas, and student predictions.
        """
        sample_info = self.sample_sigmas(bsz)
        # Window start point latents
        noisy_latents_ode_startpoint = torch.stack(
            [
                noisy_latent_list[sample_info.sample_step_indices[i]][i]
                for i in range(bsz)
            ],
            dim=0,
        )
        velocity = torch.stack(
            [velocity_list[sample_info.sample_step_indices[i]][i] for i in range(bsz)],
            dim=0,
        )
        # Window end point latents
        noisy_latents_ode = torch.stack(
            [
                noisy_latent_list[sample_info.sample_step_indices[i] + 1][i]
                for i in range(bsz)
            ],
            dim=0,
        )
        noisy_model_latents = self.add_noise(
            noisy_latents_ode,
            sample_info.sample_next_sigmas,
            sample_info.random_sigmas,
        )
        zero_sigmas = torch.zeros_like(sample_info.sample_sigmas)
        clean_sample = self._step(
            noisy_latents_ode_startpoint,
            velocity,
            sample_info.sample_sigmas,
            zero_sigmas,
        )
        # Packed FLUX latents are rank-3 ([B, tokens, channels]), while the
        # sampled sigmas are kept in the legacy [B, 1, 1, 1] form. Expand the
        # denominator to the latent rank before dividing. Direct broadcasting
        # would otherwise prepend a second batch dimension and produce
        # [B, B, tokens, channels].
        random_sigmas = self._expand_sigmas_like(
            sample_info.random_sigmas, noisy_model_latents
        )
        target = (noisy_model_latents - clean_sample) / random_sigmas
        result = (noisy_model_latents, sample_info.random_sigmas, target)
        if return_sample_step_indices:
            result = result + (
                torch.as_tensor(
                    sample_info.sample_step_indices,
                    device=self.device,
                    dtype=torch.long,
                ),
            )
        return result

    def sample_for_train_student_model(
        self,
        model,
        bsz: int,
        noisy_latent_list: List[torch.Tensor],
        model_kwargs: dict,
        *,
        return_interval_info: bool = False,
    ):
        """Return the student endpoint, its noised copy and their noise levels.

        The noise levels correspond to the noised copy and endpoint, in that
        order. Optionally append the interval used for transition anchoring.
        """
        sample_info = self.sample_sigmas(bsz)
        noisy_latents_ode = torch.stack(
            [
                noisy_latent_list[sample_info.sample_step_indices[i]][i]
                for i in range(bsz)
            ],
            dim=0,
        )
        # Only the student endpoint needs gradients. The noised copy feeds the target.
        _, noisy_model_latents_ode = self.model_sample(
            model=model,
            latents=noisy_latents_ode,
            sigmas=sample_info.sample_sigmas,
            next_sigmas=sample_info.sample_next_sigmas,
            model_kwargs=model_kwargs,
        )
        noisy_model_latents = self.add_noise(
            noisy_model_latents_ode.detach(),
            sample_info.sample_next_sigmas,
            sample_info.random_sigmas,
        )
        result = (
            noisy_model_latents_ode,
            noisy_model_latents,
            sample_info.random_sigmas,
            sample_info.sample_next_sigmas,
        )
        if return_interval_info:
            return result + (
                StudentIntervalInfo(
                    start_latents=noisy_latents_ode,
                    start_sigmas=sample_info.sample_sigmas,
                    end_sigmas=sample_info.sample_next_sigmas,
                    sample_step_indices=torch.as_tensor(
                        sample_info.sample_step_indices,
                        device=self.device,
                        dtype=torch.long,
                    ),
                ),
            )
        return result
