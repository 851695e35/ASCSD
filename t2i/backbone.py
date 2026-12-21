"""Diffusers adapters for SD3.5 and FLUX.2 Klein Base."""

import torch
from PIL import Image

from .processor import DistillProcessor


class Backbone:
    def __init__(self, args, path, device, dtype=torch.bfloat16, sampling=False):
        from diffusers import Flux2KleinPipeline, StableDiffusion3Pipeline

        self.args, self.device, self.dtype = args, device, dtype
        self.img_size, self.bsz = args.size, args.batch
        self.max_text_sequence_length = args.text_length
        pipeline = (
            Flux2KleinPipeline if self._is_flux_model() else StableDiffusion3Pipeline
        )
        self.diffusion_pipe = pipeline.from_pretrained(
            path, torch_dtype=dtype, transformer=None
        )
        self.noise_scheduler = self.diffusion_pipe.scheduler
        model = self.model_class()
        transformer_in_channels = model.load_config(path, subfolder="transformer")[
            "in_channels"
        ]
        for module in self.diffusion_pipe.components.values():
            if isinstance(module, torch.nn.Module):
                module.requires_grad_(False).eval()
                if module is not self.diffusion_pipe.vae or sampling:
                    module.to(device)
        self.vae = self.diffusion_pipe.vae
        if self._is_flux_model():
            adjusted_hw = 2 * (
                int(self.img_size) // (self.diffusion_pipe.vae_scale_factor * 2)
            )
            self.flux_latent_height = adjusted_hw
            self.flux_latent_width = adjusted_hw
            self.flux_packed_height = adjusted_hw // 2
            self.flux_packed_width = adjusted_hw // 2
            self.transformer_in_channels = transformer_in_channels
            self.vae_scale_factor = self.diffusion_pipe.vae_scale_factor
            self.latents_shape = (
                self.bsz,
                self.flux_packed_height * self.flux_packed_width,
                self.transformer_in_channels,
            )
        else:
            self.vae_scale_factor = 8
            self.transformer_in_channels = transformer_in_channels
            self.latents_shape = (
                self.bsz,
                self.transformer_in_channels,
                self.img_size // self.vae_scale_factor,
                self.img_size // self.vae_scale_factor,
            )

        teacher_grid = student_grid = None
        if self._is_flux_model():
            teacher_grid = self._build_flux_scheduler_sigmas(
                self.noise_scheduler.config.num_train_timesteps, args.sampling_steps
            )
            student_grid = self._build_flux_scheduler_sigmas(
                args.sampling_steps, args.sampling_steps
            )
        self.processor = DistillProcessor(
            shift=self.noise_scheduler.config.shift,
            device=device,
            dtype=dtype,
            sampling_steps_list=[args.sampling_steps],
            teacher_training_steps=self.noise_scheduler.config.num_train_timesteps,
            teacher_sigmas_override=teacher_grid,
            student_shift=args.student_shift,
            student_sigmas=student_grid,
            ca_interval=args.ca_interval,
            model_timestep_scale=self._model_timestep_scale(),
        )

    def _is_flux_model(self):
        return self.args.family == "flux2_klein"

    def model_class(self):
        from diffusers import Flux2Transformer2DModel, SD3Transformer2DModel

        return (
            Flux2Transformer2DModel if self._is_flux_model() else SD3Transformer2DModel
        )

    def block_types(self):
        from diffusers.models.transformers.transformer_flux2 import (
            Flux2SingleTransformerBlock,
            Flux2TransformerBlock,
        )
        from diffusers.models.transformers.transformer_sd3 import JointTransformerBlock

        if self._is_flux_model():
            return {Flux2TransformerBlock, Flux2SingleTransformerBlock}
        return {JointTransformerBlock}

    def _model_timestep_scale(self) -> float:
        if self._is_flux_model():
            return 1.0 / float(self.noise_scheduler.config.num_train_timesteps)
        return 1.0

    def _build_flux_scheduler_sigmas(
        self, num_steps: int, schedule_steps: int
    ) -> list[float]:
        from diffusers import FlowMatchEulerDiscreteScheduler
        from diffusers.pipelines.flux2.pipeline_flux2_klein import (
            compute_empirical_mu,
            retrieve_timesteps,
        )

        image_seq_len = self.latents_shape[1]
        mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=schedule_steps)
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            self.noise_scheduler.config
        )
        base_sigmas = torch.linspace(
            1.0, 1.0 / num_steps, num_steps, dtype=torch.float64
        ).tolist()
        retrieve_timesteps(
            scheduler,
            device="cpu",
            sigmas=base_sigmas,
            mu=mu,
        )
        return scheduler.sigmas.tolist()

    def build_noise(self, batch_size: int, generator: torch.Generator | None = None):
        if self._is_flux_model():
            latents, latent_ids = self.diffusion_pipe.prepare_latents(
                batch_size=batch_size,
                num_latents_channels=self.transformer_in_channels // 4,
                height=self.img_size,
                width=self.img_size,
                dtype=self.dtype,
                device=self.device,
                generator=generator,
            )
            return latents, latent_ids

        noise = torch.randn(
            size=(batch_size, *self.latents_shape[1:]),
            device=self.device,
            dtype=self.dtype,
            generator=generator,
        )
        return noise, None

    def _encode_sd3_prompts(self, prompts):
        with torch.no_grad():
            (
                prompt_embeds,
                _neg_prompt_embeds,
                pooled_prompt_embeds,
                _neg_pooled_prompt_embeds,
            ) = self.diffusion_pipe.encode_prompt(
                prompt=prompts,
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
                negative_prompt=None,
                prompt_2=None,
                prompt_3=None,
                negative_prompt_2=None,
                negative_prompt_3=None,
                clip_skip=None,
                max_sequence_length=self.max_text_sequence_length,
            )
        return {
            "pooled_projections": pooled_prompt_embeds,
            "encoder_hidden_states": prompt_embeds,
            "return_dict": False,
        }

    def _encode_flux_prompts(self, prompts, img_ids: torch.Tensor):
        with torch.no_grad():
            prompt_embeds, text_ids = self.diffusion_pipe.encode_prompt(
                prompt=prompts,
                device=self.device,
                num_images_per_prompt=1,
                max_sequence_length=self.max_text_sequence_length,
            )
        prompt_embeds = prompt_embeds.detach()
        return {
            "encoder_hidden_states": prompt_embeds,
            "txt_ids": text_ids,
            "img_ids": img_ids,
            "guidance": None,
            "return_dict": False,
        }

    def training_inputs(self, prompts):
        noise, ids = self.build_noise(len(prompts))
        if self.processor.uncond_model_kwargs is None:
            self.processor.uncond_model_kwargs = self.build_model_kwargs(
                [""] * len(prompts), img_ids=ids
            )
        return noise, self.build_model_kwargs(prompts, img_ids=ids)

    def build_model_kwargs(self, prompts, img_ids: torch.Tensor | None = None):
        if self._is_flux_model():
            if img_ids is None:
                raise ValueError(
                    "img_ids are required to build Flux2 Klein model kwargs."
                )
            return self._encode_flux_prompts(prompts, img_ids=img_ids)
        return self._encode_sd3_prompts(prompts)

    def decode_latents_to_image_tensor(
        self, latents: torch.Tensor, img_ids: torch.Tensor | None = None
    ):
        if not self._is_flux_model():
            latents = (
                latents / self.vae.config.scaling_factor + self.vae.config.shift_factor
            )
            return self.vae.decode(latents, return_dict=False)[0]

        if img_ids is None:
            raise ValueError("img_ids are required to decode Flux2 Klein latents.")
        latents = self.diffusion_pipe._unpack_latents_with_ids(
            latents,
            img_ids,
            self.flux_packed_height,
            self.flux_packed_width,
        )
        latents_bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(
            latents.device, latents.dtype
        )
        latents_bn_std = torch.sqrt(
            self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps
        ).to(latents.device, latents.dtype)
        latents = latents * latents_bn_std + latents_bn_mean
        latents = self.diffusion_pipe._unpatchify_latents(latents)
        return self.vae.decode(latents, return_dict=False)[0]

    def decode_latents_to_pil(
        self, latents: torch.Tensor, img_ids: torch.Tensor | None = None
    ) -> Image.Image:
        image = self.decode_latents_to_image_tensor(latents, img_ids=img_ids)
        image = image.to(torch.float32)
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).float().numpy()
        image = (image * 255).round().astype("uint8")
        return Image.fromarray(image[0])
