"""Build tiny local Diffusers pipelines, including the text encoders and VAE."""

import json

import pytest
import torch
from diffusers import (
    AutoencoderKL,
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
    Flux2KleinPipeline,
    Flux2Transformer2DModel,
    SD3Transformer2DModel,
    StableDiffusion3Pipeline,
)
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    CLIPTextConfig,
    CLIPTextModelWithProjection,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
    T5Config,
    T5EncoderModel,
)

from t2i.backbone import Backbone
from t2i.config import resolve
from t2i.objectives import Distillation
from t2i.sample import sample
from t2i.train import adam, load_model, save_student, train_step


def build_pipeline(flux):
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({"pad": 0, "unk": 1, "sun": 2}, unk_token="unk")
        ),
        model_max_length=8,
        pad_token="pad",
        unk_token="unk",
    )
    vae_params = dict(
        block_out_channels=(8, 8, 8, 8),
        layers_per_block=1,
        norm_num_groups=4,
        sample_size=32,
        latent_channels=4,
    )
    scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0, use_dynamic_shifting=flux)
    if flux:
        tok.chat_template = "{{ messages[0]['content'] }}"
        qwen = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=8,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=27,
                num_attention_heads=1,
                num_key_value_heads=1,
                head_dim=8,
            )
        )
        transformer = Flux2Transformer2DModel(
            in_channels=16,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=24,
            timestep_guidance_channels=16,
            axes_dims_rope=(2, 2, 2, 2),
            guidance_embeds=False,
        )
        return Flux2KleinPipeline(
            scheduler, AutoencoderKLFlux2(**vae_params), qwen, tok, transformer
        )
    clip = CLIPTextConfig(
        vocab_size=8,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=1,
        projection_dim=8,
        max_position_embeddings=8,
    )
    encoder = T5EncoderModel(
        T5Config(vocab_size=8, d_model=16, d_ff=16, num_heads=1, num_layers=1)
    )
    vae = AutoencoderKL(
        **vae_params,
        shift_factor=0.0,
        scaling_factor=1.0,
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
    )
    transformer = SD3Transformer2DModel(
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
    return StableDiffusion3Pipeline(
        transformer,
        scheduler,
        vae,
        CLIPTextModelWithProjection(clip),
        tok,
        CLIPTextModelWithProjection(clip),
        tok,
        encoder,
        tok,
    )


@pytest.mark.parametrize("flux", [False, True])
def test_training_to_image(tmp_path, flux):
    torch.set_num_threads(1)
    folder = tmp_path / "base"
    build_pipeline(flux).save_pretrained(folder)
    cfg = resolve(
        "flux4b" if flux else "sd35m", "dm_vel", batch=2, size=32, text_length=8
    )
    base = Backbone(cfg, str(folder), torch.device("cpu"), torch.float32, sampling=True)
    teacher, student, fake = [
        load_model(base, str(folder), trainable, False)
        for trainable in (False, True, True)
    ]
    loop = Distillation(cfg, base.processor, teacher, student, fake)
    noise, kwargs = base.training_inputs(["sun", "sun"])
    loss = train_step(
        loop, noise, kwargs, adam(student, cfg.student_lr), adam(fake, cfg.fake_lr), 0
    )
    assert torch.isfinite(loss)
    save_student(student, cfg, 1, tmp_path, 0)
    recipe = tmp_path / "step-000001" / "recipe.json"
    assert json.loads(recipe.read_text(encoding="utf-8"))["method"] == "dm_vel"
    restored = (
        base.model_class()
        .from_pretrained(tmp_path / "step-000001" / "transformer")
        .eval()
    )
    image = sample(base, restored, "sun", 42)
    assert image.size == (32, 32) and image.mode == "RGB"
    image.save(tmp_path / "image.png")
