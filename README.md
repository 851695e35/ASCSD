# ASCSD

**Analyzing and Stabilizing Classifier Score Distillation for Text-to-Image Synthesis**

https://arxiv.org/abs/2612.35009

![Condition granularity, drift from the teacher path and two ways to stabilise the student](assets/main_diagram.png)

This is the PyTorch implementation of *Analyzing and Stabilizing Classifier Score Distillation for Text-to-Image Synthesis*.

#### In brevity, the findings of this paper are summarised as follows:

+ We offer a new perspective on **why the classifier score works as a distillation signal**. Finer conditioning helps the score distinguish between modes of the data distribution.
+ We systematically compare **transition anchoring (TA)** and **distribution matching (DM)** as ways to stabilise classifier-free guidance augmentation (CA) in toy and text-to-image experiments.
  + The **local velocity variant of TA** is sufficient to stabilise CA. Combined with DM, it improves teacher agreement and reduces the need for TTUR.
  + A **final-step perceptual loss** preserves fine details and reduces oversaturation.

## Toy data

![Wasserstein-2 curves and samples for the teacher, CA alone, and CA with DM at 2, 4, 8, and 16 condition groups](assets/toy_full_learned.png)

Train CA, CA + TA and CA + DM on the Gaussian ring with 2, 4, 8 and 16 condition groups, then sample the four-group DM student.

```bash
python -m pip install -r toy/requirements.txt
python -m toy.train
python -m toy.sample outputs/toy/g4/ca_dm.pt
```

## Text-to-image distillation

![FLUX.2 Klein Base 4B samples for a living room, a child eating and a boxed pizza. CA alone produces the same repeating pattern for all three prompts.](assets/qualitative_main.png)

![Trajectory anchoring with MSE above and final-step perceptual loss below. Enlarged crops show tomatoes, soup, shop lettering and embroidery.](assets/qualitative_perceptual_main.png)

### Set up training

```bash
python -m pip install -r t2i/requirements.txt
```

### Base model preparation

Choose a backbone below. Then start the distillation from the chosen backbone.

| Backbone | Hugging Face model | Local directory (`--model`) |
| --- | --- | --- |
| `sd35m` | [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) | `weights/sd35m` |
| `sd35l` | [stabilityai/stable-diffusion-3.5-large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) | `weights/sd35l` |
| `flux4b` | [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) | `weights/flux4b` |
| `flux9b` | [black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) | `weights/flux9b` |

Pass the directory containing `model_index.json` to `--model` for both training and sampling.

### Data preparation

Sign in to [JourneyDB on Hugging Face](https://huggingface.co/datasets/JourneyDB/JourneyDB) and accept the dataset terms. Download `data/train/train_anno.jsonl.tgz`, extract `train_anno.jsonl` and save it as `data/journeydb.jsonl` in this repository. Training uses only the prompts, so you can skip the image archives.

For JSONL, `--prompts` reads one object per line with a `prompt` or `ori_prompt` field. It also accepts plain text with one prompt per line.

```jsonl
{"prompt": "A ceramic teapot on a sunlit windowsill"}
{"ori_prompt": "A fishing boat moored beside a wooden pier at dawn"}
```

### Choose a training method

The [launcher](t2i/demo.sh) takes a backbone (`sd35m`, `sd35l`, `flux4b` or `flux9b`) followed by one or more methods. Every method includes CA. Only methods with DM train a fake-score model.

| Method | CLI name | Training objective |
| --- | --- | --- |
| CA | `ca` | CA alone |
| TA (Vel) | `vel` | One guided teacher step |
| TA (Traj) | `traj` | Four guided teacher steps with MSE |
| TA (Cons) | `cons` | A teacher step followed by a detached student step |
| DM | `dm` | Distribution matching within the selected student interval |
| DM + Vel | `dm_vel` | DM with a velocity anchor and one fake-score update per student update |

Use `--dry-run` to preview the [training configurations](t2i/config.yaml) without weights or GPUs. Training defaults to four GPUs. Set `GPUS=1` for single-GPU training.

```bash
bash t2i/demo.sh flux4b ca vel traj cons dm dm_vel --dry-run
bash t2i/demo.sh flux4b dm_vel --model weights/flux4b --prompts data/journeydb.jsonl
bash t2i/demo.sh sd35m vel traj cons --model weights/sd35m --prompts data/journeydb.jsonl
```

Use `--batch` for the batch size per GPU, `--steps` for the number of student updates and `--save-every` for intermediate checkpoints. By default, only the final student is saved.

### Sample from a trained student

```bash
python -m t2i.sample --model weights/flux4b --checkpoint path/to/ckpt --prompt "A ceramic teapot on a sunlit windowsill" --seed 42 --output outputs/teapot.png
```

## Contact

If you have any further questions or suggestions, feel free to contact [liangyuy008@gmail.com](mailto:liangyuy008@gmail.com).
