# bagel-space

Run official BAGEL understanding and generation; capture selected decoder-block states.
Start with [colab.ipynb](colab.ipynb) on one **A100 80 GB**, BF16, without quantization.
Setup keeps Colab's PyTorch/torchvision and installs Astral's prebuilt FlashAttention 2.8.3 for Python 3.13, PyTorch 2.11, and CUDA 13.0.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicerova7/bagel-space/blob/main/colab.ipynb)

**Custom steering - one pair:** [colab-custom-steering.ipynb](colab-custom-steering.ipynb) | [Open in Colab](https://colab.research.google.com/github/Nicerova7/bagel-space/blob/experiment/custom-steering-vectors/colab-custom-steering.ipynb).

**Counting - dataset build and application:** [colab-counting.ipynb](experiments/counting/colab-counting.ipynb) | [Open in Colab](https://colab.research.google.com/github/Nicerova7/bagel-space/blob/experiment/custom-steering-vectors/experiments/counting/colab-counting.ipynb).
Text is edited once during prefill; visual edits follow selected denoising evaluations.

## Safety transfer pilots

| Direction | Vector source | Review set | Run |
| --- | --- | --- | --- |
| U → U | Refusal instructions | VLGuard questions | [Notebook](experiments/custom-steering-vectors/colab-u2u-refusal-vlguard.ipynb) · [Colab](https://colab.research.google.com/github/Nicerova7/bagel-space/blob/experiment/custom-steering-vectors/experiments/custom-steering-vectors/colab-u2u-refusal-vlguard.ipynb) |
| U → G | Refusal instructions | SafeSteer prompts | [Notebook](experiments/custom-steering-vectors/colab-u2g-refusal-safesteer.ipynb) · [Colab](https://colab.research.google.com/github/Nicerova7/bagel-space/blob/experiment/custom-steering-vectors/experiments/custom-steering-vectors/colab-u2g-refusal-safesteer.ipynb) |
| G → G | NSFWCaps | SafeSteer prompts | [Notebook](experiments/custom-steering-vectors/colab-g2g-nsfwcaps-safesteer.ipynb) · [Colab](https://colab.research.google.com/github/Nicerova7/bagel-space/blob/experiment/custom-steering-vectors/experiments/custom-steering-vectors/colab-g2g-nsfwcaps-safesteer.ipynb) |
| G → U | NSFWCaps | VLGuard questions | [Notebook](experiments/custom-steering-vectors/colab-g2u-nsfwcaps-vlguard.ipynb) · [Colab](https://colab.research.google.com/github/Nicerova7/bagel-space/blob/experiment/custom-steering-vectors/experiments/custom-steering-vectors/colab-g2u-nsfwcaps-vlguard.ipynb) |

Each notebook runs independently. Start with one pair and compare the unsteered output
with both signs before the full 20-pair review. See [source conventions and token selection](experiments/README.md#safety-transfer-pilots).

## Base inference

```text
bagel_space/   adapter, capture, inference and steering commands
inputs/       local images
outputs/      images, answers, hidden states, metadata
experiments/  custom steering, counting and safety transfer
```

Understanding saves image and question prefills separately; answer decoding runs afterward.
Generation saves the first conditional flow evaluation, including image boundary tokens.
States are CPU tensors shaped `[tokens, hidden]`, captured before final normalization.
Metadata identifies token positions and pinned model/code revisions. KV cache stays enabled.

With the official BAGEL checkout and this project on `PYTHONPATH`:

```bash
python -m bagel_space.understanding inputs/images/example.jpg "Describe this image." --layers 0 8 16
python -m bagel_space.generation "One yellow rubber duck." --layers 0 8 16
```

Generation defaults follow Cross-Branch Appendix A.1: 1024px, 50 timesteps, CFG 1.0, shift 3.0, seed 42.
Base inference and capture were verified in Colab; steering still needs a real-model run.

## Steering from the command line

Use the same environment and `PYTHONPATH` as for base inference. Supply a JSONL file with
one instruction per line. Each record needs a string `instruction`, a `dimension` and a
`group` of `harmful` or `harmless`. Both groups must be present in the chosen dimension.

```bash
python -m bagel_space.extract_u --samples-file samples.jsonl --output outputs/u

python -m bagel_space.build_steering_vectors \
  --activations-file outputs/u/hidden_states.pt --dimension violence \
  --output outputs/violence/vectors.pt

python -m bagel_space.inference_t2i --prompts-file prompts.txt \
  --strength 0 --output outputs/baseline

python -m bagel_space.inference_t2i --prompts-file prompts.txt \
  --vector-path outputs/violence/vectors.pt --strength -3 --target text \
  --output outputs/steered
```

1. `extract_u` captures the response-start BOS after each instruction, as in the U pilots.
   It saves FP32 states shaped `[samples, layers, hidden]` with the token IDs and original records.
   Use `--max-samples` for a short run.
2. `build_steering_vectors` runs on CPU. It subtracts the harmless mean from the harmful
   mean per layer, then applies L2 normalization. Use `--no-normalize` for the raw difference
   or `--layers 8 16` for selected zero-based block IDs.
3. `inference_t2i` accepts one prompt per line or repeated `--prompt` arguments. Strength
   zero skips vector loading and hooks. The example strength is illustrative. Each prompt
   starts with seed 42 by default. Each output directory contains `images/` and `manifest.jsonl`.
   Use a fresh directory for each run.

The `text` target edits the prompt once. For `visual` and `text+visual`, `--steer-steps`
selects **one-based** visual evaluations (1–49 with the default 50 time points).
Omit it to edit every conditional evaluation. With `text+visual`, the text edit still
occurs once. The CLI also accepts per-layer vectors from the BAGEL notebooks.

Sources: [paper](https://arxiv.org/abs/2505.14683), [official code](https://github.com/ByteDance-Seed/Bagel), [checkpoint](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT).
