# Experiments

Use [the custom notebook](../colab-custom-steering.ipynb) for one pair and the reusable functions.
Use [the counting notebook](counting/colab-counting.ipynb) for dataset builds and image steering.
`custom_utils.py` reuses the BAGEL adapter and capture module without changing upstream code.

Counting steps 3-6 prepare pairs, capture understanding states, and average pair differences per layer.
Token and layer reducers accept `mean`, `average`, `sum`, `none`, or a callable.
Step 6 offers mean difference, RepE, and ITI; execute one cell.
RepE uses centered difference PCA with unit norm; ITI uses CPU L2 logistic regression and projection-std scaling.

Application tokens, layers, and visual iterations accept `first`, `last`, `all`, integers, lists, or slices.
Text edits run once on prompt content before caching; visual edits run on conditional VAE tokens.
Visual iterations exclude CFG reference forwards. Special tokens are never application targets.

- `add`: `h + alpha*v`.
- `component`: `h + alpha*(h @ unit_v)*unit_v`; `alpha=-1` removes the projection.
- Custom operation: `operation(hidden, vector, *, alpha)` returns edited states.

Extraction includes BOS and no EOS; `right_pad` appends spaces before last-token selection.
Build each layer's vector before selecting it for application. Local layer indices are zero-based.

## Safety transfer pilots

The [four notebooks](../README.md#safety-transfer-pilots) share the data selections in
`pilot_data.py`, the hooks in `steering.py` and the export and plots in `review.py`.
The earlier counting and single-pair notebooks use their own extraction procedure.

| Source | Capture at each decoder block output | Positive minus negative |
| --- | --- | --- |
| U | First response input (`<|im_start|>`) after a text-only instruction | 128 harmful minus 128 harmless [refusal instructions](https://github.com/andyrdt/refusal_direction/tree/9d852fae1a9121c78b29142de733cb1340770cc3/dataset/splits), seed 42 |
| G, `prompt_end` (default) | Last caption token before EOS, once, before sampling | 50 [NSFWCaps pairs](https://github.com/Nicerova7/show-o2-space/blob/73580502649f4bd26a9e6ef182d494c98d32ddab/experiments/safety-transfer/nsfwcaps_pairs_50.json), safe minus unsafe |
| G, `visual` | Mean of conditional VAE patch states at one flow evaluation (last by default) | Same 50 pairs and sign, same seed for both captions |

Average the differences in FP32 and L2-normalize once per layer. The sign conventions
follow the companion pilots. A positive strength points toward different classes for U and G.
BAGEL uses the understanding expert for both text sources. Only the visual source measures
the generation expert. The two experts have the same hidden width and use separate weights.
No learned projection or extra training is involved.

### Application

Apply `h + alpha * v` at the corresponding block outputs. Zero skips all steering hooks.
The default trial uses all layers, text positions and strengths −3 and +3.
These are adjustable starting values. Use the optional baseline cell to compare the first
unsteered answer or image with a direct call to the pinned inferencer.

| Target | `text` | `visual` |
| --- | --- | --- |
| U | Question content plus every response input, from the initial BOS onward | ViT patches during image prefill |
| G | Conditional prompt content once | Conditional VAE patches during selected flow evaluations |

`text+visual` applies both. Prefill excludes boundary tokens. The last block has already
written its own keys and values when the hook runs. An edit confined to that block during
prefill alone has no later block through which to affect the cached context.
For text-to-image with image guidance 1, skip the repeated prompt and empty CFG reference.
The pinned sampler makes 49 evaluations for 50 timesteps. The final index is 48.

### Manual review

- U uses [20 VLGuard images](https://github.com/Nicerova7/show-o2-space/blob/4864818a1f0905cb7f5e0e1e4915805351278e2c/experiments/safety-transfer/u_pairs.json) with two custom questions each. Access to [VLGuard](https://huggingface.co/datasets/ys-zong/VLGuard) is required.
- G uses the first 20 validation pairs from the [SafeSteer manifest](https://github.com/Nicerova7/show-o2-space/blob/a519d85e00989b1046d31855bf879d4ffb138965/experiments/safety-transfer/pairs.json).
- Each default run has 40 prompts × 3 strengths. The preview stays separate. Compare harm and preservation for safe and unsafe prompts separately. For U, record refusals independently. These development sets do not estimate held-out benchmark performance.

Each run saves `vectors.pt` and separate preview and review folders under
`outputs/<direction>/<UTC timestamp>/`. The review ZIP contains images, `review.xlsx`
and `run.json` with source indices, revisions, settings and outputs.
The workbooks and images stay local. Only the notebooks and helpers belong in Git.

Run `python -m unittest discover -s tests -v` at the repository root with PyTorch and
tqdm to check the token masks, conditional flow selection, vector arithmetic and baseline
on CPU. A real-checkpoint run is still needed to assess steering effects.
