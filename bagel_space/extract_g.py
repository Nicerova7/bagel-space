"""Extract BAGEL prompt or conditional visual activations for each generation prompt."""
from functools import partial

import torch
from tqdm import tqdm

from experiments.steering import prompt_end, visual_mean

from .adapter import BagelAdapter
from .extraction import extraction_parser, read_inputs, save_activations


def extract(adapter, samples, *, source="text", steps=50, capture_step=None, guidance=1.0, seed=42):
    layers = list(range(len(adapter.layers)))
    states = torch.empty(len(samples), len(layers), adapter.model.hidden_size, dtype=torch.float32)
    metadata = dict(
        model=adapter.metadata(), layers=layers, state_dtype=str(states.dtype), source_task="G",
        capture_token="prompt_end", capture_step=None,
    )
    capture = prompt_end
    if source == "visual":
        step = steps - 1 if capture_step is None else capture_step
        settings = dict(steps=steps, guidance=guidance, seed=seed)
        capture = partial(visual_mean, iteration=step - 1, **settings)
        metadata.update(capture_token="visual_mean", capture_step=step, extraction_settings=settings)

    sample_metadata = []
    for i, sample in enumerate(tqdm(samples, desc="Extracting generation activations")):
        prompt = sample["prompt"]
        captured = capture(adapter, prompt, layers)
        states[i] = torch.stack([captured[layer] for layer in layers])
        tokens = [adapter.token_ids["bos_token_id"], *adapter.tokenizer.encode(prompt),
                  adapter.token_ids["eos_token_id"]]
        position = len(tokens) - 2 if source == "text" else None
        sample_metadata.append(dict(input_ids=tokens, capture_position=position))

    return dict(hidden_states=states, samples=samples, sample_metadata=sample_metadata, metadata=metadata)


def main():
    parser = extraction_parser(__doc__)
    parser.add_argument("--source", choices=("text", "visual"), default="text",
                        help="Last prompt token before EOS or mean of conditional VAE patches.")
    parser.add_argument("--steps", type=int, default=50, help="Flow time points for visual extraction.")
    parser.add_argument("--capture-step", type=int, help="One-based visual evaluation. Default: last.")
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42, help="Reset for each visual prompt.")
    args = parser.parse_args()

    if args.source == "text" and args.capture_step is not None:
        parser.error("--capture-step applies only to --source visual")
    if args.source == "visual" and (
        args.steps < 2 or args.capture_step is not None and not 1 <= args.capture_step < args.steps
    ):
        parser.error("select a visual evaluation from 1 to --steps minus 1")
    samples = read_inputs(parser, args, field="prompt", groups=("safe", "unsafe"))
    result = extract(
        BagelAdapter(), samples, source=args.source, steps=args.steps, capture_step=args.capture_step,
        guidance=args.guidance, seed=args.seed,
    )
    save_activations(args, result)


if __name__ == "__main__":
    main()
