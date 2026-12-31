"""Generate BAGEL images from prompts with optional per-layer steering."""
import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from experiments.steering import intervention

from .adapter import BagelAdapter


def load_vectors(path, layers):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    vectors = payload.get("result", payload)["vectors"]
    return {layer: vectors[layer] for layer in (layers or vectors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt", action="append", help="Repeat for multiple prompts.")
    inputs.add_argument("--prompts-file", type=Path, help="One prompt per line.")
    parser.add_argument("--vector-path", type=Path, help="BAGEL vector file from the CLI or notebooks.")
    parser.add_argument("--strength", type=float, required=True, help="Use zero for the baseline.")
    parser.add_argument("--target", choices=("text", "visual", "text+visual"), default="text")
    parser.add_argument("--layers", type=int, nargs="+", help="Zero-based block IDs. Default: all exported.")
    parser.add_argument("--steer-steps", type=int, nargs="+", help="One-based visual evaluations only.")
    parser.add_argument("--steps", type=int, default=50, help="Flow time points, including the endpoint.")
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42, help="Reset for each prompt.")
    parser.add_argument("--output", type=Path, default=Path("outputs/steered-t2i"))
    args = parser.parse_args()

    prompts = args.prompt or args.prompts_file.read_text(encoding="utf-8-sig").splitlines()
    prompts = [prompt for prompt in prompts if prompt.strip()]
    if not prompts:
        parser.error("provide at least one nonblank prompt")
    if args.strength and not args.vector_path:
        parser.error("--vector-path is required for nonzero strength")
    if args.steer_steps and args.target == "text":
        parser.error("text is edited once before sampling, so --steer-steps requires a visual target")
    steps = sorted(set(args.steer_steps or range(1, args.steps)))
    if args.steps < 2 or any(step < 1 or step >= args.steps for step in steps):
        parser.error("use at least two time points and visual evaluations from 1 to --steps minus 1")

    vectors = load_vectors(args.vector_path, args.layers) if args.strength else {}
    iterations = [step - 1 for step in steps]
    settings = dict(steps=args.steps, guidance=args.guidance, seed=args.seed)
    images = args.output / "images"
    images.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.jsonl"
    if manifest_path.exists():
        parser.error(f"output already exists: {manifest_path}")
    adapter = BagelAdapter()
    metadata = dict(
        **adapter.metadata(), **settings, resolution=1024, image_guidance=1.0, timestep_shift=3.0,
        vector_path=str(args.vector_path.resolve()) if vectors else None,
        strength=args.strength, target=args.target, layers=list(vectors),
        steer_steps=steps if vectors and "visual" in args.target else [],
    )
    with manifest_path.open("x", encoding="utf-8") as manifest:
        for index, prompt in enumerate(tqdm(prompts, desc="Generating images")):
            with intervention(adapter, vectors, "G", args.strength, args.target,
                              steps=args.steps, iterations=iterations):
                image = adapter.generate(prompt, **settings)
            path = images / f"{index:06d}.png"
            with path.open("xb") as file:
                image.save(file, format="PNG")
            row = dict(metadata, index=index, prompt=prompt, image=path.relative_to(args.output).as_posix())
            manifest.write(json.dumps(row) + "\n")
            manifest.flush()


if __name__ == "__main__":
    main()
