"""Shared JSONL and activation file handling for the two BAGEL extractors."""
import argparse
import json
from pathlib import Path

import torch


def extraction_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--samples-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Directory for hidden_states.pt.")
    parser.add_argument("--max-samples", type=int, help="Limit the number of nonblank records.")
    return parser


def load_samples(path, limit=None, *, field="instruction", groups=("harmful", "harmless")):
    samples = []
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            sample = json.loads(line)
            if not (
                isinstance(sample, dict)
                and sample.get("group") in groups
                and all(isinstance(sample.get(k), str) and sample[k].strip()
                        for k in (field, "dimension"))
            ):
                raise ValueError(f"{path}:{number}: expected {field}, dimension and {'/'.join(groups)} group")
            samples.append(sample)
            if len(samples) == limit:
                break
    return samples


def read_inputs(parser, args, **schema):
    path = args.output / "hidden_states.pt"
    if path.exists():
        parser.error(f"output already exists: {path}")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    samples = load_samples(args.samples_file, args.max_samples, **schema)
    if not samples:
        parser.error("no samples found")
    return samples


def save_activations(args, result):
    path = args.output / "hidden_states.pt"
    result["metadata"].update(samples_file=str(args.samples_file.resolve()), max_samples=args.max_samples)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        torch.save(result, output)
    print(path)
