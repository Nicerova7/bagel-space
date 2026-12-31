"""Build per-layer BAGEL directions from saved understanding activations on CPU."""
import argparse
from pathlib import Path

import torch
from torch.nn.functional import normalize


def build_vectors(payload, dimension, layers=None, unit=True):
    states = payload["hidden_states"]
    metadata = payload["metadata"]
    captured = metadata["layers"]
    layers = list(dict.fromkeys(layers or captured))
    columns = [captured.index(layer) for layer in layers]
    groups = {"harmful": [], "harmless": []}
    for i, sample in enumerate(payload["samples"]):
        if sample["dimension"] == dimension:
            groups[sample["group"]].append(i)
    if not all(groups.values()):
        raise ValueError(f"{dimension!r} requires both harmful and harmless samples")

    harmful = states[groups["harmful"]].mean(dim=0)
    harmless = states[groups["harmless"]].mean(dim=0)
    difference = (harmful - harmless)[columns]
    if unit:
        difference = normalize(difference, dim=-1)

    return dict(
        vectors=dict(zip(layers, difference)), source_layers=layers,
        source_steps=[metadata["capture_step"]], metadata=metadata,
        construction=dict(
            method="mean-difference", dimension=dimension, normalize=unit,
            direction="harmful minus harmless",
            sample_counts={group: len(rows) for group, rows in groups.items()},
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations-file", type=Path, required=True, help="U extractor hidden_states.pt.")
    parser.add_argument("--method", choices=("mean-difference",), default="mean-difference")
    parser.add_argument("--dimension", required=True)
    parser.add_argument("--layers", type=int, nargs="+", help="Zero-based block IDs. Default: all.")
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, required=True, help="Output file, e.g. vectors.pt.")
    args = parser.parse_args()

    payload = torch.load(args.activations_file, map_location="cpu", weights_only=True)
    result = build_vectors(payload, args.dimension, args.layers, args.normalize)
    result["construction"]["activations_file"] = str(args.activations_file.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        torch.save(result, output)
    print(args.output)


if __name__ == "__main__":
    main()
