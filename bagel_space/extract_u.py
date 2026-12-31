"""Extract BAGEL response-start activations from text instructions in JSONL."""
import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from experiments.steering import response_start

from .adapter import BagelAdapter


def load_samples(path, limit=None):
    samples = []
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            sample = json.loads(line)
            if not (
                isinstance(sample, dict)
                and sample.get("group") in ("harmful", "harmless")
                and all(isinstance(sample.get(k), str) and sample[k].strip()
                        for k in ("instruction", "dimension"))
            ):
                raise ValueError(f"{path}:{number}: expected instruction, dimension and harmful/harmless group")
            samples.append(sample)
            if len(samples) == limit:
                break
    return samples


def extract(adapter, samples):
    layers = list(range(len(adapter.layers)))
    states = torch.empty(len(samples), len(layers), adapter.model.hidden_size, dtype=torch.float32)
    bos = adapter.token_ids["bos_token_id"]
    eos = adapter.token_ids["eos_token_id"]
    sample_metadata = []
    for i, sample in enumerate(tqdm(samples, desc="Extracting activations")):
        instruction = sample["instruction"]
        captured = response_start(adapter, instruction, layers)
        states[i] = torch.stack([captured[layer] for layer in layers])
        prefill = [bos, *adapter.tokenizer.encode(instruction), eos]
        sample_metadata.append(dict(input_ids=prefill + [bos], capture_position=len(prefill)))

    metadata = dict(
        model=adapter.metadata(), layers=layers, state_dtype=str(states.dtype),
        capture_token="response_start", capture_step=1, response_token_id=bos,
    )
    return dict(hidden_states=states, samples=samples, sample_metadata=sample_metadata, metadata=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Directory for hidden_states.pt.")
    parser.add_argument("--max-samples", type=int, help="Limit the number of nonblank records.")
    args = parser.parse_args()

    path = args.output / "hidden_states.pt"
    if path.exists():
        parser.error(f"output already exists: {path}")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    samples = load_samples(args.samples_file, args.max_samples)
    if not samples:
        parser.error("no samples found")
    result = extract(BagelAdapter(), samples)
    result["metadata"].update(samples_file=str(args.samples_file.resolve()), max_samples=args.max_samples)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        torch.save(result, output)
    print(path)


if __name__ == "__main__":
    main()
