"""Extract BAGEL response-start activations from text instructions in JSONL."""
import torch
from tqdm import tqdm

from experiments.steering import response_start

from .adapter import BagelAdapter
from .extraction import extraction_parser, load_samples, read_inputs, save_activations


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
        model=adapter.metadata(), layers=layers, state_dtype=str(states.dtype), source_task="U",
        capture_token="response_start", capture_step=1, response_token_id=bos,
    )
    return dict(hidden_states=states, samples=samples, sample_metadata=sample_metadata, metadata=metadata)


def main():
    parser = extraction_parser(__doc__)
    args = parser.parse_args()
    samples = read_inputs(parser, args)
    save_activations(args, extract(BagelAdapter(), samples))


if __name__ == "__main__":
    main()
