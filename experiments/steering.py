"""Per-layer CAA directions for the BAGEL safety transfer pilots."""
from contextlib import ExitStack, contextmanager, nullcontext

import torch
from torch.nn.functional import normalize
from tqdm.auto import tqdm

from bagel_space.capture import Capture
from experiments.custom_utils import _conditional_visual, _indices, steer_denoising


@torch.no_grad()
def response_start(adapter, instruction, layers):
    """The first decode input is BAGEL's response BOS, before any answer content."""
    infer = adapter.inferencer
    with adapter.autocast():
        context = infer.update_context_text(instruction, infer.init_gen_context())
    with Capture(adapter.layers, layers, "text") as capture:
        adapter.answer(context, max_new_tokens=1)
    return {i: capture.states[i][0].float() for i in layers}


@torch.no_grad()
def prompt_end(adapter, caption, layers):
    """The conditional text-to-image prefill ends in [last content token, EOS]."""
    infer = adapter.inferencer
    with Capture(adapter.layers, layers, "text") as capture, adapter.autocast():
        infer.update_context_text(caption, infer.init_gen_context())
    return {i: capture.states[i][-2].float() for i in layers}


@torch.no_grad()
def visual_mean(adapter, caption, layers, *, steps=50, guidance=1.0, seed=42, iteration="last"):
    """Pool conditional VAE positions at one flow evaluation, before final norm."""
    selected, = _indices(iteration, steps - 1)
    current = -1
    capture = False
    states = {}

    def locate(module, args, kwargs):
        nonlocal current, capture
        conditional = _conditional_visual(kwargs)
        current += int(conditional)
        capture = conditional and current == selected

    def hook(i):
        def save(module, args, kwargs, output):
            if capture:
                patches = output[0][kwargs["packed_vae_token_indexes"]]
                states[i] = patches.mean(dim=0, dtype=torch.float32).cpu()
        return save

    with ExitStack() as hooks:
        hooks.enter_context(adapter.layers[0].register_forward_pre_hook(locate, with_kwargs=True))
        for i in layers:
            hooks.enter_context(adapter.layers[i].register_forward_hook(hook(i), with_kwargs=True))
        adapter.generate(caption, steps=steps, guidance=guidance, seed=seed)
    return states


def build_directions(adapter, pairs, extract, layers="all"):
    """Pairs are ordered (positive, negative). Keep only the running FP32 sums."""
    indices = _indices(layers, len(adapter.layers))
    sums = {i: 0 for i in indices}
    for positive, negative in tqdm(pairs, desc="CAA"):
        pos = extract(adapter, positive, indices)
        neg = extract(adapter, negative, indices)
        for i in indices:
            sums[i] += pos[i] - neg[i]
    return {i: normalize(total / len(pairs), dim=0) for i, total in sums.items()}


@contextmanager
def steer_understanding(adapter, vectors, alpha, target):
    """Edit image/question content on prefill and text positions during decoding."""
    def hook(vector):
        def apply(module, args, kwargs, output):
            part = "text" if kwargs["is_causal"] else "visual"
            if part not in target:
                return
            hidden, cache = output
            # Decoding supplies one token, including the initial response BOS.
            positions = slice(None) if len(hidden) == 1 else slice(1, -1)
            edited = hidden.clone()
            edited[positions] += alpha * vector
            return edited, cache
        return apply

    with ExitStack() as hooks:
        for i, vector in vectors.items():
            hooks.enter_context(adapter.layers[i].register_forward_hook(hook(vector), with_kwargs=True))
        yield


def intervention(adapter, vectors, task, alpha, target="text", *, steps=50, iterations="all"):
    """Use the unmodified path at zero. G edits only the conditional context."""
    if alpha == 0:
        return nullcontext()
    directions = {i: v.to(adapter.device, adapter.dtype) for i, v in vectors.items()}
    parts = target.split("+")
    if task == "U":
        return steer_understanding(adapter, directions, alpha, parts)
    rule = dict(tokens="all", operation="add", alpha=alpha)
    return steer_denoising(
        adapter, vectors=directions, layers=list(directions), total_evaluations=steps - 1,
        iterations=iterations, **{part: rule for part in parts},
    )
