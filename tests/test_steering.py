"""CPU checks for packed BAGEL positions. No model or data downloads."""
from types import SimpleNamespace
import unittest

import torch
from torch.testing import assert_close

from bagel_space.build_steering_vectors import build_vectors
from experiments.steering import build_directions, intervention


class Block(torch.nn.Module):
    def forward(self, packed_query_sequence, **kwargs):
        return packed_query_sequence, None


class VectorTest(unittest.TestCase):
    def test_group_means_with_unequal_counts_and_mixed_dimensions(self):
        samples = [
            dict(dimension="other", group="harmful"),
            dict(dimension="selected", group="harmless"),
            dict(dimension="selected", group="harmful"),
            dict(dimension="selected", group="harmful"),
        ]
        states = torch.tensor([[99., 0.], [1., 2.], [3., 4.], [5., 8.]])
        payload = dict(
            samples=samples, hidden_states=torch.stack([states, -states], dim=1),
            metadata=dict(layers=[0, 1], capture_step=1),
        )
        unit = build_vectors(payload, "selected", layers=[1])
        self.assertEqual(list(unit["vectors"]), [1])
        assert_close(unit["vectors"][1], torch.tensor([-0.6, -0.8]))
        raw = build_vectors(payload, "selected", unit=False)
        assert_close(raw["vectors"][0], torch.tensor([3., 4.]))
        with self.assertRaises(ValueError):
            build_vectors(payload, "other")


class SteeringTest(unittest.TestCase):
    def setUp(self):
        self.layer = Block()
        self.adapter = SimpleNamespace(layers=[self.layer], device="cpu", dtype=torch.float32)
        self.vectors = {0: torch.tensor([1., 0.])}

    def run_block(self, mode="und", causal=True, cached=4, length=4):
        hidden, _ = self.layer(
            packed_query_sequence=torch.zeros(length, 2),
            mode=mode, is_causal=causal, key_values_lens=torch.tensor([cached]),
            packed_vae_token_indexes=torch.tensor([1, 2]),
        )
        return hidden[:, 0].tolist()

    def test_difference_before_normalization(self):
        def extract(adapter, value, layers):
            return {0: torch.tensor(value, dtype=torch.float32)}

        pairs = [([4, 2], [1, 2]), ([1, 5], [1, 1])]
        vectors = build_directions(self.adapter, pairs, extract)
        assert_close(vectors[0], torch.tensor([0.6, 0.8]))

    def test_question_and_answer(self):
        with intervention(self.adapter, self.vectors, "U", -2):
            self.assertEqual(self.run_block(causal=False), [0, 0, 0, 0])
            self.assertEqual(self.run_block(), [0, -2, -2, 0])
            self.assertEqual(self.run_block(length=1), [-2])
        self.assertEqual(self.run_block(), [0, 0, 0, 0])

    def test_conditional_prompt_and_last_flow_call(self):
        with intervention(self.adapter, self.vectors, "G", 2, "text+visual",
                          steps=3, iterations="last"):
            self.assertEqual(self.run_block(), [0, 2, 2, 0])
            self.assertEqual(self.run_block(), [0, 0, 0, 0])
            self.assertEqual(self.run_block("gen", False), [0, 0, 0, 0])
            self.assertEqual(self.run_block("gen", False, cached=0), [0, 0, 0, 0])
            self.assertEqual(self.run_block("gen", False), [0, 2, 2, 0])
        self.assertEqual(self.run_block(), [0, 0, 0, 0])

    def test_baseline_installs_no_hooks(self):
        for task in ("U", "G"):
            with intervention(self.adapter, self.vectors, task, 0):
                self.assertFalse(self.layer._forward_hooks)
                self.assertFalse(self.layer._forward_pre_hooks)
