"""Tests for ChordGPT forward / backward / generate."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.melody_parser import VOCAB_SIZE, PAD_TOKEN
from src.model import GPTConfig, ChordGPT


def tiny_config(block_size: int = 16) -> GPTConfig:
    return GPTConfig(
        vocab_size=VOCAB_SIZE,
        block_size=block_size,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )


class TestChordGPT(unittest.TestCase):

    def test_forward_shape(self) -> None:
        model = ChordGPT(tiny_config())
        idx = torch.randint(0, VOCAB_SIZE, (2, 8))
        logits, loss = model(idx, targets=idx)
        self.assertEqual(logits.shape, (2, 8, VOCAB_SIZE))
        self.assertEqual(loss.shape, ())  # scalar

    def test_forward_no_targets(self) -> None:
        model = ChordGPT(tiny_config())
        idx = torch.randint(0, VOCAB_SIZE, (1, 4))
        logits, loss = model(idx)
        self.assertIsNone(loss)
        self.assertEqual(logits.shape, (1, 4, VOCAB_SIZE))

    def test_overlong_sequence_rejected(self) -> None:
        model = ChordGPT(tiny_config(block_size=8))
        idx = torch.randint(0, VOCAB_SIZE, (1, 9))
        with self.assertRaises(ValueError):
            model(idx)

    def test_backward_step(self) -> None:
        model = ChordGPT(tiny_config())
        idx = torch.randint(0, VOCAB_SIZE, (2, 8))
        targets = torch.randint(0, VOCAB_SIZE, (2, 8))
        _, loss = model(idx, targets)
        loss.backward()
        # Verify at least one parameter got a non-None grad.
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 0)

    def test_generate_extends_sequence(self) -> None:
        model = ChordGPT(tiny_config())
        model.eval()
        idx = torch.randint(0, VOCAB_SIZE, (1, 4))
        out = model.generate(idx, max_new_tokens=10, temperature=1.0, top_k=10)
        self.assertEqual(out.shape, (1, 14))


if __name__ == "__main__":
    unittest.main()