"""Export the Structured ensemble's single-pass emissions for the plugin.

The export intentionally omits padding masks. The plugin sends one exact-length
batch at a time, which avoids the data-dependent mask branch in the current
PyTorch model and keeps the ONNX graph dynamically sized in the melody axis.
The C++ decoder remains responsible for Viterbi, bass selection, and voicing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harmonizer.data import midi_to_melody_grid
from harmonizer.harmonize_cli import build_inference_batch, load_checkpoint_model
from harmonizer.timebase import midi_grid_to_notated


class StructuredOnnxWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        mel_pc: torch.Tensor,
        mel_prev_iv: torch.Tensor,
        mel_next_iv: torch.Tensor,
        scalar_feats: torch.Tensor,
        meter_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = {
            "mel_pc": mel_pc,
            "mel_prev_iv": mel_prev_iv,
            "mel_next_iv": mel_next_iv,
            "scalar_feats": scalar_feats,
            "meter_ids": meter_ids,
            "mel_pad_mask": None,
            "chord_pad_mask": None,
        }
        out = self.model.melody_outputs(batch)
        return out["chord_313_logits"], out["change_logits"], out["key_logits"]


INPUT_NAMES = ["mel_pc", "mel_prev_iv", "mel_next_iv", "scalar_feats", "meter_ids"]
OUTPUT_NAMES = ["chord_313_logits", "change_logits", "key_logits"]


def make_inputs(model: torch.nn.Module, cfg: dict, midi_path: Path) -> tuple[torch.Tensor, ...]:
    grid, notes, num_beats, meters = midi_to_melody_grid(midi_path)
    grid, _ = midi_grid_to_notated(notes, num_beats, meters)
    batch = build_inference_batch(grid, cfg["chord_stride"], torch.device("cpu"))
    return tuple(batch[name] for name in INPUT_NAMES)


def export(model_dir: Path, midi_path: Path, output: Path) -> dict[str, object]:
    model, arch, cfg = load_checkpoint_model(model_dir / "model.pt", torch.device("cpu"))
    if arch != "equiharm_structured":
        raise ValueError(f"Expected equiharm_structured, got {arch}")
    model.eval()
    args = make_inputs(model, cfg, midi_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        StructuredOnnxWrapper(model),
        args,
        str(output),
        opset_version=17,
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
        dynamic_axes={
            name: {0: "batch", 1: "mel_steps"} for name in INPUT_NAMES
        }
        | {
            "chord_313_logits": {0: "batch", 1: "chord_steps"},
            "change_logits": {0: "batch", 1: "chord_steps"},
            "key_logits": {0: "batch", 1: "chord_steps"},
        },
        do_constant_folding=True,
        dynamo=False,
    )
    def display_path(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(ROOT.resolve()))
        except ValueError:
            return str(path)

    return {
        "arch": arch,
        "source_model": display_path(model_dir / "model.pt"),
        "onnx": display_path(output),
        "onnx_bytes": output.stat().st_size,
        "input_names": INPUT_NAMES,
        "output_names": OUTPUT_NAMES,
        "dynamic_axes": True,
        "mask_inputs": False,
        "chord_stride": cfg["chord_stride"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints/equiharm-structured")
    parser.add_argument("--midi", type=Path, default=ROOT / "data/F.mid")
    parser.add_argument("--output", type=Path, default=ROOT / "plugin/assets/equiharm_structured.onnx")
    args = parser.parse_args()
    result = export(args.model_dir, args.midi, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
