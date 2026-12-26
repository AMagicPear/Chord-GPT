"""Compare the exported Structured ONNX graph with PyTorch on real MIDI inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harmonizer.data import midi_to_melody_grid
from harmonizer.harmonize_cli import build_inference_batch, load_checkpoint_model
from harmonizer.timebase import midi_grid_to_notated
from scripts.export_onnx import INPUT_NAMES, StructuredOnnxWrapper


def verify(model_dir: Path, onnx_path: Path, midi_paths: list[Path]) -> dict[str, object]:
    model, _, cfg = load_checkpoint_model(model_dir / "model.pt", torch.device("cpu"))
    model.eval()
    wrapper = StructuredOnnxWrapper(model)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rows = []
    for midi_path in midi_paths:
        grid, notes, num_beats, meters = midi_to_melody_grid(midi_path)
        grid, _ = midi_grid_to_notated(notes, num_beats, meters)
        batch = build_inference_batch(grid, cfg["chord_stride"], torch.device("cpu"))
        args = tuple(batch[name] for name in INPUT_NAMES)
        with torch.no_grad():
            reference = wrapper(*args)
        feed = {name: batch[name].numpy() for name in INPUT_NAMES}
        actual = session.run(None, feed)
        errors = [
            {
                "max_abs": float(np.max(np.abs(a - b.numpy()))),
                "mean_abs": float(np.mean(np.abs(a - b.numpy()))),
                "argmax_equal": float(np.mean(np.argmax(a, axis=-1) == np.argmax(b.numpy(), axis=-1))),
            }
            for a, b in zip(actual, reference)
        ]
        rows.append({"midi": str(midi_path), "shapes": [list(x.shape) for x in actual], "errors": errors})
    max_error = max(row["errors"][i]["max_abs"] for row in rows for i in range(3))
    return {"onnx": str(onnx_path), "max_abs_error": max_error, "samples": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints/equiharm-structured")
    parser.add_argument("--onnx", type=Path, default=ROOT / "plugin/assets/equiharm_structured.onnx")
    parser.add_argument(
        "midi",
        nargs="*",
        type=Path,
        default=[ROOT / "data/F.mid", ROOT / "data/DD.mid", ROOT / "data/green.mid"],
    )
    args = parser.parse_args()
    result = verify(args.model_dir, args.onnx, args.midi)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["max_abs_error"] >= 1e-5:
        raise SystemExit("ONNX parity gate failed")


if __name__ == "__main__":
    main()
