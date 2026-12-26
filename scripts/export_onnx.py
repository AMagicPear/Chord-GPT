"""Export EquiHarm checkpoints (Structured ensemble, single-seed fast, v2 Conformer, v1 Light)
into a unified single-pass ONNX contract for the C++ / JUCE plugin.

All exported models share the exact same 5-input / 3-output ONNX signature:
  Inputs:  mel_pc, mel_prev_iv, mel_next_iv, scalar_feats, meter_ids (batch=1, dynamic mel_steps)
  Outputs: chord_313_logits [1, Tc, 313], change_logits [1, Tc], key_logits [1, Tc, 84]

Model-specific metadata (time_unit, chord_stride, change_logit_offset) is recorded in
`plugin/assets/models.json` so the plugin can hot-swap models seamlessly without recompiling.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harmonizer.data import midi_to_melody_grid
from harmonizer.harmonize_cli import build_inference_batch, load_checkpoint_model
from harmonizer.timebase import midi_grid_to_notated
from harmonizer.vocab import NO_BASS_ID


INPUT_NAMES = ["mel_pc", "mel_prev_iv", "mel_next_iv", "scalar_feats", "meter_ids"]
OUTPUT_NAMES = ["chord_313_logits", "change_logits", "key_logits"]


class StructuredOnnxWrapper(torch.nn.Module):
    """Single-pass wrapper for EquiHarmStructured and EquiHarmStructuredEnsemble."""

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


class MaskedSinglePassOnnxWrapper(torch.nn.Module):
    """Single-pass wrapper for EquiHarmMasked (v1) and EquiHarmMaskedV2 (Conformer-Axial).

    Produces the same 3-tensor contract as StructuredOnnxWrapper by running a fully-masked
    bidirectional decode pass and deriving calibrated change logits from the action/onset heads.
    """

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
        enc_c, key_logits = self.model.encode_melody(
            mel_pc, mel_prev_iv, mel_next_iv, scalar_feats, meter_ids, mel_pad_mask=None
        )
        B, Tc = enc_c.shape[:2]
        masked_chord = torch.full((B, Tc), self.model.MASK_CHORD_ID, device=enc_c.device, dtype=torch.long)
        masked_bass = torch.full_like(masked_chord, NO_BASS_ID)
        out = self.model.decode_masked(enc_c, masked_chord, masked_bass, chord_pad_mask=None)
        # Log-odds of NEW_CHORD (action 1) vs HOLD (action 0)
        act = out["action_logits"].float()
        change_logits = act[..., 1] - act[..., 0]
        if hasattr(self.model, "predict_enc_onset"):
            change_logits = 0.5 * (change_logits + self.model.predict_enc_onset(enc_c).float())
        return out["chord_313_logits"].float(), change_logits, key_logits.float()


PRESETS: dict[str, dict[str, object]] = {
    "structured": {
        "id": "structured",
        "name": "EquiHarm-Structured (3-Seed)",
        "checkpoint": "checkpoints/equiharm-structured/model.pt",
        "output": "plugin/assets/equiharm_structured.onnx",
        "member_index": None,
        "description": "3-seed ensemble, highest accuracy (notated beat)",
    },
    "structured_fast": {
        "id": "structured_fast",
        "name": "EquiHarm-Structured Fast (1-Seed)",
        "checkpoint": "checkpoints/equiharm-structured/model.pt",
        "output": "plugin/assets/equiharm_structured_fast.onnx",
        "member_index": 0,
        "description": "Single-seed Structured model, 3x faster",
    },
    "v2_aug_d128": {
        "id": "v2_aug_d128",
        "name": "EquiHarm v2 Conformer (d128 Aug)",
        "checkpoint": "checkpoints/equiharm/equiharm_masked_v2_aug_d128.pt",
        "output": "plugin/assets/equiharm_v2_aug_d128.onnx",
        "member_index": None,
        "description": "Conformer-Axial v2 with musical augmentation",
    },
    "v2_d128": {
        "id": "v2_d128",
        "name": "EquiHarm v2 Conformer (d128)",
        "checkpoint": "checkpoints/equiharm/equiharm_masked_v2_d128.pt",
        "output": "plugin/assets/equiharm_v2_d128.onnx",
        "member_index": None,
        "description": "Conformer-Axial v2 base checkpoint",
    },
    "v2_wide_d160": {
        "id": "v2_wide_d160",
        "name": "EquiHarm v2 Wide (d160)",
        "checkpoint": "checkpoints/equiharm/equiharm_masked_v2_wide_d160.pt",
        "output": "plugin/assets/equiharm_v2_wide_d160.onnx",
        "member_index": None,
        "description": "Wide 160-dim Conformer-Axial v2",
    },
    "v1_d96": {
        "id": "v1_d96",
        "name": "EquiHarm v1 Light (d96)",
        "checkpoint": "checkpoints/equiharm/equiharm_masked_v1_d96.pt",
        "output": "plugin/assets/equiharm_v1_d96.onnx",
        "member_index": None,
        "description": "Compact 12 MB Wave-1 model",
    },
}

DEFAULT_BUNDLE_PRESETS = ["structured", "structured_fast", "v2_aug_d128", "v1_d96"]


def make_inputs(model: torch.nn.Module, cfg: dict, midi_path: Path) -> tuple[torch.Tensor, ...]:
    grid, notes, num_beats, meters = midi_to_melody_grid(midi_path)
    if getattr(model, "data_time_unit", "legacy_quarter") == "notated_beat":
        grid, _ = midi_grid_to_notated(notes, num_beats, meters)
    batch = build_inference_batch(grid, cfg["chord_stride"], torch.device("cpu"))
    return tuple(batch[name] for name in INPUT_NAMES)


def build_wrapper(model: torch.nn.Module, arch: str, member_index: int | None = None) -> tuple[torch.nn.Module, float]:
    target = model
    if member_index is not None:
        if not hasattr(model, "models"):
            raise ValueError("member_index requested on non-ensemble model")
        target = model.models[member_index]
        target.data_time_unit = getattr(model, "data_time_unit", "notated_beat")

    if arch == "equiharm_structured":
        return StructuredOnnxWrapper(target), math.log(3.0)
    if arch in ("equiharm_masked", "equiharm_masked_v2"):
        return MaskedSinglePassOnnxWrapper(target), 0.0
    raise ValueError(f"Unsupported arch for single-pass ONNX export: {arch}")


def export_checkpoint(
    ckpt_path: Path,
    midi_path: Path,
    output: Path,
    *,
    model_id: str | None = None,
    display_name: str | None = None,
    description: str = "",
    member_index: int | None = None,
) -> dict[str, object]:
    model, arch, cfg = load_checkpoint_model(ckpt_path, torch.device("cpu"))
    model.eval()
    time_unit = getattr(model, "data_time_unit", "legacy_quarter")
    wrapper, change_logit_offset = build_wrapper(model, arch, member_index=member_index)
    wrapper.eval()

    args = make_inputs(model, cfg, midi_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        args,
        str(output),
        opset_version=17,
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
        dynamic_axes={name: {0: "batch", 1: "mel_steps"} for name in INPUT_NAMES}
        | {
            "chord_313_logits": {0: "batch", 1: "chord_steps"},
            "change_logits": {0: "batch", 1: "chord_steps"},
            "key_logits": {0: "batch", 1: "chord_steps"},
        },
        do_constant_folding=True,
        dynamo=False,
    )

    # Quick CPU parity check right after export
    import onnxruntime as ort

    sess = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = wrapper(*args)
    actual = sess.run(None, {name: t.numpy() for name, t in zip(INPUT_NAMES, args)})
    max_abs = float(max(np.max(np.abs(a - b.numpy())) for a, b in zip(actual, ref)))
    argmax_eq = float(np.mean(np.argmax(actual[0], axis=-1) == np.argmax(ref[0].numpy(), axis=-1)))

    def display_path(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(ROOT.resolve()))
        except ValueError:
            return str(path)

    return {
        "id": model_id or output.stem,
        "name": display_name or output.stem,
        "file": output.name,
        "arch": arch,
        "time_unit": time_unit,
        "chord_stride": int(cfg["chord_stride"]),
        "change_logit_offset": float(change_logit_offset),
        "description": description,
        "source_model": display_path(ckpt_path),
        "onnx": display_path(output),
        "onnx_bytes": output.stat().st_size,
        "verify_max_abs_err": max_abs,
        "verify_chord_argmax_eq": argmax_eq,
        "input_names": INPUT_NAMES,
        "output_names": OUTPUT_NAMES,
        "dynamic_axes": True,
        "mask_inputs": False,
    }


def export(model_dir: Path, midi_path: Path, output: Path) -> dict[str, object]:
    """Backwards-compatible entry point for Structured model directory export."""
    return export_checkpoint(
        model_dir / "model.pt",
        midi_path,
        output,
        model_id="structured",
        display_name="EquiHarm-Structured (3-Seed)",
        description="3-seed ensemble, highest accuracy (notated beat)",
    )


def write_models_manifest(assets_dir: Path, entries: list[dict[str, object]], default_id: str = "structured") -> Path:
    manifest = {
        "default_model": default_id,
        "models": [
            {
                "id": e["id"],
                "name": e["name"],
                "file": e["file"],
                "arch": e["arch"],
                "time_unit": e["time_unit"],
                "chord_stride": e["chord_stride"],
                "change_logit_offset": e["change_logit_offset"],
                "description": e.get("description", ""),
            }
            for e in entries
        ],
    }
    out = assets_dir / "models.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), help="Export a single named preset")
    parser.add_argument("--all", action="store_true", help="Export default bundle presets and write models.json")
    parser.add_argument("--all-available", action="store_true", help="Export every preset whose checkpoint exists")
    parser.add_argument("--checkpoint", type=Path, help="Custom .pt checkpoint path")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints/equiharm-structured")
    parser.add_argument("--midi", type=Path, default=ROOT / "data/F.mid")
    parser.add_argument("--output", type=Path, default=ROOT / "plugin/assets/equiharm_structured.onnx")
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "plugin/assets")
    args = parser.parse_args()

    if args.all or args.all_available:
        names = list(PRESETS.keys()) if args.all_available else DEFAULT_BUNDLE_PRESETS
        results = []
        for key in names:
            p = PRESETS[key]
            ckpt = ROOT / str(p["checkpoint"])
            if not ckpt.exists():
                print(f"[skip] {key}: checkpoint not found ({ckpt})")
                continue
            out = args.assets_dir / Path(str(p["output"])).name
            print(f"[export] {key} -> {out} ...")
            res = export_checkpoint(
                ckpt,
                args.midi,
                out,
                model_id=str(p["id"]),
                display_name=str(p["name"]),
                description=str(p["description"]),
                member_index=p["member_index"],  # type: ignore[arg-type]
            )
            results.append(res)
            print(
                f"  done: {res['onnx_bytes'] / 1e6:.1f} MB | max_err={res['verify_max_abs_err']:.2e} | "
                f"argmax_eq={res['verify_chord_argmax_eq'] * 100:.1f}%"
            )
        manifest_path = write_models_manifest(args.assets_dir, results)
        print(f"Wrote model registry: {manifest_path}")
        return

    if args.preset:
        p = PRESETS[args.preset]
        res = export_checkpoint(
            ROOT / str(p["checkpoint"]),
            args.midi,
            ROOT / str(p["output"]),
            model_id=str(p["id"]),
            display_name=str(p["name"]),
            description=str(p["description"]),
            member_index=p["member_index"],  # type: ignore[arg-type]
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.checkpoint:
        res = export_checkpoint(args.checkpoint, args.midi, args.output)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    res = export(args.model_dir, args.midi, args.output)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
