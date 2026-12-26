"""Export golden parity fixtures from Python (ONNX + Viterbi + DP Voicing) for C++ CTest."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harmonizer.data import FRAMES_PER_BEAT, midi_to_melody_grid
from harmonizer.structured_decode import StructuredDecodeConfig, viterbi_path
from harmonizer.timebase import clip_events_to_source, midi_grid_to_notated
from harmonizer.vocab import CHORD_CHROMA_MATRIX, NUM_QUALITIES, chord_to_symbol
from harmonizer.voicing import grid_to_chord_events, voice_chord_progression


def log_softmax_np(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=-1, keepdims=True))


def decode_from_onnx(
    chord_313_logits: np.ndarray,
    change_logits: np.ndarray,
    key_logits: np.ndarray,
    mel_pc: np.ndarray,
    cfg: StructuredDecodeConfig,
    prior: np.ndarray,
    stride: int = 2,
    locked_mask: np.ndarray | None = None,
    locked_chord_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    lp = log_softmax_np(chord_313_logits.astype(np.float32))
    change = change_logits.astype(np.float32) - np.float32(np.log(3.0))

    if cfg.melody_weight:
        chroma = np.asarray(CHORD_CHROMA_MATRIX, dtype=np.float32)
        for i in range(lp.shape[0]):
            notes = mel_pc[i * stride : (i + 1) * stride]
            notes = notes[notes < 12]
            if len(notes):
                lp[i] += cfg.melody_weight * chroma[:, notes].mean(axis=-1)

    path = viterbi_path(
        lp,
        change,
        cfg=cfg,
        prior=prior,
        locked_mask=locked_mask,
        locked_chord_ids=locked_chord_ids,
    )
    key_probs = np.exp(log_softmax_np(key_logits.astype(np.float32)))
    inferred_key = int(np.argmax(key_probs.mean(axis=0)))
    return path, inferred_key


def write_fixture_bin(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a simple deterministic binary container for C++ parity testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"CGPF")
        f.write(struct.pack("<I", len(arrays)))
        for name, arr in arrays.items():
            raw = np.ascontiguousarray(arr)
            name_b = name.encode("utf-8")
            dtype_code = {
                np.dtype("float32"): 1,
                np.dtype("int64"): 2,
                np.dtype("int32"): 3,
                np.dtype("uint8"): 4,
            }[raw.dtype]
            f.write(struct.pack("<I", len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<II", dtype_code, raw.ndim))
            for d in raw.shape:
                f.write(struct.pack("<Q", d))
            data_bytes = raw.tobytes()
            f.write(struct.pack("<Q", len(data_bytes)))
            f.write(data_bytes)


def main() -> None:
    assets_dir = ROOT / "plugin/assets"
    fixtures_dir = ROOT / "plugin/tests/fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    cfg = StructuredDecodeConfig(**json.loads((assets_dir / "decoder.json").read_text()))
    prior = np.load(assets_dir / "transition_prior.npy")
    session = ort.InferenceSession(str(assets_dir / "equiharm_structured.onnx"), providers=["CPUExecutionProvider"])

    test_cases = [
        ("F", ROOT / "data/F.mid"),
        ("DD", ROOT / "data/DD.mid"),
        ("green", ROOT / "data/green.mid"),
        ("nansan", ROOT / "data/我去看看南三装修得怎么样了.mid"),
    ]

    manifest = []
    for tag, midi_path in test_cases:
        grid, notes, num_beats, meters = midi_to_melody_grid(midi_path)
        notated_grid, clock = midi_grid_to_notated(notes, num_beats, meters)
        stride = 2
        Tm = max(stride, (notated_grid["T"] // stride) * stride)

        mel_pc = notated_grid["mel_pc"][:Tm].astype(np.int64)
        mel_prev_iv = notated_grid["mel_prev_iv"][:Tm].astype(np.int64)
        mel_next_iv = notated_grid["mel_next_iv"][:Tm].astype(np.int64)
        scalar_feats = notated_grid["scalar_feats"][:Tm].astype(np.float32)
        meter_ids = notated_grid["meter_ids"][:Tm].astype(np.int64)

        chord_logits, change_logits, key_logits = session.run(
            None,
            {
                "mel_pc": mel_pc[None, :],
                "mel_prev_iv": mel_prev_iv[None, :],
                "mel_next_iv": mel_next_iv[None, :],
                "scalar_feats": scalar_feats[None, :, :],
                "meter_ids": meter_ids[None, :],
            },
        )
        chord_logits = chord_logits[0].astype(np.float32)
        change_logits = change_logits[0].astype(np.float32)
        key_logits = key_logits[0].astype(np.float32)

        # 1. Unlocked decode
        path, inferred_key = decode_from_onnx(
            chord_logits, change_logits, key_logits, mel_pc, cfg, prior, stride=stride
        )
        bass = np.where(path < 312, path // NUM_QUALITIES, 12).astype(np.int32)
        onset = np.zeros_like(path, dtype=np.uint8)
        onset[0] = 1 if path[0] < 312 else 0
        onset[1:] = ((path[1:] != path[:-1]) & (path[1:] < 312)).astype(np.uint8)

        events = grid_to_chord_events(path, bass, onset, stride=stride, frames_per_beat=FRAMES_PER_BEAT)
        for ev in events:
            ev.onset_beat = clock.notated_to_quarter(ev.onset_beat)
            ev.offset_beat = clock.notated_to_quarter(ev.offset_beat)
        events, source_end = clip_events_to_source(events, midi_path)
        voiced = voice_chord_progression(events, melody_notes=notes)

        # 2. Locked decode: lock a middle chord span to a deliberately different chord (e.g. Eb maj7 = 3*26 + 4 = 82)
        Tc = len(path)
        locked_mask = np.zeros(Tc, dtype=np.uint8)
        locked_ids = np.zeros(Tc, dtype=np.int32)
        lock_start = min(max(0, Tc // 3), max(0, Tc - 4))
        lock_end = min(Tc, lock_start + 4)
        target_cid = 3 * 26 + 4  # D#maj7 / Ebmaj7
        locked_mask[lock_start:lock_end] = 1
        locked_ids[lock_start:lock_end] = target_cid

        locked_path, _ = decode_from_onnx(
            chord_logits,
            change_logits,
            key_logits,
            mel_pc,
            cfg,
            prior,
            stride=stride,
            locked_mask=locked_mask.astype(bool),
            locked_chord_ids=locked_ids.astype(np.int64),
        )

        # Pack voiced notes as flat arrays for exact verification
        ev_onsets = np.array([vc[0].onset_beat for vc in voiced], dtype=np.float32)
        ev_offsets = np.array([vc[0].offset_beat for vc in voiced], dtype=np.float32)
        ev_cids = np.array([vc[0].chord_id for vc in voiced], dtype=np.int32)
        ev_bass = np.array([vc[1] for vc in voiced], dtype=np.int32)
        upper_counts = np.array([len(vc[2]) for vc in voiced], dtype=np.int32)
        upper_flat = np.array([p for vc in voiced for p in vc[2]], dtype=np.int32)

        bin_path = fixtures_dir / f"{tag}.bin"
        write_fixture_bin(
            bin_path,
            {
                "mel_pc": mel_pc,
                "mel_prev_iv": mel_prev_iv,
                "mel_next_iv": mel_next_iv,
                "scalar_feats": scalar_feats,
                "meter_ids": meter_ids,
                "chord_313_logits": chord_logits,
                "change_logits": change_logits,
                "key_logits": key_logits,
                "viterbi_path": path.astype(np.int32),
                "locked_mask": locked_mask,
                "locked_chord_ids": locked_ids,
                "locked_viterbi_path": locked_path.astype(np.int32),
                "ev_onsets": ev_onsets,
                "ev_offsets": ev_offsets,
                "ev_cids": ev_cids,
                "ev_bass": ev_bass,
                "upper_counts": upper_counts,
                "upper_flat": upper_flat,
            },
        )

        manifest.append(
            {
                "tag": tag,
                "midi_path": str(midi_path.relative_to(ROOT)),
                "fixture_bin": str(bin_path.relative_to(ROOT)),
                "num_quarters": float(num_beats),
                "source_end_quarters": float(source_end),
                "T_notated_aligned": int(Tm),
                "Tc": int(Tc),
                "inferred_key": int(inferred_key),
                "num_events": len(voiced),
                "sample_chords": [chord_to_symbol(vc[0].chord_id, vc[0].bass_pc) for vc in voiced[:8]],
            }
        )

    (fixtures_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {len(manifest)} parity fixtures to {fixtures_dir}")
    for row in manifest:
        print(f"  {row['tag']}: Tm={row['T_notated_aligned']}, Tc={row['Tc']}, events={row['num_events']}, key={row['inferred_key']}, chords={row['sample_chords']}")


if __name__ == "__main__":
    main()
