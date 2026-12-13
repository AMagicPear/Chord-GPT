"""Evaluate the legacy Chord-GPT v1 checkpoint (best_unified.pt) on our unified
full-TEST (2,493 Hooktheory songs) 16th-note free-generation benchmark.

Evaluates BOTH:
  1. Realistic user mode: Krumhansl-Schmuckler key detection from melody
  2. Oracle key mode: ground-truth Hooktheory tonic
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.key_detector import detect_key
from src.melody_parser import (
    CHORD_TOKEN_OFFSET,
    CHORD_VOCAB_END,
    frames_per_bar_for_meter,
    song_to_unrolled_sequence,
)
from src.model import ChordGPT, GPTConfig
from src.tonnetz import ID_TO_QUALITY_NAME, tonnetz_untoken

from .data import FRAMES_PER_BEAT, load_or_build_split
from .metrics import evaluate_predictions, format_metrics_summary
from .vocab import CANONICAL_QUALITIES, NO_BASS_ID, NO_CHORD_ID, NUM_QUALITIES

_V1_NAME_TO_V2_QUAL = {
    "major": 0,
    "minor": 1,
    "min7": 2,
    "dom7": 3,
    "maj7": 4,
    "sus4": 5,
    "add9": 6,
    "dim": 7,
    "sus2": 8,
    "m7b5": 9,
    "min9": 11,
    "maj9": 13,
    "dim7": 18,
    "dom9": 19,
    "aug": 22,
    "other": 0,
}


def _v1_token_to_v2_cid(v1_chord_id: int, tonic: int) -> int:
    F_coord, C_coord, Q = tonnetz_untoken(v1_chord_id)
    rel_root = (F_coord * 7) % 12
    abs_root = (rel_root + tonic) % 12
    q_name = ID_TO_QUALITY_NAME[Q]
    q_v2 = _V1_NAME_TO_V2_QUAL.get(q_name, 0)
    return abs_root * NUM_QUALITIES + q_v2


@torch.no_grad()
def run_v1_eval(
    checkpoint_path: str,
    data_path: str,
    cache_dir: str,
    max_songs: int = 0,
    mode: str = "detected",  # "detected" or "oracle"
    temperature: float = 0.0,
    device_str: str = "cuda",
) -> dict[str, float]:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg_d = ckpt.get("config") or ckpt.get("model_config")
    if isinstance(cfg_d, dict):
        cfg = GPTConfig(**cfg_d)
    else:
        cfg = cfg_d
    model = ChordGPT(cfg).to(device).eval()
    sd = ckpt.get("model") or ckpt.get("model_state_dict")
    model.load_state_dict(sd)

    test_songs = load_or_build_split("test", data_path=data_path, cache_dir=cache_dir)
    if max_songs > 0:
        test_songs = test_songs[:max_songs]

    # Load raw Hooktheory melodies so v1 gets exact same inputs it was trained on
    with gzip.open(data_path, "rt", encoding="utf-8") as fh:
        raw_ht = json.load(fh)

    preds = []
    t0 = time.time()
    for idx, song in enumerate(test_songs):
        sid = song["song_id"]
        ann = raw_ht[sid]["annotations"]
        melody = ann["melody"]
        meters = ann.get("meters") or [{"beats_per_bar": 4, "beat_unit": 4}]
        bpb = int(meters[0].get("beats_per_bar", 4) or 4)
        bu = int(meters[0].get("beat_unit", 4) or 4)
        T = song["T"]
        num_beats = T / FRAMES_PER_BEAT

        if mode == "oracle":
            tonic = song["primary_tonic"]
        else:
            pitches = [60 + int(n.get("octave", 0)) * 12 + int(n["pitch_class"]) % 12 for n in melody]
            durs = [max(0.125, float(n["offset"]) - float(n["onset"])) for n in melody]
            tonic, _, _ = detect_key(pitches, durs)

        placeholder = [{
            "onset": 0.0,
            "offset": num_beats,
            "root_pitch_class": tonic,
            "root_position_intervals": [4, 3],
            "inversion": 0,
        }]
        seq = song_to_unrolled_sequence(
            melody, placeholder, num_beats,
            tonic_pitch_class=tonic,
            frames_per_bar=frames_per_bar_for_meter(bpb, bu),
        )

        # Autoregressively replace every chord slot (batched per song: fast enough on 4090)
        out_seq = list(seq)
        chord_pos = [i for i, tok in enumerate(seq) if CHORD_TOKEN_OFFSET <= tok < CHORD_VOCAB_END]
        block_size = model.config.block_size
        # Cap at 768 frames (same as v2 eval max_mel_len)
        frame_cids = []
        for pos in chord_pos[:768]:
            st = max(0, pos - block_size)
            inp = torch.tensor([out_seq[st:pos]], dtype=torch.long, device=device)
            logits, _ = model(inp)
            c_logits = logits[0, -1, CHORD_TOKEN_OFFSET:CHORD_VOCAB_END]
            if temperature <= 1e-5:
                cid_v1 = int(c_logits.argmax().item())
            else:
                probs = F.softmax(c_logits / temperature, dim=-1)
                cid_v1 = int(torch.multinomial(probs, 1).item())
            out_seq[pos] = CHORD_TOKEN_OFFSET + cid_v1
            frame_cids.append(_v1_token_to_v2_cid(cid_v1, tonic))

        arr = np.array(frame_cids, dtype=np.int32)
        if len(arr) < T:
            pad_val = arr[-1] if len(arr) > 0 else NO_CHORD_ID
            arr = np.concatenate([arr, np.full((T - len(arr),), pad_val, dtype=np.int32)])
        arr = arr[:T]
        bass = np.where(arr < NO_CHORD_ID, arr // NUM_QUALITIES, NO_BASS_ID)
        preds.append({"chord_id": arr, "chord_bass": bass})

        if (idx + 1) % 250 == 0 or (idx + 1) == len(test_songs):
            print(f"[v1-{mode}] {idx+1}/{len(test_songs)} ({time.time()-t0:.1f}s)", flush=True)

    m = evaluate_predictions(test_songs, preds, stride=1)
    print(format_metrics_summary(m, f"Chord-GPT v1 ({mode} key, temp={temperature})"))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="data_sync/best_unified.pt")
    ap.add_argument("--data-path", default="data_sync/Hooktheory.json.gz")
    ap.add_argument("--cache-dir", default="cache/v2")
    ap.add_argument("--max-songs", type=int, default=500)
    ap.add_argument("--mode", default="detected", choices=["detected", "oracle"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    m = run_v1_eval(
        args.checkpoint, args.data_path, args.cache_dir,
        max_songs=args.max_songs, mode=args.mode, temperature=args.temperature,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(m, indent=2))
