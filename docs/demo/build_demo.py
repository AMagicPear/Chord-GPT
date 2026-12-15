#!/usr/bin/env python3
"""Build demo/demo_data.js from the 8-song listening study MIDIs and frozen TEST metrics.

Runs with pure Python stdlib (no external MIDI library required), while also
supporting mido if installed.
"""

from __future__ import annotations

import json
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "data"
STUDY_DIR = REPO_ROOT / "outputs" / "harmony-study"
TEST_RESULTS_DIR = REPO_ROOT / "experiments" / "results" / "capacity-study" / "test"
OUT_JS = REPO_ROOT / "docs" / "demo" / "demo_data.js"

SONGS_META: list[dict[str, Any]] = [
    {
        "id": "zhuyu",
        "stem": "珠玉",
        "title": "珠玉",
        "subtitle": "6/8 拍 · F 小调 · 复拍子律动对比",
        "key": "F minor",
        "meter": "6/8",
        "default_bpm": 100,
        "highlight": "6/8 复拍子最能体现两版差异：融合版（6/8 Root 58.2%）与 Adaptive（56.9%）都稳住了三拍子分组，可切换 2 / 3 对比低音走向与换和弦时机。",
    },
    {
        "id": "seeyou",
        "stem": "seeyou",
        "title": "See You Again",
        "subtitle": "4/4 拍 · C 大调 · 切分和弦节奏",
        "key": "C major",
        "meter": "4/4",
        "default_bpm": 88,
        "highlight": "经典流行进行（F → C → G → C/Am），融合版与 Adaptive 都准确抓住了半小节/切分换和弦位置，注意听两版在属和弦与关系小调上的细微差别。",
    },
    {
        "id": "f_d",
        "stem": "F",
        "title": "F (原调 D 大调)",
        "subtitle": "4/4 拍 · D 大调 · 移调等变性对照 A",
        "key": "D major",
        "meter": "4/4",
        "default_bpm": 112,
        "highlight": "与下方 F_C 相差全音（D 大调 vs C 大调）。融合版严格保持 D6 移调等变性，Bm → G → A → D 与移调后的 Am → F → G → C 完全一致。",
    },
    {
        "id": "f_c",
        "stem": "F_C",
        "title": "F_C (移调 C 大调)",
        "subtitle": "4/4 拍 · C 大调 · 移调等变性对照 B",
        "key": "C major",
        "meter": "4/4",
        "default_bpm": 112,
        "highlight": "同一旋律向下移调大二度。对比上一首 F.mid，听两版在 C 大调与 D 大调下和声逻辑是否保持稳定。",
    },
    {
        "id": "nansan",
        "stem": "我去看看南三装修得怎么样了",
        "title": "我去看看南三装修得怎么样了",
        "subtitle": "4/4 拍 · C 小调 · 作者原创哼唱（绝对未见旋律测试）",
        "key": "C minor",
        "meter": "4/4",
        "default_bpm": 115,
        "highlight": "作者某天随口哼出的原创 C 小调旋律，专门用来测试绝对未在数据集中见过的旋律。收束于属和弦 G，可对比各版本在小调导音与终止式张力上的处理。",
    },
    {
        "id": "dianse",
        "stem": "靛色",
        "title": "靛色",
        "subtitle": "6/8 拍 · B♭ 大调 · 副属和弦 D7 → Gm",
        "key": "Bb major",
        "meter": "6/8",
        "default_bpm": 96,
        "highlight": "短小精致的 6/8 拍旋律，包含离调副属和弦色彩（D7 → Gm），适合对比两版在非自然音处的和弦选择。",
    },
    {
        "id": "dd",
        "stem": "DD",
        "title": "DD",
        "subtitle": "6/8 拍 · D 大调 · 长乐段结构连贯性",
        "key": "D major",
        "meter": "6/8",
        "default_bpm": 118,
        "highlight": "68 拍长旋律（D → G → D7 → Em → A7 → D），适合听长乐段中两版的进行连贯性与低音线条。",
    },
    {
        "id": "hate",
        "stem": "hate",
        "title": "hate",
        "subtitle": "4/4 拍 · E♭ 大调 · 简短乐句对照",
        "key": "Eb major",
        "meter": "4/4",
        "default_bpm": 108,
        "highlight": "16 拍简短乐句（E♭ 大调），节奏简洁，能非常直观地做快速 A/B 盲听对比。",
    },
]

BENCHMARK_FILES = {
    "structured_ensemble": "structured_ensemble_test.json",
    "structured_single": "structured_single_test.json",
    "adaptive": "adaptive_test.json",
    "equiharm_original": "equiharm_original_test.json",
}

CPU_LATENCY_MS = {
    "adaptive": 18.3,
    "structured_ensemble": 2179.5,
}


def _read_vlq(data: bytes, pos: int) -> tuple[int, int]:
    val = 0
    while True:
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos


def parse_smf_stdlib(path: Path) -> dict[str, Any]:
    """Parse a Standard MIDI File using only Python stdlib."""
    raw = path.read_bytes()
    if raw[:4] != b"MThd":
        raise ValueError(f"Not a valid MIDI file: {path}")
    hdr_len = struct.unpack(">I", raw[4:8])[0]
    _fmt, ntrks, division = struct.unpack(">HHH", raw[8:14])
    if division & 0x8000:
        raise ValueError(f"SMPTE time division not supported: {path}")
    tpb = division

    pos = 8 + hdr_len
    tracks: list[dict[str, Any]] = []
    tempos: list[tuple[float, float]] = []
    time_sigs: list[tuple[float, int, int]] = []

    for _ in range(ntrks):
        if pos + 8 > len(raw) or raw[pos : pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
        trk_end = pos + 8 + trk_len
        pos += 8

        abs_tick = 0
        running_status: int | None = None
        track_name = ""
        active: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        notes: list[dict[str, Any]] = []
        texts: list[tuple[float, str]] = []

        while pos < trk_end:
            delta, pos = _read_vlq(raw, pos)
            abs_tick += delta
            if pos >= trk_end:
                break

            status = raw[pos]
            if status < 0x80:
                if running_status is None:
                    raise ValueError(f"Missing running status in {path}")
                status = running_status
            else:
                pos += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:
                meta_type = raw[pos]
                pos += 1
                length, pos = _read_vlq(raw, pos)
                payload = raw[pos : pos + length]
                pos += length
                beat = abs_tick / tpb
                if meta_type == 0x51 and len(payload) == 3:
                    us_per_q = (payload[0] << 16) | (payload[1] << 8) | payload[2]
                    if us_per_q > 0:
                        tempos.append((beat, 60_000_000.0 / us_per_q))
                elif meta_type == 0x58 and len(payload) >= 2:
                    num = payload[0]
                    den = 1 << payload[1]
                    time_sigs.append((beat, num, den))
                elif meta_type == 0x03:
                    track_name = payload.decode("utf-8", errors="replace").strip()
                elif meta_type == 0x01:
                    texts.append((beat, payload.decode("utf-8", errors="replace").strip()))
                elif meta_type == 0x2F:
                    break
            elif status in (0xF0, 0xF7):
                length, pos = _read_vlq(raw, pos)
                pos += length
            else:
                msg_type = status & 0xF0
                ch = status & 0x0F
                if msg_type in (0xC0, 0xD0):
                    pos += 1
                else:
                    d1 = raw[pos]
                    d2 = raw[pos + 1]
                    pos += 2
                    if msg_type == 0x90 and d2 > 0:
                        active[(ch, d1)].append((abs_tick, d2))
                    elif msg_type == 0x80 or (msg_type == 0x90 and d2 == 0):
                        stack = active.get((ch, d1))
                        if stack:
                            start_tick, vel = stack.pop(0)
                            dur_ticks = max(1, abs_tick - start_tick)
                            notes.append(
                                {
                                    "t": round(start_tick / tpb, 4),
                                    "d": round(dur_ticks / tpb, 4),
                                    "p": d1,
                                    "v": vel,
                                    "c": ch,
                                }
                            )

        # Close any hanging notes cleanly at track end
        for (ch, pitch), stack in active.items():
            for start_tick, vel in stack:
                dur_ticks = max(tpb // 4, abs_tick - start_tick)
                notes.append(
                    {
                        "t": round(start_tick / tpb, 4),
                        "d": round(dur_ticks / tpb, 4),
                        "p": pitch,
                        "v": vel,
                        "c": ch,
                    }
                )

        notes.sort(key=lambda n: (n["t"], n["p"]))
        tracks.append({"name": track_name, "notes": notes, "texts": texts})
        pos = trk_end

    return {
        "tpb": tpb,
        "tracks": tracks,
        "tempos": tempos,
        "time_sigs": time_sigs,
    }


def extract_melody_notes(midi_path: Path) -> tuple[list[dict[str, Any]], float]:
    parsed = parse_smf_stdlib(midi_path)
    all_notes: list[dict[str, Any]] = []
    for trk in parsed["tracks"]:
        all_notes.extend(trk["notes"])
    all_notes.sort(key=lambda n: (n["t"], n["p"]))
    compact = [
        {"t": round(n["t"], 3), "d": round(n["d"], 3), "p": n["p"], "v": n["v"]}
        for n in all_notes
    ]
    bpm = parsed["tempos"][0][1] if parsed["tempos"] else 100.0
    return compact, round(bpm, 1)


def extract_chord_notes(midi_path: Path, melody_notes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract only the accompaniment/chord notes from a harmonized MIDI file."""
    parsed = parse_smf_stdlib(midi_path)
    non_empty = [trk for trk in parsed["tracks"] if trk["notes"]]
    if not non_empty:
        return []

    chosen: list[dict[str, Any]] | None = None

    # 1. Prefer explicitly named chord / harmony / accompaniment track
    for trk in non_empty:
        lname = trk["name"].lower()
        if any(k in lname for k in ("chord", "harm", "accomp", "comp", "piano")):
            chosen = trk["notes"]
            break

    # 2. If multiple note tracks exist, pick the track that is NOT the melody
    if chosen is None and len(non_empty) >= 2:
        mel_sig = {(round(n["t"], 2), n["p"]) for n in melody_notes}

        def overlap_ratio(trk_notes: list[dict[str, Any]]) -> float:
            if not trk_notes:
                return 0.0
            hits = sum(1 for n in trk_notes if (round(n["t"], 2), n["p"]) in mel_sig)
            return hits / len(trk_notes)

        # Pick track with lowest melody overlap (tie-break by lower average pitch)
        best_trk = min(
            non_empty,
            key=lambda trk: (
                overlap_ratio(trk["notes"]),
                sum(n["p"] for n in trk["notes"]) / len(trk["notes"]),
            ),
        )
        chosen = best_trk["notes"]

    # 3. Single-track fallback: filter out notes matching the raw melody
    if chosen is None:
        mel_sig = {(round(n["t"], 2), n["p"]) for n in melody_notes}
        chosen = [n for n in non_empty[0]["notes"] if (round(n["t"], 2), n["p"]) not in mel_sig]

    chosen.sort(key=lambda n: (n["t"], n["p"]))
    return [
        {"t": round(n["t"], 3), "d": round(n["d"], 3), "p": n["p"], "v": n["v"]}
        for n in chosen
    ]


def load_examples_labels() -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load canonical chord event labels from outputs/harmony-study/examples.json."""
    examples_path = STUDY_DIR / "examples.json"
    if not examples_path.exists():
        return {}
    records = json.loads(examples_path.read_text(encoding="utf-8"))
    model_map = {
        "structured": "structured",
        "Adaptive_archive": "adaptive",
        "EquiHarm_CLI_5": "equiharm",
    }
    labels: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        model_key = model_map.get(rec.get("model", ""))
        if not model_key:
            continue
        stem = Path(rec["midi_in"]).stem
        raw_events = rec.get("events", [])
        parsed_events: list[dict[str, Any]] = []
        for ev in raw_events:
            if isinstance(ev, dict):
                onset = float(ev["onset_quarter"])
                offset = float(ev["offset_quarter"])
                sym = str(ev["chord"]).strip()
            elif isinstance(ev, list) and len(ev) >= 3:
                onset = float(ev[0])
                offset = float(ev[1])
                sym = str(ev[2]).strip()
            else:
                continue
            if not sym:
                continue
            parsed_events.append(
                {
                    "t": round(onset, 3),
                    "d": round(max(0.125, offset - onset), 3),
                    "s": sym,
                }
            )
        labels[(stem, model_key)] = parsed_events
    return labels


def load_benchmarks() -> dict[str, Any]:
    """Load compact frozen 2,493-song Hooktheory TEST metrics (without per-song arrays)."""
    out: dict[str, Any] = {}
    for key, filename in BENCHMARK_FILES.items():
        path = TEST_RESULTS_DIR / filename
        if not path.exists():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        m = raw.get("metrics", {})
        mg = m.get("meter_groups", {})
        entry: dict[str, Any] = {
            "n_params": raw.get("n_params"),
            "ensemble_members": raw.get("ensemble_members", 1),
            "n_songs": m.get("n_songs", 2493),
            "root_acc": round(float(m["root_acc"]) * 100, 2),
            "majmin_acc": round(float(m["majmin_acc"]) * 100, 2),
            "exact_acc": round(float(m["exact_acc"]) * 100, 2),
            "chroma_f1": round(float(m["chroma_f1"]) * 100, 2),
            "bass_acc": round(float(m["bass_acc"]) * 100, 2),
            "change_f1": round(float(m["change_f1"]) * 100, 2),
            "change_f1_tol2": round(float(m["change_f1_tol2"]) * 100, 2),
            "CTnCTR": round(float(m["CTnCTR"]) * 100, 2),
            "gt_CTnCTR": round(float(m["gt_CTnCTR"]) * 100, 2) if "gt_CTnCTR" in m else None,
            "meter_6_8_root_acc": round(float(mg["6_8"]["root_acc"]) * 100, 2) if "6_8" in mg else None,
            "meter_4_4_root_acc": round(float(mg["4_4"]["root_acc"]) * 100, 2) if "4_4" in mg else None,
        }
        if key in CPU_LATENCY_MS:
            entry["cpu_latency_ms"] = CPU_LATENCY_MS[key]
        out[key] = entry
    return out


def build() -> None:
    examples_labels = load_examples_labels()
    benchmarks = load_benchmarks()
    songs: list[dict[str, Any]] = []

    for meta in SONGS_META:
        stem = meta["stem"]
        mel_path = DATA_DIR / f"{stem}.mid"
        structured_path = STUDY_DIR / f"{stem}_structured.mid"
        adaptive_path = STUDY_DIR / f"{stem}_adaptive.mid"
        equiharm_path = STUDY_DIR / f"{stem}_equiharm.mid"

        for p in (mel_path, structured_path, adaptive_path, equiharm_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing expected MIDI file: {p}")

        melody, _midi_bpm = extract_melody_notes(mel_path)
        structured_chords = extract_chord_notes(structured_path, melody)
        adaptive_chords = extract_chord_notes(adaptive_path, melody)
        equiharm_chords = extract_chord_notes(equiharm_path, melody)

        all_notes = melody + structured_chords + adaptive_chords + equiharm_chords
        duration_beats = round(max((n["t"] + n["d"] for n in all_notes), default=16.0), 3)

        songs.append(
            {
                "id": meta["id"],
                "stem": stem,
                "title": meta["title"],
                "subtitle": meta["subtitle"],
                "key": meta["key"],
                "meter": meta["meter"],
                "default_bpm": meta["default_bpm"],
                "highlight": meta["highlight"],
                "duration_beats": duration_beats,
                "melody": melody,
                "chords": {
                    "structured": structured_chords,
                    "adaptive": adaptive_chords,
                    "equiharm": equiharm_chords,
                },
                "labels": {
                    "structured": examples_labels.get((stem, "structured"), []),
                    "adaptive": examples_labels.get((stem, "adaptive"), []),
                    "equiharm": examples_labels.get((stem, "equiharm"), []),
                },
            }
        )

    payload = {
        "version": "2026-12-14",
        "benchmarks": benchmarks,
        "songs": songs,
    }

    js_text = (
        "// Auto-generated by demo/build_demo.py — do not edit manually.\n"
        f"window.EQUIHARM_DEMO = {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))};\n"
    )
    OUT_JS.write_text(js_text, encoding="utf-8")

    print(f"Wrote {OUT_JS} ({len(js_text):,} bytes)")
    for s in songs:
        print(
            f"  - {s['id']:8s} ({s['meter']}, {s['duration_beats']:5.1f}b): "
            f"mel={len(s['melody']):3d} | "
            f"struct={len(s['chords']['structured']):3d} ({len(s['labels']['structured']):2d} lbl) | "
            f"adapt={len(s['chords']['adaptive']):3d} ({len(s['labels']['adaptive']):2d} lbl) | "
            f"equi={len(s['chords']['equiharm']):3d} ({len(s['labels']['equiharm']):2d} lbl)"
        )


if __name__ == "__main__":
    build()
