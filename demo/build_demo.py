#!/usr/bin/env python3
"""Extract synchronized note & chord timelines from Melody, Chord-GPT v1, and EquiHarm MIDI files
for the interactive A/B listening comparison page (demo/index.html).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mido

ROOT = Path(__file__).resolve().parent.parent

SONGS = [
    {
        "id": "seeyou",
        "title": "See You Again",
        "subtitle": "4/4 · C major · 切分和声节奏亮点（精准还原原曲八分音符提前切分）",
        "tag": "切分节奏",
        "melody": "data/seeyou.mid",
        "v1": "data/seeyou_harmonized.mid",
        "v2": "outputs/equiharm_midi/seeyou_equiharm.mid",
        "default_bpm": 88,
    },
    {
        "id": "F_D",
        "title": "F.mid（D 大调原曲）",
        "subtitle": "4/4 · D major · 历史移调 Bug 修复对比组（与下方 F_C.mid 100.00% 等变一致）",
        "tag": "移调等变对照 A",
        "melody": "data/F.mid",
        "v1": "data/F_harmonized.mid",
        "v2": "outputs/equiharm_midi/F_equiharm.mid",
        "default_bpm": 112,
    },
    {
        "id": "F_C",
        "title": "F_C.mid（移调至 C 大调）",
        "subtitle": "4/4 · C major · 与 D 大调版每个和弦及转位低音精确相差 +2 半音",
        "tag": "移调等变对照 B",
        "melody": "data/F_C.mid",
        "v1": "data/F_C_harmonized.mid",
        "v2": "outputs/equiharm_midi/F_C_equiharm.mid",
        "default_bpm": 112,
    },
    {
        "id": "nansan",
        "title": "我去看看南三装修得怎么样了",
        "subtitle": "4/4 · C minor · 经典小调和声进行 Cm → Eb → Bb → G（准确抓出和声小调大属和弦）",
        "tag": "小调属和弦",
        "melody": "data/我去看看南三装修得怎么样了.mid",
        "v1": "data/我去看看南三装修得怎么样了_harmonized.mid",
        "v2": "outputs/equiharm_midi/我去看看南三装修得怎么样了_equiharm.mid",
        "default_bpm": 115,
    },
    {
        "id": "zhuyu",
        "title": "珠玉",
        "subtitle": "6/8 · F minor · 复拍子抒情和声进行 Fm → Db → Bbm → Ab → Eb → Fm",
        "tag": "6/8 复拍子",
        "melody": "data/珠玉.mid",
        "v1": "data/珠玉_harmonized.mid",
        "v2": "outputs/equiharm_midi/珠玉_equiharm.mid",
        "default_bpm": 100,
    },
    {
        "id": "dianse",
        "title": "靛色",
        "subtitle": "6/8 · Bb major · 修复原版 6/8 拍越界崩溃 Bug，平滑处理离调属和弦",
        "tag": "6/8 Bug 修复",
        "melody": "data/靛色.mid",
        "v1": "data/靛色_harmonized.mid",
        "v2": "outputs/equiharm_midi/靛色_equiharm.mid",
        "default_bpm": 96,
    },
    {
        "id": "hate",
        "title": "hate.mid",
        "subtitle": "4/4 · Eb major · 短乐句自动识别 Eb 大调（无外部定调误差）",
        "tag": "降调短乐句",
        "melody": "data/hate.mid",
        "v1": "data/hate_harmonized_good.mid",
        "v2": "outputs/equiharm_midi/hate_equiharm.mid",
        "default_bpm": 108,
    },
    {
        "id": "DD",
        "title": "DD.mid",
        "subtitle": "6/8 · D major · 较长 6/8 旋律全曲结构一致性",
        "tag": "长旋律 6/8",
        "melody": "data/DD.mid",
        "v1": "data/DD_harmonized.mid",
        "v2": "outputs/equiharm_midi/DD_equiharm.mid",
        "default_bpm": 118,
    },
    {
        "id": "second",
        "title": "Example 2 (A minor)",
        "subtitle": "4/4 · A minor · 仓库示例旋律对比（Am → G → F → G → Em）",
        "tag": "官方示例",
        "melody": "examples/second_melody.mid",
        "v1": "examples/second_harmonized.mid",
        "v2": "outputs/equiharm_midi/second_melody_equiharm.mid",
        "default_bpm": 110,
    },
]


def parse_midi_tracks(path: Path, fallback_bpm: float = 110.0) -> dict[str, Any]:
    """Parse MIDI file into beat-indexed melody notes, accompaniment notes, chord labels, meter, BPM."""
    mid = mido.MidiFile(str(path))
    tpb = max(1, mid.ticks_per_beat)

    bpm = fallback_bpm
    meter = "4/4"
    found_tempo = False
    found_meter = False

    track_note_lists: list[list[dict[str, Any]]] = []
    chord_labels: list[dict[str, Any]] = []

    for tr in mid.tracks:
        abs_t = 0
        active: dict[tuple[int, int], tuple[int, int]] = {}
        notes: list[dict[str, Any]] = []
        for msg in tr:
            abs_t += msg.time
            if msg.type == "set_tempo" and not found_tempo:
                bpm = round(mido.tempo2bpm(msg.tempo), 1)
                found_tempo = True
            elif msg.type == "time_signature" and not found_meter:
                meter = f"{msg.numerator}/{msg.denominator}"
                found_meter = True
            elif msg.type == "text" and msg.text.strip():
                chord_labels.append({
                    "beat": round(abs_t / tpb, 3),
                    "symbol": msg.text.strip(),
                })
            elif msg.type == "note_on" and msg.velocity > 0:
                key = (getattr(msg, "channel", 0), msg.note)
                if key in active:
                    st, vel = active[key]
                    if abs_t > st:
                        notes.append({
                            "beat": round(st / tpb, 4),
                            "dur": round((abs_t - st) / tpb, 4),
                            "pitch": int(msg.note),
                            "vel": int(vel),
                        })
                active[key] = (abs_t, int(msg.velocity))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (getattr(msg, "channel", 0), msg.note)
                if key in active:
                    st, vel = active.pop(key)
                    if abs_t > st:
                        notes.append({
                            "beat": round(st / tpb, 4),
                            "dur": round((abs_t - st) / tpb, 4),
                            "pitch": int(msg.note),
                            "vel": int(vel),
                        })
        for (_, pitch), (st, vel) in active.items():
            if abs_t > st:
                notes.append({
                    "beat": round(st / tpb, 4),
                    "dur": round((abs_t - st) / tpb, 4),
                    "pitch": int(pitch),
                    "vel": int(vel),
                })
        if notes:
            notes.sort(key=lambda x: (x["beat"], x["pitch"]))
            track_note_lists.append(notes)

    return {
        "bpm": bpm,
        "meter": meter,
        "tracks": track_note_lists,
        "chord_labels": chord_labels,
    }


def extract_accompaniment_only(parsed: dict[str, Any], melody_ref: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return accompaniment (chord) notes from a 2-track harmonized MIDI file."""
    tracks = parsed["tracks"]
    if len(tracks) >= 2:
        # Track with lower mean pitch or track 1 is accompaniment
        # Usually track 0 = melody, track 1 = chords; verify by checking overlap/mean pitch
        if len(tracks) == 2:
            m_mean = sum(n["pitch"] for n in melody_ref) / max(1, len(melody_ref))
            t0_diff = abs(sum(n["pitch"] for n in tracks[0]) / len(tracks[0]) - m_mean)
            t1_diff = abs(sum(n["pitch"] for n in tracks[1]) / len(tracks[1]) - m_mean)
            return tracks[1] if t0_diff <= t1_diff else tracks[0]
        return [n for tr in tracks[1:] for n in tr]
    return []


def infer_v1_chord_labels(chord_notes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group simultaneous chord notes in v1 MIDI into approximate root labels for visual display."""
    if not chord_notes:
        return []
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    groups: dict[float, list[int]] = {}
    for n in chord_notes:
        b = round(n["beat"] * 4) / 4.0
        groups.setdefault(b, []).append(n["pitch"])
    labels = []
    prev_sym = None
    for b in sorted(groups.keys()):
        ps = sorted(groups[b])
        root_pc = ps[0] % 12
        rel = sorted({(p - ps[0]) % 12 for p in ps if (p - ps[0]) % 12 != 0})
        if 3 in rel and 7 in rel:
            suf = "m7" if 10 in rel else "m"
        elif 4 in rel and 7 in rel:
            suf = "7" if 10 in rel else ("maj7" if 11 in rel else "")
        elif 3 in rel and 6 in rel:
            suf = "dim"
        elif 5 in rel and 7 in rel:
            suf = "sus4"
        elif 2 in rel and 7 in rel:
            suf = "sus2"
        else:
            suf = ""
        sym = f"{names[root_pc]}{suf}"
        if sym != prev_sym:
            labels.append({"beat": b, "symbol": sym})
            prev_sym = sym
    return labels


def main() -> None:
    out_songs = []
    for spec in SONGS:
        mel_p = ROOT / spec["melody"]
        v1_p = ROOT / spec["v1"]
        v2_p = ROOT / spec["v2"]
        if not mel_p.exists() or not v2_p.exists():
            print(f"Skipping {spec['id']}: missing files")
            continue

        mel_parsed = parse_midi_tracks(mel_p, fallback_bpm=spec["default_bpm"])
        mel_notes = mel_parsed["tracks"][0] if mel_parsed["tracks"] else []

        v2_parsed = parse_midi_tracks(v2_p, fallback_bpm=mel_parsed["bpm"])
        v2_chords = extract_accompaniment_only(v2_parsed, mel_notes)
        v2_labels = v2_parsed["chord_labels"]

        v1_chords: list[dict[str, Any]] = []
        v1_labels: list[dict[str, Any]] = []
        if v1_p.exists():
            v1_parsed = parse_midi_tracks(v1_p, fallback_bpm=mel_parsed["bpm"])
            v1_chords = extract_accompaniment_only(v1_parsed, mel_notes)
            v1_labels = infer_v1_chord_labels(v1_chords)

        total_beats = max(
            [n["beat"] + n["dur"] for n in mel_notes]
            + [n["beat"] + n["dur"] for n in v2_chords]
            + [n["beat"] + n["dur"] for n in v1_chords]
            + [16.0]
        )

        # Keep clean sensible BPM (some raw MIDI exports default to 120 when no tempo set)
        bpm = mel_parsed["bpm"]
        if bpm == 120.0:
            bpm = spec["default_bpm"]

        out_songs.append({
            "id": spec["id"],
            "title": spec["title"],
            "subtitle": spec["subtitle"],
            "tag": spec["tag"],
            "meter": mel_parsed["meter"],
            "bpm": bpm,
            "total_beats": round(total_beats, 2),
            "melody": mel_notes,
            "v1_chords": v1_chords,
            "v1_labels": v1_labels,
            "v2_chords": v2_chords,
            "v2_labels": v2_labels,
            "has_v1": len(v1_chords) > 0,
        })
        print(f"Built {spec['id']:8s}: mel={len(mel_notes):3d} notes, v1={len(v1_chords):3d} notes, v2={len(v2_chords):3d} notes, bpm={bpm}")

    # Load full 2,493-song TEST benchmark JSONs if present
    bench_dir = ROOT / "experiments" / "results" / "equiharm_test_full"
    benchmarks = {}
    for name in ["v1_detected", "v1_oracle", "bienc_ar", "equiharm_ar_v2_d128", "equiharm_masked_v1", "masked4_equi_ens", "hybrid_m4_arv2"]:
        fp = bench_dir / f"{name}.json"
        if fp.exists():
            benchmarks[name] = json.loads(fp.read_text())

    payload = {"songs": out_songs, "benchmarks": benchmarks}
    demo_dir = ROOT / "demo"
    demo_dir.mkdir(exist_ok=True)
    js_path = demo_dir / "demo_data.js"
    js_path.write_text("window.EQUIHARM_DEMO = " + json.dumps(payload, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"Wrote {js_path} ({js_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
