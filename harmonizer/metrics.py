"""Comprehensive, rigorous MIR & musicality evaluation suite for melody harmonization.

All predictions are evaluated against the native Hooktheory grid (four frames
per notated beat, which is a sixteenth note in 4/4 and a thirty-second in 6/8)
in TRUE FREE-GENERATION mode (zero teacher forcing!).

Metrics implemented:
  Reference-based (against Hooktheory GT on exact 16th-note frames):
    - root_acc: exact root pitch-class accuracy (frame-level & song-macro)
    - majmin_acc: root + coarse triad family (maj/min/dim/aug/sus/power) accuracy
    - exact_acc: exact (root, 26-class quality) accuracy
    - chroma_f1: per-frame Dice/F1 between predicted chord chroma and exact GT chroma
    - bass_acc: exact bass pitch-class accuracy (measures inversions & bass lines)
    - hr_f1_exact / hr_f1_tol2: harmonic-rhythm chord-onset boundary F1
      (exact 16th-note and +-2 sixteenth / 8th-note tolerance)
    - chord_changes_per_bar: harmonic rhythm density (vs GT)

  Reference-free musicality (Yeh et al., MTHarmonizer / ISMIR standard):
    - CTnCTR: Chord Tone to Non-Chord Tone Ratio (melody-chord fit)
    - PCS: Pitch Consonance Score (melody vs chord intervals)
    - MCTD: Melody-Chord Tonal Distance (Harte 6D tonal centroid space)
    - CHE: Chord Histogram Entropy (harmonic variety per song)
    - CC: Chord Coverage (unique chords per song)
    - CTD: Chord Tonal Distance between consecutive distinct chords
    - trans_jsd: JSD of relative chord-root motion bigrams vs GT
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .vocab import (
    CHORD_CHROMA_MATRIX,
    NO_BASS_ID,
    NO_CHORD_ID,
    NO_ROOT_ID,
    NUM_QUALITIES,
    QUALITY_TO_TRIAD_ID,
)

# Precompute Harte (2006) 6D Tonal Centroid projection matrix Phi [6, 12]
# Maps a 12-dim chroma vector to (r1*sin/cos fifths, r2*sin/cos minor thirds, r3*sin/cos major thirds)
_R1, _R2, _R3 = 1.0, 1.0, 0.5
_PHI = np.zeros((6, 12), dtype=np.float64)
for _l in range(12):
    _PHI[0, _l] = _R1 * math.sin(_l * 7.0 * math.pi / 6.0)
    _PHI[1, _l] = _R1 * math.cos(_l * 7.0 * math.pi / 6.0)
    _PHI[2, _l] = _R2 * math.sin(_l * 3.0 * math.pi / 2.0)
    _PHI[3, _l] = _R2 * math.cos(_l * 3.0 * math.pi / 2.0)
    _PHI[4, _l] = _R3 * math.sin(_l * 2.0 * math.pi / 3.0)
    _PHI[5, _l] = _R3 * math.cos(_l * 2.0 * math.pi / 3.0)

_CHROMA_TABLE = np.array(CHORD_CHROMA_MATRIX, dtype=np.float64)  # [313, 12]
_TRIAD_TABLE = np.array(list(QUALITY_TO_TRIAD_ID) + [-1], dtype=np.int32)

# Pitch consonance lookup table for interval d = (mel_pc - chord_pc) % 12
# Following Yeh et al. (2021):
#   0 (unison/octave), 3 (m3), 4 (M3), 7 (P5), 8 (m6), 9 (M6) -> +1
#   5 (P4) -> 0
#   1 (m2), 2 (M2), 6 (TT), 10 (m7), 11 (M7) -> -1
_CONSONANCE_LUT = np.array(
    [1.0, -1.0, -1.0, 1.0, 1.0, 0.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0],
    dtype=np.float64,
)


def chroma_to_tonal_centroid(chroma: np.ndarray) -> np.ndarray:
    """Project [..., 12] chroma vectors to [..., 6] Harte tonal centroids."""
    s = chroma.sum(axis=-1, keepdims=True)
    normed = np.divide(chroma, np.maximum(s, 1e-8))
    return normed @ _PHI.T


def upsample_predictions_to_16th(
    pred_cid: np.ndarray,
    pred_bass: np.ndarray,
    pred_onset: np.ndarray,
    target_T: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upsample stride-aligned chord predictions back to exact 16th-note length target_T."""
    if stride == 1:
        cid = pred_cid[:target_T]
        bass = pred_bass[:target_T]
        onset = pred_onset[:target_T]
    else:
        cid = np.repeat(pred_cid, stride)[:target_T]
        bass = np.repeat(pred_bass, stride)[:target_T]
        onset = np.zeros((len(pred_onset) * stride,), dtype=np.int8)
        onset[0::stride] = pred_onset
        onset = onset[:target_T]

    if len(cid) < target_T:
        pad = target_T - len(cid)
        last_c = cid[-1] if len(cid) > 0 else NO_CHORD_ID
        last_b = bass[-1] if len(bass) > 0 else NO_BASS_ID
        cid = np.concatenate([cid, np.full((pad,), last_c, dtype=cid.dtype)])
        bass = np.concatenate([bass, np.full((pad,), last_b, dtype=bass.dtype)])
        onset = np.concatenate([onset, np.zeros((pad,), dtype=onset.dtype)])
    return cid, bass, onset


def _boundary_f1(pred_onsets: np.ndarray, gt_onsets: np.ndarray, tol: int = 0) -> tuple[int, int, int]:
    """Return (tp, n_pred, n_gt) for chord onset boundaries within +-tol 16th-note frames."""
    p_idx = np.flatnonzero(pred_onsets > 0)
    g_idx = np.flatnonzero(gt_onsets > 0)
    if len(p_idx) == 0 or len(g_idx) == 0:
        return 0, len(p_idx), len(g_idx)

    # Greedy one-to-one matching (sorted pointers)
    tp = 0
    gi = 0
    for p in p_idx:
        while gi < len(g_idx) and g_idx[gi] < p - tol:
            gi += 1
        if gi < len(g_idx) and abs(int(g_idx[gi]) - int(p)) <= tol:
            tp += 1
            gi += 1
    return tp, len(p_idx), len(g_idx)


def compute_song_musicality(
    mel_pc: np.ndarray,
    chord_id: np.ndarray,
    chord_onset: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute reference-free musical quality metrics for a single song."""
    T = len(mel_pc)
    valid = (chord_id >= 0) & (chord_id < NO_CHORD_ID)
    mel_active = (mel_pc >= 0) & (mel_pc < 12)
    both = valid & mel_active

    # 1. CTnCTR, PCS, MCTD
    ctnctr = np.nan
    pcs_score = np.nan
    mctd = np.nan

    if both.any():
        m_pcs = mel_pc[both].astype(np.int32)
        c_ids = chord_id[both].astype(np.int32)
        c_chromas = _CHROMA_TABLE[c_ids]  # [N, 12]

        # Is melody pitch class a chord tone?
        is_ct = c_chromas[np.arange(len(m_pcs)), m_pcs] > 0.5
        n_ct = float(is_ct.sum())
        n_nct = float((~is_ct).sum())

        # Passing / proper non-chord tones (stepwise resolution to a chord tone within +-2 frames)
        # Approximate using melody frames where next distinct melody note is within 2 semitones & a chord tone
        n_p = 0.0
        nct_indices = np.flatnonzero(both)[~is_ct]
        for idx in nct_indices:
            mp = int(mel_pc[idx])
            # Look ahead up to 4 frames (1 beat) for next distinct note
            for fwd in range(idx + 1, min(T, idx + 5)):
                if mel_pc[fwd] < 12 and mel_pc[fwd] != mp:
                    step = min((int(mel_pc[fwd]) - mp) % 12, (mp - int(mel_pc[fwd])) % 12)
                    if step <= 2 and chord_id[fwd] < NO_CHORD_ID:
                        if _CHROMA_TABLE[chord_id[fwd], mel_pc[fwd]] > 0.5:
                            n_p += 1.0
                    break
        ctnctr = (n_ct + n_p) / max(1.0, n_ct + n_nct)

        # PCS: average consonance of melody note against all pitch classes in the chord
        diffs = (m_pcs[:, None] - np.arange(12)[None, :]) % 12  # [N, 12]
        cons_mat = _CONSONANCE_LUT[diffs]  # [N, 12]
        denom = np.maximum(c_chromas.sum(axis=-1), 1.0)
        pcs_score = float(((cons_mat * c_chromas).sum(axis=-1) / denom).mean())

        # MCTD: Euclidean distance in 6D tonal centroid space
        m_chroma = np.zeros((len(m_pcs), 12), dtype=np.float64)
        m_chroma[np.arange(len(m_pcs)), m_pcs] = 1.0
        mc = chroma_to_tonal_centroid(m_chroma)
        cc = chroma_to_tonal_centroid(c_chromas)
        mctd = float(np.linalg.norm(mc - cc, axis=-1).mean())

    # 2. Extract distinct chord event sequence for CHE, CC, CTD, root transitions
    events: list[int] = []
    if chord_onset is not None:
        for t in range(T):
            if chord_id[t] < NO_CHORD_ID and (chord_onset[t] > 0 or not events or (t > 0 and chord_id[t] != chord_id[t - 1])):
                events.append(int(chord_id[t]))
    else:
        for t in range(T):
            if chord_id[t] < NO_CHORD_ID and (not events or chord_id[t] != events[-1]):
                events.append(int(chord_id[t]))

    # Distinct consecutive chords for CTD & transitions
    distinct_seq: list[int] = []
    for c in events:
        if not distinct_seq or c != distinct_seq[-1]:
            distinct_seq.append(c)

    if events:
        _, counts = np.unique(events, return_counts=True)
        probs = counts / counts.sum()
        che = float(-(probs * np.log(probs + 1e-12)).sum())
        cc = float(len(counts))
    else:
        che = 0.0
        cc = 0.0

    ctd = np.nan
    root_diffs: list[int] = []
    if len(distinct_seq) >= 2:
        ev_chromas = _CHROMA_TABLE[np.array(distinct_seq, dtype=np.int32)]
        ev_tc = chroma_to_tonal_centroid(ev_chromas)
        ctd = float(np.linalg.norm(ev_tc[1:] - ev_tc[:-1], axis=-1).mean())
        roots = [c // NUM_QUALITIES for c in distinct_seq]
        root_diffs = [(roots[i + 1] - roots[i]) % 12 for i in range(len(roots) - 1)]

    return {
        "CTnCTR": ctnctr,
        "PCS": pcs_score,
        "MCTD": mctd,
        "CHE": che,
        "CC": cc,
        "CTD": ctd,
        "n_events": len(events),
        "n_distinct_changes": max(0, len(distinct_seq) - 1),
        "root_diffs": root_diffs,
    }


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = p / max(1e-12, p.sum())
    q = q / max(1e-12, q.sum())
    m = 0.5 * (p + q)
    kl_pm = np.sum(np.where(p > 0, p * np.log((p + 1e-12) / (m + 1e-12)), 0.0))
    kl_qm = np.sum(np.where(q > 0, q * np.log((q + 1e-12) / (m + 1e-12)), 0.0))
    return float(0.5 * (kl_pm + kl_qm))


def evaluate_predictions(
    songs: list[dict[str, Any]],
    predictions: list[dict[str, np.ndarray]],
    stride: int = 1,
) -> dict[str, float]:
    """Evaluate a list of per-song predictions against exact 16th-note ground truth.

    Each element of `predictions` is a dict with:
      - chord_id: [L_c] int array
      - chord_bass: [L_c] int array (optional; defaults to root)
      - chord_onset: [L_c] int8 array (optional; inferred from chord changes)
    """
    assert len(songs) == len(predictions)

    tot_frames = 0
    tot_root_ok = 0
    tot_majmin_ok = 0
    tot_exact_ok = 0
    tot_bass_ok = 0
    tot_chroma_f1 = 0.0

    song_root_accs: list[float] = []
    song_majmin_accs: list[float] = []
    song_exact_accs: list[float] = []
    song_bass_accs: list[float] = []
    song_chroma_f1s: list[float] = []

    tp_ex, np_ex, ng_ex = 0, 0, 0
    tp_t2, np_t2, ng_t2 = 0, 0, 0
    tot_bars = 0.0
    tot_pred_changes = 0
    tot_gt_changes = 0

    pred_mus: dict[str, list[float]] = {k: [] for k in ("CTnCTR", "PCS", "MCTD", "CHE", "CC", "CTD")}
    gt_mus: dict[str, list[float]] = {k: [] for k in ("CTnCTR", "PCS", "MCTD", "CHE", "CC", "CTD")}

    pred_diff_hist = np.zeros((12,), dtype=np.float64)
    gt_diff_hist = np.zeros((12,), dtype=np.float64)
    pred_bigram = np.zeros((12, 12), dtype=np.float64)
    gt_bigram = np.zeros((12, 12), dtype=np.float64)

    for song, pred in zip(songs, predictions):
        T = song["T"]
        p_cid = np.asarray(pred["chord_id"], dtype=np.int32)
        if "chord_bass" in pred and pred["chord_bass"] is not None:
            p_bass = np.asarray(pred["chord_bass"], dtype=np.int32)
        else:
            p_bass = np.where(p_cid < NO_CHORD_ID, p_cid // NUM_QUALITIES, NO_BASS_ID)
        if "chord_onset" in pred and pred["chord_onset"] is not None:
            p_on = np.asarray(pred["chord_onset"], dtype=np.int8)
        else:
            p_on = np.zeros_like(p_cid, dtype=np.int8)
            if len(p_cid) > 0 and p_cid[0] < NO_CHORD_ID:
                p_on[0] = 1
            if len(p_cid) > 1:
                p_on[1:] = ((p_cid[1:] != p_cid[:-1]) & (p_cid[1:] < NO_CHORD_ID)).astype(np.int8)

        p_cid, p_bass, p_on = upsample_predictions_to_16th(p_cid, p_bass, p_on, T, stride)

        g_cid = song["chord_id"].astype(np.int32)
        g_root = song["chord_root"].astype(np.int32)
        g_qual = song["chord_qual"].astype(np.int32)
        g_bass = song["chord_bass"].astype(np.int32)
        g_chroma = song["chord_chroma"].astype(np.float64)
        g_on = song["chord_onset"].astype(np.int8)

        # Evaluate accuracy on frames where GT has an active chord
        valid = g_cid < NO_CHORD_ID
        n_v = int(valid.sum())
        if n_v > 0:
            pc = p_cid[valid]
            pb = p_bass[valid]
            pr = np.where(pc < NO_CHORD_ID, pc // NUM_QUALITIES, NO_ROOT_ID)
            pq = np.where(pc < NO_CHORD_ID, pc % NUM_QUALITIES, -1)

            gr = g_root[valid]
            gq = g_qual[valid]
            gb = g_bass[valid]
            gc = g_chroma[valid]

            r_ok = (pr == gr)
            p_triad = np.where(pq >= 0, _TRIAD_TABLE[np.clip(pq, 0, NUM_QUALITIES)], -1)
            g_triad = _TRIAD_TABLE[gq]
            mm_ok = r_ok & (p_triad == g_triad)
            ex_ok = (pc == g_cid[valid])
            b_ok = (pb == gb)

            p_ch = _CHROMA_TABLE[np.clip(pc, 0, NO_CHORD_ID)]
            inter = (p_ch * gc).sum(axis=-1)
            denom = p_ch.sum(axis=-1) + gc.sum(axis=-1)
            cf1 = np.where(denom > 0, 2.0 * inter / np.maximum(denom, 1e-8), 0.0)

            tot_frames += n_v
            tot_root_ok += int(r_ok.sum())
            tot_majmin_ok += int(mm_ok.sum())
            tot_exact_ok += int(ex_ok.sum())
            tot_bass_ok += int(b_ok.sum())
            tot_chroma_f1 += float(cf1.sum())

            song_root_accs.append(float(r_ok.mean()))
            song_majmin_accs.append(float(mm_ok.mean()))
            song_exact_accs.append(float(ex_ok.mean()))
            song_bass_accs.append(float(b_ok.mean()))
            song_chroma_f1s.append(float(cf1.mean()))

        # Harmonic rhythm boundary F1
        a, b, c = _boundary_f1(p_on, g_on, tol=0)
        tp_ex += a; np_ex += b; ng_ex += c
        a, b, c = _boundary_f1(p_on, g_on, tol=2)
        tp_t2 += a; np_t2 += b; ng_t2 += c
        # Hooktheory counts notated beats; MIDI-derived grids count quarters.
        # A 6/8 bar therefore spans 24 dataset frames or 12 MIDI-grid frames.
        meters = sorted(song.get("meters") or [], key=lambda m: float(m.get("beat", 0)))
        if not meters or float(meters[0].get("beat", 0)) > 0:
            meters = [{"beat": 0, "beats_per_bar": 4, "beat_unit": 4}] + meters
        for mi, meter in enumerate(meters):
            start = max(0, min(T, round(float(meter.get("beat", 0)) * 4)))
            stop = max(start, min(T, round(float(meters[mi + 1].get("beat", 0)) * 4))) if mi + 1 < len(meters) else T
            numerator = max(1, int(meter.get("beats_per_bar", 4) or 4))
            denominator = max(1, int(meter.get("beat_unit", 4) or 4))
            bar_frames = numerator * 4. if song.get("time_unit") == "notated_beat" else numerator * 16. / denominator
            tot_bars += (stop - start) / max(1., bar_frames)
        tot_pred_changes += int((p_on > 0).sum())
        tot_gt_changes += int((g_on > 0).sum())

        # Musicality
        pm = compute_song_musicality(song["mel_pc"], p_cid, p_on)
        gm = compute_song_musicality(song["mel_pc"], g_cid, g_on)
        for k in pred_mus:
            if not math.isnan(pm[k]):
                pred_mus[k].append(pm[k])
            if not math.isnan(gm[k]):
                gt_mus[k].append(gm[k])

        rd = pm["root_diffs"]
        for i, d in enumerate(rd):
            pred_diff_hist[d] += 1.0
            if i + 1 < len(rd):
                pred_bigram[d, rd[i + 1]] += 1.0
        grd = gm["root_diffs"]
        for i, d in enumerate(grd):
            gt_diff_hist[d] += 1.0
            if i + 1 < len(grd):
                gt_bigram[d, grd[i + 1]] += 1.0

    def _f1(tp: int, np_: int, ng_: int) -> float:
        p = tp / max(1, np_)
        r = tp / max(1, ng_)
        return 2.0 * p * r / max(1e-12, p + r)

    out = {
        "n_songs": float(len(songs)),
        "root_acc": tot_root_ok / max(1, tot_frames),
        "majmin_acc": tot_majmin_ok / max(1, tot_frames),
        "exact_acc": tot_exact_ok / max(1, tot_frames),
        "chroma_f1": tot_chroma_f1 / max(1, tot_frames),
        "bass_acc": tot_bass_ok / max(1, tot_frames),
        "song_root_acc": float(np.mean(song_root_accs)),
        "song_majmin_acc": float(np.mean(song_majmin_accs)),
        "song_exact_acc": float(np.mean(song_exact_accs)),
        "song_chroma_f1": float(np.mean(song_chroma_f1s)),
        "song_bass_acc": float(np.mean(song_bass_accs)),
        "hr_f1_exact": _f1(tp_ex, np_ex, ng_ex),
        "hr_f1_tol2": _f1(tp_t2, np_t2, ng_t2),
        "pred_chords_per_bar": tot_pred_changes / max(1e-6, tot_bars),
        "gt_chords_per_bar": tot_gt_changes / max(1e-6, tot_bars),
        "CTnCTR": float(np.mean(pred_mus["CTnCTR"])) if pred_mus["CTnCTR"] else 0.0,
        "PCS": float(np.mean(pred_mus["PCS"])) if pred_mus["PCS"] else 0.0,
        "MCTD": float(np.mean(pred_mus["MCTD"])) if pred_mus["MCTD"] else 0.0,
        "CHE": float(np.mean(pred_mus["CHE"])) if pred_mus["CHE"] else 0.0,
        "CC": float(np.mean(pred_mus["CC"])) if pred_mus["CC"] else 0.0,
        "CTD": float(np.mean(pred_mus["CTD"])) if pred_mus["CTD"] else 0.0,
        "gt_CTnCTR": float(np.mean(gt_mus["CTnCTR"])) if gt_mus["CTnCTR"] else 0.0,
        "gt_PCS": float(np.mean(gt_mus["PCS"])) if gt_mus["PCS"] else 0.0,
        "gt_MCTD": float(np.mean(gt_mus["MCTD"])) if gt_mus["MCTD"] else 0.0,
        "gt_CHE": float(np.mean(gt_mus["CHE"])) if gt_mus["CHE"] else 0.0,
        "gt_CC": float(np.mean(gt_mus["CC"])) if gt_mus["CC"] else 0.0,
        "gt_CTD": float(np.mean(gt_mus["CTD"])) if gt_mus["CTD"] else 0.0,
        "root_motion_jsd": _jsd(pred_diff_hist, gt_diff_hist),
        "root_bigram_jsd": _jsd(pred_bigram.ravel(), gt_bigram.ravel()),
    }
    return out


def format_metrics_summary(m: dict[str, float], label: str = "") -> str:
    header = f"=== {label} ({int(m['n_songs'])} songs) ===" if label else "=== Metrics ==="
    lines = [
        header,
        f"  Frame ACC : Root={m['root_acc']:.4f} | MajMin={m['majmin_acc']:.4f} | Exact26={m['exact_acc']:.4f} | ChromaF1={m['chroma_f1']:.4f} | Bass={m['bass_acc']:.4f}",
        f"  Song  ACC : Root={m['song_root_acc']:.4f} | MajMin={m['song_majmin_acc']:.4f} | Exact26={m['song_exact_acc']:.4f} | ChromaF1={m['song_chroma_f1']:.4f} | Bass={m['song_bass_acc']:.4f}",
        f"  HarmRhythm: ExactF1={m['hr_f1_exact']:.4f} | Tol2F1={m['hr_f1_tol2']:.4f} | Chords/Bar={m['pred_chords_per_bar']:.2f} (GT {m['gt_chords_per_bar']:.2f})",
        f"  MelodyFit : CTnCTR={m['CTnCTR']:.4f} (GT {m['gt_CTnCTR']:.4f}) | PCS={m['PCS']:.4f} (GT {m['gt_PCS']:.4f}) | MCTD={m['MCTD']:.4f} (GT {m['gt_MCTD']:.4f})",
        f"  Harmony   : CHE={m['CHE']:.3f} (GT {m['gt_CHE']:.3f}) | CC={m['CC']:.2f} (GT {m['gt_CC']:.2f}) | CTD={m['CTD']:.3f} (GT {m['gt_CTD']:.3f}) | JSD1={m['root_motion_jsd']:.4f} | JSD2={m['root_bigram_jsd']:.4f}",
    ]
    return "\n".join(lines)
