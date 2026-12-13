"""Verify exact mathematical C12 transposition equivariance of EquiHarm-AR & EquiHarm-Masked."""

from __future__ import annotations

import numpy as np
import torch

from .data import NUM_SCALAR_FEATS, collate_harmonization_batch, transpose_batch_item
from .models.equiharm_ar import EquiHarmAR, EquiHarmARConfig
from .models.equiharm_masked import EquiHarmMasked, EquiHarmMaskedConfig
from .vocab import NO_BASS_ID, NO_CHORD_ID, NUM_MODES, NUM_QUALITIES


def _make_dummy_item(Tm: int = 32, stride: int = 2) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(123)
    Tc = Tm // stride
    mel_pc = rng.integers(0, 13, size=(Tm,), dtype=np.int16)
    mel_prev_iv = rng.integers(0, 26, size=(Tm,), dtype=np.int16)
    mel_next_iv = rng.integers(0, 26, size=(Tm,), dtype=np.int16)
    scalar_feats = rng.standard_normal((Tm, NUM_SCALAR_FEATS)).astype(np.float32)
    scalar_feats[:, -1] = 1.0
    meter_ids = np.zeros((Tm,), dtype=np.int16)

    roots = rng.integers(0, 12, size=(Tc,), dtype=np.int16)
    quals = rng.integers(0, NUM_QUALITIES, size=(Tc,), dtype=np.int16)
    cids = roots * NUM_QUALITIES + quals
    cids[-1] = NO_CHORD_ID
    roots[-1] = 12
    quals[-1] = NUM_QUALITIES
    bass = rng.integers(0, 12, size=(Tc,), dtype=np.int16)
    bass[-1] = NO_BASS_ID
    chroma = rng.integers(0, 2, size=(Tc, 12)).astype(np.float32)
    onset = np.ones((Tc,), dtype=np.int8)
    action = np.ones((Tc,), dtype=np.int8)
    action[-1] = 2
    key_tonic = np.zeros((Tc,), dtype=np.int16)
    key_mode = np.zeros((Tc,), dtype=np.int16)
    prev_hold = np.arange(Tc, dtype=np.int16) % 8
    return {
        "mel_pc": mel_pc,
        "mel_prev_iv": mel_prev_iv,
        "mel_next_iv": mel_next_iv,
        "scalar_feats": scalar_feats,
        "meter_ids": meter_ids,
        "chord_id": cids,
        "chord_root": roots,
        "chord_qual": quals,
        "chord_bass": bass,
        "chord_chroma": chroma,
        "chord_onset": onset,
        "chord_action": action,
        "key_tonic": key_tonic,
        "key_mode": key_mode,
        "prev_hold_len": prev_hold,
    }


@torch.no_grad()
def verify_model(name: str, model: torch.nn.Module, is_masked: bool = False) -> None:
    model.eval()
    base_item = _make_dummy_item()
    base_batch = collate_harmonization_batch([base_item])
    fixed_mask = torch.ones_like(base_batch["chord_id"], dtype=torch.bool)
    fixed_mask[:, 2:5] = False  # leave some chords unmasked to test chord-state equivariance too!

    if is_masked:
        out0 = model(base_batch, span_mask=fixed_mask)
    else:
        out0 = model(base_batch)

    max_err_chord = 0.0
    max_err_action = 0.0
    max_err_bass = 0.0
    max_err_chroma = 0.0
    max_err_key = 0.0

    for k in range(1, 12):
        item_k = transpose_batch_item(base_item, k)
        batch_k = collate_harmonization_batch([item_k])
        if is_masked:
            out_k = model(batch_k, span_mask=fixed_mask)
        else:
            out_k = model(batch_k)

        # Action logits must be strictly INVARIANT
        err_act = (out_k["action_logits"] - out0["action_logits"]).abs().max().item()
        max_err_action = max(max_err_action, err_act)

        # Chord 312 logits [B, Tc, 12, 26] must shift cyclically by +k along dim=2
        c0 = out0["chord_312_logits"].view(1, -1, 12, NUM_QUALITIES)
        ck = out_k["chord_312_logits"].view(1, -1, 12, NUM_QUALITIES)
        err_c = (ck - torch.roll(c0, shifts=k, dims=2)).abs().max().item()
        max_err_chord = max(max_err_chord, err_c)

        # Bass logits [B, Tc, 12] must shift cyclically by +k along dim=-1
        err_b = (out_k["bass_logits"] - torch.roll(out0["bass_logits"], shifts=k, dims=-1)).abs().max().item()
        max_err_bass = max(max_err_bass, err_b)

        # Chroma logits [B, Tc, 12] must shift cyclically by +k along dim=-1
        err_ch = (out_k["chroma_logits"] - torch.roll(out0["chroma_logits"], shifts=k, dims=-1)).abs().max().item()
        max_err_chroma = max(max_err_chroma, err_ch)

        # Key logits [B, Tc, 12, 7] must shift cyclically by +k along dim=2
        k0 = out0["key_logits"].view(1, -1, 12, NUM_MODES)
        kk = out_k["key_logits"].view(1, -1, 12, NUM_MODES)
        err_k = (kk - torch.roll(k0, shifts=k, dims=2)).abs().max().item()
        max_err_key = max(max_err_key, err_k)

    print(
        f"[{name}] Max C12 Equivariance Error across all 12 transpositions:\n"
        f"  action={max_err_action:.2e} | chord={max_err_chord:.2e} | "
        f"bass={max_err_bass:.2e} | chroma={max_err_chroma:.2e} | key={max_err_key:.2e}"
    )
    assert max(max_err_action, max_err_chord, max_err_bass, max_err_chroma, max_err_key) < 1e-4, "C12 EQUIVARIANCE FAILED!"


if __name__ == "__main__":
    m_ar = EquiHarmAR(EquiHarmARConfig(d_fiber=32, n_enc_layers=2, n_dec_layers=2))
    verify_model("EquiHarm-AR", m_ar, is_masked=False)

    m_mk = EquiHarmMasked(EquiHarmMaskedConfig(d_fiber=32, n_enc_layers=2, n_dec_layers=2))
    verify_model("EquiHarm-Masked", m_mk, is_masked=True)

    from .models.equiharm_v2 import EquiHarmARV2, EquiHarmMaskedV2, EquiHarmV2Config
    v2_cfg = EquiHarmV2Config(d_fiber=32, n_enc_layers=2, n_dec_layers=2, n_local_heads=2, n_global_heads=2, n_pitch_heads=4, drop_path=0.0)
    verify_model("EquiHarm-Masked-V2", EquiHarmMaskedV2(v2_cfg), is_masked=True)
    verify_model("EquiHarm-AR-V2", EquiHarmARV2(v2_cfg), is_masked=False)
    print("ALL EXACT C12 EQUIVARIANCE TESTS PASSED!")
