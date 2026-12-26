import numpy as np

from harmonizer.structured_decode import StructuredDecodeConfig, viterbi_path


def test_viterbi_hard_locked_chord_survives_candidate_pruning():
    emissions = np.array(
        [
            [8.0, 0.0, 0.0],
            [8.0, 7.0, 0.0],
            [8.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    change = np.zeros(3, dtype=np.float32)
    path = viterbi_path(
        emissions,
        change,
        StructuredDecodeConfig(top_k=1),
        locked_mask=np.array([False, True, False]),
        locked_chord_ids=np.array([0, 1, 0]),
    )
    assert path.tolist() == [0, 1, 0]


def test_viterbi_rejects_invalid_lock_shape_or_id():
    emissions = np.zeros((2, 3), dtype=np.float32)
    change = np.zeros(2, dtype=np.float32)
    try:
        viterbi_path(emissions, change, locked_mask=np.array([True]), locked_chord_ids=np.array([0]))
    except ValueError as exc:
        assert "shape" in str(exc)
    else:
        raise AssertionError("expected invalid lock shape to fail")

    try:
        viterbi_path(
            emissions,
            change,
            locked_mask=np.array([True, False]),
            locked_chord_ids=np.array([3, 0]),
        )
    except ValueError as exc:
        assert "outside" in str(exc)
    else:
        raise AssertionError("expected invalid lock id to fail")
