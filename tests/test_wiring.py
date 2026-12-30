"""The wiring of the comparison with Pong: training never touches an angle that a row may not turn."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quantumshogi import selfplay as sp  # noqa: E402
from shogi_wiring import mask  # noqa: E402


def test_masked_angles_stay_zero_and_the_others_learn():
    m = mask(1)
    assert m.shape[1] == 18 and (m[:-1].sum(1) == 3).all() and m[-1].all()      # RY, RZ, RY of one qubit
    learner = sp.Learner(3, layers=1, games=8, mask=m)
    before = learner.W.copy()
    learner.collect(20)
    learner.fit(5, batch=32)
    assert not learner.W[0][m == 0].any() and (learner.W != before).any()
