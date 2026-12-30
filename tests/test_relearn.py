"""The bitstrings that ibm_kingston returned lead to the circuit we publish, step by step."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
shogi_relearn = pytest.importorskip("shogi_relearn")


@pytest.mark.parametrize("fake", [False, True])
def test_the_first_jobs_give_the_logged_errors_and_other_bits_do_not(fake):
    logged = json.loads((ROOT / "results/shogi_hw_learn_ibm_kingston_8x8x1024x120.json").read_text())["loss"][:12]
    with tempfile.TemporaryDirectory() as folder:
        t = shogi_relearn.trainer(folder, "recorded")
        t.answer = shogi_relearn.recording(fake and 1)
        got = []
        for _ in logged:
            try:
                got.append(t.update(save=False)["loss"])
            except (AssertionError, ValueError, IndexError):        # other bits, other games, other number of circuits
                break
    same = [a == b or (a is not None and b is not None and np.isclose(a, b, rtol=1e-6)) for a, b in zip(got, logged)]
    assert (len(got) == len(logged) and all(same)) != fake
