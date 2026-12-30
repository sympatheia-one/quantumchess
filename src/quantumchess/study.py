"""How noise degrades play, and which quantum ingredients matter.

Each function returns plain rows; `run_parallel` fans independent cells out over processes.
Every row carries its configuration and seed, so any number can be regenerated on its own.
"""
from __future__ import annotations

import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from importlib.resources import files
from multiprocessing import get_context

import chess
import numpy as np

from .arena import MinimaxPlayer, RandomPlayer, play
from .brain import QuantumBrain
from .kernels import AmplitudeKernel, DuelKernel, Slate

NOISE = (0, 0.3, 1, 3, 10, 30, 100)
OPENINGS = ("", "e2e4 e7e5 g1f3 b8c6", "d2d4 d7d5 c2c4 e7e6", "e2e4 c7c5 g1f3 d7d6", "c2c4 e7e5 b1c3 g8f6",
            "e2e4 e7e6 d2d4 d7d5", "d2d4 g8f6 c2c4 g7g6", "g1f3 d7d5 g2g3 g8f6")


def suite() -> list[dict]:
    return json.loads(files("quantumchess").joinpath("data/suite.json").read_text())["positions"]


def device_spec(noise, snapshot: str = "FakePittsburgh") -> str:
    if noise == "coin":
        return "coin"
    return "ideal" if noise == 0 else f"noisy:{noise:g}@{snapshot}"


def win_prob(cp):
    return 1 / (1 + np.exp(-0.00368 * np.asarray(cp, float)))


def position_cell(cfg: dict) -> dict:
    """One brain configuration on part of the suite: what does it answer, and what does it cost?"""
    brain = QuantumBrain(open_spec(cfg), kernel=cfg["kernel"], votes=cfg.get("votes", 1),
                         evaluator=cfg.get("evaluator", "quantum"), seed=cfg["seed"],
                         sharpness=cfg.get("sharpness", 4.0),
                         shots=cfg.get("shots", 256))
    rows = []
    for item in suite()[cfg.get("start", 0): cfg.get("stop")]:
        board, cp = chess.Board(item["fen"]), item["cp"]
        best = max(cp.values())
        for _ in range(cfg.get("repeats", 1)):
            thought = brain.think(board)
            answer = next(iter(brain.propose(thought)), None)
            if answer is None:
                rows.append((1, 1, np.nan, np.nan, np.nan))
                continue
            uci = chess.square_name(answer[0]) + chess.square_name(answer[1])
            loss = next((best - v for m, v in cp.items() if m[:4] == uci), None)
            illegal = answer not in thought.legal
            rows.append((0, int(illegal), np.nan if illegal else min(loss, 1000),
                         np.nan if illegal else win_prob(best) - win_prob(best - loss),
                         np.nan if illegal else float(loss >= 200)))
    return {**cfg, "rows": np.array(rows, float).tolist(), "shots_used": brain.device.shots_used}


def open_spec(cfg):
    from .devices import open_device
    return open_device(device_spec(cfg["noise"], cfg.get("snapshot", "FakePittsburgh")), seed=cfg["seed"])


def summarise(cells: list[dict], keys: tuple[str, ...]) -> list[dict]:
    """Pool cells that share `keys`; report means with standard errors."""
    groups: dict = {}
    for c in cells:
        groups.setdefault(tuple(c.get(k) for k in keys), []).extend(c["rows"])
    out = []
    for key, rows in groups.items():
        a = np.array(rows)
        n = len(a)
        def stat(col):
            v = a[:, col][~np.isnan(a[:, col])]
            return (round(float(v.mean()), 4), round(float(v.std() / np.sqrt(len(v))), 4)) if len(v) else (None, None)
        ill, cpl, wpl, blunder = stat(1), stat(2), stat(3), stat(4)
        out.append({**dict(zip(keys, key)), "n": n, "no_signal": round(float(a[:, 0].mean()), 4),
                    "illegal": ill[0], "illegal_se": ill[1], "cp_loss": cpl[0], "cp_loss_se": cpl[1],
                    "win_loss": wpl[0], "win_loss_se": wpl[1], "blunder": blunder[0], "blunder_se": blunder[1]})
    return out


def usage_cell(cfg: dict) -> dict:
    """How many of the amplitude brain's decision circuits actually amplify (k >= 1)?"""
    brain = QuantumBrain(open_spec(cfg), kernel="amplitude", evaluator="exact", seed=cfg["seed"])
    jobs, seen = brain._kernel.jobs, []

    def spy(slates):
        out = jobs(slates)
        seen.extend(j[0][2] for j in out)
        return out

    brain._kernel.jobs = spy
    for item in suite():
        brain.think(chess.Board(item["fen"]))
    return {**cfg, "circuits": len(seen), "amplified": sum(k > 0 for k in seen)}


def game_cell(cfg: dict) -> dict:
    """One game: a noisy brain against an ideal brain or a random mover."""
    from .devices import open_device
    board = chess.Board()
    for uci in OPENINGS[cfg["opening"]].split():
        board.push_uci(uci)
    hero = QuantumBrain(open_device(device_spec(cfg["noise"]), seed=cfg["seed"]), kernel=cfg["kernel"],
                        votes=cfg.get("votes", 1), seed=cfg["seed"], name=f"noise x{cfg['noise']:g}")
    foe = RandomPlayer(cfg["seed"]) if cfg["foe"] == "random" else MinimaxPlayer(
        int(cfg["foe"][-1]), cfg["seed"]) if cfg["foe"].startswith("minimax") else QuantumBrain(
        open_device("ideal", seed=cfg["seed"] + 500), kernel=cfg["kernel"], votes=cfg.get("votes", 1),
        seed=cfg["seed"] + 500, name="ideal")
    white = cfg["seed"] % 2 == 0
    game = play(hero if white else foe, foe if white else hero, start=board.fen(),
                max_plies=cfg.get("max_plies", 80), seed=cfg["seed"])
    mine = game.side(white)
    score = {"1-0": 1.0, "0-1": 0.0}.get(game.result, 0.5)
    return {**cfg, "score": score if white else 1 - score, "moves": len(mine),
            "illegal_attempts": game.illegal_attempts(white), "forced": sum(p.forced for p in mine),
            "result": game.result, "reason": game.reason, "white": white}


# -- isolated kernels ---------------------------------------------------------------------------
def kernel_cell(cfg: dict) -> dict:
    """Error rate per accepted sample of one duel / slate, against the noise scale."""
    from .devices import open_device
    dev = open_device(device_spec(cfg["noise"], cfg.get("snapshot", "FakePittsburgh")), seed=cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    shots, reps = cfg.get("shots", 4000), cfg.get("reps", 8)
    wrong = accepted = total = 0
    for _ in range(reps):
        kernel = {"duel": DuelKernel(), "duel422": DuelKernel(True), "duel422v": DuelKernel(True, True)}[cfg["kernel"]]
        logits = rng.normal(size=4)
        s = Slate(list(range(4)), logits)
        bits, = dev.run(kernel.jobs([s]), shots)
        got = kernel.decode(bits[0], s)
        wrong += int((got != logits.argmax()).sum())
        accepted += len(got)
        total += shots
    p = wrong / max(accepted, 1)
    return {**cfg, "error": p, "error_se": float(np.sqrt(max(p * (1 - p), 1 / accepted) / accepted)),
            "acceptance": accepted / total}


def amplification_cell(cfg: dict) -> dict:
    """Does interference survive device noise? One good move among 2^n, k Grover iterations.

    With coherence removed, no number of iterations can lift P(good move) above 2^-n in this
    circuit family (Proposition 3 of the paper), so anything above that line is interference.
    """
    from .devices import open_device
    dev = open_device(device_spec(cfg["noise"]), seed=cfg["seed"])
    kernel = AmplitudeKernel(n=cfg["n"], iterations=cfg["k"])
    rng, shots, hits, total = np.random.default_rng(cfg["seed"]), 4000, 0, 0
    for good in rng.permutation(kernel.size)[:8]:
        logits = np.full(kernel.size, -np.inf)
        logits[good] = 0
        slate = Slate(list(range(kernel.size)), logits)
        job, = kernel.jobs([slate])
        got = kernel.decode(dev.run([job], shots)[0][0], slate)
        hits, total = hits + int((got == good).sum()), total + shots
    p, c = hits / total, dev.cost(*job[:2])
    return {**cfg, "p_good": p, "se": float(np.sqrt(p * (1 - p) / total)), "incoherent_limit": 1 / kernel.size,
            "cz": c.cz, "est_fidelity": c.est_fidelity,
            "ideal": float(np.sin((2 * cfg["k"] + 1) * np.arcsin(kernel.size ** -0.5)) ** 2)}


def interference_cell(cfg: dict) -> dict:
    """Flag probability against Grover iterations, with and without coherence.

    `dephase` measures every qubit's phase away after each oracle call (Z with probability 1/2):
    the circuit, its gates and its data are identical, only quantum coherence is removed.
    """
    from qiskit.quantum_info import DensityMatrix, Operator  # noqa: F401  (documented dependency)
    n, N = cfg["n"], 2 ** cfg["n"]
    rng = np.random.default_rng(cfg["seed"])
    p = np.zeros(N)
    p[rng.permutation(N)[: cfg["good"]]] = np.exp(-rng.exponential(1.0, cfg["good"]))
    p /= p.max()
    psi0 = np.concatenate([np.sqrt(1 - p), np.sqrt(p)]) / np.sqrt(N)
    good = np.arange(2 * N) >= N
    rho = np.outer(psi0, psi0)
    q = 2 * np.outer(psi0, psi0) - np.eye(2 * N)
    flag, legal_policy_error = [], []
    for k in range(cfg["iterations"] + 1):
        diag = np.diag(rho)
        flag.append(float(diag[good].sum()))
        cond = diag[good] / diag[good].sum()
        legal_policy_error.append(float(abs(cond - p / p.sum()).sum() / 2))
        s = np.where(good, -1, 1)
        rho = rho * np.outer(s, s)
        if cfg["dephase"]:
            rho = np.diag(np.diag(rho))
        rho = q @ rho @ q
    return {**cfg, "flag": flag, "policy_tv_error": legal_policy_error}


def provenance() -> dict:
    cal = {}
    from .devices import calibration
    for snap in ("FakeTorino", "FakeMarrakesh", "FakePittsburgh"):
        c = calibration(snap)
        cal[snap] = {k: c[k] for k in ("revision", "cz", "sx", "readout", "t1", "t2", "durations")}
    return {"python": platform.python_version(), "calibration_medians": cal,
            **{p: version(p) for p in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "numpy", "chess")}}


def run_parallel(fn, cells, workers=None, progress=None):
    """Independent cells, one process each; BLAS/Aer threads are pinned to one per worker."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    out = []
    with ProcessPoolExecutor(workers or os.cpu_count(), mp_context=get_context("spawn")) as pool:
        for row in pool.map(fn, cells):
            out.append(row)
            if progress:
                progress(len(out), len(cells))
    return out


__all__ = ["AmplitudeKernel", "NOISE", "position_cell", "game_cell", "kernel_cell", "interference_cell",
           "provenance", "run_parallel", "summarise", "suite"]
