"""The paper's hardware predictions as one job per noise level, all submitted at once.

1. Interference: P(good) with one good move in eight stands above 12.5 %, the most a circuit without coherence can give.
2. Error detection: the [[4,2,2]] duel errs less often than the bare one.
3. Tripling every CZ makes both worse.
Job ids are stored first, so the command can be stopped and repeated until the results are in.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .devices import open_device
from .kernels import AmplitudeKernel, DuelKernel, Slate

SHOTS = 1000
GOOD = (1, 3, 4, 6)          # positions of the good move: every index bit is 0 and 1 equally often


def circuits():
    """[(name, k, kernel, slate, right answer)]"""
    out = []
    for k in (0, 1, 2, 3):
        for g in GOOD:
            logits = np.where(np.arange(8) == g, 0.0, -np.inf)
            out.append(("interference", k, AmplitudeKernel(n=3, iterations=k), Slate(list(range(8)), logits), g))
    for name, enc in (("bare duel", False), ("encoded duel", True)):
        for g in range(4):
            out.append((name, 1, DuelKernel(enc), Slate(list(range(4)), np.where(np.arange(4) == g, 0.0, -1.0)), g))
    return out


def run(path, device, folds=(1, 3), wait=True, job_cap=60):
    """Submit what is missing, collect what is ready. Returns {fold: rows} and the ids still pending."""
    path = Path(path)
    state = json.loads(path.read_text()) if path.exists() else {"device": device, "jobs": {}, "results": {}}
    save = lambda: (path.parent.mkdir(parents=True, exist_ok=True), path.write_text(json.dumps(state, indent=1)))
    todo, live, pending = circuits(), {}, []
    jobs = [kernel.jobs([slate])[0] for _, _, kernel, slate, _ in todo]
    jobs = [((*key, i) if key[0] == "amplitude" else key, qc, np.atleast_2d(p) if np.size(p) else np.zeros((1, 0)))
            for i, (key, qc, p) in enumerate(jobs)]
    for f in map(str, folds):
        if f in state["results"]:
            continue
        dev = open_device(state["device"] + (f"+fold{f}" if f != "1" else ""), max_execution_time=job_cap)
        if state["device"].startswith("ibm:"):
            state["device"] = dev.label.split("+")[0]
        if not hasattr(dev, "submit"):                           # local simulator
            state["results"][f] = _score(todo, dev._run(jobs, SHOTS))
        elif f in state["jobs"] and not dev.is_local:
            live[f] = dev, dev.attach(state["jobs"][f]["id"]), state["jobs"][f]["layout"]
        else:
            job, layout = dev.submit(jobs, SHOTS)
            state["jobs"][f] = {"id": job.job_id(), "layout": layout}
            live[f] = dev, job, layout
        save()
    for f, (dev, job, layout) in live.items():
        status = "DONE" if dev.is_local or wait else str(job.status())
        if status in ("ERROR", "CANCELLED"):
            del state["jobs"][f]
            save()
            raise RuntimeError(f"job {job.job_id()} ended as {status}; run again to resubmit it")
        if status != "DONE":
            pending.append(job.job_id())
            continue
        state["results"][f] = _score(todo, dev.gather(job, jobs, layout, SHOTS))
        state["jobs"][f]["qpu_seconds"] = dev.qpu_seconds
        save()
    return state, pending


def _score(todo, raw):
    rows = {}
    for (name, k, kernel, slate, good), bits in zip(todo, raw):
        got = kernel.decode(bits[0], slate)
        r = rows.setdefault(f"{name}, k={k}", {"right": 0, "accepted": 0, "shots": 0})
        r["right"] += int((got == good).sum())
        r["accepted"] += len(got)
        r["shots"] += SHOTS
    return rows


def report(state) -> str:
    lines = [f"device: {state['device']}"]
    for f, rows in state["results"].items():
        lines.append(f"\nCZ gates x{f}")
        for name, r in rows.items():
            if name.startswith("interference"):
                p = r["right"] / r["shots"]
                se = max(p * (1 - p) / r["shots"], 1e-12) ** 0.5
                lines.append(f"  {name}: P(good move) = {p:.3f} +- {se:.3f}   without coherence 0.125 ({(p - .125) / se:+.0f} sigma)")
            else:
                p, n = 1 - r["right"] / max(r["accepted"], 1), max(r["accepted"], 1)
                lines.append(f"  {name[:-5]}: wrong answers = {p:.4f} +- {max(p * (1 - p) / n, 1 / n ** 2) ** .5:.4f}   accepted {n / r['shots']:.1%}")
    return "\n".join(lines)
