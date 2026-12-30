"""You against a real QPU, as a correspondence game.

A move needs several jobs, each depending on the last, and on a shared machine every one may queue for
hours. So the whole game lives in one file. Every job id is written there before waiting and every result
after; stop the program whenever you like and run the same command again. It replays the finished jobs from
the file, picks up the pending one, and goes on. Only plain jobs are used: no session, no batch.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import chess
import numpy as np

from .arena import Game, Ply, quantum_ply
from .brain import QuantumBrain
from .devices import Device, open_device


class Pending(Exception):
    """The game cannot go on until this job has finished."""


class BudgetSpent(Exception):
    pass


class Match:
    def __init__(self, path):
        self.path = Path(path)
        self.state = json.loads(self.path.read_text())
        self._device = None

    @classmethod
    def new(cls, path, device, *, human="white", kernel="duel422", shots=64, value_shots=256, evaluator="quantum",
            seed=0, budget=900.0, job_cap=60, fen=chess.STARTING_FEN):
        """`budget`: QPU seconds after which nothing more is submitted. `job_cap`: hard limit per job."""
        if Path(path).exists():
            raise FileExistsError(path)
        m = cls.__new__(cls)
        m.path, m._device = Path(path), None
        m.state = dict(device=device, human=human, kernel=kernel, shots=shots, value_shots=value_shots,
                       evaluator=evaluator, seed=seed, budget=budget, job_cap=job_cap, start=fen, qpu_seconds=0.0,
                       plies=[], calls=[])
        m.save()
        return m

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.state))
        os.replace(tmp, self.path)                          # a crash never leaves half a file

    # -- the game -------------------------------------------------------------------------------
    @property
    def board(self) -> chess.Board:
        b = chess.Board(self.state["start"])
        for p in self.state["plies"]:
            b.push_uci(p["uci"])
        return b

    @property
    def human_to_move(self) -> bool:
        return self.board.turn == (self.state["human"] == "white")

    def human_move(self, text: str) -> Ply:
        board = self.board
        if not self.human_to_move:
            raise ValueError("it is the quantum player's turn")
        try:
            move = board.parse_san(text)
        except ValueError:
            move = board.parse_uci(text)                    # raises ValueError if this is not legal either
        return self._add(board, move, Ply(board.san(move), move.uci(), "", [], False))

    def quantum_move(self, wait=True, on_wait=None) -> Ply:
        """Play one quantum turn, or raise Pending and leave everything on disk."""
        s, board, n = self.state, self.board, len(self.state["plies"])
        if self.human_to_move:
            raise ValueError("it is your turn")
        dev = _Journal(self, wait, on_wait)
        seed = s["seed"] * 1000 + n                         # same turn, same seed: a restart asks the same questions
        brain = QuantumBrain(dev, kernel=s["kernel"], shots=s["shots"], value_shots=s["value_shots"],
                             evaluator=s["evaluator"], seed=seed, name=s["device"])
        move, ply = quantum_ply(brain, board, random.Random(seed))
        s["calls"] = [{k: v for k, v in c.items() if k != "bits"} if c["ply"] == n else c for c in s["calls"]]
        return self._add(board, move, ply)

    def _add(self, board, move, ply):
        board.push(move)
        ply.fen = board.fen()
        self.state["plies"].append(asdict(ply))
        self.save()
        return ply

    def game(self) -> Game:
        s, out = self.state, self.board.outcome(claim_draw=True)
        me, it = "you", f"{s['kernel']} on {s['device']}"
        return Game(*((me, it) if s["human"] == "white" else (it, me)), s["start"], [Ply(**p) for p in s["plies"]],
                    out.result() if out else "*", out.termination.name.lower().replace("_", " ") if out else "in progress")

    # -- the machine ----------------------------------------------------------------------------
    @property
    def device(self) -> Device:
        """Connected only when a job must be sent or fetched."""
        if self._device is None:
            self._device = open_device(self.state["device"], seed=self.state["seed"],
                                       max_execution_time=self.state["job_cap"])
            if self.state["device"].startswith("ibm:"):
                self.state["device"] = self._device.label   # least_busy becomes a fixed machine for this game
                self.save()
        return self._device

    def drop_failed(self) -> int:
        """Forget jobs that ended in an error, so that the next run submits them again."""
        bad = [c for c in self.state["calls"] if c.get("failed")]
        self.state["calls"] = [c for c in self.state["calls"] if not c.get("failed")]
        self.save()
        return len(bad)


class _Journal(Device):
    """Answers a turn's circuits from the match file if they have run, and submits them if not."""

    def __init__(self, match: Match, wait: bool, on_wait):
        super().__init__(label=match.state["device"])
        self.match, self.wait, self.on_wait, self.step = match, wait, on_wait, 0
        self.ply = len(match.state["plies"])

    @property
    def cz_error(self):
        errors = self.match.state.setdefault("cz_error", {})  # fixed per turn: recalibration must not change the circuits
        if str(self.ply) not in errors:
            errors[str(self.ply)] = float(self.match.device.cz_error)
            self.match.save()
        return errors[str(self.ply)]

    def _run(self, jobs, shots):
        m, step = self.match, self.step
        self.step += 1
        h = hashlib.sha256(str(shots).encode())
        for key, _, params in jobs:
            h.update(repr(key).encode() + np.round(np.asarray(params, float), 9).tobytes())
        call = next((c for c in m.state["calls"] if (c["ply"], c["step"]) == (self.ply, step)), None)
        if call and call["digest"] != h.hexdigest():
            raise RuntimeError(f"{m.path} does not fit this version of the program: turn {self.ply}, job {step} differs")
        shapes = [(len(p), shots, qc.num_clbits) for _, qc, p in jobs]
        if call and "bits" in call:
            return _unpack(call["bits"], shapes)
        dev, job = m.device, None
        if call is None:
            if m.state["qpu_seconds"] >= m.state["budget"]:
                raise BudgetSpent(f"{m.state['qpu_seconds']:.0f} s of QPU time used, budget {m.state['budget']:.0f} s")
            call = dict(ply=self.ply, step=step, digest=h.hexdigest(), submitted=time.time())
            if hasattr(dev, "submit"):
                job, call["layout"] = dev.submit(jobs, shots)
                call["job_id"] = job.job_id()
                m.state["calls"].append(call)
                m.save()                                    # on disk before we wait
            else:                                           # simulators answer at once
                m.state["calls"].append(call)
                return self._store(call, dev._run(jobs, shots))
        if getattr(dev, "is_local", False):
            if job is None:                                 # a local job died with its process: run it again
                job, call["layout"] = dev.submit(jobs, shots)
        else:
            job, pause = job or dev.attach(call["job_id"]), 2
            while (status := str(job.status())) not in ("DONE", "ERROR", "CANCELLED"):
                if not self.wait:
                    raise Pending(f"job {call['job_id']} is {status.lower()}")
                if self.on_wait:
                    self.on_wait(call["job_id"], status)
                time.sleep(pause)
                pause = min(20, pause * 1.5)
            if status != "DONE":
                call["failed"] = True
                m.save()
                raise RuntimeError(f"job {call['job_id']} ended as {status}; run again with --retry to resubmit it")
        before = dev.qpu_seconds
        bits = dev.gather(job, jobs, call["layout"], shots)
        call["qpu_seconds"] = dev.qpu_seconds - before
        m.state["qpu_seconds"] += call["qpu_seconds"]
        return self._store(call, bits)

    def _store(self, call, bits):
        call["bits"] = base64.b64encode(np.packbits(np.concatenate([b.ravel() for b in bits]))).decode()
        self.match.save()
        return bits


def _unpack(text, shapes):
    flat, out, i = np.unpackbits(np.frombuffer(base64.b64decode(text), np.uint8)), [], 0
    for s in shapes:
        out.append(flat[i:i + int(np.prod(s))].reshape(s))
        i += int(np.prod(s))
    return out
