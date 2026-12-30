"""You against a quantum computer at minishogi, kept in one file.

The free IBM plans run plain jobs only, and a job may queue for hours. Every job id is written to the file before we
wait and every result after, so the program can stop at any moment; the same command goes on where it stopped and
never sends a job twice. The bookkeeping is the one of quantumchess.match.
"""
from __future__ import annotations

from dataclasses import asdict

from quantumchess.match import BudgetSpent, Match, Pending, _Journal

from .engine import QuantumPlayer, Thought, open_player_device
from .net import checkpoints, primed
from .rules import Game

__all__ = ["BudgetSpent", "Pending", "ShogiMatch", "Ledger"]


class Ledger(Match):
    """A state file with a journal of jobs. `plies` counts finished steps, `calls` the jobs of each."""

    @classmethod
    def new(cls, path, device, *, seed=0, budget=900.0, job_cap=300, **extra):
        path = cls._free(path)
        m = cls.__new__(cls)
        m.path, m._device = path, None
        m.state = dict(device=device, seed=seed, budget=budget, job_cap=job_cap, qpu_seconds=0.0, plies=[], calls=[], **extra)
        m.save()
        return m

    @staticmethod
    def _free(path):
        from pathlib import Path
        if Path(path).exists():
            raise FileExistsError(path)
        return Path(path)

    @property
    def device(self):
        if self._device is None:
            s = self.state
            self._device = open_player_device(s["device"], seed=s["seed"] + len(s["plies"]), max_execution_time=s["job_cap"])
            if s["device"].startswith("ibm:"):
                s["device"] = self._device.label            # least_busy becomes a fixed machine
                self.save()
        return self._device

    def journal(self, wait=True, on_wait=None) -> _Journal:
        """A device that answers from the file what has been measured already."""
        return _Journal(self, wait, on_wait)

    def finish(self, record: dict) -> None:
        """Close the current step. Raw bits of its jobs are dropped, their ids stay."""
        n = len(self.state["plies"])
        self.state["calls"] = [{k: v for k, v in c.items() if k != "bits"} if c["ply"] == n else c for c in self.state["calls"]]
        self.state["plies"].append(record)
        self.save()


class ShogiMatch(Ledger):
    @classmethod
    def new(cls, path, device, *, human="first", shots=256, replies=0, primed_on=None, weights=None, **kw):
        """`primed_on`: play against the network as it was after that many self-play positions. `weights`: a file."""
        if primed_on is None:
            primed_on = max(checkpoints())
        return super().new(path, device, human=human, shots=shots, replies=replies, primed_on=primed_on,
                           weights=str(weights) if weights else None, **kw)

    @property
    def game(self) -> Game:
        g = Game()
        for p in self.state["plies"]:
            g.push(g.now.parse(p["move"]))
        return g

    @property
    def human_to_move(self) -> bool:
        return self.game.now.side == (self.state["human"] == "second")

    def human_move(self, text: str) -> None:
        if not self.human_to_move:
            raise ValueError("it is the quantum player's turn")
        p = self.game.now
        self.finish(dict(move=p.uci(p.parse(text))))

    def quantum_move(self, wait=True, on_wait=None) -> Thought:
        """One quantum turn; raises Pending with everything on disk if the job has not run yet."""
        if self.human_to_move:
            raise ValueError("it is your turn")
        s, game = self.state, self.game
        if s.get("weights"):
            from .net import Net
            net = Net.load(s["weights"])
        else:
            net = primed(s["primed_on"])
        thought = QuantumPlayer(self.journal(wait, on_wait), net, shots=s["shots"], replies=s["replies"]).think(game)
        self.finish(dict(move=game.now.uci(thought.move), circuits=thought.circuits, scored=[asdict(x) for x in thought.scored]))
        return thought
