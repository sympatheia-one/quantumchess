"""Weights and figures for docs/shogi, and a check that the JavaScript plays exactly like the Python (needs node).

    python scripts/shogi_page.py [--check-only]
"""
import argparse
import base64
import json
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from quantumshogi import selfplay as sp
from quantumshogi.engine import heron_noise
from quantumshogi.net import Net, checkpoints, features
from quantumshogi.rules import Position

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/shogi"


def quantised(net: Net) -> dict:
    scale = np.abs(net.W).max(1) / 127
    w = np.round(net.W / scale[:, None]).astype(np.int8)
    return dict(n=net.n, L=net.layers, members=net.members, scale=np.round(scale, 9).tolist(), c=np.round(net.c, 5).tolist(),
                w=base64.b64encode(w.tobytes()).decode())


def write():
    data = {str(k): quantised(Net.load(p)) for k, p in checkpoints().items()}
    log = ROOT / "results/shogi_priming.json"
    log = json.loads(log.read_text()) if log.exists() else [dict(positions=k, **{r: 0.5 for r in ("random", "greedy", "search 2", "search 3")}) for k in checkpoints()]
    noise = {str(k): heron_noise(k).round(8).tolist() for k in (1, 3, 10, 30)}
    (PAGE / "weights.js").write_text("const WEIGHTS=" + json.dumps(data, separators=(",", ":")) + ";\nconst NOISE=" + json.dumps(noise) + ";\nconst TRAINING=" + json.dumps(log) +
                                     ";\nif(typeof module!=='undefined')module.exports={WEIGHTS,NOISE};\n")


def check(n=300):
    rng, boards, p = random.Random(3), [], Position()
    while len(boards) < n:
        if not p.legal_moves:
            p = Position()
        boards.append(p)
        p = p.push(rng.choice(p.legal_moves))
    js = """const S=require(process.argv[1]+'/engine.js'),{WEIGHTS,NOISE}=require(process.argv[1]+'/weights.js');
const B=JSON.parse(require('fs').readFileSync(process.argv[2])),last=Object.keys(WEIGHTS).sort((a,b)=>a-b).pop(),net=S.load(WEIGHTS[last]);
console.log(JSON.stringify(B.map((p,i)=>({m:S.legal(p).map(m=>S.text(p,m)).sort(),f:S.features(p).map(x=>x.row).sort((a,b)=>a-b),
v:S.measure(net,p,{shots:0}).value,z:i<20?[...S.noisy(net,S.angles(net,0,S.features(p)),NOISE[10])]:0}))))"""
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump([dict(b=p.board, h=p.hands, side=p.side) for p in boards], f)
        f.flush()
        out = json.loads(subprocess.run(["node", "-e", js, str(PAGE), f.name], capture_output=True, text=True, check=True).stdout)
    net = Net.load(list(checkpoints().values())[-1])
    exact = net.values(boards)
    assert all(o["m"] == sorted(p.uci(m) for m in p.legal_moves) for o, p in zip(out, boards)), "legal moves differ"
    assert all(o["f"] == sorted(features(p).tolist()) for o, p in zip(out, boards)), "features differ"
    worst, tv = max(abs(o["v"] - v) for o, v in zip(out, exact)), 0
    for o, p in zip(out[:20], boards):
        q = np.empty(64)
        sp.noisy_probabilities(net.angles([p])[0, 0].astype(float), 6, 3, 0, heron_noise(10), q)
        tv = max(tv, abs(np.array(o["z"]) - q).sum() / 2)
    print(f"{n} positions: same moves, same table rows; values differ by at most {worst:.4f}, noisy distributions by {tv:.4f} (8-bit weights)")
    assert worst < 0.05 and tv < 0.05


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    if not ap.parse_args().check_only:
        write()
    check()
