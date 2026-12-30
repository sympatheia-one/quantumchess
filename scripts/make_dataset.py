"""Label every legal move of many positions with Stockfish (centipawns, mover's view).

    python scripts/make_dataset.py out.npz --positions 3000 --engine /usr/games/stockfish
"""
import argparse
import random
from multiprocessing import Pool

import chess
import chess.engine
import numpy as np

from quantumchess.features import feature_matrix


def random_position(rng, engine):
    """A plausible mid-game: engine moves at depth 1 mixed with random ones."""
    while True:
        board = chess.Board()
        for _ in range(rng.randint(4, 90)):
            if board.is_game_over():
                break
            if rng.random() < 0.35:
                board.push(rng.choice(list(board.legal_moves)))
            else:
                board.push(engine.play(board, chess.engine.Limit(depth=1)).move)
        if not board.is_game_over() and board.legal_moves.count() >= 4:
            return board


def job(args):
    path, seed, count, depth = args
    rng = random.Random(seed)
    rows = []
    with chess.engine.SimpleEngine.popen_uci(path) as engine:
        engine.configure({"Threads": 1})
        while len(rows) < count:
            board = random_position(rng, engine)
            moves = [m for m in board.legal_moves if m.promotion in (None, chess.QUEEN)]
            info = engine.analyse(board, chess.engine.Limit(depth=depth), multipv=len(moves), root_moves=moves)
            score = {i["pv"][0]: i["score"].pov(board.turn).score(mate_score=3000) for i in info if "pv" in i}
            if len(score) != len(moves):
                continue
            rows.append((board.fen(), feature_matrix(board, moves), [m.uci() for m in moves],
                         np.clip([score[m] for m in moves], -2000, 2000)))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--positions", type=int, default=3000)
    ap.add_argument("--engine", default="/usr/games/stockfish")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    chunk = 25
    jobs = [(a.engine, a.seed * 10**6 + i, chunk, a.depth) for i in range(-(-a.positions // chunk))]
    with Pool(a.workers) as pool:
        rows = [r for part in pool.imap(job, jobs) for r in part]
    np.savez_compressed(a.out, fens=[r[0] for r in rows], sizes=[len(r[1]) for r in rows],
                        features=np.concatenate([r[1] for r in rows]),
                        moves=np.concatenate([r[2] for r in rows]),
                        cp=np.concatenate([r[3] for r in rows]))
    print(f"{len(rows)} positions, {sum(len(r[1]) for r in rows)} moves -> {a.out}")
