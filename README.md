# quantumchess

Two quantum circuits play chess against each other, and you can turn the noise up and watch the game fall apart.

- **Rules as an oracle.** A reversible circuit decides legality for all 4096 from/to pairs in superposition, checked against `python-chess`.
- **Moves by interference.** Decisions are Grover steps over a few candidates, or samples from amplitudes that store legality and value. Without noise an illegal move has probability exactly 0.
- **Quantum evaluation.** A 6-qubit data re-uploading circuit scores every candidate.
- **Error detection.** Decisions can run on logical qubits of the [[4,2,2]] code.
- **One code path** for ideal simulation, scaled Heron noise and real IBM hardware (at most 155 qubits).

The paper with proofs, circuits and results is [`paper/paper.pdf`](paper/paper.pdf). [`docs/replay.html`](docs/replay.html) replays four games; open it in a browser.

## Install and play

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'

quantumchess play --white ideal --black noisy:10 --html game.html   # live in the terminal, replay in the browser
quantumchess play --white noisy:1 --black noisy:30 --kernel amplitude
quantumchess play --white noisy:1 --black minimax2                  # against classical search
quantumchess oracle --fen "<FEN>"                                   # the rules oracle on any position
pytest
```

| Player | Meaning |
|---|---|
| `ideal` | exact gates, finite shots |
| `noisy:K` | Heron r3 calibration with all error rates × K |
| `noisy:K@FakeTorino` | another calibration snapshot (r1; `FakeMarrakesh` is r2) |
| `coin` | fair random bits instead of a quantum device (control) |
| `fake:FakePittsburgh` | per-qubit Heron snapshot through the hardware code path (slow) |
| `ibm:ibm_pittsburgh`, `ibm:least_busy` | real QPU |

`--kernel duel422` (default) is the error-detected player. `amplitude` stores the whole policy in amplitudes; it is the more
quantum and the more fragile one, so use it to see noise. `duel` is the bare version of `duel422`.

## Run on an IBM Heron

Save your credentials once with `QiskitRuntimeService.save_account(...)`, then:

```bash
quantumchess estimate ibm:ibm_pittsburgh             # circuit sizes, expected fidelity, shots; submits nothing
quantumchess hardware-study ibm:ibm_pittsburgh --kernel amplitude --positions 2 --folds 1 3 --confirm
quantumchess play --white ibm:ibm_pittsburgh --black ideal --max-plies 6 --confirm
```

- Nothing is submitted without `--confirm`; `--max-qpu-seconds` caps each job (default 60).
- One move is about 5 jobs and 10,000 shots, roughly 3 s of QPU time plus overhead and queueing. Start with the study, not a game.
- XY4 dynamical decoupling and gate/measurement twirling are on. `+fold3` after a device name triples every CZ: the noise knob on real hardware.
- Job ids are written to `runs/ibm_jobs.jsonl` before waiting for results.

This path is tested against a simulated Heron backend. **It has not yet been run on a real QPU.**

## What is and is not quantum here

It is not a stronger chess computer: a conventional engine beats it easily, there is no speed-up at this size, and the quantum
evaluator performs the same as a linear model on the same features. On small devices a classical step evaluates the oracle before loading it.
What is genuinely quantum, and tested against a control: every decision of the default `duel422` player is a Grover step, and the
same circuit without coherence gives a uniformly random answer. The `amplitude` player switches amplification on only where it
helps (about half of its circuits at Heron noise); otherwise it samples the amplitudes it loaded, which a classical sampler could also do.

## Layout

| Path | Content |
|---|---|
| `src/quantumchess/rules_oracle.py` | reversible rules circuit (555 logical qubits), exact simulation, Qiskit export |
| `src/quantumchess/kernels.py` | amplitude loader and amplification, bare and [[4,2,2]] duels |
| `src/quantumchess/value_net.py`, `features.py` | quantum evaluator and its input |
| `src/quantumchess/devices.py` | ideal, noisy, fake and IBM devices; tiling; CZ folding |
| `src/quantumchess/brain.py`, `arena.py`, `render.py` | player, arbiter, terminal and HTML views |
| `scripts/verify_claims.py` | checks the paper's theorems numerically |
| `scripts/run_studies.py`, `make_paper.py` | regenerate data, figures and every measured number |

`make_dataset.py` needs a Stockfish binary, `train_value_net.py` needs `pip install -e '.[train]'`, and `make_paper.py` needs
`matplotlib` and `pylatexenc`. `python-chess` is GPL-3.0, which matters if you redistribute this.
