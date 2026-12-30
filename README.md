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

Save your credentials once, on your own machine (never in this repository):

```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(token="<API key>", instance="<instance CRN>")
```

**1. Check that the quantum effect survives.** One job per noise level, both queued together:

```bash
quantumchess prove ibm:least_busy --confirm --no-wait     # submit; the machine it picks is then fixed
quantumchess prove ibm:least_busy --confirm --no-wait     # run again later: prints the results once they are in
```

Without coherence the good move is measured 12.5 % of the time. If `interference, k=2` is not clearly above that, stop here:
the player would be a lottery on that machine.

**2. Play a real game.** You against the QPU, as a correspondence game kept in one file:

```bash
quantumchess match runs/game1.json --device ibm:least_busy --human white --html game1.html --confirm
```

Type your moves (`e4`, `Nf3`, `O-O`). Each reply takes about five jobs that depend on each other, so it may take minutes or
hours. Stop with Ctrl-C whenever you like; the same command continues where it stopped, without sending any job twice.
To fire and forget, add `--no-wait`, and pass your move with `--move Nf3`.

- Only plain jobs are used: no session and no batch, so it works on the Open Plan.
- `--budget 900` (default) stops the game from submitting after 900 s of QPU time. `--max-qpu-seconds 60` caps each job.
- Expect very roughly 10-15 s of QPU time per reply, so about 10 minutes for 40 moves. The program prints the real figure after
  every reply; trust that. `--evaluator exact` scores moves in simulation and saves one job per reply.
- `--retry` resubmits jobs that ended in an error. Practise for free with `--device noisy:1`.

**3. Noise study** at 1x, 3x and 5x the CZ gates: `quantumchess hardware-study ibm:ibm_pittsburgh --kernel amplitude --positions 2 --confirm`

`quantumchess estimate ibm:ibm_pittsburgh` shows circuit sizes and shots without submitting anything. XY4 dynamical decoupling and
gate/measurement twirling are on. Job ids are written to `runs/ibm_jobs.jsonl`.

This path is tested against IBM's simulated Heron backends and a mock job queue. **It has not yet been run on a real QPU.**

## What is and is not quantum here

It is not a stronger chess computer: a conventional engine beats it easily, there is no speed-up at this size, and the quantum
evaluator performs the same as a linear model on the same features. On small devices a classical step evaluates the oracle before loading it.
What is quantum here, and tested against a control: every decision of the default `duel422` player is a Grover step, and the
same circuit without coherence gives a uniformly random answer. The `amplitude` player switches amplification on only where it
helps (about half of its circuits at Heron noise); otherwise it samples the amplitudes it loaded, which a classical sampler could also do.

The four-way search in the [[4,2,2]] code was run on IBM hardware by Pokharel and Lidar (arXiv:2211.04543) before us; what is added here is
its use as a chess decision and an error budget. The player can also teach itself: `scripts/self_teach.py` starts from random weights, loads
move, reply and outcome into one register, and learns from the shots whose flag says the line went well. Prior work is listed in the paper.

## Layout

| Path | Content |
|---|---|
| `src/quantumchess/rules_oracle.py` | reversible rules circuit (555 logical qubits), exact simulation, Qiskit export |
| `src/quantumchess/kernels.py` | amplitude loader and amplification, bare and [[4,2,2]] duels |
| `src/quantumchess/value_net.py`, `features.py` | quantum evaluator and its input |
| `src/quantumchess/devices.py` | ideal, noisy, fake and IBM devices; tiling; CZ folding |
| `src/quantumchess/brain.py`, `arena.py`, `render.py` | player, arbiter, terminal and HTML views |
| `src/quantumchess/match.py`, `proof.py` | resumable game against a QPU; hardware test of the paper's predictions |
| `scripts/verify_claims.py` | checks the paper's theorems numerically |
| `scripts/self_teach.py`, `generality.py` | looking ahead and learning without a teacher; which findings generalise |
| `scripts/run_studies.py`, `make_paper.py` | regenerate data, figures and every measured number |

`make_dataset.py` needs a Stockfish binary, `train_value_net.py` needs `pip install -e '.[train]'`, and `make_paper.py` needs
`matplotlib` and `pylatexenc`. `python-chess` is GPL-3.0, which matters if you redistribute this.
