# quantumchess

Two games, played by measuring small quantum circuits.

- **Minishogi** (`quantumshogi`, 5 × 5 board): the player taught itself from random angles, can go on learning on the QPU, and
  plays you. Start here. Paper: [`paper/minishogi.pdf`](paper/minishogi.pdf)
- **Chess** (`quantumchess`): the move is chosen by interference, and you can turn the noise up and watch the game fall apart.
  Paper: [`paper/paper.pdf`](paper/paper.pdf)

Both run on an ideal simulator, on simulated IBM Heron noise, and through the same code on a real Heron (at most 155 qubits, plain
jobs only, no session). Minishogi has been measured, played and trained on `ibm_kingston`, and measured on `ibm_fez`. The chess program
has only run on simulators. There is no quantum advantage in either, and none is claimed.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt     # optional: the exact versions behind the paper
pip install -e '.[dev]'
pytest
```

## Minishogi

To play in the browser, open [`docs/shogi/index.html`](docs/shogi/index.html). It needs only the three files in `docs/shogi`, so you can copy that
folder anywhere; no server, Python or internet connection. In the terminal:

```bash
quantumshogi play                                  # you against the trained circuit at Heron noise
quantumshogi play --primed-on 0 runs/novice.json   # against the untrained one
quantumshogi play --device sim:10 runs/noisy.json  # with ten times the errors
quantumshogi oracle                                # the rules as a reversible circuit, checked on a position
```

Moves are typed as `b1b2`, promotion as `a4a5+`, drops as `P@c3`. The first player has capital letters.

**How it works.** Each of the twelve pieces turns six qubits by learned angles that depend on its square, its kind and whether it is
attacked or defended. The turns add up to one circuit per board. Every legal move gives a board; the board with the best measured
value is played. Four such circuits vote.

**How it learned.** It plays itself, looks one move ahead, and pulls each board's value towards what it saw there. It starts from
random angles and knows only the rules. Six snapshots of this training ship in `src/quantumshogi/data`; `--primed-on` picks one.

**Where the weights are.** In those files, on your computer: per circuit a table of 2021 × 42 angles and 64 scores. For every board the
program adds up 13 rows of the table and sends the 42 sums. The QPU starts each shot from blank qubits and stores nothing.

**What a real QPU did.** `ibm_kingston` won six of ten games against the engine Fairy-Stockfish at level 0 (its scale runs from -20 to 20) and
two of ten at level 10. A second circuit learned on the QPU from random angles in 120 jobs, 30 minutes of processor time: its score against
a greedy player went from 36% to 65%. With random bits in place of the QPU it does not rise. To see both from the raw bits:
[`docs/shogi/qpu.html`](docs/shogi/qpu.html) replays the ten games, and `scripts/shogi_relearn.py curve qpu` repeats the training.
To play against what the QPU learned (a beginner): `quantumshogi play --weights results/shogi_hw_learned_ibm_kingston_8x8x1024x120.npz runs/q.json`.

**Quantum effects**

- *In the circuits that are executed.* All 100,641 circuits of the training on `ibm_kingston` fit the full circuit
  better than the same circuit without coherence, in which each qubit is a classical bit flipped with learned odds. An entanglement
  witness, fixed before the run, is negative by more than five standard errors in 69 of 76 game circuits, and in none of 76 without CZ gates.
- *In learning to play.* We find no effect of coherence on the full board. Trained from scratch with separately tuned settings, the
  coherent circuit scores 45% against a two-ply search and the model without coherence 44% (p = 0.69, eight runs each). CZ gates have no
  significant effect either. Coherence does help when the position has to pass through a memory of one to four units. Six qubits are easy
  to simulate.

What was learned is a table of numbers on your computer. The host computer applies the rules, spots a mate in one, marks which pieces are attacked
and defended, and adds up the angles. The QPU turns 42 angles into bitstrings, and their average score decides the move.

### On a real Heron

Save your credentials once, on your own machine (never in this repository):

```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(token="<API key>", instance="<instance CRN>")
```

```bash
quantumshogi estimate --device ibm:least_busy                               # sizes and QPU time; submits nothing
quantumshogi play runs/g1.json --device ibm:least_busy --confirm            # a real game, one job per move
quantumshogi play runs/g1.json --move b1b2 --no-wait --confirm              # submit and leave; run again to collect
quantumshogi learn runs/t1.json --device ibm:least_busy --updates 20 --confirm --out mine.npz
quantumshogi play runs/g2.json --weights mine.npz                           # play against what it learned there
```

- A move is one job of about 140 circuits. We estimate 2 to 3 s of QPU time per move, so about a minute and a half for a game. The program prints the
  real figure after every move; trust that.
- A training update is one job of about 12 s. `--budget` stops either command after that many QPU seconds (900 for a game, 10800 for training).
- Everything is kept in the file you name. Stop with Ctrl-C and run the same command again; no job is sent twice. `--retry` resubmits
  jobs that failed.

### Reproduce

```bash
python scripts/shogi_train.py prime                 # the shipped weights; about 35 minutes on four cores
python scripts/shogi_train.py arm "tanh layer"      # one control run; see --help for the others
python scripts/shogi_studies.py ladder              # and noise, shots, mates, foresight, replies, fairy, stream, device, openings, rules, magic
python scripts/shogi_hardware.py values             # QPU experiments, on the simulator; --device ibm:NAME --confirm uses QPU time
python scripts/shogi_relearn.py curve qpu            # the training on the QPU again, from the bits it returned
python scripts/shogi_quantum.py bits                 # do the QPU's bits need coherence and CZ gates? offline
python scripts/shogi_quantum.py witness              # entanglement test, simulated; --device ibm:NAME --confirm uses QPU time
python scripts/shogi_coherence.py report             # coherent circuit and three classical models, each tuned; also tune, confirm
python scripts/shogi_wiring.py report                # CZ gates with two wirings; also tune, confirm
python scripts/shogi_paper.py                       # figures and numbers of the paper
python scripts/shogi_page.py                        # weights for the browser, checked against the Python
```

`fairy` needs the `fairy-stockfish` program and `rules` needs `pip install pyffish`.

| Path | Content |
|---|---|
| `src/quantumshogi/rules.py` | the rules in plain Python |
| `src/quantumshogi/net.py` | from a board to angles, the circuit in numpy and in Qiskit |
| `src/quantumshogi/engine.py` | the player |
| `src/quantumshogi/learn.py` | training on the device: play, targets and gradients in one job |
| `src/quantumshogi/selfplay.py` | the same rules and circuit compiled with Numba, for training and studies |
| `src/quantumshogi/oracle.py` | the rules as a 145-qubit reversible circuit |
| `src/quantumshogi/match.py`, `cli.py` | resumable games, command line |

## Chess

- **Rules as an oracle.** A reversible circuit decides legality for all 4096 from/to pairs in superposition, checked against `python-chess`.
- **Moves by interference.** Decisions are Grover steps over a few candidates, or samples from amplitudes that store legality and value. Without noise an illegal move has probability exactly 0.
- **Quantum evaluation.** A 6-qubit data re-uploading circuit scores every candidate.
- **Error detection.** Decisions can run on logical qubits of the [[4,2,2]] code.

[`docs/replay.html`](docs/replay.html) replays four games; open it in a browser.


```bash
quantumchess play --white ideal --black noisy:10 --html game.html   # live in the terminal, replay in the browser
quantumchess play --white noisy:1 --black noisy:30 --kernel amplitude
quantumchess play --white noisy:1 --black minimax2                  # against classical search
quantumchess oracle --fen "<FEN>"                                   # the rules oracle on any position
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

### Run it on an IBM Heron

Save your credentials as shown above.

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

### What is and is not quantum here

It is not a stronger chess computer: a conventional engine beats it easily, there is no speed-up at this size, and the quantum
evaluator performs the same as a linear model on the same features. On small devices a classical step evaluates the oracle before loading it.
What is quantum here, and tested against a control: every decision of the default `duel422` player is a Grover step, and the
same circuit without coherence gives a uniformly random answer. The `amplitude` player switches amplification on only where it
helps (about half of its circuits at Heron noise); otherwise it samples the amplitudes it loaded, which a classical sampler could also do.

The four-way search in the [[4,2,2]] code was run on IBM hardware by Pokharel and Lidar (arXiv:2211.04543) before us; what is added here is
its use as a chess decision and an error budget. The player can also teach itself: `scripts/self_teach.py` starts from random weights, loads
move, reply and outcome into one register, and learns from the shots whose flag says the line went well. Prior work is listed in the paper.

### Layout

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

## License

The code, the trained weights and the measured data are available under the [MIT License](LICENSE). The text and figures of the papers in
`paper/` are not covered by it.
