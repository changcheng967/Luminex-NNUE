# A trainer for one Tesla T4

This folder trains the networks of the chess engine Luminex on a single Tesla T4 with 16 GB. The kernels are written by hand in CUDA and compiled when a run starts. PyTorch holds the arrays and moves the small layers.

A step reads 131,072 positions. It takes 35 milliseconds, so the card works through 3.7 million positions a second. The same network in plain PyTorch makes 1.2 steps a second there, this trainer 28.

## What is where

| File | What it does |
|---|---|
| `train.py` | one job of a run: it goes on from the last saved state, trains until its time is up and saves. Its first lines explain every setting |
| `runs/` | one file for each run, and a list of runs for each card |
| `feed.cpp`, `feed.py`, `rings.py` | read training positions from Hugging Face while the run goes on, choose what still teaches, and keep them on the card |
| `rows.h`, `lists.h`, `lists.py` | find the rows of every position's inputs |
| `board.h`, `board.py` | the table of pieces and squares by the place of the own king, the first layer and the second |
| `pairs.h`, `pairs.py` | the table of attacks, pawn shapes, balance and passed pawns |
| `tail.h`, `tail.py`, `smalls.py` | the small layers and the loss, other forms of them for experiments |
| `curve.py` | how a loss reads the values so that they keep their spread under another power or another mix |
| `step.py` | one whole training step |
| `ref.py` | the same step in plain PyTorch, slow and simple. Every kernel is compared with it |
| `heldout.py`, `kinds.py` | how far a network is from Leela on positions that it never trained on |
| `net.py` | reads and writes the engine's network file |
| `state.py`, `store.py` | save a run and take it up again |
| `ci/` | the scripts that the jobs run |

Leela's network BT4 runs here too, for positions that no public set holds:

| File | What it does |
|---|---|
| `leela.py` | her network in PyTorch, checked against the values of lc0. It gives the value of a position at one look and the move that she likes most |
| `score.py` | puts new positions through it and stores them as rows that the trainer reads |
| `offpath.cpp` | makes positions one quiet move off her games |
| `own.cpp` | takes positions out of the engine's own test games, those first in which our network errs most |
| `search.cpp`, `search.py` | a search with her network over all positions of many games at once |

The rows are public on Hugging Face as [luminex-training-data](https://huggingface.co/datasets/changcheng967/luminex-training-data).

## How to run it

A run needs Python with PyTorch 2.9 or newer, g++, the headers of libcurl, and a folder with the two held-out sets, which lie in the project that runs the jobs (https://gitlab.com/luminex-chess/luminex-training, file HELDOUT.md).

```
python t4/train.py t4/runs/K0.json --data FOLDER
python t4/train.py t4/runs/K0.json --data FOLDER --minutes 4 --steps 300 --save-now
```

The first line trains a network in 50,000 steps, about 35 minutes. The second tries everything once in a few minutes: a short run, its saved state, a second trainer that loads it, and the engine's file.

`bash t4/ci/check.sh` compares all kernels with the plain reference and runs that short form for several kinds of runs. A change goes to the training branch only after it has passed.

## Whose work is in it

The code is ours. The network's shape rests on NNUE by Yu Nasu and on ideas of Stockfish, Triumviratus, Pawnocchio and others, which the engine's `docs/NNUE.md` names one by one. Weights move by AdamW (Loshchilov and Hutter) with the largest second moment kept (Reddi, Kale and Kumar).

The search follows the rules of lc0, and the input and the layers of BT4 are written after its source.

The positions come from games and searches of Leela Chess Zero and Stockfish, and every value is that of Leela's network BT4. xushawn, linrock, vondele and the Leela community have published them under the Open Database License, the sets are named in `feed.py`.
