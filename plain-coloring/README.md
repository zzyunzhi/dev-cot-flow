# Graph coloring with terminal verification

The three policies use the same two-layer Transformer with full attention over all vertices. Each head learns three relation biases for self, edge and nonedge. The biases start at zero. The network also sees the current colors or blanks, the pinned vertex flag and the call time. All nine models were trained independently from scratch.

Fixed-order AR assigns one blank per call in index order. Learned-order AR samples a blank and then its color. Parallel flow starts from a uniformly random board and updates all free vertices together using per-call rates. Initial color updates are uniform. Vertex 0 stays red. The reward is one for a proper final coloring and zero otherwise.

Each seed (11, 23, 47) sees the same graph stream across policies. The 2,400 batches randomly mix sizes 6, 9, 12 and 15 with 600 batches per size. Each graph has 4n/3 edges. Each batch contains eight graphs with eight trajectories per graph. Training includes unsolvable instances. GRPO uses two Adam passes, a ratio clipped at 0.8 and 1.2, and a color entropy coefficient of 0.06 for AR and zero for flow. The checkpoint at batch 2,400 is evaluated.

## Reading the data

The first test set uses 96 graphs per density at 24 vertices and 48 at 40. The second uses 48 per density at each size. Further dense panels cover 12 through 40 vertices in increments of four. Mean degree is about 2.67 for sparse and 4.58 for dense instances. Validation uses 24 graphs per density at 14, 22 and 34 vertices. Evaluation graphs are colorable.

* In results.csv and seeds.csv, test and new denote the first and second test sets. At n−1 calls, pass1 averages the four individual binary outcomes for each graph and seed. Pass4 records success in any of the four attempts. Each call evaluates a single board.
* Heat records one uninterrupted flow attempt per graph, seed and budget. For each budget, sort that many independent uniform times on the unit interval. Only the final board counts. The validation split also includes a dense budget sweep.
* The effort file compares four attempts of n−1 calls to one of 4(n−1) calls. The training file gives success over the last 100 batches per size, including unsolvable graphs. Each raw scores file records counts in graph order, one digit per graph.
* The three-seed averages include every fit. In particular flow seed 11 learned poorly. The other two fits performed substantially better. The note reports a separate study of flow with randomly initialized relation biases.

## Reproduction

Extract evidence.zip into an empty directory. The archive contains the nine initial and nine final checkpoints, training logs, graphs, source code and per-graph counts. The original run used Python 3.12, NumPy 2.4.0 and PyTorch 2.9.1 on CPU. Run these checks from the extracted directory.

```sh
python -B checks.py
python -B verify.py
python -B summarize.py
```

For a full rerun, copy only the Python and JSON files into a new directory and run the following commands there. To replay the published final checkpoints without training, also copy the runs directory and skip the first command. The number of concurrent workers defaults to one.

```sh
python -B run.py
python -B evaluate_all.py
python -B effort.py
python -B summarize.py
python -B verify.py
```
