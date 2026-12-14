# Learning, clock laws, and a structured scratchpad

Use [training.csv](training.csv) for the on-policy training curves and [evaluation.csv](evaluation.csv) for frozen checkpoint evaluations. [clock-matrix.csv](clock-matrix.csv) includes the three clocks with training and test laws identified separately. [crossover.csv](crossover.csv) combines full site and color distributions from separately trained networks. [paired.csv](paired.csv) contains differences as fractions. [replay.csv](replay.csv) verifies the original checkpoints and [training-checks.csv](training-checks.csv) counts training calls and graph draws. The [archive](evidence.zip) contains the code, model weights, graph panels, training logs and per-graph outcomes.

## Data and scoring

The six-vertex bank contains all labeled graphs with eight edges except the reserved edge lists in graphs.json. Of 6,309 instances, 5,769 are three-colorable. Sampling with replacement includes unsolvable instances. Each actor sees the full graph, the pinned red first vertex, other colors or blanks and a scalar time. The unsupervised scratch symbols have their own embeddings. The sole feedback is validity of the final coloring.

All main actors train for 2,400 batches of eight graphs and eight rollouts per graph, with two clipped GRPO passes. Seeds 11, 23 and 47 share graph streams across methods. Fixed and learned-order AR use an entropy coefficient of 0.06 on the conditional color distribution at the recorded site. Flow redraws all free vertices using its trained readout scale 0.2. Learned order adds a 32-parameter linear scorer shared across blank vertices. The log probability of a recorded action sums the site and color log probabilities. The order choice receives no entropy bonus.

The training curves report the mean success in 100-batch blocks, including unsolvable graphs. The held-out evaluation uses all 96 sparse (32 edges) and 96 dense (55 edges) 24-vertex graphs in fresh.json. We reuse these graphs across checkpoints and exploratory analyses. In forty.json we draw 48 more graphs at 40 vertices per density, with 53 and 92 edges. Both datasets use uniform labeled edge sets, rejecting duplicates and graphs without a proper three-coloring. We also checked for isomorphic copies across these 288 graphs. The 40-vertex test uses the original 2,400-batch checkpoint and 39 calls per trial. The additional dense panel in the earlier order study is separate.

One trial costs one forward evaluation of one board per call, regardless of batching. Each trial ends with one verifier check. All evaluations run 16 attempts per graph per seed with common input randomness across checkpoints. Pass@k is the fraction of nonoverlapping groups of k trials with a success. The CSV files report fractions. Seed all pools equally sized samples. Use bridge for the fixed-count random clock, mean for deterministic mean times, and deadline for a Poisson count with mean equal to the number of free vertices. The deadline cuts AR off at completion and an unfinished board fails. The three main policies are fixed, order and flow. det and pois denote learned-order networks trained on the deterministic and deadline schedules. In clock-matrix.csv they are all labeled order with their own clock columns. Check paired.csv for 95% percentile intervals resampling graphs 10,000 times conditional on the three fitted seeds. These intervals exclude retraining uncertainty and multiple-comparison corrections.

## Controls

Each original actor was retrained from scratch through 4,800 batches. The 2,400-batch tensors match the nine reference checkpoints exactly. The extended runs keep the same optimizer and graph stream. We use the original comparison point and report the extension separately. Each dot on the test curves uses the same full test budget. Training and testing scores have different denominators. Reference per-graph records for fixed-order and flow clock cells come from the companion clock study. The hidden scratchpad and site crossover are interventions and are excluded from the main ranking.

The structured scratchpad is an append-only sequence of three-way categorical symbols, one per free vertex, followed by a complete fixed-order answer sequence. Both phases use the same Transformer and output head. Scratch and phase embeddings are learned, with a zero contribution from unwritten scratch entries. Both kinds of decisions receive the same coefficient 0.06 on entropy. Scratch symbols are sampled with no intermediate scoring or supervision. At 1,200 batches the rollout budget matches a 2,400-batch direct AR actor. At 2,400 batches the reward count matches. At inference one scratchpad trajectory takes 46 calls at 24 vertices. scratch_hidden uses the same sampled symbols but replaces their embeddings with blank embeddings for the final answer phase. This breaks a trained input dependency and is not a retrained control.

The crossover takes the entire site distribution from one frozen learned-order network and the entire conditional color distribution from another. Both evaluate the current board. Sampling randomness is fixed within columns. The diagonal reuses one network. The other cells cost two calls per write. The last two diagnostic columns in the raw evaluation logs count early opportunities for selecting a forced site at all visited states. The separate order study restricts the same calculation to globally viable states.

## Reproduction

Extract the archive in its own directory. The recorded environment used Python 3.12.8, PyTorch 2.9.1, NumPy 2.4.0 and NetworkX 3.6.1. These commands check the weights, inputs, per-graph outcome counts and aggregate summaries without retraining.

```sh
python3.12 -B audit.py
python3.12 -B summarize.py
```

For a fresh replay, copy the top-level Python and JSON files plus reference/ to a new directory with an empty runs/ folder. The commands below train all actors and evaluate the saved checkpoints. panels.py also regenerates forty.json. To evaluate existing checkpoints, copy their .pt files and training CSVs into runs/ and skip training. The evaluation code skips output files that already exist. Numerical environments can affect exact replay.

```sh
python3.12 -B panels.py
for s in 11 23 47
do
  python3.12 -B fixed_ar.py entropy "$s"
  python3.12 -B actors.py order "$s"
  python3.12 -B bridge.py flow "$s"
  python3.12 -B actors.py mean "$s"
  python3.12 -B learned_deadline.py "$s"
  python3.12 -B scratch.py "$s"
  for m in fixed order flow det pois scratch
  do
    python3.12 -B evaluate.py "$m" "$s"
  done
done
python3.12 -B cross.py
python3.12 -B audit.py
python3.12 -B summarize.py
```

The archive includes original 2,400-batch weights under reference/ only for equality checks. The clock study documents how to regenerate the original reference comparisons.
