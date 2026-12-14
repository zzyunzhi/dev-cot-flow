# Which graph search decisions transfer?

The rates in [decisions.csv](decisions.csv) are fractions. For pooled values use seed = all. [paired.csv](paired.csv) reports the difference a minus b, with 95% graph bootstrap intervals conditional on the three fitted seeds. [survival.csv](survival.csv) describes irreversible errors and forced vertices. [learning.csv](learning.csv) counts groups with a reward contrast. [refresh.csv](refresh.csv) changes the frequency of reading the board throughout a run. [last.csv](last.csv) changes it only in the final round. [restarts.csv](restarts.csv) gives success for groups of one, two, four and eight independent attempts on the main dense panel. The [archive](evidence.zip) includes model weights, graph panels, code, per-graph outcomes, training logs, recorded AR trajectories and summaries.

## Design

The fixed-order AR and parallel models are the fixed-count, random-time checkpoints from the clock study. The training seeds are 11, 23 and 47. Each new actor received the same 2,400 batches of eight graphs, eight runs per graph, two passes of clipped GRPO and one validity bit for each trajectory. The training bank contains 6,309 labeled six-vertex graphs with eight edges, including unsolvable cases. The networks have two width-32 attention blocks. Each learned site selector adds a zero-initialized linear score on the normalized final features, with 32 weights. At each call the actor samples a site and a color, and training scores their joint log probability. Both AR policies use an entropy bonus of 0.06 for the conditional color distribution at the recorded site. No site bonus is used. The editors have no bonus. Editors share one random initial board within a training group, with independent initial boards at test.

We reuse the clock panel of 96 sparse and 96 dense colorable 24-vertex graphs in fresh.json. The additional panel in additional.json has 96 more colorable 24-vertex graphs with 55 edges. We rejected duplicate labeled edge sets in the two supplied banks. No checkpoint was selected on the additional panel. Each trial uses one red clue, 23 ordered uniform times, and one final check. Each model runs 16 trials per graph per seed. Four consecutive trials form a group. The pass4 column counts the fraction of groups with a valid result. For the hand-coded baselines the seeds control only sampling. The number of calls measures sequential computation per board. The fixed-order model can evaluate one query in the final block, so costs differ. Intervals resample the 96 graph indices 10,000 times and keep seeds and attempts together. They do not account for training variability or multiple exploratory comparisons.

## Policy and diagnostic keys

* fixed uses index order. order samples a vertex among blanks. order_fixed and order_uniform override its site rule at inference. flow redraws all free vertices in parallel.
* once and revise are trained serial editors. Both start with complete boards and use the flow color distribution at a single chosen site. once masks visited sites in the selector, including a site whose color stayed unchanged. revise can revisit any free site. cap tests the revise weights with the mask and release tests the once weights without it. visits counts distinct selected vertices. blocked means at least one initially conflicting edge had neither endpoint selected. That implies failure. changes counts actual writes to a different value.
* In the entropy ablation, no_bonus is the fixed-order policy trained without entropy. distinct counts distinct terminal boards per group of four, valid or invalid. The last 1,000 batches per seed enter learning.csv.
* On the additional panel, fixed_saturation and order_saturation pair the indicated color network with a maximum-saturation vertex chosen uniformly among ties. legal_fixed and legal_saturation draw uniformly among colors absent from the selected vertex's already colored neighbors. If none exists the trajectory is doomed, so a dummy uniform draw finishes it. These rules use graph-specific information and require no network for the color choice.
* path_probe.py enumerates valid completions offline. The first impossible write is recorded as 24 for a solution. The early forced-choice statistic counts visits before the first four writes with a viable prefix and both forced and unforced blanks. uniform_expected sums the fraction of forced blanks over exactly those visits. These are visited states, including repetitions.
* sweep.py uses 23 rounds and one proposal per free site per round. Width 23 exactly replays the original parallel actor's per-graph successes. Width 6 uses four groups of sizes 6, 6, 6, 5. Width 1 queries only the updated vertex in the last block. last.py uses a separate full-output implementation to split the last round alone. Splitting writes without refreshing the input must give identical boards. These tests hold proposals fixed and vary network calls. Only the serial retraining tests have matching call counts.

## Reproduction

Extract the archive in its own directory. Python, PyTorch and NumPy versions are in versions.txt. Recompute the summaries without training or loading weights with this command.

```sh
python3.12 -B summary.py
```

For an independent replay, run the following commands from a copy. They replace the evaluation records there. Supplied final checkpoints skip retraining. To train again in a clean copy, start with an empty runs directory and retain the top-level scripts, JSON files and clocks.csv. Numerical differences across environments can affect training. The comparison with recorded clocks.csv assumes the original checkpoints.

```sh
for s in 11 23 47
do
  python3.12 -B bridge.py ar "$s" random
  python3.12 -B fixed_ar.py entropy "$s" random
  python3.12 -B bridge.py flow "$s" random
  python3.12 -B compare.py "$s" bridge flow
  for m in order once revise
  do
    python3.12 -B actors.py "$m" "$s"
  done
  for m in fixed order once revise cap release
  do
    python3.12 -B measure.py "$m" "$s"
  done
  python3.12 -B confirm.py "$s"
  python3.12 -B sweep.py "$s"
  python3.12 -B last.py "$s"
done
python3.12 -B greedy.py
python3.12 -B path_probe.py
python3.12 -B summary.py
```

Running confirm.py without arguments regenerates the additional graph panel from its fixed random seed. The separate clock study contains the original training and timing controls.

The optional split.py check uses NetworkX 3.6.1 and verifies that the 416 archived graphs of size 24 are pairwise nonisomorphic, even when the pinned vertex may move.
