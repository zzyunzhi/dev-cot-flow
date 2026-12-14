# Learning to edit a coloring from a terminal reward

This study asks whether keeping some information between the first few edits or learning a value function during training changes how quickly a parallel editor learns and how far it transfers. The [study design](design.md) fixes the decision rule before scoring. See [the note](../../../inference-as-search.html#flow-credit) for the derivation.

## What changed

| Arm | Advantage estimator | Initial one-site transition |
| --- | --- | --- |
| group0 | GRPO | Uniform redraw |
| group2 | GRPO | Two-call half-life |
| critic0 | Actor–critic | Uniform redraw |
| critic2 | Actor–critic | Two-call half-life |

All 12 fits start from scratch with global attention. A dedicated random stream initializes the two 3 × 4 relation tables with Xavier-uniform draws. It gives every label the same distribution. The relation labels, tokens and legal output alphabet still come from the domain. The actor runs without a legality filter or inference-time critic. The actor is the same two-layer width-32 graph Transformer in all four settings.

Each setting starts from the same distribution of uniformly random boards, with vertex 0 fixed red. The only change in actor parameters between half-lives is the initial bias of the three-color output layer. With two calls of memory the initial probability of retaining a color is (1 + √2)/3. This is a starting parameter. Training immediately begins to change it.

## Training and evaluation

* Each seed (11, 23, 47) uses 2,400 batches. The shuffled stream contains 600 batches at each size 6, 9, 12 and 15. Draw eight labeled graphs per batch with 4n/3 edges, allowing unsolvable instances. At n = 6, remove reserved graphs and draw from the remaining 6,309. Eight attempts share the same starting board for each graph. Within each seed, all arms use identical graph streams, initial boards, clock draws and uniforms for sampling.
* One call resamples all free vertices independently conditional on the same board. The clock gives N = n − 1 calls at sorted independent uniform times. The terminal outcome is one if adjacent colors differ on every edge. Each fit uses 1,459,200 rollout calls. Inference reads only the actor and scores the final board once.
* Both estimators use two passes over the rollout with joint board probability ratios clipped to [0.8, 1.2], no entropy bonus, gradient norm clipped to 1 and Adam learning rates 0.012 for relation tables and 0.00065 elsewhere. GRPO uses population standardization within each group. When advantages are zero the corresponding terms are omitted, keeping the original 64N denominator. Batches with no updates are skipped. Omitting zero terms can change floating-point summation relative to older studies.
* The critic is a 67 → 64 → 32 → 1 SiLU network with a sigmoid output. It receives detached vertex features pooled by mean and maximum, the time, remaining fraction of calls and log N. Its initial logit is −3. Each batch supplies every pre-action state with its own trajectory's final bit. Fit by binary cross-entropy with two Adam steps at 0.001 and gradient norm clipped to 1. Predictions before fitting that batch give generalized advantage estimates with discount 1 and trace parameter 0.9. There is no group normalization. The additional optimization and change in advantage scale are part of this comparison.
* Use only the final checkpoint for the decision. Average four independent single-attempt outcomes per graph, then average graphs within each size and density, and give all six validation panels and all three training seeds equal weight. Evaluation graphs are colorable. The sparse and dense edge counts are 4n/3 and 55n/24 rounded to the nearest integer. Validation includes 24 graphs per density at 14, 22 and 34 vertices. The original test uses 96 per density at 24 and 48 at 40. The replication panels use 48 per density at both sizes. All panels were used previously in the attention study. Replication here refers to a second set of graphs. The training seeds remain the same.
* The learning curves average the previous 100 training batches or the six held-out validation panels at 400-batch intervals. Bands show the full range across training seeds. Error bars on three seeds cannot establish a population ranking. This study keeps inference calls and rollout data volume matched. Computation during training differs.

## Results and reproduction

[Means](summary.csv) · [Individual seeds](by-seed.csv) · [Paired changes](paired.csv) · [Learning curves](curves.svg) · [Source, checkpoints and data](evidence.zip)

The archive contains the exact runnable snapshot, saved actor and critic states, graph panels, rollout logs, per-graph success counts, curves and analysis. The snapshot uses initialization.py to set the relation tables after constructing the historical Net. The current Net constructor already performs this initialization. The initial state dictionaries were compared exactly for all three seeds and both half-lives.

Extract the archive to an empty directory and run the commands below there. The original environment used Python 3.12.8, CPU PyTorch 2.9.1 and NumPy 2.4.0. The summary and plot scripts use the standard library. Rates in CSV files are fractions. Paired differences are after minus before.

```sh
python3.12 -B summarize.py
python3.12 -B plot.py
python3.12 -B checks.py
```

To reproduce training in a separate empty directory, first put the archive there. The following commands extract only source files and input panels. Run the evaluators after all fits complete. They wait for any checkpoints that have yet to be produced.

```sh
unzip evidence.zip '*.py' '*.json'
mkdir runs
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 11 23 47
do
  for arm in group0 group2 critic0 critic2
  do
    python3.12 -B credit.py "$arm" "$seed" || exit 1
  done
done
python3.12 -B evaluate.py
python3.12 -B intermediate.py
python3.12 -B summarize.py
python3.12 -B plot.py
python3.12 -B checks.py
```
