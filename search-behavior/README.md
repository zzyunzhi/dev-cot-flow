# What search behavior transfers to larger graphs?

This is a matched comparison of fixed-order autoregressive generation, learned-order autoregressive generation and a parallel editor. The editor is called flow in some earlier tables. A call reads the board and samples all editable colors conditionally independently. This stochastic transition can revisit any color. No probability path or invertible map is supplied.

[Methods and interpretation](../../../inference-as-search.html#search-behavior) · [Design](design.md) · [All sources, graphs, rollout diagnostics, checkpoints and analyses](evidence.zip)

## Training

* The experiment contains 18 separate fits, starting from initial parameters. We cross three policies, GRPO or actor–critic and seeds 11, 23 and 47. Each seed gets the same 2,400 shuffled batches in all six cells. Sample 600 batches at each size 6, 9, 12 and 15 with 4n/3 edges. Training instances may be unsolvable. At six vertices the 6,309 eligible labeled graphs exclude reserved examples.
* Each batch has eight graphs and eight trials per graph. Each rollout has n−1 calls at sorted independent uniform times. Every fit uses 1,459,200 rollout calls. Vertex 0 stays red. A complete proper coloring earns one. All other outcomes earn zero. No legality mask, number of conflicts, solution, expert action, oracle label or demonstration enters training.
* All backbones use two layers of full attention with four heads, width 32, feed-forward width 64, and a shared three-color head. Each 3-by-4 table of role biases starts from independent Xavier uniform draws with limits ±sqrt(6/7). The roles are self, edge and other. Their distributions are identical. No mask by component, sink or neighbor preference is used. The 32-weight selector of learned-order AR scores only blank vertices.
* AR starts with blanks and writes once per site. The initial color head and selector are zero. The editor starts from independent uniform colors and shares its initial board within each group. Only the two editor cells use the two-call memory initialization. Its initial probability of staying is (1+sqrt(2))/3. This sets the initial head bias. The learned update is unrestricted. The editor runs reproduce the persistence arms in the earlier [credit assignment experiment](../flow-credit/README.md) with the same seeds. Repeated fits must not be counted as additional independent evidence.
* All updates use two Adam passes and a clipped ratio in [0.8, 1.2] per joint action. The gradient norm cap is 1. The relation table learning rate is 0.012 and the other actor parameters use 0.00065. AR receives a color entropy bonus of 0.06, with no bonus for choosing a site. The editor receives no entropy bonus. GRPO standardizes the eight terminal rewards within each graph with a population standard deviation. When the editor has identically zero advantage, its zero contributions are skipped with the 64(n−1) denominator unchanged.
* Actor–critic fits a separate 67 → 64 → 32 → 1 network with SiLU hidden layers and sigmoid output. It uses detached average and maximum normalized vertex features, time, remaining fraction of calls and log(n−1). Both AR policies compute all final vertex features during training. At evaluation fixed-order AR computes one last query. Actor–critic uses the previous value predictions for generalized advantage estimation with discount 1 and trace coefficient 0.9. It fits the critic on every pre-action state to the rollout's terminal bit with binary cross-entropy and two Adam steps at 0.001. The actor receives raw advantages. Its entropy bonus is the same as in the corresponding GRPO arm. The changes in scaling, optimization work and number of active batches matter when interpreting this comparison. Only the actor runs at inference.

## Evaluation

We use the final checkpoint and the panels from the earlier attention study. All scores are fractions. Each trial supplies its own single final outcome. No early stopping, retry selection, backtracking oracle, intermediate verification or critic is available to the deployed policies. Equal network-call counts need not give equal latency or training cost. These panels and seeds were used previously, so this is an exploratory analysis.

* Validation averages the six panels of 24 graphs each at 14, 22 and 34 vertices at two densities. Use four attempts each, averaging outcomes within graph, then graphs and panels equally.
* Original tests use 96 graphs per density at 24 vertices and 48 at 40 vertices. Set 2 uses 48 per density at both sizes. The dense transfer sweep includes 48 more graphs at each additional size. The evaluation graphs are colorable. The edge counts are 4n/3 for sparse and 55n/24 for dense, rounded to the nearest integer. Four attempts per graph and training seed are averaged, with each attempt using n−1 calls.
* The extra editor budget sweep uses the same dense panels with one attempt per graph and seed for each of 5, 10, 20, 40, 80, 160 and 320 calls. Every budget is one trajectory with that many sorted uniform times. Parameters are frozen. This secondary comparison varies computation and does not enter the policy ranking.
* Validation is sampled every 400 batches, training success over nonoverlapping windows of 100. Lines are seed means. Shading spans the smallest and largest seed values.

## Behavioral diagnostics

All diagnostic code runs on evaluation inputs only. The main task remains three-coloring with a single terminal check.

1. On the original dense tests, AR commits permanently. Feasibility can only be lost once. Binary search locates the first assignment with no full proper extension. The exact oracle propagates singleton domains and branches exhaustively on remaining colors. A loss is immediate if the latest color conflicts with an assigned neighbor. Otherwise it is locally legal but cannot be extended. The two cause rates use all attempts as the denominator.
2. For learned order, on the first trial per graph restrict to the first still-solvable prefix that has both forced and non-forced blanks. A locally forced blank sees two distinct assigned neighbor colors. At this same state enumerate the three choices for every blank, holding the color predictions fixed. Score how often the next write would destroy feasibility under the actor's site weights and under uniform site weights. These analytic one-step expectations are conditional on reaching an eligible state. Neither calculation changes an inference rollout. Average eligible states within each seed, then average seeds equally.
3. For the editor, record every sampled board in memory before checking validity. Compare free sites incident to a conflicting edge with free sites having no conflict. Within each board and degree, keep only strata containing both groups. Compute the fraction in each group that changed on the next call. Average strata equally, then average seeds. The fraction of runs ever valid and ending invalid includes the initial board and all sampled boards. The never-valid fraction and terminal successes complete the partition.
4. For a new transfer test, connect vertices separated by one or two positions on a line. Every three consecutive vertices form a triangle. Pin the first vertex red. There are two solutions, corresponding to the two choices at the second vertex. Each next color is then forced. Compare line order with 48 random relabelings of the free vertices, with four trials in each case. The line-order side repeats the same graph with matching random streams. Each size contributes only one underlying topology. The learned-order selector and editor are equivariant under these permutations. Independent draws and categorical sampling order can create empirical differences.

After the primary diagnostics we added two exploratory checks. We varied the number of editor calls on the dense size sweep. We also replayed all 3,456 original dense editor attempts to measure the minimum number of conflicting edges. For each trial with a pre-action state containing exactly one conflicting edge and no earlier solution, use the first such state. Classify the next board as solved, still violating that edge, or clearing the edge while introducing at least one other violation. The three rates average eligible trajectories within each seed, then the three seeds. Minimum conflict counts are distinct from the minimum number of edits needed to reach any solution.

## Files

[Per-seed scores](performance-by-seed.csv) · [AR failures](ar-failures-by-seed.csv) · [Order probe](selection-by-seed.csv) · [Editing](editor-behavior-by-seed.csv) · [Editor budgets](editor-budgets-by-seed.csv) · [Audit](checks.txt)

The archive includes all intermediate checkpoints and per-batch logs under runs. The scores folder contains per-graph outcome strings, per-trajectory diagnostics, and one-step probe results. The extra folder contains validation and budget outcomes. The file oracle.py implements the exact feasibility test. All tables average each of the three training seeds equally. The policy names group2 and critic2 in the raw files mean the persistent editor with GRPO and actor–critic respectively.

## Reproduction

Use Python 3.12.8, NumPy 2.4.0 and CPU PyTorch 2.9.1. After extracting the archive into an empty directory, rebuild the summaries and charts with the following commands. Only the audit needs PyTorch.

```sh
python3.12 -B summarize.py
python3.12 -B supplement.py
python3.12 -B figures.py
python3.12 -B audit.py
```

For a full retraining start in a separate empty directory containing only evidence.zip. The training driver runs up to six single-threaded fits at once. The score scripts wait for the corresponding checkpoints. A different machine or library version may change the learned parameters.

```sh
unzip evidence.zip '*.py' '*.json'
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -B fit_all.py
python3.12 -B score.py
python3.12 -B extra.py
python3.12 -B repair.py
python3.12 -B summarize.py
python3.12 -B supplement.py
python3.12 -B figures.py
python3.12 -B audit.py
```
