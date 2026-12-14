# Autoregressive construction and parallel refinement

The new experiment trains 18 policies from scratch on Boolean formulas. The additional coloring diagnostics reuse the 18 fits in the [coloring archive](../search-behavior/evidence.zip). All tables describe one attempt scored at its last call. See the [coloring analysis](../../../inference-as-search.html#search-behavior) and the [Boolean study](../../../inference-as-search.html#logic-study).

## What is matched

Three seeds (11, 23, 47) cross fixed-order AR, learned-order AR and parallel refinement with GRPO and actor–critic. The internal keys are fixed-grpo, fixed-ac, order-grpo, order-ac, group2 and critic2, respectively. The suffix 2 on the refinement keys denotes a two-call memory half-life at initialization.

For each training seed, replay the coloring experiment’s 2,400 batches of eight labeled graphs. There are 600 batches of each size 6, 9, 12 and 15 in shuffled order. Each graph has 4n/3 distinct edges sampled uniformly without replacement. The six-variable pool excludes the same reserved edge sets. Draw two independent unbiased bits a and b per edge (i,j). A clause forbids the pair of values (a,b). Fix variable 0 to false and give the network a flag marking that variable. This restriction can change satisfiability. It keeps the number of free decisions the same as in coloring. Training includes unsatisfiable formulas. Across all three streams 47,363 of 57,600 draws admit a solution.

The only network shape changes are the value alphabet and the relation types in attention. Each ordered pair is unrelated, self, or marked with the two signs in that order. Two layers of width 32 each have four global heads and width-64 feed-forward blocks. Independent Xavier initialization of the 6 × 4 bias tables treats all relation labels alike. Initial logits are constant. AR starts with uniform value probabilities. The selector adds 32 weights, initially zero. The refinement policy starts on independent uniform values. Its initial probability of keeping a Boolean value on a call is (1 + 2^(-1/2))/2. Both AR methods and refinement use n−1 calls with sorted uniform clock draws per rollout. Each input gets eight training rollouts sharing its initial assignment. Actors receive no legality features, satisfying examples or per-move reward.

Apply two passes of Adam with actor learning rate 0.00065, relation bias rate 0.012, gradient norm cap 1 and clipped likelihood ratio between 0.8 and 1.2. AR uses value entropy coefficient 0.06 and no order entropy. Refinement uses no entropy bonus. GRPO uses the standardized within-group terminal reward. Actor–critic uses the same separate value network and detached features as in the coloring experiment. The critic is trained with two Adam passes at 0.001 on terminal success using binary cross entropy. The actor receives generalized advantages at trace coefficient 0.90 without group normalization. The critic does not participate at evaluation. The matched quantity is calls per rollout. Training computation, number of nonzero updates and per-call FLOPs can differ.

## Measurement

Held-out panels use independent random formulas, with the same edge counts as coloring. Reject unsatisfiable formulas and duplicates. Both satisfiability checks include the pin. Validation has 24 examples per density for n in {14, 22, 34}. The dense test sizes run from 12 to 40 in increments of four. Add sparse tests at 24 and 40. Use 96 formulas per test density at 24 and 48 at every other test size. See draws.csv for the number proposed. In particular only 48 of 5,223 dense 40-variable draws were retained. This is a study of random satisfiable instances with distinct variable pairs. An algorithm for deciding satisfiability or detecting unsatisfiable inputs would require a different evaluation.

Each score averages four independent single-attempt outcomes per instance per seed, then averages seeds equally. No best-of-four selection or feedback during inference. Use batch 2,400 for the final comparison. Validation and dense 24-variable curves rescore fixed panels every 400 batches. The test curves were not used to pick a checkpoint. Colors and Boolean values use different heads trained from scratch. Cross-task comparisons concern the pattern of results, not transferring a single set of weights.

## Diagnostic definitions

- The first irreversible AR error is the earliest write with no valid extension. The offline Boolean solver propagates implications for the committed literals. It also checks held-out satisfiability via strongly connected components and via branching. On satisfiable formulas, a partial assignment extends exactly when its implication closure is consistent. In the condensation DAG a consistent forced set is upward closed. Assign it and its complements, then extend the remaining complementary components in reverse topological order.
- The first eligible state is the first viable pre-action assignment with both a locally forced blank and a blank with a choice. We use trial 1 per graph per seed. The risk at a variable is the sum of its value probabilities for assignments with no valid extension. Compare averaging these risks uniformly, matching the selector's probability mass for each legal-value count but sampling uniformly within each count, and using the full selector. The grouping is applied only in the calculation. No full trajectory is sampled under an alternative policy. The additional equal-legal columns replace the value distribution in this calculation by the uniform distribution over locally legal values.
- The path analysis includes each such state, separating first and later opportunities. State averages are within seed then across seeds. Later states overrepresent surviving trajectories. The optional decisions-by-seed tables count actual actions in all four trials. Those fractions have a different denominator from selector probabilities in the first trial.
- For refinement, a variable is in conflict if at least one of its incident clauses is violated. Compare change rates within a given board and degree when both groups are present. An update to a conflicted variable can break another clause.
- The triangle-chain audit evaluates the two possible final colorings by teacher forcing at each actual clock schedule. It also rebuilds all edges, replays the full-row sampler, and permutes the requested query with its prefix to test equivariance. The exposure counts are on correct prefixes. These are repeated attempts on one graph topology.

## Reproduction

Use Python 3.12, PyTorch 2.9.1 and NumPy 2.4.0. All runs used the CPU. Work in a new folder with the Python files and graphs.json from this archive. Keep the earlier coloring archive in a separate extracted directory. Training and diagnostic scripts use exclusive creation for some outputs.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
COLOR=/absolute/path/to/unpacked/search-behavior
cp "$COLOR/performance-by-seed.csv" color-success-by-seed.csv
python3.12 -B logic.py
python3.12 -B check.py
python3.12 -B fit_all.py
python3.12 -B check.py --fits
python3.12 -B evaluate.py
python3.12 -B color_curve.py "$COLOR"
python3.12 -B chain_audit.py "$COLOR"
python3.12 -B exposure.py
python3.12 -B color_probe.py "$COLOR"
python3.12 -B paths.py "$COLOR"
python3.12 -B paths.py
python3.12 -B decisions.py "$COLOR"
python3.12 -B decisions.py
python3.12 -B compare.py "$COLOR"
python3.12 -B analyze.py
python3.12 -B chart.py
python3.12 -B transfer.py
```

To regenerate figures only, run chart.py and transfer.py in the fully extracted archive. The runs directory contains every Boolean checkpoint and training log. The scores directory contains trial-level rows, outcomes, and checkpoint scores. The two archives share no learned weights.
