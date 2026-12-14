# Search policies on 3-SAT, Subset Sum and Sudoku

Each run learns from a fresh initialization in a single domain. The experiment asks whether the ordering effect seen in graph coloring and 2-SAT persists when constraints, inputs and output alphabets change. Cross-domain differences include the representation and distribution of problems. This experiment cannot establish that a single trained network transfers between tasks.

## Design

- The original plan is in design.md. We added the Top95 stress test, the hand-coded controls and the analysis of the first 3-SAT decision after designing the main comparison.
- The 27 runs cross three tasks, three policies and training seeds 11, 23 and 47. Within each task and seed all policies receive the same ordered training instances, observation times and initial backbone weights. At test time the inputs and observation times match across policies within seed. An attempt uses exactly one network evaluation per free variable. We count calls, without claiming equal FLOPs or wall time.
- Each run uses 2,400 GRPO batches. A batch contains eight instances at one size, with eight rollouts per instance. Every training size appears equally often, in a seeded random order. Time inputs are sorted independent uniform draws on [0,1] for each rollout. The only reward is the bit for a valid final assignment. The verifier never filters actions or selects candidates.
- Every model uses two Transformer blocks of width 32 with four full attention heads, learned relation biases initialized by Xavier uniform and feedforward width 64. Each variable carries a value or blank embedding, a role embedding and an affine time embedding. See net.py for the task inputs. Model sizes for fixed order and parallel refinement are 18,810 parameters on 3-SAT, 17,554 on Subset Sum and 17,953 on Sudoku. Learned order adds 32 parameters to each.
- Both AR policies begin with blanks and write one value per call. Fixed order uses input order (row-major for Sudoku). Learned order samples a blank with a linear selector and then samples its value. Only the selector masks already assigned positions. Neither policy masks illegal values.
- Parallel refinement starts at a uniform random full assignment, shared within a training group. Each pass reads the previous assignment and redraws all free values independently conditional on that state. The draws are applied together. A site with total outgoing rate L keeps its value with probability exp(-L) and otherwise picks a different value in proportion to its rate. The two-call half-life gives initial stay probability (1 + (K - 1) / sqrt(2)) / K for K values. AR starts with equal logits. All readout weights start at zero.
- GRPO centers rewards and divides by the population standard deviation in each group with a floor of 1e-8. We take two Adam steps with the per-call probability ratio clipped to [0.8, 1.2], global gradient norm capped at one, learning rate 0.00065 and relation-bias learning rate 0.012. For AR the entropy coefficient on the sampled site's value distribution is 0.06. Refinement uses zero entropy bonus. In refinement a group of identical rewards has zero gradient. When all groups have zero gradient the optimizer skips the batch. These differences follow the earlier policy configurations.
- Every test trial counts individually. SATLIB uses one attempt per instance and training seed. The other panels use four draws per instance and seed. We average success over attempts and instances within seed, then give equal weight to the three seeds. The whiskers and bands span the observed seed range. No best-of selection, restarts within an attempt, beam search or intermediate verification. The reported endpoint is batch 2,400 even when an earlier checkpoint performed better.

## 3-SAT

Train on 6, 9, 12 and 15 variables with 4n distinct clauses drawn uniformly without replacement. Each clause uses three distinct variables and forbids a single value triple. No variable is pinned. Training includes unsatisfiable instances. Exact enumeration in coverage_sat.py found 47,916 satisfiable draws out of 57,600 across the three streams. These labels were computed separately and never used for training. At each variable we count incident clauses by its own sign and the unordered pair of sign and current value (including blank) at the other two locations. The 42-dimensional histogram has a learned projection. Two variables have a learned relation bias if they co-occur. The features expose local clause structure without explicitly marking unit clauses.

The generated tests contain 128 satisfiable formulas apiece at 12 and 16 variables, with 4n clauses. The two [SATLIB](https://www.cs.ubc.ca/~hoos/SATLIB/benchm.html) panels each contain 1,000 satisfiable formulas. UF20 has 20 variables and 91 clauses, UF50 has 50 and 218. Both variable count and clause density change. Our verifier requires an assignment satisfying every clause.

The hand-coded control exhausts unit implications before sampling a uniform unassigned variable and fair bit. It stops on contradiction. We average 128 independent attempts per formula. The rule has explicit access to derived implications and uses no neural calls. There is no backtracking.

### First decision

A viable first step means that at least one satisfying completion remains. This is a diagnostic of one decision, independent of whether the trained policy would actually find that completion. No variable is assigned and no clause is unit at this time. For all 128 generated 12-variable formulas and all 1,000 UF20 formulas, first.py enumerates the entire truth table using bitsets. Indicator D(i,v) is one if setting variable i to value v leaves zero satisfying assignments. For selector d(i) and predicted value probabilities b(v | i), exact conditional dead-end risk is

    sum_i d(i) sum_v b(v | i) D(i,v).

We use the first sampled time of trial zero for each formula and seed. Compare d from the learned-order checkpoint against uniform d with the same b. Repeat with b fixed to 1/2 for each value. These are probabilities under the specified distributions at that state. The uniform selector is a diagnostic intervention on a learned-order checkpoint, distinct from the separately trained fixed-order policy. The feasibility information enters only the offline evaluation.

As a post hoc check, counts.py compares this first move to a simple rule on UF20. Count positive and negative occurrences of each variable. Pick a variable with the largest absolute difference, breaking ties uniformly. Choose the value satisfying more occurrences, or a fair bit on a tie. Report the chance that the learned policy picks a maximum-difference variable, the dead-end risk of this count rule and combinations of the two selectors and value predictors. A low risk on this single move does not imply high final success.

## Subset Sum

Train at 6, 9, 12 and 15 items. Independently sample integer weights from 1 through M with M = 15. Set the target to the sum of a uniformly random nonempty proper subset. Any matching subset counts. Each token receives its normalized weight w/M, the common normalized target T/(nM) and 1/n. No target subset or residual sum is supplied. Each relation is self or other.

For each n in 8, 16, 20, 24, 32 and 40 and each M in 15 and 127, test on 256 distinct fresh draws. The normalization uses the range of that panel. The wider-range panels change numerical precision as well as the distribution of solution counts. This is a small-integer test with guaranteed solutions.

The dashed reference is the exact chance of success for independent fair inclusion bits. We count subsets attaining the target by dynamic programming and divide by 2^n. A separate deterministic control sorts by decreasing weight and takes an item whenever it fits the remaining target. That rule computes the residual explicitly.

## Sudoku

Use 9 by 9 Sudoku. For each seed we generate 512 completed boards by randomized depth-first search. At each training draw choose a board with replacement and erase 1, 2, 3, 4, 5, 6, 8 or 10 uniformly sampled cells. For each of 128 disjoint test boards we erase 4, 8, 12, 16, 24, 32, 40, 48 or 54 cells independently across panels. These puzzles may have multiple solutions. Any completion respecting the clues, rows, columns and boxes counts. [Norvig's Top95](https://norvig.com/top95.txt) is a separate test with 55 through 64 blanks.

The network sees one token per blank and nine digit tokens. A learned relation distinguishes blanks sharing a row, column or box. Between each blank and digit, a relation encodes the number of its fixed peers showing that digit. This gives substantial structure about conflicts with the clues. The model receives no dynamic list of legal moves or action mask.

The reference rule explicitly recomputes legal digits, selects a blank with the fewest remaining options and samples a legal digit. It breaks ties uniformly, stops on contradiction and never backtracks. We average 128 trials per puzzle. The large shift in the number of blanks limits conclusions about hard puzzles.

## Independent checks

The final checkpoints were frozen before these checks. We kept the original main panels and reported additional diagnostics separately. The held-out curves were inspected during the experiment. No held-out example, solution, success bit or score enters an optimizer update. The results are exploratory. A subsequent study that tunes on these results should reserve new test sets.

- audit.py reconstructs all training batches, checks their identifiers against the logs and compares every saved assignment with a second verifier. For SATLIB it also checks signed literals and instance indices against the source files.
- split_check.py tests more than exact duplicates. At 12 variables a signed occurrence-count signature rules out train–test matches even under variable permutations and polarity flips. All other 3-SAT tests and all Subset Sum tests use sizes absent from training. Sudoku training and testing share only the four-blank and eight-blank settings. Signatures built from visible 2 by 2 digit patterns rule out exact Sudoku matches under row, column, digit and transpose symmetries in both settings. We separately canonicalize the compressed inputs under permutations of blank tokens and digit names.
- At four blanks, zero of the 128 test inputs match a training encoding with fixed digit identities. Allowing digit renaming gives 3, 3 and 4 matches for seeds 11, 23 and 47. Nine distinct indices match across all seeds. filtered.py omits the union of those indices for all policies. Each success rate moves by less than 0.07 percentage points. At eight blanks, no test encoding matches even allowing digit renaming. The other blank counts are disjoint by design.
- replay.py uses the raw problem inputs and saved parameters. It separately implements input features, attention, action probabilities, sampling and scoring without importing the model, trainer, evaluation code or verifier. It compares the individual final assignments and success bits after generating them. AR must choose one blank on every call, the probability of each already assigned variable is checked to be zero for learned order, and all blanks must be filled at the end. replay.csv records counts. The raw identifier nar in output files denotes parallel refinement.

## Files

- results.csv gives mean success, minimum and maximum by training seed. The heuristic column is unit propagation with guessing for 3-SAT, greedy for Subset Sum and minimum remaining values for Sudoku. The uniform column gives the exact fair-coin baseline for Subset Sum.
- results-by-seed.csv gives counts and success per training seed. scores/ contains the individual assignments, including zeros and failures. Sudoku digits are zero-based in that directory.
- curves.csv reports the last 100 training batches and a fixed held-out panel at each checkpoint. The held-out panels are 12-variable 3-SAT, 16-item Subset Sum with M = 15 and Sudoku with 12 blanks. Mixed is the fraction of training groups with both wins and losses. These held-out sets were observed during training and no checkpoint or hyperparameter was selected from the curves.
- runs/ includes initial weights and every 400th batch through 2,400, raw training logs and the training-input digest for each batch. Recreate the training stream with domains.stream.
- controls.csv gives per-instance reference results. first-*.csv gives per-instance risk for the first decision. audit.txt and run-check.txt record verification. The separate unit-probes.zip in §4.5 covers the earlier 2-SAT study.

## Reproduction

The original environment used Python 3.12.8, PyTorch 2.9.1 and NumPy 2.4.0 on CPU. No GPU is required. To redraw the figures from the extracted evidence archive, run the following commands from its root.

    python3.12 -B summary.py
    python3.12 -B figures.py

To check all saved predictions or train afresh, fetch the original external test inputs. The external archives and puzzle list are excluded from evidence.zip. Verify their digests with inputs.sha256.

    curl --fail --location --output uf20-91.tar.gz https://www.cs.ubc.ca/~hoos/SATLIB/Benchmarks/SAT/RND3SAT/uf20-91.tar.gz
    curl --fail --location --output uf50-218.tar.gz https://www.cs.ubc.ca/~hoos/SATLIB/Benchmarks/SAT/RND3SAT/uf50-218.tar.gz
    curl --fail --location --output top95.txt https://norvig.com/top95.txt
    shasum -a 256 -c inputs.sha256
    python3.12 -B audit.py
    python3.12 -B audit.py --runs

To reproduce all runs, start in an empty working directory with the Python source files, inputs.sha256 and the three verified external files. The worker count in run.py can be reduced to suit the machine. Evaluation consumes the saved models. Floating-point differences between platforms can accumulate during training.

    export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python3.12 -B domains.py
    python3.12 -B measure.py build
    python3.12 -B audit.py
    python3.12 -B run.py 7
    python3.12 -B measure.py
    python3.12 -B hard.py
    python3.12 -B controls.py
    python3.12 -B first.py
    python3.12 -B counts.py
    python3.12 -B coverage_sat.py
    python3.12 -B split_check.py
    python3.12 -B filtered.py
    python3.12 -B replay.py 5
    python3.12 -B audit.py --runs
    python3.12 -B summary.py
    python3.12 -B figures.py
