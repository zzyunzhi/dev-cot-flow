# Terminal verification and test-time search

[§4.2 of the note](../../inference-as-search.html#verifier-search) · [Original code and recorded observations](evidence.zip) · [Budget results](results.csv) · [Clock comparisons](clocks.csv) · [Prefix survival](values.csv) · [First-fit check](historical.csv)

The main comparison trains each actor on one binary success bit per finished coloring. The first vertex is fixed red. No solution, conflict count, expert trace, critic, branch count, chosen position label or solver output trains these actors. The [actor–critic study](flow-credit/README.md) trains an editor and a value function together. An earlier [guidance experiment](#value-guidance-for-a-frozen-actor) freezes the actor. Exact enumeration is reserved for evaluation.

## Current parallel flow

Use `torch.manual_seed(seed)` followed by `ParallelFlow.fresh(Net())` for full attention and uniform updates with raw log rates per call. The [fresh backbone](train.py) uses [random initial relation biases](policy_init.py) for both AR and flow. Setting `half_life=2` in [ParallelFlow.fresh](flow_readout.py) enables the optional memory initialization. The [paired ablation](flow-credit/README.md) compares both settings.

The [earlier replication](initialization/replication.md) includes its [training code and checkpoints](initialization/replication.zip). The train.py command below explicitly uses `Net(legacy_relations=True)` to preserve the original bounded-rate experiment. Checkpoint shapes and parameter names are unchanged.

## AR with one query in the final block

[train.py](train.py) and [evaluate.py](evaluate.py) run directly beside the original archive. They read the graphs from it when no local graphs.json is present. From this directory, `python train.py` trains the actors and `python evaluate.py` evaluates them. Both use the runs directory under the working directory and reuse existing files. Use a fresh working directory for a new run.

For AR and entropy-regularized AR, the first block still uses the full board. In the final block, `net(a, x, clock, vertex=i)` keeps all keys and values but computes just one query, one row of attention scores, one feed-forward output and one row of logits. The zero-based index can be a scalar or one index per board. This applies to sampling, scoring stored actions and beam search. Omitting the index gives the original full output used by the parallel actor.

Run `python check_ar.py` to compare logits, log probabilities, entropy and parameter gradients with the full computation. Existing checkpoints use the same parameters. Replaying the batch-2,400 checkpoints matched every recorded evaluation row across the three seeds for AR, AR with entropy and the parallel policy. Floating-point rounding can still affect individual logits and the trajectory of a fresh training run. The recorded call counts remain comparable. A call can now take less time for AR.

## Reproducing the original runs

Unzip evidence.zip into a fresh directory. The recorded folder contains the run logs and the per-graph observations. To recompute all 11 summaries using only the Python standard library, run these commands inside the extracted directory.

```sh
cd recorded
python ../report.py
```

To train from scratch, run the following in the extracted root. The tested environment used Python 3.12.8, NumPy 2.4.0 and CPU PyTorch 2.9.1. Some scripts run up to six single-threaded workers. They reuse existing checkpoints in runs. Recorded results are stored separately. Training on another system can change the fitted weights.

```sh
python train.py
python evaluate.py
python event.py
python beyond.py
python continuous.py
python clock_audit.py
python visit_control.py
python diagnostics.py
python controls.py
python historical.py
python action_value.py
python evaluate_value.py
python survival.py
python report.py
```

## Actor comparison

Each network has two pre-normalized dense Transformer blocks, four attention heads, model width 32 and feed-forward width 64. A vertex receives color or blank, clue and clock embeddings. Each block adds a learned scalar per head for self, edge or nonedge. All vertices can attend to the full board. The archived implementation scored every vertex in each forward pass. AR reads the next fixed position. The parallel editor reads every free position from the same starting board. The event model reads one clock-selected position. All update the board without external legality filtering. The graph remains fixed.

In results.csv, ar and entropy differ by the latter’s 0.06 entropy bonus. Both use fixed-order irreversible writes. Mode flow uses the same trained weights under two schedules. For T free positions the unit step has length 1/T. The scaled variant multiplies all rates by T/5 while keeping the same time input. Each time input is the left endpoint of the fifth of the unit interval containing the round start. Each off-diagonal rate is twice the exponential of a logit clipped between −12 and log 10. Each vertex changes at most once per round. Edits are conditionally independent given the current state. The training law is the finite parallel kernel with five rounds.

Mode event uses independent rate-one Poisson proposal clocks. The network resamples a color including the possibility of keeping the current color. In its natural form the schedule has T calls in expectation. The fixed control conditions on T proposals with sorted uniform times and independent uniform sites. This is a different process from the parallel-trained network’s continuous-time limit.

All actor training runs use 2,400 batches of eight graphs and eight trials each. Edit policies share one random start per training group. The objective uses within-group standardized terminal rewards and two passes of clipped GRPO with clipping 0.2. Seeds are 11, 23 and 47. The training pool contains 6,309 unscreened labeled graphs with six vertices and eight edges after excluding reserved instances. Test graphs are colorable. Isomorphic relabelings can still occur. Sets six, eight, twelve, sparse and dense contain 96, 48, 24, 64 and 64 graphs. The two 24-vertex sets have 32 and 55 edges respectively. Sparse40 and dense40 contain 16 each with 53 and 92 edges. The 40-vertex results are exploratory. A repeated trial on the same graph provides another trajectory on that graph.

The iid4 result groups four independent starts. Beam4 retains the four highest cumulative log-likelihood prefixes with padding for unused slots. Continue4 carries the last board through four schedules with a clock reset before each pass. No intermediate verifier output guides search. On 24 vertices each fixed budget uses 92 network evaluations and four complete checks. The deterministic beam is run once per graph and seed and each stochastic method twice. These are call budgets. Timing, batching and memory can differ.

## Clock and coverage checks

Clocks.csv reports exact terminal success and total variation as the simultaneous grid is refined over the full 96-graph set. continuous.py constructs a generator by testing all state pairs for one-site differences, then samples individual jump times as an independent check. clock_audit.py constructs the generator a second way using base-three state indices. report.py checks both implementations for agreement on every graph and seed.

Transitions.csv reports exact laws after each of five bins. The sweep column averages all 120 possible orders of one visit to each site, with fresh scoring after each visit. Change_only_bin gives final success if only that bin uses continuous time. The swap, same, multi, edge_swap and retention columns condition on a valid board reached by the parallel kernel before that bin. Swap means all blue and green vertices exchanged and all red vertices preserved. Edge_swap means at least one edge reversed colors and the result remained valid. Each conditional probability is computed within graph and seed before averaging.

Coverage.csv compares the separately trained event model under two fixed-count schedules with shared initial boards, proposal times and color uniforms. Each free vertex is visited once in a random sweep. Under the alternative schedule each visit independently chooses a uniform free vertex. Blocked counts trials with a conflicting initial edge whose endpoints are never editable under the sampled schedule. The red clue never changes. The coverage probe uses independent draws from the budget experiment.

## Value guidance for a frozen actor

action_value.py copies the current entropy actor’s token embeddings and attention blocks into a separately trainable network. A learned projection of normalized future reveal rank is added to each token. The three-way output is reinitialized. At decision j the output for each candidate a is interpreted as log Q equal to (n−j) times log sigmoid of the corresponding logit, where j begins at one. The candidate is included in the remaining action count. Training uses double-precision Bernoulli log loss with expm1 for the failure term.

Each critic gets 153,600 verified trials per seed. One random action is replaced by a uniformly random color. The frozen actor supplies all other actions. Mode six uses six-vertex graphs only. For mixed, one randomly selected batch in each group of four comes from unscreened G(24,55), excluding the held-out edge lists. The other three batches exactly match the six-only critic. Training therefore matches trial counts but requires more compute for larger boards. Signal.csv reports positive outcomes. No actor weights are updated.

evaluate_value.py sums over valid suffixes for every viable prefix using the current actor. Ranking.csv gives mean best-action agreement, viability, regret and one-step expected improvement by depth. The actor row ranks by actor logit. Critic rows rank by predicted value. Guided.csv separately reports sampled policy results from adding predicted log Q to the actor logits, including transfer to 40 vertices.

survival.py integrates the probability of every completable prefix on the 64 dense graphs. Values.csv reports surviving mass and its complementary causes of failure. Immediate_conflict means the first irreversible error violated an already colored edge. Legal_dead_end means that first error looked legal locally but destroyed every completion. The three masses sum to one. Mode suffixes first and last use the critic only on the first or last seven decisions. Repeated-draw success uses one minus the per-graph failure probability raised to the number of attempts, averaged across graphs and seeds. At step 23 survival equals exact terminal success. These repeated probabilities are separate from the sampled budget table. This experiment tests value guidance for a frozen actor. It cannot establish the benefit of an actor–critic training objective.

## Behavior checks

Branches.csv tests decisions at viable prefixes with both a viable and a doomed locally legal child. The same prefix appears once per training seed. controls.py contains the two path tests, eight-vertex rim argument and paired distractor test. historical.py uses included numerical weights from four older query-conditioned AR checkpoints solely to replay the first-fit observation. The 021 priority in historical.csv means red, blue, green. The original training of those historical checkpoints is outside the archive. Their throughput and solution rates are excluded from the matched search comparison.
