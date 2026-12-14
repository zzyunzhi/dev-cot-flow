# Search at matched inference budgets

[View the comparison](index.html) · [All scores](scores.csv) · [Training seeds](by-seed.csv) · [Paired differences](differences.csv) · [Memory](memory.csv)

We reran 36 final checkpoints from the two studies on [coloring](../search-behavior/README.md) and [2-SAT](../construction-refinement/README.md). Each solver had the same total number of network evaluations (NFE) per problem. One call evaluates the actor on one board. A batch of 48 boards costs 48 calls. Fixed-order AR computes a single final query, so matching calls does not match FLOPs or latency. All scores in the CSV files are fractions.

## Findings

Learned-order AR had the highest mean success in all 32 combinations of domain, size, training rule and NFE budget. Its advantage over fixed order and refinement also held for each paired seed. For refinement at 2×, 4× and 8×, restarting beat one longer run in 24 of 24 comparisons of the seed means and 67 of 72 individual seed pairs. These results are descriptive and share tasks, seeds and draws across budgets.

On dense 40-variable coloring under GRPO, a single refinement trajectory went from 11.2% at 39 calls to 25.3% at 312. Eight 39-call attempts reached 53.2% with eight checks. Learned-order AR reached 79.5% with the same calls and checks. The corresponding 2-SAT scores were 5.2%, 3.8%, 13.8% and 91.1%. Extra rounds within a single run were useful on coloring, with no consistent improvement on 2-SAT.

## Design

The input has n variables, including one fixed variable. A standard attempt uses N = n − 1 calls. Each attempt draws its own sorted uniform times and runs to the end. The critic is absent. Verification only takes place on complete, final outputs.

* **Restarts.** Fixed-order AR, learned-order AR and parallel refinement each get k independent attempts of N calls, for k = 1, 2, 4 and 8. Score a problem as solved if at least one final answer passes. This matches both network calls and verifier checks. Both AR methods finish after exactly N assignments. The code never gives them extra dummy steps or makes their decisions reversible.
* **One long run.** Parallel refinement gets kN calls on one trajectory with a fresh clock schedule and one final check. Only the final state counts. This comparison holds network calls fixed and changes the number of checks. The 1× column reuses the same standard-length estimate for both refinement strategies.

The panels are the original dense tests with 96 instances at n = 24 and 48 at n = 40 in each domain. These are previously evaluated, solvable problems. The graph and formula policies were trained separately on sizes 6, 9, 12 and 15. Each domain has three policies, two training methods (GRPO and actor–critic) and three training seeds (11, 23 and 47). We used batch 2,400 with the initializations of §§4.4–4.5. The older zero-initialized results in §4.2 use different fits. The question is transfer in size within each domain.

## Scoring and audit

Every model gets 16 standard attempts per problem. The first four reproduce every archived per-instance bit. The additional twelve use new streams. Given c successes out of 16, the estimate for k restarts is the fraction of k-subsets containing at least one success,

    1 − choose(16 − c, k) / choose(16, k).

Here k counts attempts including the initial attempt. This averages over subsets of independent draws, without treating overlapping subsets as independent observations. It is an estimate of pass@k at kN calls, regardless of the larger compute cost to estimate the curve. Longer refinement runs use four new attempts per length per problem. We average their individual final outcomes, with no best-of-four selection. The original single-run sweep at 40, 80, 160 and 320 calls used one draw per problem and seed. The new 40-variable budget grid uses exactly 39, 78, 156 and 312 calls.

Average within each instance, then equally over instances and training seeds. The reported ranges span the three seed means. They are descriptive, not confidence intervals. The paired differences subtract two strategies at identical budgets, domains, sizes, training methods and seeds. The two domains and training methods are distinct settings. Repeated attempts do not increase the number of independent test problems or training seeds.

Raw labels in [trials](trials/) are indexed by domain, policy, training, seed, size, length, repetition and offset. Character j (zero-based) in a label string gives the result on instance offset + j. The same random keys are used for the matching policies at each length. Each key fixes independent pseudorandom streams for the clock, values and optional site selection. A new budget reruns the long schedule from its initial state.

## Reproduction

Use CPU PyTorch 2.9.1, Python 3.12 and NumPy 2.3.3. Run in a copy of this directory. To rescore the saved labels without model execution, run the summarize_budget.py and report.py commands only. To replay from scratch, use a new copy of the scripts without any saved CSVs or trials. Completed seed files are reused if present. Keep the two archives separate because their modules have the same names.

```sh
unzip -q ../search-behavior/evidence.zip -d color
unzip -q ../construction-refinement/evidence.zip -d sat
python3 -B evaluate_budget.py color sat --jobs 6
python3 -B profile_space.py color sat
python3 -B summarize_budget.py
python3 -B report.py
python3 -B audit_budget.py color sat
```

Archive SHA-256 values

* Coloring — 7656758c4fa9c0a281e4faceb7a8d2fadbab58271081226b96a7d9bf76f1dbd8
* 2-SAT — 5077eac17e745122bbf918f64f2d0ad853280db6b010d02f5ec266aecfd9929c

## Space complexity at inference

Here B is the number of simultaneous boards, n the number of variables, T the number of calls in one attempt, H = 4 heads, d = 32 hidden features, f = 64 feed-forward features and K = 2 or 3 values. P counts actor parameters. All strategies use full attention over the **current** board. The AR order controls the location written after each call. Each call changes the clock and can change the representation of any site. The layer projections are recomputed each time. No layer KV tensors are kept across calls.

* The solver carries an int64 board of Bn entries. The fixed input occupies Bn² int64 relation entries plus an edge or clause list. The relation matrix is built explicitly even for a sparse graph.
* Layer 1 materializes Hn² scores per board for **all** solvers. The last layer materializes Hn scores for fixed-order AR and Hn² for the other two. The score and softmax tensors can coexist. The two layers run sequentially. The outputs cost K entries for fixed AR, n(K+1) for learned order and (n−1)K for refinement. One n = 40 board is 320 bytes. Its relation matrix is 12.5 KiB. A full FP32 attention score tensor is 25 KiB and a single-row score tensor is 640 bytes. These component sizes are not additive estimates of peak live memory.
* With streamed randomness and no saved trajectory, peak space is Θ(P + B[Hn² + n(d+f+K)]) for this implementation. At fixed widths, it is quadratic in n for all three. The chosen full attention implementation materializes scores. The dense input alone would remain quadratic with fused attention.
* The supplied evaluation scripts pre-generate T sorted times and T(n−1) value uniforms per board, plus T optional site draws. Their actual bound is Θ(P + B[Hn² + n(d+f+K) + Tn]). At T = n−1 this is still quadratic. When refinement takes many more steps at fixed n, the random buffers grow linearly with T. This is independent of KV caching. Sequential restarts can reuse buffers.
* The diagnostic paths in score.trace and evaluate.sample also save (T+1) boards and can stack copies or retain the learned-order probabilities. Recording probabilities adds O(BTnK). Those tensors do not condition future moves.
* This is inference only. Training batches can materialize many boards at once for rescoring. For example, ar.py repeats the relation matrix across T decisions, using Θ(BTn²) relation storage in that pass before counting activations or optimizer state.

### Measured peak tensor storage

The memory probe uses the first dense 40-variable problem in each domain, one board at a time, final seed 11 GRPO policies, FP32 weights and CPU PyTorch 2.9.1. It records the high-water mark of signed CPU allocation events while the function runs. The newly allocated peak excludes caller-owned tensors. Add the two separate columns for supplied inputs and weights to obtain the corresponding total tensor footprint. Python objects, allocator reservations, process RSS and offline postprocessing are outside this measure.

The same first full attention layer sets the peak in all six single-call tests. The measured 102,720 bytes agree with the live allocation at score addition. There are three full score-sized FP32 tensors (scaled dot products, relation bias and sum), the hidden input, its normalized version, packed QKV and the int64 clue flags. Thus 4 × (3 × 4 × 40² + 5 × 40 × 32) + 8 × 40 = 102,720 bytes. Both K and V are transient here.

In coloring, measure.trial is the sampler with no trajectory history. For 39 calls, its additional peak is 122,100 bytes for fixed AR, 123,252 for learned order and 122,556 for refinement. At 312 calls the latter rises to 166,236 bytes. The increase of 43,680 bytes exactly matches 4 × 40 × (312 − 39) bytes of pre-generated random inputs. For comparisons with 2-SAT, use score.trace and evaluate.sample with the same probe setting. Both store histories, unlike measure.trial. See memory.csv for all 23 measurements.
