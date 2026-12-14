# Transfer and diagnostic replays

[Main plot](generalization.png) · [Clock results](transfer.csv) · [Selector swap](selector.csv) · [Scratchpad symbols](symbols.csv) · [Paired differences](differences.csv) · [Code, frozen models and per-graph results](evidence.zip)

We evaluated existing 2,400-batch policies trained on six vertices. The [training study](../learning-study/README.md) describes the graph bank and training procedure. We reused the 40-vertex panels, so these are exploratory comparisons on graphs held out from training. Each panel contains 48 graphs per density at 40 vertices and 96 per density at 24. The second dense 24-vertex panel in the selector check is disjoint from the primary panel.

## Scores and clocks

Each graph receives 16 trials for each training seed. Pass@4 is the fraction of four disjoint groups of four containing a success. Summaries use fractions. Paired intervals resample whole graphs 10,000 times, keeping all seeds and attempts together. They condition on the fitted policies and exclude variation from retraining and correction for multiple comparisons. In the [main plot](generalization.png) and [clock comparison](clocks.png), lines show the mean and bands span the lowest and highest scores of the three fitted seeds. The generalization plot uses 1, 2, 4 and 8 attempts at equal horizontal spacing. The training runs, fixed graph panels and disjoint groups of attempts define the observed spread. These bands are descriptive.

In transfer.csv, fixed, order, flow and scratch denote fixed-order AR, learned-order AR, parallel flow and the fixed-order scratchpad. The labels mean and bridge indicate deterministic times and sorted uniform times at fixed count. Both have one call per free vertex, doubled for the scratchpad. The deadline is a Poisson count of mean n − 1. We update only active rows. AR stops when all vertices have a color. Incomplete attempts fail. Flow uses every event and the original per-call scale of 0.2. Results at 24 vertices come from the earlier clock matrix. The new 40-vertex evaluations also hold test timestamps deterministic for the random-time training runs. The nine original 40-vertex fixed-count random runs matched every saved per-graph count.

## Separating model and sampling seeds

For [the paired replay](paired-seeds.csv), we evaluated the three fixed-count, random-time learned-order policies on all three original sampling streams for dense 40-vertex graphs. The diagonal reproduces every original aggregate pass@4 count. For each stream all three policies receive identical graphs, timestamps, uniforms for vertex draws and arrays of uniforms for color draws indexed by vertex. Each cell has 192 groups of four. The mixed column counts opportunities in the first four writes with both a blank with exactly one legal color and a blank with another number of legal colors. Forced counts how often the policy chose the former. These counts include all visited boards, even those already impossible to complete.

To reproduce the check, download [paired-seeds.py](paired-seeds.py) to the extracted archive root and run `python3.12 -B paired-seeds.py`. The archived chart script reproduces the earlier figure. The current charts are embedded in the HTML note.

## Selector swap

The original diagonal matched all 288 dense graph and seed records in the main study. We then used seeds 11 and 23 from the earlier comparison in a paired replay. Every write calls both frozen networks on the current board, including the diagonal. One supplies the vertex distribution. The second supplies color probabilities at that vertex. Each trace therefore costs twice the main call budget. The replay uses Gumbel-max sampling with common draws across all four pairs. On 24 vertices it uses the second set of dense graphs. On 40 vertices it uses the main dense set.

The first conflict is the first write equal to a neighbor’s color. An attempt may fail because the chosen vertex has no legal color or because the actor chooses a conflicting color despite another legal option. The fractions in selector.csv use all attempts as their denominator. These events can occur later than the first loss of global feasibility.

## Scratchpad

For each of the three frozen scratchpad models we replayed a training batch, checked both phases against full-query evaluation, reconstructed the two sets of pre-action states, and compared terminal rewards with a separate adjacency check. We checked gradients of both phases’ log scores and the saved training logs for all 7,200 batches. The maximum recorded absolute log probability discrepancy was below 0.000018. In the last 1,000 batches per seed, 1,531 of 24,000 groups mixed successful and failed attempts. Groups with only one reward value have zero normalized reward advantage. The entropy bonus still applies.

The unmodified 24-vertex scratchpad replay matched all 288 per-graph records. We permuted symbols among vertices or substituted another graph’s complete scratchpad by cycling among eight graphs in each batch. The strongest control reran only the writing phase on the other graph, keeping time and action draws fixed. The answer phase always saw the true graph. The changed fraction in symbols.csv counts unequal symbols with this coupling. It is specific to the sampler. Small changes in success provide limited evidence for using graph-specific information. This test concerns one three-symbol, fixed-order design trained with terminal rewards. The six-vertex check uses reserved labeled graphs and can share isomorphism classes with training.

## Reproduction

Extract the archive. Python 3.12.8, PyTorch 2.9.1 and NumPy 2.4.0 were used. Run the following from the extracted directory to verify counts and regenerate the summaries and figure markup.

```sh
python3.12 -B report.py
python3.12 -B chart.py
```

For fresh sampling, use a separate directory containing the top-level Python, CSV and JSON files and original/ from the archive. Copy only the top-level model checkpoints from runs/ into a new runs/ directory. The evaluators skip completed runs. The earlier [training archive](../learning-study/evidence.zip) and [clock archive](../clock-study/evidence.zip) contain the original training code and logs.

```sh
for seed in 11 23 47
do
    python3.12 -B transfer.py "$seed"
    python3.12 -B timing.py "$seed"
done
python3.12 -B verify_order.py 11
python3.12 -B verify_order.py 23
python3.12 -B verify_draft.py
python3.12 -B symbol_check.py
python3.12 -B report.py
python3.12 -B chart.py
```
