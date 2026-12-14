# Dense graph transfer by model and clock

[Figure](clocks.png) · [Per-seed results](dense-sizes.csv) · [Paired differences](paired.csv) · [Flow traces](flow-summary.csv) · [Identical boards](same-prefix.csv) · [Selector intervention](prefix-swap.csv) · [Reproduction archive](evidence.zip)

## What changed

We kept the 27 trained checkpoints fixed at 2,400 batches. They cover three policies, three training clocks and three seeds. The [original transfer study](../transfer-audit/README.md) supplies the 24- and 40-vertex results. We added six independent panels of 48 labeled colorable graphs each. Every policy ran on the same graphs. These are 124,416 new sampling attempts and no new training seeds.

| Vertices | Edges | Graphs |
|---:|---:|---:|
| 12 | 28 | 48 |
| 16 | 37 | 48 |
| 20 | 46 | 48 |
| 24 | 55 | 96 |
| 28 | 64 | 48 |
| 32 | 73 | 48 |
| 36 | 83 | 48 |
| 40 | 92 | 48 |

For the new panels we rounded 55n/24 to the nearest integer, rounding halves up, to keep the mean degree near 4.6. We drew uniform labeled edge sets, rejected repeats and uncolorable graphs, and checked each panel for isomorphic duplicates. The panels are independent across sizes. The size curves compare different graph populations. They do not track the same graphs as vertices are added.

## Reading the measurements

The figure shows dense pass@4 averaged over equally weighted training seeds 11, 23 and 47. Shading is the observed range across those three fitted policies. Each graph and seed has 16 independent trials, partitioned into disjoint sets of four. We score each set as one if any returned board passes the verifier. All CSV scores are fractions unless explicitly recorded as counts. Graph bootstrap intervals in paired.csv resample the 48 graphs 10,000 times with all methods, trials and seeds paired. They condition on the fitted models and exclude retraining uncertainty.

Fixed and order are the fixed-order and learned-order AR policies with a color entropy bonus. Flow updates the free vertices in parallel. Mean uses deterministic times, bridge draws sorted uniform times, and deadline draws a Poisson event count with mean n − 1. The first two use n − 1 calls per attempt. In the deadline panel AR stops after completing its writes and an unfinished board fails. Flow starts with a complete random board and uses all events. The deadline comparison consequently has different realized budgets. Flow uses its original per-call transition throughout.

## Diagnosing the differences

- **Flow retention.** We replayed the deterministic and fixed-count random flow policies on dense graphs of 24 and 40 vertices. Every saved final per-graph pass@1 and pass@4 count matched. We checked the board after each update without feeding the checks back. The final4 column uses one check per attempt. The ever4 column gives credit for any valid board visited after any update in four attempts. It uses extra observations and is a diagnostic. Initial boards are excluded.
- **Identical prefixes.** For each edge incident to the red clue, color the neighbor green or blue. The prefixes are viable by color permutation of any valid coloring. Keep prefixes with at least one common neighbor and at least one unforced blank. The other blanks can use more than one color. Every common neighbor must use the third color. At the mean second event time 2/n, average each model’s total selection probability on those forced blanks. Separately, average probability of the correct color uniformly over the forced blanks within each prefix. Average over prefixes. At 40 vertices this uses 152 prefixes on 26 graphs. The six-vertex panel is reserved by labeling and can overlap training by isomorphism.
- **Selector intervention.** At each of the 39 writes, run both policies on the same board. Take seed 23’s choice of vertex for the first L writes and seed 11’s thereafter. Draw the color from seed 11 throughout. Hold the ordered times and Gumbel random draws fixed across conditions. This uses two calls per write. At L = 0 and L = 39 the replay reproduced the [previous swap](../transfer-audit/selector.csv) per graph. The paired outcomes file gives counts out of 16 attempts and four groups of four per graph. The intervention concerns a particular pair of models, so it cannot explain all seed variation.

## Reproduction

Extract the archive and run these commands from its root. Python 3.12.8, CPU PyTorch 2.9.1, NumPy 2.4.0 and NetworkX 3.6.1 were used. The archive includes all original checkpoints needed for these tests. Run the following to aggregate the saved per-graph records.

```sh
python3.12 -B collect.py
```

For fresh evaluation use another directory with the top-level Python files, JSON and transfer.csv, the old/ reference counts and only the .pt files in runs/. Completed evaluation CSVs are skipped. The per-graph trace and prefix scripts verify their control rows automatically.

```sh
python3.12 -B sizes.py build
for seed in 11 23 47
do
    python3.12 -B sizes.py "$seed"
    python3.12 -B flow_trace.py "$seed"
done
python3.12 -B selector_probe.py
python3.12 -B prefix.py
python3.12 -B collect.py
```
