# Which probability ratio should we clip during parallel refinement?

The refinement policy draws one new color for each of N free vertices given the same input board, including the option of keeping the current color. One training action is the entire vector. With conditionally independent draws, the exact new-policy to rollout-policy probability ratio for that vector is the product of its site ratios.

[Graph-GRPO, Eqs. (13) and (14)](https://arxiv.org/pdf/2603.10395#page=4) uses a matching clipped term for one joint graph transition, along with a reference penalty. The present study has no reference penalty. [dFlowGRPO, Remark 4.1](https://arxiv.org/pdf/2605.09291#page=6) uses the geometric mean of the site ratios. We test that choice within the direct-rate refinement policy. We do not replicate either full training pipeline.

## Comparison

The joint ratio achieved 11.72% single-attempt success on dense 40-vertex graphs. The unscaled geometric mean achieved 6.16% and the scaled version 10.20%. The unscaled root lost to the joint ratio in all six seeds, by 5.56 percentage points on average (95% paired interval for root minus joint of −8.79 to −2.32). Scaling the root loss improved over the unscaled root on all six seeds. Its difference from the joint baseline is less clear (−1.52 points, interval −7.69 to +4.65).

The fraction of nonzero-advantage decisions on the flat branch of the second-pass objective fell from 3.31% for joint to 0.069% for root. During root training the true board ratio fell outside [0.8, 1.2] on 6.77% of such decisions. The transformed ratio fell outside that band on 0.104%. The reduction in clipping therefore reflects the change in the quantity being clipped. This comparison cannot attribute the solve-rate gap to clipping alone.

We keep the joint ratio under the tested training budget. We did not tune the step sizes or clip ranges separately. A different baseline initialization, learning rate, clipping interval or reward could change the result.

See [design.md](design.md) for the plan. The primary comparison is root minus joint on the two dense 40-vertex panels, combined with equal weight. Six paired training seeds determine the descriptive 95% t interval. Three seeds repeat the earlier §4.4 setting. All reported fits were run for this comparison. The existing baseline runs serve only as replication checks. The fixed test panels have been used in other comparisons.

Let d be the difference between the new and old log probability of one board transition, summed across the N sites. For a given advantage A, write L(r) for the smaller of rA and clip(r, 0.8, 1.2)A.

| Arm | Term being maximized | Slope with respect to d at zero |
| --- | --- | --- |
| joint | L(exp(d)) | A |
| root | L(exp(d/N)) | A/N |
| scaled | N × L(exp(d/N)) | A |

Only exp(d) is the actual importance ratio for that action. The two root objectives have identical clipping thresholds, but the scaled version restores the local slope at d = 0. The gradient and optimizer trajectory can still diverge after the first pass. With a positive advantage, the upper threshold expressed as an ordinary ratio moves from 1.2 to 1.2 raised to N. With a negative advantage the lower threshold moves from 0.8 to 0.8 raised to N.

## Matched design

The design follows the [§4.4 refinement policy](../search-behavior/README.md). For each training seed the three actors share initial weights, two-call persistence, the 2,400 batches of graphs, clock draws, random starting boards and categorical sampling uniforms. The policy changes can lead to different sampled colors. Graph sizes are 6, 9, 12 and 15 with 600 batches each. Each batch uses eight graphs with eight rollouts per graph. Only the final board is checked. Terminal rewards are standardized within graph with population standard deviation floored at 1e-8. Groups with no reward variation contribute zero to the loss. All methods use two Adam passes on each batch with any signal, with a gradient norm cap of 1. The two learning rates are 0.012 for attention relation tables and 0.00065 for all other weights. No entropy bonus is applied. The model is selected at batch 2,400 regardless of its evaluation scores.

For evaluation, 4 draws per graph use n−1 calls each. The success rate is the mean of individual draws. There are 48 graphs per density at 40 vertices in each test set. At 24 vertices the first set uses 96 per density and the second 48, with the two sets still weighted equally. Validation averages six panels of 24 graphs each across the two densities and sizes 14, 22 and 34.

## Data and checks

* [by-seed.csv](by-seed.csv) contains one row per fit. Success rates and clipping frequencies are fractions. Columns that start with original or replication are separate panel scores. The initial800 and last200 columns average training rewards, including unsolvable graphs.
* [paired.csv](paired.csv) reports mean percentages, paired differences in percentage points and unadjusted 95% paired t intervals using five degrees of freedom. The improved column counts positive changes, including for diagnostics where larger has no quality interpretation. The individual differences appear in [differences.csv](differences.csv).
* The flat column measures how often the second pass lands on the constant branch of the clipped objective, respecting the sign of the advantage. The outside column ignores the sign. The joint_outside column always checks the true board ratio against [0.8, 1.2]. All three use decisions with nonzero advantage as the denominator within a fit. Means weight seeds equally. Rollouts and decisions within a seed are correlated.
* [Evidence archive](evidence.zip) contains scripts, input panels, logs, final checkpoints and individual evaluation outcomes. Records in ratio_runs/*.scores.csv encode one bit per graph for the indicated draw. The runs and scores subdirectories contain the original §4.4 control checkpoints, logs and outcomes for the three archived seeds. [checks.txt](checks.txt) reports the checks against those originals. The source archive was search-behavior/evidence.zip, SHA-256 7656758c4fa9c0a281e4faceb7a8d2fadbab58271081226b96a7d9bf76f1dbd8.

## Reproduction

Use Python 3.12, CPU PyTorch 2.9.1 and NumPy 2.3.3. In a directory containing the extracted evidence, rebuild the tables from the individual scores using only the standard library.

```sh
python3 -B ratio_summary.py
```

For verification from the saved final checkpoints, run the following from a separate copy of the extracted evidence. The scoring script writes fresh per-draw outcomes.

```sh
python3 -B verify_math.py
python3 -B ratio_score.py
python3 -B ratio_summary.py
python3 -B verify_controls.py
```

To retrain, start with only evidence.zip in an empty directory. The training driver uses three CPU workers by default. Numerical differences across libraries or platforms can affect the learned policies.

```sh
unzip evidence.zip '*.py' '*.json' 'runs/*' 'scores/*'
python3 -B ratio_fit.py
python3 -B ratio_score.py
python3 -B ratio_summary.py
```
