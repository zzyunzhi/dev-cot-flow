# Paired GRPO ratio comparison

We compare three training rules on the §4.4 parallel refinement policy (two-call persistence) using seeds 11, 23, 47, 61, 79 and 97. Refit all arms. The first three joint runs are also replication checks against the archived results. Keep the architecture, initialization, shuffled training stream, clock and action uniforms, two Adam passes and 2,400 batches per run fixed within a seed. Use N = n - 1 editable sites. The log probability difference d is for one whole transition. Clip in [0.8, 1.2] after exponentiation.

* joint (control) uses exp(d)
* root (primary contrast with joint) uses exp(d/N)
* scaled (diagnostic) uses exp(d/N) with the objective multiplied by N, to match the derivative at d=0

Primary outcome is final single-attempt success on dense 40-vertex graphs, averaged equally across the two existing test sets. Secondary outcomes include dense 24, sparse 24/40 and six-panel validation. Four trials per graph are scored individually, with n-1 calls. Use the last checkpoint only. Compare paired seed differences in percentage points, show each seed and a descriptive two-sided 95% paired t interval across seeds. The panels have been used previously. Inference applies to training variability on these panels. Report pass-two clipping (active flat branch by advantage sign and out-of-band frequency) on decisions with nonzero advantage. Neither the learning rate nor the clipping band is tuned. This study concerns the ratio, not a comparison of learned rates and endpoint prediction.
