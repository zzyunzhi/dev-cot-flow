# Clock and entropy ablations

One actor writes the next vertex in fixed order, another uses the same AR rule with a 0.06 entropy bonus, and a third redraws the free vertices in parallel. The main table in [clocks.csv](clocks.csv) includes the three training clocks and inference controls. See [budgets.csv](budgets.csv) for the dense-graph effort experiment, [errors.csv](errors.csv) for the first impossible prefixes, [timing.csv](timing.csv) for the time input audit, and [contrasts.csv](contrasts.csv) and [distance_summary.csv](distance_summary.csv) for paired graph intervals. All reported CSV rates are fractions. Filter on seed = all for pooled rows where applicable.

## Data and design

Training uses the existing unscreened bank of 6,309 labeled six-vertex graphs with eight edges, excluding the original reserved edge lists. There is one red clue at vertex 1. The larger-graph panel in fresh.json was drawn separately for the earlier clock experiment. We reused it for these exploratory follow-ups. There are 96 graphs with 32 edges and 96 with 55, all with 24 vertices. The generator rejection samples labeled graphs with three-colorable solutions. The solver provides no labels or action masks to the policies.

Training uses seeds 11, 23, 47, two Transformer layers, width 32, four heads, 2,400 batches of eight graphs and eight trials per graph, and two passes of clipped GRPO. All learn from terminal validity. The bonus adds 0.06 times the categorical entropy to the maximized objective per AR decision, even on flat batches. Flow uses the same categorical map with scale 0.2 in every call, independent of the elapsed interval. Each flow training group shares its initial random board. Inference uses independent starts. One rollout call costs one network evaluation of one board. AR only needs one final-layer query, so matching calls does not match floating-point operations.

The horizon is one. With N free vertices, the mean clock uses the N deterministic times j/(N+1), the bridge uses N ordered independent uniform draws, and the deadline clock draws a Poisson(N) count then that many ordered uniform times. In the deadline setting flow uses every ring and AR stops after N writes. An incomplete AR attempt scores zero. During training, incomplete trials enter within-group reward normalization. Only sampled actions contribute log probabilities. The objective is normalized by 64 times 5, the nominal number of proposals per batch. Counts and event times come from independent parameter-free streams. [train_checks.csv](train_checks.csv) reports actual training rollout calls, completion and maximum likelihood replay discrepancies.

The experiment covers 27 trained checkpoints. Nine existing fixed-count models (bridge_ar, bridge_flow, mean_flow) were replayed. Eighteen new runs fill out the matrix. Each model gets 16 evaluation trials per graph on each panel. Within each graph and seed, consecutive groups of two, four and eight form the corresponding independent restart budgets. The completion column is averaged over attempts. Success_given_complete only counts complete attempts. The deadline cells do not have a fixed number of calls. The deadline models are also tested under the exact-count bridge clock. The bridge models have a second evaluation at deterministic means. The fixed actor in budgets.csv is an earlier fixed-count flow actor trained with its time input zero. Its supplied checkpoint is only a comparison input.

## Diagnostics

The dense panel uses 4,608 trajectories per policy and schedule. The summary checks per-graph terminal counts against earlier records in results.csv and controls.csv, including extra controls from the earlier panel that are outside the current comparison. For the fixed-count AR tests, reach.py enumerates all compatible complete colorings offline. The first write leaving their prefix set is a conflict if it immediately violates an edge to a colored neighbor. Otherwise it is a legal dead end. For these choices the delay is the first d such that the induced graph on vertex 1 and the first j+d free variables admits no extension of the frozen prefix of j writes. The radius is the smallest induced graph ball around the newly assigned vertex on which the prefix restrictions already preclude coloring. Negative delay/radius denotes a successful trajectory.

Audit.py independently reconstructs 64 five-write rollouts per fixed-count AR checkpoint and checks selected rows against full attention, saved log probabilities, rollout states, actions, rewards and gradients. An additional nonconstant functional of every log probability prevents a zero-advantage batch from making the gradient test vacuous. It evaluates 725 distinct viable prefixes indexed by graph and prefix, each before one of the first four decisions with at least one locally legal but doomed color. For each state we draw 12 schedules independently of its history and report the mean total variation between next-color distributions at the sampled time and mean time for that write. The extreme contrast compares times 0 and 1. These are frozen-state tests, not samples from the conditional distribution of times given that the actor visited the prefix. Distance.py restricts to 294 cases with two legal colors and exactly one viable color. It stratifies by the radius needed to rule out the bad legal color.

Summarize.py resamples graph indices 10,000 times, keeping the three fitted networks fixed. The 95% percentile intervals reflect variation across held-out graphs. Repeated trajectories on a graph do not provide independent graphs or independently trained policies. The comparisons are exploratory. No adjustment for multiple comparisons was made.

## Reproduction

The archive includes this folder's code and raw data. Use the environment in versions.txt. To check and reaggregate the recorded data, extract it and run the following command in the extracted directory.

```sh
python3.12 -B summarize.py
```

To repeat the evaluations with supplied checkpoints, run the commands below in a copy of the extracted archive. Generated CSVs in that copy will be replaced. The training commands reuse existing final checkpoints. To retrain the main matrix in a separate directory, copy the Python scripts, both JSON files, results.csv and controls.csv, create runs/ and place only the three fixed-*-2400.pt control checkpoints there. A different numerical environment can change training trajectories. The exact comparisons against earlier recorded terminal counts require matching checkpoints.

```sh
for s in 11 23 47
do
  for mode in ar entropy flow
  do
    if [ "$mode" = entropy ]; then
      python3.12 -B fixed_ar.py entropy "$s" random
      python3.12 -B fixed_ar.py entropy "$s" mean
    else
      python3.12 -B bridge.py "$mode" "$s" random
      python3.12 -B bridge.py "$mode" "$s" mean
    fi
    python3.12 -B deadline.py "$mode" "$s"
    for tr in mean bridge deadline
    do
      python3.12 -B compare.py "$s" "$tr" "$mode"
    done
  done
  python3.12 -B effort.py "$s"
  python3.12 -B effort.py "$s" matched
done
python3.12 -B reach.py
python3.12 -B audit.py
python3.12 -B distance.py
python3.12 -B summarize.py
```

The extra script fresh.py regenerates the held-out panel if needed. Raw test files store per-graph counts. Per-trajectory AR states are the terminal color sequences, which determine all preceding prefixes. The raw runs for deadline AR also contain unanswered positions if the budget ran out. Only the complete fixed-count schedules enter reach.csv.

For an additional matched-budget check, [matched.csv](matched.csv) repeats the bridge-trained flow evaluation on the same graphs and draws, with deterministic mean times at every budget. Compare this table to mean_flow in [budgets.csv](budgets.csv) to hold the inference schedule fixed while varying training. The term continuous run in the figure means one uninterrupted sequence of full-board redraws. The random times in this run are sampled conditional on the exact call count.
