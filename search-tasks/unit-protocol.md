# 2-SAT rule comparisons

Use the Python 3.12 and PyTorch environment in the adjacent 2-SAT study. Unpack its construction-refinement/evidence.zip separately. From this folder run the following commands with the absolute path of that extracted directory.

    python3.12 -B unit.py /path/to/extracted/archive
    python3.12 -B later.py /path/to/extracted/archive
    python3.12 -B unit_learning.py /path/to/extracted/archive

The rule has explicit procedural access to forced moves and their values. It proceeds without backtracking, assigning all unit consequences first. A contradictory implication fails the attempt. If no unit remains it chooses a random free variable and random bit. unit-random.csv reports single-run wins from 1,024 trials on each held-out instance. The two neural baselines in the HTML table are the original GRPO results from sat-success.csv.

unit-cascade.csv compares each sampled learned-order trace in the original dense size-40 evaluation with a unit-first rule until no forced moves remain. The first nonforced choice or wrong value stops the count. Condition on forced_by_pin > 0. full_cascade is one if the model followed the complete initial chain, irrespective of the order of unit moves.

unit-sign-test.csv and unit-later.csv contain one row per matched edge and state. Active means the assigned literal is false, inactive means it is true. Score both signs of the other literal. Each active and inactive probability is a mean over its two signs. right_active measures value accuracy given selection. tracks_active measures whether the model's preferred value follows both changes. For later states we include only viable prefixes from the first trial after 1, 4 or 8 decisions on dense 40-variable instances. Only consider edges without the pin. Aggregate over all eligible records within each training seed, then average the seeds equally. An instance may contribute multiple edges or prefixes.

These probes were designed after examining the original experiment. They establish a response to changing the clause on the tested inputs. They do not identify the model's internal algorithm.

unit-learning.csv repeats the 64 eligible initial clause changes per seed on the dense size-40 panel every 400 batches starting at initialization. Ties at 0.5 do not count as tracking both sign changes. The comparison holds the inputs fixed across checkpoints.

The separate replay script reconstructs the attention, sampling, forced pin, blank-variable checks and outcome for all final fixed-order and learned-order 2-SAT runs. It reads only the held-out formulas and parameters to sample, then compares the resulting labels against the original scores. Each tested size and clause-count pair is disjoint from training.

    python3.12 -B replay_logic.py /path/to/extracted/archive
