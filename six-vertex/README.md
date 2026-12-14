# Six-vertex coloring experiments

This earlier study asks how the timing of updates affects search.
For the comparison with learned-order AR, see [the mixed-size coloring study](../search-behavior/).

## Training and evaluation

Run the scripts in this directory with Python 3.12, NumPy 2.4.0 and PyTorch 2.9.1.
Use a fresh copy for each run because the scripts reuse checkpoints in `runs/`.

```sh
python train.py
python evaluate.py
```

Training draws from 6,309 labeled graphs with six vertices and eight edges.
Vertex 0 stays red. Each model receives a reward of one for a valid final coloring and zero otherwise.

| Run label | Decision at each call |
| --- | --- |
| `ar` | Color the next vertex in input order. |
| `entropy` | Use the same order with a 0.06 entropy bonus during training. |
| `flow` | Update all five free vertices in parallel. Each can keep its color. |

Each of the three seeds uses 2,400 batches of eight graphs with eight trials per graph.
The 24-vertex tests have 32 edges in the sparse set and 55 in the dense set.

### Reading the budget comparisons

On a 24-vertex graph each strategy below uses 92 network calls and four final checks.

- `iid4` starts four independent trajectories.
- `beam4` keeps the four most likely prefixes at each step.
- `continue4` carries the last coloring forward and restarts the clock on each pass.

## Timing and coverage

The parallel policy trained for five rounds. For a test with *T* free vertices,
the unscaled schedule uses steps of length 1/*T*.
The accelerated schedule multiplies all rates by *T*/5, keeping the same time input.

| Question | Scripts |
| --- | --- |
| Does refining the time grid recover the continuous-time process? | [Exact transitions](continuous.py) and [independent check](clock_audit.py) |
| What if one vertex updates at a time? | [Train the Poisson model](event.py) and [test transfer](beyond.py) |
| How often does the random clock skip a vertex? | [Compare visits with and without replacement](visit_control.py) |

The Poisson model learns its own policy. Its results cannot measure the effect of changing only the parallel policy’s clock.

## Which decisions rule out a solution?

[Prefix diagnostics](diagnostics.py) enumerate valid continuations.
A new color can fail immediately by matching a neighbor, or it can look legal while leaving no valid completion.
[Controlled graphs](controls.py) test whether the policy distinguishes choices with different consequences.

A separate experiment freezes the entropy-regularized AR policy and learns to predict the chance of success after each possible color choice.

1. [Fit the value predictor](action_value.py) on verified trials.
2. [Evaluate the predictor](evaluate_value.py) against exact continuation probabilities.
3. [Track surviving prefixes](survival.py) to locate the first irreversible mistake.

This experiment uses the predictor during inference.
The [actor–critic study](../flow-credit/) uses a critic during training.

[Historical replay](historical.py) requires separately saved `column-*.npz` weights.
The standard training and evaluation commands above run without them.
