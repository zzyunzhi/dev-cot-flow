# Autoregressive search and parallel refinement

**Should a solver choose which variable to fill next, or keep revising its guesses?**

Each solver gets one network call per unknown. We train a separate model for each task and policy.

## Architecture and objective

### One network call

The [Transformer](search-tasks/net.py) embeds each variable’s value or blank, its role and the call time in 32 dimensions. Both layers use four full-attention heads with learned biases for relations such as graph edges.

Call times are sorted uniform draws from $[0,1]$. Each call produces **one action**.

- **Fixed-order autoregression (AR)** samples from the softmax over values for the next blank in input order.
- **Learned-order AR** adds a linear head to score blanks. It samples a blank, then its value. Both AR policies commit to each choice.
- **Parallel refinement** starts from a random answer. It samples all unknowns independently given the current assignment, then applies the updates together.

### Training objective

The reward is 1 for a valid final answer and 0 otherwise.
Group relative policy optimization (GRPO) compares eight attempts per problem.

Each call inherits its attempt’s advantage $A$. Compute it by subtracting the group mean reward from the attempt’s reward and dividing by the group standard deviation. If all rewards agree, $A=0$.

The [policy update](search-tasks/fit.py) maximizes the mean of the following expression over calls.

$$
\min(rA,\,\bar r A) + 0.06\,H
$$

- $r$ is the probability of the full action under the current policy divided by its probability under the policy that generated it, given the same input.
- $\bar r$ is $r$ clipped to $[0.8,1.2]$.
- $H$ is the entropy in nats of the AR value distribution at the chosen blank. For refinement, $H=0$.

The [actor–critic variant](search-behavior/credit.py) estimates $A$ per call using a learned predictor of final success. The predictor is used only during training.

## How often does one attempt succeed?

We trained on smaller problems and tested on larger ones. Coloring and 2-SAT each start with one value fixed, leaving 39 decisions.

| Test set | Calls | Fixed-order AR | Learned-order AR | Parallel refinement |
| :--- | ---: | ---: | ---: | ---: |
| [3-coloring](search-behavior/) · 40 vertices, dense | 39 | 0.2 ± 0.3 | **24.7 ± 3.3** | 10.4 ± 2.8 |
| [2-SAT](construction-refinement/) · 40 variables, dense | 39 | 2.1 ± 0.0 | **61.3 ± 19.8** | 4.2 ± 3.9 |
| [3-SAT](search-tasks/README.md#3-sat) · 16 variables | 16 | 22.5 ± 1.5 | **65.0 ± 4.4** | 62.5 ± 3.1 |
| [Sudoku](search-tasks/README.md#sudoku) · 16 blanks | 16 | 53.2 ± 21.9 | **60.0 ± 19.2** | 26.3 ± 2.6 |
| [Subset Sum](search-tasks/README.md#subset-sum) · 16 items, weights 1–15 | 16 | 5.2 ± 1.0 | **5.8 ± 5.0** | 1.5 ± 0.3 |

Scores are single-attempt success rates (%) for models trained with GRPO. We report the mean ± one standard deviation across three seeds.

**On 3-SAT, the ranking flips with retries.**
With four attempts per formula (64 calls), parallel refinement solves **88.3%** of formulas at least once, learned-order AR **78.4%**, and fixed-order AR **40.9%**.

## Run the coloring experiment

### Check the setup

Start in the repository root with Python 3.12.

```sh
python -m pip install numpy==2.4.0 torch==2.9.1
cd search-behavior
python check_oracle.py
```

The check should agree with exhaustive search on 2,400 partial colorings.

### Train and evaluate

In the same directory, run all three policies with GRPO and actor–critic, each with three seeds.

```sh
python fit_all.py
python score.py
python summarize.py
```

Open `performance.csv` for averages or `performance-by-seed.csv` for individual runs.

[Other experiments](SOURCES.md) · [Comparing inference budgets](matched-nfe/)
