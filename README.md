# Autoregressive search and parallel refinement

**Should a solver choose which variable to fill next, or keep revising its guesses?**

Each solver gets one network call per unknown. We train a separate Transformer for each task and policy, rewarding only valid final answers.

- **Fixed-order autoregression (AR)** commits to one value per call, in input order.
- **Learned-order AR** chooses the next blank, then commits to its value.
- **Parallel refinement** starts with a random answer and can revise every unknown on each call.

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
