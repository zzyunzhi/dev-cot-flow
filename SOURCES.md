# Search experiments in Section 4

Each study runs from its own directory. Several studies use the same module names with different implementations. Keep their Python files and fixed graph inputs together when copying a study to a fresh working directory.

| Study | Where to start |
| --- | --- |
| Graph coloring | [search-behavior](search-behavior/README.md) |
| 2-SAT and coloring diagnostics | [construction-refinement](construction-refinement/README.md) |
| 3-SAT, Subset Sum and Sudoku | [search-tasks](search-tasks/README.md) |
| 2-SAT unit propagation comparisons | [unit-protocol.md](search-tasks/unit-protocol.md) |
| Matched network evaluation budgets | [matched-nfe](matched-nfe/README.md) |
| Comparison plots | [comparison/build.py](comparison/build.py) |

The remaining folders preserve the earlier ablations. The [six-vertex](six-vertex/) directory contains the original scripts from the top-level evidence archive. The top-level trainer and evaluator include later changes.

## Working from Git

Use Python 3.12 with PyTorch and NumPy. The study READMEs give the versions, run order and dependencies. Where they start by extracting Python files and graph inputs from an archive, those files are already in the corresponding source directory. For the three additional tasks, follow the download instructions and check the files against [inputs.sha256](search-tasks/inputs.sha256).

Run training in fresh working directories. Some scripts skip outputs that already exist. The evidence archives, trained weights, recorded scores and generated figures are separate from this source snapshot. Replaying saved runs requires those artifacts. To rebuild the comparison plots with the recorded results available, run `python3.12 -B comparison/build.py /path/to/equivariant-coloring` from this directory. The argument points to the results tree, including `search-tasks/evidence.zip`.

For a quick check without training, run `python3.12 -B check_ar.py` here and `python3.12 -B check_oracle.py` inside `search-behavior`. In a fresh copy of `construction-refinement`, run `python3.12 -B logic.py` followed by `python3.12 -B check.py`.
