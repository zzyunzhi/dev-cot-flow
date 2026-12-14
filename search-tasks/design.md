# Design

Compare fixed and learned-order autoregression and parallel refinement within three new tasks. Every run starts from fresh weights. Use GRPO with seeds 11, 23 and 47, 2,400 batches of eight instances with eight draws each and no intermediate or partial-credit reward. Training uses shuffled sizes 6, 9, 12 and 15 for Boolean decisions and 1, 2, 3, 4, 5, 6, 8 and 10 hidden cells on 9 by 9 Sudoku. The model gets one call per decision variable on all tasks at training and evaluation. Use one independent rollout per trial without search, early stopping, selection or repair by the verifier. Compare final checkpoints only. Repeated samples estimate single-attempt success.

For 3-SAT train on four times as many distinct signed clauses as variables, unscreened. Score independent tests from SATLIB uf20-91 and uf50-218. For Subset Sum train with numbers in 1 to 15 and a target made from a random nonempty proper subset. Test on new sizes from 8 through 40 and a wider range of integers. For Sudoku test on unseen completed grids with randomly hidden cells, scoring any valid completion, with more blanks than seen during training. These are generated tasks and allow multiple solutions. No earlier checkpoint or model from another domain is used.

Terminology updated to match the labels in the note.
