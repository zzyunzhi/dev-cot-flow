"""Compare the exact gradients on a six-vertex graph, without Monte Carlo noise.

Use python check_gradient.py PATH_TO_EXTRACTED_EXPERIMENT after running train.py.
The experiment must contain train.py, graphs.json and runs/flow-11-2400.pt.
All changes to the model are in memory. The step below illustrates plain gradient
ascent and is independent of the GRPO routine that produced the saved weights.
"""
import argparse
import itertools
from pathlib import Path
import sys

import torch


def check_gradients(root, step_size):
    sys.path.insert(0, str(root))
    import train

    train.RUN = root / "runs"
    model = train.get(11, "flow").double()
    boards = torch.tensor([(0,) + v for v in itertools.product(range(3), repeat=5)])
    count, n = boards.shape
    graph, _, edges = train.data()["six"][0]
    assert graph == 657805142
    edges = torch.tensor(edges).expand(count, -1, -1)
    inputs = train.inputs(edges, n)
    reward = train.check(boards, edges).double()
    initial = torch.ones(count, dtype=torch.double) / count
    destinations = boards[:, 1:].T.unsqueeze(0).expand(count, -1, -1)

    def log_kernels():
        rows = []
        for j in range(5):
            t = torch.tensor([j / 5], dtype=torch.double)
            logits = model(inputs, boards, t)
            log_prob = train.lp_for(logits, boards, "flow", j, 0.2)
            rows.append(log_prob.gather(2, destinations).sum(1))
        logs = torch.stack(rows)
        assert (logs.exp().sum(-1) - 1).abs().max() < 1e-10
        return logs

    def expected_reward(logs):
        prob = initial
        for kernel in logs.exp():
            prob = prob @ kernel
        return prob @ reward

    def weighted_log_likelihood(reference, logs):
        # The derivative ignores the parameter-independent initial board law.
        kernels = reference.detach().exp()
        backward = [reward]
        for kernel in reversed(kernels):
            backward.append(kernel @ backward[-1])
        prob = initial
        value = 0
        for j, kernel in enumerate(kernels):
            # Probability of this transition AND eventual success under reference.
            weight = prob[:, None] * kernel * backward[-j-2][None, :]
            value = value + (weight * logs[j]).sum()
            prob = prob @ kernel
        return value

    def gradient(value):
        tensors = torch.autograd.grad(value, model.parameters(), retain_graph=True)
        return torch.cat([v.flatten() for v in tensors])

    def compare(label, reference, logs):
        reward_gradient = gradient(expected_reward(logs))
        fit_gradient = gradient(weighted_log_likelihood(reference, logs))
        relative_error = (reward_gradient - fit_gradient).norm() / reward_gradient.norm()
        print(label, "relative gradient error", relative_error.item())
        if reference is logs:
            torch.testing.assert_close(reward_gradient, fit_gradient, rtol=1e-8, atol=1e-10)
        return reward_gradient

    original = log_kernels()
    direction = compare("At the sampling policy", original, original)
    with torch.no_grad():
        index = 0
        for parameter in model.parameters():
            size = parameter.numel()
            parameter.add_(direction[index:index+size].view_as(parameter) * step_size)
            index += size
    updated = log_kernels()
    compare("After one step, original reference", original, updated)
    compare("After one step, renewed reference", updated, updated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--step-size", type=float, default=0.01)
    args = parser.parse_args()
    check_gradients(args.root.resolve(), args.step_size)
