"""Check the one-query AR path against selecting the corresponding full output."""
import torch

import train


def check():
    torch.manual_seed(23)
    net = train.Net().double()
    # A fresh policy has a zero head, which would hide errors in attention.
    torch.nn.init.normal_(net.head[-1].weight, std=0.2)
    edges = train.bank()[:4]
    graph = train.inputs(edges, 6)
    for mode in ("ar", "entropy", "flow"):
        states, actions, stored, _, _ = train.sample(
            net, mode, graph, edges, 2, torch.Generator().manual_seed(47)
        )
        b, t, n = states.shape
        repeated = graph.repeat_interleave(2, 0)
        logs, entropy = train.score(net, mode, repeated, states, actions)
        # Compare the sampled actions with the batched training pass.
        torch.testing.assert_close(logs, stored)
        idx = torch.arange(t).repeat(b)
        x = states.flatten(0, 1)
        z = net(repeated.repeat_interleave(t, 0), x, idx / t)
        full = train.lp_for(z, x, mode, idx, 1/t)
        target = full.gather(2, actions.flatten(0, 1).unsqueeze(2))
        target = target.sum((1, 2)).view(b, t)
        target_entropy = -(full.exp() * full).sum(-1).mean()
        torch.testing.assert_close(logs, target, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(entropy, target_entropy, rtol=1e-10, atol=1e-10)
        actual_grad = torch.autograd.grad(logs.mean() + entropy, net.parameters())
        expected_grad = torch.autograd.grad(target.mean() + target_entropy, net.parameters())
        for a, b_grad in zip(actual_grad, expected_grad):
            torch.testing.assert_close(a, b_grad, rtol=1e-9, atol=1e-10)
        print(mode, "log probabilities, entropy and gradients agree")

    # Check the scalar query used in sampling and in beam search on larger graphs.
    for tag in ("sparse", "dense"):
        edges = torch.tensor([g[2] for g in train.data()[tag][:8]])
        graph = train.inputs(edges, 24)
        x = torch.randint(0, 3, (8, 24))
        x[:, 0] = 0
        for vertex in (23, 12, 1):
            x[:, vertex:] = 3
            clock = torch.tensor([(vertex - 1) / 23], dtype=torch.double)
            full = net(graph, x, clock)
            one = net(graph, x, clock, vertex=vertex)
            torch.testing.assert_close(one, full[:, vertex:vertex+1], rtol=1e-10, atol=1e-10)
    print("single-query logits agree on both 24-vertex sets")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    check()
