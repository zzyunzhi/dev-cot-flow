"""Parallel editing with one log rate per alternative color and per call.

Use ParallelFlow.fresh(Net()) for fresh models. The result has a learned log
rate for each color, with no extra transition scale or logit bounds. Inputs use
the graph representation of train.Net. The first vertex is the fixed clue.
"""
from copy import deepcopy
from math import isfinite, log

import torch
from torch import nn


class ParallelFlow(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    @classmethod
    def uniform(cls, net):
        """Copy the backbone and initialize a uniform update over all colors."""
        return cls.fresh(net, half_life=0.)

    @classmethod
    def fresh(cls, net, *, half_life=0.):
        """Set an initial memory half-life in calls. Zero means a uniform redraw.

        For K colors the nonconstant eigenvalue is (K * stay - 1)/(K - 1).
        The update probabilities are entirely learned after initialization.
        """
        actor = deepcopy(net)
        head = actor.head[-1]
        k = head.out_features
        if k < 2 or not isfinite(half_life) or half_life < 0:
            raise ValueError("Use at least two colors and a finite, nonnegative half-life.")
        retention = 2. ** (-1. / half_life) if half_life else 0.
        stay = (1. + (k - 1) * retention) / k
        if stay >= 1.:
            raise ValueError("The requested half-life rounds the stay probability to one.")
        with torch.no_grad():
            head.weight.zero_()
            head.bias.fill_(log(-log(stay) / (k - 1)))
        return cls(actor).train(net.training)

    def forward(self, adjacency, board, times):
        current = board[:, 1:, None]
        log_rates = self.actor(adjacency, board, times)[:, 1:]
        rates = log_rates.exp().scatter(-1, current, 0.)
        total = rates.sum(-1, keepdim=True)
        log_change = (-torch.expm1(-total)).log()
        log_probs = log_rates - total.log() + log_change
        return log_probs.scatter(-1, current, -total)
