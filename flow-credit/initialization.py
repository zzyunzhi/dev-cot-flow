"""Portable starting parameters, independent of task-specific relation names."""
import math
import torch
from torch import nn

def initialize_relations(model, seed):
    """The relation table is a linear map from one-hot relation to head logits."""
    gen=torch.Generator(device='cpu').manual_seed(971004+seed)
    for block in model.layers:
        nn.init.xavier_uniform_(block.bias, generator=gen)
    return model

def initial_stay(categories, half_life):
    if categories < 2 or half_life < 0:
        raise ValueError('Need at least two categories and a nonnegative half-life.')
    r=2.**(-1./half_life) if half_life else 0.
    return (1+(categories-1)*r)/categories

@torch.no_grad()
def initialize_editor(model, half_life):
    """Initialize a shared per-site head predicting alternative log rates."""
    head=model.head[-1]
    p=initial_stay(head.out_features,half_life)
    head.weight.zero_()
    head.bias.fill_(math.log(-math.log(p)/(head.out_features-1)))
    return model
