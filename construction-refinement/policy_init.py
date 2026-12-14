"""Task-independent, exchangeable initialization for relative attention."""
import torch
from torch import nn


def initialize_relations(model, seed):
    """Seed existing relation tables without advancing the actor's RNG stream."""
    generator = torch.Generator(device="cpu").manual_seed((971004 + seed) % 2**64)
    for block in model.layers:
        # A relation label is a one-hot input to a linear map to attention heads.
        nn.init.xavier_uniform_(block.bias, generator=generator)
    return model
