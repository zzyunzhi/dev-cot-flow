import torch
def schedule(kind, b, k, seed):
    if kind=='random':
        g=torch.Generator().manual_seed(seed+300000000)
        return torch.rand((b,k),generator=g).sort(1).values
    if kind=='mean':
        return (torch.arange(1,k+1)/(k+1)).expand(b,-1)
    if kind=='index':
        return (torch.arange(k)/k).expand(b,-1)
    raise ValueError(kind)
