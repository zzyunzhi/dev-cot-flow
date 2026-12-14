"""Fixed-count continuous-time experiments. Train on the same ordered uniforms for both actors."""
import csv, time, sys, torch, numpy as np
from train import Net, bank, inputs, action_logp, draw, check, RUN

def schedule(kind, b, k, seed):
    if kind=='random':
        g=torch.Generator().manual_seed(seed+300000000)
        return torch.rand((b,k),generator=g).sort(1).values
    if kind=='mean':
        return (torch.arange(1,k+1)/(k+1)).expand(b,-1)
    if kind=='index':
        return (torch.arange(k)/k).expand(b,-1)
    raise ValueError(kind)

@torch.no_grad()
def rollout(net, mode, adj, edges, seed, timing='random'):
    assert mode=='ar'
    groups, n, _ = adj.shape
    k=n-1
    b=groups*8
    clock=schedule(timing,b,k,seed)
    gen=torch.Generator().manual_seed(seed)
    x=torch.randint(3,(groups,n),generator=gen) if mode=='flow' else torch.full((groups,n),3)
    x[:,0]=0
    x=x.repeat_interleave(8,0)
    a=adj.repeat_interleave(8,0)
    eps=torch.rand(k,b,k if mode=='flow' else 1,generator=gen)
    rows=[]
    for j in range(k):
        lp=action_logp(net,a,x,clock[:,j],mode,j)
        y=draw(lp,eps[j])
        old=lp.gather(2,y.unsqueeze(2)).squeeze(2).sum(1)
        rows.append((x,y,old))
        x=x.clone()
        if mode=='flow':x[:,1:]=y
        else:x[:,j+1]=y[:,0]
    assert (x[:,0]==0).all() and x.max()<3
    result=check(x,edges.repeat_interleave(8,0)).view(groups,8).float()
    return [torch.stack(z,1) for z in zip(*rows)],clock,result
