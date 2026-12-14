"""Matched from-scratch training on randomly shuffled sizes with one fixed-count Poisson clock."""
import csv,itertools,random,time,sys,hashlib
from pathlib import Path
import torch
from train import bank,check,draw
from bridge import schedule
from flow_readout import ParallelFlow

torch.set_num_threads(1)
SIZES=(6,9,12,15)
BATCHES=2400
CHECKPOINTS=(0,200,400,600,800,1200,1600,2000,2400)

def stream(seed):
    pool=bank()
    sizes=[n for n in SIZES for _ in range(BATCHES//4)]
    random.Random(801005+seed).shuffle(sizes)
    rng=random.Random(851011+seed)
    signs=torch.Generator().manual_seed(933131000+seed)
    choices={n:list(itertools.combinations(range(n),2)) for n in SIZES}
    for j,n in enumerate(sizes,1):
        if n==6:e=pool[[rng.randrange(len(pool)) for _ in range(8)]]
        else:e=torch.tensor([sorted(rng.sample(choices[n],n*4//3)) for _ in range(8)])
        bits=torch.randint(2,(*e.shape[:2],2),generator=signs)
        yield j,n,torch.cat((e,bits),dim=2),3470000+seed*50000+j

@torch.no_grad()
def flow_rollout(net,mode,a,e,key):
    groups,n,_=a.shape
    k=n-1
    b=groups*8
    ts=schedule('random',b,k,key)
    gen=torch.Generator().manual_seed(key)
    x=torch.randint(2,(groups,n),generator=gen);x[:,0]=0
    x=x.repeat_interleave(8,0)
    a=a.repeat_interleave(8,0)
    eps=torch.rand(k,b,k,generator=gen)
    rows=[]
    for j in range(k):
        lp=net(a,x,ts[:,j])
        y=draw(lp,eps[j])
        old=lp.gather(2,y.unsqueeze(2)).squeeze(2).sum(1)
        rows.append((x,y,old))
        x=x.clone();x[:,1:]=y
    assert (x[:,0]==0).all() and x.max()<2
    result=check(x,e.repeat_interleave(8,0)).view(groups,8).float()
    return [torch.stack(z,1) for z in zip(*rows)],ts,result
