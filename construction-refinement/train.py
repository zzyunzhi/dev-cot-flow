"""Relative-attention actors with a single final query for AR. Terminal rewards only."""
import csv,sys,json,itertools,math,time
from pathlib import Path
from zipfile import ZipFile
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
if __package__:
    from .policy_init import initialize_relations
else:
    from policy_init import initialize_relations
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parent
RUN=Path('runs')
SEEDS=(11,23,47)
MARKS=(300,1200,2400)
MODES=('ar','flow','entropy')
@lru_cache(None)
def data():
    graphs = ROOT / 'graphs.json'
    if graphs.exists():
        return json.loads(graphs.read_text())
    with ZipFile(ROOT / 'evidence.zip') as archive:
        return json.loads(archive.read('graphs.json'))
@lru_cache(None)
def bank():
    exclude={tuple(map(tuple,e)) for key in ('six','paths','reserved') for _,n,e in data()[key]}
    edges=itertools.combinations(range(6),2)
    pool=torch.tensor([e for e in itertools.combinations(edges,8) if e not in exclude])
    assert len(pool)==6309
    return pool
def inputs(e,n):
    # (u,v,b,c) forbids simultaneous assignments x[u]=b and x[v]=c.
    # 0 unrelated, 1 self, 2..5 for ordered literal signs on the two variables.
    a=torch.zeros(len(e),n,n,dtype=torch.long)
    a.diagonal(dim1=1,dim2=2).fill_(1)
    u,v,b,c=e.unbind(-1)
    i=torch.arange(len(e))[:,None]
    a[i,u,v]=2+2*b+c
    a[i,v,u]=2+2*c+b
    return a

def check(x,e):
    u,v,b,c=e.unbind(-1)
    return ((x.gather(1,u)!=b)|(x.gather(1,v)!=c)).all(-1)

def draw(logp,u):
    return (u>=logp[...,0].exp()).long()

def vertex_row(x, vertex):
    """Select one row per board, preserving the length-one query dimension."""
    if isinstance(vertex, int):
        return x[:, vertex:vertex+1]
    batch = torch.arange(len(x), device=x.device)
    return x[batch, vertex].unsqueeze(1)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(32,96);self.o=nn.Linear(32,32)
        self.bias=nn.Parameter(torch.zeros(6,4))
        self.ln=nn.LayerNorm(32)
        self.ff=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
    def forward(self,h,rel,vertex=None):
        b,n,d=h.shape
        norm = self.ln(h)
        if vertex is None:
            q,k,v=self.qkv(norm).view(b,n,3,4,8).permute(2,0,3,1,4).unbind(0)
        else:
            # The last block reads every key/value but only one query.
            # Reuse the packed projection so existing checkpoints still load.
            w, bias = self.qkv.weight, self.qkv.bias
            q = F.linear(vertex_row(norm, vertex), w[:d], bias[:d])
            q = q.view(b,1,4,8).transpose(1,2)
            kv = F.linear(norm, w[d:], bias[d:])
            k,v = kv.view(b,n,2,4,8).permute(2,0,3,1,4).unbind(0)
            h = vertex_row(h, vertex)
            rel = vertex_row(rel, vertex)
        score=(q@k.transpose(-1,-2))/math.sqrt(8)+self.bias[rel].permute(0,3,1,2)
        ctx=score.softmax(-1)@v
        h=h+self.o(ctx.transpose(1,2).reshape_as(h))
        return h+self.ff(h)
class Net(nn.Module):
    def __init__(self, *, legacy_relations=False):
        super().__init__()
        self.color=nn.Embedding(3,32)
        self.clue=nn.Embedding(2,32)
        self.clock=nn.Linear(1,32)
        self.layers=nn.ModuleList([Block(),Block()])
        self.head=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,2))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        if not legacy_relations:
            initialize_relations(self, torch.initial_seed())
    def forward(self,a,x,t,clue=None,*,vertex=None):
        if clue is None:
            clue=torch.zeros_like(x);clue[:,0]=1
        h=self.color(x)+self.clue(clue)+self.clock(t.reshape(-1,1,1))
        for index, block in enumerate(self.layers):
            h=block(h,a,vertex if index==len(self.layers)-1 else None)
        return self.head(h)
