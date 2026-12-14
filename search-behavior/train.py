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
    # 0 unrelated, 1 directly connected, 2 self. No raw ID or order enters the scorer.
    a=torch.zeros(len(e),n,n,dtype=torch.long);a.diagonal(dim1=1,dim2=2).fill_(2)
    u,v=e.unbind(-1);i=torch.arange(len(e))[:,None]
    a[i,u,v]=1;a[i,v,u]=1
    return a
def check(x,e):
    u,v=e.unbind(-1)
    return (x.gather(1,u)!=x.gather(1,v)).all(-1)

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
        self.bias=nn.Parameter(torch.zeros(3,4))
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
        self.color=nn.Embedding(4,32)
        self.clue=nn.Embedding(2,32)
        self.clock=nn.Linear(1,32)
        self.layers=nn.ModuleList([Block(),Block()])
        self.head=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,3))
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
def rates(z,x):
    # Two off-diagonal rates per free site, each bounded above by 20.
    return (2*z.clamp(-12.,math.log(10.)).exp()).scatter(-1,x[...,None],0.)
def jump_logp(z,x,h):
    r=rates(z,x);lam=r.sum(-1,keepdim=True)
    logchange=torch.log(-torch.expm1(-h*lam))
    return (r.clamp_min(1e-30).log()-lam.log()+logchange).scatter(-1,x[...,None],-h*lam)
def lp_for(z,x,mode,idx,h):
    if mode=='flow':return jump_logp(z[:,1:],x[:,1:],h)
    return z[torch.arange(len(z)),idx+1].log_softmax(-1)[:,None,:]

def action_logp(net,a,x,clock,mode,idx,h):
    if mode=='flow':
        return jump_logp(net(a,x,clock)[:,1:],x[:,1:],h)
    return net(a,x,clock,vertex=idx+1).log_softmax(-1)

def draw(logp,u):
    p=logp.exp()
    return (u>=p[...,0]).long()+(u>=p[...,0]+p[...,1]).long()
@torch.no_grad()
def sample(net,mode,a,e,k,gen,scale=1.,steps=None):
    b,n,_=a.shape
    t=steps or n-1
    assert mode=='flow' or t==n-1
    x=torch.randint(3,(b,n),generator=gen) if mode=='flow' else torch.full((b,n),3)
    x[:,0]=0
    x=x.repeat_interleave(k,0);a=a.repeat_interleave(k,0)
    noise=torch.rand(t,b*k,n-1 if mode=='flow' else 1,generator=gen)
    states=[];actions=[];scores=[]
    for j in range(t):
        # Piecewise-constant time dependence permits exact event simulation as a check.
        clock=(5*j//t)/5 if mode=='flow' else j/t
        lp=action_logp(net,a,x,torch.tensor([clock]),mode,j,scale/t)
        y=draw(lp,noise[j])
        states.append(x);actions.append(y);scores.append(lp.gather(2,y[:,:,None]).squeeze(2).sum(1))
        if mode=='flow':x=torch.cat([x[:,:1],y],1)
        else:x=x.clone();x[:,j+1]=y[:,0]
    reward=check(x,e.repeat_interleave(k,0)).view(b,k).float()
    return torch.stack(states,1),torch.stack(actions,1),torch.stack(scores,1),reward,x
def score(net,mode,a,states,actions):
    b,t,n=states.shape
    x=states.flatten(0,1);ix=torch.arange(t).repeat(b)
    clock=(5*ix//t)/5 if mode=='flow' else ix/t
    lp=action_logp(net,a.repeat_interleave(t,0),x,clock,mode,ix,1/t)
    logs=lp.gather(2,actions.flatten(0,1).unsqueeze(2)).squeeze(2).sum(1).view(b,t)
    ent=-(lp.exp()*lp).sum(-1).mean()
    return logs,ent
def stem(seed,mode):return RUN/f'{mode}-{seed}'
def get(seed,mode,step=2400):
    m=Net()
    m.load_state_dict(torch.load(f'{stem(seed,mode)}-{step}.pt',weights_only=True))
    return m.eval()
def fit(job):
    seed,mode=job
    path=stem(seed,mode)
    if Path(f'{path}-{MARKS[-1]}.pt').exists():return
    torch.manual_seed(seed)
    # This CLI reproduces the archived six-vertex experiment.
    net=Net(legacy_relations=True)
    bias=[v for k,v in net.named_parameters() if k.endswith('.bias') and v.ndim==2]
    assert len(bias)==2
    other=[v for v in net.parameters() if not any(v is u for u in bias)]
    opt=torch.optim.Adam([dict(params=other,lr=.00065),dict(params=bias,lr=.012)])
    pool=bank();draws=np.random.default_rng(409100+seed).integers(len(pool),size=(MARKS[-1],8))
    start=time.perf_counter()
    with open(f'{path}.csv','w') as f:
        w=csv.writer(f);w.writerow(['batch','wins','mixed','entropy','maxerr','elapsed'])
        for j,ix in enumerate(draws,1):
            e=pool[ix];a=inputs(e,6)
            s,y,old,r,x=sample(net,mode,a,e,8,torch.Generator().manual_seed(3470000+seed*50000+j))
            adv=((r-r.mean(1,keepdim=True))/r.std(1,correction=0,keepdim=True).clamp_min(1e-8)).view(-1,1)
            mixed=int(((r.sum(1)>0)&(r.sum(1)<8)).sum())
            # Same two full passes over all stored states. Skip Adam on flat batches only.
            for epoch in range(2):
                lp,entropy=score(net,mode,a.repeat_interleave(8,0),s,y)
                if not epoch:
                    error=float((lp.detach()-old).abs().max());assert error<.01,error
                ratio=(lp-old).exp()
                loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                if mode=='entropy':loss=loss-.06*entropy
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                if mixed or mode=='entropy':opt.step()
            w.writerow([j,int(r.sum()),mixed,round(float(entropy.detach()),6),error,round(time.perf_counter()-start,3)])
            if j%50==0:f.flush()
            if j in MARKS:
                torch.save(net.state_dict(),f'{path}-{j}.pt')
                print(job,j,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    RUN.mkdir(exist_ok=True)
    jobs=list(itertools.product(SEEDS,MODES))
    with ProcessPoolExecutor(max_workers=6) as pool:list(pool.map(fit,jobs))
