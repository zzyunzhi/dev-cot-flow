"""Matched from-scratch training on randomly shuffled sizes with one fixed-count Poisson clock."""
import csv,itertools,random,time,sys,hashlib
from pathlib import Path
import torch,train
from train import Net,bank,inputs,check,draw,action_logp
from actors import Choose,rollout as choose_rollout
from bridge import schedule,rollout as fixed_rollout
from flow_readout import ParallelFlow

torch.set_num_threads(1)
SIZES=(6,9,12,15)
BATCHES=2400
CHECKPOINTS=(0,200,400,600,800,1200,1600,2000,2400)

def create(mode,seed):
    torch.manual_seed(seed)
    if mode in ('order','detorder'):return Choose()
    if mode=='flow':return ParallelFlow.uniform(Net())
    assert mode=='fixed'
    return Net()

def stream(seed):
    pool=bank()
    sizes=[n for n in SIZES for _ in range(BATCHES//4)]
    random.Random(801005+seed).shuffle(sizes)
    rng=random.Random(851011+seed)
    choices={n:list(itertools.combinations(range(n),2)) for n in SIZES}
    for j,n in enumerate(sizes,1):
        if n==6:e=pool[[rng.randrange(len(pool)) for _ in range(8)]]
        else:e=torch.tensor([sorted(rng.sample(choices[n],n*4//3)) for _ in range(8)])
        yield j,n,e,3470000+seed*50000+j

def flow_lp(net,mode,a,x,t):
    if mode=='flow':return net(a,x,t)
    raise ValueError(mode)

@torch.no_grad()
def flow_rollout(net,mode,a,e,key):
    groups,n,_=a.shape
    k=n-1
    b=groups*8
    ts=schedule('random',b,k,key)
    gen=torch.Generator().manual_seed(key)
    x=torch.randint(3,(groups,n),generator=gen);x[:,0]=0
    x=x.repeat_interleave(8,0)
    a=a.repeat_interleave(8,0)
    eps=torch.rand(k,b,k,generator=gen)
    rows=[]
    for j in range(k):
        lp=flow_lp(net,mode,a,x,ts[:,j])
        y=draw(lp,eps[j])
        old=lp.gather(2,y.unsqueeze(2)).squeeze(2).sum(1)
        rows.append((x,y,old))
        x=x.clone();x[:,1:]=y
    assert (x[:,0]==0).all() and x.max()<3
    result=check(x,e.repeat_interleave(8,0)).view(groups,8).float()
    return [torch.stack(z,1) for z in zip(*rows)],ts,result

def fit(mode,seed,variant):
    assert variant=='base'
    directory=Path(__file__).parent/'runs'/variant
    directory.mkdir(exist_ok=True,parents=True)
    name=directory/f'{mode}-{seed}'
    net=create(mode,seed).train()
    assert not Path(f'{name}.csv').exists()
    torch.save(net.state_dict(),f'{name}-0.pt')
    bias=[v for k,v in net.named_parameters() if (k.endswith('.bias') and v.ndim==2)]
    other=[v for v in net.parameters() if not any(v is u for u in bias)]
    opt=torch.optim.Adam([dict(params=other,lr=.00065),dict(params=bias,lr=.012)])
    ordered=mode in ('order','detorder')
    isflow=mode=='flow'
    start=time.monotonic()
    with open(f'{name}.csv','x',newline='') as f:
        w=csv.writer(f)
        w.writerow('batch n wins mixed updated max_rescore_error nfe graph_digest elapsed'.split())
        for j,n,e,key in stream(seed):
            a=inputs(e,n)
            if ordered:
                (states,allowed,v,y,old),ts,r,_=choose_rollout(net,'order' if mode=='order' else 'mean',a,e,key)
            elif isflow:
                (states,act,old),ts,r=flow_rollout(net,mode,a,e,key)
            else:
                (states,act,old),ts,r=fixed_rollout(net,'ar',a,e,key)
            b,k,_=states.shape
            assert k==n-1 and b==64 and torch.isfinite(old).all()
            mix=int(((r.sum(1)>0)&(r.sum(1)<8)).sum())
            update=bool(mix or not isflow)
            err=0.
            if update:
                adv=((r-r.mean(1,keepdim=True))/r.std(1,correction=0,keepdim=True).clamp_min(1e-8)).view(-1,1)
                adj=a.repeat_interleave(8*k,0)
                s=states.flatten(0,1);t=ts.flatten()
                for epoch in range(2):
                    if ordered:
                        site,z=net(adj,s,t,allowed.flatten(0,1))
                        ix=torch.arange(b*k)
                        lp=z[ix,v.flatten()].log_softmax(-1)
                        score=(site[ix,v.flatten()]+lp[ix,y.flatten()]).view(b,k)
                    else:
                        if isflow:lp=flow_lp(net,mode,adj,s,t)
                        else:lp=action_logp(net,adj,s,t,'ar',torch.arange(k).repeat(b))
                        score=lp.gather(2,act.flatten(0,1).unsqueeze(2)).squeeze(2).sum(1).view(b,k)
                    if epoch==0:
                        err=float((score.detach()-old).abs().max())
                        assert err<.01, (j,n,err)
                    ratio=(score-old).exp()
                    loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                    if not isflow:loss=loss+.06*(lp.exp()*lp).sum(-1).mean()
                    opt.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
            elapsed=round(time.monotonic()-start,2)
            w.writerow([j,n,int(r.sum()),mix,int(update),err,b*k,hashlib.sha256(e.numpy().tobytes()).hexdigest()[:20],elapsed])
            if j in CHECKPOINTS:
                torch.save(net.state_dict(),f'{name}-{j}.pt')
            if j%20==0 or j==1:f.flush()
            if j%400==0 or j==20:print(mode,seed,j,elapsed,flush=True)
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]),sys.argv[3])
