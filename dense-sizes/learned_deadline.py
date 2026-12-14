"""Add an unrestricted Poisson deadline to the learned-order actor."""
import csv,sys,time
import numpy as np
import torch
from train import bank,inputs,draw,check,RUN
from actors import Choose
from deadline import clock

def select(lp,u):
    cdf=lp.double().exp().cumsum(1)
    return (cdf<=u[:,None]*cdf[:,-1:]).sum(1)

@torch.no_grad()
def rollout(net,adj,e,key):
    b=len(e)*8
    count,t=clock(b,5,key)
    calls=count.clamp_max(5)
    state=torch.full((b,6),3);state[:,0]=0
    u=torch.rand(5,b,generator=torch.Generator().manual_seed(key))
    v=torch.rand(5,b,generator=torch.Generator().manual_seed(500000000+key))
    hist=[]
    for j in range(5):
        q=(calls>j).nonzero().flatten()
        if not len(q):continue
        x=state[q]
        tau=t[q,j]
        sites,colors=net(adj[q//8],x,tau,x==3)
        i=select(sites,v[j,q])
        ar=torch.arange(len(i))
        assert (x[ar,i]==3).all() and (tau<1).all()
        lp=colors[ar,i].log_softmax(-1)
        y=draw(lp,u[j,q])
        hist.append((q,x,tau,i,y,sites[ar,i]+lp[ar,y]))
        state[q,i]=y
    done=(state!=3).all(1)
    assert torch.equal(done,count>=5) and (state[:,0]==0).all()
    reward=(done & check(state,e.repeat_interleave(8,0))).view(-1,8).float()
    path=tuple(torch.cat(z) for z in zip(*hist))
    assert torch.equal(path[0].bincount(minlength=b),calls)
    return path,reward,count,calls,done

def fit(seed):
    stem=RUN/f'deadline-{seed}'
    if (RUN/f'deadline-{seed}-2400.pt').exists():return
    torch.manual_seed(seed)
    net=Choose()
    bias=[v for k,v in net.named_parameters() if k.endswith('.bias') and v.ndim==2]
    other=[v for v in net.parameters() if not any(v is u for u in bias)]
    opt=torch.optim.Adam([dict(params=other,lr=.00065),dict(params=bias,lr=.012)])
    pool=bank()
    draws=np.random.default_rng(409100+seed).integers(len(pool),size=(2400,8))
    start=time.perf_counter()
    with open(f'{stem}.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('batch wins mixed maxerr elapsed rings calls completed'.split())
        for j,ind in enumerate(draws,1):
            e=pool[ind];a=inputs(e,6)
            (q,x,t,i,y,old),r,rings,calls,done=rollout(net,a,e,3470000+seed*50000+j)
            adv=((r-r.mean(1,keepdim=True))/r.std(1,correction=0,keepdim=True).clamp_min(1e-8)).flatten()[q]
            mix=int(((r.sum(1)>0)&(r.sum(1)<8)).sum())
            ix=torch.arange(len(i))
            for epoch in range(2):
                sites,z=net(a[q//8],x,t,x==3)
                lp=z[ix,i].log_softmax(-1)
                score=sites[ix,i]+lp[ix,y]
                if not epoch:
                    err=float((score.detach()-old).abs().max());assert err<.01
                ratio=(score-old).exp()
                terms=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)+.06*(lp.exp()*lp).sum(-1)
                loss=terms.sum()/(64*5)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            w.writerow([j,int(r.sum()),mix,err,round(time.perf_counter()-start,3),int(rings.sum()),int(calls.sum()),int(done.sum())])
            if j%100==0:f.flush()
            if j%1200==0:print('deadline',seed,j,round(time.perf_counter()-start,2),flush=True)
        torch.save(net.state_dict(),f'{stem}-2400.pt')
if __name__=='__main__':fit(int(sys.argv[1]))
