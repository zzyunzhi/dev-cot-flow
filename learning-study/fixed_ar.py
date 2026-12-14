"""Fixed-count AR. Use entropy for entropy arms, at the same coefficient as the archived baseline."""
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
    # During training there are 8 instances, 8 proposals each, K=5.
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
        lp=action_logp(net,a,x,clock[:,j],mode,j,.2)
        y=draw(lp,eps[j])
        old=lp.gather(2,y.unsqueeze(2)).squeeze(2).sum(1)
        rows.append((x,y,old))
        x=x.clone()
        if mode=='flow':x[:,1:]=y
        else:x[:,j+1]=y[:,0]
    assert (x[:,0]==0).all() and x.max()<3
    result=check(x,edges.repeat_interleave(8,0)).view(groups,8).float()
    return [torch.stack(z,1) for z in zip(*rows)],clock,result

def fit(mode,seed,timing='random'):
    assert mode in ('ar','entropy')
    assert timing in ('random','mean')
    prefix='bridge' if timing=='random' else 'mean'
    name=RUN/f'{prefix}_{mode}-{seed}'
    if (RUN/f'{prefix}_{mode}-{seed}-4800.pt').exists():
        return
    torch.manual_seed(seed)
    net=Net()
    bias=[v for k,v in net.named_parameters() if k.endswith('.bias') and v.ndim==2]
    other=[v for v in net.parameters() if not any(v is u for u in bias)]
    opt=torch.optim.Adam([dict(params=other,lr=.00065),dict(params=bias,lr=.012)])
    pool=bank()
    draws=np.random.default_rng(409100+seed).integers(len(pool),size=(2400 if mode=='mean' else 4800,8))
    torch.save(net.state_dict(),f'{name}-0.pt')
    start=time.perf_counter()
    with open(f'{name}.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['batch','wins','mixed','maxerr','elapsed','clock_grad_norm'])
        for j,ids in enumerate(draws,1):
            e=pool[ids];a=inputs(e,6)
            (states,act,old),clock,r=rollout(net,mode,a,e,3470000+seed*50000+j,timing)
            adv=((r-r.mean(1,keepdim=True))/r.std(1,correction=0,keepdim=True).clamp_min(1e-8)).view(-1,1)
            mix=int(((r.sum(1)>0)&(r.sum(1)<8)).sum())
            b,k,n=states.shape
            for epoch in range(2):
                lp=action_logp(net,a.repeat_interleave(8*k,0),states.flatten(0,1),clock.flatten(),
                               mode,torch.arange(k).repeat(b),.2)
                score=lp.gather(2,act.flatten(0,1).unsqueeze(2)).squeeze(2).sum(1).view(b,k)
                if not epoch:
                    err=float((score.detach()-old).abs().max());assert err<.01
                ratio=(score-old).exp()
                loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                if mode=='entropy': loss=loss+.06*(lp.exp()*lp).sum(-1).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                if not epoch:norm=float(net.clock.weight.grad.norm())
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                if mix or mode=='entropy':opt.step()
            w.writerow([j,int(r.sum()),mix,err,round(time.perf_counter()-start,3),norm])
            if j in [100,200,400,600,900,1200,1600,2000,2400,3000,3600,4200,4800]:
                part=f'{name}-{j}.pt'
                torch.save(net.state_dict(),part+'.tmp')
                import os
                os.replace(part+'.tmp',part)
            if j%100==0:f.flush()
            if j%600==0:print(seed,mode,j,round(time.perf_counter()-start,2),flush=True)


if __name__=='__main__':
    fit(sys.argv[1],int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'random')
