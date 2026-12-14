"""Unconditional Poisson clock with a deadline. No credit for incomplete AR outputs."""
import csv,sys,time,torch,numpy as np
from train import Net,bank,inputs,action_logp,draw,check,RUN

def clock(b,k,seed):
    gen=torch.Generator().manual_seed(seed+100000000)
    count=torch.poisson(torch.full((b,),float(k)),generator=gen).long()
    m=int(count.max())
    # Generate independent ordered uniforms given the count, including all post-completion rings.
    times=torch.rand(b,m,generator=torch.Generator().manual_seed(seed+300000000))
    times.masked_fill_(torch.arange(m)[None,:]>=count[:,None],1.)
    return count,times.sort(1).values

@torch.no_grad()
def rollout(net,mode,a,e,key):
    n=a.size(1);k=n-1;b=len(e)*8
    counts,times=clock(b,k,key)
    calls=counts if mode=='flow' else counts.clamp_max(k)
    g=torch.Generator().manual_seed(key)
    x=torch.randint(3,(len(e),n),generator=g) if mode=='flow' else torch.full((len(e),n),3)
    x[:,0]=0;x=x.repeat_interleave(8,0)
    eps=torch.rand(int(calls.max()),b,k if mode=='flow' else 1,generator=g)
    rows=[]
    for j,u in enumerate(eps):
        ids=(calls>j).nonzero().flatten()
        pre=x[ids]
        t=times[ids,j]
        assert (t<1).all()
        lp=action_logp(net,a[ids//8],pre,t,mode,j,.2)
        y=draw(lp,u[ids])
        old=lp.gather(2,y.unsqueeze(2)).squeeze(2).sum(1)
        rows.append((ids,torch.full_like(ids,j),pre,t,y,old))
        if mode=='flow':x[ids,1:]=y
        else:x[ids,j+1]=y[:,0]
    done=(x!=3).all(1)
    if mode!='flow':assert torch.equal(done,counts>=k)
    r=(done & check(x,e.repeat_interleave(8,0))).float().view(len(e),8)
    path=tuple(torch.cat(z) for z in zip(*rows))
    assert torch.equal(path[0].bincount(minlength=b),calls)
    return path,r,counts,calls,done

def fit(mode,seed):
    name=RUN/f'deadline_{mode}-{seed}'
    if (RUN/f'deadline_{mode}-{seed}-2400.pt').exists():return
    torch.manual_seed(seed)
    net=Net()
    bias=[v for k,v in net.named_parameters() if k.endswith('.bias') and v.ndim==2]
    other=[v for v in net.parameters() if not any(v is u for u in bias)]
    opt=torch.optim.Adam([dict(params=other,lr=.00065),dict(params=bias,lr=.012)])
    pool=bank()
    draws=np.random.default_rng(409100+seed).integers(len(pool),size=(2400,8))
    start=time.perf_counter()
    with open(f'{name}.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('batch wins mixed maxerr elapsed clock_grad_norm rings calls completed'.split())
        for j,ids in enumerate(draws,1):
            e=pool[ids];a=inputs(e,6)
            (ix,step,states,ts,act,old),r,rings,calls,done=rollout(net,mode,a,e,3470000+seed*50000+j)
            adv=((r-r.mean(1,keepdim=True))/r.std(1,correction=0,keepdim=True).clamp_min(1e-8)).flatten()[ix]
            mix=int(((r.sum(1)>0)&(r.sum(1)<8)).sum())
            for epoch in range(2):
                lp=action_logp(net,a[ix//8],states,ts,mode,step,.2)
                score=lp.gather(2,act.unsqueeze(2)).squeeze(2).sum(1)
                if epoch==0:
                    err=float((score.detach()-old).abs().max());assert err<.01
                ratio=(score-old).exp()
                terms=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
                if mode=='entropy':terms=terms+.06*(lp.exp()*lp).sum(-1).mean(-1)
                loss=terms.sum()/(64*5)
                opt.zero_grad(set_to_none=True);loss.backward()
                if not epoch:norm=float(net.clock.weight.grad.norm())
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                if mix or mode=='entropy':opt.step()
            w.writerow([j,int(r.sum()),mix,err,round(time.perf_counter()-start,3),norm,int(rings.sum()),int(calls.sum()),int(done.sum())])
            if j%100==0:f.flush()
            if j%1200==0:print('deadline',seed,mode,j,round(time.perf_counter()-start,2),flush=True)
        torch.save(net.state_dict(),f'{name}-2400.pt')
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]))
