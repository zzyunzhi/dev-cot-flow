"""A separately trained, continuous-time controlled chain on [0,1].
Each editable site has a fixed rate-one proposal clock. A proposal resamples the
site from the network's categorical, including its current color. Self-proposals
are part of the sampled trajectory. Clock and site distributions are parameter-free."""
from evaluate import *
@torch.no_grad()
def events(net,a,e,k,gen,start=None,fixed=False):
    b,n,_=a.shape
    initial=torch.randint(3,(b,n),generator=gen) if start is None else start
    x=initial.repeat_interleave(k,0);x[:,0]=0
    # Superposition of n-1 independent rate-one Poisson processes.
    count=torch.poisson(torch.full((b*k,),float(n-1)),generator=gen).long()
    if fixed:count.fill_(n-1)
    count_max=int(count.max());idx=torch.arange(b*k)
    tau=torch.rand((b*k,count_max),generator=gen)
    tau[torch.arange(count_max)[None,:]>=count[:,None]]=2.
    tau=tau.sort(1).values
    sites=torch.randint(1,n,(count_max,b*k),generator=gen)
    u=torch.rand(count_max,b*k,generator=gen)
    rows=[]
    for j in range(count_max):
        part=idx[count>j];t=tau[part,j];site=sites[j,part]
        old=x[part]
        z=net(a[part//k],old,t)[torch.arange(len(part)),site]
        lp=z.log_softmax(-1)
        y=draw(lp,u[j,part])
        rows.append((old,part,t,site,y,lp.gather(1,y[:,None]).squeeze(1)))
        x[part,site]=y
    r=check(x,e.repeat_interleave(k,0)).view(b,k).float()
    return tuple(torch.cat(z) for z in zip(*rows)),r,x,count
def event_train(seed):
    mode='event'
    path=stem(seed,mode)
    if Path(f'{path}-2400.pt').exists():return
    torch.manual_seed(seed);net=Net()
    bias=[v for k,v in net.named_parameters() if k.endswith('.bias') and v.ndim==2]
    other=[v for v in net.parameters() if not any(v is u for u in bias)]
    opt=torch.optim.Adam([dict(params=other,lr=.00065),dict(params=bias,lr=.012)])
    pool=bank();draws=np.random.default_rng(409100+seed).integers(len(pool),size=(2400,8))
    start=time.perf_counter()
    with open(f'{path}.csv','w') as f:
        w=csv.writer(f);w.writerow(['batch','wins','mixed','proposals','maxerr','elapsed'])
        for j,ix in enumerate(draws,1):
            e=pool[ix];a=inputs(e,6)
            trajectory,r,x,c=events(net,a,e,8,torch.Generator().manual_seed(3470000+seed*50000+j))
            s,trial,t,site,y,old=trajectory
            assert len(s)==int(c.sum())
            if len(s)==0:continue
            adv=((r-r.mean(1,keepdim=True))/r.std(1,correction=0,keepdim=True).clamp_min(1e-8)).flatten()[trial]
            mixed=int(((r.sum(1)>0)&(r.sum(1)<8)).sum())
            for epoch in range(2):
                lp=net(a[trial//8],s,t)[torch.arange(len(t)),site].log_softmax(-1).gather(1,y[:,None]).squeeze(1)
                if not epoch:
                    error=float((lp.detach()-old).abs().max());assert error<.01,error
                ratio=(lp-old).exp()
                loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).sum()/(64*5)
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                if mixed:opt.step()
            w.writerow([j,int(r.sum()),mixed,len(t),error,round(time.perf_counter()-start,3)])
            if j%50==0:f.flush()
            if j in MARKS:
                torch.save(net.state_dict(),f'{path}-{j}.pt')
                print(seed,j,round(time.perf_counter()-start,1),flush=True)
    event_test(seed)
@torch.inference_mode()
def event_test(seed):
    net=get(seed,'event')
    results=[]
    for tag,draws in [('six',16),('eight',12),('twelve',12),('sparse',8),('dense',8),('paths',32)]:
        keys,n,edges=dataset(tag)
        for i in range(0,len(keys),8):
            part=edges[i:i+8];b=len(part);a=inputs(part,n)
            # The second test reuses the final state of each preceding unit interval.
            rng=469032+seed*3000+i*41+n
            for cycles,rep in [(1,draws),(4,draws//4)]:
                if cycles==4 and tag not in ('sparse','dense','eight'):continue
                gen=torch.Generator().manual_seed(rng+(77182 if cycles==4 else 0))
                boards=None;rr=[];calls=[]
                for j in range(cycles):
                    tr,r,boards,c=events(net,a.repeat_interleave(rep,0),part.repeat_interleave(rep,0),1,gen,boards)
                    rr.append(r.reshape(b,rep));calls.append(c.reshape(b,rep))
                hits=torch.stack(rr).any(0);cost=torch.stack(calls).sum(0)
                for h in range(b):
                    results.append([seed,tag,keys[i+h],cycles,rep,int(hits[h].sum()),int(cost[h].sum())])
    with open(RUN/f'event-test-{seed}.csv','w') as f:
        w=csv.writer(f);w.writerow(['seed','tag','key','cycles','draws','wins','calls']);w.writerows(results)
if __name__=='__main__':
    RUN.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as w:list(w.map(event_train,SEEDS))
