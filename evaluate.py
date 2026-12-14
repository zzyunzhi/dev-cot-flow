"""Feed the two policies identical graphs. Budget units are board evaluations and terminal checks."""
from train import *
def dataset(tag):
    items=data()[tag]
    return [g[0] for g in items],items[0][1],torch.tensor([x[2] for x in items])
@torch.no_grad()
def beam(net,a,e,w=4):
    b,n,_=a.shape;t=n-1
    x=torch.full((b,w,n),3);x[:,:,0]=0
    score=torch.full((b,w),-torch.inf);score[:,0]=0.
    inp=a.repeat_interleave(w,0)
    for j in range(t):
        logits=net(inp,x.view(-1,n),torch.tensor([j/t]),vertex=j+1).view(b,w,3)
        joint=score[:,:,None]+logits.log_softmax(-1)
        score,ix=joint.flatten(1).topk(w,dim=1)
        x=x[torch.arange(b)[:,None],ix//3]
        x[:,:,j+1]=ix%3
    assert torch.isfinite(score).all()
    return x
@torch.no_grad()
def extend(net,a,e,gen,scale,cycles=4):
    b,n,_=a.shape;t=n-1
    x=torch.randint(3,(b,n),generator=gen);x[:,0]=0
    out=[]
    for _ in range(cycles):
        noise=torch.rand(t,b,n-1,generator=gen)
        for j in range(t):
            z=net(a,x,torch.tensor([(5*j//t)/5]))
            y=draw(jump_logp(z[:,1:],x[:,1:],scale/t),noise[j])
            x=torch.cat([x[:,:1],y],1)
        out.append(x)
    return torch.stack(out,1)
def validity(x,e):
    b,w,n=x.shape
    assert (x[:,:,0]==0).all() and x.max()<=2 and x.min()>=0
    return check(x.reshape(b*w,n),e.repeat_interleave(w,0)).view(b,w)
@torch.inference_mode()
def test(seed,mode,step):
    dest=RUN/f'{mode}-{seed}-{step}-eval.csv'
    if dest.exists():return
    net=get(seed,mode,step)
    tests={'six':16,'eight':12}
    if step==2400:tests.update(twelve=12,sparse=8,dense=8,paths=32)
    records=[]
    for tag,draws in tests.items():
        keys,n,edges=dataset(tag)
        t=n-1
        for i in range(0,len(keys),8):
            part=edges[i:i+8];b=len(part);a0=inputs(part,n)
            a=a0.repeat_interleave(draws,0);e=part.repeat_interleave(draws,0)
            rng=469032+seed*3000+i*41+n
            def record(rule,good,num):
                rates=good.view(b,-1)
                for j,row in enumerate(rates):
                    records.append([seed,mode,step,tag,keys[i+j],i+j,rule,num*t,num,len(row),int(row.sum())])
            for scale,variant in ([(1.,'unit'),(t/5,'scaled')] if mode=='flow' else [(1.,'unit')]):
                gen=torch.Generator().manual_seed(rng)
                st,y,lp,r,x=sample(net,mode,a,e,1,gen,scale)
                assert torch.equal(validity(x[:,None],e).float(),r)
                record(variant,r,1)
                if step==2400 and tag in ('sparse','dense','eight'):
                    # Consecutive independent trials count as one budget-four success if any passes.
                    record(variant+'-iid4',r.view(-1,4).any(1),4)
                    if mode=='flow':
                        # No verifier output controls the continuation. Reuse the clock on each pass.
                        aa=a0.repeat_interleave(draws//4,0);ee=part.repeat_interleave(draws//4,0)
                        boards=extend(net,aa,ee,torch.Generator().manual_seed(rng+77182),scale)
                        record(variant+'-continue4',validity(boards,ee).any(1),4)
                    else:
                        # Deterministic beam is evaluated once per graph, without counting duplicates.
                        boards=beam(net,a0,part,4)
                        record('beam4',validity(boards,part).any(1),4)
    with open(dest,'w') as f:
        log=csv.writer(f)
        log.writerow(['seed','mode','step','tag','key','index','rule','boards','verifier','draws','wins']);log.writerows(records)
    print(dest,'done',flush=True)
def wait_all():
    work=list(itertools.product(SEEDS,MODES,MARKS))
    with ProcessPoolExecutor(max_workers=2) as w:
        for _ in range(200):
            ready=[job for job in work if Path(f'{stem(*job[:2])}-{job[2]}.pt').exists()]
            if ready:
                time.sleep(.3)
                list(w.map(submit,ready))
                work=[j for j in work if j not in ready]
            if not work:return
            time.sleep(3)
    raise RuntimeError(work)
def submit(job):test(*job)
if __name__=='__main__':wait_all()
