"""Conditional fixed-count test for the model trained with rate-one site clocks.
Compare visits with replacement to a single random sweep, sharing times, initial
colorings and uniforms. Only the schedule changes. Count frozen contradictions.
"""
from evaluate import *

@torch.inference_mode()
def paired(net,seed,tag):
    keys,n,edges=dataset(tag)
    t=n-1
    out=[]
    for k in range(0,len(edges),4):
        graphs=edges[k:k+4]
        rep=16
        e=graphs.repeat_interleave(rep,0)
        b=len(e)
        ix=torch.arange(b)
        a=inputs(e,n)
        g=torch.Generator().manual_seed(seed*8573+n*3+k)
        initial=torch.randint(3,(b,n),generator=g)
        initial[:,0]=0
        times=torch.rand(b,t,generator=g).sort(1).values
        colors=torch.rand(t,b,generator=g)
        iid=torch.randint(1,n,(b,t),generator=g)
        sweep=torch.stack([torch.randperm(t,generator=g)+1 for _ in range(b)])
        for rule,sites in [('iid',iid),('sweep',sweep)]:
            frozen=torch.ones((b,n),dtype=torch.bool)
            frozen.scatter_(1,sites,False)
            u,v=e.unbind(2)
            bad=(initial.gather(1,u)==initial.gather(1,v)) & frozen.gather(1,u) & frozen.gather(1,v)
            x=initial.clone()
            for j in range(t):
                site=sites[:,j]
                z=net(a,x,times[:,j])[ix,site]
                x[ix,site]=draw(z.log_softmax(-1),colors[j])
            wins=check(x,e)
            assert not (wins&bad.any(1)).any()
            for j in range(len(graphs)):
                block=slice(j*rep,(j+1)*rep)
                out.append([seed,tag,keys[k+j],rule,rep,int(wins[block].sum()),
                            int(frozen[block,1:].sum()),int(bad.any(1)[block].sum())])
    return out

if __name__=='__main__':
    with (RUN/'visits.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('seed tag graph rule trials wins missed blocked'.split())
        for seed in SEEDS:
            net=get(seed,'event')
            for tag in ('six','sparse','dense'):
                w.writerows(paired(net,seed,tag))
            print(seed,flush=True)
