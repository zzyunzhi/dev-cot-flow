"""Exact finite-state CTMC and grid convergence, plus event-driven sampling.
No time discretization inside each of the five learned clock bins."""
from evaluate import *
@torch.inference_mode()
def reference(net,edge):
    x=torch.tensor([(0,)+s for s in itertools.product(range(3),repeat=5)])
    b,n=x.shape
    e=edge.expand(b,-1,-1);a=inputs(e,n)
    valid=check(x,e)
    assert valid.any()
    difference=x[:,None,1:]!=x[None,:,1:]
    def gather(v):
        return v.gather(2,x[:,1:].T.unsqueeze(0).expand(b,-1,-1))
    start=torch.ones(b,dtype=torch.double)/b
    exact=start.clone();multiples=[1,5,25,125,625]
    grid={r:start.clone() for r in multiples}
    for bin in range(5):
        z=net(a,x,torch.tensor([bin/5]))[:,1:].double()
        off=rates(z,x[:,1:])
        Q=gather(off).sum(1)*(difference.sum(-1)==1)
        Q.diagonal().copy_(-Q.sum(1))
        assert Q.sum(1).abs().max()<1e-8
        P=torch.matrix_exp(Q/5)
        assert (P.sum(1)-1).abs().max()<1e-8 and P.min()>-1e-10
        exact=exact@P
        for r in multiples:
            lp=jump_logp(z,x[:,1:],1/(5*r))
            frozen=gather(lp).sum(1).exp()
            assert (frozen.sum(1)-1).abs().max()<1e-10
            grid[r]=grid[r]@torch.linalg.matrix_power(frozen,r)
    return float(exact[valid].sum()),[(r*5,float(p[valid].sum()),float((p-exact).abs().sum()/2)) for r,p in grid.items()]
@torch.inference_mode()
def gillespie(net,e,n,scale,seed):
    gen=torch.Generator().manual_seed(seed)
    b=len(e);a=inputs(e,n);x=torch.randint(3,(b,n),generator=gen);x[:,0]=0
    events=torch.zeros(b,dtype=torch.long)
    # State-dependent, piecewise constant time dependence. Cross a boundary
    # without a jump if the drawn holding time reaches the next bin.
    for k in range(5):
        idx=torch.arange(b)
        elapsed=torch.zeros(b,dtype=torch.float64)
        while len(idx):
            z=net(a[idx],x[idx],torch.tensor([k/5]))[:,1:]
            r=scale*rates(z.double(),x[idx,1:]).flatten(1)
            total=r.sum(1)
            elapsed[idx]+=-torch.log1p(-torch.rand(len(idx),dtype=torch.double,generator=gen))/total
            ok=elapsed[idx] < .2
            idx=idx[ok]
            if len(idx):
                u=torch.rand(len(idx),dtype=torch.double,generator=gen)*total[ok]
                action=(r[ok].cumsum(1)<=u[:,None]).sum(1)
                site=1+action//3;new=action%3
                assert (x[idx,site]!=new).all()
                x[idx,site]=new;events[idx]+=1
    return check(x,e),events
def main():
    rows=[];sims=[]
    _,n,edges=dataset('six')
    for seed in SEEDS:
        net=get(seed,'flow')
        for i in range(len(edges)):
            base,grid=reference(net,edges[i])
            for steps,success,tv in grid:rows.append([seed,i,steps,base,success,tv])
        print('matrix',seed,flush=True)
        for j in range(0,len(edges),8):
            p,events=gillespie(net,edges[j:j+8].repeat_interleave(64,0),6,1.,seed+7193+1000*j)
            for i in range(8):
                sims.append([seed,'six',j+i,64,int(p.reshape(8,64)[i].sum()),int(events.reshape(8,64)[i].sum())])
        print('gillespie',seed,flush=True)
    with open(RUN/'clock.csv','w') as f:
        w=csv.writer(f);w.writerow(['seed','graph','steps','exact','grid','tv']);w.writerows(rows)
    with open(RUN/'events.csv','w') as f:
        w=csv.writer(f);w.writerow(['seed','tag','graph','draws','wins','jumps']);w.writerows(sims)
if __name__=='__main__':main()
