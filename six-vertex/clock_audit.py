"""Exact paired checks. Same actor logits, same five times, different transition kernels."""
from evaluate import *

def serial(p,site):
    """Each vertex gets one visit per bin, random order, recompute after each visit.
    site[i, x, y] is the stochastic transition for a single visit to i.
    Average all 5! orders by conditioning on the last update in each subset.
    """
    dp={0:p}
    for mask in range(1,32):
        dp[mask]=sum((dp[mask^(1<<i)] @ site[i])
                     for i in range(5) if mask & (1<<i))/mask.bit_count()
    return dp[31]

@torch.inference_mode()
def audit(net,e):
    x=torch.tensor([(0,)+v for v in itertools.product(range(3),repeat=5)])
    ef=e.expand(243,-1,-1)
    valid=check(x,ef)
    assert valid.any()
    # Independently construct every off-diagonal neighbor from base-3 indices.
    src=torch.arange(243)
    old=x[:,1:]
    dest=src[:,None,None]+(torch.arange(3)-old[:,:,None])*torch.tensor([81,27,9,3,1])[None,:,None]
    assert torch.all(x[dest,torch.arange(1,6)[None,:,None]]==torch.arange(3))
    initial=torch.ones(243,dtype=torch.float64)/243
    grid=initial.clone()
    chain=initial.clone()
    sweep=initial.clone()
    A=inputs(ef,6)
    rows=[]
    kernels=[]
    for k in range(5):
        z=net(A,x,torch.tensor([k/5]))[:,1:].double()
        rate=rates(z,old)
        Q=torch.zeros((243,243),dtype=torch.float64)
        Q.scatter_add_(1,dest.flatten(1),rate.flatten(1))
        Q.diagonal().copy_(-Q.sum(1))
        assert Q.sum(1).abs().max()<1e-9
        C=torch.matrix_exp(Q/5)
        logp=jump_logp(z,old,1/5)
        P=logp.exp()
        K=P[:,torch.arange(5)[:,None],old.T].prod(1)
        assert torch.allclose(K.sum(1),torch.ones(243,dtype=torch.float64))
        assert torch.allclose(C.sum(1),torch.ones(243,dtype=torch.float64))
        H=torch.zeros(5,243,243,dtype=torch.float64)
        H.scatter_(2,dest.transpose(0,1),P.transpose(0,1))
        p0=(-rate.sum((1,2))/5).exp()
        p1=(torch.expm1(rate.sum(2)/5)*p0[:,None]).sum(1)
        from_grid=grid@C
        from_chain=chain@K
        mass_multiple=grid@(1-p0-p1)
        lock_prob=grid[valid]@C[valid][:,valid].sum(1)/grid[valid].sum()
        kept=grid[valid]@K[valid][:,valid].sum(1)/grid[valid].sum()
        # Conditional on entering this bin in a valid state, averaged within a graph.
        pv=grid*valid/grid[valid].sum()
        sw=x.clone()
        sw[x==1]=2
        sw[x==2]=1
        ix=(sw[:,1:]*torch.tensor([81,27,9,3,1])).sum(1)
        same=pv@K.diagonal()
        swap=pv@K[src,ix]
        change=(x[:,None,:]!=x[None,:,:])
        multi=pv@(K*((change.sum(2)>=2)&valid[None,:])).sum(1)
        # Count a simultaneous reversal across an edge with both endpoints changed.
        swapped=torch.zeros(243,243,dtype=torch.bool)
        for u,v in e.tolist():
            swapped |= (x[:,u,None]==x[None,:,v]) & (x[:,v,None]==x[None,:,u]) & change[:,:,u] & change[:,:,v]
        cross=pv@(K*(swapped & valid[None,:])).sum(1)
        grid=grid@K
        chain=chain@C
        sweep=serial(sweep,H)
        assert abs(sweep.sum().item()-1)<1e-9
        kernels.append((K,C))
        rows.append([k+1,grid[valid].sum(),chain[valid].sum(),sweep[valid].sum(),
                     from_grid[valid].sum(),from_chain[valid].sum(),mass_multiple,kept,lock_prob,same,swap,multi,cross])
    for j,r in enumerate(rows):
        p=initial
        for i,(K,C) in enumerate(kernels):
            p=p@(C if i==j else K)
        r.append(p[valid].sum())
    return [[r[0],*map(float,r[1:])] for r in rows]

if __name__=='__main__':
    keys,n,es=dataset('six')
    with (RUN/'clock-audit.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('seed index graph bin parallel ctmc sweep parallel_then_ctmc ctmc_then_parallel two_or_more parallel_retains ctmc_retains same swap multi edge_swap change_only_bin'.split())
        for seed in SEEDS:
            m=get(seed,'flow')
            for i,e in enumerate(es):
                for r in audit(m,e):
                    w.writerow([seed,i,keys[i],*r])
            f.flush()
            print(seed,flush=True)
