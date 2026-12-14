"""Integrate policy mass on every completable prefix on the held-out dense graphs.
This checks the rollouts and evaluates the exact allocation of 46 network calls.
No oracle information is provided to the trained policies.
"""
from evaluate_value import *

@torch.inference_mode()
def measure(seed):
    actor=get(seed,'entropy')
    models={s:loadq(seed,s,actor) for s in ('six','mixed')}
    keys,n,es=dataset('dense')
    rows=[]
    for i,e in enumerate(es):
        sol=torch.tensor(answers('dense',i))
        a=inputs(e[None],n)
        mass={m:torch.ones(len(sol),dtype=torch.float64) for m in ('actor','six','mixed','six_first','mixed_first','six_last','mixed_last')}
        lost={m:torch.zeros(2,dtype=torch.float64) for m in mass}
        for j in range(1,n):
            _,ix,which=np.unique(sol[:,:j].numpy(),axis=0,return_index=True,return_inverse=True)
            m=len(ix)
            viable=torch.zeros(m,3,dtype=torch.bool)
            viable[which,sol[:,j]]=True
            x=sol[ix].clone()
            x[:,j:]=3
            allowed=torch.ones_like(viable)
            for u,v in e.tolist():
                if v==j and u<j:
                    allowed[torch.arange(m),x[:,u]]=False
            assert not (viable&~allowed).any()
            aa=a.expand(m,n,n)
            z=actor(aa,x,torch.tensor([(j-1)/(n-1)]))[:,j].double()
            logits={'actor':z}
            for mode,net in models.items():
                logits[mode]=z+net(aa,x,torch.full((m,),j))
                logits[mode+'_first']=logits[mode] if j<=7 else z
                logits[mode+'_last']=logits[mode] if j>16 else z
            for mode,h in logits.items():
                p=h.softmax(1)
                reach=mass[mode][ix]
                before=reach.sum()
                branches=reach[:,None]*p
                invalid=branches[~allowed].sum()
                doomed=branches[allowed&~viable].sum()
                left=branches[viable].sum()
                lost[mode]+=torch.stack((invalid,doomed))
                assert abs(1-lost[mode].sum()-left)<1e-9
                mass[mode]=mass[mode]*p[which,sol[:,j]]
                rows.append([seed,keys[i],j,mode,float(before),float(invalid),float(doomed),float(left),
                             float(lost[mode][0]),float(lost[mode][1]),float(1-(1-left)**2),float(1-(1-left)**3),float(1-(1-left)**4)])
        for mode,r in mass.items():
            assert abs(1-lost[mode].sum()-r.sum())<1e-9
    save(f'survival-{seed}.csv',
         'seed graph write mode before invalid doomed survival cumulative_invalid cumulative_doomed two_draws three_draws four_draws',rows)
    print(seed,'checked',flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(measure,SEEDS))
