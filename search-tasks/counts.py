"""Offline comparison of the first 3-SAT decision with an occurrence-count rule.
Select uniformly among maximum absolute sign imbalances. Use the majority sign,
or a fair bit for a tie. All statistics average choices exactly at a fixed time.
"""
from first import *
@torch.inference_mode()
def analyze_counts(seed,examples,bad):
    net=get('sat','order',seed,STEPS)
    n=20
    idx=list(panels('sat')).index('uf20-91')
    rows=[]
    for lo in range(0,len(examples),64):
        e=examples[lo:lo+64]
        b=len(e)
        x=torch.full((b,n),2)
        key=30000000+seed*2000000+idx*50000+lo
        times=torch.rand((b,n),generator=torch.Generator().manual_seed(key+300000000)).sort(1).values
        site,z=net(prepare('sat',n,e),x,times[:,0])
        d=site.exp()
        prob=z.softmax(-1)
        costs=bad[lo:lo+b]
        # Even index encodes a positive occurrence (forbids zero).
        counts=torch.stack([torch.bincount(torch.tensor(c).flatten(),minlength=n*2) for c in e]).view(b,n,2)
        diff=counts[:,:,0]-counts[:,:,1]
        top=(diff.abs()==diff.abs().amax(1,keepdim=True)).float()
        distribution=top/top.sum(1,keepdim=True)
        majority=(torch.sign(diff).float()+1)/2
        predict=torch.stack((1-majority,majority),2)
        def risk(a,v):return ((a[:,:,None]*v)*costs).sum((1,2))
        results=dict(uniform_top_mass=top.mean(1),learned_top_mass=(d*top).sum(1),
            count_rule_risk=risk(distribution,predict),learned_risk=risk(d,prob),
            count_order_model_value=risk(distribution,prob),model_order_majority_value=risk(d,predict),
            uniform_order_majority_value=risk(torch.ones_like(d)/n,predict))
        for i in range(b):
            rows.append(dict(seed=seed,index=lo+i,**{k:float(v[i]) for k,v in results.items()}))
    return rows
if __name__=='__main__':
    n,ex=panels('sat')['uf20-91']
    bad=witness_masks(n,ex)
    out=[]
    for seed in SEEDS:
        while not Path(f'runs/sat-order-{seed}-2400.pt').exists():time.sleep(15)
        data=analyze_counts(seed,ex,bad)
        out+=data
        print(seed,*(f'{k} {mean(r[k] for r in data):.2%}' for k in list(data[0])[2:]),flush=True)
    write('first-counts.csv',out)
