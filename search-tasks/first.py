"""Offline one-step risk on all uf20-91 test formulas, before any value is known.
The bit indexed by v is 1 exactly when integer v encodes a satisfying assignment.
"""
from measure import *
from statistics import mean
def witness_masks(n,examples):
    assert n<=20
    y=1<<n
    full=(1<<y)-1
    one=[full//(1+(1<<(1<<i)))<<(1<<i) for i in range(n)]
    zero=[full^v for v in one]
    signs=[a for i in range(n) for a in (one[i],zero[i])]
    result=[]
    for q,c in enumerate(examples):
        good=full
        for i,j,k in c:good&=signs[i]|signs[j]|signs[k]
        assert good
        # Cross-check some witnesses and the first few full truth tables.
        idx=(good&-good).bit_length()-1
        assert all(any(((idx>>(a//2))&1)!=a%2 for a in cl) for cl in c)
        if n==12:
            check=sum(1<<v for v in range(1<<n) if all(any(((v>>(a//2))&1)!=a%2 for a in cl) for cl in c))
            assert check==good
        result.append([[int((good&zero[i])==0),int((good&one[i])==0)] for i in range(n)])
    return torch.tensor(result,dtype=torch.float32)
@torch.inference_mode()
def analyze(seed,panel,bad):
    net=get('sat','order',seed,STEPS)
    n,examples=panels('sat')[panel]
    idx=list(panels('sat')).index(panel)
    rr=[]
    for lo in range(0,len(examples),64):
        e=examples[lo:lo+64]
        b=len(e)
        x=torch.full((b,n),2)
        seed0=30000000+seed*2000000+idx*50000+lo
        times=torch.rand((b,n),generator=torch.Generator().manual_seed(seed0+300000000)).sort(1).values
        sites,z=net(prepare('sat',n,e),x,times[:,0])
        d=sites.exp()
        loss=bad[lo:lo+b]
        valuation=z.softmax(-1)
        risk=(valuation*loss).sum(2)
        uniform=loss.mean(2)
        for j in range(b):
            rr.append(dict(panel=panel,seed=seed,index=lo+j,uniform_order=float(risk[j].mean()),
                           learned_order=float(d[j]@risk[j]),uniform_order_fair_bit=float(uniform[j].mean()),
                           learned_order_fair_bit=float(d[j]@uniform[j])))
    return rr
if __name__=='__main__':
    for label in ['uf20-91','random-12']:
        n,ex=panels('sat')[label]
        bad=witness_masks(n,ex)
        rows=[]
        for seed in SEEDS:
            while not Path(f'runs/sat-order-{seed}-2400.pt').exists():time.sleep(10)
            z=analyze(seed,label,bad)
            rows.extend(z)
            print(label,seed,*(f'{k} {mean(r[k] for r in z):.2%}' for k in list(z[0])[3:]),flush=True)
        write(f'first-{label}.csv',rows)
