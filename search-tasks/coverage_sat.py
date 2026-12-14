"""Coverage of satisfiable inputs in the unscreened 3-SAT training stream."""
from measure import *
@lru_cache(None)
def masks(n):
    all_bits=(1<<(1<<n))-1
    positive=[(all_bits//(1+(1<<(1<<i))))<<(1<<i) for i in range(n)]
    return all_bits,[x for a in positive for x in (a,all_bits^a)]
def exists(n,clauses):
    good,by_literal=masks(n)
    for a,b,c in clauses:
        good&=(by_literal[a]|by_literal[b]|by_literal[c])
        if not good:return False
    return True
if __name__=='__main__':
    rows=[]
    for s in SEEDS:
        counts=defaultdict(int)
        for j,n,batch,_ in stream('sat',s):
            vals=[exists(n,c) for c in batch]
            if j<=50:assert vals==[satisfiable(n,c) for c in batch]
            counts[n]+=sum(vals)
        for n in SIZES['sat']:
            rows.append(dict(seed=s,n=n,feasible=counts[n],total=STEPS*GROUPS//4))
    write('train-sat.csv',rows)
    for n in [*SIZES['sat'],'all']:
        a=[r for r in rows if n=='all' or r['n']==n]
        hit=sum(z['feasible'] for z in a)
        count=sum(z['total'] for z in a)
        print(n,hit,count,f'{hit/count:.3%}')
