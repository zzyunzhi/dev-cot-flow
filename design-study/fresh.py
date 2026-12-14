"""Evaluation only. Rejection sample uniformly from labeled colorable G(24,M)."""
import random,itertools,json
from train import data
from pathlib import Path

def colorable(n,edges):
    nb=[set() for _ in range(n)]
    for i,j in edges:nb[i].add(j);nb[j].add(i)
    x=[-1]*n;x[0]=0
    def dfs(left):
        if not left:return True
        i=max(left,key=lambda v:(len({x[u] for u in nb[v] if x[u]>=0}),len(nb[v]),-v))
        used={x[u] for u in nb[i]}
        for c in range(3):
            if c in used:continue
            x[i]=c
            if dfs(left-{i}):return True
            x[i]=-1
        return False
    return dfs(set(range(1,n)))

if __name__=='__main__':
    excluded={tuple(map(tuple,e)) for cases in data().values() for _,n,e in cases if n==24}
    rng=random.Random(67181267)
    pairs=list(itertools.combinations(range(24),2))
    test={}
    for tag,count in [('sparse',32),('dense',55)]:
        out=[];tried=0
        while len(out)<96:
            edges=tuple(sorted(rng.sample(pairs,count)));tried+=1
            if edges in excluded or not colorable(24,edges):continue
            excluded.add(edges)
            out.append([len(out),24,edges])
        print(tag,len(out),tried)
        test[tag]=out
    Path('fresh.json').write_text(json.dumps(test,separators=(',',':')))
