import random,json,itertools,collections,sys
from pathlib import Path
root=Path(__file__).parent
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
def standard(n):
    fname='fresh.json' if n==24 else 'forty.json' if n==40 else f'panel-{n}.json'
    return json.loads((root/fname).read_text())
def panels(n,kind):
    if kind=='test':return standard(n)
    return json.loads((root/f'{kind}-{n}.json').read_text())
def build(n,kind):
    import networkx as nx
    seed=(845101 if kind=='val' else 1839117)+n
    count=24 if kind=='val' else 48
    rng=random.Random(seed)
    pairs=list(itertools.combinations(range(n),2))
    out={}
    for name,m in [('sparse',(4*n+1)//3),('dense',(55*n+12)//24)]:
        previous=standard(n)[name] if kind=='new' else []
        bank=collections.defaultdict(list)
        def graph(e):
            g=nx.Graph();g.add_nodes_from(range(n));g.add_edges_from(e)
            return tuple(sorted(dict(g.degree).values())),g
        for _,_,e in previous:
            sig,g=graph(e);bank[sig].append(g)
        edges=set()
        rows=[]
        while len(rows)<count:
            e=tuple(sorted(rng.sample(pairs,m)))
            if e in edges or not colorable(n,e):continue
            edges.add(e);sig,g=graph(e)
            assert not any(nx.is_isomorphic(g,other) for other in bank[sig])
            bank[sig].append(g)
            rows.append([len(rows),n,e])
        out[name]=rows
        print(kind,n,name,len(rows),m,flush=True)
    (root/f'{kind}-{n}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    for n in (14,22,34):build(n,'val')
    for n in (24,40):build(n,'new')
