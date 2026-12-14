"""Dense transfer panels with the same colorability filter as the 24- and 40-vertex tests."""
from pathlib import Path
import json,random,itertools,sys
sizes=(12,16,20,28,32,36)
def build():
    import networkx as nx
    from fresh import colorable
    for n in sizes:
        rng=random.Random(7201900+n)
        m=(55*n+12)//24
        pairs=list(itertools.combinations(range(n),2))
        out=[];seen=set();tried=0;classes={}
        while len(out)<48:
            edges=tuple(sorted(rng.sample(pairs,m))); tried+=1
            if edges in seen or not colorable(n,edges):continue
            seen.add(edges)
            g=nx.Graph();g.add_nodes_from(range(n));g.add_edges_from(edges)
            key=tuple(sorted(d for _,d in g.degree))
            group=classes.setdefault(key,[])
            assert not any(nx.is_isomorphic(g,other) for other in group)
            group.append(g)
            out.append([len(out),n,edges])
        Path(f'panel-{n}.json').write_text(json.dumps({'dense':out},separators=(',',':')))
        print(n,m,len(out),tried,flush=True)
def evaluate(s):
    from evaluate import models,test,model
    for clock in ('bridge','mean','deadline'):
        for m in ('order','flow','fixed'):
            models[m]=({'mean':'mean','deadline':'deadline','bridge':'order'}[clock] if m=='order'
                       else clock+('_entropy' if m=='fixed' else '_flow'))
            net=model(m,s,2400)
            for n in sizes:
                test(net,m,s,2400,clock,n)
                print('done',s,clock,m,n,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    else:evaluate(int(sys.argv[1]))
