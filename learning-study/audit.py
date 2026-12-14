"""Verify all nine retrained 2,400-batch checkpoints and graph disjointness."""
import torch, csv, json
from pathlib import Path
import networkx as nx
from collections import defaultdict
from train import bank,SEEDS
from fresh import colorable
import numpy as np
from summarize import read,write
if __name__=='__main__':
    checkpoint=[]
    for p in sorted(Path('reference').glob('*.pt')):
        actual=torch.load(Path('runs')/p.name,map_location='cpu',weights_only=True)
        expected=torch.load(p,map_location='cpu',weights_only=True)
        assert actual.keys()==expected.keys()
        delta=max(float((v-expected[k]).abs().max()) for k,v in actual.items())
        assert delta==0
        checkpoint.append(dict(checkpoint=p.name,tensors=len(actual),max_difference=delta))
    assert len(checkpoint)==9
    write('replay.csv',checkpoint)
    solvable=np.array([colorable(6,e) for e in bank().tolist()])
    assert len(solvable)==6309 and sum(solvable)==5769
    graphs=defaultdict(list)
    for p,n in [('fresh.json',24),('forty.json',40)]:
        for label,items in json.loads(Path(p).read_text()).items():
            assert len(items)==(96 if n==24 else 48)
            for q,N,edges in items:
                assert N==n and len(edges)=={(24,'sparse'):32,(24,'dense'):55,(40,'sparse'):53,(40,'dense'):92}[n,label]
                assert colorable(n,edges)
                g=nx.Graph();g.add_nodes_from(range(n));g.add_edges_from(edges)
                key=tuple(sorted(d for i,d in g.degree()))
                assert not any(nx.is_isomorphic(g,h) for h in graphs[key])
                graphs[key].append(g)
    print('Verified',sum(map(len,graphs.values())),'colorable graphs and',len(checkpoint),'exact checkpoint matches.')
    records=[]
    for seed in SEEDS:
        npicks=np.random.default_rng(409100+seed).integers(len(solvable),size=(4800,8))
        for m in ['bridge_entropy','order','bridge_flow','mean','deadline','scratch']:
            r=read(f'runs/{m}-{seed}.csv')
            assert len(r)==(4800 if m in ['bridge_entropy','order','bridge_flow'] else 2400)
            calls=0
            for i,row in enumerate(r):
                assert int(row['wins'])<=8*sum(solvable[npicks[i]])
                calls+=int(row.get('calls',640 if m=='scratch' else 320))
                if i+1 in [1200,2400,4800]:
                    records.append(dict(policy=m,seed=seed,batches=i+1,calls=calls,solvable_graph_draws=solvable[npicks[:i+1]].sum(),graph_draws=8*(i+1),max_rescore_error=max(float(x['maxerr']) for x in r[:i+1])))
    write('training-checks.csv',records)
