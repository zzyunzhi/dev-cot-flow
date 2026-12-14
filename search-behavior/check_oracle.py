"""Run standalone oracle, permutation, and scoring checks."""
import csv,io,json,random,itertools
from pathlib import Path
import torch
from score import *
def oracle_check():
    gen=random.Random(845)
    count=0
    for n in range(3,8):
        for _ in range(8):
            edges=gen.sample(list(itertools.combinations(range(n),2)),min(2*n-4,n*(n-1)//2))
            valid=[(0,)+a for a in itertools.product(range(3),repeat=n-1) if all(((0,)+a)[i]!=((0,)+a)[j] for i,j in edges)]
            judge=Feasible(n,edges)
            for _ in range(60):
                xs=[0]+gen.choices([0,1,2,3,3,3],k=n-1)
                assert judge(xs)==any(all(c==3 or c==row[i] for i,c in enumerate(xs)) for row in valid)
                count+=1
    print('Oracle agreed with exact enumeration on',count,'partial boards.')
    for n in (12,24,40):
        for setting in strip(n).values():
            for _,_,edges in setting:
                assert len(edges)==2*n-3
                assert Feasible(n,edges)([0]+[3]*(n-1))
    print('All strip graphs are colorable.')
def probe_check():
    for n in (24,40):
        e=torch.tensor([g[2] for g in json.loads(Path('fresh.json' if n==24 else 'forty.json').read_text())['dense'][:8]])
        for arm in ('order-ac','fixed-ac','group2'):
            net=flow_actor(11,2) if mode(arm)=='flow' else ar_actor(arm,11)
            buffers={k:io.StringIO() for k in HEADERS}
            rows={k:csv.writer(v) for k,v in buffers.items()}
            diagnostic(net,mode(arm),e,n,4281,0,0,rows)
            print(n,arm,{k:len(b.getvalue().splitlines()) for k,b in buffers.items() if b.getvalue()})
if __name__=='__main__':
    oracle_check()
    probe_check()
