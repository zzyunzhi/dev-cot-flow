"""Verify graph counts and aggregate the three policies."""
from pathlib import Path
from statistics import mean,stdev
from collections import defaultdict
from itertools import product
import csv,json,sys,math
root=Path(__file__).resolve().parent
ARCH=('base',)
MODES=('fixed','order','flow')
SEEDS=(11,23,47)
BUDGETS=(5,10,20,40,80,160,320)
TEST=(12,16,20,24,28,32,36,40)
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,records):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def data(m,a,s,split):
    rr=rows(root/'scores'/split/f'{m}-{a}-{s}.csv')
    assert len(rr)=={'val':27 if m=='flow' else 6,'test':10,'heat':56,'new':4}[split],(m,a,s,split,len(rr))
    for r in rr:
        assert r['mode']==m and r['variant']==a and r['seed']==str(s)
        for k in ['n','edges','graphs','calls','repeats','trials','valid']:r[k]=int(r[k])
        assert r['graphs']*r['repeats']==r['trials']
        counts=list(map(int,r['graph_counts']))
        assert len(counts)==r['graphs'] and sum(counts)==r['valid'] and max(counts)<=r['repeats']
        if r['budget']=='standard':assert r['calls']==r['n']-1 and sum(c>0 for c in counts)==int(r['pass4'])
    return rr
def success(r):return r['valid']/r['trials']
