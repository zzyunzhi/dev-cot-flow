from pathlib import Path
import sys
import csv,math
from collections import defaultdict
from statistics import mean
folder=Path(__file__).resolve().parent
if len(sys.argv)!=3: raise SystemExit('Usage: python audit_budget.py COLOR_DIR SAT_DIR')
archives={'color':Path(sys.argv[1]),'sat':Path(sys.argv[2])}
obs=defaultdict(dict)
for raw in (folder/'trials').glob('*-dense-*.csv'):
    name=raw.stem.split('-')
    path=archives[name[0]]/'scores'/('-'.join(name[2:]))/'scores.csv'
    ref={}
    for row in csv.DictReader(path.open()):
        if row.get('suite','original')!='original' or row['density']!='dense': continue
        ref[int(row['n']),int(row['rep']),int(row.get('start',row.get('first_graph')))]=row.get('labels',row.get('results'))
    for e in csv.DictReader(raw.open()):
        n=int(e['n']); off=int(e['offset']); rep=int(e['rep'])
        if int(e['replayed']):assert ref[n,rep,off]==e['labels']
        for i,z in enumerate(e['labels']):
            d=obs[e['domain'],n,e['training'],e['policy'],int(e['seed']),off+i,int(e['attempt_calls'])]
            assert rep not in d
            d[rep]=int(z)
group=defaultdict(list)
for r in csv.DictReader((folder/'by-seed.csv').open()):
    n=int(r['n']); c=int(r['calls']); k=int(r['checks']);p=r['strategy']
    risk=[]
    for j in range(int(r['instances'])):
        values=obs[r['domain'],n,r['training'],p if p!='long' else 'refine',int(r['seed']),j,c//k]
        assert len(values)==int(r['trials_per_instance'])
        failed=len(values)-sum(values.values())
        risk.append(1-math.prod((failed-i)/(len(values)-i) for i in range(k)))
    assert abs(mean(risk)-float(r['success']))<1e-12
    group[r['domain'],n,r['training'],p,c].append(mean(risk))
assert len(group)==128
for r in csv.DictReader((folder/'scores.csv').open()):
    x=group[r['domain'],int(r['n']),r['training'],r['strategy'],int(r['calls'])]
    assert len(x)==3
    assert abs(mean(x)-float(r['mean']))<1e-12
    assert abs(min(x)-float(r['min_seed']))<1e-12
    assert abs(max(x)-float(r['max_seed']))<1e-12
print('Independent check of archived labels, all 384 seed scores, and all 128 aggregate scores passed.')
