"""Reconstruct every score from raw trial labels without loading any models."""
from collections import defaultdict
from math import comb
from statistics import mean
from pathlib import Path
import csv, itertools
HERE=Path(__file__).resolve().parent
TRAIN=('grpo','ac')
SEEDS=(11,23,47)
POLICIES=('fixed','order','refine','long')
BUDGET=(1,2,4,8)
def save(name,headline,data):
    with (HERE/name).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(headline.split())
        w.writerows(data)

def pass_k(w,k):
    # average any-win indicator over all equally likely k-subsets of the draws
    return 1-comb(len(w)-sum(w),k)/comb(len(w),k)

def analyze():
    series=defaultdict(dict)
    replay=checks=nfe=0
    for file in sorted((HERE/'trials').glob('*-dense-*.csv')):
        with file.open() as f:
            for row in csv.DictReader(f):
                domain=row['domain']
                n,seed,length,rep,off,old=[int(row[k]) for k in ('n','seed','attempt_calls','rep','offset','replayed')]
                policy=row['policy']
                assert row['density']=='dense' and len(row['labels'])==48 and off in ((0,48) if n==24 else (0,))
                multiple,r=divmod(length,n-1)
                assert not r and multiple in BUDGET and (policy=='refine' or multiple==1)
                assert (rep<4 and multiple==1)==bool(old)
                for i,w in enumerate(row['labels']):
                    cell=series[domain,n,row['training'],policy,seed,off+i,multiple]
                    assert w in '01' and rep not in cell
                    cell[rep]=int(w)
                    checks+=1; replay+=old; nfe+=length
    scores=defaultdict(list)
    seeds=[]; pooled=[]; delta=[]
    for domain,n,train in itertools.product(('color','sat'),(24,40),TRAIN):
        size=96 if n==24 else 48
        for seed in SEEDS:
            for pol in POLICIES:
                prev=0
                for k in BUDGET:
                    is_long=pol=='long' and k>1
                    arm='refine' if pol=='long' else pol
                    m=4 if is_long else 16
                    per_graph=[]
                    for g in range(size):
                        cell=series.pop((domain,n,train,arm,seed,g,k if is_long else 1),None) if is_long else series[domain,n,train,arm,seed,g,1]
                        assert cell and set(cell)==set(range(m)), (domain,n,train,arm,seed,k,g)
                        per_graph.append(pass_k(list(cell.values()),1 if is_long else k))
                    score=mean(per_graph)
                    if pol!='long':
                        assert score+1e-12>=prev
                        prev=score
                    checks_k=1 if is_long else k
                    seeds.append([domain,n,train,pol,seed,k,k*(n-1),checks_k,size,m,score])
                    scores[domain,n,train,pol,k].append(score)
            for arm in POLICIES[:3]:
                for g in range(size):del series[domain,n,train,arm,seed,g,1]
        for k in BUDGET:
            assert k!=1 or scores[domain,n,train,'long',k]==scores[domain,n,train,'refine',k]
            for pol in POLICIES:
                s=scores[domain,n,train,pol,k]
                pooled.append([domain,n,train,pol,k,k*(n-1),1 if pol=='long' else k,size,mean(s),min(s),max(s)])
            for left,right in (('order','fixed'),('order','refine'),('order','long'),('refine','long')):
                d=[x-y for x,y in zip(scores[domain,n,train,left,k],scores[domain,n,train,right,k])]
                delta.append([domain,n,train,k,k*(n-1),left,right,mean(d),*d])
    assert not series, len(series)
    assert replay==36*144*4 and checks==(36*16+12*12)*144
    save('by-seed.csv','domain n training strategy seed multiplier calls checks instances trials_per_instance success',seeds)
    save('scores.csv','domain n training strategy multiplier calls checks instances mean min_seed max_seed',pooled)
    save('differences.csv','domain n training multiplier calls left right mean_difference seed11 seed23 seed47',delta)
    print(f'{replay} archived outcomes replayed exactly; {checks-replay} new outcomes; {checks} total terminal checks; {nfe} total board calls.')
    for dom,n,train,k in itertools.product(('color','sat'),(40,24),TRAIN,BUDGET):
        values=' '.join(f'{mean(scores[dom,n,train,p,k]):6.1%}' for p in POLICIES)
        print(f'{dom:5} {n} {train:4} {k*(n-1):3} {values}')
if __name__=='__main__':
    analyze()
