"""Summarize final, paired seed-level scores and audit all matched inputs."""
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
import sys
from ratio_fit import ARMS, SEEDS, OUT

def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def write(p,rows):
    with Path(p).open('w',newline='') as f:
        out=csv.DictWriter(f,list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def fingerprint(row):
    return row['batch'],row['n'],row['digest']

def audit(seed,arm,ref):
    base=OUT/f'{arm}-{seed}'
    log=read(base.with_suffix('.csv'))
    assert len(log)==2400 and list(map(fingerprint,log))==list(map(fingerprint,ref))
    assert [int(q['batch']) for q in log]==list(range(1,2401))
    assert Counter(int(q['n']) for q in log)=={6:600,9:600,12:600,15:600}
    assert max(float(q['rescore_error']) for q in log)<.01
    for q in log:
        assert int(q['actions'])==int(q['mixed'])*8*(int(q['n'])-1)
        assert 0<=int(q['flat'])<=int(q['outside'])<=int(q['joint_outside'])<=int(q['actions'])
        if arm=='joint':assert q['outside']==q['joint_outside']
    total=lambda col:sum(int(q[col]) for q in log)
    n=total('actions')
    rows=read(base.with_suffix('.scores.csv'))
    panels=defaultdict(list)
    keys=set()
    for row in rows:
        size,d,rep,lo=int(row['n']),row['density'],int(row['rep']),int(row['first_graph'])
        assert int(row['calls'])==size-1 and 0<=rep<4 and d in ('dense','sparse')
        key=(row['suite'],size,d,rep,lo)
        assert key not in keys
        keys.add(key)
        x=list(map(int,row['results']))
        assert len(x)==int(row['graphs']) and sum(x)==int(row['wins']) and set(x)<={0,1}
        panels[key[:3]].extend(x)
    rates={}
    for suite,sizes in [('original',(24,40)),('replication',(24,40)),('validation',(14,22,34))]:
        for size in sizes:
            for d in ('dense','sparse'):
                values=panels[suite,size,d]
                count=24 if suite=='validation' else (96 if suite=='original' and size==24 else 48)
                assert len(values)==4*count
                rates[suite+str(size)+d]=mean(values)
    assert len(rows)==64
    scores=dict(seed=seed,arm=arm)
    for d in ('dense','sparse'):
        for size in (40,24):
            scores[d+str(size)]=mean(rates[s+str(size)+d] for s in ('original','replication'))
    scores['validation']=mean(v for k,v in rates.items() if k.startswith('validation'))
    scores.update(flat=total('flat')/n,outside=total('outside')/n,joint_outside=total('joint_outside')/n,
                  mixed_groups=total('mixed'),updates=sum(int(r['mixed'])>0 for r in log),
                  initial800=sum(int(r['wins']) for r in log[:800])/(64*800),
                  last200=sum(int(r['wins']) for r in log[-200:])/(64*200))
    scores.update(rates)
    if arm=='joint' and seed in (11,23,47):
        archive=read(Path(f'runs/group2-{seed}.csv'))
        assert list(map(fingerprint,archive))==list(map(fingerprint,log))
        a=read(Path(f'scores/group2-{seed}/scores.csv'))
        a=[r for r in a if r['suite'] in ('original','replication','validation')]
        print('Archive check',seed,'mismatched batches',sum(x['wins']!=y['wins'] for x,y in zip(log,archive)),
              'mismatched panel rows',sum(x!=y for x,y in zip(rows,a)))
        assert len(a)==len(rows)
    return scores

def main():
    partial='--ready' in sys.argv
    result=[]
    for seed in SEEDS:
        if partial and not all((OUT/f'{a}-{seed}.scores.csv').exists() for a in ARMS):continue
        ref=read(OUT/f'joint-{seed}.csv')
        for arm in ARMS:
            scores=audit(seed,arm,ref)
            result.append(scores)
            print(seed,arm,*(f'{k}={scores[k]*100:.2f}%' for k in
                             ['dense40','dense24','validation','flat','joint_outside']))
    if partial:return
    write('by-seed.csv',result)
    pairs=[]
    diffs=[]
    for field in ['dense40','dense24','sparse40','sparse24','validation','flat','outside',
                  'joint_outside','initial800','last200']:
        vals={arm:[100*r[field] for r in result if r['arm']==arm] for arm in ARMS}
        assert len(SEEDS)==6 and all(len(v)==len(SEEDS) for v in vals.values())
        for arm,baseline in [('root','joint'),('scaled','joint'),('scaled','root')]:
            d=[a-b for a,b in zip(vals[arm],vals[baseline])]
            half=2.570581835636305*stdev(d)/math.sqrt(6)
            pairs.append(dict(measure=field,comparison=arm+' minus '+baseline,
                              baseline_pct=mean(vals[baseline]),alternative_pct=mean(vals[arm]),
                              delta_pp=mean(d),low_pp=mean(d)-half,high_pp=mean(d)+half,
                              improved=sum(v>0 for v in d),ties=sum(v==0 for v in d)))
            diffs.extend(dict(measure=field,seed=s,comparison=arm+' minus '+baseline,
                              delta_pp=v) for s,v in zip(SEEDS,d))
        print(field,*[f'{a} {mean(v):.3f}%' for a,v in vals.items()])
    write('paired.csv',pairs)
    write('differences.csv',diffs)
    print('All checks passed, 18 fits, 6 paired seeds, 2400 batches per fit.')
if __name__=='__main__':main()
