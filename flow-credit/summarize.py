"""Recompute the paired analysis and verify the protocol using the standard library."""
import csv, math, statistics, sys
from collections import Counter
from pathlib import Path
from statistics import mean,stdev
ARMS=('group0','group2','critic0','critic2')
SEEDS=(11,23,47)

def read(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def win(rows):
    return mean(int(x['wins'])/64 for x in rows)
def summarize(arm,seed,match,curves):
    prefix=f'{arm}-{seed}'
    hist=read(f'runs/{prefix}.csv')
    assert len(hist)==2400
    assert Counter(int(x['n']) for x in hist)=={6:600,9:600,12:600,15:600}
    assert sum(int(x['nfe']) for x in hist)==1459200
    trace=[(int(x['n']),x['digest']) for x in hist]
    assert match.setdefault(seed,trace)==trace
    for j,x in enumerate(hist,1):
        assert (int(x['batch']),int(x['nfe']))==(j,64*(int(x['n'])-1))
        assert 0<=int(x['wins'])<=64 and 0<=int(x['mixed'])<=8
        assert 0<=float(x['rescore_error'])<.01 and math.isfinite(float(x['advantage_rms']))
        if arm.startswith('critic'):
            assert 0<=float(x['brier'])<=1 and math.isfinite(float(x['vloss']))
        else:assert bool(int(x['updated']))==bool(int(x['mixed']))
    for j in range(100,2401,100):
        block=hist[j-100:j]
        curves.append(dict(arm=arm,seed=seed,end_batch=j,success=win(block),
            updates=sum(int(x['updated']) for x in block),mixed_groups=sum(int(x['mixed']) for x in block)))
    row=dict(arm=arm,seed=seed,first200=win(hist[:200]),last200=win(hist[-200:]),
             active_batches=sum(int(x['updated']) for x in hist),
             max_rescore_error=max(float(x['rescore_error']) for x in hist))
    panels=read(f'scores/{prefix}.csv')
    assert len(panels)==14
    val=[]
    for s in ('validation','original','replication'):
        for n in ((14,22,34) if s=='validation' else (24,40)):
            for d in ('sparse','dense'):
                p,=[p for p in panels if (p['suite'],int(p['n']),p['density'])==(s,n,d)]
                g=24 if s=='validation' else 96 if s=='original' and n==24 else 48
                assert (p['arm'],int(p['seed']),int(p['calls']),int(p['graphs']),int(p['draws']),int(p['trials']))==(arm,seed,n-1,g,4,4*g)
                assert len(p['counts'])==g and max(p['counts'])<='4' and sum(map(int,p['counts']))==int(p['valid'])
                rate=int(p['valid'])/int(p['trials'])
                if s=='validation':val.append(rate)
                else:row[s+'_'+d+str(n)]=rate
    row['validation']=mean(val)
    return row

if __name__=='__main__':
    match={}
    rows=[]
    curves=[]
    output=[]
    for arm in ARMS:
        for seed in SEEDS:
            if '--partial' in sys.argv and not Path(f'scores/{arm}-{seed}.csv').exists():continue
            rows.append(summarize(arm,seed,match,curves))
        subset=[x for x in rows if x['arm']==arm]
        if not subset:continue
        val=[x['validation'] for x in subset]
        avg={k:mean(x[k] for x in subset) for k in subset[0] if k not in ('arm','seed','max_rescore_error')}
        result=dict(arm=arm,validation=avg.pop('validation'),validation_sd=stdev(val) if len(val)>1 else None,**avg)
        output.append(result)
        print(arm,'val',round(result['validation']*100,2),[round(v*100,1) for v in val],
              'test dense',*[round(avg[s+'_dense'+str(n)]*100,2) for s in ('original','replication') for n in (24,40)],
              'last200',[round(x['last200']*100,1) for x in subset])
    if '--partial' in sys.argv:sys.exit(0)
    write('by-seed.csv',rows)
    write('summary.csv',output)
    write('learning.csv',curves)
    diffs=[]
    for left,right in (('group0','group2'),('critic0','critic2'),('group0','critic0'),('group2','critic2')):
        deltas=[]
        for seed in SEEDS:
            a,b=[next(x for x in rows if (x['arm'],x['seed'])==(k,seed)) for k in (left,right)]
            deltas.append(b['validation']-a['validation'])
        diffs.append(dict(before=left,after=right,mean_delta=mean(deltas),positive_seeds=sum(x>0 for x in deltas),
                         **{'delta_'+str(s):d for s,d in zip(SEEDS,deltas)}))
    write('paired.csv',diffs)
    print('Persistence passes the common-default rule:',all(x['mean_delta']>0 and x['positive_seeds']>=2 for x in diffs[:2]))
    print('Max log probability error',max(x['max_rescore_error'] for x in rows))
