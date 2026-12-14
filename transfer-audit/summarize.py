"""Check all runs and aggregate curves, clock cells, extensions and frozen-policy comparisons."""
from pathlib import Path
from collections import defaultdict
import numpy as np, csv, json
SEEDS=[11,23,47]
MARKS=[0,100,200,400,600,900,1200,1600,2000,2400,3000,3600,4200,4800]
MAIN=['fixed','order','flow']
LOG={'fixed':'bridge_entropy','order':'order','flow':'bridge_flow'}
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
def write(p,records):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def avg(x):
    return float(np.mean(x))
def measures(rows):
    n=len(rows)*16
    res={'trials':n}
    for name,k,scale in [('pass1','wins',1),('pass2','pass2',2),('pass4','pass4',4),('pass8','pass8',8),('completion','complete',1),('calls','calls',1)]:
        res[name]=sum(int(r[k]) for r in rows)*scale/n
    return res
def read_experiments():
    data=defaultdict(dict)
    for p in sorted(Path('runs').glob('eval-*.csv')):
        rows=read(p)
        for r in rows:
            key=(r['policy'],int(r['batch']),r['clock'],int(r['n']),r['panel'])
            pair=int(r['seed']),int(r['graph'])
            assert pair not in data[key] and int(r['trials'])==16
            if r['clock']!='deadline':
                assert int(r['calls'])==16*(int(r['n'])-1)*(2 if r['policy'].startswith('scratch') else 1)
                assert int(r['complete'])==16
            data[key][pair]=r
    return data
def ref_clock():
    base=defaultdict(dict)
    for p in sorted(Path('reference').glob('test-*.csv')):
        for r in read(p):
            key=('fixed' if r['mode']=='entropy' else 'flow',r['train'],r['test'],r['tag'])
            base[key][int(r['seed']),int(r['graph'])]=r
    return base

def summary():
    data=read_experiments()
    base=ref_clock()
    panels=['sparse','dense']
    out=[]
    for (m,j,t,n,g),rows in data.items():
        assert sorted(rows)==[(s,i) for s in SEEDS for i in range(96 if n==24 else 48)],(m,j,t,n,g,len(rows))
        for seed in ['all',*SEEDS]:
            rec=[v for k,v in sorted(rows.items()) if seed=='all' or k[0]==seed]
            out.append(dict(policy=m,batch=j,clock=t,n=n,panel=g,seed=seed,**measures(rec)))
    for m in MAIN:
        for g in panels:
            for j in MARKS:assert len(data[m,j,'bridge',24,g])==288
            assert len(data[m,2400,'bridge',40,g])==144
            if m!='order':
                for q,r in data[m,2400,'bridge',24,g].items():
                    assert all(r[k]==base[m,'bridge','bridge',g][q][k] for k in ('wins','pass2','pass4','pass8'))
    for s in SEEDS:
        for r in read(f'reference/perf-order-{s}.csv'):
            if r['rule']!='learned':continue
            q=data['order',2400,'bridge',24,r['panel']][s,int(r['graph'])]
            assert q['wins']==r['wins'] and q['pass4']==r['pass4']
    for g in panels:
        for j in (1200,2400):
            for m in ('scratch','scratch_hidden'):assert len(data[m,j,'bridge',24,g])==288
    write('evaluation.csv',out)
    by=defaultdict(list)
    for m,stem in LOG.items():
        for s in SEEDS:
            rows=read(f'runs/{stem}-{s}.csv')
            assert len(rows)==4800
            for end in range(100,4801,100):
                chunk=rows[end-100:end]
                for a in [s,'all']:by[m,end,a]+=chunk
    stats=[]
    for (m,j,s),records in by.items():
        x=avg([int(r['wins'])/64 for r in records])
        y=avg([int(r['mixed'])/8 for r in records])
        stats.append(dict(policy=m,through=j,seed=s,success=x,mixed=y))
    write('training.csv',stats)
    for g in panels:
        for tr,m,te in [('mean','det','mean'),('deadline','pois','deadline'),('bridge','order','bridge'),('bridge','order','mean'),('deadline','pois','bridge'),('mean','det','bridge')]:
            base['order',tr,te,g]=data[m,2400,te,24,g]
    clock=[]
    for (m,tr,te,g),rows in sorted(base.items()):
        assert len(rows)==288,(m,tr,te,g,len(rows))
        for seed in ['all',*SEEDS]:
            rec=[r for k,r in sorted(rows.items()) if seed=='all' or k[0]==seed]
            clock.append(dict(policy=m,train=tr,test=te,panel=g,seed=seed,**measures(rec)))
    write('clock-matrix.csv',clock)
    comparisons=[]
    def diff(name,m,g,x,y):
        assert sorted(x)==sorted(y)
        for metric,den in [('pass4',4),('wins',16)]:
            v=np.array([(int(x[k][metric])-int(y[k][metric]))/den for k in sorted(x)]).reshape(3,-1)
            z=v.mean(0);rng=np.random.default_rng(501139)
            lo,hi=np.quantile(z[rng.integers(len(z),size=(10000,len(z)))].mean(1),[.025,.975])
            comparisons.append(dict(contrast=name,policy=m,panel=g,metric='pass1' if metric=='wins' else metric,diff=z.mean(),lo=lo,hi=hi,seed11=v[0].mean(),seed23=v[1].mean(),seed47=v[2].mean()))
    for m in MAIN:
        for g in panels:
            diff('both_random_minus_both_mean',m,g,base[m,'bridge','bridge',g],base[m,'mean','mean',g])
            diff('training_random_minus_mean_at_mean',m,g,base[m,'bridge','mean',g],base[m,'mean','mean',g])
            diff('test_random_minus_mean_after_random',m,g,base[m,'bridge','bridge',g],base[m,'bridge','mean',g])
            diff('4800_minus_2400',m,g,data[m,4800,'bridge',24,g],data[m,2400,'bridge',24,g])
    for j in [1200,2400]:
        for g in panels:diff('visible_minus_hidden_'+str(j),'scratch',g,data['scratch',j,'bridge',24,g],data['scratch_hidden',j,'bridge',24,g])
    write('paired.csv',comparisons)
    cross=read('site-crossover.csv')
    assert len(cross)==96*9
    result=[]
    for u in SEEDS:
        for s in SEEDS:
            x=[r for r in cross if int(r['site'])==u and int(r['color'])==s]
            assert len(x)==96
            if u==s:
                for r in x:
                    y=data['order',2400,'bridge',24,'dense'][s,int(r['graph'])]
                    assert all(y[k]==r[k] for k in ['wins','pass4'])
            result.append(dict(site=u,color=s,pass1=sum(int(r['wins']) for r in x)/1536,pass4=sum(int(r['pass4']) for r in x)/384))
    write('crossover.csv',result)
if __name__=='__main__':summary()
