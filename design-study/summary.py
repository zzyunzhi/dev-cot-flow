"""Recompute graph-paired estimates from saved trials. Does not load models."""
import csv, json, collections
import numpy as np
from pathlib import Path
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
def write(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
A=collections.defaultdict(dict)
def record(tag,policy,r):
    key=int(r['seed']),int(r['graph'])
    assert key not in A[tag,policy] and int(r['trials'])==16
    A[tag,policy][key]=[float(r['wins'])/16,float(r['pass4'])/4]+[float(r.get(k,'nan'))/n for k,n in zip('distinct entropy visits changes blocked'.split(),[4,1,16,16,16])]
for p in sorted(Path("runs").glob("perf-*.csv")):
    for r in read(p):
        a,b=r['model'],r['rule']
        name=({'bonus':'fixed','plain':'no_bonus'}[b] if a=='fixed' else 'order_'+b if a=='order' and b!='learned' else a)
        record(r['panel'],name,r)
for p in sorted(Path("runs").glob("test-bridge-flow-*.csv")):
    for r in read(p):
        if r['test']=='bridge':record(r['tag'],'flow',r)
for p in sorted(Path("runs").glob("additional-*.csv"))+[Path('runs/greedy.csv')]:
    for r in read(p):record('additional',r['policy'],r)
seeds=[11,23,47]
keys=[(s,i) for s in seeds for i in range(96)]
fields='success pass4 distinct entropy visits changes blocked'.split()
summary=[]
for (g,a),records in sorted(A.items()):
    assert sorted(records)==keys
    mat=np.array([records[k] for k in keys]).reshape(3,96,len(fields))
    A[g,a]=mat
    for seed,m in zip(['all']+seeds,[mat.reshape(-1,len(fields)),*mat]):
        summary.append(dict(panel=g,policy=a,seed=seed,trials=len(m)*16,**{k:float(v) if np.isfinite(v) else '' for k,v in zip(fields,m.mean(0))}))
    if a in ('fixed','flow','no_bonus') and g!='additional':
        old=next(r for r in read('clocks.csv') if r['model']=={'fixed':'entropy','no_bonus':'ar','flow':'flow'}[a] and r['panel']==g and r['seed']=='all' and r['test']==r['train']=='bridge')
        assert np.allclose(mat.mean((0,1))[:2],[float(old[n]) for n in fields[:2]])
write('decisions.csv',summary)
rng=np.random.default_rng(561797)
pairs=[]
for g in ['dense','sparse','additional']:
    sample=rng.integers(0,96,(10000,96))
    for a,b in [('order','fixed'),('order','flow'),('flow','fixed'),('order','order_fixed'),('order','order_uniform'),('fixed','no_bonus'),('revise','once'),('revise','cap'),('flow','revise'),('legal_saturation','order'),('legal_saturation','legal_fixed'),('fixed_saturation','fixed')]:
        if (g,a) not in A or (g,b) not in A:continue
        for i in [0,1]:
            diff=(A[g,a][:,:,i]-A[g,b][:,:,i]).mean(0)
            low,high=np.quantile(diff[sample].mean(1),[.025,.975])
            pairs.append(dict(panel=g,a=a,b=b,metric=fields[i],difference=diff.mean(),lo=low,hi=high))
write('paired.csv',pairs)
out=[]
paths=read('paths.csv')
for name in ['fixed','order-learned','order-uniform','order-fixed']:
    part=[r for r in paths if r['model']==name]
    assert len(part)==4608
    col=lambda k:np.array([float(r[k]) for r in part])
    loss=col('first_loss')
    expected=A['dense',name.replace('-learned','').replace('-','_')]
    wins=collections.Counter((int(r['seed']),int(r['graph'])) for r in part if r['first_loss']=='24')
    assert np.array_equal(expected[:,:,0].flatten()*16,[wins[k] for k in keys])
    out.append(dict(policy=name,failures=sum(loss<24),immediate=sum(col('immediate')),median_loss=np.median(loss[loss<24]),alive4=col('alive4').mean(),alive8=col('alive8').mean(),eligible=sum(col('forced_early')),chosen=sum(col('chosen_early')),uniform_expected=sum(col('uniform_early'))))
write('survival.csv',out)
bars=[]
for model in ['bridge_ar','bridge_entropy','order','once','revise']:
    m=[int(r['mixed']) for s in seeds for r in read(f'runs/{model}-{s}.csv')[-1000:]]
    assert len(m)==3000
    bars.append(dict(model=model,batches=len(m),informative_batches=sum(x>0 for x in m),groups=len(m)*8,mixed_groups=sum(m)))
write('learning.csv',bars)
refresh=[]
for width in [23,6,1]:
    observations={}
    for p in sorted(Path('runs').glob('sweep-*.csv')):
        for r in read(p):
            if int(r['width'])!=width:continue
            assert int(r['calls'])==23*((22+width)//width)
            observations[int(r['seed']),int(r['graph'])]=[int(r['wins'])/16,int(r['pass4'])/4]
    assert sorted(observations)==keys
    obs=np.array([observations[k] for k in keys]).reshape(3,96,2)
    if width==23:assert np.array_equal(obs,A['dense','flow'][:,:,:2])
    for s,m in zip(['all']+seeds,[obs.reshape(-1,2),*obs]):
        refresh.append(dict(width=width,seed=s,calls=23*((22+width)//width),trials=len(m)*16,success=m[:,0].mean(),pass4=m[:,1].mean()))
write('refresh.csv',refresh)
last=[]
for width in [23,6,1]:
    observations={}
    for p in sorted(Path('runs').glob('last-*.csv')):
        for r in read(p):
            if int(r['width'])!=width:continue
            assert int(r['calls'])==22+(22+width)//width
            observations[int(r['seed']),int(r['graph'])]=[int(r['wins'])/16,int(r['pass4'])/4,int(r['conflicts'])/16]
    assert sorted(observations)==keys
    obs=np.array([observations[k] for k in keys]).reshape(3,96,3)
    if width==23:assert np.array_equal(obs[:,:,:2],A['dense','flow'][:,:,:2])
    for s,m in zip(['all']+seeds,[obs.reshape(-1,3),*obs]):
        last.append(dict(width=width,seed=s,calls=22+(22+width)//width,trials=len(m)*16,success=m[:,0].mean(),pass4=m[:,1].mean(),conflicts=m[:,2].mean()))
write('last.csv',last)
retries=[]
for tag,policy in [('fixed','fixed'),('order-learned','order')]:
    states={(int(r['seed']),int(r['graph']),int(r['trial'])):int(r['first_loss'])==24 for r in paths if r['model']==tag}
    z=np.array([states[s,g,t] for s,g in keys for t in range(16)]).reshape(3,96,16)
    assert np.array_equal(z.reshape(3,96,4,4).any(3).mean(2),A['dense',policy][:,:,1])
    for b in [1,2,4,8]:
        out=z.reshape(-1,b).any(1)
        retries.append(dict(model=policy,tries=b,calls=23*b,groups=len(out),wins=sum(out),success=out.mean()))
for b in [1,2,4,8]:
    field='wins' if b==1 else 'pass'+str(b)
    vals=[int(r[field]) for p in Path('runs').glob('test-bridge-flow-*.csv') for r in read(p) if r['test']=='bridge' and r['tag']=='dense']
    assert len(vals)==288
    n=len(vals)*16//b
    retries.append(dict(model='flow',tries=b,calls=23*b,groups=n,wins=sum(vals),success=sum(vals)/n))
write('restarts.csv',retries)
