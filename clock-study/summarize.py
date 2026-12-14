"""Run consistency checks and build pooled and per-seed tables. Rates are fractions."""
import csv,glob,collections,math,numpy as np
from pathlib import Path
SEEDS=(11,23,47)
def rows(pattern):
    for f in sorted(glob.glob(pattern)):
        with open(f) as fp:yield from csv.DictReader(fp)
def write(name,header,out):
    with open(name+'.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(out)
def group(allrows,keys,fields):
    d=collections.defaultdict(list)
    for r in allrows:d[tuple(r[k] for k in keys.split())].append([float(r[k]) for k in fields.split()])
    return {k:np.array(v) for k,v in sorted(d.items())}

L=list(rows('runs/test*.csv'))
assert len(L)==96*2*3*(6+6+3)
for r in L:
    assert int(r['trials'])==16 and int(r['wins'])<=int(r['complete'])
    if r['test']!='deadline':assert int(r['calls'])==int(r['rings'])==16*23 and int(r['complete'])==16
    if r['mode']=='flow':assert int(r['complete'])==16 and int(r['calls'])==int(r['rings'])
    if r['test']=='deadline' and r['mode']!='flow':assert int(r['calls'])<=min(16*23,int(r['rings']))
for key,a in group([r for r in L if r['test']=='deadline'],'tag graph seed','rings').items():
    assert a.shape==(3,1) and np.ptp(a)==0

score={}
for r in L:
    score[r['tag'],r['train'],r['mode'],r['test'],r['seed'],r['graph']]=(int(r['wins']),int(r['pass4']))
assert len(score)==len(L)
for name in ('results','controls'):
    for r in rows(name+'.csv'):
        if name=='results' and r['panel']!='fresh':continue
        if r['seed']=='all':continue
        tag=r.get('graph_set',r.get('panel'))
        model=r.get('model',r.get('policy'))
        if model not in ['bridge_ar','mean_flow','bridge_flow'] or r['times'] not in ('mean','random'):continue
        tr,m=model.split('_')
        rule='bridge' if r['times']=='random' else 'mean'
        wins,groups=np.sum([score[tag,tr,m,rule,r['seed'],str(g)] for g in range(96)],0)
        assert abs(wins/1536-float(r['success']))<1e-10 and abs(groups/384-float(r['pass4']))<1e-10
result=[]
for extra in ('',' seed'):
    for key,a in group(L,'tag train mode test'+extra,'trials calls rings complete wins pass2 pass4 pass8').items():
        n,c,r,d,y,p,q,s=a.sum(0)
        assert n==(1536 if extra else 4608)
        result.append([*key[:4],key[4] if extra else 'all',int(n),int(y),int(q),c/n,r/n,d/n,y/d,y/n,p*2/n,q*4/n,s*8/n])
write('clocks','panel train model test seed trials wins groups_won calls rings completion success_given_complete success pass2 pass4 pass8',result)
effort=[]
for extra in ('',' seed'):
    for key,a in group(rows('runs/effort*.csv'),'policy budget'+extra,'trials wins pass4').items():
        n,w,p=a.sum(0)
        assert n==(1536 if extra else 4608)
        m,T=key[:2]
        if T=='23' and m!='fixed' and extra:
            t=m.split('_')[0]
            agg=np.sum([score['dense',t,'flow',t,key[2],str(g)] for g in range(96)],0)
            assert (agg==[w,p]).all()
        effort.append([m,int(T),key[2] if extra else 'all',int(n),int(w),w/n,4*p/n])
write('budgets','policy calls seed trials wins success pass4',sorted(effort))
matched=[]
for extra in ('',' seed'):
    for key,a in group(rows('runs/matched*.csv'),'budget'+extra,'trials wins pass4').items():
        n,w,p=a.sum(0)
        assert n==(1536 if extra else 4608)
        if key[0]=='23' and extra:
            agg=np.sum([score['dense','bridge','flow','mean',key[1],str(g)] for g in range(96)],0)
            assert (agg==[w,p]).all()
        matched.append([int(key[0]),key[1] if extra else 'all',int(n),int(w),w/n,4*p/n])
write('matched','calls seed trials wins success pass4',sorted(matched))
# Verify completion and training likelihood replays on all new and reused runs.
logs=[]
for t in ('mean','bridge','deadline'):
    for m in ('ar','entropy','flow'):
        for seed in SEEDS:
            r=list(rows(f'runs/{t}_{m}-{seed}.csv'))
            assert len(r)==2400 and max(float(z['maxerr']) for z in r)<.01
            assert max(float(z['clock_grad_norm']) for z in r)>0
            calls=sum(int(z.get('calls',320)) for z in r)
            logs.append([t,m,seed,calls,calls/(2400*64),sum(int(z.get('completed',64)) for z in r)/(2400*64),max(float(z['maxerr']) for z in r)])
write('train_checks','train model seed calls mean_calls completion max_logerror',logs)

R=list(rows('reach.csv'))
assert len(R)==4*4608
for (tr,m,s,g),a in group(R,'train model seed graph','radius').items():
    assert len(a)==16 and (a<0).sum()==score['dense',tr,m,tr,s,g][0]
out=[]
for (tr,m),a in group(R,'train model','write radius delay').items():
    fail=a[a[:,1]>0];dead=fail[fail[:,2]>0]
    assert len(a)==4608
    out.append([tr,m,len(a),len(fail),len(fail)-len(dead),len(dead),*np.median(dead,0),int((dead[:,1]>2).sum()),int((dead[:,2]>5).sum())])
write('errors','train model trials failures conflicts dead_ends median_write median_radius median_delay beyond_two_hops beyond_five_writes',out)
allrows=list(rows('audit.csv'))
assert len(allrows)==12
for r in allrows:assert float(r['logerror'])<1e-9 and float(r['graderror'])<1e-9
out=[]
for key,a in group(allrows,'training mode','tv_vs_mean mass_viable greedy_viable tv_extremes mean_viable legal_uniform').items():
    out.append([*key,*a.mean(0)])
write('timing','train model tv_vs_mean viable greedy_viable tv_extremes mean_viable legal_uniform',out)

# Paired cluster bootstrap, treating the fitted networks as fixed.
rng=np.random.default_rng(81361)
ix=rng.integers(0,96,size=(10000,96))
def stat(tr,m,rule):
    return np.array([np.mean([score['dense',tr,m,rule,str(s),str(g)] for s in SEEDS],0) for g in range(96)])/np.array([16,4])
out=[]
for m in ['ar','entropy','flow']:
    for rule,control,other in [('bridge','mean','mean'),('bridge','bridge','mean'),('mean','mean','mean')]:
        d=stat('bridge',m,rule)-stat(control,m,other)
        bounds=np.percentile(d[ix].mean(1),[2.5,97.5],axis=0)
        for i,metric in enumerate(['success','pass4']):out.append([m,rule,control,other,metric,d[:,i].mean(),*bounds[:,i]])
write('contrasts','model bridge_test other_train other_test metric difference low high',out)
out=[]
for (tr,m),A in group(rows('distance.csv'),'training mode','graph radius mass_viable').items():
    assert len(A)==294*3
    counts=np.zeros((96,2));mass=counts.copy()
    for g,r,p in A:
        idx=(int(g),int(r>2))
        counts[idx]+=1;mass[idx]+=p
    avg=mass.sum(0)/counts.sum(0)
    boot=mass[ix].sum(1)/counts[ix].sum(1)
    out.append([tr,m,*list((counts.sum(0)/3).astype(int)),*avg,avg[1]-avg[0],*np.percentile(boot[:,1]-boot[:,0],[2.5,97.5])])
write('distance_summary','train model near_count far_count near_viable far_viable difference low high',out)
print('All clock, budget, replay and prefix checks passed.')
