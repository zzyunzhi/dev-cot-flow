"""Rebuild all tables from the saved rollouts and scoring logs, using the standard library."""
import csv,sys,math
from pathlib import Path
from statistics import mean,stdev
from collections import defaultdict,Counter
ARMS=('fixed-grpo','order-grpo','group2','fixed-ac','order-ac','critic2')
SEEDS=(11,23,47)
SIZES=tuple(range(12,41,4))
def read(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def label(arm):
    return {'group2':'editor-grpo','critic2':'editor-ac'}.get(arm,arm)
def table(arm,seed):
    folder=Path('scores')/f'{arm}-{seed}'
    data=read(folder/'scores.csv')
    by=defaultdict(list)
    dense={}
    for r in data:
        n,rep,lo,g,success=[int(r[k]) for k in ('n','rep','first_graph','graphs','wins')]
        suite,d=r['suite'],r['density']
        w=list(map(int,r['results']))
        assert max(w)<=1 and len(w)==g and success==sum(w) and int(r['calls'])==n-1
        by[suite,d,n].extend(w)
        if suite=='original' and d=='dense':
            for i,b in enumerate(w):
                key=(n,lo+i,rep)
                assert key not in dense
                dense[key]=b
    assert len(dense)==576 and len(by)==26
    for (suite,d,n),obs in by.items():
        assert len(obs)==4*(24 if suite=='validation' else 96 if suite=='original' and n==24 else 48)
    val=[mean(x) for (suite,d,n),x in by.items() if suite=='validation']
    assert len(val)==6
    tag=dict(policy=label(arm).split('-')[0],estimator=label(arm).split('-')[1],seed=seed)
    row=dict(**tag,validation=mean(val))
    for n in SIZES:
        row[f'dense{n}']=mean(by['original' if n in (24,40) else 'sizes','dense',n])
    for n in (24,40):
        row[f'sparse{n}']=mean(by['original','sparse',n])
        for d in ('sparse','dense'):row[f'set2_{d}{n}']=mean(by['replication',d,n])
    for n in (12,24,40):
        for d in ('natural','shuffled'):row[f'{d}{n}']=mean(by['strip',d,n])
    out=[]
    editor=arm in ('group2','critic2')
    logs=read(folder/('edit.csv' if editor else 'ar.csv'))
    selector=read(folder/'selector.csv') if arm.startswith('order') else []
    assert len(logs)==576
    assert len({(r['n'],r['graph'],r['rep']) for r in logs})==576
    for r in logs:
        success=int(r['valid']) if editor else int(r['outcome']=='solved')
        assert dense[tuple(int(r[z]) for z in ['n','graph','rep'])]==success
    for n in (24,40):
        batch=[r for r in logs if int(r['n'])==n]
        rec=dict(**tag,n=n,attempts=len(batch),valid=row[f'dense{n}'])
        if editor:
            ever=mean(int(r['ever']) for r in batch)
            assert ever>=rec['valid'] and all(int(r['ever'])>=int(r['valid']) for r in batch)
            count=sum(int(r['matched_count']) for r in batch)
            rec.update(never_valid=1-ever,valid_then_lost=ever-rec['valid'],
                      initially_valid=mean(int(r['initial']) for r in batch),
                      one_conflict=mean(int(r['last_conflicts'])==1 for r in batch),
                      change_rate=mean(int(r['changed'])/int(r['sites']) for r in batch),
                      matched_groups=count,
                      bad_change=sum(float(r['bad_change_sum']) for r in batch)/count,
                      clean_change=sum(float(r['clean_change_sum']) for r in batch)/count)
        else:
            immediate=mean(r['outcome']=='immediate' for r in batch)
            dead=mean(r['outcome']=='legal_dead_end' for r in batch)
            failed=[int(r['first_dead']) for r in batch if r['outcome']!='solved']
            assert abs(rec['valid']+immediate+dead-1)<1e-9
            rec.update(immediate=immediate,legal_dead_end=dead,death_fraction=mean(failed)/(n-1) if failed else 0)
        out.append(rec)
    probes=[]
    if selector:
        for n in (24,40):
            runs=[r for r in selector if int(r['n'])==n]
            assert len({r['graph'] for r in runs})==len(runs)
            assert all(int(r['rep'])==0 and 0<int(r['forced'])<int(r['blanks']) for r in runs)
            p=dict(**tag,n=n,eligible=len(runs),total=96 if n==24 else 48)
            for field in ('picked_forced','uniform_forced','risk_selected','risk_uniform'):
                vals=[float(r[field]) for r in runs]
                assert vals and min(vals)>=-1e-6 and max(vals)<=1.00001
                p[field]=mean(vals)
            probes.append(p)
    return row,out,probes

def aggregate(rows,keys):
    d=defaultdict(list)
    for r in rows:d[tuple(r[k] for k in keys)].append(r)
    out=[]
    for group,items in d.items():
        assert sorted(x['seed'] for x in items)==list(SEEDS)
        a=dict(zip(keys,group))
        for k in items[0]:
            if k not in (*keys,'seed'):
                a[k]=mean(x[k] for x in items)
        if 'validation' in a:a['validation_sd']=stdev(x['validation'] for x in items)
        out.append(a)
    return out
def main(partial):
    metrics=[];ars=[];edits=[];probes=[];curves=[];match={}
    for arm in ARMS:
        for s in SEEDS:
            if partial and not Path(f'scores/{arm}-{s}/scores.csv').exists():continue
            row,rec,p=table(arm,s)
            history=read(f'runs/{arm}-{s}.csv')
            assert len(history)==2400 and Counter(int(r['n']) for r in history)=={6:600,9:600,12:600,15:600}
            assert all(int(x['batch'])==j+1 and int(x['nfe'])==64*(int(x['n'])-1) and float(x['rescore_error'])<.01 for j,x in enumerate(history))
            assert sum(int(r['nfe']) for r in history)==1459200
            ids=[(r['n'],r['digest']) for r in history]
            assert match.setdefault(s,ids)==ids
            for j in range(100,2401,100):
                block=history[j-100:j]
                curves.append(dict(policy=row['policy'],estimator=row['estimator'],seed=s,batch=j,success=mean(int(x['wins'])/64 for x in block)))
            row['last200']=mean(int(x['wins'])/64 for x in history[-200:])
            metrics.append(row)
            ar=arm not in ('group2','critic2')
            (ars if ar else edits).extend(rec)
            probes.extend(p)
            print(label(arm),s,*(round(100*row[k],1) for k in ('validation','dense24','dense40','natural40','shuffled40')))
    if partial:return
    assert len(metrics)==18 and len(probes)==12 and len(ars)==24 and len(edits)==12
    for name,rows in [('performance',metrics),('ar-failures',ars),('editor-behavior',edits),('selection',probes)]:
        write(name+'-by-seed.csv',rows)
        write(name+'.csv',aggregate(rows,['policy','estimator']+(['n'] if 'n' in rows[0] else [])))
    write('learning.csv',curves)
if __name__=='__main__':main('--partial' in sys.argv)
