"""Compute single-draw accuracy per run and diagnostic statistics within seeds."""
from statistics import mean
import csv,sys
from pathlib import Path
from collections import defaultdict
ARMS=('fixed-grpo','fixed-ac','order-grpo','order-ac','group2','critic2')
SEEDS=(11,23,47)
def read(file):
    with open(file,newline='') as f:return list(csv.DictReader(f))
def write(file,rows):
    with open(file,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def stats(file):
    cells=defaultdict(list)
    for r in read(file):
        key=r['density']+r['n']
        assert int(r['wins'])==r['labels'].count('1')
        assert int(r['trials'])==len(r['labels']) and int(r['calls'])==int(r['n'])-1
        cells[key].extend(map(int,r['labels']))
    val=[f'{d}{n}' for n in [14,22,34] for d in ['dense','sparse']]
    for k,x in cells.items():
        assert len(x)==4*(24 if k in val else 96 if k.endswith('24') else 48)
    scores={k:mean(x) for k,x in cells.items()}
    return dict(validation=mean(scores.pop(k) for k in val),**scores)
def aggregate(Z):
    out=[]
    for r in Z:
        key={k:v for k,v in r.items() if k in ('arm','n')}
        if key in out:continue
        out.append(key)
    summary=[]
    for key in out:
        rows=[r for r in Z if all(r[k]==v for k,v in key.items())]
        assert sorted(r['seed'] for r in rows)==list(SEEDS)
        res=dict(key)
        for k in rows[0]:
            if k in key or k=='seed':continue
            res[k]=(sum if k in ('eligible','total') else mean)(r[k] for r in rows)
        summary.append(res)
    return summary
def main(write_results=True):
    series=[];perf=[];choices=[];ar=[];parallel=[]
    for arm in ARMS:
        for s in SEEDS:
            root=Path(f'scores/{arm}-{s}')
            if not (root/'scores.csv').exists() and not write_results:continue
            hist=read(f'runs/{arm}-{s}.csv')
            assert len(hist)==2400
            key=dict(arm=arm,seed=s)
            final=stats(root/'scores.csv')
            perf.append(dict(**key,**final))
            print(arm,s,*(f'{k} {100*final[k]:.1f}' for k in ('validation','dense24','dense40','sparse24','sparse40')))
            if write_results:
                for j in range(400,2401,400):
                    v=final if j==2400 else stats(root/f'checkpoint{j}.csv')
                    series.append(dict(**key,batch=j,train_rate=mean(int(z['wins']) for z in hist[j-100:j])/64,dense24=v['dense24'],validation=v['validation']))
            def rows(name,n):return [r for r in read(root/(name+'.csv')) if int(r['n'])==n]
            for n in (24,40):
                base=dict(**key,n=n)
                if arm.startswith('order'):
                    R=rows('choices',n)
                    assert len(R)==len({z['graph'] for z in R}) and all(int(z['rep'])==0 for z in R)
                    choices.append(dict(**base,eligible=len(R),total=(96 if n==24 else 48),**{k:mean(float(z[k]) for z in R) for k in ['uniform_forced','picked_forced','uniform','grouped','learned','avg_forced_risk','avg_other_risk']}))
                if '-' in arm:
                    R=rows('ar',n)
                    groups={k:mean(z['outcome']==k for z in R) for k in ('solved','immediate','legal_dead_end')}
                    assert groups['solved']==final[f'dense{n}'] and abs(sum(groups.values())-1)<1e-9
                    ar.append(dict(**base,**groups,mean_first_dead=mean(int(z['first_dead']) for z in R if z['first_dead'])))
                else:
                    R=rows('parallel',n)
                    assert mean(int(z['won']) for z in R)==final[f'dense{n}']
                    ct=sum(int(z['groups']) for z in R)
                    parallel.append(dict(**base,**{k:sum(float(z[k]) for z in R)/ct for k in ('bad','clean')}))
    if not write_results:
        for t in choices:
            if t['n']==40:print(t['arm'],t['seed'],t['eligible'],*[round(t[k]*100,1) for k in ('uniform_forced','picked_forced','uniform','grouped','learned')])
        return
    write('sat-learning.csv',series)
    for name,rows in [('success',perf),('selection',choices),('first-error',ar),('repair',parallel)]:
        write(f'sat-{name}-by-seed.csv',rows)
        write(f'sat-{name}.csv',aggregate(rows))
    R=read('color-choices-exact.csv')
    color=[]
    for arm in ['order-grpo','order-ac']:
        for n in (24,40):
            for s in SEEDS:
                rr=[x for x in R if x['arm']==arm and int(x['n'])==n and int(x['seed'])==s]
                color.append(dict(arm=arm,n=n,seed=s,eligible=len(rr),total=(96 if n==24 else 48),**{k:mean(float(z[k]) for z in rr) for k in ['uniform_forced','picked_forced','uniform','grouped','matching_legal_count','learned','avg_forced_risk','avg_other_risk']}))
    write('color-risk-by-seed.csv',color)
    write('color-risk.csv',aggregate(color))
if __name__=='__main__':main('--partial' not in sys.argv)
