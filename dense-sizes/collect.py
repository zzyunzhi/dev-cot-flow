from summarize import read,write,measures
from sizes import sizes
import numpy as np
from pathlib import Path

def pick(rows,**kw):
    return [r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]
all_sizes=sorted([24,40,*sizes]); methods=('fixed','order','flow');clocks=('bridge','mean','deadline')
seeds=['all',11,23,47]
def summarize():
    prev=read('transfer.csv')
    summary=[];intervals=[]
    for c in clocks:
        print(c,'fixed order flow    by seed (order,flow)')
        for n in all_sizes:
            trial={}
            for m in methods:
                if n in (24,40):
                    for seed in seeds:
                        val,=pick(prev,n=n,panel='dense',policy=m,train=c,test=c,seed=seed)
                        summary.append(dict(n=n,edges=(55*n+12)//24,policy=m,clock=c,seed=seed,**{k:float(val[k]) for k in ['trials','pass1','pass2','pass4','pass8','completion','calls']}))
                else:
                    rows=sum([read(f'runs/eval-{m}-{s}-2400-{c}-{n}.csv') for s in seeds[1:]],[])
                    assert len(rows)==144 and [(int(r['graph']),int(r['seed'])) for r in rows]==[(g,s) for s in seeds[1:] for g in range(48)]
                    assert all(int(r['trials'])==16 and r['panel']=='dense' for r in rows)
                    trial[m]=np.array([int(r['pass4'])/4 for r in rows]).reshape((3,48)).mean(axis=0)
                    for seed in seeds:
                        group=rows if seed=='all' else pick(rows,seed=seed)
                        v=measures(group)
                        if c!='deadline':assert v['completion']==1 and v['calls']==n-1
                        summary.append(dict(n=n,edges=(55*n+12)//24,policy=m,clock=c,seed=seed,**v))
            for alt in ('order','fixed'):
                if n in (24,40):continue
                d=trial['flow']-trial[alt]
                lo,hi=np.quantile(np.random.default_rng(637).choice(d,size=(10000,len(d))).mean(1),[.025,.975])
                intervals.append(dict(clock=c,n=n,delta='flow_minus_'+alt,mean=d.mean(),low=lo,high=hi))
            r=pick(summary,n=n,clock=c)
            print(n,*[[round(x['pass4']*100,1) for x in k] for k in [pick(r,seed='all'),pick(r,policy='order')[1:],pick(r,policy='flow')[1:]]])
    assert len(summary)==288
    write('dense-sizes.csv',summary);write('paired.csv',intervals)
    trace=[]
    for c in ['bridge','mean']:
        for n in [24,40]:
            rows=sum([read(f'trace-{c}-{n}-{s}.csv') for s in seeds[1:]],[])
            assert len(rows)==(288 if n==24 else 144)
            t={k:sum(int(r[k]) for r in rows)/len(rows)/(4 if k in ['final4','ever4'] else 16) for k in ['final','ever','lost','first_last','final4','ever4','one_edge','min_edges','final_edges']}
            trace.append(dict(clock=c,n=n,**t))
            assert abs(pick(summary,n=n,clock=c,policy='flow',seed='all')[0]['pass4']-t['final4'])<1e-9
            print(c,n,{k:round(x,4) for k,x in t.items()})
    write('flow-summary.csv',trace)
if __name__=='__main__':summarize()
