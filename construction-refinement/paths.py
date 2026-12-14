"""Full selector distributions and exact one-step risk on all viable mixed prefixes.
Use just the first trial per graph, as in the original first-eligible calculation.
"""
from pathlib import Path
import os,sys
from statistics import mean
import torch
from analyze import read,write,SEEDS
from probe import site_metrics
color=len(sys.argv)>1
name='color' if color else 'sat'
dest=Path(name+'-path.csv').resolve()
stats=Path(name+'-path-stats.csv').resolve()
original=read('color-choices-exact.csv') if color else []
if color:
    root=Path(sys.argv[1]).resolve()
    sys.path.insert(0,str(root))
    os.chdir(root)
    from score import trace,load
    from oracle import Feasible
else:
    from evaluate import sample as trace,get
    from logic import Formula
    def load(a,s):return get(a,s,2400)
import json
def paths(A,s,n=40):
    net=load(A,s)
    folder=Path(f'scores/{A}-{s}')
    raw={int(r['graph']):r for r in read(folder/'ar.csv') if r['rep']=='0' and int(r['n'])==n}
    if color:
        bank=[r[2] for r in json.loads(Path('forty.json').read_text())['dense']]
        first={int(r['graph']):r for r in original if r['arm']==A and r['seed']==str(s) and int(r['n'])==n}
    else:
        bank=json.loads(Path('formulas.json').read_text())[str(n)]['dense']
        first={int(r['graph']):r for r in read(folder/'choices.csv') if int(r['n'])==n}
    assert len(raw)==len(bank)==48
    key=70000000+1900000*s+30000*n
    win,states,sites,sel,values=trace(net,'order',torch.tensor(bank),n,key,True)
    ds=torch.stack(sel,1).tolist()
    bs=torch.stack(values,1).tolist()
    for i,(boards,edges) in enumerate(zip(states.tolist(),bank)):
        assert bool(win[i])==(raw[i]['outcome']=='solved')
        if color:f=Feasible(n,edges)
        else:f=Formula(n,edges)
        seen=0
        for t in range(int(raw[i]['first_dead'] or n-1)):
            x=boards[t]
            blank=3 if color else 2
            B=[k for k in range(n) if x[k]==blank]
            if color:
                assert f(x)
                avail={k:3-len({x[u] for u in range(n) if x[u]<3 and f.adj[k]>>u&1}) for k in B}
            else:
                ban=f.forces(x)
                avail={k:2-ban[k].bit_count() for k in B}
                known=f.propagate(0,sum(1<<(2*k+v) for k,v in enumerate(x) if v<2))
                assert known!=-1
            assert min(avail.values())>0
            F=[k for k in B if avail[k]==1]
            if not 0<len(F)<len(B):continue
            b,d=bs[i][t],ds[i][t]
            risk={};geometry={};safe={}
            for k in B:
                if color:
                    y=x.copy()
                    bad=[]
                    for v in range(3):
                        y[k]=v
                        if not f(y):bad.append(v)
                else:bad=[v for v in range(2) if f.propagate(known,1<<(2*k+v))==-1]
                assert len(bad)<blank
                risk[k]=sum(b[k][v] for v in bad)
                viable=blank-len(bad)
                assert 1<=viable<=avail[k]
                # How much can the vertex choice alone help, even if we choose
                # uniformly among its locally legal values? No retraining or sampling.
                geometry[k]=1-viable/avail[k]
                safe[k]=int(viable==avail[k])
            z=site_metrics(B,F,d,risk)
            count=0.;geom_count=0.;safe_count=0.
            for a in set(avail.values()):
                group=[v for v in B if avail[v]==a]
                mass=sum(d[v] for v in group)
                count+=mass*mean(risk[v] for v in group)
                geom_count+=mass*mean(geometry[v] for v in group)
                safe_count+=mass*mean(safe[v] for v in group)
            z.update(equal_legal_uniform=mean(geometry.values()),equal_legal_by_count=geom_count,equal_legal_learned=sum(d[v]*geometry[v] for v in B),
                     safe_uniform=mean(safe.values()),safe_by_count=safe_count,safe_learned=sum(d[v]*safe[v] for v in B))
            if seen==0:
                match=first[i]
                assert int(match['step'])==t
                assert all(abs(z[k]-float(match[k]))<.00001 for k in ('uniform','learned','picked_forced'))
            seen+=1
            yield dict(arm=A,seed=s,graph=i,step=t+1,opportunity=seen,**z,matching_legal_count=count)
        assert (seen>0)==(i in first)
def main():
    rows=[]
    for a in ('order-grpo','order-ac'):
        for s in SEEDS:
            rows.extend(paths(a,s))
            print(name,a,s,len(rows),flush=True)
    write(dest,rows)
    table=[]
    for a in ('order-grpo','order-ac'):
        for phase,keep in [('first',lambda x:x['opportunity']==1),('later',lambda x:x['opportunity']>1),('all',lambda x:True)]+[(f'{j+1}-{j+13}',lambda x,j=j:j<x['step']<=j+13) for j in (0,13,26)]:
            zz=[[x for x in rows if x['arm']==a and x['seed']==s and keep(x)] for s in SEEDS]
            assert all(zz)
            row=dict(arm=a,phase=phase,states=sum(map(len,zz)))
            for k in ('uniform_forced','picked_forced','uniform','matching_legal_count','learned','equal_legal_uniform','equal_legal_by_count','equal_legal_learned','safe_uniform','safe_by_count','safe_learned'):
                row[k]=mean(mean(x[k] for x in z) for z in zz)
            table.append(row)
            print(name,a,phase,row['states'],*[f'{row[k]:.1%}' for k in list(row)[3:]])
    write(stats,table)
if __name__=='__main__':main()
