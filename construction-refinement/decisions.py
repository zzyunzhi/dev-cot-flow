"""Replay the actual AR predictions and partition first mistakes by local options.
Run without arguments for SAT or with the extracted graph archive for coloring.
"""
from pathlib import Path
import os,sys,csv,json
from collections import Counter
import torch
from statistics import mean
from analyze import read,write,ARMS,SEEDS
color=len(sys.argv)>1
name='color' if color else 'sat'
dest=Path(name+'-decisions-by-seed.csv').resolve()
if color:
    root=Path(sys.argv[1]).resolve()
    sys.path.insert(0,str(root))
    os.chdir(root)
    from score import trace,load,mode
else:
    from evaluate import sample as trace,MODE,get
    from logic import Formula
    def mode(a):return MODE[a]
    def load(a,s):return get(a,s,2400)
def count(edges,boards,writes,end):
    # Only prior actions are used to determine whether another move was forced.
    n=len(boards[0])
    blank=3 if color else 2
    if color:
        adj=[set() for _ in range(n)]
        for i,j in edges:adj[i].add(j);adj[j].add(i)
    else:f=Formula(n,edges)
    out=Counter()
    for j,i in enumerate(writes):
        x=boards[j]
        b=[k for k,v in enumerate(x) if v==blank]
        if color:
            forced={k for k in b if len({x[u] for u in adj[k] if x[u]!=blank})==2}
        else:
            locals=f.forces(x)
            forced={k for k in b if locals[k]}
        if 0<len(forced)<len(b):
            out['eligible']+=1
            out['forced_share']+=len(forced)/len(b)
            out['chose_forced']+=int(i in forced)
        if end['first_dead'] and j+1==int(end['first_dead']):
            if i in forced:which='forced_written_wrong'
            elif forced:which='skipped_forced'
            else:which='none_forced'
            assert i not in forced or end['outcome']=='immediate'
            out[which]+=1
            return out
    assert end['outcome']=='solved'
    out['solved']+=1
    return out
def main():
    lines=[]
    for a in ARMS[:4]:
        for seed in SEEDS:
            model=load(a,seed)
            raw=read(f'scores/{a}-{seed}/ar.csv')
            for n in (24,40):
                lookup={(int(r['graph']),int(r['rep'])):r for r in raw if int(r['n'])==n}
                if color:
                    bank=[r[2] for r in json.loads(Path('fresh.json' if n==24 else 'forty.json').read_text())['dense']]
                else:bank=json.loads(Path('formulas.json').read_text())[str(n)]['dense']
                total=Counter()
                for rep in range(4):
                    for lo in range(0,len(bank),48):
                        key=70000000+1900000*seed+30000*n+rep*100+lo
                        e=torch.tensor(bank[lo:lo+48])
                        win,states,sites,_,_=trace(model,mode(a),e,n,key,False)
                        for k,(x,choices) in enumerate(zip(states.tolist(),torch.stack(sites,1).tolist())):
                            end=lookup[lo+k,rep]
                            assert bool(win[k])==(end['outcome']=='solved')
                            total.update(count(bank[lo+k],x,choices,end))
                keys=['solved','forced_written_wrong','skipped_forced','none_forced']
                assert sum(total[k] for k in keys)==len(lookup)==4*len(bank)
                row=dict(arm=a,seed=seed,n=n,attempts=len(lookup),decisions=total['eligible'],
                         fraction_forced=total['forced_share']/total['eligible'],
                         chose_forced=total['chose_forced']/total['eligible'],
                         **{k:total[k]/len(lookup) for k in keys})
                lines.append(row)
    write(dest,lines)
    for a in ARMS[:4]:
        r=[z for z in lines if z['n']==40 and z['arm']==a]
        print(name,a,*(f'{k} {mean(z[k] for z in r):.1%}' for k in ['fraction_forced','chose_forced']+keys))
if __name__=='__main__':main()
