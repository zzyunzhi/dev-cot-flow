"""Post-training comparisons on saved 2-SAT panels. No changes to any model.
Run with the extracted 2-SAT reproduction archive as the sole argument.
"""
import csv,os,json,sys,random
from statistics import mean,median
from pathlib import Path
output=Path.cwd()
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
os.chdir(root)
from evaluate import sample,get,MODE,SEEDS,inputs,torch
from logic import Formula
from analyze import read,write
F=json.loads(Path('formulas.json').read_text())
def unit(c,n,rng):
    # A literal is represented by a pair (variable, value). Assign every unit first.
    forces=[[] for _ in range(2*n)]
    for i,j,a,b in c:
        forces[2*i+a].append(2*j+1-b)
        forces[2*j+b].append(2*i+1-a)
    def attempt():
        queue=[0]
        board=[-1]*n
        init=None
        while True:
            while queue:
                v=queue.pop()
                i,b=divmod(v,2)
                if board[i]!=-1:
                    if board[i]!=b:
                        assert init is not None
                        return 0,init
                    continue
                board[i]=b
                queue.extend(forces[v])
            free=[k for k,x in enumerate(board) if x<0]
            if init is None:init=n-1-len(free)
            if not free:
                assert all(board[i]!=a or board[j]!=b for i,j,a,b in c)
                return 1,init
            queue.append(2*rng.choice(free)+rng.randrange(2))
    trials=[attempt() for _ in range(1024)]
    assert len(set(t[1] for t in trials))==1
    return trials[0][1],sum(t[0] for t in trials)
def control():
    rows=[]
    for n,d in ((40,'dense'),(24,'dense'),(40,'sparse'),(24,'sparse')):
        rng=random.Random(649308)
        for i,c in enumerate(F[str(n)][d]):
            forced,wins=unit(c,n,rng)
            assert forced==Formula(n,c).propagate(0,1).bit_count()-1
            rows.append(dict(n=n,density=d,instance=i,forced_by_pin=forced,wins=wins,trials=1024))
        subset=[r for r in rows if (r['n'],r['density'])==(n,d)]
        print(n,d,len(subset),'median',median(r['forced_by_pin'] for r in subset),'win',mean(r['wins']/1024 for r in subset),flush=True)
    write(output/'unit-random.csv',rows)

@torch.inference_mode()
def edits(n,d,arm,seed):
    # Vary both signs while holding the formula outside one edge, the state, the clock,
    # the variable and the checkpoint fixed. Retain only jointly feasible pairs.
    examples=F[str(n)][d]
    records=[]
    for g,c in enumerate(examples):
        for p,(i,j,_,_) in enumerate(c):
            if i!=0:continue
            f=Formula(n,c[:p]+c[p+1:])
            if not all(f.possible(1|(1<<(2*j+b))) for b in (0,1)):continue
            variants=[c[:p]+[[0,j,a,b]]+c[p+1:] for a in (0,1) for b in (0,1)]
            assert all(Formula(n,x).scc_ok() for x in variants)
            records.append((g,j,variants))
    net=get(arm,seed,2400)
    # First clock event on [0,1] given n-1 arrivals has mean 1/n.
    for lo in range(0,len(records),24):
        subset=records[lo:lo+24]
        rows=torch.tensor([v for _,_,vs in subset for v in vs])
        board=torch.full((len(rows),n),2,dtype=torch.long);board[:,0]=0
        a=inputs(rows,n)
        site,logit=net(a,board,torch.full((len(rows),),1/n),board==2)
        site=site.exp().view(len(subset),2,2,n)
        prob=logit.softmax(-1).view(len(subset),2,2,n,2)
        for z,(g,j,_) in enumerate(subset):
            v=prob[z,:,:,j]
            dist=site[z,:,:,j]
            # a=0 (active) means x_0=0 forces x_j=1-b. For a=1 the clause is satisfied.
            yield dict(n=n,density=d,arm=arm,seed=seed,instance=g,variable=j,
                d_active=float(dist[0].mean()),d_inactive=float(dist[1].mean()),
                right_active=float((v[0,0,1]+v[0,1,0])/2),right_inactive=float((v[1,0,1]+v[1,1,0])/2),
                tracks_active=int(v[0,0,1]>.5 and v[0,1,0]>.5),tracks_inactive=int(v[1,0,1]>.5 and v[1,1,0]>.5),
                joint_active=float((v[0,0,1]*dist[0,0]+v[0,1,0]*dist[0,1])/2))
def path(arm,seed,rep):
    n=40
    c=F['40']['dense']
    e=torch.tensor(c)
    key=70000000+1900000*seed+30000*n+rep*100
    win,x,sites,d,b=sample(get(arm,seed,2400),'order',e,n,key,True)
    sites=torch.stack(sites,1).tolist()
    D=torch.stack(d,1).tolist();B=torch.stack(b,1).tolist()
    ar=read(f'scores/{arm}-{seed}/ar.csv')
    for g,boards in enumerate(x.tolist()):
        r=next(z for z in ar if int(z['n'])==n and int(z['graph'])==g and int(z['rep'])==rep)
        assert (r['outcome']=='solved')==bool(win[g])
        f=Formula(n,c[g])
        initiated=f.propagate(0,1).bit_count()-1
        exact=1
        steps=0
        for j in range(int(r['first_dead'] or n-1)):
            prev=boards[j]
            forced=f.forces(prev)
            ids=[i for i,k in enumerate(prev) if k==2 and forced[i]]
            assert all(forced[i] in (1,2) for i in ids)
            if not ids:break
            idx=sites[g][j]
            decision=int(idx in ids and boards[j+1][idx]==2-forced[idx])
            steps+=decision
            if not decision:exact=0;break
        assert not exact or steps==initiated
        yield dict(arm=arm,seed=seed,graph=g,rep=rep,forced_by_pin=initiated,first_forced_correct=steps,full_cascade=exact)
def summaries():
    records=[]
    traces=[]
    for a in ('order-grpo','order-ac'):
        for s in SEEDS:
            for n in (24,40):
                for d in ('dense','sparse'):
                    records.extend(edits(n,d,a,s))
            for rep in range(4):traces.extend(path(a,s,rep))
        for n in (24,40):
            for d in ('dense','sparse'):
                R=[r for r in records if r['arm']==a and r['n']==n and r['density']==d]
                print(a,n,d,'pairs',len(R)//3,'formulas',len(set(x['instance'] for x in R)),*[f"{k} {mean(r[k] for r in R):.2%}" for k in list(R[0])[6:]],flush=True)
        for threshold in (1,5,10):
            z=[x for x in traces if x['arm']==a and x['forced_by_pin']>=threshold]
            print(a,threshold,len(z),'first',mean(x['first_forced_correct']>0 for x in z),'first5',mean(x['first_forced_correct']>=5 for x in z),'complete',mean(x['full_cascade'] for x in z),flush=True)
    write(output/'unit-sign-test.csv',records);write(output/'unit-cascade.csv',traces)
if __name__=='__main__':control();summaries()
