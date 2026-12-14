"""Additional information controls on held-out problems. No labels used to train the models."""
from hard import *
from statistics import mean
import functools
def sat_unit(n,cs,rng,reps):
    # Each clause forbids one triple. If two literals are false, apply the third.
    inc=[[] for _ in range(2*n)]
    for a,b,c in cs:
        inc[a].append((b,c));inc[b].append((a,c));inc[c].append((a,b))
    def draw():
        x=[-1]*n
        stack=[]
        left=n
        while stack or left:
            if stack:v=stack.pop()
            else:v=rng.choice([2*k for k in range(n) if x[k]<0])+rng.randrange(2)
            i=v//2
            if x[i]!=-1:
                if x[i]!=v%2:return 0
                continue
            x[i]=v%2;left-=1
            for a,b in inc[v]:
                if x[a//2]==a%2:stack.append(b^1)
                elif x[b//2]==b%2:stack.append(a^1)
        assert all(any(x[q//2]!=q%2 for q in clause) for clause in cs)
        return 1
    return mean(draw() for _ in range(reps))
def subset_rates(n,ex):
    M,t,*w=ex
    counts=[1]+[0]*t
    for a in w:
        for j in range(t,a-1,-1):counts[j]+=counts[j-a]
    assert counts[t]>0
    left=t
    for a in sorted(w,reverse=True):
        if a<=left:left-=a
    return counts[t]/(1<<n),int(left==0)
def sudoku_mrv(n,c,rng,reps):
    init=[0]*27
    holes=[]
    for i,y in enumerate(c):
        a,b,k=i//9,9+i%9,18+3*(i//27)+i%9//3
        if y<0:holes.append((a,b,k))
        else:
            for j in (a,b,k):
                assert not (init[j]&(1<<y))
                init[j]|=1<<y
    def draw():
        mask=init.copy()
        remaining=holes.copy()
        while remaining:
            best=10;choices=[]
            for j,(a,b,k) in enumerate(remaining):
                avail=511^(mask[a]|mask[b]|mask[k])
                size=avail.bit_count()
                if size==0:return 0
                if size<best:best=size;choices=[]
                if size==best:choices.append((j,avail))
            j,v=rng.choice(choices)
            for _ in range(rng.randrange(best)):v&=v-1
            for i in remaining.pop(j):mask[i]|=v&-v
        assert mask==[511]*27
        return 1
    return mean(draw() for _ in range(reps))
def run():
    rows=[]
    rng=random.Random(419211)
    reps=128
    for t in TASKS:
        groups=list(panels(t).items())
        if t=='sudoku':
            hardset=dict(pair for pairs in hard().values() for pair in pairs)
            groups.append(('top95',(None,[hardset[i] for i in range(95)])))
        for label,(n,cases) in groups:
            group=[]
            for i,c in enumerate(cases):
                baseline=''
                if t=='sat':p=sat_unit(n,c,rng,reps)
                if t=='sudoku':p=sudoku_mrv(n,c,rng,reps)
                if t=='sum':baseline,p=subset_rates(n,c)
                group.append(dict(task=t,panel=label,index=i,heuristic=p,uniform=baseline))
            rows+=group
            print(label,len(cases),round(mean(r['heuristic'] for r in group)*100,2),round(mean(r['uniform'] for r in group)*100,2) if t=='sum' else '',flush=True)
    write('controls.csv',rows)
if __name__=='__main__':run()
