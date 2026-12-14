"""Exact feasibility for an already-written partial coloring. Used offline only."""
class Feasible:
    def __init__(self,n,edges):
        self.n=n
        adj=[0]*n
        for i,j in edges:
            adj[i]|=1<<j
            adj[j]|=1<<i
        self.adj=adj
        self.degree=[a.bit_count() for a in adj]
        self.rank=sorted(range(n),key=lambda i: -self.degree[i])
        self.cache={}
    def __call__(self,x):
        k=bytes(x)
        if k in self.cache:return self.cache[k]
        domains=[7]*self.n
        for i,c in enumerate(x):
            if c!=3:
                if not self.assign(domains,i,1<<c):
                    self.cache[k]=False
                    return False
        ok=self.solve(domains)
        self.cache[k]=ok
        return ok
    def assign(self,d,i,color):
        if not (d[i]&color):return False
        if d[i]==color:return True
        d[i]=color
        stack=[i]
        while stack:
            a=stack.pop()
            mask=self.adj[a]
            while mask:
                b=mask&-mask
                mask-=b
                j=b.bit_length()-1
                if d[j]&d[a]:
                    val=d[j]&~d[a]
                    if not val:return False
                    d[j]=val
                    if val&(val-1)==0:stack.append(j)
        return True
    def solve(self,d):
        target=None
        for i in self.rank:
            if d[i] in (3,5,6):
                target=i
                break
            if d[i]==7 and target is None:target=i
        if target is None:return True
        mask=d[target]
        while mask:
            c=mask&-mask
            mask-=c
            child=d.copy()
            if self.assign(child,target,c) and self.solve(child):return True
        return False
    def classify(self,trace,sites,success):
        # Feasibility along a write-once path is monotone.
        if success:return 'solved',self.n
        lo,hi=0,self.n-1
        while hi>lo+1:
            mid=(lo+hi)//2
            if self(trace[mid]):lo=mid
            else:hi=mid
        i=sites[lo]
        assert trace[lo][i]==3 and self(trace[lo]) and not self(trace[hi])
        conflict=any((self.adj[i]>>u)&1 and x==trace[hi][i] for u,x in enumerate(trace[lo]))
        return ('immediate' if conflict else 'legal_dead_end'),hi
    def selector_probe(self,trace,first_dead,selector,colors):
        for j in range(min(first_dead,self.n-1)):
            x=trace[j]
            blanks=[i for i,v in enumerate(x) if v==3]
            forced=[]
            for i in blanks:
                used={v for u,v in enumerate(x) if v<3 and (self.adj[i]>>u)&1}
                if len(used)==2:forced.append(i)
            if not 0<len(forced)<len(blanks):continue
            assert self(x)
            d=selector[j]
            risk={}
            for i in blanks:
                after=x.copy()
                loss=0.
                for c in range(3):
                    after[i]=c
                    if not self(after):loss+=colors[j][i][c]
                risk[i]=loss
            return [j,len(blanks),len(forced),sum(d[i] for i in forced),len(forced)/len(blanks),
                    sum(d[i]*risk[i] for i in blanks),sum(risk.values())/len(blanks)]
        return None
