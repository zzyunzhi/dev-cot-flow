"""Classify first irreversible errors exactly. The solver only sees recorded trajectories."""
import sys,csv,torch
from functools import lru_cache
from compare import DATA
from train import SEEDS

def auditor(edges,n):
    adj=[set() for _ in range(n)]
    for u,v in edges:adj[u].add(v);adj[v].add(u)
    allnodes=set(range(n))
    def feasible(prefix,nodes,collect=None):
        x=list(prefix)+[-1]*(n-len(prefix))
        if any(x[i]>=0 and x[i]==x[j] for i in nodes for j in adj[i]&nodes):return False
        def dfs(left):
            if not left:
                if collect is not None:
                    for j in range(1,n+1):collect.add(tuple(x[:j]))
                return True
            i=max(left,key=lambda v:(len({x[u] for u in adj[v]&nodes if x[u]>=0}),len(adj[v]),-v))
            used={x[u] for u in adj[i]&nodes}
            found=False
            for c in range(3):
                if c in used:continue
                x[i]=c
                if dfs(left-{i}):
                    found=True
                    if collect is None:return True
                x[i]=-1
            return found
        return dfs(nodes-set(range(len(prefix))))
    ok=set()
    assert feasible((0,),allnodes,ok)
    @lru_cache(None)
    def witness(prefix):
        # Minimum graph radius giving an infeasible induced instance, centred at the new vertex.
        j=len(prefix)-1
        ball={j};radius=0
        while feasible(prefix,ball):
            new=ball.union(*(adj[i] for i in ball))
            assert len(new)>len(ball)
            ball=new;radius+=1
        # Earliest impossible induced subgraph in the original vertex order.
        first=j
        while feasible(prefix,set(range(first+1))):
            first+=1;assert first<n
        illegal=any(prefix[i]==prefix[j] for i in adj[j] if i<j)
        assert illegal==(first==j)
        return 'conflict' if illegal else 'dead_end',j,radius,first-j
    def classify(row):
        assert row[0]==0 and max(row)<3
        for j in range(1,n):
            p=tuple(row[:j+1])
            if p not in ok:return witness(p)
        return 'success',n-1,-1,-1
    classify.viable=ok
    return classify

def run():
    stored={(tr,m,s):torch.load(f'runs/states-{tr}-{m}-{s}.pt',weights_only=True).tolist()
               for tr in ('bridge','mean') for m in ('ar','entropy') for s in SEEDS}
    with open('reach.csv','w') as f:
        w=csv.writer(f);w.writerow('train model seed graph trial outcome write radius delay'.split())
        for g,(_,n,e) in enumerate(DATA['dense']):
            classify=auditor(e,n)
            for (tr,m,s),states in stored.items():
                for i,row in enumerate(states[g]):
                    w.writerow([tr,m,s,g,i,*classify(row)])
if __name__=='__main__':run()
