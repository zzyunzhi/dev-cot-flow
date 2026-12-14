"""Offline test. Compare actual order, legal options, and first lost continuation."""
import torch,numpy as np,csv,collections
from measure import DATA
from train import SEEDS,RUN
def answers(e):
    adj=[set() for _ in range(24)]
    for i,j in e:adj[i].add(j);adj[j].add(i)
    x=[0]+[-1]*23
    out=[]
    def rec(left):
        if not left:out.append(tuple(x));return
        i=max(left,key=lambda v:(len({x[j] for j in adj[v] if x[j]>=0}),len(adj[v]),-v))
        used={x[j] for j in adj[i]}
        for c in range(3):
            if c in used:continue
            x[i]=c;rec(left-{i});x[i]=-1
    rec(set(range(1,24)))
    assert out
    return np.array(out),adj

def probe():
    records={}
    for model in ('fixed','order-learned','order-fixed','order-uniform'):
        for s in SEEDS:
            x,v=torch.load(RUN/f'path-{model}-{s}.pt',weights_only=True)
            assert (x[:,0]==0).all() and (x<3).all() and (v.sort(1).values==torch.arange(1,24)).all()
            records[model,s]=x.reshape(96,16,24).numpy(),v.reshape(96,16,23).numpy()
    with open('paths.csv','w') as f:
        w=csv.writer(f)
        w.writerow('graph seed model trial first_loss immediate alive4 alive8 forced_available forced_chosen uniform_chance forced_early chosen_early uniform_early'.split())
        for q,(_,n,e) in enumerate(DATA['dense']):
            sols,adj=answers(e)
            for (model,s),(boards,inds) in records.items():
                for b,(x,v) in enumerate(zip(boards[q],inds[q])):
                    agree=(sols[:,v]==x[v])
                    j=int(agree.cumprod(1).sum(1).max())+1
                    assert (j==24)==all(x[i]!=x[k] for i,k in e)
                    used=[set() for _ in range(n)]
                    for i in adj[0]:used[i].add(0)
                    av=ch=av4=ch4=clash=0
                    un=un4=0.
                    for k,i in enumerate(v,1):
                        # Before each action up to and including the first lost continuation.
                        forced=sum(len(used[h])==2 for h in v[k-1:])
                        if forced and forced<24-k:
                            av+=1;ch+=int(len(used[i])==2);un+=forced/(24-k)
                            if k<=4:av4+=1;ch4+=int(len(used[i])==2);un4+=forced/(24-k)
                        if k==j:
                            clash=int(x[i] in used[i]);break
                        for h in adj[i]:used[h].add(x[i])
                    w.writerow([q,s,model,b,j,clash,int(j>4),int(j>8),av,ch,un,av4,ch4,un4])
if __name__=='__main__':probe()
