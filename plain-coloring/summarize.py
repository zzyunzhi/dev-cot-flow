"""Summarize per-graph success counts and training logs."""
from analysis import *
def summarize():
    seeds=[];training=[];groups=defaultdict(list)
    for m,s in product(MODES,SEEDS):
        t=rows(root/f'runs/base/{m}-{s}.csv')
        for n in (6,9,12,15):
            log=[x for x in t if int(x['n'])==n]
            assert len(log)==600
            training.append(dict(policy=m,seed=s,n=n,success_last_100=mean(int(r['wins'])/64 for r in log[-100:])))
        for split in ['val','test','new']+(['heat'] if m=='flow' else []):
            for r in data(m,'base',s,split):
                key=(m,split,r['n'],r['density'],r['calls'])
                p=dict(policy=m,split=split,n=r['n'],density=r['density'],calls=r['calls'],seed=s,pass1=success(r),pass4=int(r['pass4'])/r['graphs'] if r['pass4'] else None)
                seeds.append(p)
                groups[key].append(p)
    summary=[]
    for key,rr in groups.items():
        assert tuple(t['seed'] for t in rr)==SEEDS
        y=[t['pass1'] for t in rr]
        q=dict(zip(['policy','split','n','density','calls'],key))
        summary.append(dict(q,pass1=mean(y),sd=stdev(y),minimum=min(y),maximum=max(y),pass4=mean(t['pass4'] for t in rr) if rr[0]['pass4']!=None else None))
    write(root/'results.csv',summary)
    write(root/'seeds.csv',seeds)
    write(root/'training.csv',training)
if __name__=='__main__':summarize()
