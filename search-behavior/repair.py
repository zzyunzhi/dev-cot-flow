"""Post-hoc editor diagnostic. Replay the same draws and check every endpoint."""
from score import *
from summarize import read,write,aggregate,label
from statistics import mean

def record(arm,s):
    original=read(f'scores/{arm}-{s}/edit.csv')
    index={(int(r['n']),int(r['graph']),int(r['rep'])):r for r in original}
    model=load(arm,s)
    logs=[]
    for n,file in PANELS['original']:
        edges=torch.tensor([g[2] for g in json.loads(Path(file).read_text())['dense']])
        for rep in range(4):
            key=OFFSET['original']+1900000*s+30000*n+rep*100
            for lo in range(0,len(edges),48):
                e=edges[lo:lo+48]
                win,boards,_,_,_=trace(model,'flow',e,n,key+lo,False)
                left,right=e.unbind(-1)
                broken=boards.gather(2,left[:,None,:].expand(-1,n,-1))==boards.gather(2,right[:,None,:].expand(-1,n,-1))
                counts=broken.sum(-1)
                for i in range(len(e)):
                    r=index[n,lo+i,rep]
                    c=counts[i]
                    assert int(win[i])==int(r['valid']) and int(c[-1])==int(r['last_conflicts'])
                    assert int((c==0).any())==int(r['ever'])
                    # First pre-action board with exactly one bad edge and no earlier solution.
                    idx=torch.where((c[:-1]==1)&(c[:-1].cummin(0).values>0))[0]
                    result='ineligible'
                    t=''
                    if len(idx):
                        t=int(idx[0])
                        if c[t+1]==0:result='solved'
                        elif (broken[i,t]&broken[i,t+1]).any():result='same_edge_still_bad'
                        else:result='replaced'
                    logs.append(dict(policy='editor',estimator=label(arm).split('-')[1],seed=s,n=n,graph=lo+i,rep=rep,
                                     min_conflicts=int(c.min()),valid=int(win[i]),first_one=t,next_board=result))
    return logs

if __name__=='__main__':
    logs=[];summary=[]
    for a in ('group2','critic2'):
        for s in SEEDS:
            z=record(a,s)
            logs.extend(z)
            for n in (24,40):
                block=[r for r in z if r['n']==n]
                elig=[r for r in block if r['next_board']!='ineligible']
                report=dict(policy='editor',estimator=label(a).split('-')[1],seed=s,n=n,
                        min_one=mean(r['min_conflicts']==1 for r in block),
                        min_two_plus=mean(r['min_conflicts']>=2 for r in block),eligible=len(elig),
                        solved_next=mean(r['next_board']=='solved' for r in elig),
                        still_bad=mean(r['next_board']=='same_edge_still_bad' for r in elig),
                        replaced=mean(r['next_board']=='replaced' for r in elig))
                summary.append(report)
            print(a,s,'verified',len(z),'attempts',flush=True)
    write('repair-trajectories.csv',logs)
    write('repair-by-seed.csv',summary)
    write('repair.csv',aggregate(summary,['policy','estimator','n']))
