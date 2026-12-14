"""Aggregate all checkpoint and extra-budget measurements by training seed."""
from summarize import *
def main():
    points=[]
    sweep=[]
    final=read('performance-by-seed.csv')
    for a in ARMS:
        policy,estimator=label(a).split('-')
        for s in SEEDS:
            info=dict(policy=policy,estimator=estimator,seed=s)
            for j in range(400,2401,400):
                if j==2400:
                    r,=[r for r in final if (r['policy'],r['estimator'],int(r['seed']))==(policy,estimator,s)]
                    value=float(r['validation'])
                else:
                    data=read(f'extra/{a}-{s}-{j}.csv')
                    assert len(data)==6
                    assert all((r['arm'],int(r['seed']),int(r['batch']),int(r['trials']))==(a,s,j,96) for r in data)
                    value=mean(int(r['valid'])/96 for r in data)
                points.append(dict(**info,batch=j,validation=value))
            if policy=='editor':
                runs=read(f'extra/{a}-{s}-2400.csv')
                assert len(runs)==56
                for r in runs:
                    n,k,v,m=[int(r[t]) for t in ('n','calls','valid','trials')]
                    assert len(r['outcomes'])==m and sum(map(int,r['outcomes']))==v
                    assert m==(96 if n==24 else 48)
                    sweep.append(dict(**info,n=n,calls=k,success=v/m))
    write('validation-by-seed.csv',points)
    write('editor-budgets-by-seed.csv',sweep)
    write('editor-budgets.csv',aggregate(sweep,['policy','estimator','n','calls']))
    for est in ('grpo','ac'):
        for n in (24,40):
            rates=[(r['calls'],round(100*r['success'],1)) for r in aggregate(sweep,['policy','estimator','n','calls']) if (r['estimator'],r['n'])==(est,n)]
            print(est,n,rates)
if __name__=='__main__':main()
