"""Check published results against independent replays, then build per-seed and paired summaries."""
from summarize import read,write,measures,SEEDS,MAIN
from pathlib import Path
import numpy as np
def allrows(pattern):
    return [r for p in sorted(Path('runs').glob(pattern)) for r in read(p)]
def pick(rows,**key):
    return [r for r in rows if all(r[k]==str(v) for k,v in key.items())]
def rate(a,field,k=1):
    return sum(int(r[field]) for r in a)*k/sum(int(r['trials']) for r in a)
def ratio(a,field,total):
    return sum(int(r[field]) for r in a)/sum(int(r[total]) for r in a)
def bygraph(a,field,k=1):
    rows=[[] for i in range(max(int(r['graph']) for r in a)+1)]
    for r in a:rows[int(r['graph'])].append(k*int(r[field])/int(r['trials']))
    assert len(rows) in (48,96) and len(set(map(len,rows)))==1
    return np.mean(rows,axis=1)
paired=[]
def pair(name,n,x,y):
    d=x-y
    assert len(d)==(96 if n==24 else 48)
    z=np.random.default_rng(609241).choice(d,(10000,len(d))).mean(axis=1)
    lo,hi=np.percentile(z,[2.5,97.5])
    paired.append(dict(comparison=name,n=n,first=x.mean(),second=y.mean(),difference=d.mean(),lower=lo,upper=hi))
    print(name,n,' '.join(f'{100*v:.2f}' for v in (x.mean(),y.mean(),d.mean(),lo,hi)))

def main():
    logs=[read(f'original/scratch-{s}.csv') for s in SEEDS]
    assert all(len(a)==2400 for a in logs)
    assert max(float(r['maxerr']) for a in logs for r in a)<.000018
    assert sum(int(r['mixed']) for a in logs for r in a[-1000:])==1531
    old=read('site-crossover.csv')
    for s in SEEDS:
        prior=pick(read(f'original/eval-order-{s}-2400-bridge-24.csv'),panel='dense')
        cross=pick(old,site=s,color=s)
        assert len(prior)==len(cross)==96
        assert all(a[k]==b[k] for a,b in zip(prior,cross) for k in ('graph','wins','pass4'))
        for m in MAIN:
            p=f'eval-{m}-{s}-2400-bridge-40.csv'
            assert read('original/'+p)==read('runs/'+p)
    swaps=allrows('swap-*.csv')
    ss=[]
    for n in (24,40):
        for c in (11,23):
            for site in (11,23):
                a=pick(swaps,n=n,site=site,color=c)
                assert len(a)==(96 if n==24 else 48)
                ss.append(dict(n=n,site=site,color=c,pass1=rate(a,'wins'),pass4=rate(a,'pass4',4),
                               conflict_with_option=rate(a,'conflict_with_option'),no_legal_option=rate(a,'no_legal_option')))
            pair(f'site23_minus_site11_color{c}_pass4',n,*[bygraph(pick(swaps,n=n,site=i,color=c),'pass4',4) for i in [23,11]])
    write('selector.csv',ss)
    drafts=allrows('draft-*.csv')
    sym=allrows('symbols-*.csv')
    for s in SEEDS:
        a=pick(sym,n=24,mode='original',seed=s)
        b=pick(drafts,mode='own',seed=s)
        assert all(u['wins']==v['wins'] for u,v in zip(a,b)) and len(a)==len(b)==96
    for mode in ('different_graph','permuted_vertices'):
        pair(mode+'_minus_own_pass1',24,*[bygraph(pick(drafts,mode=m),'wins') for m in [mode,'own']])
    sy=[]
    for n in (6,24):
        for s in ['all',*SEEDS]:
            a=pick(sym,n=n) if s=='all' else pick(sym,n=n,seed=s)
            u,v=[pick(a,mode=k) for k in ('original','other_graph_same_draws')]
            sy.append(dict(n=n,seed=s,original=rate(u,'wins'),other_graph=rate(v,'wins'),changed=ratio(v,'changed','total'),
                           boards_changed=rate(v,'boards_changed'),**{f'frequency{i}':ratio(u,f'symbol{i}','total') for i in range(3)}))
    write('symbols.csv',sy)
    print(sy[4])
    pair('different_graph_same_draws_minus_own_pass1',24,*[bygraph(pick(sym,n=24,mode=m),'wins') for m in ('other_graph_same_draws','original')])
    base=read('clock-matrix.csv')
    out=[dict(n=24,**r) for r in base if r['train']==r['test'] or (r['train'],r['test'])==('bridge','mean')]
    forty=allrows('eval-*.csv')
    timing=allrows('timing/eval-*.csv')
    for m in MAIN+['scratch']:
        for tag in ('sparse','dense'):
            for train,test in [('mean','mean'),('bridge','bridge'),('deadline','deadline'),('bridge','mean')]:
                if m=='scratch' and (train,test)!=('bridge','bridge'):continue
                group=pick(forty if train==test else timing,policy=m,panel=tag,clock=test)
                assert len(group)==3*48
                for s in ['all',*SEEDS]:
                    rows=group if s=='all' else pick(group,seed=s)
                    assert len(rows)==(144 if s=='all' else 48)
                    out.append(dict(n=40,policy=m,train=train,test=test,panel=tag,seed=s,**measures(rows)))
                if tag=='dense' and m!='scratch':
                    rows=pick(forty,policy=m,panel=tag,clock='mean')
                    if train=='bridge':pair(m+'_random_training_test_'+test+'_minus_deterministic_pass4',40,bygraph(group,'pass4',4),bygraph(rows,'pass4',4))
    for p in ('sparse','dense'):
        v=pick(forty,panel=p,clock='bridge')
        pair(p+'_learned_minus_flow_pass4',40,*[bygraph(pick(v,policy=m),'pass4',4) for m in ('order','flow')])
        pair(p+'_scratch2_minus_fixed4',40,bygraph(pick(v,policy='scratch'),'pass2',2),bygraph(pick(v,policy='fixed'),'pass4',4))
    write('transfer.csv',out)
    write('differences.csv',paired)
    for tag in ('sparse','dense'):
        for a,b in [('mean','mean'),('bridge','bridge'),('deadline','deadline'),('bridge','mean')]:
            print('40',tag,a,b,[round(100*r['pass4'],2) for r in pick40(out,tag,a,b)])
def pick40(out,tag,a,b):
    return [r for r in out if r['n']==40 and r['panel']==tag and r['train']==a and r['test']==b and r['seed']=='all' and r['policy']!='scratch']
if __name__=='__main__':main()
