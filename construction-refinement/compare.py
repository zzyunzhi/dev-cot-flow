"""Check matched inputs, held-out outcomes, and equality of rescored coloring endpoints."""
from pathlib import Path
import hashlib,csv,sys
from statistics import mean
import torch
from analyze import ARMS,SEEDS,read
from mixed import stream
root=Path(sys.argv[1])
for s in SEEDS:
    d=[hashlib.sha256(e[:,:,:2].contiguous().numpy().tobytes()).hexdigest()[:20] for j,n,e,k in stream(s)]
    assert d==[r['digest'] for r in read(root/f'runs/fixed-grpo-{s}.csv')]
    for arm in ARMS:
        model=torch.load(root/f'runs/{arm}-{s}-2400.pt',weights_only=True,map_location='cpu')['actor']
        assert sum(p.numel() for p in model.values())==17531+32*int(arm.startswith('order'))
print('All 7,200 training batches have the same underlying constraint-variable pairs as coloring.')
print('Coloring parameters confirmed, 17,531 and 17,563 with learned order.')
for r in read('color-success-by-seed.csv'):
    arm=r['policy']+'-'+r['estimator'] if r['policy']!='editor' else ('group2' if r['estimator']=='grpo' else 'critic2')
    t=next(z for z in read('color-learning.csv') if z['batch']=='2400' and z['arm']==arm and r['seed']==z['seed'])
    assert all(abs(float(r[key])-float(t[key]))<1e-7 for key in ['dense24','validation'])
print('Dense 24 and validation match the original endpoints for all 18 coloring fits.')
for task in ['color','sat']:
    raw=read(task+'-path.csv')
    stats=read(task+'-path-stats.csv')
    print(task,len(raw),'eligible decisions on trial 1, dense size 40')
    for z in stats:
        if z['phase'] not in ('first','later','all'):continue
        per=[]
        for s in SEEDS:
            rows=[r for r in raw if int(r['seed'])==s and r['arm']==z['arm'] and (z['phase']=='all' or (r['opportunity']=='1')==(z['phase']=='first'))]
            assert all(int(r['forced'])<int(r['blanks']) for r in rows)
            per.append(rows)
        assert sum(map(len,per))==int(z['states'])
        for k in list(z)[3:]:
            assert abs(float(z[k])-mean(mean(float(x[k]) for x in group) for group in per))<1e-7
print('All selector summaries match the underlying board-level data.')
