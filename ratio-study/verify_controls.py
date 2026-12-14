"""Compare control reruns to the original §4.4 data in runs/ and scores/."""
from ratio_fit import SEEDS, OUT
from ratio_summary import read
from pathlib import Path
import torch

for s in SEEDS[:3]:
    control=OUT/f'joint-{s}'
    orig=Path('runs')/f'group2-{s}'
    actual=torch.load(control.with_suffix('.pt'),map_location='cpu',weights_only=True)['actor']
    prior=torch.load(Path(str(orig)+'-2400.pt'),map_location='cpu',weights_only=True)['actor']
    assert actual.keys()==prior.keys()
    assert all(torch.equal(actual[k],prior[k]) for k in prior)
    a,b=read(control.with_suffix('.csv')),read(orig.with_suffix('.csv'))
    assert len(a)==len(b)==2400
    assert all(x[k]==y[k] for x,y in zip(a,b) for k in ('batch','n','wins','mixed','digest'))
    results=read(control.with_suffix('.scores.csv'))
    archive=read(Path(f'scores/group2-{s}/scores.csv'))
    assert results == [r for r in archive if r['suite'] in ('validation','original','replication')]
    print(f'Seed {s}: identical final weights, graph digests, per-batch wins, mixed groups and all {sum(int(row["graphs"]) for row in results)} panel outcomes.')
