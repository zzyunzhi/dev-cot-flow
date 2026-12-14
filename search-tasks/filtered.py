"""Conservatively exclude shared four-blank input patterns across every policy and seed."""
from pathlib import Path
from statistics import mean
import csv
def read(name):
    with open(name,newline='') as f:return list(csv.DictReader(f))
matched={int(q['index']) for q in read('split-index.csv') if q['blanks']=='4' and q['any_blank_order_and_digit_permutation']=='1'}
print('4-blank test indices excluded for all seeds:',sorted(matched))
clean=[]
for rule in ['fixed','order','nar']:
    for seed in [11,23,47]:
        rows=read(f'scores/sudoku-{rule}-{seed}-2400.csv')
        draw=[r for r in rows if r['panel']=='hidden-4']
        keep=[r for r in draw if int(r['index']) not in matched]
        assert len(keep)==4*(128-len(matched))
        clean.append(dict(rule=rule,seed=seed,kept_instances=len(keep)//4,original=mean(int(q['solved']) for q in draw),filtered=mean(int(q['solved']) for q in keep)))
    p,q=[mean(r[k] for r in clean[-3:]) for k in ('original','filtered')]
    print(rule,f'{p:.4%}',f'{q:.4%}',f'{100*(q-p):.4f} points')
with open('filtered-sudoku.csv','w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(clean[0]))
    writer.writeheader();writer.writerows(clean)
