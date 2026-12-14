"""One-shot, held-out hard Sudoku benchmark, grouped by the number of blanks."""
from measure import *
def hard():
    examples=Path('top95.txt').read_text().strip().splitlines()
    groups=defaultdict(list)
    assert len(set(examples))==len(examples)==95
    for i,txt in enumerate(examples):
        assert len(txt)==81
        puzzle=[-1 if c=='.' else int(c)-1 for c in txt]
        groups[puzzle.count(-1)].append((i,puzzle))
    return groups
def score(rule,seed):
    dest=Path(f'scores/hard-{rule}-{seed}.csv')
    if dest.exists():return
    net=get('sudoku',rule,seed,STEPS)
    rows=[]
    for k,instances in sorted(hard().items()):
        examples=[c for _,c in instances]
        batch=prepare('sudoku',k,examples)
        for r in range(4):
            won,x=play(net,batch,k,170000000+1900000*seed+200*k+r,1)
            for q,(i,_) in enumerate(instances):
                rows.append(dict(panel='top95',n=k,index=i,rep=r,solved=int(won[q,0]),assignment=''.join(map(str,x[q].tolist()))))
    write(dest,rows)
    print('top95',rule,seed,sum(r['solved'] for r in rows),len(rows),flush=True)
if __name__=='__main__':
    todo=[(r,s) for s in SEEDS for r in RULES]
    while todo:
        for r,s in todo.copy():
            if Path(f'runs/sudoku-{r}-{s}-{STEPS}.pt').exists():
                score(r,s)
                todo.remove((r,s))
                break
        else:time.sleep(12)
