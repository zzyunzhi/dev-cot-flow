"""Score final states. No extra inference calls, no best-of selection."""
import csv,time,sys
from net import *
def write(path,rows):
    p=Path(path)
    with open(p.with_suffix('.tmp'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    p.with_suffix('.tmp').replace(p)
def read(p):
    with open(p,newline='') as f:return list(csv.DictReader(f))
def satisfiable(n,c):
    def dfs(assign):
        cnt=[0]*(2*n)
        for clause in c:
            todo=[]
            for v in clause:
                if assign&(1<<(v^1)):break
                if not assign&(1<<v):todo.append(v)
            else:
                if not todo:return False
                if len(todo)==1:return dfs(assign|(1<<(todo[0]^1)))
                for v in todo:cnt[v]+=1
        if not max(cnt):return True
        v=max(range(2*n),key=cnt.__getitem__)
        return dfs(assign|(1<<(v^1))) or dfs(assign|(1<<v))
    return dfs(0)
def build():
    data={k:{} for k in TASKS}
    for n in (12,16):
        r=random.Random(20261000+n)
        out=[]
        while len(out)<128:
            x=sat(n,r)
            if satisfiable(n,x):out.append(x)
        data['sat'][f'random-{n}']=(n,out)
    for n in (8,16,20,24,32,40):
        for m in (15,127):
            r=random.Random(40110000+n+100*m)
            out=[]
            while len(out)<256:
                x=subset(n,r,m)
                if x not in out:out.append(x)
            data['sum'][f'weights{m}-{n}']=(n,out)
    for n in (4,8,12,16,24,32,40,48,54):
        r=random.Random(20461000+n)
        data['sudoku'][f'hidden-{n}']=(n,[sudoku(n,r,0,i) for i in range(128)])
    Path('eval.json').write_text(json.dumps(data,separators=(',',':')))
@lru_cache(None)
def panels(task):
    d=json.loads(Path('eval.json').read_text())[task]
    if task=='sat':
        for n,m in ((20,91),(50,218)):
            label=f'uf{n}-{m}'
            d[label]=(n,read_satlib(label+'.tar.gz',n,m))
    return d
VAL=dict(sat='random-12',sum='weights15-16',sudoku='hidden-12')
def get(task,rule,seed,j):
    d=torch.load(f'runs/{task}-{rule}-{seed}-{j}.pt',weights_only=True,map_location='cpu')
    assert (d['task'],d['rule'],d['seed'],d['batch'])==(task,rule,seed,j)
    net=Model(task,rule,seed)
    net.load_state_dict(d['actor'])
    assert all(p.isfinite().all() for p in net.parameters())
    return net.eval()
@torch.inference_mode()
def evaluate(task,rule,seed,j):
    p=Path(f'scores/{task}-{rule}-{seed}-{j}.csv')
    if p.exists():return
    t=time.monotonic()
    net=get(task,rule,seed,j)
    out=[]
    for idx,(label,(n,examples)) in enumerate(panels(task).items()):
        if j<STEPS and label!=VAL[task]:continue
        # One attempt per SATLIB formula, four on all smaller synthetic panels.
        repeats=1 if label.startswith('uf') else 4
        for r in range(repeats):
            for lo in range(0,len(examples),64):
                rows=examples[lo:lo+64]
                seed0=30000000+seed*2000000+idx*50000+5000*r+lo
                won,x=play(net,prepare(task,n,rows),n,seed0,1)
                for k,(v,ok) in enumerate(zip(x.tolist(),won[:,0].tolist())):
                    out.append(dict(panel=label,n=n,rep=r,index=lo+k,solved=int(ok),assignment=''.join(map(str,v))))
    write(p,out)
    if j==STEPS:print(task,rule,seed,len(out),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    if 'build' in sys.argv:
        build()
    else:
        Path('scores').mkdir(exist_ok=True)
        todo=[(task,rule,s,j) for j in range(400,STEPS+1,400) for s in SEEDS for task in TASKS for rule in RULES]
        if len(sys.argv)>1:todo=todo[int(sys.argv[1])::2]
        while todo:
            for a in todo.copy():
                p=Path('runs')/('{}-{}-{}-{}.pt'.format(*a))
                if p.exists():
                    evaluate(*a)
                    todo.remove(a)
                    break
            else:time.sleep(6)
