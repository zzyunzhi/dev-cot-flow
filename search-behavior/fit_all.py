"""Train every cell independently. Reusing the directory only skips completed files."""
import os,sys,time,subprocess
from pathlib import Path
from collections import deque
def checkpoint(a,s):
    return Path(f'runs/{a}-{s}-2400.pt')
def main(ar_only):
    Path('runs').mkdir(exist_ok=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    seeds=(11,23,47)
    flow=[(a,s) for s in seeds for a in ('group2','critic2')]
    todo=deque([(a,s) for a in ('order-grpo','fixed-grpo','order-ac','fixed-ac') for s in seeds])
    if not ar_only:todo.extendleft(flow)
    active={}
    while todo or active:
        for pair,p in list(active.items()):
            if p.poll() is not None:
                if p.returncode!=0:raise RuntimeError(pair)
                print('done',*pair,flush=True)
                del active[pair]
        external=sum(not checkpoint(*q).exists() for q in flow) if ar_only else 0
        while todo and len(active)+external<6:
            a,s=todo.popleft()
            if checkpoint(a,s).exists():continue
            runner='credit.py' if (a,s) in flow else 'ar.py'
            print('starting',a,s,flush=True)
            with open(f'runs/{a}-{s}.log','x') as f:
                active[a,s]=subprocess.Popen([sys.executable,'-B',runner,a,str(s)],stdout=f,stderr=subprocess.STDOUT,env=env)
        if todo or active:time.sleep(5)
if __name__=='__main__':main('--ar-after-flow' in sys.argv)
