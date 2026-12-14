"""Bounded CPU jobs. No other training directory is accessed."""
import os,sys,time,subprocess
from pathlib import Path
from collections import deque
def main(workers):
    Path('runs').mkdir(exist_ok=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    # Start one of every configuration before a second training seed.
    todo=deque((task,rule,seed) for seed in (11,23,47) for rule in ('order','fixed','nar') for task in ('sat','sum','sudoku'))
    active={}
    while active or todo:
        for pair,p in list(active.items()):
            if p.poll() is not None:
                if p.returncode!=0:print('failed',*pair,p.returncode,flush=True)
                else:print('done',*pair,flush=True)
                del active[pair]
        while todo and len(active)<workers:
            task,rule,s=todo.popleft()
            path=Path('runs')/f'{task}-{rule}-{s}'
            if Path(f'{path}-2400.pt').exists():continue
            print('start',task,rule,s,flush=True)
            with open(f'{path}.log','x') as log:
                active[task,rule,s]=subprocess.Popen([sys.executable,'-B','fit.py',task,rule,str(s)],env=env,stdout=log,stderr=subprocess.STDOUT)
        if active:time.sleep(4)
    assert len(list(Path('runs').glob('*-2400.pt')))==27
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 7)
