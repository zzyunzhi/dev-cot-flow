"""Create all nine independent fits from batch zero."""
from concurrent.futures import ThreadPoolExecutor
from analysis import ARCH,MODES,SEEDS,root
from itertools import product
import os,sys,subprocess
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
def run(job):
    mode,variant,seed=job
    subprocess.run([sys.executable,'-B','mixed.py',mode,str(seed),variant],env=env,cwd=root,check=True)
if __name__=='__main__':
    if (root/'runs').exists():raise RuntimeError('Use an empty training directory with only the source and graph panels.')
    with ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 1) as p:
        list(p.map(run,product(MODES,ARCH,SEEDS)))
