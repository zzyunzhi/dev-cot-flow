"""Score all nine final checkpoints in their training architecture."""
from measure import MODES,SEEDS,evaluate
from concurrent.futures import ThreadPoolExecutor
import sys

def score(task):
    m,s=task
    for split in ('val','test','new')+(('heat',) if m=='flow' else ()):
        evaluate(m,'base',s,split)
    print(m,s,'complete',flush=True)

if __name__=='__main__':
    plan=[(m,s) for s in SEEDS for m in ('flow','fixed','order')]
    with ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 1) as workers:
        list(workers.map(score,plan))
