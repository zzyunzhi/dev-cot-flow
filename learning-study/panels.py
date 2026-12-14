"""Sample a new 40-vertex panel and audit the unscreened training bank."""
import random,itertools,json
from pathlib import Path
from fresh import colorable
from train import bank
import numpy as np

def build():
    rng=random.Random(893736391)
    n=40
    pairs=list(itertools.combinations(range(n),2))
    out={}; seen=set()
    for tag,m in [('sparse',53),('dense',92)]:
        out[tag]=[]
        count=0
        while len(out[tag])<48:
            edges=tuple(sorted(rng.sample(pairs,m)));count+=1
            if edges in seen or not colorable(n,edges):continue
            seen.add(edges)
            out[tag].append([len(out[tag]),n,edges])
        print(tag,len(out[tag]),count)
    Path('forty.json').write_text(json.dumps(out,separators=(',',':')))

if __name__=='__main__':
    build()
    can=np.array([colorable(6,e) for e in bank().tolist()])
    print('Colorable in training bank',can.sum(),len(can))
    for s in (11,23,47):
        rows=np.random.default_rng(409100+s).integers(len(can),size=(4800,8))
        print('colorable in first and second half',s,can[rows[:2400]].sum(),can[rows[2400:]].sum())
