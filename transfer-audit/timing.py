"""Use mean timestamps for actors trained with random timestamps."""
from pathlib import Path
import evaluate as ev
import sys
if __name__=='__main__':
    s=int(sys.argv[1])
    nets={m:ev.model(m,s,2400) for m in ('fixed','order','flow')}
    ev.RUN=Path('runs/timing')
    ev.RUN.mkdir(exist_ok=True)
    for m in ('fixed','order','flow'):
        ev.test(nets[m],m,s,2400,'mean',40)
        print('frozen at mean times',m,s)
