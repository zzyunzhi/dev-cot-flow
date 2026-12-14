"""Replay frozen policies in the extracted archives. Each child handles one domain and seed."""
import argparse, csv, json, os, sys, time, subprocess, concurrent.futures
from pathlib import Path
HERE=Path(__file__).resolve().parent
SEEDS=(11,23,47)
ARMS=('group2','critic2','order-grpo','order-ac','fixed-grpo','fixed-ac')
THREADS=('OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS')
for v in THREADS: os.environ[v]='1'
def run_child(archive,task,seed,density):
    os.chdir(archive)
    sys.path.insert(0,str(archive))
    import torch
    from bridge import schedule
    from train import inputs, draw, check
    torch.set_num_threads(1)
    if task=='color':
        from score import load
        from measure import panel
        K=3
    else:
        from evaluate import get
        formulas=json.loads(Path('formulas.json').read_text())
        K=2

    @torch.inference_mode()
    def run(net,kind,edges,n,steps,key):
        # Same sampling stream and draw shapes as measure.trial and evaluate.sample.
        # Longer refinement changes the time dimension only. No trace logging.
        size=len(edges)
        rel=inputs(edges,n)
        t=schedule('random',size,steps,key)
        gen=torch.Generator().manual_seed(key)
        x=torch.randint(K,(size,n),generator=gen)
        if kind!='refine':
            assert steps==n-1
            x.fill_(K)
        x[:,0]=0
        u=torch.rand(steps,size,n-1,generator=gen)
        if kind=='order':
            site_u=torch.rand(steps,size,generator=torch.Generator().manual_seed(key+500000000))
        row=torch.arange(size)
        for j in range(steps):
            if kind=='refine':
                lp=net(rel,x,t[:,j])
                assert (lp.exp().sum(-1)-1).abs().max()<1.e-4
                x[:,1:]=draw(lp,u[j])
            elif kind=='fixed':
                lp=net(rel,x,t[:,j],vertex=j+1)[:,0].log_softmax(-1)
                x[:,j+1]=draw(lp,u[j,:,j])
            else:
                site,z=net(rel,x,t[:,j],x==K)
                cdf=site.double().exp().cumsum(1)
                pos=(cdf<=site_u[j,:,None]*cdf[:,-1:]).sum(1)
                assert (x[row,pos]==K).all()
                x[row,pos]=draw(z[row,pos].log_softmax(-1),u[j,row,pos-1])
        assert (x[:,0]==0).all() and (x<K).all()
        return ''.join(map(str,check(x,edges).long().tolist()))
    for arm in ARMS:
        start=time.monotonic()
        dest=HERE/'trials'/f'{task}-{density}-{arm}-{seed}.csv'
        if dest.exists(): continue
        kind=arm.split('-')[0] if '-' in arm else 'refine'
        net=load(arm,seed) if K==3 else get(arm,seed,2400)
        trained='grpo' if arm in ('group2','order-grpo','fixed-grpo') else 'ac'
        replay={}
        with open(f'scores/{arm}-{seed}/scores.csv') as f:
            for line in csv.DictReader(f):
                if line.get('suite','original')=='original' and line['density']==density:
                    replay[int(line['n']),int(line['rep']),int(line.get('start',line.get('first_graph')))]=line.get('labels',line.get('results'))
        with dest.with_suffix('.partial').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow('domain,density,n,training,policy,seed,attempt_calls,rep,offset,key,labels,replayed'.split(','))
            for n in (40,24):
                edges=panel(n,density) if K==3 else torch.tensor(formulas[str(n)][density])
                assert len(edges)==(48 if n==40 else 96)
                for mult in ((1,2,4,8) if kind=='refine' else (1,)):
                    for rep in range(16 if mult==1 else 4):
                        for lo in range(0,len(edges),48):
                            # first four standard-length draws reproduce the archived scores
                            key=70000000+1900000*seed+30000*n+rep*100+5000*int(density=='sparse')+lo
                            if mult>1:key+=mult*10000000
                            steps=mult*(n-1)
                            bits=run(net,kind,edges[lo:lo+48],n,steps,key)
                            old=mult==1 and rep<4
                            if old: assert bits==replay[n,rep,lo],(arm,n,rep,lo)
                            writer.writerow([task,density,n,trained,kind,seed,steps,rep,lo,key,bits,int(old)])
                        f.flush()
                print(task,density,arm,seed,n,'OK',round(time.monotonic()-start,1),'s',flush=True)
        dest.with_suffix('.partial').replace(dest)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('color',type=Path)
    p.add_argument('sat',type=Path)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--density',choices=['dense','sparse'],default='dense')
    p.add_argument('--worker',nargs=2)
    a=p.parse_args()
    (HERE/'trials').mkdir(exist_ok=True)
    if a.worker:
        domain,s=a.worker
        run_child(getattr(a,domain).resolve(),domain,int(s),a.density)
    else:
        def child(pair):
            task,seed=pair
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),str(a.color),str(a.sat),'--density',a.density,'--worker',task,str(seed)],check=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(child,((task,seed) for seed in SEEDS for task in ('color','sat'))))
