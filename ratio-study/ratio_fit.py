"""Paired likelihood-ratio comparison. Run beside the archived §4.4 Python modules and panels."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

# Constrain native libraries as well as PyTorch when running several paired fits.
for key in ('VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'

SEEDS = (11, 23, 47, 61, 79, 97)
ARMS = ('joint', 'root', 'scaled')
OUT = Path('ratio_runs')

def fit(arm, seed):
    import torch
    from credit import actor
    from train import inputs
    from mixed import stream, flow_rollout
    torch.set_num_threads(1)
    assert arm in ARMS
    net = actor(seed, 2).train()
    bias = [layer.bias for layer in net.actor.layers]
    other = [p for p in net.parameters() if all(p is not q for q in bias)]
    opt = torch.optim.Adam([dict(params=other, lr=.00065), dict(params=bias, lr=.012)])
    OUT.mkdir(exist_ok=True)
    base = OUT / f'{arm}-{seed}'
    assert not base.with_suffix('.pt').exists()
    start = time.monotonic()
    with base.with_suffix('.csv').open('x', newline='') as f:
        log = csv.writer(f)
        log.writerow('batch n wins mixed actions flat outside joint_outside digest rescore_error'.split())
        for j,n,e,key in stream(seed):
            a = inputs(e,n)
            (states,act,old),ts,r = flow_rollout(net,'flow',a,e,key)
            b,k,_ = states.shape
            assert b == 64 and k == n-1 and torch.isfinite(old).all()
            adv = ((r-r.mean(1,keepdim=True))/r.std(1,correction=0,keepdim=True).clamp_min(1e-8)).reshape(b,1).expand(b,k)
            keep = adv.ne(0).any(-1)
            mixed = int(((r.sum(1)>0)&(r.sum(1)<8)).sum())
            assert int(keep.sum()) == mixed*8
            actions = flat = outside = joint_outside = 0
            err = 0.
            if keep.any():
                s = states[keep].flatten(0,1)
                action = act[keep].flatten(0,1).unsqueeze(2)
                t = ts[keep].flatten()
                adj = a.repeat_interleave(8,0)[keep].repeat_interleave(k,0)
                target = adv[keep]
                prev = old[keep]
                for epoch in range(2):
                    lp = net(adj,s,t)
                    score = lp.gather(2,action).squeeze(2).sum(1).view(-1,k)
                    delta = score-prev
                    rho = delta.exp() if arm == 'joint' else (delta/k).exp()
                    if epoch == 0:
                        err = float(delta.detach().abs().max())
                        assert err < .01, (j,err)
                    else:
                        with torch.no_grad():
                            actions = target.numel()
                            flat = int((((rho>1.2)&(target>0))|((rho<.8)&(target<0))).sum())
                            outside = int(((rho>1.2)|(rho<.8)).sum())
                            actual = delta.exp()
                            joint_outside = int(((actual>1.2)|(actual<.8)).sum())
                    loss = -torch.minimum(rho*target,rho.clamp(.8,1.2)*target).sum()/(b*k)
                    if arm == 'scaled':
                        loss = k*loss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1., error_if_nonfinite=True)
                    opt.step()
            log.writerow([j,n,int(r.sum()),mixed,actions,flat,outside,joint_outside,
                          hashlib.sha256(e.numpy().tobytes()).hexdigest()[:20],err])
            if j%100 == 0:
                f.flush()
            if j%600 == 0:
                print(arm,seed,j,round(time.monotonic()-start,1),flush=True)
    assert j == 2400
    torch.save(dict(actor=net.state_dict(),seed=seed,batch=j,arm=arm),base.with_suffix('.pt'))

if __name__ == '__main__':
    if len(sys.argv) == 3:
        fit(sys.argv[1],int(sys.argv[2]))
    else:
        from concurrent.futures import ThreadPoolExecutor
        def execute(task):
            arm,seed = task
            subprocess.run([sys.executable,'-B',__file__,arm,str(seed)],check=True)
        jobs = [(a,s) for s in SEEDS for a in ARMS if not (OUT/f'{a}-{s}.pt').exists()]
        with ThreadPoolExecutor(max_workers=int(os.getenv('WORKERS','3'))) as pool:
            list(pool.map(execute,jobs))
