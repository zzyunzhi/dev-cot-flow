"""Run in the extracted transfer-audit archive with python3.12 -B paired-seeds.py."""
import json
import torch
from pathlib import Path
from evaluate import model
from train import inputs, check, draw
from learned_deadline import select
from compare import times

@torch.inference_mode()
def evaluate():
    graphs=json.loads(Path('forty.json').read_text())['dense']
    assert len(graphs)==48
    schedule,actor='bridge','order'
    for stream in (11,23,47):
        for seed in (11,23,47):
            net=model(actor,seed,2400)
            b=128
            rows=torch.arange(b)
            solved=forced=opportunities=0
            for lo in range(0,len(graphs),8):
                e=torch.tensor([r[2] for r in graphs[lo:lo+8]]).repeat_interleave(16,0)
                a=inputs(e,40)
                key=632000+stream*3010+lo*31+len(e[0])*1000000
                _,t=times(b,39,key,schedule)
                g=torch.Generator().manual_seed(key)
                torch.randint(3,(b,40),generator=g)
                colors=torch.rand(39,b,39,generator=g)
                vertices=torch.rand(39,b,generator=torch.Generator().manual_seed(key+500000000))
                x=torch.full((b,40),3)
                x[:,0]=0
                for j in range(39):
                    available=x==3
                    site,z=net(a,x,t[:,j],available)
                    i=select(site,vertices[j])
                    assert available[rows,i].all()
                    if j<4:
                        counts=(a==1).float()@(x[:,:,None]==torch.arange(3)).float()
                        one_option=available&((counts>0).sum(-1)==2)
                        mixed=one_option.any(1)&(available&~one_option).any(1)
                        forced+=int((one_option[rows,i]&mixed).sum())
                        opportunities+=int(mixed.sum())
                    x[rows,i]=draw(z[rows,i].log_softmax(-1),colors[j,rows,i-1])
                assert (x[:,0]==0).all() and (x<3).all()
                solved+=int(check(x,e).view(-1,4).any(1).sum())
            if seed==stream:
                assert solved=={11:7,23:79,47:44}[seed]
            print(seed,stream,solved,192,solved/192,forced,opportunities,forced/opportunities,sep=',',flush=True)
if __name__=='__main__':
    print('model_seed,sampling_seed,solved,groups,pass4,forced,mixed,forced_rate')
    evaluate()
