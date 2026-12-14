"""Vary the number of edits at fixed graph size. One terminal check per trajectory."""
import sys,torch,csv
from train import get,check
from compare import panel,simulate

@torch.inference_mode()
def run(seed,control=False):
    arms=[('bridge_flow','mean')] if control else [('bridge_flow','bridge'),('mean_flow','mean'),('fixed','zero')]
    file='matched' if control else 'effort'
    with open(f'runs/{file}-{seed}.csv','w') as f:
        w=csv.writer(f);w.writerow('seed policy budget graph trials wins pass4'.split())
        for model,timing in arms:
            net=get(seed,model)
            for k in (5,11,23,46,92):
                for lo in range(0,96,8):
                    e,a,key=panel('dense',lo,seed)
                    x,stats=simulate(net,'flow',timing,e,a,key,k)
                    assert (stats[:,2]==k).all() and (stats[:,1]==1).all()
                    for i,z in enumerate(stats[:,0].view(8,16)):
                        w.writerow([seed,model,k,lo+i,16,int(z.sum()),int(z.view(-1,4).any(1).sum())])
                f.flush()
            print(seed,model,'budget done',flush=True)
if __name__=='__main__':run(int(sys.argv[1]),len(sys.argv)>2 and sys.argv[2]=='matched')
