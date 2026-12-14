"""Replay historical AR logits and verify the 1,329 first-fit matches per checkpoint."""
from train import *
from evaluate import dataset

class Column(nn.Module):
    def __init__(self,seed,depth):
        super().__init__()
        self.row = nn.Linear(24,32)
        self.name = nn.Embedding(24,32)
        self.color = nn.Embedding(4,32)
        self.time = nn.Linear(1,32)
        self.role = nn.Embedding(3,32)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(32,4,64,dropout=0.,activation='gelu',
                                       batch_first=True,norm_first=True) for _ in range(depth)
        ])
        self.out = nn.Sequential(nn.LayerNorm(32),nn.Linear(32,3))
        with np.load(ROOT/f'column-{seed}-{depth}.npz') as f:
            self.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})

    def forward(self,x,a,ids,j):
        b,n = x.shape
        raw = torch.zeros(b,n,24)
        raw.scatter_(2,ids[:,None,:].expand(b,n,n),(a==1).float())
        t = torch.tensor([[(j-1)/(n-1)]])
        h = .1*(self.name(ids)+self.row(raw))+self.color(x)+self.time(t)+self.role(a[:,j])
        for layer in self.layers:
            h = layer(h)
        return self.out(h[:,j])

@torch.inference_mode()
def replay(seed,depth):
    net = Column(seed,depth).eval()
    decisions = 0
    rows = []
    for tag in ('six','eight','sparse16','hard16'):
        keys,n,e = dataset(tag)
        for start in range(0,len(keys),8):
            edges = e[start:start+8]
            rng = np.random.default_rng(421573+3000*seed+10*start+n)
            ids = torch.tensor([[0]+list(rng.choice(23,n-1,replace=False)+1) for _ in edges])
            a = inputs(edges,n)
            x = torch.full((len(edges),n),3)
            x[:,0] = 0
            for j in range(1,n):
                x[:,j] = net(x,a,ids,j).argmax(-1)
            valid = check(x,edges)
            for g,board in enumerate(x.tolist()):
                for j in range(1,n):
                    used = {board[k] for k in range(j) if a[g,j,k]==1}
                    color = next((c for c in (0,2,1) if c not in used),None)
                    if color is None:
                        assert not valid[g]
                        break
                    assert color == board[j]
                    decisions += 1
                    rows.append([seed,depth,tag,keys[start+g],j,color,board[j]])
                else:
                    assert valid[g]
    assert decisions==1329
    print(seed,depth,decisions)
    return rows

if __name__=='__main__':
    RUN.mkdir(exist_ok=True)
    with (RUN/'replay.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow('seed depth tag graph vertex greedy network'.split())
        for seed,depth in [(11,2),(23,2),(47,2),(11,4)]:
            writer.writerows(replay(seed,depth))
