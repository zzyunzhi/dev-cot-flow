import torch
from train import Net
from torch import nn

class Choose(Net):
    def __init__(self):
        super().__init__()
        self.site=nn.Linear(32,1,bias=False)
        nn.init.zeros_(self.site.weight)
    def forward(self,a,x,t,allowed):
        clue=torch.zeros_like(x);clue[:,0]=1
        h=self.color(x)+self.clue(clue)+self.clock(t.reshape(-1,1,1))
        for layer in self.layers:h=layer(h,a)
        h=self.head[0](h)
        site=self.site(h).squeeze(-1).masked_fill(~allowed,-torch.inf).log_softmax(-1)
        return site,self.head[1](h)
