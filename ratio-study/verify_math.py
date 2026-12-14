"""Structural checks independent of measured rewards. Run with the saved research environment."""
from math import exp, log
import torch
from torch import tensor

# Unit-time direct rates recover any strictly positive probability vector.
for p in ((.2,.7,.1),(.999,.0001,.0009),(.01,.49,.5)):
    lam = -log(p[0])
    rates = [lam*x/(1-p[0]) for x in p[1:]]
    got = [exp(-sum(rates))]+[(1-exp(-sum(rates)))*v/sum(rates) for v in rates]
    assert max(abs(x-y) for x,y in zip(p,got))<1e-13

q = tensor([.7,.3],dtype=torch.float64)
p = tensor([.1,.9],dtype=torch.float64)
assert abs((q*(p/q)).sum().item()-1)<1e-14
assert (q*(p/q).sqrt()).sum().item()<1

def slope(n,adv,d,scaled=False):
    z=tensor(d,dtype=torch.float64,requires_grad=True)
    weight=(z/n).exp()
    value=torch.minimum(weight*adv,weight.clamp(.8,1.2)*adv)
    if scaled:value=n*value
    return torch.autograd.grad(value,z)[0].item()

for n in (5,8,11,14):
    for adv in [-1.,1.]:
        assert slope(n,adv,0.) == adv/n
        assert slope(n,adv,0.,True) == adv
        for d in (-3.,-.5,-.18,.02,.21,.5,1.,3.):
            active = (adv>0 and d>n*log(1.2)) or (adv<0 and d<n*log(.8))
            assert (slope(n,adv,d)==0.) == active
            assert (slope(n,adv,d,True)==0.) == active
print('Direct-rate inverse, importance weighting, gradient scaling and both clipping directions checked.')
