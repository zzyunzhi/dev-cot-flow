from evaluate import test,model,models
from train import Net
from actors import Choose
from scratch import Draft
import sys
if __name__=='__main__':
    s=int(sys.argv[1])
    print('sizes',[(cls.__name__,sum(p.numel() for p in cls().parameters())) for cls in [Net,Choose,Draft]])
    for rule in ('mean','deadline','bridge'):
        for m in ('order','fixed','flow'):
            models[m]=({'mean':'mean','deadline':'deadline','bridge':'order'}[rule] if m=='order'
                       else rule+('_entropy' if m=='fixed' else '_flow'))
            net=model(m,s,2400)
            test(net,m,s,2400,rule,40)
            print('finished',m,s,rule,flush=True)
    test(model('scratch',s,2400),'scratch',s,2400,'bridge',40)
