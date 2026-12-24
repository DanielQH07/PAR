import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'src'))
import torch
from placement import parameters,crossed_loss
from torch.nn.functional import binary_cross_entropy_with_logits as bce
torch.set_num_threads(1)
torch.manual_seed(605)
w=torch.tensor([.1,1,19,42,272,10000],dtype=torch.double)
z=torch.randn(20,len(w),dtype=torch.double,requires_grad=True)
y=torch.randint(0,2,z.shape).double()
t=.9*y+.05
p={r:parameters(w,r) for r in ['C4','C5','C18','C19']}
for r in p:
    loss=crossed_loss(z,y,p[r])
    original=bce(z,t,pos_weight=w,reduction='none') if r=='C4' else bce(z,t,reduction='none')*torch.where(y.bool(),w,1.)
    s1,s0,r1,r0=p[r]
    ratio=(.95*w+.05)/(.05*w+.95) if r in ('C18','C4') else w
    torch.testing.assert_close(s1/s0,ratio)
    if r in ('C4','C5'):
        torch.testing.assert_close(loss,original)
        torch.testing.assert_close(torch.autograd.grad(loss.sum(),z)[0],torch.autograd.grad(original.sum(),z)[0])
    else:
        first,second=('C4','C5') if r=='C18' else ('C5','C4')
        for i in range(4):
            torch.testing.assert_close(p[r][i],p[first if i<2 else second][i])
        torch.testing.assert_close(torch.autograd.grad(loss.sum(),z)[0],torch.where(y.bool(),s1,s0)*(z.sigmoid()-torch.where(y.bool(),r1,r0)))
print('All four cells passed loss/gradient and factor checks')

for rule, pos_ref, neg_ref in [('TargetNeg', 'C5', 'C19'), ('TargetPos', 'C19', 'C5')]:
    s1, s0, r1, r0 = parameters(w, rule)
    torch.testing.assert_close(s1, p['C5'][0])
    torch.testing.assert_close(s0, p['C5'][1])
    torch.testing.assert_close(r1, p[pos_ref][2])
    torch.testing.assert_close(r0, p[neg_ref][3])
    loss = crossed_loss(z,y,(s1,s0,r1,r0))
    expected = torch.where(y.bool(),s1,s0)*(z.sigmoid()-torch.where(y.bool(),r1,r0))
    torch.testing.assert_close(torch.autograd.grad(loss.sum(),z)[0],expected)
unit = torch.ones_like(w)
for rule in ('C4', 'C5'):
    torch.testing.assert_close(crossed_loss(z,y,parameters(unit,rule)), bce(z,t,reduction='none'))
print('Single-target swaps and q=0 loss identity verified')
