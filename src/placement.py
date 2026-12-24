"""Coefficient-mass x effective-target cross. Order: positive mass, negative mass, positive target, negative target."""
def parameters(w,rule):
    if rule not in ('C4','C5','C18','C19','TargetNeg','TargetPos'):
        raise ValueError(rule)
    one=w*0+1
    pos=.95*w+.05
    neg=.05*w+.95
    s1,s0=(pos,neg) if rule in ('C4','C18') else (w,one)
    r1 = .95*w/pos if rule in ('C4','C19','TargetPos') else .95*one
    r0 = .05*w/neg if rule in ('C4','C19','TargetNeg') else .05*one
    return s1,s0,r1,r0


def crossed_loss(z,y,params):
    import torch
    s1,s0,r1,r0=params
    mask=y>.5
    target=torch.where(mask,r1,r0)
    return torch.where(mask,s1,s0)*torch.nn.functional.binary_cross_entropy_with_logits(z,target,reduction='none')
