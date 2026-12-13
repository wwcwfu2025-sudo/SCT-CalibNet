"""Reconstruction loss with L1, Gaussian-window SSIM, and squared error."""
import torch
from torch import nn
from torch.nn import functional as F

class AblationLoss(nn.Module):
    def __init__(self,l1=1.,ssim=.2,mse=2.):
        super().__init__(); self.weights=dict(l1=float(l1),ssim=float(ssim),mse=float(mse))
        assert all(v>=0 for v in self.weights.values()) and any(self.weights.values())
        t=torch.arange(11).float()-5; g=torch.exp(-t.square()/(2*1.5**2)); g=g/g.sum()
        self.register_buffer('window',(g[:,None]*g[None,:]).expand(3,1,11,11).contiguous())
    def ssim_term(self,pred,target):
        moments=F.conv2d(torch.cat((pred,target,pred*pred,target*target,pred*target),0),self.window,groups=3)
        mx,my,xx,yy,xy=moments.chunk(5,0); vx,vy,cov=xx-mx*mx,yy-my*my,xy-mx*my
        score=((2*mx*my+.01**2)*(2*cov+.03**2)/((mx*mx+my*my+.01**2)*(vx+vy+.03**2)))
        return 1-score.mean()
    def forward(self,pred,target):
        methods=dict(l1=F.l1_loss,ssim=self.ssim_term,mse=F.mse_loss)
        raw={}; active=[]
        for name,fn in methods.items():
            if self.weights[name]:
                raw[name]=fn(pred,target); active.append(self.weights[name]*raw[name])
            else:
                # Raw diagnostic only: removed loss never enters autograd or total.
                with torch.no_grad(): raw[name]=fn(pred.detach(),target)
        # Same addition order as original CommonLoss + 2*MSE.
        total=active[0]
        for term in active[1:]: total=total+term
        return total,raw


def optimize(model,optimizer,loss_fn,x,y,micro=2,clip=1.):
    optimizer.zero_grad(set_to_none=True);sums=dict(total=0.,l1=0.,ssim=0.,mse=0.)
    for offset in range(0,len(x),micro):
        prediction=model(x[offset:offset+micro]);target=y[offset:offset+micro]
        assert prediction.shape==target.shape and torch.isfinite(prediction).all()
        loss,raw=loss_fn(prediction,target);assert torch.isfinite(loss)
        weight=len(prediction)/len(x);(loss*weight).backward()
        sums['total']+=float(loss.detach())*weight
        for key,value in raw.items():sums[key]+=float(value.detach())*weight
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),clip)
    assert torch.isfinite(norm)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad), 'Disconnected necessary parameter'
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    optimizer.step()
    return sums,float(norm)
