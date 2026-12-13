"""Independent deterministic data streams and the unchanged robust augmentation."""
import numpy as np
import torch
import hashlib


def schedule(ids,seed,epoch,batch_size=8,microbatch_size=2):
    order=np.random.RandomState(named_seed(seed,'order:'+str(epoch))).permutation(ids)
    geometry=np.random.RandomState(named_seed(seed,'geometry:'+str(epoch)))
    for j in range(0,len(order),batch_size):
        indices=[int(v) for v in order[j:j+batch_size]]
        step=epoch*((len(ids)+batch_size-1)//batch_size)+j//batch_size
        micro=[min(microbatch_size,len(indices)-k) for k in range(0,len(indices),microbatch_size)]
        yield dict(epoch=epoch+1,step_before=step,indices=indices,
            rotation_flip=[[int(geometry.randint(4)),int(geometry.randint(2))] for _ in indices],
            augmentation_seed=named_seed(seed,'augmentation:'+str(step)),
            exposure_seed=named_seed(seed,'exposure:'+str(step)),
            microbatch_sizes=micro,microbatch_weights=[n/len(indices) for n in micro])

def make_batch(arrays,record,device='cpu'):
    xs=[]; ys=[]
    for i,(k,flip) in zip(record['indices'],record['rotation_flip']):
        x,y=arrays['raw'][i],arrays['target'][i]
        assert x.shape==y.shape==(256,256,3)
        x,y=np.rot90(x,k),np.rot90(y,k)
        if flip: x,y=x[:,::-1],y[:,::-1]
        xs.append(x); ys.append(y)
    def tensor(values):
        a=np.ascontiguousarray(np.stack(values)[...,::-1].transpose(0,3,1,2))
        return torch.from_numpy(a).to(device).float()/255
    return tensor(xs),tensor(ys)

def exposure(record,probability):
    rng=np.random.RandomState(record['exposure_seed'])
    count=len(record['indices']); draws=rng.uniform(size=count); gains=rng.uniform(.65,.90,size=count)
    return (draws<probability).tolist(),gains.tolist()

def training_input(x,y,record,probability):
    base=augment(x,y,record['augmentation_seed'])
    masks,gains=exposure(record,probability)
    mask=torch.as_tensor(masks,device=x.device,dtype=torch.bool).view(-1,1,1,1)
    gain=torch.as_tensor(gains,device=x.device,dtype=x.dtype).view(-1,1,1,1)
    return torch.where(mask,base*gain,base),masks,gains


def named_seed(seed, name):
    return int.from_bytes(hashlib.sha256((str(seed)+':'+name).encode()).digest()[:4],'big')

def augment(x,y,seed):
    """RGB augmentation with unchanged inputs, color changes, and synthetic attenuation.
    """
    rng=np.random.RandomState(seed); b=x.shape[0]
    def param(a,lo,hi):
        return torch.as_tensor(rng.uniform(lo,hi,size=a),device=x.device,dtype=x.dtype)
    route=torch.as_tensor(rng.uniform(size=(b,1,1,1)),device=x.device)
    gain=param((b,3,1,1),.82,1.18)
    gamma=param((b,1,1,1),.85,1.15)
    haze=param((b,1,1,1),0,.10)
    ambient=param((b,3,1,1),.3,.8)
    mild=(x*gain).clamp(0,1).pow(gamma)*(1-haze)+ambient*haze
    beta=param((b,3,1,1),.3,1.5)
    # Red attenuation is usually greater; broad independent channels retain diversity.
    beta[:,0:1]+=param((b,1,1,1),.2,1.2)
    depth=param((b,1,1,1),.1,.8)
    trans=torch.exp(-beta*depth)
    ambient2=param((b,3,1,1),.15,.75)
    synthetic=y*trans+ambient2*(1-trans)
    return torch.where(route<.5,x,torch.where(route<.75,mild,synthetic)).clamp(0,1)
