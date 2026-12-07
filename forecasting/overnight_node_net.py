"""Small network trained on rolling 28-day errors at all nine upper M5 levels."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn


class NodeNetwork(nn.Module):
    def __init__(self,nodes,events,width,dropout):
        super().__init__()
        self.node=nn.Embedding(nodes,10)
        self.event=nn.Embedding(events,4)
        self.history=nn.Sequential(nn.Linear(84+10,width),nn.LayerNorm(width),nn.GELU(),nn.Dropout(dropout),
                                   nn.Linear(width,width))
        self.day=nn.Linear(15+12,width)
        self.out=nn.Sequential(nn.GELU(),nn.Linear(width,1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self,h,c,event,ids):
        context=self.history(torch.cat([torch.log1p(h.clamp_min(0)),self.node(ids)],dim=-1))
        special=self.event(event).flatten(-2)
        future=self.day(torch.cat([c,special],dim=-1))
        adjustment=self.out(context[:,None,:]+future).squeeze(-1).clamp(-2,2)
        anchor=(.15+.55*c[:,:,8]+.3*c[:,:,9]).clamp(.025,3.5)
        return anchor*torch.exp(adjustment)


def fit(path,output,cfg):
    dev="mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(cfg["seed"]);rng=np.random.default_rng(cfg["seed"]);torch.set_num_threads(3)
    with np.load(path) as data:
        keys=["h","c","e","n","y","w","s"]
        h,c,e,n,y,w,s=[torch.as_tensor(data[k],device=dev,dtype=torch.long if k in ["e","n"] else torch.float32) for k in keys]
        nodes=int(data["count"]);out_scale=data["future_scale"]
    train_size=len(h)-nodes
    model=NodeNetwork(nodes,int(e.max())+1,cfg["width"],cfg["dropout"]).to(dev)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=.004)
    for epoch in range(cfg["epochs"]):
        for part in np.array_split(rng.permutation(train_size),max(1,train_size//256)):
            ix=torch.as_tensor(part,device=dev,dtype=torch.long)
            pred=model(h[ix],c[ix],e[ix],n[ix])
            mse=(pred-y[ix]).square().mean(-1)
            weighted=(w[ix].clamp_min(.0001).pow(cfg["hierarchy_weight"])*torch.sqrt(mse+.00001)/s[ix]).mean()
            loss=weighted + .15*mse.mean()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
    model.eval()
    with torch.no_grad():
        ix=slice(train_size,None)
        forecast=model(h[ix],c[ix],e[ix],n[ix]).cpu().numpy()*out_scale
    assert np.isfinite(forecast).all() and (forecast>=0).all()
    np.save(output,forecast)
    print("Upper hierarchy network",dev,train_size,"node windows",cfg["epochs"],"epochs",flush=True)


if __name__=="__main__":
    fit(Path(sys.argv[1]),Path(sys.argv[2]),json.loads(sys.argv[3]))
