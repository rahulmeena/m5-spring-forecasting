"""Jointly forecast a product's sales in ten stores with a shared calendar-aware network."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ProductNetwork(nn.Module):
    def __init__(self, products, stores, events, width):
        super().__init__()
        self.item = nn.Embedding(products, 9)
        self.store = nn.Embedding(stores, 5)
        self.event = nn.Embedding(events, 5)
        self.history = nn.Sequential(nn.Linear(12*7+9+5+4,width),nn.LayerNorm(width),nn.GELU(),
                                     nn.Linear(width,width))
        self.day = nn.Linear(8+5*3+6,width)
        self.out = nn.Sequential(nn.GELU(),nn.Linear(width,1))
        nn.init.zeros_(self.out[-1].bias)
        nn.init.zeros_(self.out[-1].weight)

    def forward(self,history,annual,calendar,special,product,store):
        batch,stores,_ = history.shape
        weeks = history.reshape(batch,stores,12,7)
        recent = weeks[:,:,-4:].mean((-1,-2))
        level = .65*recent+.35*weeks.mean((-1,-2))
        scale = level+.25
        local = (.55*weeks[:,:,-4:].mean(2)+.45*weeks.mean(2)).repeat(1,1,4)
        pool = weeks.mean(1)
        pooled = (.55*pool[:,-4:].mean(1)+.45*pool.mean(1)).repeat(1,4)
        shared = pooled[:,None,:] * scale[:,:,None]/scale.mean(1)[:,None,None]
        year = annual.mean(-1,keepdim=True)
        tendency = torch.stack([torch.log1p(level),torch.log1p(recent),
                                torch.log1p(weeks[:,:,-1].mean(-1)),torch.log1p(year.squeeze(-1))],dim=-1)
        encoded = self.history(torch.cat([torch.log1p(history/scale[:,:,None]),
                                          self.item(product)[:,None,:].expand(-1,stores,-1),
                                          self.store(store)[None,:,:].expand(batch,-1,-1),tendency],dim=-1))
        refs = torch.stack([torch.log1p(local/scale[:,:,None]),torch.log1p(shared/scale[:,:,None]),
                            torch.log1p(annual/scale[:,:,None]),torch.log1p(annual/(year+.25)),
                            torch.log1p(annual.mean(1,keepdim=True)/(year.mean(1,keepdim=True)+.25)).expand_as(annual),
                            torch.linspace(0,1,28,device=history.device)[None,None,:].expand_as(annual)],dim=-1)
        events = self.event(special).flatten(-2)[:,None,:,:].expand(-1,stores,-1,-1)
        daily = self.day(torch.cat([calendar,events,refs],dim=-1))
        change = self.out(encoded[:,:,None,:]+daily).squeeze(-1).clamp(-3,3)
        anchor = .45*level[:,:,None]+.35*local+.2*shared+.025
        return anchor*torch.exp(change)


def run(bundle, extra, output, cfg):
    started = monotonic()
    seed = cfg["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(3)
    with np.load(bundle) as data:
        item,store,state = (data[k] for k in ["item","store","state"])
        mapping = np.full((int(item.max())+1,int(store.max())+1),-1,dtype=int)
        mapping[item,store] = np.arange(len(item))
        assert (mapping>=0).all() and np.unique(mapping).size==mapping.size
        states = torch.as_tensor(state[mapping[0]],dtype=torch.long,device=device)
        past = torch.as_tensor(data["past"],dtype=torch.float32,device=device)
        cal = torch.as_tensor(data["calendar"],dtype=torch.float32,device=device)
    events = torch.as_tensor(np.load(extra),dtype=torch.long,device=device)
    nprod,nstore = mapping.shape
    order = torch.as_tensor(mapping,dtype=torch.long,device=device)
    before = torch.arange(-84,0,device=device)
    after = torch.arange(28,device=device)
    stores = torch.arange(nstore,device=device)
    model = ProductNetwork(nprod,nstore,int(events.max())+1,cfg["width"]).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=.002)
    cut = past.shape[1]
    def forward(prod,t):
        ix = order[prod]
        hist = past[ix[:,:,None],t[:,None,None]+before]
        year = past[ix[:,:,None],t[:,None,None]-364+after]
        days = t[:,None]+after
        features = cal[states[None,:,None],days[:,None,:]]
        special = events[days]
        pred = model(hist,year,features,special,prod,stores)
        return pred,ix,hist
    count = 0
    for epoch in range(cfg["epochs"]):
        first = cut-28*((cut-392)//28) - (7*(epoch%4))
        blocks = np.arange(first,cut-27,28)
        if cfg.get("sync"):
            # One origin and all ten stores per product let a minibatch estimate store-level errors.
            batches=[offset*nprod+part for offset in range(len(blocks))
                     for part in np.array_split(rng.permutation(nprod),max(1,int(np.ceil(nprod/128))))]
            rng.shuffle(batches)
        else:
            shuffle=rng.permutation(nprod*len(blocks))
            batches=[shuffle[start:start+128] for start in range(0,len(shuffle),128)]
        for iteration,ids in enumerate(batches):
            prod = torch.as_tensor(ids%nprod,dtype=torch.long,device=device)
            t = torch.as_tensor(blocks[ids//nprod],dtype=torch.long,device=device)
            pred,ix,hist = forward(prod,t)
            truth = past[ix[:,:,None],t[:,None,None]+after]
            # The aggregate loss is available because all ten stores share a product and origin.
            denom = torch.sqrt(hist.mean(-1).sum(1)+1)
            national = F.smooth_l1_loss((pred.sum(1)-truth.sum(1))/denom[:,None],
                                        torch.zeros_like(truth[:,0,:]))
            item_loss = (pred-truth*torch.log(pred.clamp_min(.00001))).mean()
            loss = item_loss + cfg["aggregate"]*national
            if cfg.get("sync"):
                h=hist.sum(0)
                err=(pred-truth).sum(0)
                scale=(h[:,1:]-h[:,:-1]).square().mean(-1).clamp_min(1).sqrt()
                dep=(err.square().mean(-1)+.01).sqrt()/scale
                all_hist=h.sum(0)
                all_scale=(all_hist[1:]-all_hist[:-1]).square().mean().clamp_min(1).sqrt()
                national_err=err.sum(0).square().mean().add(.01).sqrt()/all_scale
                loss=loss+cfg["store_loss"]*(dep.mean()+national_err)*.5
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            count += len(ids)
            if iteration%64==0 and monotonic()-started>=cfg["limit"]:
                break
        if monotonic()-started>=cfg["limit"]:break
    model.eval()
    output_array = np.empty((len(item),28),dtype="float32")
    with torch.no_grad():
        for group in torch.arange(nprod,device=device).split(128):
            pred,ix,_ = forward(group,torch.full_like(group,cut))
            output_array[ix.cpu().numpy()] = pred.cpu().numpy()
    assert np.isfinite(output_array).all() and (output_array>=0).all()
    np.save(output,output_array)
    print("Joint product network",cut,device,count,"product windows",round(monotonic()-started,1),"seconds",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for field in ["bundle","extra","output","settings"]:parser.add_argument(field)
    args=parser.parse_args()
    run(Path(args.bundle),Path(args.extra),Path(args.output),json.loads(args.settings))
