"""Small shared patch transformer for M5. The input bundle ends at the forecast origin."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

LOOKBACK = 84
HORIZON = 28
SEED = 217
BATCH = 1024
TIME_LIMIT = 300


# Each variant changes a documented architectural or training choice.
VARIANTS = {
    'patch': ('attention',24,1,.0015,1.0,217),
    'linear_patch': ('linear',24,1,.0015,1.0,217),
    'mlp_patch': ('mlp',24,1,.0015,1.0,217),
    'gru_patch': ('gru',24,1,.0015,1.0,217),
    'patch_wide': ('attention',48,1,.0015,1.0,217),
    'patch_slow': ('attention',24,1,.0005,1.0,217),
    'patch_seed': ('attention',24,1,.0015,1.0,913),
    'patch_tweedie': ('attention',24,1,.0015,1.5,217),
    'patch_2pass': ('attention',24,2,.0007,1.0,217),
}

class PatchForecast(nn.Module):
    def __init__(self, items, stores, mode, width, num_weeks=12):
        super().__init__()
        self.mode = mode
        self.width = width
        self.patch = nn.Linear(7,width)
        self.position = nn.Parameter(torch.zeros(1,num_weeks,width))
        nn.init.normal_(self.position,std=.03)
        self.item = nn.Embedding(items,8)
        self.store = nn.Embedding(stores,4)
        if mode == 'attention':
            self.qkv = nn.Linear(width,3*width)
            self.out = nn.Linear(width,width)
            self.ln = nn.LayerNorm(width)
        if mode in ('attention','mlp'):
            self.ff = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
        if mode=='gru':
            self.rnn=nn.GRU(width,width,batch_first=True)
        self.context = nn.Linear(width*2+8+4+1,32)
        self.calendar = nn.Linear(8,32)
        self.readout = nn.Linear(32,1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, history, item, store, calendar):
        weeks = history.reshape(history.shape[0],self.position.shape[1],7)
        # Keep the original recent-sales anchor when testing longer attention contexts.
        recent = weeks[:,-12:]
        level = .65*recent[:,-4:].mean((1,2)) + .35*recent.mean((1,2))
        scaled = torch.log1p(weeks/(level[:,None,None]+.5))
        z = self.patch(scaled)+self.position
        if self.mode=='attention':
            q,k,v = self.qkv(self.ln(z)).chunk(3,dim=-1)
            def heads(a):
                return a.reshape(a.shape[0],a.shape[1],3,self.width//3).transpose(1,2)
            attention = torch.nn.functional.scaled_dot_product_attention(heads(q),heads(k),heads(v))
            z = z+self.out(attention.transpose(1,2).reshape_as(z))
        if self.mode in ('attention','mlp'):
            z = z+self.ff(z)
        if self.mode=='gru':
            z,_ = self.rnn(z)
        context = torch.cat((z.mean(1), z[:,-1], self.item(item), self.store(store),
                             torch.log1p(level)[:,None]),dim=1)
        delta = self.readout(torch.nn.functional.gelu(self.context(context)[:,None,:]+self.calendar(calendar))).squeeze(-1)
        weekly = (.5*recent[:,-4:].mean(1)+.5*recent.mean(1)).repeat(1,4)
        anchor = .60*level[:,None] + .40*weekly + .05
        return anchor * torch.exp(torch.clamp(delta,-3,3))


def run(bundle, output, variant):
    started = time.monotonic()
    mode,width,epochs,lr,power,seed = VARIANTS[variant]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    with np.load(bundle,allow_pickle=False) as inp:
        past = torch.tensor(inp['past'],dtype=torch.float32,device=dev)
        item = torch.tensor(inp['item'],dtype=torch.long,device=dev)
        store = torch.tensor(inp['store'],dtype=torch.long,device=dev)
        state = torch.tensor(inp['state'],dtype=torch.long,device=dev)
        cal = torch.tensor(inp['calendar'],dtype=torch.float32,device=dev)
    count, cutoff = past.shape
    model = PatchForecast(int(item.max())+1,int(store.max())+1,mode,width).to(dev)
    opt = torch.optim.AdamW(model.parameters(),lr=lr)
    nblocks = (cutoff-LOOKBACK)//HORIZON
    first = cutoff-HORIZON*nblocks
    order = np.concatenate([rng.permutation(count*nblocks) for _ in range(epochs)])
    before = torch.arange(-LOOKBACK,0,device=dev)
    after = torch.arange(HORIZON,device=dev)
    def forward(rows, origin):
        hist = past[rows[:,None],origin[:,None]+before]
        cc = cal[state[rows,None],origin[:,None]+after]
        return model(hist,item[rows],store[rows],cc)
    used = 0
    for start in range(0,len(order),BATCH):
        ix = torch.as_tensor(order[start:start+BATCH],dtype=torch.long,device=dev)
        rows = ix % count
        origin = first+(ix//count)*HORIZON
        mu = forward(rows,origin)
        targets = past[rows[:,None],origin[:,None]+after]
        if power==1:
            loss = (mu-targets*torch.log(mu.clamp_min(1e-6))).mean()
        else:
            loss = (mu.pow(2-power)/(2-power)-targets*mu.pow(1-power)/(1-power)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        used += len(ix)
        if (start//BATCH)%500 == 0:
            print('transformer', cutoff, used, '/',len(order),'loss',round(float(loss.detach().cpu()),3),flush=True)
        if time.monotonic()-started > TIME_LIMIT:
            break
    model.eval()
    with torch.no_grad():
        pred = np.concatenate([forward(rows,torch.full_like(rows,cutoff)).cpu().numpy()
                               for rows in torch.arange(count,device=dev).split(BATCH)])
    assert pred.shape==(count,28) and np.isfinite(pred).all() and np.all(pred>=0)
    np.save(output,pred)
    stats = dict(cutoff=cutoff, params=sum(p.numel() for p in model.parameters()),
                 seed=seed, variant=variant, device=dev, seen_windows=used, available_windows=count*nblocks,
                 epochs_planned=epochs, max_seconds=TIME_LIMIT,
                 start_target_day=first+1, target_values=used*28, elapsed_s=round(time.monotonic()-started,2),
                 torch_version=torch.__version__)
    output.with_suffix('.json').write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bundle',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument("--variant",choices=VARIANTS,default="patch")
    args=p.parse_args()
    run(args.bundle,args.output,args.variant)
