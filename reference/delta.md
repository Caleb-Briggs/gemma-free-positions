# Delta method excerpts

These original computations depend on the research archive. Read them as a specification. Run the standalone scripts in this repository for the saved measurements.

## research/2026-12-19-late-again/spare.py

```python
def templates():
    mu,u,v=axis_C()
    # Only a prefix of C is populated. Use its first 96 complete rows
    # for all templates, keep the old independent gate direction unchanged.
    assert read(STORE/'C/progress.json')['windows']>=96
    high=decode(np.load(STORE/'C/H45.npy',mmap_mode='r')[:96])+np.load(STORE/'centres.npy')[45]
    z=(high[:,:,L]-mu)@u
    chosen=z>=3
    common=(z<=.5)&(z>=-.5)
    # Match count approximately. Outcomes were never used to choose a mean.
    q=np.random.default_rng(77323).choice(np.flatnonzero(common),size=chosen.sum(),replace=False)
    b,k=np.where(chosen);i,j=np.unravel_index(q,chosen.shape)
    assert len(b)>100
    centers=np.load(STORE/'centres.npy')
    one=next((index,o) for index,o in enumerate(IDS_C) if o<read(STORE/'C/progress.json')['windows'])
    rr=np.load(O/'C-H45.npy',mmap_mode='r')[one[0],16:]
    old=decode(np.load(STORE/'C/H45.npy',mmap_mode='r')[one[1]])+centers[45]
    assert np.linalg.norm(rr-old)/np.linalg.norm(rr)<.015
    out=[]
    for h,tag in samples():
        vals=np.load(STORE/('B'if tag=='micro'else 'C')/f'H{h:02d}.npy',mmap_mode='r')
        if tag=='micro':x=decode(vals[44,93-16])+centers[h]
        else:
            d,t=(b,k) if tag=='high' else (i,j)
            w=decode(vals[d,t])+centers[h]
            if h==45:
                a=np.linalg.norm(w-high[d,t])/np.linalg.norm(high[d,t])
                assert a<.015,a
            x=w.mean(0)
        out.append(torch.tensor(x,dtype=torch.float32))
    return torch.stack(out)
```

## research/2026-12-19-late-again/several.py

```python
def passages():
    r,d,t=an.catalogue()
    for j in range(len(r['names'])):
        if j==7:continue
        steps={0:[9,17,41,46,51,58,63,66,74,79],1:[59,67,80],2:[68,81],
               8:[68,69,70,71,81],9:[16,60,95,100],10:[16,54,68],16:[9,13,15,16,18]}
        offsets=steps.get(j,[r['last'][j]-9] if j in [3,4,5,6] else [r['last'][j]])
        for k in offsets:yield f'{r["names"][j]}.{k}',r['ids'][j][:k],int(np.flatnonzero((d==j)&(t==k))[0])
    for j,w in enumerate(contents()):
        yield f'pair{j}',w['ids'],-1
    for j in range(48,64):
        idx=np.load(STORE/'windows/B.npy',mmap_mode='r')[j,:92]
        yield f'natural{j}',idx.tolist(),-1
```

## research/2026-12-24-free-attention/fillers_cut.py

```python
def blind_table(coef, rng):
    """[60, modes, 32]: True where a head may not see the earlier wordless positions."""
    import numpy as np
    B = np.zeros((60, len(MODES), 32), bool)
    for h in range(20, 57):
        sub = coef[h] < -0.3; cop = coef[h] > 0.3; neu = ~sub & ~cop
        if SET3:
            c = coef[h]
            B[h, 2] = c < -0.1; B[h, 3] = ~((c >= -0.3) & (c < 0)); B[h, 4] = ~((c >= 0) & (c <= 0.3)); B[h, 5] = ~(c < 0); B[h, 6] = ~(c >= 0)
            continue
        if SET2:
            B[h, 2] = sub & (h <= 31); B[h, 3] = sub & (32 <= h <= 44); B[h, 4] = sub & (h >= 45)
            B[h, 5] = h <= 31; B[h, 6] = h >= 45
            continue
        ctl = np.zeros(32, bool)
        ctl[rng.choice(np.flatnonzero(neu), size=min(int(sub.sum()), int(neu.sum())), replace=False)] = True
        B[h, 2] = sub; B[h, 3] = cop; B[h, 4] = ctl; B[h, 5] = ~sub; B[h, 6] = ~cop
    return B

def run():
    from several import (passages, qkv, finish0, aw, whole, net_for, templates, samples, glance, machine, N, R, np, torch, time)
    torch.set_grad_enabled(False)
    coef = np.load(ROOT / 'outputs/buffer-20261221/copy-heads.npz')['coef'][:, :, 0]
    BL = torch.from_numpy(blind_table(coef, np.random.default_rng(0)))

    def forward_cut(net, b, h, trip, t, y, blind):
        layers, m, n, d = y.size()
        a = b.self_attn; rep = lambda v: net.gm.repeat_kv(v, a.num_key_value_groups)
        kp, vp = [rep(z)[:, :, :t] for z in trip[1:]]
        B = layers * m
        w = torch.arange(n)[None, :]
        p = (t + w).repeat(B, 1)
        x = y.reshape(B, n, d)
        q, k, v = qkv(net, b, h, x, p)
        k, v = rep(k), rep(v)
        modes = torch.arange(m).repeat(layers)
        s = q @ kp.transpose(-1, -2)
        same = (q * k).sum(-1, keepdim=True)
        old = w < w.T
        see = (modes > 0)[:, None, None, None] & old[None, None] & ~blind[modes][:, :, None, None]
        u = (q @ k.transpose(-1, -2)).masked_fill(~see, -torch.inf)
        p = torch.softmax(torch.cat((s, u, same), -1) * a.scaling, -1)
        o = p[..., :t] @ vp + p[..., t:-1] @ v + p[..., -1:] * v
        z = finish0(b, x, aw(b, o.transpose(1, 2).flatten(-2)))
        return z.reshape(layers, m, n, d), p[..., t:-1].sum(-1).view(layers, m, 32, n)

    with machine(23):
        tic = time.monotonic()
        rows = list(passages())[::2]
        n = max(len(ids) + R for _, ids, _ in rows)
        ids = np.array([z + [0] * (n - len(z)) for _, z, _ in rows]); net = net_for(ids)
        tm = templates()[DEPTHS]; labels = [samples()[j] for j in DEPTHS]
        shape = (len(rows), len(tm), len(MODES), R)
        x = net.embed(ids); net.table = None
        y = torch.zeros(*shape, x.size(2))
        print('batch', x.shape, y.shape, labels, flush=True)
        attend = []
        for h in range(58):
            if h >= 20:
                for j, (l, name) in enumerate(labels):
                    if l == h: y[:, j] = tm[j]
                active = sum(l <= h for l, _ in labels)
                if h in (33, 45, 57): np.save(OUTD / f'{PRE}-f{h}.npy', y.half().numpy())
                if h == 57: break
            b = net.block(h)
            a = torch.zeros(len(rows), len(tm), len(MODES), 32, R, dtype=torch.float16)
            for i in range(0, len(x), 4):
                sl = slice(i, i + 4)
                x[sl], pk = whole(net, b, h, x[sl])
                if h < 20: continue
                for j in range(i, min(len(x), i + 4)):
                    t = len(rows[j][1]); trip = [v[j - i:j - i + 1] for v in pk]
                    y[j, :active], a[j, :active] = forward_cut(net, b, h, trip, t, y[j, :active], BL[h])
            if h >= 20: attend.append(a.numpy())
            del b
            if h % 5 == 4: print(h, round(time.monotonic() - tic, 1), flush=True)
        gain, table, _ = net.head()
        z = y.flatten(0, 3) * gain; z[:, N] = 0
        out = glance(z, table.T, k=15)
        np.savez(OUTD / f'{PRE}-work.npz', att=np.stack(attend), positive=np.asarray(out['positive']).reshape(*shape, -1), blind=BL.numpy())
        json.dump(dict(rows=[r[0] for r in rows], labels=labels, modes=MODES), open(OUTD / f'{PRE}-context.json', 'w'))
        print('done', round(time.monotonic() - tic, 1), flush=True)
```

## research/2026-12-29-delta-kv/check.py

```python
def advance(net, b, h, trip, t, x, negative, check=False):
    m, n, d = x.shape
    a = b.self_attn
    def rep(z):
        return net.gm.repeat_kv(z, a.num_key_value_groups)
    kp, vp = [rep(z)[:, :, :t] for z in trip[1:]]
    w = torch.arange(n)[None]
    pos = (t+w).repeat(m, 1)
    # As in forks.qkv, retain the normalized pre-RoPE key as well.
    u = b.input_layernorm(x)
    def heads(z):
        return z.reshape(m,n,-1,a.head_dim)
    c, s = [z[0,pos] for z in net.pe[net.lt(h)]]
    rot = net.gm.apply_rotary_pos_emb
    q = rot(a.q_norm(heads(a.q_proj(u))), c, s, unsqueeze_dim=2).transpose(1,2)
    raw = a.k_proj(u)
    pre = a.k_norm(heads(raw))
    k = rep(rot(pre,c,s,unsqueeze_dim=2).transpose(1,2))
    v = rep(a.v_norm(heads(raw if a.v_proj is None else a.v_proj(u))).transpose(1,2))
    if check:
        q0,k0,v0 = qkv(net,b,h,x,pos)
        assert torch.equal(q,q0) and torch.equal(k,rep(k0)) and torch.equal(v,rep(v0))

    prefix = q @ kp.transpose(-1,-2)
    self_score = (q*k).sum(-1,keepdim=True)
    earlier = q @ k.transpose(-1,-2)
    # [mode, i, 1, kv, dim] rotated by [mode, 1, j, 1, dim].
    # K_i at position t+j, including the diagonal for validation only.
    idx = slice(2,4)
    copies = rot(pre[idx,:,None], c[idx,None], s[idx,None], unsqueeze_dim=3)
    copies = rep(copies.flatten(1,2).transpose(1,2)).unflatten(2,(n,n))
    if check:
        ar = torch.arange(n)
        assert torch.equal(copies[:,:,ar,ar], k[idx])
        if h == 25:
            assert torch.equal(copies,k[idx,:,None].expand_as(copies))
    earlier[idx] = (q[idx,:,:,None,:]*copies).sum(-1)
    see = negative[None,:,None,None] & (w < w.T)[None,None]
    earlier.masked_fill_(~see, -torch.inf)
    earlier[-1].fill_(-torch.inf)
    p = torch.softmax(torch.cat((prefix,earlier,self_score),-1)*a.scaling, -1)
    prior = p[..., t:-1]
    val = prior @ v
    val[1:3] = prior[1:3].sum(-1,keepdim=True)*v[1:3]
    o = p[...,:t] @ vp + val + p[...,-1:]*v
    if check:
        assert torch.count_nonzero(prior[-1]) == 0
        assert torch.count_nonzero(prior[:,~negative]) == 0
        if h == 25:
            assert torch.allclose(o[:4],o[:1],rtol=1e-4,atol=1e-5)
    return finish0(b,x,aw(b,o.transpose(1,2).flatten(-2))), prior.sum(-1)
```

## research/2026-12-29-delta-kv/read.py

```python
def cosines(h, norm):
    x = np.load(OUT/f'H{h}.npy').astype('f')
    x = (x-np.load(STORE/'centres.npy')[h])/np.load(STORE/'sd.npy')[h]
    x[..., norm] = 0
    x /= np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-9)
    p = np.triu_indices(8,1)
    return (x@x.swapaxes(-1,-2))[...,p[0],p[1]].mean((0,2))
```

## research/2026-12-21-buffer/copy_heads.py

```python
"""Weights only: which heads copy a coordinate onto itself, which subtract it, and in which coordinate groups?

For head h using key/value head j, the map from the source's stream to the reader's stream is O_h V_j (up to the
attention weight and the value norm). Its trace, restricted to a coordinate group and normalised by the sizes of the
two factors there, is the head's self-copy coefficient on that group: positive copies what the source holds into the
same coordinates of the reader, negative subtracts it. Inputs are scaled by pre-attention gain times stream SD,
outputs by post-attention gain over the next stream SD; norm-control coordinates left out.
CPU, no lock.  Saves outputs/buffer-20261221/copy-heads.npz (coef[block, head, group]).
"""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/2026-12-03-neuron-activity-phases'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nap, blank
net = nap.Net(L=8, device='cpu')
g = blank.groups()
late = json.loads((ROOT / 'outputs/late-20261219/parts.json').read_text())
m = json.loads((ROOT / 'outputs/binding-computation-20261117/protocol.json').read_text())['masks']
C2 = g['C2']; C3 = np.intersect1d(m['C3'], g['Quiet']); Rest = np.setdiff1d(g['Quiet'], np.concatenate([C2, C3]))
keep = np.setdiff1d(np.arange(5376), g['Norm'])
G = dict(all=keep, L417=np.array(late['sustained']), R113=np.array(late['revised']), Other=g['Other'], C2=C2, C3=C3, Rest=Rest)
sd = np.load(ROOT / 'outputs/activation-store-20261107/sd.npy')
NH = net.NH
coef = np.zeros((net.NB, NH, len(G)), 'f')
for i in range(net.NB):
    p = f'model.language_model.layers.{i}.'
    O = net.get(p + 'self_attn.o_proj.weight').float().numpy()
    V = net.get(p + ('self_attn.v_proj.weight' if (p + 'self_attn.v_proj.weight') in net.where else 'self_attn.k_proj.weight')).float().numpy()
    gin = net.get(p + 'input_layernorm.weight').float().numpy(); gout = net.get(p + 'post_attention_layernorm.weight').float().numpy()
    hd = O.shape[1] // NH; nkv = V.shape[0] // hd; gs = NH // nkv
    O = (O * (gout / sd[i + 1])[:, None]).reshape(5376, NH, hd)
    V = (V * (gin * sd[i])[None, :]).reshape(nkv, hd, 5376)
    for h in range(NH):
        Vh = V[h // gs]                                                   # [hd, 5376]
        Oh = O[:, h]                                                      # [5376, hd]
        for gi, idx in enumerate(G.values()):
            a, b = Oh[idx], Vh[:, idx].T
            coef[i, h, gi] = (a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b))
    c = coef[i, :, 0]
    print(f"{i:2d} [{net.lt(i)[:4]}] copy>0.3: {[(h, round(float(c[h]), 2)) for h in range(NH) if c[h] > 0.3]}  subtract<-0.3: {[(h, round(float(c[h]), 2)) for h in range(NH) if c[h] < -0.3]}", flush=True)
np.savez(ROOT / 'outputs/buffer-20261221/copy-heads.npz', coef=coef, groups=np.array(list(G)))
```
