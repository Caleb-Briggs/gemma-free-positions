# Cohort method excerpts

These original computations depend on the research archive. Read them as a specification. Run the standalone scripts in this repository for the saved measurements.

## research/2026-12-24-free-attention/early_writes.py

```python
def cohort():
    """mark entering 45, the favourite's rank in the reading entering 57, class and kind at every position."""
    import torch
    from precedent import nap, N, L
    from habit import axis_C
    import panel as bp
    torch.set_grad_enabled(False)
    r, w, tok, S, n, _ = bp.load(PANEL)
    ids = np.asarray(r['ids'][:n]); top = np.asarray(r['top'][:n]); p = np.asarray(r['p'][:n]); idle = np.asarray(r['idle'][:n])
    mu, u, _ = axis_C()
    mark = (np.load(S / 'H45.npy')[:n][:, :, L].astype('d') - mu) @ u
    net = nap.Net(L=128, device='cpu'); gain, W, _ = net.head()
    h = torch.tensor(np.load(S / 'H57.npy')[:n].astype('f')) * gain; h[..., torch.tensor(np.asarray(N))] = 0
    rank = np.zeros((n, 128), int); lead = np.zeros((n, 128, 6), int)
    for d in range(n):
        v = h[d] @ W.T
        rank[d] = (v > v.gather(1, torch.tensor(top[d])[:, None])).sum(-1).numpy(); lead[d] = v.topk(6, -1).indices.numpy()
    kd = np.array([[KINDS.index(kind(tok.decode([int(i)]))) for i in row] for row in ids])
    t = np.arange(128)[None] * np.ones((n, 1), int); ok = (t >= 8) & (t <= 119) & (idle < .5)
    cls = np.full((n, 128), '-', dtype='<U1')
    cls[ok & (mark > 2.5) & (rank >= 20)] = 'F'
    cls[ok & (p >= .9) & (mark < 1) & (rank < 5)] = 'O'
    cls[ok & (p < .5) & (mark < 1)] = 'U'
    np.savez(OUTD / f'early-cohort{TAG}.npz', mark=mark, rank=rank, lead=lead, kd=kd, cls=cls, p=p, s29=np.asarray(r['s29'][:n]))
    s29 = np.asarray(r['s29'][:n])
    print(f"panel {PANEL}: {ok.sum()} positions.  class by kind of token stood on (count; share sure at 0.9; share found by the block-29 marker)")
    for c in 'FOU':
        row = '  '.join(f"{KINDS[k]} {int(((cls == c) & (kd == k)).sum()):4d}" for k in range(5))
        sel = cls == c
        print(f"  {c} {int(sel.sum()):5d} | {row} | sure {np.mean(p[sel] >= .9):.2f} | s29>1.5 {np.mean(s29[sel] > 1.5):.2f}")
    other = ok & (cls == '-')
    print(f"  unclassed {int(other.sum())}: mark>2.5 but drafted {int((ok & (mark > 2.5) & (rank < 20)).sum())}, mark 1-2.5 {int((ok & (mark >= 1) & (mark <= 2.5)).sum())}, "
          f"sure, mark<1, undrafted (rank>=5) {int((ok & (p >= .9) & (mark < 1) & (rank >= 5)).sum())}, middling p, mark<1 {int((ok & (p >= .5) & (p < .9) & (mark < 1)).sum())}")
```

## research/2026-12-26-free/restart.py

```python
def points(a):
    t=np.arange(a['ids'].shape[1])[None]
    mid=(t>=8)&(t<120)
    take=((a['p']>=.9)|(a['cls']=='F')|(a['s29']>1.5)|(a['mark']>2.5))&mid
    rng=np.random.default_rng(102)
    pop=np.flatnonzero(mid&~take)
    take.flat[rng.choice(pop,min(len(pop),300),replace=False)]=True
    d,t=np.where(take)
    return dict(d=d,t=t,pool=a['pool'][d],**{k:v[d,t]for k,v in a.items() if k!='pool'})

def seed(A,r,toy,st):
    d,t=r['d'],r['t'];pool=r['pool']
    rng=np.random.default_rng(235)
    g=parts(toy)
    H=st(49)
    n,nt,D=H.shape
    C=g['C2']
    a2={h:st(h,C) for h in [2,14,29,41]}
    x=np.zeros((len(d),len(names),D),'f')
    other=np.zeros(len(d),bool)
    single=[]
    for u in (0,1):
        inds=np.flatnonzero(pool==u)
        i,j=d[inds],t[inds]
        opp=(A['pool']!=u)[:,None]
        good=opp&(np.arange(nt)>=8)&(np.arange(nt)<120)
        fall=opp&(A['cls']=='F')
        first=np.argwhere(fall)[0]
        single.append(first)
        y=H[i,j]
        mu={'F':H[fall].mean(0),'O':H[opp&(A['cls']=='O')].mean(0),
            'all':H[good].mean(0),'one':H[tuple(first)]}
        tar=H[:,:,C][good];m=tar.mean(0);s=tar.std(0)
        early={}
        for layer,val in a2.items():
            lev=val[good];off=lev.mean(0);mul=s/lev.std(0).clip(1e-10)
            early[str(layer)]=m+(val[i,j]-off)*mul
            if layer==2:
                # In another document, first occurrence of the same token.
                # If absent, leave at F mean and record unavailability.
                where={}
                for ii,jj in np.argwhere(good):where.setdefault(A['ids'][ii,jj],(ii,jj))
                src=[where.get(k)for k in r['ids'][inds]]
                ok=np.array([q is not None for q in src])
                other[inds]=ok
                out=np.broadcast_to(mu['F'][C],(len(i),len(C))).copy()
                if ok.any():out[ok]=m+(np.stack([val[q] for q in src if q is not None])-off)*mul
                early['2other']=out
        for k,nm in enumerate(names):
            if nm in ['native','alone']:x[inds,k]=y;continue
            kind,sep,patch=nm.partition(':')
            z=np.broadcast_to(mu[kind],y.shape).copy()
            if patch=='misplaced':
                keys=H[fall]
                z[:,C]=keys[rng.integers(len(keys),size=len(i))][:,C]
            elif '@' in patch:
                z[:,C]=early[patch.split('@')[1]]
            elif sep:
                where=g[patch.split('-')[0]]
                z[:,where]=y[:,where]
            x[inds,k]=z
    return x,other,np.stack(single)

def run(toy=False):
    if toy:
        rng=np.random.default_rng(224)
        n,t=5,18
        net=live(t,True)
        ids=rng.integers(3,299,(n,t));ids[:,0]=2
        H={0:net.embed(ids)}
        for h in range(60):H[h+1]=whole(net,net.block(h),h,H[h])[0]
        def st(h,c=None):return H[h].numpy() if c is None else H[h].numpy()[:,:,c]
        A=dict(ids=ids,p=np.full((n,t),.95),cls=np.tile(['O','O','F']*6,(n,1)),pool=np.arange(n)%2,s29=np.zeros((n,t)),mark=np.zeros((n,t)),top=np.argmax(net.logprobs(H[60]).numpy(),-1)[:,:,None])
    else:
        A=corpus()
        net=live(128)
        st=states
    r=points(A)
    d=r['d'];t=r['t'];m=len(names);n=len(d)
    log('begin',n,m)
    y,other,singleton=seed(A,r,toy,st)
    packs=list(groups(d,len(A['ids']),m,650 if toy else 1850))
    assert np.array_equal(np.sort(np.concatenate([tab[ok]for _,tab,ok in packs])),np.arange(n))
    for h in range(49,60):
        b=net.block(h);prior=st(h)
        mask=np.array([(nm in ['alone','F:C2-alone']) if h>=57 else nm=='F:C2-endonly' for nm in names])
        for doc,tab,ok in packs:
            ctx=dev(net,prior[doc])
            past=qkv(net,b,h,ctx,onlykv=True)
            work=dev(net,y[tab].reshape(len(doc),-1,net.D))
            pos=ix(net,np.repeat(t[tab],m,axis=1))
            strip=dev(net,np.tile(mask,tab.shape[-1]))[None,None,:,None]&(torch.arange(net.L,device=net.dev)[None,None,None,:]>=2)
            out=single(net,b,h,work,pos,past,strip)
            y[tab[ok]]=npy(out).reshape(*tab.shape,m,net.D)[ok]
            del past,work,ctx,out
        del b,prior
        tidy(net)
        if toy:np.testing.assert_allclose(y[:,0],st(h+1)[d,t],atol=5e-5)
        log('through',h)
    ans=measure(net,y,r['top'][:,:1],k=4,refs=True)
    log('top agreement',np.mean(ans['ids'][:,0,0]==r['top'][:,0]),'p deviation',np.max(abs(np.exp(ans['gold'][:,0,0])-r['p'])))
    if toy:
        assert np.min(ans['kl'])>=-.01
        assert np.max(abs(ans['kl'][:,0]))<.01
        np.testing.assert_allclose(ans['gold'][:,0,0],npy(net.logprobs(H[60]))[d,t,r['top'][:,0]],atol=2e-5)
        log('OK')
    else:
        save('restart',**{'old_'+k:v for k,v in r.items()},canother=other,singleton=singleton,names=names,**ans)
        log('wrote restart')
```

## research/2026-12-26-free/engine.py

```python
def parts(toy=False):
    if toy:
        a={'C2':np.arange(5),'C3':np.arange(5,12),'Rest':np.arange(12,15),'Quiet':np.arange(15),
          '417':np.arange(15,19),'113':np.arange(19,22),'Late':np.arange(15,22),'Other':np.arange(22,46),'Norm':np.arange(46,48)}
    else:
        g=js(OUT/'jlens-contribution-lengths-20261102/signed/protocol.json')['groups']
        a={n:np.sort(g[k])for n,k in zip(('Quiet','Late','Other','Norm'),('Quiet600','Late530','Other4193','Norm53'))}
        m=js(OUT/'binding-computation-20261117/protocol.json')['masks']
        for k in ['C2','C3']:a[k]=np.intersect1d(a['Quiet'],m[k])
        a['Rest']=np.setdiff1d(a['Quiet'],np.r_[a['C2'],a['C3']])
        u=js(OUT/'late-20261219/parts.json')
        a.update({'417':np.sort(u['sustained']),'113':np.sort(u['revised'])})
        assert [len(a[k]) for k in ['C2','C3','Rest','417','113','Other','Norm']]==[165,272,163,417,113,4193,53]
    a['All']=np.arange(48 if toy else 5376)
    assert np.array_equal(a['All'],np.sort(np.concatenate([a[k] for k in ['C2','C3','Rest','417','113','Other','Norm']])))
    a['NonNorm']=np.setdiff1d(a['All'],a['Norm'])
    a['QL']=np.r_[a['Quiet'],a['Late']]
    a['C2L']=np.r_[a['C2'],a['Late']]
    a['Bulk']=np.r_[a['Quiet'],a['Other']]
    a['rand']=np.random.default_rng(2431).choice(a['Other'],len(a['C2']),replace=False)
    return a

def single(net,b,h,x,pos,past,mask=None,collect=None):
    # Each row sees the original prefix strictly before its own position,
    # and itself at that position. No variants can interact with one another.
    _,kp,vp=past
    q,k,v=qkv(net,b,h,x,pos)
    ext=q@rep(net,b,kp).transpose(-1,-2)
    late=torch.arange(kp.shape[-2],device=net.dev)[None,None,:]>=pos[:,:,None]
    late=late[:,None]
    if mask is not None: late=late|mask
    ext.masked_fill_(late,-torch.inf)
    own=(q*rep(net,b,k)).sum(-1,keepdim=True)
    p=torch.cat([ext,own],-1).mul_(b.self_attn.scaling).softmax(-1)
    if collect:collect(p)
    o=p[...,:-1]@rep(net,b,vp)+p[...,-1:]*rep(net,b,v)
    return finish(b,x,o)

def measure(net,x,labels=None,k=6,mid=False,readpart=None,refs=False,batch=180):
    """Full unfiltered vocabulary. At intermediate depths apply final gain,
    omit Norm53, no scalar normalization since only rankings are compared.
    refs=True compares each group to its first variant, in millinats."""
    rec=defaultdict(list)
    g,W,_=net.head()
    sh=x.shape[:-1]
    vals=x.reshape(-1,net.D)
    if labels is not None:
        labels=np.broadcast_to(np.asarray(labels),sh).reshape(-1)
    if mid:
        gain=g.clone()
        if readpart is not None:
            keep=ix(net,parts(net.is_toy)[readpart])
            gain.zero_();gain[keep]=g[keep]
        gain[ix(net,parts(net.is_toy)['Norm'])]=0
    size=sh[-1] if refs else 1
    assert not (refs and mid)
    for s in sl(len(vals),max(1,batch//size)*size):
        X=dev(net,vals[s],torch.float32)
        f=(X*gain)@W.T if mid else net.logprobs(X)
        top,w=f.topk(k,-1)
        put(rec,'ids',w,'i')
        put(rec,'val',top)
        if labels is not None:
            a=f.gather(1,ix(net,np.array(labels[s]))[:,None])
            put(rec,'gold',a)
            if mid:put(rec,'rank',(f>a).sum(-1)[:,None],'i')
        if refs:
            z=f.view(-1,size,f.size(-1))
            a=z[:,:1]
            if labels is None:
                choose=w.view(-1,size,k)[:,:1,:1].expand(-1,size,-1)
                put(rec,'gold',z.gather(-1,choose))
            put(rec,'kl',((a-z)*a.exp()).sum(-1)*1000)
            put(rec,'tv',(a.exp()-z.exp()).abs().sum(-1)/2)
        del f
    return {k:a.reshape(*sh,-1) for k,a in join(rec).items()}
```
