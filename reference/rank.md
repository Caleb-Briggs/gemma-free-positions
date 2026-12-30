# Rank method excerpts

These original computations depend on the research archive. Read them as a specification. Run the standalone scripts in this repository for the saved measurements.

## research/2026-12-19-late-picture/wider_lens.py

```python
def measure(x, g, w, target, k, mask=True):
    y = x.reshape(-1,x.shape[-1]) * g
    if mask:
        y[:,N] = 0
    head, ranks, gaps = [], [], []
    for a, t in zip(y.split(160), target.reshape(-1,1).split(160)):
        z = a @ w.T
        val = z.gather(1,t)
        v,i = z.topk(k,dim=1)
        head.append(i.int())
        ranks.append((z > val).sum(1).int()+1)
        gaps.append(v[:,0] - val[:,0])
    return {n:torch.cat(arr).numpy() for n,arr in zip(['ids','rank','gap'],[head,ranks,gaps])}
```

## research/2026-12-20-position-use/heard.py

```python
def step(net,b,i,x,z,sd,to):
    re=defaultdict(list)
    take=i in [3,8,9,10,11,12,13,14,15,16,17,18,19,20,21,29,37,38,39,40,41,45,51,52,53,54,55,56]
    if take:st=norms_for_writes(b,net,sd[i+1],dims(net))
    for s in indices(len(x),5 if not net.is_toy else 3):
        a=x[s]
        y,c,g,u,h,p,k,v=native(net,b,i,a)
        if not s.start:to.append(stepcheck(net,b,i,a,y,p))
        if take:biggest(re,c,g,u,st,10)
        if i in [3,4,9,13,15,17,38,39,40,57,58,59]:pa(re,p,2)
        if i in [9,15,20,25,29,35,37,38,39,40,41,47,50,53,54,55,56,57,58,59]:
            pos=torch.arange(net.L,device=net.dev)
            which=(pos[:,None]-torch.arange(33,device=net.dev)).clamp(min=0)
            weight=p.sum(1).gather(-1,which[None].expand(len(a),-1,-1))
            push(re,'past',weight,'e')
        if i==45:
            sc,stg=z45(net,a)
            push(re,'z',sc)
            if not net.is_toy:push(re,'reference',host(a@dev(net,ref45()))/stg)
        if i==29:push(re,'r',h29(net,b,a))
        if i>=57:z[s]=drop_past(net,b,z[s],p,v)
        x[s]=y
        del y,p,c,g,u,h,k,v
    return join(re)
```

## research/2026-12-20-position-use/rescue_panel.py

```python
def masks_one(line,t,fav):
    pos=np.arange(len(line))
    past=(pos<t)&(pos>0)
    after=t-pos
    N=(after<=3)&past
    R=(line==line[t])&past
    S=np.roll(R,1)&past
    B=np.roll(R,-1)&past
    P=N&(after==1)
    U=R|S
    A=N|U
    F=(line==fav)&past
    return {'N':N,'R+':U,'P':P,'union':A,'R':R,'S':S,'F':F,'lag4to6':(after<=6)&~N&past,'beforeR':B|R,
          'R-3':U&~N,'nearR':N&~U,'self':np.zeros_like(past),'native':past}
```

## research/2026-12-20-position-use/rescue.py

```python
def reading(net,b,i,z,base,zprev,which,t,keep,fromdoc,replace):
    y,p,k,v=base
    B,S,D=z.shape
    qs,ks,vs=qkv(net,b,i,z.reshape(1,-1,D),t.repeat_interleave(S))
    qs,ks,vs=[h[0].reshape(net.NH,B,S,-1).transpose(0,1)for h in (qs,ks,vs)]
    key=k.index_select(0,which);value=v.index_select(0,which)
    seq=torch.arange(net.L,device=net.dev)
    me=seq[None,None,None,:]==t[:,None,None,None]
    score=torch.where(me,(qs*ks).sum(-1,keepdim=True),qs@key.transpose(-1,-2))
    allowed=seq[None,None,None,:]<=t[:,None,None,None]
    ban=dev(net,np.array([name.startswith('ban/')for name in labels])).bool()
    fixed=dev(net,np.array(['/'not in name for name in labels])).bool()
    w=(score.masked_fill(~allowed|(~keep[:,None]&ban[None,None,:,None]),torch.finfo(score.dtype).min)).softmax(-1)
    orig=p.index_select(0,which).gather(2,t[:,None,None,None].expand(-1,net.NH,1,net.L))
    w=torch.where(fixed[None,None,:,None],orig,w)
    w=w*keep[:,None]
    sm=(w*me).sum(-1,keepdim=True)
    bv=value.gather(2,t[:,None,None,None].expand(-1,net.NH,1,value.size(-1)))
    head=w@value+sm*(vs-bv)
    # Four columns get different donor values, but each receiver keeps
    # all its own attention weights. Compute only the sparse changes.
    new=replace>0
    a,c,j=np.where(new)
    if len(a):
        tx=idx(net,a);cc=idx(net,c);jx=idx(net,j)
        loc=fromdoc[a,c]*net.L+replace[a,c,j]
        inp=zprev.view(-1,D).index_select(0,idx(net,loc))
        att=b.self_attn
        proj=att.v_proj if att.v_proj is not None else att.k_proj
        vv=att.v_norm(proj(b.input_layernorm(inp)).reshape(len(a),-1,att.head_dim))
        vv=vv.repeat_interleave(att.num_key_value_groups,dim=1)
        old=value.transpose(1,2)[tx,jx]
        pa=orig.squeeze(2).transpose(1,2)[tx,jx]
        adj=(vv-old)*pa[:,:,None]
        # Sum in native receiver order with one small dense contraction.
        loc2=idx(net,a*4+c)
        r=torch.arange(4*B,device=net.dev)
        route=(r[:,None]==loc2[None,:]).float()
        diff=(route@adj.flatten(1)).view(B,4,net.NH,vv.shape[-1])
        head[:,:,-4:]+=diff.transpose(1,2)
    h=b.self_attn.o_proj(head.transpose(1,2).flatten(2))
    return act(b,z,h)[0]
```

## research/2026-12-20-position-use/composition.py

```python
def breakdown(x):
    # ... x confidence x response group x (count, tail)
    n=x[...,0]
    p=n/n.sum(-1,keepdims=True)
    q=x[...,1]/np.maximum(1,n)
    actual=(p*q).sum(-1)
    mix=((p[...,1,:]-p[...,0,:])*q.mean(-2)).sum(-1)
    within=((q[...,1,:]-q[...,0,:])*p.mean(-2)).sum(-1)
    delta=actual[...,1]-actual[...,0]
    assert np.max(np.abs(mix+within-delta))<1e-10
    return np.stack([actual[...,0],actual[...,1],delta,mix,within,mix-within,p[...,1,0]-p[...,0,0]],-1)
```
