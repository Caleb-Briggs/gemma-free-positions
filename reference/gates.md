# Gates method excerpts

These original computations depend on the research archive. Read them as a specification. Run the standalone scripts in this repository for the saved measurements.

## research/2026-12-19-late-picture/habit.py

```python
def axis_C():
    # All H45s from 96 other articles, model's own gate directions, no outcomes.
    C=np.load(O/'C-H45.npy',mmap_mode='r')[:,16:,L].reshape(-1,len(L)).astype('d')
    mu=C.mean(0);C-=mu
    W=np.stack([channel(k,n)[L]for k,n in kernels])
    u=(W/np.std(C@W.T,axis=0)[:,None]).mean(0);u/=np.std(C@u)
    return mu,u,C.T@(C@u)/len(C)
```

## research/2026-12-19-late-picture/occasions.py

```python
def summarize(net,x,h45,layer,carry,axes,norms,test=False):
    block=net.block(layer)
    l=block.pre_feedforward_layernorm
    m=block.mlp
    d=block.post_feedforward_layernorm.weight[:,None]*m.down_proj.weight
    d[norms]=0
    length=d.norm(dim=0)
    n,T,dim=x.shape
    sta=3 if test else START
    T0=T-sta
    N=n*T0
    M=net.NN
    # 5 x 1.30 GiB per decoder in a full pass
    g,u,gl,ul,ac=[torch.empty(N,M) for _ in range(5)]
    z45=h45[:,sta:,axes].contiguous()
    z45=(z45-z45.mean((0,1)))*carry*l.weight[axes]
    inv=torch.empty((n,T,2))
    gwt=m.gate_proj.weight[:,axes].contiguous()
    uwt=m.up_proj.weight[:,axes].contiguous()
    for lo in range(0,n,4):
        s=slice(lo,min(n,lo+4))
        dst=slice(lo*T0,s.stop*T0)
        state=x[s]
        if lo==0:
            check=plain(net,block,layer,state)
        y=state+nap.attn_parts(net,block,state,net.lt(layer))[0]
        li=nap.rms_inv(y,l.eps)
        inp=y*li*l.weight
        a=m.gate_proj(inp)
        b=m.up_proj(inp)
        c0=m.act_fn(a)*b
        pre=m.down_proj(c0)
        f=block.post_feedforward_layernorm
        pi=nap.rms_inv(pre,f.eps)
        end=(y+pre*pi*f.weight)*block.layer_scalar
        if lo==0:
            assert float((end-check).norm()/check.norm())<5e-5
        inv[s]=torch.cat([li,pi],-1)
        x[s].copy_(end)
        for r,item in ((g,a),(u,b),(ac,c0*pi)):
            r[dst]=item[:,sta:].reshape(-1,M)
        src=(z45[s]*li[:,sta:]).flatten(0,1)
        gl[dst]=src@gwt.T
        ul[dst]=src@uwt.T
    result={'inverse':inv.numpy(),'length':length.numpy(),'carry':carry}
    if test:
        src=z45*inv[:,sta:,0:1]
        denom=h45[:,sta:,axes]-h45[:,sta:,axes].mean((0,1))
        ref=torch.zeros_like(h45[:,sta:]);ref[:,:,axes]=denom*carry
        assert torch.allclose(gl.reshape(n,T0,M),m.gate_proj(ref*inv[:,sta:,0:1]*l.weight),atol=1e-5)
    # Store native sites and extremes on each reader separately.
    cm=ac.mean(0)
    picks=torch.empty(N,min(24,M),dtype=torch.long)
    changes=torch.empty_like(picks)
    for a0 in range(0,N,512):
        s=slice(a0,a0+512)
        v=((ac[s]-cm)*length).abs()
        picks[s]=v.topk(picks.shape[1],dim=-1).indices
        delta=ac[s]-m.act_fn(g[s]-gl[s])*(u[s]-ul[s])*inv[:,sta:,1].reshape(-1,1)[s]
        changes[s]=(delta.abs()*length).topk(changes.shape[1],dim=-1).indices
    result['mean_c']=cm.numpy()
    result['sd_g']=g.std(0).numpy()
    result['sd_l']=gl.std(0).numpy()
    result['mean_g']=g.mean(0).numpy()
    result['mean_u']=u.mean(0).numpy()
    result['sd_ul']=ul.std(0).numpy()
    result['sd_u']=u.std(0).numpy()
    def store(tag,rows,neurons):
        def take(x):return x[rows,neurons]
        all_g=take(g);all_u=take(u);late=take(gl);upl=take(ul)
        val=take(ac)
        coeff=m.act_fn(all_g-late)*(all_u-upl)*inv[:,sta:,1].reshape(-1)[rows]
        result[tag+'_data']=torch.stack([all_g,all_u,late,upl,(val-cm[neurons])*length[neurons],
            (val-coeff)*length[neurons]],-1).numpy()
    for key,k in [('fires',picks),('moves',changes)]:
        result[key]=k.numpy().astype('u2')
        store(key,torch.arange(N)[:,None],k)
    # strongest actual gate / original Late / opposite / everything else,
    # plus distinct article means. Save points of comparison even for quiet neurons.
    for name in ['gate','old','low','rest','docs']:
        blocks=[]
        nr=8 if not test else 2
        for j in range(0,M,768):
            col=slice(j,j+768)
            if name=='old':v=gl[:,col]
            if name=='low':v=-gl[:,col]
            if name=='gate':v=g[:,col]
            if name=='rest':v=g[:,col]-gl[:,col]
            if name=='docs':v=gl[:,col].reshape(n,T0,-1).mean(1)
            blocks.append(v.T.contiguous().topk(nr,dim=1).indices)
        inds=torch.cat(blocks)
        result[name]=inds.numpy().astype('u2')
        if name!='docs':store(name,inds,torch.arange(M)[:,None])
    return result,float(block.layer_scalar)
```

## research/2026-12-19-late-picture/carried.py

```python
def paths():
    return ['native','every','before50','50to57','before57','from57','from58','from59','from53','before53',
            'A','M','Q','K','V','lateQ','lateK','lateV','lateM','earlyA','earlyM',
            'A57','A58','A59','except57','except58','except59','exceptA57','exceptA58','exceptA59',
            'fourOnly','fourHeld','fourZero','fourRelease','savePast','savePast59','savePast58','savePast57','pairs','savePairs']

def use(l,r):
    out=['every','fourHeld','savePast','savePast57','savePast58','savePast59','savePairs']
    for u in [57,58,59]:
        if l!=u:out.append('except'+str(u))
        if l!=u or r=='M':out.append('exceptA'+str(u))
    out+=['before57' if l<57 else 'from57','before53' if l<53 else 'from53']
    if l<50:out.append('before50')
    if 50<=l<57:out.append('50to57')
    if l>=58:out.append('from58')
    if l>=59:out.append('from59')
    out+=[r]
    if r!='M':out+=['A','A'+str(l)]
    out+=['late'+r if l>=57 else 'early'+('M' if r=='M' else 'A')]
    return out

def run():
    DIAL.mkdir(exist_ok=True);tic=time.monotonic()
    grid=read(ALL/'map.json')
    scores=np.load(ALL/'path.npz')['score']
    rows=np.array(grid['cases'])
    src=np.where((scores>=3)&(rows[:,1]>=16))[0];sites=rows[src]
    tags=paths();m=len(tags);n=len(src)
    save(DIAL/'spec.json',dict(tags=tags,sites=sites.tolist()))
    diff=torch.zeros(5376);diff[L]=-4*torch.tensor(axis_C()[2]).float()
    delta=diff[None,None]
    active=np.unique(sites[:,0]);d=np.searchsorted(active,sites[:,0]);t=torch.tensor(sites[:,1])
    full0=np.load(O/'B-H45.npy',mmap_mode='r');x=torch.tensor(full0[active])
    model=net_for(x);y=x[d,t].unsqueeze(1).repeat(1,m,1)
    gid=[np.where(d==j)[0]for j in range(len(x))]
    plus=[9,13,25,27,30];minus=[k^1 for k in plus];gates=dict(kernels)
    pos=t[:,None].expand(-1,m)
    print('begin',len(x),n,m,flush=True);hist=[];checks=[]
    for l in range(45,60):
        b=model.block(l);v=b.mlp
        select=lambda r:torch.tensor([[g in use(l,r)for g in tags]])[:,None,:,None]
        mask=[select(k)for k in 'QKV'];md=select('M').float()[0]*delta
        att=[];pulses=[]
        for i in range(0,len(x),2):
            s=slice(i,i+2)
            x[s],bg=whole(model,b,l,x[s])
            for j in range(i,min(i+2,len(x))):
                ix=gid[j]
                past=tuple(z[j-i:j-i+1]for z in bg)
                inp=y[ix];z=inp.flatten(0,1)[None];ps=pos[ix].reshape(1,-1)
                a=qkv(model,b,l,z,ps)
                ra=qkv(model,b,l,z+delta,ps)
                def choose(k):
                    mod=mask[k].repeat(1,1,len(ix),1)
                    return torch.where(mod,ra[k],a[k])
                q,k,vv=map(choose,range(3))
                def replace(p):
                    if l<57:return p
                    g=p.view(1,p.size(1),len(ix),m,-1)
                    for name in ['savePast','savePast'+str(l)]:
                        g[:,:,:,tags.index(name)]=g[:,:,:,0].clone()
                    if l==57:g[:,plus+minus,:,tags.index('savePairs')]=g[:,plus+minus,:,0]
                    return g.flatten(2,3)
                if l==57:
                    for item,w,f in [(q,ra[0],1),(k,ra[1],2),(vv,ra[2],2)]:
                        hd=sorted(set(a0//f for a0 in plus+minus))
                        item[:,hd,tags.index('pairs')::m]=w[:,hd,tags.index('pairs')::m]
                result,p=mix(model,b,(q,k,vv),past,ps,extra=replace,return_weights=True)
                if l>=57:
                    att.append(torch.stack([p[0].mean(0),p[0,plus].mean(0),p[0,minus].mean(0)],1).reshape(len(ix),m,3,-1).half())
                h=inp+aw(b,result)[0].reshape_as(inp)
                if l in gates:
                    gn=b.pre_feedforward_layernorm(h+md)
                    val=v.act_fn(v.gate_proj(gn))*v.up_proj(gn)
                    a0=gates[l];u=val[:,:,a0]
                    u[:,tags.index('fourHeld')]=u[:,0].clone()
                    u[:,tags.index('fourZero')]=0
                    u[:,tags.index('fourRelease')]=u[:,1].clone()
                    ii=tags.index('fourOnly')
                    h0=b.pre_feedforward_layernorm(h[:,ii]+delta[0])
                    u[:,ii]=v.act_fn(h0@v.gate_proj.weight[a0])*(h0@v.up_proj.weight[a0])
                    pulses.append(u.clone())
                    f=b.post_feedforward_layernorm(v.down_proj(val))
                else:f=mw(b,h+md)
                y[ix]=(h+f)*b.layer_scalar
        if att:hist.append(torch.cat(att))
        if pulses:checks.append(torch.cat(pulses))
        delta=delta*b.layer_scalar
        if l%5==4:print(l,round(time.monotonic()-tic,1),flush=True)
        del b,v
    y[:,1]+=delta[0]
    ref=torch.tensor(np.load(O/'B-H60.npy',mmap_mode='r')[tuple(sites.T)])
    err=((y[:,0]-ref).norm(dim=-1)/ref.norm(dim=-1)).max()
    print('check',float(err),flush=True)
    assert err<.00025
    old=np.load(ALL/'active.npz')
    ids=old['terms'][src];keys=np.unique(ids)
    a=density(model,y.flatten(0,1),keys)
    v=a.pop('more').reshape(n,m,-1)
    p=np.take_along_axis(v,np.searchsorted(keys,ids)[:,None],2)
    print('match',np.max(abs(np.exp(p[:,1])-np.exp(old['more'][src,4]))),flush=True)
    atomic(DIAL/'questions.npz',terms=ids,more=p,pulses=torch.stack(checks).numpy(),att=torch.stack(hist).numpy(),**{
            k:x1.reshape(n,m,-1)for k,x1 in a.items()})
    print('end',time.monotonic()-tic,flush=True)
```

## research/2026-12-29-four-firings/replay.py

```python
def design():
 sample=(z>=1)&inside
 rng=np.random.default_rng(370)
 for i in range(len(sample)):
  for choice in [sure,~sure]:
   pool=np.flatnonzero((inside&choice&(z<1))[i])
   sample[i,rng.choice(pool,min(len(pool),2),replace=False)]=True
 return np.where(sample)

def attention(net,b,h,xx,x,sites=None,edit=None):
 d,tt,maps=sites if sites is not None else (globals()["d"],globals()["tt"],globals()["maps"])
 num=x.shape[1]
 a=b.self_attn
 outA=[];metrics=[];tv=[]
 for startdoc in range(0,144,6):
  group=maps[startdoc:startdoc+6]
  base=xx[startdoc:startdoc+6]
  q0,k0,v0=qkv(net,b,h,base)
  rep=lambda k:net.gm.repeat_kv(k,a.num_key_value_groups)
  kk,vv=rep(k0),rep(v0)
  keep=np.concatenate(group)
  if not len(keep):continue
  seq=T(tt[keep]).repeat_interleave(num)
  q,k,v=qkv(net,b,h,x[keep].reshape(1,-1,5376),seq[None])
  q,k,v=q[0],rep(k)[0],rep(v)[0]
  i0=0
  for m,groupix in enumerate(group):
   if not len(groupix):continue
   sl=slice(i0,i0+len(groupix)*num);i0+=len(groupix)*num
   u=seq[sl]
   scores=(q[:,sl]@kk[m].transpose(-2,-1))*a.scaling
   ar=torch.arange(128)
   scores.masked_fill_(ar[None,:]>=u[:,None],-torch.inf)
   at=(q[:,sl]*k[:,sl]).sum(-1,keepdim=True)*a.scaling
   probs=torch.cat([scores,at],-1).softmax(-1).view(32,-1,num,129)
   if h>=57:
    if edit is None:probs[:,:,idx('fixAtt')]=probs[:,:,0].clone()
    else:edit(h,probs)
   pp=probs.flatten(1,2)
   value=pp[:,:,:128]@vv[m]+pp[:,:,128:]*v[:,sl]
   outA.append(value.transpose(0,1).flatten(1))
   if h>=57:
    rr=pp[:,:,:128]; near=(ar>=u[:,None]-5)
    measures=torch.stack([rr[:,:,:2].sum(-1),pp[:,:,128],(rr*near).sum(-1),
      rr.gather(-1,(u-1)[None,:,None].expand(32,-1,1)).squeeze(-1)],-1)
    metrics.append(measures.transpose(0,1).reshape(-1,num,32,4))
    tv.append((probs-probs[:,:,:1]).abs().sum(-1).permute(1,2,0)*.5)
 y=b.post_attention_layernorm(a.o_proj(torch.cat(outA))).view_as(x)
 return x+y, (torch.cat(metrics).numpy(),torch.cat(tv).numpy()) if h>=57 else None

def fit_native(net,b,h,xx):
 # Only 48 documents set the averages, directions, ranking and constants.
 vals=[];keepraw=[];u=units.get(h,0)
 m=b.mlp
 for piece in xx.split(6):
  mid=piece+nap.attn_parts(net,b,piece,net.lt(h))[0]
  nm=b.pre_feedforward_layernorm(mid)
  g=m.gate_proj(nm);a=m.up_proj(nm)
  raw=m.act_fn(g)*a
  inv=nap.rms_inv(m.down_proj(raw),b.post_feedforward_layernorm.eps)
  if len(keepraw)<8: vals.append((raw[:,8:120]*inv[:,8:120]).sum((0,1)))
  keepraw.append(torch.stack([g[...,u],a[...,u],raw[...,u],(raw[...,u]*inv[...,0])],-1))
 data=torch.cat(keepraw).numpy()
 ref=torch.stack(vals).sum(0)/(48*112)
 if h in units:
  orig=np.load(src/f'turn-units/c{h}.npy',mmap_mode='r')[:,:,u].astype('f')
  assert np.amax(abs(orig-data[:48,:,-1]))<.04
  np.save(dest/f'firing-{h}.npy',data)
  log('g,u,a,c',h,np.median(data[(z>=3)&inside],axis=0).round(2),np.median(data[(z<1)&inside],axis=0).round(2))
 return ref,data

def mlp(b,h,y,ref,data):
 m=b.mlp;post=b.post_feedforward_layernorm
 u=units.get(h)
 if h<=56:
  order=orders[f'order{h}']
  others=T(order[order!=u][:100].astype('int64'))
  mean=m.down_proj(ref)*post.weight
  if u is not None:
   c0=data[:48,:,-1]
   hi=float(np.median(c0[(inside&(z>=3))[:48]]));lo=float(np.median(c0[(inside&(z<1))[:48]]))
   direction=post.weight*m.down_proj.weight[:,u]
 saved=[]
 for v in y.split(48):
  inp=b.pre_feedforward_layernorm(v)
  if h>=57:
   v.add_(post(m(inp))).mul_(b.layer_scalar);continue
  a=m.act_fn(m.gate_proj(inp))*m.up_proj(inp)
  if u is not None:
   saved.append(a[:,:,u].clone())
   a[:,[idx('zero'),idx('zero'+str(h)),idx('fixAtt')],u]=0.
  raw=m.down_proj(a)
  scale=nap.rms_inv(raw,post.eps)
  f=raw*scale*post.weight
  c=a*scale
  f[:,idx('mean'):idx('meanHigh')+1]=mean
  f[:,idx('mean52'):]=mean
  group=[idx('others'),idx('othersOff'),idx('others53')]
  cc=c[:,group].clone()
  cc[:,:,others]=ref[others]
  if u is not None:
   # Joint control with own coefficients fixed from the unmodified track.
   cc[:,0,u]=c[:,0,u]
   cc[:,1,u]=0
   cc[:,2,u]=c[:,0,u] if h==53 else 0
   for name,goal in [('high',hi),('low',lo)]:
    k=idx(name);f[:,k]+=(goal-c[:,k,u,None])*direction
   for name,goal in [('mean4',c[:,0,u,None]),('mean'+str(h),c[:,0,u,None]),('meanHigh',hi)]:
    f[:,idx(name)]+=(goal-ref[u])*direction
  f[:,group]=m.down_proj(cc)*post.weight
  v.add_(f).mul_(b.layer_scalar)
 return torch.cat(saved).numpy() if saved else None

def scores(net,H,Y):
 gain,W,_=net.head()
 pieces=[]
 for lo in range(0,n,10):
  sl=slice(lo,lo+10)
  yy=Y[sl]
  lp=net.logprobs(yy)
  lpn=lp[:,:1]
  val,top=lp.topk(3,-1)
  fav=top[:,0,0]
  kl=((lpn.exp()*(lpn-lp)).sum(-1)*1000)
  lpfav=lp.gather(-1,fav[:,None,None].expand(-1,num,1)).squeeze(-1)
  del lpn,lp
  r=H[sl]*gain
  r[:,:,N]=0
  read=r@W.T
  lead0=read.argmax(-1)[:,0]
  own=read.gather(-1,fav[:,None,None].expand(-1,num,1))
  alt=read.gather(-1,lead0[:,None,None].expand(-1,num,1))
  rk=(read>own).sum(-1)+1
  _,leaders=read.topk(3,-1)
  pieces.append(dict(top=top.numpy(),prob=val.exp().numpy(),kl=kl.numpy(),lpfav=lpfav.numpy(),read=leaders.numpy(),rank=rk.numpy(),gap=(own-alt).squeeze(-1).numpy()))
  del read
  if lo%400==0:log('scored',lo,n)
 return {k:np.concatenate([g[k] for g in pieces]) for k in pieces[0]}
```
