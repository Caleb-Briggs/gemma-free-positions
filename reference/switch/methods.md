# Original implementation excerpts

The following functions are quoted from the measurement code for inspection. They require helper modules and archives from that research environment. Use [the portable audit](../../scripts/switch.py) on the data in this repository.

## research/2026-12-28-choice/words.py

```python
def panels():
    p=np.load(BUF/'wide'/'pass-1.npz')
    ids=p['ids'];kinds=p['kind']
    assert ids.shape==(204,512) and np.all(np.unique(kinds,return_counts=True)[1]==12)
    word=raw_word()
    alphabet=lru_cache(None)(lambda i:bool(re.fullmatch(r' [A-Za-z]+',word(i))))
    ok=np.vectorize(alphabet)
    guess=p['top'][...,0]
    score=p['mark45'];read=p['lens57']
    pr=np.exp(p['toplp'][...,0])
    t0=np.arange(ids.shape[1])
    hi=(pr>=.9)&(t0>=8)&(t0<511)&ok(ids)&ok(guess)
    F=hi&(score>.8)&~np.any(guess[...,None]==read,-1)
    O=hi&(score<.4)&(guess==read[:,:,0])
    def phrase(d,t):return tuple(ids[d,t-1:t+1])+(guess[d,t],)
    words={phrase(d,t)for d,t in zip(*np.where(F))}
    eligible=F.copy()
    for d,t in zip(*np.where(O)):
        if phrase(d,t) in words:eligible[d,t]=1
    d,t=np.where(eligible)
    assert (len(d),F.sum())==(676,526)
    q=OUT/'activation-store-20261107/windows'
    prev=np.concatenate((np.load(q/'B.npy',mmap_mode='r')[:480],panel()['ids']))
    assert not set(map(tuple,ids[:,1:64])).intersection(map(tuple,prev[:,1:64]))
    return dict(ids=ids,d=d,t=t,F=F[d,t],ref=guess[d,t],confidence=pr[d,t],
                kind=kinds,mark=score[d,t],old29=p['s29'][d,t])

def design(a,toy):
    ids=a['ids'];d,t,F,ref=[a[k]for k in ['d','t','F','ref']]
    sym=ids[d,t]
    possible=(sym[:,None]==sym)&(ref[:,None]!=ref)&(d[:,None]!=d)&F[:,None]&F
    pair=np.stack(np.where(possible),1)
    if not toy:assert len(pair)==7698,len(pair)
    rv=np.arange(len(t))
    for row in np.where(possible.any(1))[0]:
        pool=np.flatnonzero(possible[row])
        rv[row]=pool[(pool>row).argmax()]
    a.update(pair=pair,early=rv,arms=names,traded=traded)
    # Only process document tokens needed for a selected position. Keep
    # the original article index for all saved tables.
    docs=np.unique(d)
    groups,packing=pack([dict(ids=ids[i,:t[d==i].max()+1])for i in docs],cap=32 if toy else 1400)
    return [(pix,ok,docs[packing['row'][pix[:,0]]]) for pix,ok in groups],packing

def interventions(net,b,y,a,repdir):
    old=repdir.copy() if net.is_toy else olddif(29)
    old[parts(net.is_toy)['Norm']]=0
    w=npy(b.mlp.up_proj.weight[12826%net.NN]*b.pre_feedforward_layernorm.weight)
    row=w.copy();row[parts(net.is_toy)['Norm']]=0
    base=y[:,0];level=np.where(a['F'],.2,1.90).astype('f')
    if not net.is_toy:
        old=old/(old@w);repdir=repdir/(repdir@w)
        row/=row@w
    amount=(level*rms(base)-base@w)[:,None]
    shift=amount*repdir
    new=np.repeat(base[:,None],len(names),1)
    new[:,1]=y[:,1]
    new[:,J['seven']]+=amount*old
    new[:,J['set']]+=shift
    new[:,J['row']]+=amount*row
    new[:,J['early']:]=y[a['early']]
    a['read29']=(new@w)/rms(new)
    return new,shift,repdir

def step(net,b,h,prev,y,t,prior,mods,mode=False):
    B,U,A,D=y.shape
    x=y.reshape(B,U*A,D)
    pos=t.repeat_interleave(A,1)
    if mode or h>=41:
        mask=None
        if h>=57 and not mode:
            mask=dev(net,((np.arange(U*A)%2==1)[:,None]&(np.arange(prior)>=2)[None])[None,None])
        new=single(net,b,h,x,pos,prev,mask).reshape_as(y)
        return new,{}
    _,K,V=prev
    q,k,v=qkv(net,b,h,x,pos)
    w=q@rep(net,b,K).transpose(-1,-2)
    w.masked_fill_(torch.arange(prior,device=net.dev)[None,None,None,:]>=pos[:,None,:,None],-torch.inf)
    selfw=(q*rep(net,b,k)).sum(-1,keepdim=True)
    p=torch.cat((w,selfw),-1).mul_(b.self_attn.scaling).softmax(-1)
    base=rep(net,b,V)
    info={}
    out=p[...,:-1]@base+p[...,-1:]*rep(net,b,v)
    if h in route:
        head=route[h]%net.NH
        before=t-1
        wt=p[:,head,1::A].gather(2,before[:,:,None])
        vx=base[:,head].gather(1,before[:,:,None].expand(-1,-1,base.shape[-1]))
        out[:,head,1::A]+=wt*(mods-vx)
    if h<=28:return finish(b,x,out).reshape_as(y),info
    corr,sgn,bias,chosen=mods
    v=(x+attend(b,out)).reshape_as(y)
    m=b.mlp;norm=b.pre_feedforward_layernorm
    h0=norm(v)
    g=m.gate_proj(h0);u=m.up_proj(h0)
    g[:,:,J['gate']]=m.gate_proj(norm(v[:,:,J['gate']]+corr))
    u[:,:,J['up']]=m.up_proj(norm(v[:,:,J['up']]+corr))
    g[:,:,J['fixed']]+=sgn*bias
    g[:,:,J['fixed.256']]+=sgn*(bias*chosen)
    prod=m.act_fn(g)*u
    new=(v+b.post_feedforward_layernorm(m.down_proj(prod)))*b.layer_scalar
    if h in (39,40):
        unit=watch[h][0]%net.NN
        info['act'+str(h)]=npy(prod[...,unit])
    if h==40:
        peak=p[:,15%net.NH].reshape(B,U,A,-1)
        info['prev40']=npy(peak.gather(3,(t-1)[:,:,None,None].expand(-1,-1,A,1))[...,0])
        info['pref40']=npy(peak.argmax(3)==t[:,:,None]-1)
    return new,info

def check_toy(net,b,h,prefix,row,t,mods,after,mode):
    # Reproduce one row of each CPU batch using a literal replacement in
    # every copy of the complete prefix; in particular do not form a
    # difference of two V's or append the position to an attention cache.
    n=len(row); D=net.D
    batch=torch.cat((prefix[:t].expand(n,-1,-1),row[:,None]),1)
    q,k,v=qkv(net,b,h,batch)
    v=rep(net,b,v).contiguous()
    if h in route:
        v[1,route[h]%net.NH,t-1]=mods[0,0]
    s=q[:,:,t:]@rep(net,b,k).transpose(-1,-2)
    if h>=57 and not mode:s[1::2,:,:,2:t]=-torch.inf
    p=(s*b.self_attn.scaling).softmax(-1)
    y=row+attend(b,p@v)[:,0]
    mg=y.clone();mu=y.clone();norm=b.pre_feedforward_layernorm
    if 29<=h<41:
        corr,sgn,bias,mask=mods
        mg[J['gate']]+=corr[0,0];mu[J['up']]+=corr[0,0]
    g=b.mlp.gate_proj(norm(mg));u=b.mlp.up_proj(norm(mu))
    if 29<=h<41:
        g[J['fixed']]+=sgn[0,0]*bias
        g[J['fixed.256'],mask]+=sgn[0,0]*bias[mask]
    ref=(y+b.post_feedforward_layernorm(b.mlp.down_proj(b.mlp.act_fn(g)*u)))*b.layer_scalar
    np.testing.assert_allclose(npy(after),npy(ref),atol=.0003,rtol=.0003)

```

## research/2026-12-28-choice/trade.py

```python
def design(net,a):
    d,t,ref=a['d'],a['t'],a['ref']
    if net.is_toy:
        r=np.arange(6)
        stored=np.array(list(itertools.permutations(np.arange(9),2)),int)
    else:
        symbol=a['ids'][d,t]
        query=np.array([(64,88),(82,60),(89,106),(129,13),(140,104),(6,23),(37,82),(37,125)])
        r=np.array([np.where((d==doc)&(t==j))[0].item()for doc,j in query])
        assert (symbol[r]==506).all()
        assert set(np.where((d>=48)&a['F']&(symbol==506))[0])==set(r[:5])
        possible=(symbol[:,None]==symbol[None])&(ref[:,None]!=ref[None])&(d[:,None]!=d[None])
        possible[r[-1],r[-2]]=possible[r[-2],r[-1]]=True
        stored=np.array(np.where(possible)).T
        assert np.sum((stored<518).all(-1))==4786
    # Each ordered pair on each day of the trajectory.
    pr=np.array(list(itertools.permutations(r,2)),int)
    return r,pr,stored

def evolve(net,b,h,prior,z,d,t,both=False):
    # All variants at a site are independent. At H57+ the odd branch
    # does not see t=2 through t-1 (BOS and the opening word remain).
    M=z.shape[1]
    for docs,tab,ok in groups(d,len(prior),M,1400):
        prev=dev(net,prior[docs])
        past=qkv(net,b,h,prev,onlykv=True)
        B,U=tab.shape
        for lo in range(0,U,max(1,1400//(B*M))):
            s=slice(lo,lo+max(1,1400//(B*M)));idx=tab[:,s];good=ok[:,s]
            loc=ix(net,t[idx]).repeat_interleave(M,1)
            mask=None
            if both:
                mask=dev(net,((np.arange(loc.shape[1])%2==1)[:,None]&(np.arange(net.L)>=2)[None])[None,None])
            assert (not both or h>=57)
            f=dev(net,z[idx]).reshape(B,-1,net.D)
            new=single(net,b,h,f,loc,past,mask)
            z[idx[good]]=npy(new).reshape(B,-1,M,net.D)[good]

def metrics(net,z,left,right):
    # Read both labelled tokens from each full probability distribution.
    labels=np.stack([left,right],axis=-1)
    k=6
    preds=[];best=[];target=[]
    sh=z.shape[:-1];m=np.prod(sh[1:])
    vals=z.reshape(-1,net.D);cols=np.repeat(labels,m,axis=0)
    for q in sl(len(vals),164):
        f=net.logprobs(dev(net,vals[q]))
        v,w=f.topk(k,-1);preds.append(npy(w).astype('i'))
        best.append(npy(v));target.append(npy(f.gather(1,ix(net,cols[q]))))
        del f
    return dict(ids=np.concatenate(preds).reshape(*sh,k),lp=np.concatenate(best).reshape(*sh,k),
                logp=np.concatenate(target).reshape(*sh,2))

```

## research/2026-12-28-choice/switch.py

```python
def block(net,b,h,prev,x,pos,dose=None,offer=None):
    # prev = frozen prefix, x shape (docs,sites,variants,hidden).
    B,U,A,D=x.shape;L=prev.shape[1]
    flat=x.reshape(B,U*A,D)
    loc=pos.repeat_interleave(A,1)
    q,k,v=qkv(net,b,h,flat,loc)
    _,K,V=qkv(net,b,h,prev,onlykv=True)
    kp=rep(net,b,K);vp=rep(net,b,V)
    r=torch.arange(L,device=net.dev)[None,None,:]
    hide=r>=loc[:,:,None]
    if h>=57:
        assert A%3==0
        alone=(torch.arange(U*A,device=net.dev)%3==1)
        hide=hide|(alone[None,:,None]&(r>=2))
    w=(q@kp.transpose(-1,-2)).masked_fill_(hide[:,None],-torch.inf)
    selfw=(q*rep(net,b,k)).sum(-1,keepdim=True)
    p=torch.cat([w,selfw],-1).mul_(b.self_attn.scaling).softmax(-1)
    o=p[...,:-1]@vp+p[...,-1:]*rep(net,b,v)
    if dose is not None:
        # dose holds the increments for every site and variant of one head
        i=route[h]%net.NH
        att=p[:,i].gather(2,(loc-1)[:,:,None])
        o[:,i]+=att*dose.reshape(B,U*A,-1)
    if offer is not None:
        # Only change V from the immediately preceding position.
        addr=(pos-1)[:,None,:,None]
        alt=offer.transpose(1,2)-vp.gather(2,addr.expand(-1,net.NH,-1,vp.shape[-1]))
        att=p.gather(3,(loc-1)[:,None,:,None].expand(-1,net.NH,-1,1))
        o[:,:,2::3]+=att[:,:,2::3]*alt.repeat_interleave(A//3,dim=2)
    y=flat+attend(b,o)
    info={}
    if h in watch:
        neurons=[i%net.NN for i in watch[h]]
        m=b.pre_feedforward_layernorm(y)
        # Real unmodified preactivations for both sides of each neuron.
        w=torch.cat([k.weight[neurons] for k in (b.mlp.gate_proj,b.mlp.up_proj)])
        info['m'+str(h)]=npy(m@w.T).reshape(B,U,A,-1)
    if h in [29,33,35,37,38,39,40,41,42,43,45,49,57,58]:
        # A complete head-by-head record of where the new computation
        # looks. Store the peak and its weight, and TV from the normal look.
        s=p.transpose(1,2).reshape(B,U,A,net.NH,L+1)
        if h>=57:s=s[:,:,::3]
        j=s.max(-1)
        info['at'+str(h)]=npy(j.indices).astype('i2')
        info['mass'+str(h)]=npy(j.values).astype('f2')
        info['pull'+str(h)]=npy((s-s[:,:,:1]).abs().sum(-1)*.5).astype('f2')
    return ((y+mlp(b,y))*b.layer_scalar).reshape_as(x),info

def choices(net,a,st):
    w,r,donor=maps(net,a,st)
    d,t=a['d'],a['t']
    native=[]
    for h,j in route.items():
        b=net.block(h)
        native.append(src(net,b,h,st(h)[d,t-1],j))
        del b;tidy(net)
    v=np.hstack(native)
    delta=donor-v
    estimate=(delta@r)[:,None]*w
    np.testing.assert_allclose((delta-estimate)@r,0,atol=2e-5)
    a['oneline']=delta@r
    a['in_v']=v
    v0=np.stack([np.zeros_like(v),delta,estimate,delta-estimate],axis=1)
    return {h:y.copy() for h,y in zip(route,np.split(v0,2,-1))}

```

## research/2026-12-28-choice/titles.py

```python
def start(net,prior):
    if net.is_toy:d,t,s=(1,10,2)
    else:d,t,s=(37,125,6)
    x=np.repeat(prior[d,t-1:t+1][None],4,axis=0)
    return dict(x=x,d=d,t=t,s=s,record={'variants':labels,'finish':['home','blind','queen','dead']},
                qi=8 if net.is_toy else 23,earlier=5 if net.is_toy else 81)

def sense(net,b,h,a,prior,signal):
    r=a['record'];x=a['x'];d,t=a['d'],a['t']
    if h==29:
        y=x[:,-1]
        w=npy(b.mlp.up_proj.weight[12826%net.NN]*b.pre_feedforward_layernorm.weight)
        # A raw-displacement match uses exactly the same linear functional
        # as switch.py. The original and the changed passenger trade one
        # number, moving on the direction estimated in other documents.
        vec=signal/(signal@w)
        shift=(y[0]-y[2])@w
        if net.is_toy:vec=signal*.06
        x=x[[0,1,2,2,0,2,0,2,3,3,0]].copy()
        x[3,-1]+=vec*shift
        x[4,-1]-=vec*shift
        x[5,-1]+=vec*(1.90*rms(y[2])-y[2]@w)
        x[6,-1]+=vec*(.2*rms(y[0])-y[0]@w)
        rnd=vec*np.random.default_rng(987).choice([-1,1],net.D)
        rnd-=signal*(rnd@signal)/(signal@signal)
        x[7,-1]+=rnd*(shift*np.linalg.norm(vec)/np.linalg.norm(rnd))
        shift2=(y[0]-y[3])@w
        x[9,-1]+=vec*shift2
        x[10,-1]-=vec*shift2
        r['read29']=(x[:,-1]@w)/rms(x[:,-1])
    if h==57:
        a['held']=x[:,-1].copy()
        x=np.tile(np.repeat(a['held'],3,axis=0),(2,1))
    if h>=57:
        # Restore the real prefix. Alternatively supply the values from
        # 'Queen of' or 'Eaters of'. Run the no-swap and blind conditions
        # twice as a check on parallel substitution into the same reader.
        alt=src(net,b,h,prior[[a['s'],d],[a['qi']-1,a['earlier']]],None)
        out,_=block(net,b,h,dev(net,prior[d:d+1]),dev(net,x.reshape(1,2,-1,net.D)),ix(net,[[t,t]]),
                    offer=dev(net,alt[None]))
        a['x']=npy(out).reshape(-1,net.D)
        return
    m=dev(net,x)
    pos=ix(net,np.tile([t-1,t],(len(x),1)))
    _,kp,vp=qkv(net,b,h,dev(net,prior[d:d+1,:t-1]),onlykv=True)
    q,k,v=qkv(net,b,h,m,pos)
    raw=q@rep(net,b,k).transpose(-1,-2)
    raw[:,:,0,1]=-torch.inf
    old=q@rep(net,b,kp).transpose(-1,-2)
    p=torch.cat([old,raw],-1).mul_(b.self_attn.scaling).softmax(-1)
    o=p[...,:-2]@rep(net,b,vp)+p[...,-2:]@rep(net,b,v)
    if h in (26,28):
        idx=(3 if h==26 else 13)%net.NH
        earlier=rep(net,b,vp)[0,idx,a['earlier']]
        base=rep(net,b,v)[3,idx,0]
        o[3,idx,1]+=p[3,idx,1,-2]*(earlier-base)
    y=m+attend(b,o)
    mid=b.pre_feedforward_layernorm(y);ml=b.mlp
    prod=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
    if h==14:
        j=6761%net.NN
        val=prod[0,0,j].clone()
        r['amplitude']=npy(val)
        prod[2,0,j]=0
    raw=ml.down_proj(prod)
    msg=b.post_feedforward_layernorm(raw)
    if h==14:
        # Hold only the original denominator fixed in variant 1.
        eps=getattr(b.post_feedforward_layernorm,'eps',1e-6)
        den=(raw[0,0].square().mean()+eps).sqrt()
        msg[1,0]-=val*ml.down_proj.weight[:,j]*b.post_feedforward_layernorm.weight/den
    a['x']=npy((y+msg)*b.layer_scalar)
    if h in (26,28,29,35,38,39,40,41):
        j={26:14293,28:11507,29:12826,35:12025,38:13855,39:1480,40:7205,41:5948}[h]
        r['unit'+str(h)]=npy(prod[:,1,j%net.NN])
    if h in (26,28):r['at'+str(h)]=npy(p[:,(3 if h==26 else 13)%net.NH,1,-2])

def finish_text(net,a):
    r=a['record']
    ref=0 if net.is_toy else 29119
    X=a['x'].reshape(2,len(labels),3,net.D)
    np.testing.assert_allclose(X[0,:,:2],X[1,:,:2],atol=.002,rtol=.002)
    v=measure(net,np.concatenate([X[0],X[1,:,2:]],axis=1),ref,k=10)
    z=measure(net,a['held'],ref,k=8,mid=True)
    r.update({'end_'+k:q for k,q in v.items()})
    r.update({'read_'+k:q for k,q in z.items()})
    return r

```

## research/2026-12-28-choice/relay.py

```python
def school(net):
    if net.is_toy:
        rng=np.random.default_rng(122);ids=rng.integers(2,298,(6,net.L));ids[:,0]=2
        d=np.arange(8)%6;i=np.arange(8)%3+3;t=np.arange(8)+5
        # Make sure each earlier cell strictly precedes the recipient.
        i=np.minimum(t-2,i);yes=np.arange(len(d))<5;sel=np.arange(len(d))
    else:
        a=json.load(open(RPT/'design.json'));dd,i,t=np.array(a['sites']).T
        sel=np.flatnonzero(dd>=48)
        yes=sel<a['n'];u,d=np.unique(dd[sel],return_inverse=True);i=i[sel];t=t[sel]
        ids=np.load(OUT/'activation-store-20261107/windows/B.npy')[u].astype('i8')
        assert len(d)==160 and yes.sum()==43 and u.max()<480
        for j in [-2,-1,0,1]:assert np.array_equal(ids[d,i+j],ids[d,t+j])
        assert not set(map(tuple,ids)).intersection(map(tuple,panel()['ids']))
    x=npy(net.embed(ids)).copy()
    if not net.is_toy:net.table=None
    y=x[d,t].copy()
    return dict(x=x,y=y,d=d,i=i,t=t,yes=yes,sel=sel)

def advance(net,b,h,r):
    # The training passages are never touched by a test branch.
    d,i,t,x,y=[r[k]for k in ('d','i','t','x','y')]
    for s in sl(len(x),5):
        z,past,_=whole(net,b,h,dev(net,x[s]))
        which=np.where((d>=s.start)&(d<s.stop))[0]
        if len(which):
            k0=ix(net,d[which]-s.start)
            kv=(None,past[1][k0],past[2][k0])
            hide=(np.arange(net.L)[None,:]==i[which,None])[:,None,None,:] if h<36 else None
            new=single(net,b,h,dev(net,y[which,None]),ix(net,t[which,None]),kv,
                      None if hide is None else dev(net,hide))
            y[which]=npy(new[:,0])
        x[s]=npy(z)

def pairdiff(net,r):
    d,i,t,x,y=[r[k]for k in ('d','i','t','x','y')]
    dx=x[d,t]-y
    dx[:,parts(net.is_toy)['Norm']]=0
    return dx[r['yes']].mean(0),dx[~r['yes']].mean(0)

```

## research/2026-12-28-choice/cause.py

```python
def source(net):
    if net.is_toy:
        p=np.random.default_rng(46).normal(size=net.D).astype('f')*.1
        return p,np.ones(12,'f')
    # Typical pre-norm ratios from the first seven comparisons; 43-pair
    # direction itself is measured with entirely separate spelling/content.
    v=np.load(DEST/'relay.npz')['raw29']
    t=np.load(OLD/'turning_point/where.npz')
    factor=(rms(t['states'][29,1:,0])/rms(t['mid'][29:41,1:,0])).mean(1)
    return v,factor

def gate_weights(net,b,h,direction):
    gain=b.pre_feedforward_layernorm.weight
    v=dev(net,direction)*gain
    g=npy(b.mlp.gate_proj.weight@v)
    u=npy(b.mlp.up_proj.weight@v)
    order=np.argsort(-abs(g))
    k=16 if net.is_toy else 256
    a=np.zeros(net.NN,bool);a[order[:k]]=1
    c=np.zeros_like(a);c[order[:(3 if net.is_toy else 32)]]=1
    sham=g*np.random.default_rng(581+h).choice([-1.,1.],len(g)).astype('f')
    return g,u,sham,a,c

def prepare(net,b,h,vec,r,record):
    g,u,sham,a,c=gate_weights(net,b,h,vec)
    # Each variant reads its own live residual. Only the direct edit to
    # a particular reader differs. At H41, 'all' and the arms excluding
    # some of it regain the direct component, 'only' arms do not.
    access=np.zeros((len(labels),3),'f')
    for name,mod in [
        ('all','agu'), ('A','a'), ('G','g'), ('U','u'),
        ('no.A','gu'),('no.G','au'),('no.U','ag'),('no.G.256','au'),('no.G.rest','au'),
        ('G.first' if h<35 else 'G.second','g'),
        ('no.G.first','au' if h<35 else 'agu'),
        ('no.G.second','agu' if h<35 else 'au')]:
        for idx,sym in enumerate('agu'):access[J[name],idx]=float(sym in mod)
    info=[g,u,sham,a,c]
    record['weights'+str(h)]=np.stack((g,u),1)
    record['scale'+str(h)]=r
    return [dev(net,access[:,j,None]) for j in range(3)], [dev(net,p)for p in info]

def recv(net,b,h,prior,x,pos,d,cal,sgn,term):
    (qadd,gadd,uadd),(bias,upbias,sham,sel,small)=term
    B,U,A,D=x.shape
    flat=x.reshape(B,-1,D)
    loc=pos.repeat_interleave(A,1)
    q,k,v=qkv(net,b,h,(x+d*qadd).reshape_as(flat),loc)
    _,K,V=qkv(net,b,h,prior,onlykv=True)
    w=q@rep(net,b,K).transpose(-1,-2)
    w.masked_fill_(torch.arange(prior.shape[1],device=net.dev)[None,None,None,:]>=loc[:,None,:,None],-torch.inf)
    s=(q*rep(net,b,k)).sum(-1,keepdim=True)
    p=torch.cat([w,s],-1).mul_(b.self_attn.scaling).softmax(-1)
    y=(flat+attend(b,p[...,:-1]@rep(net,b,V)+p[...,-1:]*rep(net,b,v))).reshape_as(x)
    m=b.mlp;n=b.pre_feedforward_layernorm
    g=m.gate_proj(n(y+d*gadd))
    up=m.up_proj(n(y+d*uadd))
    # Real displacement visible to only a subset of gates. No changes to
    # up or attention beyond those declared in access.
    loc=slice(J['G.256'],J['G.32']+1)
    use=torch.stack([sel,~sel,~sel,sel,small],dim=0)
    g[:,:,loc]=torch.where(use,m.gate_proj(n(y[:,:,loc]+d)),g[:,:,loc])
    # Constant gate offsets, or controls of the same kind on the up inputs.
    g[:,:,J['fixed']]+=sgn*bias
    g[:,:,J['fixed.256']]+=sgn*(bias*sel)
    g[:,:,J['fixed.rest']]+=sgn*(bias*(~sel))
    g[:,:,J['fixed.sham']]+=sgn*sham
    up[:,:,J['fixed.up']]+=sgn*upbias
    loc=slice(J['cal.G'],J['cal.256']+1)
    g[:,:,loc]=torch.where(torch.stack([torch.ones_like(sel),sel],dim=0),
                          m.gate_proj(n(y[:,:,loc]+cal)),g[:,:,loc])
    a=m.act_fn(g)*up
    watchact=None
    if h in watch:
        ids=[i%net.NN for i in watch[h]]
        watchact=npy(a[:,:,:,ids])
    y=(y+b.post_feedforward_layernorm(m.down_proj(a)))*b.layer_scalar
    return y,watchact

```

## research/2026-12-20-position-use/packed.py

```python
def setterms(b,y,c,terms):
    d,us,take,keep=terms
    sub=c.flatten(0,1).index_select(1,us)
    alt=sub.flatten().index_select(0,take).view(len(d),len(us))*keep
    dv=(alt-sub.index_select(0,d))@b.mlp.down_proj.weight.index_select(1,us).T
    dv=dv*(b.post_feedforward_layernorm.weight*b.layer_scalar)
    m=y.flatten(0,1)
    m.index_copy_(0,d,m.index_select(0,d)+dv)

def read_alt(net,b,x,p,v,read_idx,z):
    # Each position gets only its original p[BOS]V[BOS] and p[self]V'[self].
    # No duplicated BOS permitted at these observed positions.
    h=b.self_attn
    data=b.input_layernorm(z)
    u=h.v_proj(data) if h.v_proj is not None else h.k_proj(data)
    w=net.gm.repeat_kv(h.v_norm(u.view(*z.shape[:2],-1,h.head_dim)).transpose(1,2),h.num_key_value_groups)
    n,q=p.shape[:2]
    pd=p.diagonal(dim1=2,dim2=3).gather(-1,read_idx[:,None].expand(-1,q,-1))
    pb=p[:,:,:,0].gather(-1,read_idx[:,None].expand(-1,q,-1))
    m=pb[:,:,:,None]*v[:,:,:1]+pd[:,:,:,None]*w
    return act(b,z,h.o_proj(m.transpose(1,2).flatten(2)))[0]

```

## research/2026-12-20-position-use/notice.py

```python
def modify(p,r,label):
    j=r['j'];mode=r[label]
    loc=p.add(label,j);p.watch(label,loc)
    if mode in ['prior','rescue']:p.ban(loc,[j-1],0,22)
    if mode=='prior':return loc
    prev={(b,u)for b,u,v in r['prev']}
    for i,u,v in r['forecast']:
        if mode=='both'and(i,u)not in prev:continue
        if mode=='early'and i>=15:continue
        if mode=='late'and i<15:continue
        if mode=='pirates' and (i,u)!=(14,6761):continue
        if mode=='johnny'and (i,u)!=(10,17684):continue
        if mode=='minus8'and (i,u)==(18,21435):continue
        p.edit(i,loc,u,j if mode=='rescue'else -1)
    return loc

def routes():
    defs={'26':{26:None},'28':{28:None},'26_28':{26:None,28:None},'26.3':{26:[3]},'28.13':{28:[13]},
       'pair':{26:[3],28:[13]},'except':{26:[x for x in range(32)if x!=3],28:[x for x in range(32)if x!=13]},
       'near':{26:[2,3],28:[12,13]},'B26pair':{26:[2,3]},'B28pair':{28:[12,13]},
       'all':{j:None for j in range(22,31)}}
    return defs

def design(r,T,n=None):
    p=Plan(r['ids'],n or T*2+620,T);p.r=r
    t,j,q=r['t'],r['j'],r['q']
    w=r['donor'];g=w['t']-1
    for i in range(1,T):
        d=p.add('D'+str(i),i);p.full[d,1:i]=False;p.full[d,T:d]=True
        if i<=g:p.ids[d]=w['prefix'][i]
    giver=p.col('D'+str(g))
    p.watch('native',t);p.watch('P',j);p.watch('Q',q);p.watch('other',giver)
    m=modify(p,r,'main');a=modify(p,r,'alt')
    p.changes=defaultdict(list);p.ops=[]
    opts={'native':t}
    def add(label):
        dst=p.add(label,t);p.watch(label,dst);opts[label]=dst;return dst
    def mod(label,p0,kv,bands):
        d=add(label)
        for i,heads in bands.items():
            p.changes[i].append((d,p0,kv,heads))
    for label,src in [('m',m),('a',a)]:
        for h0,h1 in [(0,57),(22,31),(26,27),(28,29),(26,29),(31,57),(57,60),(0,60)]:
            d=add(f'{label}/{h0}_{h1}')
            p.see(d,j,src,h0,h1)
        for how,band in sets.items():
            for kv in ['k','v','kv']:mod(label+'/'+how+'/'+kv,src,kv,band)
    for i in [26,28]:
        for h in range(32):mod(f'single/{i}/{h}',m,'kv',{i:[h]})
    # Cross-article intervention only on V, which carries no RoPE.
    for src,name in [(giver,'other'),(-1,'zero')]:
        for how,band in sets.items():mod(name+'/'+how,src,'v',band)
    for i in (26,28):
        mod('check/'+str(i),j,'kv',{i:None})
    for b in [26,28]:
        for hh in set([2,3,12,13]):
            d=add(f'omit/{b}/{hh}');p.noh(b,d,[j],[hh])
    # Turn off the two candidates together with no alternative V replacing them.
    d=add('omit/pair');p.noh(26,d,[j],[3]);p.noh(28,d,[j],[13])
    for name in ['m','a']:
        for b in [26,28]:
            for h in ([3] if b==26 else [13]):
                d=add(f'{name}/before{b}')
                if b>22:p.see(d,j,m if name=='m'else a,22,b)
                if b<30:p.see(d,j,m if name=='m'else a,b+1,31)
                d=add(f'{name}/except{b}.{h}')
                p.changes[b].append((d,m if name=='m'else a,'kv',[n for n in range(32)if n!=h]))
    for sgn in ['plus','minus']:p.shift(30,add(sgn),direction(r)*(1 if sgn=='plus'else -1))
    # For a subset, ask what later readers would receive and how sensitive
    # THE is to a late change of V from P. In all cases P is the original.
    give=['native','minus','plus','omit/pair',*[f'{n}/{i}'for i in ['0_57','22_31','57_60','0_60','26_27','28_29']for n in 'ma'],
          *[n+'/'+how+'/'+kv for n in 'ma'for how in ['26','28','26_28','pair','26.3','28.13','except','all']for kv in ['k','v','kv']],
          *[src+'/'+k for src in ['other','zero']for k in sets]]
    for lab in give:
        kk=opts[lab]
        for mode,source in [('without',-1),('exchange',giver)]:
            d=add(mode+'/'+lab);p.copy(57,d,kk);p.ops.append((d,source,57,60,False))
        d=p.add('Q/'+lab,q);p.watch('Q/'+lab,d)
        if lab!='native':p.see(d,t,kk,57,60)
    # Identity late swaps in two implementations.
    p.ops.append((add('fixed'),j,57,60,True))
    p.ops.append((add('live'),j,57,60,False));add('check')
    return p

```

## research/2026-12-29-switch-kl/measure.py

```python
def score(net,y,ref):
    # Logits in model precision, then normalize and integrate in float64.
    vals=[]
    for s in sl(len(y),16):
        logits=net.logits(torch.from_numpy(y[s]).flatten(0,1)).double().reshape(-1,4,net.cfg.vocab_size)
        lp=logits.log_softmax(-1)
        top=lp.argmax(-1)
        p=lp.exp()
        kl=torch.stack([1000*(p[:,a]*(lp[:,a]-lp[:,b])).sum(-1)
                        for a,b in [(0,2),(0,1),(2,3),(1,3),(0,3),(2,0)]],-1)
        gold=p.gather(-1,torch.tensor(ref[s],dtype=torch.long)[:,None,None].expand(-1,4,1))[...,0]
        tv=(p[:,0]-p[:,2]).abs().sum(-1)*.5
        vals.append((top.numpy(),gold.numpy(),kl.numpy(),tv.numpy()))
        del logits,lp,p
    top,gold,kl,tv=(np.concatenate(v) for v in zip(*vals))
    assert np.isfinite(kl).all() and kl.min()>-1.e-7
    return dict(top=top,gold=gold,tv=tv,kl=kl,
                names=['pair','hide','hide_after_pair','pair_when_hidden','both','reverse_pair'],
                conditions=['native','native_hidden','pair','pair_hidden'])

```

## research/2026-12-26-free/engine.py

```python
def qkv(net,b,h,x,p=None,onlykv=False):
    a=b.self_attn
    y=b.input_layernorm(x)
    n,t=x.shape[:2]
    def fmt(z):return z.view(n,t,-1,a.head_dim)
    cos,sin=net.pe[net.lt(h)]
    if p is None:cos,sin=cos[:,:t],sin[:,:t]
    else:cos,sin=cos[0,p],sin[0,p]
    def rope(z):return net.gm.apply_rotary_pos_emb(z,cos,sin,unsqueeze_dim=2).transpose(1,2)
    k0=fmt(a.k_proj(y))
    k=rope(a.k_norm(k0))
    v=a.v_norm(fmt(a.v_proj(y)) if a.v_proj is not None else k0).transpose(1,2)
    q=rope(a.q_norm(fmt(a.q_proj(y)))) if not onlykv else None
    return q,k,v

def rep(net,b,z):return net.gm.repeat_kv(z,b.self_attn.num_key_value_groups)

def attend(b,o):return b.post_attention_layernorm(b.self_attn.o_proj(o.transpose(1,2).flatten(-2)))

def mlp(b,y):
    return b.post_feedforward_layernorm(b.mlp(b.pre_feedforward_layernorm(y)))

def finish(b,x,o):
    y=x+attend(b,o)
    return (y+mlp(b,y))*b.layer_scalar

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

## research/2026-12-26-free/tape.py

```python
def axis(net,W):
    L=parts(net.is_toy)['Late']
    if net.is_toy:c=np.random.default_rng(432).normal(size=(300,len(L)))
    else:
        c=np.load(OUT/'late-20261219/C-H45.npy',mmap_mode='r')[:,16:,L].reshape(-1,len(L)).astype('d')
    mu=c.mean(0);c-=mu
    w=np.array(W,dtype='d')
    a=(w/(c@w.T).std(0)[:,None]).mean(0)
    a/=(c@a).std()
    return mu.astype('f'),a.astype('f')

class Meter:
    def __init__(s,net):
        s.net=net;s.L=parts(net.is_toy)['Late'];s.W=[]
    def see(s,b,h):
        k={52:19570,53:14362,55:10521,56:3193}
        if h in k:
            s.W.append(npy(b.mlp.gate_proj.weight[k[h]%s.net.NN]*b.pre_feedforward_layernorm.weight)[s.L])
    def get(s,x45):
        assert len(s.W)==4
        u,v=axis(s.net,s.W)
        return (x45-u)@v

```

## research/2026-12-20-position-use/offersign.py

```python
def modes(r):
    return ['both','projection','rest','26','28'] if r<4 else ['both']

def outputmodes(r):
    return modes(r)+['fixed_donor','later','joint']

def before(net,b,i,y,j,v,e,ds,project):
    # y is [1, heads, n, head_dim]. Original attention weights on the
    # OF→THE contact already applied. e: code of variant. ds donor index.
    h=route[i]%net.NH
    old=v[0,h,j];change=ds[:,h]-old[None]
    component=(change@project)[:,None]*project[None]
    # (both, projection, rest, 26, 28) use these codes in that order
    alt=torch.where((e==1)[:,None],component,change)
    alt=torch.where((e==2)[:,None],change-component,alt)
    if i==26:alt=alt*(e!=4)[:,None]
    if i==28:alt=alt*(e!=3)[:,None]
    return h,alt

def variants(net,b,i,a,bank,words,record,n):
    # bank is [donor,head,dim] = normalized V before O. Only the value
    # directed from j to t changes. At B57 repeat the H57 states once.
    r=a['r'];site=a['t'];j=site-1;k=a['k'];v=a['v'];obs=a['x']
    if i==57:
        a['middle']=obs.clone()
        a['mute']=obs.clone()
        obs=torch.cat([obs,obs[:n],obs[a['self']:a['self']+1].expand(n,-1),obs[:n]])
        a['x']=obs
    if i in route:
        h=route[i]%net.NH
        push(record,'seen',v[:,h,j])
    if i==29:push(record,'score',h29(net,b,obs))
    if i==45:push(record,'z',z45(net,obs)[0])
    if i in [26,28]:
        assert torch.max(abs(bank[a['self'],h]-v[0,h,j]))<2e-5
    if i>=57:
        # Three extra readers replicate each early full swap and normal T.
        # The first gets a single shared comparison. The others get the
        # late value from their own donor, with or without the early swap.
        origin=v[0,:,j][None].expand(n*len(modes(r)),-1,-1)
        other=bank[a['control']][None].expand(n,-1,-1)
        last=torch.cat([origin,other,bank,bank])
    for s in indices(len(obs),420):
        p,y,w=current(net,b,i,obs[s],k,v,site)
        if i in route:
            ids=a['d'][s];e=a['e'][s]
            h,diff=before(net,b,i,y,j,v,e,bank.index_select(0,ids),words[i])
            y[:,h]+=p[:,h,:,j:j+1]*diff
            push(record,'take',p[0,h,:,j])
        if i>=57:
            # Donor for the extra variants only, native rows get an
            # exactly zero adjustment. Separate silent states keep their
            # live V, BOS and the current variant's attention.
            y+=p[:,:,:,j:j+1]*(last[s].transpose(0,1)[None]-v[:,:,j:j+1])
            end=min(len(a['mute']),s.stop)
            if s.start<end:
                sub=slice(s.start,end);ws=a['mute'][sub]
                pos=idx(net,np.full(len(ws),site))
                _,_,w0=qkv(net,b,i,ws[None],pos)
                pv=p[:,:,:len(ws)]
                silent=pv[:,:,:,:1]*v[:,:,:1]+pv[:,:,:,-1:]*w0
                aa=b.self_attn.o_proj(silent.transpose(1,2).flatten(2))
                a['mute'][sub]=act(b,ws[None],aa)[0][0]
        yy=act(b,obs[None,s],b.self_attn.o_proj(y.transpose(1,2).flatten(2)))[0][0]
        obs[s]=yy
    # For every intervention on the original source, the early input is
    # unchanged. Check this directly through all 60-26 blocks. At the last
    # three, omit only the fixed comparison from this test.
    loc=[a['self']+n*k for k,v0 in enumerate(outputmodes(r)if i>=57 else modes(r))if v0!='fixed_donor']
    return float((obs.index_select(0,idx(net,loc))-a['ref']).norm(dim=-1).max()/a['ref'].norm().clamp_min(1e-8))

def project(net,folder,sig,plans,x,c):
    # The true next word, a forced THE after a source, and the distribution
    # at the source itself are measured separately.
    n=len(c);sel=idx(net,[[r['i'],r['j']]for r in sig['rows']])
    col=np.array([[sig['the'],r['favorite'],r['next']]for r in sig['rows']])
    base=mout(net,x[sel[:,0],sel[:,1]],cols=col)
    compare=mout(net,c,cols=np.array([[r['later'],r['favorite']]for r in sig['rows']]))
    save(folder/'source.npz',**base)
    save(folder/'conditional.npz',**compare)
    for h,(a,z) in enumerate(zip(plans,sig['recv'])):
        guard(net)
        # P(own answer), P(fixed rival), P(leading answer to source + THE),
        # P(leading answer at source), P(printed word after source).
        cols=np.column_stack([np.full(n,z['target']),np.full(n,z['rival']),compare['ids'][:,0],base['ids'][:,0],col[:,2]])
        sub=folder/str(h);sub.mkdir(exist_ok=True)
        for key,k,m,top in [('x','answer',False,7),('mute','mute',False,4),('middle','lens',True,8)]:
            val=a[key].view(-1,n,net.D)
            c0=None if m else np.tile(cols,(len(val),1))
            save(sub/(k+'.npz'),**mout(net,val,k=top,cols=c0,mid=m))
        log('observed',h)

```
