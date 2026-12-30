# Apostrophes method excerpts

These original computations depend on the research archive. Read them as a specification. Run the standalone scripts in this repository for the saved measurements.

## research/2026-12-21-buffer/kinds_bands.py

```python
def build():
    G, norm = kinds.group_index()
    coef = np.load(OUT / 'copy-heads.npz')['coef'][:, :, 0]
    net, gain, table, mu, C = kinds.vocab()
    fit = json.loads((ROOT / 'assets/data/gemma-base-jlens-fits.json').read_text())['fits']['independent200']
    full = np.load(ROOT / fit['path'], mmap_mode='r')
    keep = torch.ones(5376); keep[torch.as_tensor(norm)] = 0
    NH = net.NH
    _, _, _, S, N, tag = panel.load()
    out = {}
    for lo, hi in BANDS:
        acc = torch.zeros(N, 128, 5376); nh = 0
        for i in range(lo, hi + 1):
            pre = f'model.language_model.layers.{i}.'
            O = net.get(pre + 'self_attn.o_proj.weight').float()
            vn = pre + 'self_attn.v_proj.weight'
            V = net.get(vn if vn in net.where else pre + 'self_attn.k_proj.weight').float()
            gin = net.get(pre + 'input_layernorm.weight').float(); gout = net.get(pre + 'post_attention_layernorm.weight').float()
            hd = O.shape[1] // NH; nkv = V.shape[0] // hd; gs = NH // nkv
            Oh = O.view(5376, NH, hd); m = coef[i] > 0.3; nh += int(m.sum())
            Og = torch.stack([Oh[:, [h for h in range(j * gs, (j + 1) * gs) if m[h]]].sum(1) if any(m[j * gs:(j + 1) * gs]) else torch.zeros(5376, hd)
                              for j in range(nkv)], 1).reshape(5376, nkv * hd)
            X = torch.from_numpy(np.asarray(np.load(S / f'H{i:02d}.npy', mmap_mode='r'), dtype='f'))
            nx = X * nap.rms_inv(X, 1e-6) * gin
            u = (nx @ V.T).view(N, 128, nkv, hd)
            v = (u * (u.square().mean(-1, keepdim=True) + 1e-6).pow(-0.5)).reshape(N, 128, nkv * hd)
            J = torch.from_numpy(np.ascontiguousarray(full[i], dtype='f')) / fit['passages']
            A = ((Og * (gout * keep)[:, None]).T @ J.T) * gain
            y = v @ A
            den = ((y.reshape(-1, 5376) @ C) * y.reshape(-1, 5376)).sum(-1).clamp_min(1e-20).sqrt()
            acc += y / den.median()
            del O, V, J, X, nx, u, v, y, A
        out[f'cop_{lo}_{hi}'] = (acc / (hi - lo + 1)).numpy().astype('f2')
        print(lo, hi, 'copying heads', nh, flush=True)
    np.savez(OUT / f'kinds-bands{tag}.npz', **out)
    print('saved')
```

## research/2026-12-29-college-cities/analysis.py

```python
"""Geography sanity check, all 16 city substitutions. Run after cities.py.
NCES directory https://nces.ed.gov/ipeds/datacenter/data/HD2023.zip
Qualifying school data for a second analysis, set up before looking at output rankings.
"""
from cities import *
import csv,io,zipfile,math,collections
rows=list(csv.DictReader(io.StringIO(zipfile.ZipFile(out/'HD2023.zip').read('HD2023.csv').decode('utf-8-sig',errors='replace'))))
schools=[r for r in rows if r['SECTOR'] in ['1','2'] and r['UGOFFER']=='1' and r['DEGGRANT']=='1' and r['CYACTIVE']=='1' and int(r['FIPS'])<=56]
def xy(r):return [float(r['LATITUDE']),float(r['LONGITUD'])]
states='MA PA PA MD DC IL MN TN NC NC FL OR CO TX WA WI'.split()
c=list(pairs)
centers={k:np.median([xy(r) for r in schools if r['CITY']==k and r['STABBR']==state],0) for k,state in zip(c,states)}
assert all(np.shape(v)==(2,) for v in centers.values())
def dist(x,y):
    lat,lon,lat2,lon2=np.radians([*x,*y])
    return 12742*np.arcsin(np.sqrt(np.sin((lat-lat2)/2)**2+np.cos(lat)*np.cos(lat2)*np.sin((lon-lon2)/2)**2))
def first(r):return r['INSTNM'].split()[0]
counts=collections.Counter(first(r).casefold() for r in schools)
def keep(t):
    return len(t)>=4 and t.isalpha() and counts[t.casefold()]==1 and len(encode(' '+t))==1 and t not in names
# Schools within 100km of exactly one of the 16 cities and with a unique initial word token.
fixed=[(k,x) for k in c for x in pairs[k]]
directory=[]
for r in schools:
    t=first(r)
    if not keep(t):continue
    close=[k for k in c if dist(centers[k],xy(r))<=100.]
    if len(close)==1:directory.append((close[0],t))
if '--setup' in sys.argv:
    print(len(schools),len(directory),directory)
    raise SystemExit(0)
data=np.load(out/'city.npz')
assert names==list(data['names'])
logits=data['logits']
print('first max difference',abs(logits[:,0]-logits[0,0]).max())
print('final min max, tokens',data['p'].min(0),data['p'].max(0),np.unique(data['answer']))
ix=[names.index(k) for k in c]
z=logits[ix,1]
def check(test,label):
    scores=[]
    print(label)
    for k,t in test:
        token=encode(' '+t)[0]
        l=z[:,token]
        j=c.index(k)
        rank=(l>l[j]).sum()+1
        scores.append((k,t,int(rank),c[l.argmax()],int((z[j]>l[j]).sum()+1)))
    for city in c:print(city,*[s[1:] for s in scores if s[0]==city])
    ranks=np.array([s[2] for s in scores])
    print(len(ranks),'hits',int((ranks==1).sum()),'top3',int((ranks<=3).sum()),'median',np.median(ranks),'per-city',sum(any(s[2]==1 and s[0]==k for s in scores) for k in c))
    return scores
results={label:check(test,label) for test,label in [(fixed,'planned'),(directory,'directory')]}
def w(i):return decode(i).replace(' ','·')
print('Rank of Atlanta tokens, then unfiltered H57 top 12')
ati=[encode(' '+v)[0] for v in ['Sewanee','Furman','Berry','Mercer','Emory']]
res={}
for n,l in zip(names,logits):
    r=np.argsort(-l[1])
    ranks=(np.argsort(r)[ati]+1).tolist()
    six=[w(k) for k in r[:12]]
    print(n,ranks,*six)
    res[n]=[ranks,six]
(out/'summary.json').write_text(json.dumps(dict(prefixes=results,readouts=res),indent=1,ensure_ascii=False))
assert np.array_equal(data['ids'],design()[0])
assert np.array_equal(np.load('outputs/buffer-20261221/free-reading.npz')['L57'][42,[14,74,113]],np.argsort(-logits[0])[:,:6])
assert (logits[:,0]==logits[0,0]).all()
assert all(decode(v)=='s' for v in data['answer'].flatten())
for a,b in [(1,' Whitman'), (2,' gold')]:
    t=encode(b)[0]
    print('token',b,'at',data['at'][0,a],dict(zip(names,(1+(logits[:,a]>logits[:,a,t,None]).sum(1)).tolist())),'(one-based)')
for test in (fixed,directory):
    targ=np.array([c.index(k) for k,x in test])
    word=np.array([encode(' '+w)[0] for k,w in test])
    win=z[:,word].argmax(0)
    m=np.zeros((16,16),dtype=int)
    np.add.at(m,(targ,win),1)
    rng=np.random.default_rng(64)
    perms=np.argsort(rng.random((10000,16)),axis=1)
    hits=m[np.arange(16),perms].sum(1)
    print('Observed wins',m.trace(),'vs shuffled assignments mean',hits.mean(),'range',hits.min(),hits.max())
    top=(z[:,None,:]>z[:,word,None]).sum(-1)<6
    match=top[targ,np.arange(len(word))].sum()
    print('Top six in paired cities',match,'of',len(word),'in rest',top.sum()-match,'of',len(word)*15)
```
