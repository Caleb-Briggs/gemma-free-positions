# Milan method excerpts

These original computations depend on the research archive. Read them as a specification. Run the standalone scripts in this repository for the saved measurements.

## research/2026-12-26-milan/cross_fixed.py

```python
def run():
    import numpy as np
    from forks import aw, machine, mw, net_for, qkv, read, torch

    data = read(DEST / "milan.json")
    ids = read(SRC / "windows.json")[DOC]["ids"]
    assert [data["rows"][t-1]["token"].strip() for t in (29, 30, 39)] == ["up", "-", "from"]
    positions = [30, 39]
    targets = torch.tensor([ids[t+1] for t in positions])
    assert targets.tolist() == [data["rows"][t-1]["winner_id"] for t in positions]
    edits = [(False, False), (True, False), (False, True), (True, True)]

    def step(net, x, i):
        b = net.block(i)
        att = b.self_attn
        q, k, v = qkv(net, b, i, x)
        def repeat(z):
            return net.gm.repeat_kv(z, att.num_key_value_groups)
        # Replica zero is the clean prefix at this depth. Every replica
        # reads its own values using those same clean attention weights.
        scores = (q[:1] @ repeat(k[:1]).transpose(-1, -2)) * att.scaling + net.mask
        p = scores.softmax(-1).repeat(len(edits), 1, 1, 1)
        for j, (left, right) in enumerate(edits):
            if left:
                p[j, :, 30, 29] = 0
            if right:
                p[j, :, 39, 30] = 0
        h = x + aw(b, (p @ repeat(v)).transpose(1, 2).flatten(-2))
        return (h + mw(b, h)) * b.layer_scalar

    def saved(i):
        return torch.tensor(np.load(SRC / f"H{i}.npy", mmap_mode="r")[DOC, :STOP])

    with machine(18), torch.inference_mode():
        net = net_for(np.array([ids[:STOP]]))
        x = saved(57)[None].repeat(len(edits), 1, 1)
        for i in (57, 58, 59):
            x = step(net, x, i)
            print("Replayed block", i, flush=True)
        ref = saved(60)
        error = ((x[0] - ref).norm(dim=-1) / ref.norm(dim=-1)).max().item()
        assert error < 0.0003, error
        lp = net.logprobs(x[:, positions].flatten(0, 1)).reshape(len(edits), 2, -1)
        p = lp.gather(2, targets[None, :, None].expand(len(edits), -1, 1)).squeeze(2).exp().numpy()

    muted = data["muted_values"]
    for j, (left, right) in enumerate(edits):
        assert abs(p[j, 0] - muted["30"]["29" if left else "intact"]["p"]) < 2e-5
        if not left:
            assert abs(p[j, 1] - muted["39"]["30" if right else "intact"]["p"]) < 2e-5
    result = dict(prefix=data["prefix"], positions=positions, targets=["to", " Milan"],
                  model=data["model"], max_relative_error=error,
                  method="B57–59. Freeze all attention probabilities to the clean run. Omit the marked value contributions after softmax without renormalizing. Recompute all values, residuals and MLPs in each replica.",
                  trials=[dict(omit_up_to_hyphen=l, omit_hyphen_to_from=r, p=p[j].tolist())
                          for j, (l, r) in enumerate(edits)])
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    print(text)
    (DEST / "cross-fixed.json").write_text(text + "\n")
```

## research/2026-12-26-milan/cross.py

```python
def run():
    import numpy as np
    from forks import aw, machine, make_tok, mw, net_for, qkv, read, torch
    doc = read(SRC/"windows.json")[DOC]["ids"]
    a = read(DEST/"milan.json")
    t0, t1 = 30, 39
    steps = (57,58,59)
    tests = [("ordinary", (), ())]
    for key in ["omit value", "ban"]:
        for l, r in [(steps, ()), ((), steps), (steps, steps)]:
            tests.append((key, l, r))
        for i in steps:
            tests.extend([(key, (i,), ()),(key, (), (i,))])
    tok = make_tok()

    def step(net,x,i):
        b = net.block(i)
        att = b.self_attn
        def repeat(u):
            return net.gm.repeat_kv(u, att.num_key_value_groups)
        q,k,v = qkv(net,b,i,x)
        z = (q @ repeat(k).transpose(-1,-2))*att.scaling + net.mask
        def edit(arr,method,val):
            for j,(mode,left,right) in enumerate(tests):
                if method != mode:
                    continue
                if i in left:
                    arr[j,:,t0,t0-1] = val
                if i in right:
                    arr[j,:,t1,t0] = val
        edit(z,"ban",-torch.inf)
        p = z.softmax(-1)
        edit(p,"omit value",0.)
        h = x + aw(b,(p@repeat(v)).transpose(1,2).flatten(-2))
        return (h+mw(b,h))*b.layer_scalar

    with machine(18):
        # Work only through 'from'. All later tokens are causally inaccessible.
        ix = [30,31,32,39]
        net = net_for(np.array([doc[:40]]))
        x0 = torch.tensor(np.load(SRC/"H57.npy",mmap_mode="r")[DOC,:40])
        x = x0[None].repeat(len(tests),1,1)
        for i in steps:
            x = step(net,x,i)
        gold = torch.tensor(np.load(SRC/"H60.npy",mmap_mode="r")[DOC,:40])
        err = ((x[0]-gold).norm(dim=-1)/gold.norm(dim=-1)).max().item()
        assert err < .0003,err
        out = net.logprobs(x[:,ix].flatten(0,1)).reshape(len(tests),4,-1)
        target = torch.tensor([doc[j+1] for j in ix])
        pp = out.gather(-1, target[None,:,None].expand(len(tests),-1,-1))[:,:,0].exp().numpy()
        tops = out.argmax(-1).tolist()
        assert np.allclose(pp[0], [a["rows"][t-1]["p"] for t in ix], atol=2e-5)
        for j,(mode,left,right) in enumerate(tests):
            if not left:
                assert np.allclose(pp[j,:3],pp[0,:3],atol=2e-5)
            if not right and left:
                pair = tests.index((mode,left,steps)) if left == steps else 0
                if pair:
                    assert np.allclose(pp[j,:3],pp[pair,:3],atol=2e-5)

    records = []
    for j,(mode,left,right) in enumerate(tests):
        winners = [tok.decode([u],skip_special_tokens=False) for u in tops[j]]
        records.append(dict(mode=mode,up_to_hyphen=left,hyphen_to_from=right,
                            p=pp[j].tolist(),winners=winners))
        print(mode,left,right,[round(float(v)*100,4) for v in pp[j]],winners)
    info = dict(positions=ix,targets=[tok.decode([u]) for u in target.tolist()],
                max_relative_error=err,
                conventions="Exact same 40-token input through 'from', including BOS. "
                "Ban = set this query-key score to minus infinity. Omit value = leave its "
                "weight in the denominator and omit its contribution in every head. "
                "All positions recompute from H57. Every subsequent attention pattern is live.",
                trials=records)
    (DEST/"cross.json").write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
```

## research/2026-12-28-hyphen/visibility.py

```python
def cases():
    # A = article before up, U = up, H = first hyphen, T = intervening to.
    # Each string lists the visible past (in addition to BOS) for one reader.
    prefix = ["AU", "A", "", "U"]
    for a, b, c in product(prefix, repeat=3):
        for h, ht in product(["H", ""], ["HT", "H", "T", ""]):
            yield (a, b+h, c+ht)
    # Is a particular earlier word responsible for the result without up?
    for k in range(1, 29):
        for p in ["only"+str(k), "except"+str(k)]:
            yield (p, p+"H", p+"HT")

def sources(tag):
    tag = tag.replace("F","U")
    prefix = tag.rstrip("HT")
    earlier = set(range(1, 29))
    if prefix.startswith("only"):
        out = {int(prefix[4:])}
    elif prefix.startswith("except"):
        out = earlier - {int(prefix[6:])}
    else:
        out = earlier if "A" in prefix else set()
    return out | {i for i, letter in enumerate("UHT", 29) if letter in tag}

def run(toy):
    import numpy as np
    from forks import torch, make_tok, net_for, whole, qkv, aw, mw, nap
    plans = list(cases())
    assert len(set(plans)) == len(plans) == 568
    if toy:
        net = nap.Net.toy(L=33)
        x = torch.randn(1, 33, net.D)
        donor = [torch.randn(1,1,net.D) for _ in range(3)]
    else:
        doc = json.loads((SRC / "windows.json").read_text())[63]
        assert doc["row"] == 4239
        ids = np.asarray(doc["ids"])[None, :34]
        tok = make_tok()
        def name(k):
            return tok.decode([int(k)], skip_special_tokens=False)
        assert [name(k) for k in ids[0, 29:]] == [" up", "-", "to", "-", "date"]
        def load(h):
            return torch.tensor(np.load(SRC / f"H{h}.npy", mmap_mode="r")[63:64,:33].astype("f"))
        net = net_for(ids[:, :33])
        x = load(57)
        try:
            with np.load(PANEL/"reading.npz") as saved:
                assert [name(k) for k in saved["ids"][54,73:78]] == [" Face","-","to","-","Face"]
                face = int(saved["ids"][54,77])
            donor = [torch.tensor(np.load(PANEL/f"H{h}.npy",mmap_mode="r")[54:55,73:74].astype("f"))
                     for h in (57,58,59)]
        except OSError:
            donor = None
            print("No donor on disk. Running visibility tests only.")

    # Share identical branches up to each reader. All active suffix keys and
    # values are recomputed at each block, with their real position indices.
    if donor is not None:
        for f,g in product(["AU","AF"],repeat=2):
            for tail in ("AUHT","AFHT","AHT","T","HT","AUH","AFH"):
                if "F" in f+g+tail:
                    plans.append((f,g+"H",tail))
    nodes = list(dict.fromkeys(p[:i] for i in (1, 2, 3) for p in plans))
    index = {p:i for i,p in enumerate(nodes)}
    pos = torch.tensor([29+len(p) for p in nodes])
    mask = torch.full((len(nodes), 30+len(nodes)+int(donor is not None)), -torch.inf)
    for j,p in enumerate(nodes):
        s = sources(p[-1])
        t = int(pos[j])
        assert all(1 <= i < t for i in s)
        mask[j, 0] = mask[j, 30+j] = 0
        for i in s:
            mask[j, i if i < 30 else 30+index[p[:i-29]]] = 0
        if "F" in p[-1]:
            # Exactly one of two copies of up is visible, with identical keys.
            mask[j,29], mask[j,-1] = -torch.inf, 0
    y = x[:,pos].clone()
    full = ("AU","AUH","AUHT")
    idx = [index[full[:i]] for i in (1,2,3)]
    if toy:
        sample = plans[:568:27]
        direct = x.repeat(len(sample),1,1)
        manual = net.mask.repeat(len(sample),1,1,1)
        for j,p in enumerate(sample):
            for i,s in enumerate(p,30):
                for k in range(1,i):
                    if k not in sources(s):
                        manual[j,:,i,k] = -torch.inf
    for h in range(net.NB-3,net.NB):
        b = net.block(h)
        a = b.self_attn
        x, (_,k0,v0) = whole(net,b,h,x)
        q,k,v = qkv(net,b,h,y,pos[None])
        kk = net.gm.repeat_kv(torch.cat([k0[:,:,:30],k],2),a.num_key_value_groups)
        vv = net.gm.repeat_kv(torch.cat([v0[:,:,:30],v],2),a.num_key_value_groups)
        if donor is not None:
            fv = qkv(net,b,h,donor[h-(net.NB-3)],torch.tensor([[29]]))[-1]
            kk = torch.cat([kk,kk[:,:,29:30]],2)
            vv = torch.cat([vv,net.gm.repeat_kv(fv,a.num_key_value_groups)],2)
        vals = []
        for lo in range(0,len(nodes),64):
            z = (q[:,:,lo:lo+64] @ kk.transpose(-1,-2))*a.scaling
            vals.append((z+mask[lo:lo+64]).softmax(-1) @ vv)
        mid = y + aw(b,torch.cat(vals,2).transpose(1,2).flatten(-2))
        y = (mid+mw(b,mid))*b.layer_scalar
        torch.testing.assert_close(y[:,idx],x[:,30:],rtol=.0002,atol=.002)
        if donor is not None:
            # Swapping only the value that reaches to cannot affect the
            # second hyphen until the next block, or if to is masked.
            for tail in (["AUH","AUHT"] if h==net.NB-3 else ["AUH"]):
                torch.testing.assert_close(y[:,index["AU","AFH",tail]],y[:,index["AU","AUH",tail]],
                                           rtol=.0002,atol=.002)
        if toy:
            direct = b(direct,position_ids=torch.arange(33)[None],attention_mask=manual,
                       position_embeddings=net.pe[net.lt(h)], shared_kv_states={})
            for j,p in enumerate(sample):
                check = [index[p[:i]] for i in (1,2,3)]
                torch.testing.assert_close(y[0,check],direct[j,30:],rtol=.0001,atol=.00001)
        del a,b,kk,vv
    if toy:
        print("Passed independent masked replays on a small random decoder.")
        return
    ref = load(60)
    err = float(((x-ref).norm(dim=-1)/ref.norm(dim=-1)).max())
    assert err < .0004,err
    records = []
    for chunk in y[0].split(48):
        prob = net.logprobs(chunk).exp()
        for row in prob:
            j = len(records)
            target = int(ids[0,pos[j]+1])
            values,top = row.topk(5)
            records.append(dict(visible=nodes[j],p=float(row[target]),
                                rank=1+int((row>row[target]).sum()),
                                top=[[name(k),float(v)] for k,v in zip(top,values)]))
            if donor is not None:
                records[-1]["p_face"] = float(row[face])
    old = json.loads(BASE.read_text())
    errors = []
    for pref,label in zip(["AU","A","","U"],["native","prior word absent","no prior words","prior word only"]):
        plan = (pref,pref+"H",pref+"HT")
        case = [c[0] for c in old["cases"]].index(label)
        for j in range(3):
            p = records[index[plan[:j+1]]]["p"]
            errors.append(abs(p-old["trials"][0]["p"][case][j][j]))
        print(label, [round(100*records[index[(pref,pref+"H",pref+tail)]]["p"],7)
                      for tail in ("HT","H","T","")])
    print("Max error vs. 12 original probabilities",max(errors))
    assert max(errors)<.00005
    result = dict(model="Gemma 4 31B base",source="FineWeb C 4239",tokens=[name(k) for k in ids[0]],
                  mask="B57-59 pre-softmax, BOS and self retained. Visible past for readers 30,31,32 in order. "
                       "A=1:28 inclusive, U=29 up, H=30 first hyphen, T=31 to. only/except index into A. "
                       "F=U with only its value replaced at that reader from ' Face' (FineWeb B1054, "
                       "position 73, saved FP16 states). p for next printed token after last reader in visible.",
                  max_error=max(errors),
                  state_error=err,results=records)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)+"\n")
    if donor is not None:
        for plan,label in [(("AF","AFH","AFHT"),"source V"),(("AU","AUH","AFHT"),"source V at last")]:
            case = [c[0] for c in old["cases"]].index(label)
            datum = records[index[plan]]
            diff = np.abs(np.array([datum["p"],datum["p_face"]])-old["trials"][0]["p"][case][2][2:4])
            print("Donor vs full replay of",label,diff)
            assert diff.max() < .003
```
