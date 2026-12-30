"""Independent CPU recipe for individual switch and transplant trials.

Pass --starter pointing to the pinned free-tokens download. Always use
a trusted starter, as this imports its Python code. No automatic fetches.
"""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/switch'


def windows(folder, a):
    docs = []
    for n in (48, 96):
        with np.load(folder / f'positions{n}.npz', allow_pickle=False) as z:
            docs.append(z['ids'])
    ids = np.concatenate(docs)
    assert np.array_equal(ids[a['d'], a['t']], a['current'])
    return ids


def run(args, a, ids):
    import fcntl
    import psutil
    import torch
    sys.path.insert(0, str(args.starter.resolve()))
    from last_three import block, config, Checkpoint
    from transformers.models.gemma4 import modeling_gemma4 as gm
    torch.set_num_threads(2)
    # Four rows per text. Pair rows 2 and 3 get the early edit. Rows 1
    # and 3 get the late cut. Patch only the final target row in each text.
    with np.load(DATA / 'messages.npz', allow_pickle=False) as z:
        donor = {h: torch.from_numpy(z[f'v{h}'][1]) for h in [26, 28]}
    i, j = a['the'][[args.source, args.destination]]
    t, u = int(a['t'][i]), int(a['t'][j])
    with torch.inference_mode(), open('/tmp/exploration2-local-model.lock', 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if psutil.virtual_memory().available < 20_000_000_000:
            raise MemoryError('Need 20 GB available before opening decoder blocks')
        ck, cfg = Checkpoint(args.model), config(args.model)
        rot = gm.Gemma4TextRotaryEmbedding(cfg)
        embedding = 'model.language_model.embed_tokens.weight'
        scale = torch.tensor(cfg.hidden_size ** .5).bfloat16().float()

        def initialize(row):
            query = int(a['t'][row])
            tokens = ids[a['d'][row], :query+1]
            h = torch.stack([ck.get(embedding, slice(int(k), int(k)+1))[0] for k in tokens])
            return (h * scale).unsqueeze(0).repeat(4, 1, 1)

        def step(x, b, h, edit):
            n, l, _ = x.shape
            qkv = b.input_layernorm(x)
            att = b.self_attn
            def shape(y):
                return y.reshape(n, l, -1, att.head_dim)
            cos, sin = rot(x, torch.arange(l)[None], cfg.layer_types[h])
            def rope(y):
                return gm.apply_rotary_pos_emb(y, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            def expand(y):
                return gm.repeat_kv(y, att.num_key_value_groups)
            q = rope(att.q_norm(shape(att.q_proj(qkv))))
            k0 = shape(att.k_proj(qkv))
            k = expand(rope(att.k_norm(k0)))
            v0 = k0 if att.v_proj is None else shape(att.v_proj(qkv))
            v = expand(att.v_norm(v0).transpose(1, 2))
            s = (q @ k.transpose(-1, -2)) * att.scaling
            s.masked_fill_(torch.ones((l, l), dtype=torch.bool).triu(1), -torch.inf)
            if h >= 57:
                s[1::2, :, -1, 2:-1] = -torch.inf
            alpha = s.softmax(-1)
            z = alpha @ v
            if edit and h in donor:
                jh = {26: 3, 28: 13}[h]
                z[2:, jh, -1] += alpha[2:, jh, -1, -2, None] * (donor[h] - v[2:, jh, -2])
            y = x + b.post_attention_layernorm(att.o_proj(z.transpose(1, 2).flatten(-2)))
            return (y + b.post_feedforward_layernorm(b.mlp(b.pre_feedforward_layernorm(y)))) * b.layer_scalar

        src, dst = initialize(i), initialize(j)
        for h in range(60):
            if h == args.depth:
                dst[:, u] = src[:, t]
            b = block(ck, cfg, h)
            if h < args.depth:
                src = step(src, b, h, True)
            dst = step(dst, b, h, False)
            del b
        h60 = dst[:, u]
        norm = h60 * (h60.square().mean(-1, keepdim=True) + cfg.rms_norm_eps).rsqrt()
        cap = float(cfg.final_logit_softcapping)
        probs = (cap * torch.tanh(ck.vocab(norm) / cap)).double().softmax(-1).numpy()
        if i == j:
            ref = a['home_logp'][i, :2].reshape(4, 2)
            top = a['home_ids'][i, :2, :, 0].ravel()
        else:
            pair = np.flatnonzero((a['path'] == [i, j]).all(1)).item()
            idx = (pair, args.depth - 29)
            ref = a['path_logp'][idx].reshape(4, 2)
            top = a['path_ids'][idx][..., 0].ravel()
        print("Order: native intact / native cut / edited intact / edited cut")
        print("Fresh top IDs", probs.argmax(1), "archive", top)
        print("Fresh P(source, destination)\n", probs[:, a['ref'][[i, j]]])
        print("Archived P(source, destination)\n", np.exp(ref))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starter", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--source", type=int, choices=range(5), default=0)
    parser.add_argument("--destination", type=int, choices=range(5), default=3)
    parser.add_argument("--depth", type=int, choices=range(29, 58), default=57)
    args = parser.parse_args()
    with np.load(DATA / 'trade.npz', allow_pickle=False) as f:
        a = dict(f)
    ids = windows(args.starter, a)
    print("Checked all archived trial inputs against starter positions.")
    if args.model is not None:
        run(args, a, ids)
