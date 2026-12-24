"""Compare PLE intermediate stages on prompt ids [760,6511,314,9338,369] against GPU test_layers dump."""
import math, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch_full_ref as ref

ids = [760, 6511, 314, 9338, 369]
L = len(ids)
pp = "model.language_model.layers.1.ple"
mults = ref.np_tensor(pp + ".ple_embedding.layer_multipliers")
hoffs = ref.np_tensor(pp + ".ple_embedding.ngram_heads_offsets")
hsz = ref.np_tensor(pp + ".ple_embedding.ngram_heads_vocab_sizes")
eos = 248044
th = [eos, eos] + list(ids)
emb = np.zeros((L, 16, 128), dtype=np.float32)
rows = np.zeros((L, 16), dtype=np.uint32)
for m in range(L):
    hpos = 2 + m
    pe = max([j for j in range(hpos) if th[j] == eos], default=-1)
    ps = hpos - (pe + 1)
    sv = [th[hpos - s] if (ps >= s and hpos - s >= 0) else eos for s in range(3)]
    for ngram in (2, 3):
        mix = (sv[0] * int(mults[0])) ^ (sv[1] * int(mults[1]))
        if ngram == 3:
            mix ^= sv[2] * int(mults[2])
        mix = (mix + (1 << 63)) % (1 << 64) - (1 << 63)
        lo = (ngram - 2) * 8
        for k in range(8):
            hi = lo + k
            row = mix % int(hsz[hi]) + int(hoffs[hi])
            rows[m, hi] = row
            emb[m, hi, :] = ref.read_ple_row(row // 1250028, row % 1250028)

# trunk embedding streams before PLE
emb_tok = torch.from_numpy(ref.np_tensor("model.language_model.embed_tokens.weight", copy=False)).float()[ids]
streams_in = emb_tok.unsqueeze(1).expand(L, 4, 2048).contiguous()
# get GPU streams before PLE? Compute block 0 in python via torch_full_ref funcs
post0, mixed0 = ref.gr_mix_vec(streams_in, "model.language_model.layers.0.attn_hyper_connection", True)
y0 = ref.gdn_vec(mixed0, "model.language_model.layers.0")
streams0 = streams_in + post0.unsqueeze(-1) * y0.view(L, 1, 2048)
post0m, mixed0m = ref.gr_mix_vec(streams0, "model.language_model.layers.0.mlp_hyper_connection", True)
ym0 = ref.moe_vec(mixed0m, "model.language_model.layers.0")
streams0 = streams0 + post0m.unsqueeze(-1) * ym0.view(L, 1, 2048)

# Now PLE on streams0
ef = torch.from_numpy(emb.reshape(L, -1))
key = ref.lin(pp + ".key_proj", ef).view(L, 4, 2048)
knw = torch.from_numpy(ref.np_tensor(pp + ".norm_key.weight")).float() + 1.0
key_n = key * torch.rsqrt(key.pow(2).mean(-1, keepdim=True) + 1e-6) * knw.view(1, 4, 2048)
value = ref.lin(pp + ".value_proj", ef)
qnw = torch.from_numpy(ref.np_tensor(pp + ".norm_query.weight")).float() + 1.0
qry_n = streams0 * torch.rsqrt(streams0.pow(2).mean(-1, keepdim=True) + 1e-6) * qnw.view(1, 4, 2048)
gate = (qry_n * key_n).sum(dim=-1) / math.sqrt(2048)
pg = torch.sigmoid(torch.sign(gate) * torch.sqrt(torch.clamp(torch.abs(gate), min=1e-6)))
gated = pg.unsqueeze(-1) * value.view(L, 1, 2048)
cnw = torch.from_numpy(ref.np_tensor(pp + ".norm_conv.weight")).float() + 1.0
nc = gated * torch.rsqrt(gated.pow(2).mean(-1, keepdim=True) + 1e-6) * cnw.view(1, 4, 2048)
cw = torch.from_numpy(ref.np_tensor(pp + ".conv1d.weight", copy=True)).float().squeeze(1)
cs = torch.zeros(8192, 9)
ncf = nc.reshape(L, 8192)
streams_out = streams0.clone()
for m in range(L):
    row = torch.cat([cs, ncf[m:m+1].t()], dim=1)
    conv = row[:, 0]*cw[:, 0] + row[:, 3]*cw[:, 1] + row[:, 6]*cw[:, 2] + row[:, 9]*cw[:, 3]
    co = torch.nn.functional.silu(conv)
    streams_out[m] = streams_out[m] + gated[m] + co.view(4, 2048)
    cs = torch.cat([cs[:, 1:], ncf[m:m+1].t()], dim=1)

py_stages = [
    ("emb", emb.reshape(L, -1)),
    ("key_n", key_n.numpy().reshape(-1)),
    ("val", value.numpy().reshape(-1)),
    ("q_n", qry_n.numpy().reshape(-1)),
    ("gated", gated.numpy().reshape(-1)),
    ("nc", nc.numpy().reshape(-1)),
    ("streams_post_ple", streams_out.numpy().reshape(-1)),
]

gp = r"C:\Users\hassa\inference\strixWin\build\gpu_ple_stages.bin"
raw = np.fromfile(gp, dtype=np.float32)
off = 0
for name, arr in py_stages:
    n = arr.size
    g = raw[off:off+n]; off += n
    p = arr.reshape(-1)
    d = np.linalg.norm(g - p) / max(1e-12, np.linalg.norm(p))
    cos = np.dot(g, p) / (np.linalg.norm(g) * np.linalg.norm(p))
    print(f"{name:18s}: rel_L2={d:.6f} cos={cos:.6f} max_abs={np.max(np.abs(g-p)):.4f} py_norm={np.linalg.norm(p):.3f} gpu_norm={np.linalg.norm(g):.3f}")

g_rows = raw[off:].view(np.uint32)[:L*16].reshape(L, 16) if False else None
u32all = np.fromfile(gp, dtype=np.uint32)
tail_u32 = u32all[(off):off + L*16]
print("rows match python hash?", np.array_equal(tail_u32.reshape(L, 16), rows), "mismatch count", int(np.sum(tail_u32.reshape(L, 16) != rows)))
