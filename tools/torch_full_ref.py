"""Fast vectorized PyTorch CPU reference for Cyber-Frost (Qwen4 MoE).
Pure CPU PyTorch + NumPy mmap; no exllamav3 import, no ROCm/HIP, no GPU.
"""
import json, math, os, struct, sys, time
import numpy as np
import torch

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\hassa\.cache\huggingface\hub\models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw\snapshots\297ce0b3b9ee94b34f59fe441c65da8cc33548f6"
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else r"C:\Users\hassa\inference\strixWin\build\ref_full_logits.bin"
PROMPT_IDS = [760, 6511, 314, 9338, 369]

IDX = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"]
HDRS, MMS = {}, {}
NP_CACHE = {}

def np_tensor(name, copy=False):
    key = (name, bool(copy))
    if not copy and key in NP_CACHE:
        return NP_CACHE[key]
    fn = IDX[name]
    if fn not in HDRS:
        p = os.path.join(MODEL_DIR, fn)
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        HDRS[fn] = (hdr, 8 + n)
        MMS[fn] = np.memmap(p, dtype=np.uint8, mode="r")
    hdr, base = HDRS[fn]
    v = hdr[name]
    a, b = v["data_offsets"]
    dt = {"BF16": np.uint16, "F16": np.float16, "I16": np.int16, "I32": np.int32, "I64": np.int64, "F32": np.float32}[v["dtype"]]
    arr = np.frombuffer(MMS[fn][base + a: base + b], dtype=dt).reshape(v["shape"])
    if v["dtype"] == "BF16":
        out = (arr.astype(np.uint32) << 16).view(np.float32).reshape(v["shape"])
        out = out.copy() if copy else out
    else:
        out = arr.copy() if copy else arr
    if not copy:
        NP_CACHE[key] = out
    return out

_H = None
def had128():
    global _H
    if _H is None:
        h = np.ones((1, 1), dtype=np.float32)
        s = 1
        while s < 128:
            h = np.block([[h, h], [h, -h]])
            s *= 2
        _H = (h / np.sqrt(128.0)).astype(np.float32)
    return _H

_POS = {}
def exl3_pos_arrays(bits):
    if bits not in _POS:
        # row-major position pos -> trellis element index e
        em = np.zeros((16, 16), dtype=np.int64)
        for r in range(16):
            for c in range(16):
                ch2 = c >> 1; h = c & 1
                l = 8 * (ch2 & 3) + ((r & 7) >> 1)
                off = (4 if ch2 >= 4 else 0) + (2 if r >= 8 else 0) + (r & 1)
                em[r, c] = l * 8 + 32 * h + off
        e_flat = em.ravel()  # pos -> e
        b0 = e_flat * int(bits) + int(bits) - 16 + 256 * int(bits)  # int64 positive
        i0u = b0 // 32
        i1u = (b0 + 15) // 32
        W = 8 * bits
        s0 = (i1u + 1) * 32 - (b0 + 16)  # 0..31 int64
        s0s = np.where(s0 == 0, 1, s0).astype(np.uint64)
        sh2 = np.where(s0 == 0, 0, 32 - s0s).astype(np.uint64)
        i0 = (i0u % W).astype(np.intp)
        i1 = (i1u % W).astype(np.intp)
        _POS[bits] = (i0, i1, s0s, sh2, s0 == 0, W)
    return _POS[bits]

def decode_cb1(ws_u64):
    w = ws_u64.astype(np.uint32)
    p = (w * np.uint32(0xCBAC1FED)).astype(np.uint32)
    y = ((p & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)).astype(np.uint32)
    lo = (y & 0xFFFF).astype(np.uint16).copy().view(np.float16)
    hi = (y >> 16).astype(np.uint16).copy().view(np.float16)
    return (lo + hi).astype(np.float32)

W_CACHE = {}
def weff(prefix):
    if prefix in W_CACHE:
        return W_CACHE[prefix]
    tr = np_tensor(prefix + ".trellis")  # [kt, nt, 16*bits] int16 -> non-contiguous last? contiguous from memmap reshape yes
    suh = np_tensor(prefix + ".suh")
    svh = np_tensor(prefix + ".svh")
    bits = int(tr.shape[2]) // 16
    i0, i1, s0s, sh2, is0, W = exl3_pos_arrays(bits)
    kt, nt = int(tr.shape[0]), int(tr.shape[1])
    u32 = np.ascontiguousarray(tr).view(np.uint32).reshape(kt * nt, W).astype(np.uint64)
    a = u32[:, i0]
    b = u32[:, i1]
    ws = np.where(is0[None, :], b, (b >> s0s[None, :]) | ((a << sh2[None, :]) & np.uint64(0xFFFFFFFF))) & np.uint64(0xffff)
    vals = decode_cb1(ws.ravel()).reshape(kt, nt, 16, 16)
    wcode = np.ascontiguousarray(vals.transpose(0, 2, 1, 3).reshape(kt * 16, nt * 16))
    H = had128()
    K, N = wcode.shape
    w1 = (H @ wcode.reshape(K // 128, 128, N)).reshape(K, N) * suh[:, None]
    w2 = (w1.reshape(K, N // 128, 128) @ H).reshape(K, N) * svh[None, :]
    out = torch.from_numpy(np.ascontiguousarray(w2.T))
    W_CACHE[prefix] = out
    return out

def lin(prefix, x):
    w = weff(prefix)
    return torch.mm(x.float(), w.t())

def dense_lin(name, x):
    w = torch.from_numpy(np_tensor(name, copy=True).reshape(-1, np_tensor(name).shape[-1]))
    return torch.mm(x.float(), w.t())

def gn(x, w, eps, bias):
    return x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * (w.float().view(*((w.numel() // x.shape[-1], x.shape[-1])) ) + bias)

def gr_mix_vec(streams, hp, use_combine=True):
    # streams [L, H, D] float
    D, H = 2048, 4
    nw = torch.from_numpy(np_tensor(hp + ".hc_norm.weight")).float() + 1.0
    nf = streams.float()
    normed = nf * torch.rsqrt(nf.pow(2).mean(-1, keepdim=True) + 1e-6) * nw.view(1, H, D)
    flat = normed.reshape(streams.shape[0], H * D)
    if (hp + ".input_mix_weight_down.trellis") in IDX:
        dm = lin(hp + ".input_mix_weight_down", flat)
        t = torch.nn.functional.silu(dm / H)
        up = lin(hp + ".input_mix_weight_up", t)
    else:
        dm = dense_lin(hp + ".input_mix_weight_down.weight", flat)
        t = torch.nn.functional.silu(dm / H)
        up = dense_lin(hp + ".input_mix_weight_up.weight", t)
    w = torch.sigmoid(up).view(streams.shape[0], H, D)
    mixed = (w * normed).mean(dim=1).half().float()
    post = None
    if use_combine:
        inj = torch.from_numpy(np_tensor(hp + ".block_inject_weight.weight", copy=True)).float()
        post = 2.0 * torch.sigmoid(torch.mm(flat, inj.t()) / H)
    return post, mixed

def gdn_vec(x, lp):
    L = x.shape[0]
    nv, nk, hd = 32, 16, 128
    qkv = lin(lp + ".linear_attn.in_proj_qkv", x).to(torch.bfloat16).float()
    z = lin(lp + ".linear_attn.in_proj_z", x)
    b = dense_lin(lp + ".linear_attn.in_proj_b.weight", x)
    a = dense_lin(lp + ".linear_attn.in_proj_a.weight", x)
    cw = torch.from_numpy(np_tensor(lp + ".linear_attn.conv1d.weight", copy=True)).float().squeeze(1)
    dtb = torch.from_numpy(np_tensor(lp + ".linear_attn.dt_bias", copy=True)).float()
    alog = torch.from_numpy(np_tensor(lp + ".linear_attn.A_log", copy=True)).float()
    gw = torch.from_numpy(np_tensor(lp + ".linear_attn.norm.weight", copy=True)).float()

    mixed = torch.zeros_like(qkv)
    cst = torch.zeros(8192, 3)
    for t in range(L):
        w4 = torch.cat([cst, qkv[t:t+1].t()], dim=1)
        mixed[t] = torch.nn.functional.silu((w4 * cw).sum(dim=1)).to(torch.bfloat16).float()
        cst = torch.cat([cst[:, 1:], qkv[t:t+1].t()], dim=1)

    S = torch.zeros(nv, hd, hd)  # [v_head][k][v]
    out = torch.zeros(L, nv, hd)
    group = nv // nk
    for t in range(L):
        beta = torch.sigmoid(b[t]).to(torch.bfloat16).float().view(nv, 1, 1)
        av = a[t] + dtb
        sp = torch.where(av > 20.0, av, torch.log1p(torch.exp(av)))
        decay = torch.exp(-sp * torch.exp(alog)).view(nv, 1, 1)
        q = mixed[t, :nk*hd].view(nk, hd)
        k = mixed[t, nk*hd:2*nk*hd].view(nk, hd)
        v = mixed[t, 2*nk*hd:].view(nv, hd)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        kv = torch.cat([k[kh].view(1, hd, 1).expand(nv // nk if False else 1, hd, 1) for kh in range(nk)], dim=0) if False else None
        # expand k and q per group: k_exp [nv, hd], q_exp [nv, hd]
        k_exp = k.repeat_interleave(group, dim=0)
        q_exp = q.repeat_interleave(group, dim=0)
        kvmem = (S * k_exp.unsqueeze(-1)).sum(dim=1)  # [nv, dv]
        vn = v - kvmem * decay.squeeze(-1)
        S = S * decay + (k_exp.unsqueeze(-1) * (beta.squeeze(-1) * vn).unsqueeze(1))
        out[t] = (S * q_exp.unsqueeze(-1)).sum(dim=1) * (1.0 / math.sqrt(hd))
    out = out.to(torch.bfloat16).float()
    norm = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + 1e-6) * gw.view(1, 1, hd)
    norm = norm * torch.sigmoid(z.view(L, nv, hd))
    return lin(lp + ".linear_attn.out_proj", norm.reshape(L, nv * hd))

def attn_vec(x, lp):
    L = x.shape[0]
    nq, nkv, hd = 16, 2, 256
    qg = lin(lp + ".self_attn.q_proj", x)
    k = lin(lp + ".self_attn.k_proj", x)
    v = lin(lp + ".self_attn.v_proj", x)
    qnw = torch.from_numpy(np_tensor(lp + ".self_attn.q_norm.weight", copy=True)).float() + 1.0
    knw = torch.from_numpy(np_tensor(lp + ".self_attn.k_norm.weight", copy=True)).float() + 1.0

    qg_h = qg.view(L, nq, 2, hd)
    q = qg_h[:, :, 0, :]
    g = torch.sigmoid(qg_h[:, :, 1, :])
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6) * qnw.view(1, 1, hd)
    k = k.view(L, nkv, hd)
    k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6) * knw.view(1, 1, hd)

    pos = torch.arange(L, dtype=torch.float32)
    idx = torch.arange(32, dtype=torch.float32)
    freqs = pos.unsqueeze(1) * torch.pow(torch.tensor(10000000.0), -2.0 * idx / 64.0).unsqueeze(0)  # [L, 32]
    sn, cs = torch.sin(freqs), torch.cos(freqs)

    def rope(t, nh):
        # t [L, nh, hd], rotate first 64 dims (i with i+32)
        out = t.clone()
        v1 = t[..., :32]
        v2 = t[..., 32:64]
        s_ = sn.view(L, 1, 32); c_ = cs.view(L, 1, 32)
        out[..., :32] = v1 * c_ - v2 * s_
        out[..., 32:64] = v2 * c_ + v1 * s_
        return out.half().float()

    q = rope(q, nq)
    k = rope(k, nkv)
    q_t = q.transpose(0, 1).contiguous()  # [nq, L, hd]
    k_t = k.transpose(0, 1).contiguous()  # [nkv, L, hd]
    v_t = v.view(L, nkv, hd).half().float().transpose(0, 1).contiguous()  # [nkv, L, hd]
    k_e = k_t.repeat_interleave(nq // nkv, dim=0)
    v_e = v_t.repeat_interleave(nq // nkv, dim=0)
    scores = torch.matmul(q_t, k_e.transpose(1, 2)) / math.sqrt(hd)  # [nq, L, L]
    mask = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask.unsqueeze(0), -1e30)
    w = torch.softmax(scores, dim=-1)
    o = torch.matmul(w, v_e)  # [nq, L, hd]
    o = (o * g.transpose(0, 1)).transpose(0, 1).reshape(L, nq * hd)
    return lin(lp + ".self_attn.o_proj", o)

def moe_vec(x, lp):
    # x [L, D]
    gate_w = torch.from_numpy(np_tensor(lp + ".mlp.gate.weight", copy=True)).float()
    logits = torch.mm(x.float(), gate_w.t())
    top_v, sel = torch.topk(logits, 8, dim=-1)
    rw = torch.softmax(top_v.float(), dim=-1).half().float()
    shgw = torch.from_numpy(np_tensor(lp + ".mlp.shared_expert_gate.weight", copy=True)).float()

    L = x.shape[0]
    unique = sorted(set(int(e) for e in sel.flatten().tolist()))
    # Keep only this layer's expert matrices (clear W_CACHE of other experts first)
    for k in list(W_CACHE.keys()):
        if ".mlp.experts." in k and not k.startswith(lp + ".mlp.experts."):
            del W_CACHE[k]

    # Group token-expert assignments by expert so each expert weight applied once per selected token via mm
    out = torch.zeros(L, 2048)
    for e in unique:
        rows = (sel == e).nonzero(as_tuple=False)
        if rows.numel() == 0:
            continue
        tok_idx = rows[:, 0]
        slot_idx = rows[:, 1]
        xt = x.index_select(0, tok_idx)  # [n, K]
        ep = lp + f".mlp.experts.{e}"
        g = torch.mm(xt, weff(ep + ".gate_proj").t())
        u = torch.mm(xt, weff(ep + ".up_proj").t())
        act = torch.nn.functional.silu(g).half() * u.half()
        dn = torch.mm(act.half().float(), weff(ep + ".down_proj").t())
        wrows = rw[tok_idx, slot_idx].unsqueeze(-1)
        out.index_add_(0, tok_idx, dn * wrows)

    sg = lin(lp + ".mlp.shared_expert.gate_proj", x)
    su = lin(lp + ".mlp.shared_expert.up_proj", x)
    sact = (torch.nn.functional.silu(sg).half() * su.half()).float()
    sd = lin(lp + ".mlp.shared_expert.down_proj", sact)
    sgate = torch.sigmoid(torch.mm(x.float(), shgw.t()))
    out = out + sd * sgate
    return out

# Direct memmap byte reader to avoid converting whole PLE shards
SH_META = {}
def read_ple_row(shard_idx, local_row):
    base_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" + str(shard_idx) + ".weight"
    fn = IDX[base_key]
    if base_key not in SH_META:
        if fn not in HDRS:
            p = os.path.join(MODEL_DIR, fn)
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            HDRS[fn] = (hdr, 8 + n)
            MMS[fn] = np.memmap(p, dtype=np.uint8, mode="r")
        hdr, base = HDRS[fn]
        a, b = hdr[base_key]["data_offsets"]
        SH_META[base_key] = (MMS[fn][base + a: base + b].view(np.uint16), base + a)
    u16, _ = SH_META[base_key]
    return (u16[local_row * 128: (local_row + 1) * 128].astype(np.uint32) << 16).view(np.float32)

def ple_forward(streams, ids):
    L = len(ids)
    pp = "model.language_model.layers.1.ple"
    mults = np_tensor(pp + ".ple_embedding.layer_multipliers")
    hoffs = np_tensor(pp + ".ple_embedding.ngram_heads_offsets")
    hsz = np_tensor(pp + ".ple_embedding.ngram_heads_vocab_sizes")
    eos = 248044
    th = [eos, eos] + list(ids)
    emb = np.zeros((L, 16, 128), dtype=np.float32)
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
                emb[m, hi, :] = read_ple_row(row // 1250028, row % 1250028)

    ef = torch.from_numpy(emb.reshape(L, -1))
    key = lin(pp + ".key_proj", ef).view(L, 4, 2048)
    knw = torch.from_numpy(np_tensor(pp + ".norm_key.weight")).float() + 1.0
    key = key * torch.rsqrt(key.pow(2).mean(-1, keepdim=True) + 1e-6) * knw.view(1, 4, 2048)
    value = lin(pp + ".value_proj", ef)
    qnw = torch.from_numpy(np_tensor(pp + ".norm_query.weight")).float() + 1.0
    qry = streams * torch.rsqrt(streams.pow(2).mean(-1, keepdim=True) + 1e-6) * qnw.view(1, 4, 2048)
    gate = (qry * key).sum(dim=-1)
    scaled = gate / math.sqrt(2048)
    pg = torch.sigmoid(torch.sign(scaled) * torch.sqrt(torch.clamp(torch.abs(scaled), min=1e-6)))
    gated = pg.unsqueeze(-1) * value.view(L, 1, 2048)
    cnw = torch.from_numpy(np_tensor(pp + ".norm_conv.weight")).float() + 1.0
    nc = gated * torch.rsqrt(gated.pow(2).mean(-1, keepdim=True) + 1e-6) * cnw.view(1, 4, 2048)
    cw = torch.from_numpy(np_tensor(pp + ".conv1d.weight", copy=True)).float().squeeze(1)
    cs = torch.zeros(8192, 9)
    ncf = nc.reshape(L, 8192)
    for m in range(L):
        row = torch.cat([cs, ncf[m:m+1].t()], dim=1)
        conv = row[:, 0]*cw[:, 0] + row[:, 3]*cw[:, 1] + row[:, 6]*cw[:, 2] + row[:, 9]*cw[:, 3]
        co = torch.nn.functional.silu(conv)
        streams[m] = streams[m] + gated[m] + co.view(4, 2048)
        cs = torch.cat([cs[:, 1:], ncf[m:m+1].t()], dim=1)
    return streams

def main():
    t0 = time.time()
    ids = PROMPT_IDS
    L = len(ids)
    torch.set_num_threads(16)
    emb = torch.from_numpy(np_tensor("model.language_model.embed_tokens.weight", copy=False)).to(torch.float32)[ids].float()
    streams = emb.unsqueeze(1).expand(L, 4, 2048).contiguous()

    for l in range(40):
        tl = time.time()
        if l == 1:
            streams = ple_forward(streams, ids)
        lp = f"model.language_model.layers.{l}"
        post, mixed = gr_mix_vec(streams, lp + ".attn_hyper_connection", True)
        y = gdn_vec(mixed, lp) if (l % 4) != 3 else attn_vec(mixed, lp)
        streams = streams + post.unsqueeze(-1) * y.view(L, 1, 2048)
        post_m, mixed_m = gr_mix_vec(streams, lp + ".mlp_hyper_connection", True)
        ym = moe_vec(mixed_m, lp)
        streams = streams + post_m.unsqueeze(-1) * ym.view(L, 1, 2048)
        # Trim non-expert cache if large (non-expert weights reused every layer only their own; keep lm_head)
        with open(OUT_PATH + ".streams", "ab" if l > 0 else "wb") as sf:
            sf.write(streams.detach().numpy().astype(np.float32).tobytes())
        prefix_done = f"model.language_model.layers.{l}."
        for k in list(W_CACHE.keys()):
            if k.startswith(prefix_done):
                del W_CACHE[k]
        print(f"layer {l} {time.time()-tl:.2f}s total {time.time()-t0:.1f}s W_CACHE={len(W_CACHE)}", flush=True)

    hp = "model.language_model.hyper_connection_mixer"
    _, mixed = gr_mix_vec(streams[-1:], hp, False)
    logits = lin("lm_head", mixed)[0]
    with open(OUT_PATH, "wb") as f:
        f.write(logits.numpy().astype(np.float32).tobytes())
    top = torch.topk(logits, 10)
    print("REF top10:", list(zip(top.indices.tolist(), [round(v, 4) for v in top.values.tolist()])), flush=True)
    print("TOTAL CPU REF SECONDS:", time.time() - t0, flush=True)

if __name__ == "__main__":
    main()
