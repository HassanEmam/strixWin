"""Pure PyTorch CPU ground truth for Cyber-Frost (Qwen4 MoE) early layers.

Loads safetensors directly via numpy mmap (no exllamav3, no ROCm/HIP, no GPU).
Computes EXL3 W_eff from exact reference formulas (verified in numpy earlier).
Writes [M, 4, 2048] float32 residual stream states to a binary file matching test_layers format.
"""
import json
import math
import os
import struct
import sys
import time

import numpy as np
import torch

MODEL_DIR = r"C:\Users\hassa\.cache\huggingface\hub\models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw\snapshots\297ce0b3b9ee94b34f59fe441c65da8cc33548f6"

# ---- EXL3 CPU decode (exact verified formulas) ----
_H128 = None


def had128():
    global _H128
    if _H128 is None:
        h = np.ones((1, 1), dtype=np.float32)
        s = 1
        while s < 128:
            h = np.block([[h, h], [h, -h]])
            s *= 2
        _H128 = (h / np.sqrt(128.0)).astype(np.float32)
    return _H128


E_MAP = None


def e_map():
    global E_MAP
    if E_MAP is None:
        m = np.zeros((16, 16), dtype=np.int32)
        for r in range(16):
            for c in range(16):
                ch2 = c >> 1
                h = c & 1
                l = 8 * (ch2 & 3) + ((r & 7) >> 1)
                off = (4 if ch2 >= 4 else 0) + (2 if r >= 8 else 0) + (r & 1)
                m[r, c] = l * 8 + 32 * h + off
        E_MAP = m
    return E_MAP


def decode_cb(w_u16, cb=1):
    w = w_u16.astype(np.uint32)
    if cb == 1:
        p = (w * np.uint32(0xCBAC1FED)).astype(np.uint32)
        y = ((p & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)).astype(np.uint32)
    else:
        raise NotImplementedError(cb)
    lo = (y & 0xFFFF).astype(np.uint16).copy().view(np.float16)
    hi = (y >> 16).astype(np.uint16).copy().view(np.float16)
    return (lo + hi).astype(np.float32)


_POS_CACHE = {}

def pos_indices(bits):
    if bits not in _POS_CACHE:
        e = np.arange(256, dtype=np.int64)
        b0 = e * int(bits) + int(bits) - 16 + 256 * int(bits)  # int64 positive >= 241
        i0_u = (b0 // 32)
        i1_u = ((b0 + 15) // 32)
        s0 = ((i1_u + 1) * 32 - (b0 + 16)).astype(np.int64)
        i0 = (i0_u % (8 * bits)).astype(np.intp)
        i1 = (i1_u % (8 * bits)).astype(np.intp)
        s0s = np.where(s0 == 0, np.int64(1), s0)
        sh2 = np.where(s0 == 0, np.int64(0), 32 - s0s)
        _POS_CACHE[bits] = (i0, i1, s0s, sh2, s0 == 0)
    return _POS_CACHE[bits]

def extract_window_all(tile_u16, bits):
    W = 8 * bits
    u32 = np.zeros(W, dtype=np.uint32)
    u32[:] = tile_u16.astype(np.uint16).tobytes() and np.frombuffer(tile_u16.astype(np.uint16).tobytes(), dtype=np.uint32)[:W]
    i0, i1, s0s, sh2, is0 = pos_indices(bits)
    a = u32[i0]
    b = u32[i1]
    w = np.where(is0, b.astype(np.uint64), ((b.astype(np.uint64) >> s0s.astype(np.uint64)) | ((a.astype(np.uint64) << sh2.astype(np.uint64)) & np.uint64(0xffffffff))))
    return (w & np.uint64(0xffff)).astype(np.uint32)

class ST:
    def __init__(self, d):
        self.d = d
        self.idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.hdrs = {}
        self.mmaps = {}

    def tensor(self, name):
        fn = self.idx[name]
        if fn not in self.hdrs:
            f = open(os.path.join(self.d, fn), "rb")
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
            self.hdrs[fn] = (f, hdr, 8 + n)
            mm = np.memmap(os.path.join(self.d, fn), dtype=np.uint8, mode="r")
            self.mmaps[fn] = mm
        f, hdr, base = self.hdrs[fn]
        v = hdr[name]
        a, b = v["data_offsets"]
        arr = self.mmaps[fn][base + a: base + b]
        dt = {"BF16": np.uint16, "F16": np.float16, "I16": np.int16, "I32": np.int32, "I64": np.int64, "F32": np.float32}[v["dtype"]]
        out = np.frombuffer(arr, dtype=dt)
        if v["dtype"] == "BF16":
            return (out.astype(np.uint32) << 16).view(np.float32).reshape(v["shape"]).copy()
        return out.reshape(v["shape"]).copy()


ST_DIR = ST(MODEL_DIR)
EXL3_CACHE = {}


def exl3_weff(prefix):
    if prefix in EXL3_CACHE:
        return EXL3_CACHE[prefix]
    tr = ST_DIR.tensor(prefix + ".trellis")  # [kt, nt, 16*bits] int16
    suh = ST_DIR.tensor(prefix + ".suh").astype(np.float32)
    svh = ST_DIR.tensor(prefix + ".svh").astype(np.float32)
    bits = tr.shape[2] // 16
    cb = 1 if ST_DIR.tensor(prefix + ".mcg") is not None else 0
    K, N = tr.shape[0] * 16, tr.shape[1] * 16
    wcode = np.zeros((K, N), dtype=np.float32)
    em = e_map()
    for kt in range(tr.shape[0]):
        for nt in range(tr.shape[1]):
            tile = tr[kt, nt].view(np.int16)
            ws = extract_window_all(tile, bits)
            vals = decode_cb(ws, cb)
            tile_vals = vals[em]
            wcode[kt * 16: (kt + 1) * 16, nt * 16: (nt + 1) * 16] = tile_vals
    H = had128()
    # preapply_had_l: H @ W_code per 128 K rows -> * suh
    w1 = (H @ wcode.reshape(K // 128, 128, N)).reshape(K, N) * suh[:, None]
    w2 = (w1.reshape(K, N // 128, 128) @ H).reshape(K, N) * svh[None, :]
    # F.linear uses [out, in] = w2.T
    out = torch.from_numpy(np.ascontiguousarray(w2.T)).to(torch.float32)
    EXL3_CACHE[prefix] = out
    return out


def lin(prefix, x):
    w = exl3_weff(prefix)
    return torch.nn.functional.linear(x, w)


def dense_lin(name, x):
    w = torch.from_numpy(ST_DIR.tensor(name))
    return torch.nn.functional.linear(x.float(), w.float())


def rms_norm(x, w, eps, bias):
    xf = x.float()
    v = xf.pow(2).mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(v + eps) * (w.float() + bias)


def gr_mix(x, hp, use_combine=True):
    D, H = 2048, 4
    nw = torch.from_numpy(ST_DIR.tensor(hp + ".hc_norm.weight")).float() + 1.0
    nw = nw.view(H, D)
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * nw
    flat = normed.flatten(-2)
    # load down EXL3 once per call (cached)
    down_w = exl3_weff(hp + ".input_mix_weight_down")
    up_w = exl3_weff(hp + ".input_mix_weight_up")
    dm = torch.nn.functional.linear(flat, down_w)
    t = torch.nn.functional.silu(dm / H)
    up = torch.nn.functional.linear(t, up_w)
    w = torch.sigmoid(up)
    mixed = (w.unflatten(-1, (H, D)) * normed).mean(dim=-2)
    post = None
    if use_combine:
        inj = torch.from_numpy(ST_DIR.tensor(hp + ".block_inject_weight.weight")).float()
        post = 2.0 * torch.sigmoid(torch.nn.functional.linear(flat, inj) / H)
    return post, mixed


def gdn_forward(x, lp, conv_state, recur_state):
    # x: [L, D] float32
    L, _ = x.shape
    nv, nk = 32, 16
    hd = 128
    dv = 128
    qkv = lin(lp + ".linear_attn.in_proj_qkv", x).to(torch.bfloat16)
    z = lin(lp + ".linear_attn.in_proj_z", x)
    b = dense_lin(lp + ".linear_attn.in_proj_b.weight", x)
    a = dense_lin(lp + ".linear_attn.in_proj_a.weight", x)
    cw = torch.from_numpy(ST_DIR.tensor(lp + ".linear_attn.conv1d.weight")).float().squeeze(1)  # [8192, 4]
    dtb = torch.from_numpy(ST_DIR.tensor(lp + ".linear_attn.dt_bias")).float()
    alog = torch.from_numpy(ST_DIR.tensor(lp + ".linear_attn.A_log")).float()
    gw = torch.from_numpy(ST_DIR.tensor(lp + ".linear_attn.norm.weight")).float()

    # causal conv per channel using conv_state [8192, 3]
    mixed = torch.zeros_like(qkv, dtype=torch.float32)
    qkv_f = qkv.float()
    for t in range(L):
        for_w = torch.cat([conv_state, qkv_f[t:t + 1].t()], dim=1)  # [8192, 4]
        conv = (for_w * cw).sum(dim=1)
        out = torch.nn.functional.silu(conv)
        mixed[t] = out
        conv_state = torch.cat([conv_state[:, 1:], qkv_f[t:t + 1].t()], dim=1)

    S = recur_state  # [nv, dk, dv] float32
    core = torch.zeros(L, nv * dv)
    for t in range(L):
        beta = torch.sigmoid(b[t]).to(torch.bfloat16).float()
        at = a[t].float() + dtb
        g = -torch.logaddexp(torch.zeros_like(at), at) * torch.exp(alog)  # -softplus * exp(A_log)? careful: -softplus(a+dt)*exp(A_log)
        # correct formula: g = -softplus(a+dt_bias)*exp(A_log), decay = exp(g) = exp(-softplus*Aexp)
        decay = torch.exp(g)
        q = mixed[t, : nk * hd].view(nk, hd)
        k = mixed[t, nk * hd: 2 * nk * hd].view(nk, hd)
        v = mixed[t, 2 * nk * hd:].view(nv, dv)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        for h in range(nv):
            kh = h // 2
            Sh = S[h]  # [dk, dv]
            kvmem = (Sh * k[kh].unsqueeze(-1)).sum(dim=0)  # [dv]
            vn = v[h] - kvmem * decay[h]
            Sh_new = Sh * decay[h] + (k[kh].unsqueeze(-1) * vn.unsqueeze(0)) * beta[h]
            S[h] = Sh_new
            o = (Sh_new * q[kh].unsqueeze(-1)).sum(dim=0) * (1.0 / math.sqrt(hd))
            core[t, h * dv: (h + 1) * dv] = o.to(torch.bfloat16).float()
    # GDN norm + sigmoid(z)
    core_heads = core.view(L, nv, dv)
    normed = core_heads * torch.rsqrt(core_heads.pow(2).mean(-1, keepdim=True) + 1e-6) * gw
    normed = normed * torch.sigmoid(z.view(L, nv, dv))
    out = lin(lp + ".linear_attn.out_proj", normed.flatten(1))
    return out, conv_state, S



def attn_full_forward(x, lp, k_cache, v_cache):
    # x: [L, D] float32, k_cache/v_cache: [L, nkv, hd] from this call (sequence from 0)
    L = x.shape[0]
    nq, nkv, hd = 16, 2, 256
    qg = lin(lp + ".self_attn.q_proj", x)
    k = lin(lp + ".self_attn.k_proj", x)
    v = lin(lp + ".self_attn.v_proj", x)
    qnw = torch.from_numpy(ST_DIR.tensor(lp + ".self_attn.q_norm.weight")).float() + 1.0
    knw = torch.from_numpy(ST_DIR.tensor(lp + ".self_attn.k_norm.weight")).float() + 1.0

    def rope_part(hd_vec, pos):
        out = hd_vec.clone()
        for i in range(32):
            f = 1.0 / (10000000.0 ** (2.0 * i / 64.0))
            ang = f * pos
            sn, cs = math.sin(ang), math.cos(ang)
            v1, v2 = hd_vec[i].item(), hd_vec[i + 32].item()
            out[i] = v1 * cs - v2 * sn
            out[i + 32] = v2 * cs + v1 * sn
        return out

    q = torch.zeros(L, nq, hd)
    g = torch.zeros(L, nq, hd)
    for m in range(L):
        for h in range(nq):
            qh = qg[m, h * 2 * hd: h * 2 * hd + hd]
            gh = qg[m, h * 2 * hd + hd: (h + 1) * 2 * hd]
            qh = qh * torch.rsqrt(qh.pow(2).mean() + 1e-6) * qnw
            qh = rope_part(qh, m)
            q[m, h] = qh.half().float()
            g[m, h] = torch.sigmoid(gh.half().float())
    for m in range(L):
        for h in range(nkv):
            kh = k[m, h * hd: (h + 1) * hd]
            kh = kh * torch.rsqrt(kh.pow(2).mean() + 1e-6) * knw
            kh = rope_part(kh, m)
            k_cache[m, h] = kh.half().float()
            v_cache[m, h] = v[m, h * hd: (h + 1) * hd].half().float()

    out = torch.zeros(L, nq * hd)
    for m in range(L):
        for h in range(nq):
            kvh = h // (nq // nkv)
            scores = (q[m, h] @ k_cache[: m + 1, kvh].t()) * (1.0 / math.sqrt(hd))
            w = torch.softmax(scores, dim=-1)
            o = (w.unsqueeze(-1) * v_cache[: m + 1, kvh]).sum(dim=0) * g[m, h]
            out[m, h * hd: (h + 1) * hd] = o
    return lin(lp + ".self_attn.o_proj", out)


def moe_forward(x, lp):
    # x [L, D]
    gate_w = torch.from_numpy(ST_DIR.tensor(lp + ".mlp.gate.weight")).float()
    logits = torch.matmul(x.float(), gate_w.t())
    top_v, sel = torch.topk(logits, 8, dim=-1)
    rw = torch.softmax(top_v.float(), dim=-1).half().float()
    shg_w = torch.from_numpy(ST_DIR.tensor(lp + ".mlp.shared_expert_gate.weight")).float()

    L = x.shape[0]
    out = torch.zeros(L, 2048)
    # cache selected experts' W_eff for this layer only
    unique_experts = sorted(set(int(e) for e in sel.flatten().tolist()))
    cache = {}
    for e in unique_experts:
        ep = lp + f".mlp.experts.{e}"
        cache[e] = (exl3_weff(ep + ".gate_proj"), exl3_weff(ep + ".up_proj"), exl3_weff(ep + ".down_proj"))
    for m in range(L):
        acc = torch.zeros(2048)
        for k in range(8):
            e = int(sel[m, k])
            gw_e, uw_e, dw_e = cache[e]
            g = torch.nn.functional.linear(x[m], gw_e)
            u = torch.nn.functional.linear(x[m], uw_e)
            act = (torch.nn.functional.silu(g).half() * u.half()).float()
            dn = torch.nn.functional.linear(act, dw_e)
            acc += rw[m, k] * dn
        sg = torch.nn.functional.linear(x[m], exl3_weff(lp + ".mlp.shared_expert.gate_proj"))
        su = torch.nn.functional.linear(x[m], exl3_weff(lp + ".mlp.shared_expert.up_proj"))
        sact = (torch.nn.functional.silu(sg).half() * su.half()).float()
        sd = torch.nn.functional.linear(sact, exl3_weff(lp + ".mlp.shared_expert.down_proj"))
        sgate = torch.sigmoid(torch.nn.functional.linear(x[m], shg_w)).float()
        out[m] = acc + sd * sgate
    return out


def main():
    stop_layer = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    out_path = sys.argv[2] if len(sys.argv) > 2 else r"C:\Users\hassa\inference\strixWin\build\ref_streams.bin"

    ids = [760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 6124, 369]
    # Match GPU encode of "The capital of France is"
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(r"C:\Users\hassa\inference\.cyber-frost-stage\tokenizer.json")
    ids = tok.encode("The capital of France is").ids
    print("ids:", ids, flush=True)
    L = len(ids)
    emb = torch.from_numpy(ST_DIR.tensor("model.language_model.embed_tokens.weight"))[ids].float()  # [L, 2048]
    streams = emb.unsqueeze(1).expand(L, 4, 2048).contiguous()  # [L, 4, 2048]

    conv_states = {}
    recur_states = {}
    for l in range(stop_layer + 1):
        if l == 1 and stop_layer >= 1:
            # PLE before block 1
            pp = "model.language_model.layers.1.ple"
            # Load 16 ngram heads rows for each position using exact hash from checkpoint
            mults = ST_DIR.tensor(pp + ".ple_embedding.layer_multipliers")
            hoffs = ST_DIR.tensor(pp + ".ple_embedding.ngram_heads_offsets")
            hsz = st_sizes = ST_DIR.tensor(pp + ".ple_embedding.ngram_heads_vocab_sizes")
            eos = 248044
            th = [eos, eos] + ids
            # shifted right ignoring eos
            def shift_right(arr, s):
                out = list(arr)
                for i in range(len(arr)):
                    # previous eos inclusive before i
                    prev_e = -1
                    for j in range(i - 1, -1, -1):
                        if arr[j] == eos:
                            prev_e = j
                            break
                    pos_seg = i - (prev_e + 1)
                    src = i - s
                    out[i] = arr[src] if (pos_seg >= s and src >= 0) else eos
                return out
            sh = [shift_right(th, s) for s in range(3)]
            # Gather rows per head from shards
            shards = [ST_DIR.tensor(pp + f".ple_embedding.ngram_embedding.shard_{s}.weight") for s in range(128)]
            rps = shards[0].shape[0]
            emb_ng = np.zeros((L, 16, 128), dtype=np.float32)
            for m in range(L):
                hpos = ctx_i = 2 + m
                pos_seg = hpos - (max([j for j in range(hpos) if th[j] == eos], default=-1) + 1)
                svals = []
                for s in range(3):
                    src = hpos - s
                    svals.append(th[src] if (pos_seg >= s and src >= 0) else eos)
                for ngram in (2, 3):
                    mixed = svals[0] * mults[0] ^ svals[1] * mults[1]
                    if ngram == 3:
                        mixed ^= svals[2] * mults[2]
                    lo = (ngram - 2) * 8
                    for k in range(8):
                        hi = lo + k
                        # torch remainder semantics (non-negative)
                        r = mixed % int(hsz[hi])
                        row = r + int(hoffs[hi])
                        shard_idx = row // rps
                        local = row % rps
                        emb_ng[m, hi, :] = shards[shard_idx][local].astype(np.float32)
            key = lin(pp + ".key_proj", torch.from_numpy(emb_ng.reshape(L, -1)))
            knw = torch.from_numpy(ST_DIR.tensor(pp + ".norm_key.weight")).float() + 1.0
            key = key.view(L, 4, 2048)
            key = key * torch.rsqrt(key.pow(2).mean(-1, keepdim=True) + 1e-6) * knw.view(4, 2048)
            value = lin(pp + ".value_proj", torch.from_numpy(emb_ng.reshape(L, -1)))
            qry = streams.float()
            qnw = torch.from_numpy(ST_DIR.tensor(pp + ".norm_query.weight")).float() + 1.0
            qry = qry * torch.rsqrt(qry.pow(2).mean(-1, keepdim=True) + 1e-6) * qnw.view(4, 2048)
            gate = (qry * key).sum(dim=-1)  # [L, 4]
            scaled = gate / math.sqrt(2048)
            ple_g = torch.sigmoid(torch.sign(scaled) * torch.sqrt(torch.clamp(torch.abs(scaled), min=1e-6)))  # [L,4]
            gated = ple_g.unsqueeze(-1) * value.view(L, 1, 2048).float()  # [L,4,2048]
            cnw = torch.from_numpy(ST_DIR.tensor(pp + ".norm_conv.weight")).float() + 1.0
            nc = gated * torch.rsqrt(gated.pow(2).mean(-1, keepdim=True) + 1e-6) * cnw.view(4, 2048)
            conv_w = torch.from_numpy(ST_DIR.tensor(pp + ".conv1d.weight")).float().squeeze(1)  # [8192,4]
            # conv_state 9 positions (zeros initially)
            cs = torch.zeros(8192, 9)
            nc_flat = nc.reshape(L, 8192)
            for m in range(L):
                row = torch.cat([cs, nc_flat[m:m + 1].t()], dim=1)  # [8192, 10]
                conv = row[:, 0] * conv_w[:, 0] + row[:, 3] * conv_w[:, 1] + row[:, 6] * conv_w[:, 2] + row[:, 9] * conv_w[:, 3]
                co = torch.nn.functional.silu(conv)
                delta = gated[m] + co.view(4, 2048)
                streams[m] = streams[m] + delta
                cs = torch.cat([cs[:, 1:], nc_flat[m:m + 1].t()], dim=1)
            print("PLE applied before block 1", flush=True)
            # Write stage intermediates for exact comparison
            with open(r"C:\Users\hassa\inference\strixWin\build\ref_ple_stages.bin", "wb") as sf:
                sf.write(emb_ng.reshape(L, -1).astype(np.float32).tobytes())
                sf.write(key.reshape(L, -1).detach().numpy().astype(np.float32).tobytes())
                sf.write(value.detach().numpy().astype(np.float32).tobytes())
                sf.write(qry.reshape(L, -1).detach().numpy().astype(np.float32).tobytes())
                sf.write(gated.reshape(L, -1).detach().numpy().astype(np.float32).tobytes())
                sf.write(nc.reshape(L, -1).detach().numpy().astype(np.float32).tobytes())
            # Compute and print ref rows for pos 0 and 1
            def compute_ref_rows(m):
                hpos = 2 + m
                pe = max([j for j in range(hpos) if th[j] == eos], default=-1)
                ps = hpos - (pe + 1)
                sv = [th[hpos - s] if (ps >= s and hpos - s >= 0) else eos for s in range(3)]
                rr = []
                for ngram in (2, 3):
                    mix = (sv[0] * int(mults[0])) ^ (sv[1] * int(mults[1]))
                    if ngram == 3: mix ^= sv[2] * int(mults[2])
                    mix = (mix + (1<<63)) % (1<<64) - (1<<63)
                    lo = (ngram - 2) * 8
                    for k in range(8):
                        hi = lo + k
                        rr.append(mix % int(hsz[hi]) + int(hoffs[hi]))
                return rr
            print("REF rows pos0:", " ".join(str(x) for x in compute_ref_rows(0)), flush=True)
            print("REF rows pos1:", " ".join(str(x) for x in compute_ref_rows(1)), flush=True)
            print("REF ngram sample check computed", flush=True)
            with open(out_path.replace(".bin", "_ple.bin"), "wb") as bf:
                bf.write(struct.pack("<III", L, 4, 2048))
                bf.write(streams.detach().numpy().astype(np.float32).tobytes())

        hp = f"model.language_model.layers.{l}.attn_hyper_connection"
        post, mixed = gr_mix(streams, hp, True)
        if cfg_is_gdn(l):
            conv_state = torch.zeros(8192, 3) if l not in conv_states else conv_states[l]
            recur_state = torch.zeros(32, 128, 128) if l not in recur_states else recur_states[l]
            y, conv_state, recur_state = gdn_forward(mixed, f"model.language_model.layers.{l}", conv_state, recur_state)
            conv_states[l] = conv_state
            recur_states[l] = recur_state
        else:
            y = attn_full_forward(mixed, f"model.language_model.layers.{l}", torch.zeros(L, 2, 256), torch.zeros(L, 2, 256))
        streams = streams + post.unsqueeze(-1) * y.view(L, 1, 2048)

        mp_h = f"model.language_model.layers.{l}.mlp_hyper_connection"
        post_m, mixed_m = gr_mix(streams, mp_h, True)
        y_m = moe_forward(mixed_m, f"model.language_model.layers.{l}")
        streams = streams + post_m.unsqueeze(-1) * y_m.view(L, 1, 2048)
        print(f"layer {l} done; stream mean abs {streams.abs().mean().item():.5f}", flush=True)
        with open(out_path.replace(".bin", f"_{l}.bin"), "wb") as bf:
            bf.write(struct.pack("<III", L, 4, 2048))
            bf.write(streams.detach().numpy().astype(np.float32).tobytes())

    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", L, 4, 2048))
        f.write(streams.numpy().astype(np.float32).tobytes())
    print("wrote ref streams", out_path)


def cfg_is_gdn(l):
    # layer_types: full attention every 4th (indices 3,7,...)
    return (l % 4) != 3


if __name__ == "__main__":
    main()
