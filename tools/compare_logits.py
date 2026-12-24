"""Compare GPU logits (and optional per-layer streams) against PyTorch CPU reference."""
import os, sys
import numpy as np

base = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\hassa\inference\strixWin\build"
gpu = np.fromfile(os.path.join(base, "gpu_full_logits.bin"), dtype=np.float32)
ref = np.fromfile(os.path.join(base, "ref_full_logits.bin"), dtype=np.float32)
assert gpu.shape == ref.shape, (gpu.shape, ref.shape)

cos = float(np.dot(gpu.astype(np.float64), ref.astype(np.float64)) /
            (np.linalg.norm(gpu) * np.linalg.norm(ref)))
rel_l2 = float(np.linalg.norm(gpu - ref) / np.linalg.norm(ref))
max_abs = float(np.max(np.abs(gpu - ref)))
g_top = np.argsort(-gpu)[:10].tolist()
r_top = np.argsort(-ref)[:10].tolist()
print(f"LOGITS: cosine={cos:.6f} rel_L2={rel_l2:.6f} max_abs={max_abs:.4f}")
print("GPU top10:", [(int(i), round(float(gpu[i]), 3)) for i in g_top])
print("REF top10:", [(int(i), round(float(ref[i]), 3)) for i in r_top])
overlap = len(set(g_top[:5]) & set(r_top[:5]))
print(f"top5 overlap={overlap}/5 argmax_match={g_top[0] == r_top[0]}")

sp = os.path.join(base, "ref_full_logits.bin.streams")
gp = os.path.join(base, "gpu_layer_streams.bin")
if os.path.exists(sp) and os.path.exists(gp):
    rs = np.fromfile(sp, dtype=np.float32).reshape(40, -1, 4, 2048)
    gs = np.fromfile(gp, dtype=np.float32).reshape(40, -1, 4, 2048)
    print(f"streams shapes ref={rs.shape} gpu={gs.shape}")
    for l in range(40):
        a, b = rs[l].reshape(-1), gs[l].reshape(-1)
        c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        rl = float(np.linalg.norm(a - b) / np.linalg.norm(b))
        print(f"layer {l:2d} last_row/full cosine={c:.6f} rel_L2={rl:.5f} (last row cos="
              f"{float(np.dot(rs[l,-1].ravel(), gs[l,-1].ravel())/(np.linalg.norm(rs[l,-1])*np.linalg.norm(gs[l,-1]))):.6f})")
