"""Finish final mixer + lm_head from saved per-layer streams of torch_full_ref.py."""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch_full_ref as ref

t0 = time.time()
path = ref.OUT_PATH + ".streams"
raw = np.fromfile(path, dtype=np.float32)
L = ref.PROMPT_IDS.__len__()
arr = raw.reshape(40, L, 4, 2048)[-1]
streams = torch.from_numpy(arr)
print("loaded streams", arr.shape, "norm", float(arr.__abs__().max()), flush=True)

hp = "model.language_model.hyper_connection_mixer"
_, mixed = ref.gr_mix_vec(streams[-1:], hp, False)
logits = ref.lin("lm_head", mixed)[0]
with open(ref.OUT_PATH, "wb") as f:
    f.write(logits.numpy().astype(np.float32).tobytes())
top = torch.topk(logits, 10)
print("REF top10:", list(zip(top.indices.tolist(), [round(v, 4) for v in top.values.tolist()])), flush=True)
print("final head seconds:", time.time() - t0, flush=True)
