"""GPU smoke for C-line AuxVJEPAPolicy: real assembled model from the
training checkpoint + synthetic batch with exact official lattice geometry.
Checks (bs=1, ~5GiB): full forward through encoder/predictor/expert, aux
loss values at init (for lambda calibration), and aux-only gradient reach
into predictor parameters. Run AFTER the label collection frees the GPU.
"""
import hashlib
import json
import sys

import torch

sys.path.insert(0, "/mnt/e/world_model/vjepa_policy/VJEPA-Policy-release")
sys.path.insert(0, "/mnt/e/world_model/vjepa_policy/c_line")
from vjepa_policy.data import CausalPatchMask
from vjepa_policy.policy_serving.libero import VJEPAPolicyServing
from aux_policy import AuxVJEPAPolicy

BASE = "/mnt/e/world_model/vjepa_policy"

serve = VJEPAPolicyServing(
    ckpt_path=f"{BASE}/runs/full_4gpu_seed7_20261202T015921Z/checkpoint_step021360.pt",
    pretrained_encoder=f"{BASE}/weights/vjepa2_1_vitl_dist_vitG_384.pt",
    text_cache_dir=f"{BASE}/cache/libero_t5",
)
inner = None  # serving exposes components directly (libero.py:987-990)
from vjepa_policy.state import packed_state_dim
assert serve.predictor.proprio_dim == packed_state_dim(48), serve.predictor.proprio_dim
N_CTX, N_TGT = serve.m_enc.shape[1], serve.m_pred.shape[1]
SLICE = N_TGT // 4
print(f"lattice: n_ctx={N_CTX} n_tgt={N_TGT} slice={SLICE} "
      f"num_frames={serve.num_frames} context_len={serve.context_len}")
INNER_KW = dict(
    context_len=serve.context_len, proprio_dim=8, proprio_encoding="identity",
    max_state_dim=48,
)

with open(f"{BASE}/d1_raw/task_texts.json") as fh:
    text = json.load(fh)["2"]
from vjepa_policy.datasets import DEFAULT_PROMPT
prompt = DEFAULT_PROMPT.format(task=text)
digest = hashlib.sha256(prompt.encode()).hexdigest()
path = f"{serve.text_cache_dir}/{digest}.t5_len{serve.t5_len}.pt"
payload = torch.load(path, map_location="cpu", weights_only=False)
lang = payload["context"].unsqueeze(0).to(serve.device)
lang_mask = payload["mask"].bool().unsqueeze(0).to(serve.device)

masks_enc = [serve.m_enc]
masks_pred = [serve.m_pred]

torch.manual_seed(7)
clips = torch.randn(1, 2, 3, serve.num_frames, 224, 224).to(serve.device)  # [B,V,C,T,H,W]
action = 0.1 * torch.randn(1, 32, 7).to(serve.device)
pad = torch.zeros(1, 32, dtype=torch.bool, device=serve.device)
proprio = 0.1 * torch.randn(1, 8).to(serve.device)
batch = (clips, lang, lang_mask, masks_enc, masks_pred, action, pad, proprio)

for arm in ("none", "id", "cape"):
    model = AuxVJEPAPolicy(
        serve.encoder, serve.predictor, serve.action_expert,
        loss_exp=1.0, aux_arm=arm, lam=0.05, **INNER_KW,
    ).to(serve.device).train()
    # aux-only gradient: silence the official terms
    model.world_loss_weight = 0.0
    model.action_loss_weight = 0.0
    loss, metrics = model(batch)
    model.zero_grad()
    loss.backward()
    gpred = sum(p.grad.abs().sum().item() for p in model.predictor.parameters()
                if p.grad is not None)
    ghead = sum(p.grad.abs().sum().item() for p in model.aux_head.parameters()) \
        if arm != "none" else 0.0
    print(f"arm={arm}: loss={loss.item():.4f} aux="
          f"{metrics.get('loss_aux', torch.tensor(0)).item():.4f} "
          f"grad_pred={gpred:.4f} grad_head={ghead:.4f}", flush=True)
    del model
    torch.cuda.empty_cache()
print("GPU_SMOKE_C_LINE_DONE")
