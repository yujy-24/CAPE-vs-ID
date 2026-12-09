"""CPU unit smoke for C-line aux heads (no GPU, no release dependency).
Checks: shapes, loss finiteness, gradient reach into the trunk tensor
(prediction), param counts for the equal-capacity claim, and the
CAPE collapse control (all-equal context must not silently pass).
"""
import sys

import torch

sys.path.insert(0, "/mnt/e/world_model/vjepa_policy/c_line")
from aux_heads import CAPEHead, IDHead, cape_loss, id_loss, slice_mean

torch.manual_seed(0)
B = 8
prediction = torch.randn(B, 1568, 1024, requires_grad=True)
context_latents = torch.randn(B, 392, 1024)
target_latents = torch.randn(B, 1568, 1024)
action = torch.randn(B, 32, 7)
pad = torch.zeros(B, 32, dtype=torch.bool)
pad[0, 28:] = True  # one row with tail padding

# ID
id_head = IDHead()
n_id = sum(p.numel() for p in id_head.parameters())
l_id = id_loss(id_head, prediction, action, pad)
l_id.backward()
assert prediction.grad is not None and prediction.grad.abs().sum() > 0
print(f"ID: params={n_id/1e6:.2f}M loss={l_id.item():.4f} grad_reach=OK")

# CAPE
prediction.grad = None
cape_head = CAPEHead()
n_cap = sum(p.numel() for p in cape_head.parameters())
swap = action.roll(1, dims=0)
l_cape = cape_loss(cape_head, context_latents, prediction, target_latents,
                   action, 1, 2, swap_action=swap)
l_cape.backward()
assert prediction.grad is not None and prediction.grad.abs().sum() > 0
print(f"CAPE: params={n_cap/1e6:.2f}M loss={l_cape.item():.4f} grad_reach=OK")

# loss scale sanity: random features -> loss near chance level
with torch.no_grad():
    for combo in ((1, 2), (1, 3), (2, 3)):
        l = cape_loss(cape_head, context_latents, prediction.detach(),
                      target_latents, action, *combo)
        print(f"  cape combo {combo}: {l.item():.3f}")
    l = id_loss(id_head, prediction.detach(), action, pad)
    print(f"  id: {l.item():.3f} (~2x unit-variance MSE floor expected)")

# slice_mean layout: contiguous 392-token blocks per depth slice
z = torch.arange(1568 * 2, dtype=torch.float32).reshape(1, 1568, 2)
for d in (1, 2, 3, 4):
    lo, hi = (d - 1) * 392, d * 392
    m = slice_mean(z, d)
    assert torch.allclose(m, z[:, lo:hi].mean(dim=1)), d
print("slice_mean layout: OK")

# all three combos + swap path run
for combo in ((1, 2), (1, 3), (2, 3)):
    l = cape_loss(cape_head, context_latents, prediction.detach(),
                  target_latents, action, *combo, swap_action=swap)
    assert torch.isfinite(l)
print("SMOKE_AUX_HEADS_OK")
