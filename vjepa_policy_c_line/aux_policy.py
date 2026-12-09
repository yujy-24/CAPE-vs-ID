"""AuxVJEPAPolicy: official VJEPAPolicy forward (copied verbatim from the
release, src/vjepa_policy/models/vjepa_policy.py:198-305) + one auxiliary
third loss term. Official code is NOT modified; this subclass lives outside
the release tree. Arms: "none" (control), "id", "cape".

The aux heads consume the predictor pathway (context_latents / prediction /
target_latents already computed by the official forward), so gradients reach
the shared trunk; the frozen encoder, action expert, and all original loss
logic are untouched.
"""
import torch
import torch.nn.functional as F

from vjepa_policy.models.vjepa_policy import VJEPAPolicy, encode_video_views
from vjepa_policy.models.backbone.masks import apply_masks
from vjepa_policy.state import prepare_proprio_state

from aux_heads import CAPEHead, IDHead, cape_loss, id_loss

CAPE_K_COMBOS = ((1, 2), (1, 3), (2, 3))


class AuxVJEPAPolicy(VJEPAPolicy):
    def __init__(self, *args, aux_arm=None, lam=None, aux_seed=1234, **kwargs):
        import os
        aux_arm = aux_arm or os.environ.get("AUX_ARM", "none")
        lam = lam if lam is not None else float(os.environ.get("AUX_LAM", "0.0"))
        super().__init__(*args, **kwargs)
        assert aux_arm in ("none", "id", "cape")
        self.aux_arm = aux_arm
        self.lam = lam
        self.aux_rng = torch.Generator().manual_seed(aux_seed)
        self._aux_step = 0
        init_ckpt = os.environ.get("AUX_INIT_CKPT", "")
        if init_ckpt:
            payload = torch.load(init_ckpt, map_location="cpu", weights_only=False, mmap=True)
            if not all(key in payload for key in ("predictor", "action_expert")):
                raise RuntimeError("AUX_INIT_CKPT needs predictor and action_expert blocks")
            self.predictor.load_state_dict(payload["predictor"], strict=True)
            self.action_expert.load_state_dict(payload["action_expert"], strict=True)
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            print(f"[aux] loaded predictor/action_expert from {init_ckpt} "
                  f"at source step={payload.get('step')}; fresh training step=0", flush=True)
        # The official Trainer optimizes and saves predictor parameters. Register
        # the auxiliary head inside it so the head trains and survives checkpoints.
        if aux_arm == "id":
            self.predictor.aux_head = IDHead(dim=1024)
        elif aux_arm == "cape":
            self.predictor.aux_head = CAPEHead(dim=1024)

    @property
    def aux_head(self):
        return getattr(self.predictor, "aux_head", None)

    def forward(self, batch):
        clips, language, language_mask, masks_enc, masks_pred, action, action_pad, state = batch
        if clips.ndim == 6 and clips.shape[1] != getattr(self.predictor, "num_views", 1):
            raise ValueError(
                f"clip view count {clips.shape[1]} does not match Predictor "
                f"num_views={getattr(self.predictor, 'num_views', 1)}"
            )
        if state.ndim != 2 or state.shape[-1] != self.raw_proprio_dim:
            raise ValueError(
                f"state must be [B,{self.raw_proprio_dim}], got {tuple(state.shape)}"
            )
        state = prepare_proprio_state(
            state,
            raw_state_dim=self.raw_proprio_dim,
            encoding=self.proprio_encoding,
            max_state_dim=self.max_state_dim,
        )

        # ---- official forward, verbatim except retaining tensors for aux ----
        with torch.no_grad():
            target_latents = encode_video_views(self.encoder, clips)
            target_latents = F.layer_norm(
                target_latents, (target_latents.size(-1),)
            )
        if self.latent_layout is not None:
            expected_tokens = self.latent_layout.total_tokens
            if target_latents.shape[1] != expected_tokens:
                raise ValueError(
                    f"encoder returned {target_latents.shape[1]} compact tokens, "
                    f"but layout requires {expected_tokens}"
                )

        loss_world = clips.new_zeros(())
        cosine = clips.new_zeros(())
        predictor_kv = None
        prediction = None
        context_latents = None
        for mask_enc, mask_pred in zip(masks_enc, masks_pred):
            if self.latent_layout is not None:
                self.latent_layout.validate_mask(mask_enc, target=False)
                self.latent_layout.validate_mask(mask_pred, target=True)
            with torch.no_grad():
                context_latents = encode_video_views(self.encoder, clips, mask_enc)
            prediction, predictor_kv = self.predictor(
                context_latents,
                mask_enc,
                mask_pred,
                language=language,
                language_mask=language_mask,
                proprio=state,
            )
            target = apply_masks(target_latents, [mask_pred])
            per_token = (
                torch.mean(torch.abs(prediction - target) ** self.loss_exp, dim=-1)
                / self.loss_exp
            )
            per_token_cosine = F.cosine_similarity(
                prediction.float(), target.float(), dim=-1
            )
            if self.patch_valid is None:
                loss_world = loss_world + per_token.mean()
                cosine = cosine + per_token_cosine.mean()
            else:
                valid_tokens = self.patch_valid[mask_pred].to(per_token.dtype)
                denominator = valid_tokens.sum().clamp_min(1.0)
                loss_world = loss_world + (per_token * valid_tokens).sum() / denominator
                cosine = cosine + (per_token_cosine * valid_tokens).sum() / denominator
        mask_count = len(masks_enc)
        loss_world = loss_world / mask_count

        dof_mask = (~action_pad).unsqueeze(-1).expand_as(action).float()
        predicted_velocity, target_velocity = self.action_expert(
            predictor_kv,
            action,
            language,
            language_mask,
            state,
            context_len=self.context_len,
            dof_mask=dof_mask,
        )
        valid_actions = (~action_pad).float()
        per_action = F.mse_loss(
            predicted_velocity, target_velocity, reduction="none"
        ).mean(dim=-1)
        loss_action = (
            (per_action * valid_actions).sum()
            / valid_actions.sum().clamp_min(1.0)
        )
        loss = (
            self.world_loss_weight * loss_world
            + self.action_loss_weight * loss_action
        )

        # ---- auxiliary third term (C-line) ----
        metrics = {
            "loss": loss.detach(),
            "loss_world": loss_world.detach(),
            "loss_action": loss_action.detach(),
            "cos_sim": (cosine / mask_count).detach(),
        }
        if self.aux_arm != "none":
            if self.aux_arm == "id":
                loss_aux = id_loss(self.aux_head, prediction, action, action_pad)
            else:
                combo = CAPE_K_COMBOS[
                    torch.randint(len(CAPE_K_COMBOS), (1,), generator=self.aux_rng).item()
                ]
                swap = action[torch.roll(torch.arange(len(action), device=action.device), 1)]
                loss_aux = cape_loss(
                    self.aux_head, context_latents, prediction, target_latents,
                    action, combo[0], combo[1], swap_action=swap,
                )
            loss = loss + self.lam * loss_aux
            metrics["loss_aux"] = loss_aux.detach()
            import os
            calibration = os.environ.get("AUX_CALIBRATE") == "1"
            log_every = int(os.environ.get("AUX_LOG_EVERY", "0"))
            if calibration or log_every > 0:
                import torch.distributed as dist
                rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
                accum = int(os.environ.get("AUX_CALIB_ACCUM", "1"))
                interval = accum if calibration else log_every
                if rank == 0 and (self._aux_step + 1) % interval == 0:
                    label = "aux-calibration" if calibration else "aux-train"
                    print(f"[{label}] arm={self.aux_arm} "
                          f"microstep={self._aux_step + 1} "
                          f"loss_aux={loss_aux.detach().item():.8f}", flush=True)
        metrics["loss"] = loss.detach()
        self._aux_step += 1
        return loss, metrics
