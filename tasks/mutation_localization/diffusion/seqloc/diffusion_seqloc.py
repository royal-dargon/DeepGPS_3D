"""
DiffusionSeqLoc — V2 wrapper around pretrained Diffusion + SeqLocConditioner.

Key differences from V1 DiffusionMutLoc:
  * No site_delta input (was always zeros anyway in V1 training).
  * No aux CE loss (loc_label is always available from training data).
  * Standard DDPM loss only.
  * CFG dropout drops only loc, keeping seq_emb pathway intact.

Training forward:
    fused_cond = conditioner(seq_emb, loc_label, drop_loc_mask)   [B, 1280]
    outputs = diffusion(protein, fused_cond, nuclei=nuclei)
    loss = outputs["loss"]   (DDPM noise MSE)

CFG inference:
    cond_emb   = conditioner(seq_emb, loc_label)
    uncond_emb = conditioner.uncond_forward(seq_emb)   # seq kept, loc=UNCOND
    pred_cond   = unet(x, t, cond_emb)
    pred_uncond = unet(x, t, uncond_emb)
    guided      = pred_uncond + scale * (pred_cond - pred_uncond)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict
from tqdm import tqdm

from .seqloc_conditioner import SeqLocConditioner, UNCOND_LOC_IDX


class DiffusionSeqLoc(nn.Module):
    def __init__(
        self,
        diffusion,                            # pretrained Diffusion instance
        conditioner: SeqLocConditioner,
        class_drop_prob: float = 0.15,
    ):
        super().__init__()
        self.diffusion       = diffusion
        self.conditioner     = conditioner
        self.class_drop_prob = class_drop_prob

    def _build_cond(
        self,
        seq_emb:    torch.Tensor,
        loc_label:  Optional[torch.Tensor],
        apply_cfg_drop: bool = True,
    ) -> torch.Tensor:
        B = seq_emb.shape[0]
        drop_mask = None
        if apply_cfg_drop and self.training and self.class_drop_prob > 0:
            drop_mask = torch.rand(B, device=seq_emb.device) < self.class_drop_prob
        return self.conditioner(seq_emb, loc_label, drop_loc_mask=drop_mask)

    def forward(
        self,
        x:          torch.Tensor,                      # [B,1,D,H,W] protein image
        seq_emb:    Optional[torch.Tensor] = None,
        loc_label:  Optional[torch.Tensor] = None,
        nuclei:     Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Training forward (standard DDPM)."""
        cond = self._build_cond(seq_emb, loc_label, apply_cfg_drop=True)
        outputs = self.diffusion(x, cond, nuclei=nuclei)
        return outputs

    @torch.no_grad()
    def sample_given_nuclei(
        self,
        nuclei:         torch.Tensor,
        seq_emb:        torch.Tensor,
        loc_label:      Optional[torch.Tensor] = None,
        guidance_scale: float = 3.0,
        cfg_rescale:    float = 0.7,
    ) -> torch.Tensor:
        """CFG inference. seq_emb stays for both cond and uncond pathways.

        cfg_rescale: float in [0, 1]. Implements the CFG-rescale technique
            from Lin et al. 2024 ("Common Diffusion Noise Schedules and
            Sample Steps are Flawed", appendix). Rescales the guided noise
            prediction so its per-sample std matches that of the conditional
            prediction, with mixing factor `cfg_rescale`. Set to 0 to disable
            (vanilla CFG); 0.7 is the empirically robust default that
            prevents CFG-collapse on OOD inputs.
        """
        self.eval()
        device     = nuclei.device
        batch_size = nuclei.shape[0]
        x = torch.randn_like(nuclei)
        diffusion = self.diffusion

        for i in tqdm(reversed(range(1, diffusion.noise_steps)),
                      desc="Generating (CFG)", leave=False):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)

            cond_emb = self.conditioner(seq_emb, loc_label, drop_loc_mask=None)
            cond_input = torch.cat([x, nuclei], dim=1)
            pred_cond  = diffusion.unet(cond_input, t, cond_emb)

            uncond_emb = self.conditioner.uncond_forward(seq_emb)
            uncond_input = torch.cat([x, nuclei], dim=1)   # nuclei kept (it's spatial conditioning, not loc)
            pred_uncond = diffusion.unet(uncond_input, t, uncond_emb)

            guided = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

            # ── CFG-rescale: prevent over-extrapolation on OOD inputs ──
            # Without this, scale=4 on a protein the UNet never saw produces
            # all-negative volumes (collapsed sample). Rescaling the guided
            # noise to match the cond prediction's std + mixing keeps DDPM
            # in the original output distribution.
            if cfg_rescale > 0.0:
                # Per-batch std along all spatial dims (B,1,1,1,1)
                dims = tuple(range(1, guided.ndim))
                std_cond   = pred_cond.std(dim=dims, keepdim=True)
                std_guided = guided.std(dim=dims, keepdim=True).clamp(min=1e-6)
                rescaled = guided * (std_cond / std_guided)
                guided = cfg_rescale * rescaled + (1.0 - cfg_rescale) * guided

            alpha     = diffusion.alpha[i]
            alpha_hat = diffusion.alpha_hat[i]
            beta      = diffusion.beta[i]
            noise     = torch.randn_like(x) if i > 1 else torch.zeros_like(x)
            x = (
                1 / torch.sqrt(alpha) * (
                    x - (beta / torch.sqrt(1 - alpha_hat)) * guided
                ) + torch.sqrt(beta) * noise
            )

        return x

    # ── Two-phase training control ─────────────────────────────────────────

    def freeze_backbone(self):
        """Phase A: freeze entire UNet; train only conditioner."""
        for p in self.diffusion.parameters():
            p.requires_grad = False
        for p in self.conditioner.parameters():
            p.requires_grad = True

    def unfreeze_seq_cond_modules(self):
        """Phase B: additionally unfreeze UNet seq_cond_modules."""
        unet = self.diffusion.unet
        for p in unet.seq_cond_modules.parameters():
            p.requires_grad = True

    def print_trainable(self):
        total  = sum(p.numel() for p in self.parameters())
        train_ = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Params: {total:,} total | {train_:,} trainable ({100*train_/total:.2f}%)")
        print(f"  conditioner: {self.conditioner.n_params():,}")
