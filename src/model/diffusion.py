"""
Diffusion model implementation for conditional 3D protein-distribution generation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, List, Optional
from tqdm import tqdm

from src.model.unet_3d import UNet3D
from src.config import MODEL_CONFIG


class Diffusion(nn.Module):
    """
    DDPM diffusion model for 3D protein-distribution volumes.
    """
    def __init__(
        self,
        unet: nn.Module,
        noise_steps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        img_size: Tuple[int, int, int] = (64, 144, 144),
        device: str = "cuda"
    ):
        """
        Initialize the diffusion model.

        Args:
            unet: UNet model used for noise prediction (denoising).
            noise_steps: number of diffusion (noise) steps.
            beta_start: start value of the beta schedule.
            beta_end: end value of the beta schedule.
            img_size: volume size (depth, height, width).
            device: compute device.
        """
        super().__init__()
        self.unet = unet
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.img_size = img_size
        self.device = device

        # Build the beta schedule
        self.beta = self._prepare_noise_schedule().to(device)

        # Precompute alpha_t and related coefficients
        self.alpha = 1 - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)
        self.alpha_hat_prev = F.pad(self.alpha_hat[:-1], (1, 0), value=1.0)

        # Posterior variance
        self.posterior_variance = (
            self.beta * (1 - self.alpha_hat_prev) / (1 - self.alpha_hat)
        )

    def _prepare_noise_schedule(self) -> torch.Tensor:
        """
        Build the (linear) noise schedule.

        Returns:
            torch.Tensor: the sequence of beta values.
        """
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def sample_timesteps(self, n: int) -> torch.Tensor:
        """
        Randomly sample diffusion timesteps.

        Args:
            n: batch size.

        Returns:
            torch.Tensor: timesteps of shape [n].
        """
        return torch.randint(1, self.noise_steps, (n,), device=self.device)

    def noise_images(self, x: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Add noise to the input volume.

        Args:
            x: input volume of shape [B, C, D, H, W].
            t: timesteps of shape [B].

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - the noised volume, shape [B, C, D, H, W]
                - the added noise, shape [B, C, D, H, W]
        """
        # Per-sample alpha_hat value
        alpha_hat_t = self.alpha_hat[t][:, None, None, None, None]

        # Add noise
        noise = torch.randn_like(x)
        noisy_image = torch.sqrt(alpha_hat_t) * x + torch.sqrt(1 - alpha_hat_t) * noise

        return noisy_image, noise

    def forward(
        self,
        x: torch.Tensor,
        sequence_embedding: Optional[torch.Tensor] = None,
        nuclei: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass (training).

        Args:
            x: target protein volume [B, C, D, H, W] (noised and supervised).
            sequence_embedding: optional sequence embedding [B, seq_dim].
            nuclei: optional nuclear condition [B, 1, D, H, W].

        Returns:
            Dict[str, torch.Tensor]: loss and predictions.
        """
        # Sample random timesteps
        batch_size = x.shape[0]
        t = self.sample_timesteps(batch_size)

        # Add noise to the target volume
        noisy_image, noise = self.noise_images(x, t)

        # Assemble the UNet input by concatenating [noisy_image, nuclei] along the
        # channel dim; if nuclei is absent, concatenate a zero channel so that
        # in_channels stays consistent.
        if nuclei is None:
            cond = torch.zeros_like(noisy_image)
        else:
            cond = nuclei
        unet_input = torch.cat([noisy_image, cond], dim=1)

        # Predict the noise
        noise_pred = self.unet(unet_input, t, sequence_embedding)

        # Loss
        loss = F.mse_loss(noise_pred, noise)

        return {
            "loss": loss,
            "noise_pred": noise_pred,
            "noise": noise
        }

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        sequence_embedding: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
        return_all_steps: bool = False
    ) -> torch.Tensor:
        """
        Generate samples (inference), unconditional on nuclei.

        Args:
            n_samples: number of samples to generate.
            sequence_embedding: optional sequence embedding [B, seq_dim].
            guidance_scale: classifier-free guidance weight.
            return_all_steps: whether to return every denoising step.

        Returns:
            torch.Tensor: if return_all_steps is True, all steps of shape
                [noise_steps, B, C, D, H, W]; otherwise the final sample
                [B, C, D, H, W].
        """
        # Ensure the UNet is in eval mode
        self.unet.eval()

        # Initialize random noise
        d, h, w = self.img_size
        shape = (n_samples, 1, d, h, w)
        x = torch.randn(shape, device=self.device)

        if return_all_steps:
            all_steps = [x.cpu()]

        # Iterative denoising
        for i in tqdm(reversed(range(1, self.noise_steps)), desc="Sampling"):
            timestep = torch.full((n_samples,), i, device=self.device, dtype=torch.long)

            # For unconditional sampling we provide no nuclei, using a zero
            # condition channel to match the input channels.
            zeros_cond = torch.zeros_like(x)
            unet_input = torch.cat([x, zeros_cond], dim=1)

            # Predict the noise
            pred_noise = self.unet(unet_input, timestep, sequence_embedding)

            # alpha and beta values
            alpha = self.alpha[i]
            alpha_hat = self.alpha_hat[i]
            beta = self.beta[i]

            # Noise term (none on the last step)
            if i > 1:
                noise = torch.randn_like(x)
            else:
                noise = torch.zeros_like(x)

            # Classifier-free guidance
            if sequence_embedding is not None and guidance_scale > 1.0:
                uncond_pred = self.unet(unet_input, timestep, None)
                pred_noise = uncond_pred + guidance_scale * (pred_noise - uncond_pred)

            # Compute the next x
            x = (
                1 / torch.sqrt(alpha) * (
                    x - (beta / torch.sqrt(1 - alpha_hat)) * pred_noise
                ) + torch.sqrt(beta) * noise
            )

            if return_all_steps:
                all_steps.append(x.cpu())

        if return_all_steps:
            return torch.stack(all_steps)

        return x

    @torch.no_grad()
    def sample_given_nuclei(
        self,
        nuclei: torch.Tensor,
        sequence_embedding: torch.Tensor,
        guidance_scale: float = 3.0,
        return_all_steps: bool = False
    ) -> torch.Tensor:
        """
        Generate the protein distribution given a nucleus volume and a protein
        sequence embedding.

        Args:
            nuclei: nuclear volume of shape [B, 1, D, H, W].
            sequence_embedding: sequence embedding of shape [B, seq_dim].
            guidance_scale: classifier-free guidance weight.
            return_all_steps: whether to return every denoising step.

        Returns:
            torch.Tensor: generated protein distribution, shape [B, 1, D, H, W].
        """
        # Move inputs to the right device
        nuclei = nuclei.to(self.device)
        sequence_embedding = sequence_embedding.to(self.device)

        batch_size = nuclei.shape[0]

        # Initialize random noise (the predicted target channel)
        x = torch.randn_like(nuclei)

        if return_all_steps:
            all_steps = [x.cpu()]

        for i in tqdm(reversed(range(1, self.noise_steps)), desc="Generating protein distribution"):
            timestep = torch.full((batch_size,), i, device=self.device, dtype=torch.long)

            # Conditional and unconditional inputs
            cond_input = torch.cat([x, nuclei], dim=1)
            uncond_input = torch.cat([x, torch.zeros_like(nuclei)], dim=1)

            # Predict the noise
            pred_noise = self.unet(cond_input, timestep, sequence_embedding)
            uncond_pred = self.unet(uncond_input, timestep, None)

            # Classifier-free guidance
            guided_pred = uncond_pred + guidance_scale * (pred_noise - uncond_pred)

            # alpha and beta values
            alpha = self.alpha[i]
            alpha_hat = self.alpha_hat[i]
            beta = self.beta[i]

            # Noise term (none on the last step)
            if i > 1:
                noise = torch.randn_like(x)
            else:
                noise = torch.zeros_like(x)

            # Compute the next x
            x = (
                1 / torch.sqrt(alpha) * (
                    x - (beta / torch.sqrt(1 - alpha_hat)) * guided_pred
                ) + torch.sqrt(beta) * noise
            )

            if return_all_steps:
                all_steps.append(x.cpu())

        if return_all_steps:
            return torch.stack(all_steps)

        return x


def get_diffusion_model(model_config: Dict = None) -> Diffusion:
    """
    Build a Diffusion model instance.

    Args:
        model_config: model configuration; uses the default if None.

    Returns:
        Diffusion: the model instance.
    """
    if model_config is None:
        model_config = MODEL_CONFIG

    # UNet and diffusion configs
    unet_config = model_config.get("unet", {})
    diffusion_config = model_config.get("diffusion", {})

    # Build the UNet
    unet = UNet3D(
        in_channels=unet_config.get("in_channels", 2),
        out_channels=unet_config.get("out_channels", 1),
        channels=unet_config.get("channels", [32, 64, 128, 256]),
        time_dim=unet_config.get("time_dim", 256),
        sequence_dim=unet_config.get("sequence_dim", 512),
        attention_levels=unet_config.get("attention_levels", [False, True, True, True]),
        n_heads=unet_config.get("n_heads", 8)
    )

    # Build the Diffusion wrapper
    diffusion = Diffusion(
        unet=unet,
        noise_steps=diffusion_config.get("noise_steps", 1000),
        beta_start=diffusion_config.get("beta_start", 1e-4),
        beta_end=diffusion_config.get("beta_end", 0.02),
        img_size=diffusion_config.get("img_size", (64, 144, 144)),
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    return diffusion
