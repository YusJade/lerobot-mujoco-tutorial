"""RL Token encoder/decoder (Eq. (1) and Eq. (2) of the RLT paper).

Notation:
    z       : VLA final-layer token embeddings, shape (B, M, embed_dim)
    e_rl    : learnable special RL token appended at the end of the sequence
    g_phi   : lightweight Transformer encoder producing z_rl
    d_phi   : causal Transformer decoder reconstructing z_1..z_M
    h_phi   : linear output head predicting z_hat

Eq. (1): z_rl = g_phi([z_1, ..., z_M, e_rl])[-1]
Eq. (2): L_ro = masked MSE(h_phi(d_phi([z_rl, sg(z_1), ..., sg(z_{M-1})])), sg(z))
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class RLTokenEncoderDecoder(nn.Module):
    """Compress VLA token embeddings into an RL token and reconstruct them.

    Args:
        embed_dim: dimensionality of the VLA token embeddings ``z``.
        token_dim: dimensionality of the RL token ``z_rl`` (defaults to
            ``embed_dim``).
        num_encoder_layers: number of layers in ``g_phi``.
        num_decoder_layers: number of layers in ``d_phi``.
        num_heads: number of attention heads.
        mlp_ratio: feed-forward expansion ratio.
        dropout: dropout probability.
    """

    def __init__(
        self,
        embed_dim: int,
        token_dim: Optional[int] = None,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.token_dim = int(token_dim) if token_dim is not None else int(embed_dim)
        self.num_encoder_layers = int(num_encoder_layers)
        self.num_decoder_layers = int(num_decoder_layers)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.dropout = float(dropout)

        # Avoid invalid nhead when embed_dim is small (e.g. smoke tests).
        nhead = self.num_heads
        if self.embed_dim % nhead != 0:
            for candidate in (4, 2, 1):
                if self.embed_dim % candidate == 0:
                    nhead = candidate
                    break
            else:
                nhead = 1
        self.num_heads = nhead

        hidden_dim = max(1, int(self.embed_dim * self.mlp_ratio))

        # Learnable special token e_rl (shared across batch).
        self.e_rl = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.normal_(self.e_rl, mean=0.0, std=0.02)

        # g_phi: lightweight Transformer encoder over [z, e_rl].
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=self.num_heads,
            dim_feedforward=hidden_dim,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.g_phi = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_encoder_layers,
            norm=nn.LayerNorm(self.embed_dim),
            enable_nested_tensor=False,
        )

        # Optional projections when token_dim != embed_dim.
        if self.token_dim != self.embed_dim:
            self.rl_out_proj: nn.Module = nn.Linear(self.embed_dim, self.token_dim)
            self.rl_in_proj: nn.Module = nn.Linear(self.token_dim, self.embed_dim)
        else:
            self.rl_out_proj = nn.Identity()
            self.rl_in_proj = nn.Identity()

        # d_phi: causal Transformer operating on [z_rl, sg(z_{<M})].
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=self.num_heads,
            dim_feedforward=hidden_dim,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.d_phi = nn.TransformerEncoder(
            decoder_layer,
            num_layers=self.num_decoder_layers,
            norm=nn.LayerNorm(self.embed_dim),
            enable_nested_tensor=False,
        )

        # h_phi: linear reconstruction head.
        self.h_phi = nn.Linear(self.embed_dim, self.embed_dim)

    # ------------------------------------------------------------------
    # Eq. (1): encode
    # ------------------------------------------------------------------
    def encode(
        self,
        z: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode token embeddings into z_rl.

        Args:
            z: (B, M, embed_dim) VLA token embeddings.
            key_padding_mask: optional (B, M) boolean mask, True = padded.

        Returns:
            z_rl of shape (B, token_dim).
        """
        if z.dim() != 3:
            raise ValueError(f"Expected z of shape (B, M, embed_dim), got {tuple(z.shape)}")
        b = z.shape[0]
        e_rl = self.e_rl.expand(b, 1, self.embed_dim).to(dtype=z.dtype, device=z.device)
        seq = torch.cat([z, e_rl], dim=1)  # (B, M + 1, E)

        enc_mask = None
        if key_padding_mask is not None:
            enc_mask = torch.cat(
                [
                    key_padding_mask.to(device=z.device),
                    torch.zeros(b, 1, dtype=torch.bool, device=z.device),
                ],
                dim=1,
            )
        out = self.g_phi(seq, src_key_padding_mask=enc_mask)  # (B, M + 1, E)
        z_rl = out[:, -1, :]  # position M (the appended e_rl token)
        return self.rl_out_proj(z_rl)

    # ------------------------------------------------------------------
    # Eq. (2): decode
    # ------------------------------------------------------------------
    def decode(
        self,
        z_rl: torch.Tensor,
        z_target: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Autoregressively reconstruct z from z_rl and a shifted target prefix.

        Input sequence to ``d_phi`` is ``[z_rl, z_target[:, :-1]]`` with a
        causal attention mask, followed by the linear head ``h_phi``.

        Args:
            z_rl: (B, token_dim) RL token.
            z_target: (B, M, embed_dim) target token embeddings (already
                detached by the caller for the stop-gradient target).
            key_padding_mask: optional (B, M) boolean mask, True = padded.

        Returns:
            z_hat of shape (B, M, embed_dim).
        """
        if z_target.dim() != 3:
            raise ValueError(
                f"Expected z_target of shape (B, M, embed_dim), got {tuple(z_target.shape)}"
            )
        b, m, e = z_target.shape
        if e != self.embed_dim:
            raise ValueError(f"Expected embed_dim={self.embed_dim}, got {e}")
        if z_rl.dim() == 1:
            z_rl = z_rl.unsqueeze(0)
        z_rl_embed = self.rl_in_proj(z_rl)  # (B, E)
        z_rl_embed = z_rl_embed.to(dtype=z_target.dtype, device=z_target.device)

        if m > 1:
            prefix = z_target[:, :-1, :]
            dec_in = torch.cat([z_rl_embed.unsqueeze(1), prefix], dim=1)
        else:
            dec_in = z_rl_embed.unsqueeze(1)

        # Causal mask: position i may only attend to positions <= i.
        causal_mask = torch.zeros(m, m, dtype=z_target.dtype, device=z_target.device)
        upper = torch.triu(torch.ones(m, m, dtype=torch.bool, device=z_target.device), diagonal=1)
        causal_mask = causal_mask.masked_fill(upper, float("-inf"))

        dec_mask = None
        if key_padding_mask is not None:
            kpm = key_padding_mask.to(device=z_target.device, dtype=torch.bool)
            if kpm.dim() == 1:
                kpm = kpm.unsqueeze(0)
            # Input positions: z_rl (always valid) + z_target[:, :-1].
            dec_mask = torch.cat(
                [
                    torch.zeros(b, 1, dtype=torch.bool, device=z_target.device),
                    kpm[:, :-1] if m > 1 else kpm[:, :0],
                ],
                dim=1,
            )

        out = self.d_phi(dec_in, mask=causal_mask, src_key_padding_mask=dec_mask)
        z_hat = self.h_phi(out)
        return z_hat

    # ------------------------------------------------------------------
    # Reconstruction loss (stop-gradient on z)
    # ------------------------------------------------------------------
    def compute_loss(
        self,
        z: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute masked MSE reconstruction loss L_ro.

        ``z`` is detached before being used as both encoder input and decoder
        target (stop-gradient), so gradients update ``g_phi``/``d_phi``/``h_phi``
        parameters but never flow back into the frozen VLA backbone.

        Args:
            z: (B, M, embed_dim) VLA token embeddings.
            key_padding_mask: optional (B, M) boolean mask, True = padded.

        Returns:
            (loss, z_rl) where loss is a scalar tensor and z_rl is (B, token_dim).
        """
        z_bar = z.detach()  # stop-gradient (sg(.)) on target tokens
        z_rl = self.encode(z_bar, key_padding_mask=key_padding_mask)
        z_hat = self.decode(z_rl, z_bar, key_padding_mask=key_padding_mask)

        diff = z_hat - z_bar
        if key_padding_mask is not None:
            mask = key_padding_mask.to(device=z.device, dtype=torch.bool)
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            valid = (~mask).to(dtype=diff.dtype).unsqueeze(-1)  # (B, M, 1)
            denom = valid.sum() * self.embed_dim
            loss = (diff.pow(2) * valid).sum() / denom.clamp(min=1.0)
        else:
            loss = diff.pow(2).mean()
        return loss, z_rl

    def freeze(self) -> "RLTokenEncoderDecoder":
        """Freeze all parameters and set the module to eval mode."""
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        return self
