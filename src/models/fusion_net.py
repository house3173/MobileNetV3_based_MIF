"""End-to-end MRI-PET fusion network assembled from encoder, fusion, decoder."""
from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn

from .decoder import DecoderStage, OutputHead
from .encoder import SharedMobileNetV3Encoder
from .fusion import (
    FullCrossAttentionFusion,
    SEFusion,
    SimpleFusion,
    WindowCrossAttentionFusion,
)


class FusionNet(nn.Module):
    """Full MRI-PET fusion pipeline (encoder + hierarchical fusion + decoder).

    The encoder is shared across modalities (single instance used twice).
    """

    def __init__(
        self,
        in_channels: int = 1,
        pretrained_encoder: bool = True,
        # Fusion channel widths
        f0_channels: int = 16,
        f1_channels: int = 16,
        f2_channels: int = 24,
        f3_channels: int = 40,
        se_reduction: int = 4,
        window_size: int = 8,
        num_heads_stage2: int = 2,
        num_heads_stage3: int = 4,
        # Decoder channel widths
        u2_channels: int = 24,
        u1_channels: int = 16,
        u0_channels: int = 16,
        decoder_window_size: int = 8,
        decoder_num_heads: int = 2,
        carafe_kernel: int = 5,
        carafe_compressed: int = 16,
    ) -> None:
        super().__init__()

        # ---------------- Encoder ----------------
        self.encoder = SharedMobileNetV3Encoder(
            pretrained=pretrained_encoder, in_channels=in_channels
        )
        e0c, e1c, e2c, e3c = self.encoder.tap_channels

        # ---------------- Fusion ----------------
        self.fuse0 = SimpleFusion(e0c, e0c, f0_channels)
        self.fuse1 = SEFusion(e1c, e1c, f1_channels, reduction=se_reduction)
        self.fuse2 = WindowCrossAttentionFusion(
            e2c, e2c, f2_channels,
            window_size=window_size, num_heads=num_heads_stage2,
        )
        self.fuse3 = FullCrossAttentionFusion(
            e3c, e3c, f3_channels, num_heads=num_heads_stage3,
        )

        # ---------------- Decoder ----------------
        self.dec2 = DecoderStage(
            in_channels=f3_channels, skip_channels=f2_channels, out_channels=u2_channels,
            window_size=decoder_window_size, num_heads=decoder_num_heads,
            carafe_kernel=carafe_kernel, carafe_compressed=carafe_compressed,
        )
        self.dec1 = DecoderStage(
            in_channels=u2_channels, skip_channels=f1_channels, out_channels=u1_channels,
            window_size=decoder_window_size, num_heads=decoder_num_heads,
            carafe_kernel=carafe_kernel, carafe_compressed=carafe_compressed,
        )
        self.dec0 = DecoderStage(
            in_channels=u1_channels, skip_channels=f0_channels, out_channels=u0_channels,
            window_size=decoder_window_size, num_heads=decoder_num_heads,
            carafe_kernel=carafe_kernel, carafe_compressed=carafe_compressed,
        )

        # ---------------- Head ----------------
        self.head = OutputHead(
            in_channels=u0_channels, out_channels=in_channels,
            carafe_kernel=carafe_kernel, carafe_compressed=carafe_compressed,
        )

    # ------------------------------------------------------------------ API
    def forward(self, mri: torch.Tensor, pet: torch.Tensor) -> torch.Tensor:
        """Run the full pipeline and return the fused image in [0, 1]."""
        # Encoder (shared) ------------------------------------------------
        a0, a1, a2, a3 = self.encoder(mri)
        b0, b1, b2, b3 = self.encoder(pet)

        # Fusion ----------------------------------------------------------
        f0 = self.fuse0(a0, b0)
        f1 = self.fuse1(a1, b1)
        f2 = self.fuse2(a2, b2)
        f3 = self.fuse3(a3, b3)

        # Decoder ---------------------------------------------------------
        u2 = self.dec2(f3, f2)
        u1 = self.dec1(u2, f1)
        u0 = self.dec0(u1, f0)

        # Head ------------------------------------------------------------
        y = self.head(u0)
        return y


def build_model(cfg: Mapping) -> FusionNet:
    """Construct :class:`FusionNet` from a config mapping."""
    m = cfg.model
    return FusionNet(
        in_channels=m.in_channels,
        pretrained_encoder=m.encoder.pretrained,
        f0_channels=m.fusion.f0_channels,
        f1_channels=m.fusion.f1_channels,
        f2_channels=m.fusion.f2_channels,
        f3_channels=m.fusion.f3_channels,
        se_reduction=m.fusion.se_reduction,
        window_size=m.fusion.window_size,
        num_heads_stage2=m.fusion.num_heads_stage2,
        num_heads_stage3=m.fusion.num_heads_stage3,
        u2_channels=m.decoder.u2_channels,
        u1_channels=m.decoder.u1_channels,
        u0_channels=m.decoder.u0_channels,
        decoder_window_size=m.decoder.window_size,
        decoder_num_heads=m.decoder.num_heads,
        carafe_kernel=m.decoder.carafe_kernel,
        carafe_compressed=m.decoder.carafe_compressed,
    )
