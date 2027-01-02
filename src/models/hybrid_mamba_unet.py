"""Exp044 (original Exp052 v1): pre-fusion Mamba context for each MRI modality."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.resnet_unet import ResNet34RegionHeadsUNet2D


def _group_count(channels, max_groups=8):
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )


class SharedContextEncoder(nn.Module):
    """Encode every modality/slice with the same lightweight CNN."""

    def __init__(self, channels=(8, 16, 32)):
        super().__init__()
        if len(channels) != 3 or any(int(value) <= 0 for value in channels):
            raise ValueError("context_channels must contain three positive values.")
        c0, c1, c2 = (int(value) for value in channels)
        self.out_channels = c2
        self.blocks = nn.Sequential(
            ConvNormAct(1, c0, stride=2),
            ConvNormAct(c0, c1, stride=2),
            ConvNormAct(c1, c2, stride=2),
        )

    def forward(self, x):
        return self.blocks(x)


class MultiOrderMambaMixer(nn.Module):
    """Mix 2.5D tokens using reversible slice- and spatial-major scans."""

    VALID_SCAN_COUNTS = (2, 4)

    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        scan_orders=4,
        residual_scale_init=0.1,
        mamba_factory=None,
    ):
        super().__init__()
        self.scan_orders = int(scan_orders)
        if self.scan_orders not in self.VALID_SCAN_COUNTS:
            raise ValueError(
                f"scan_orders must be one of {self.VALID_SCAN_COUNTS}, got {self.scan_orders}."
            )

        if mamba_factory is None:
            try:
                from mamba_ssm import Mamba
            except ImportError as exc:
                raise ImportError(
                    "Exp044 requires mamba-ssm. Install PyTorch first, then run "
                    "`pip install mamba-ssm==2.3.2.post1 --no-build-isolation`."
                ) from exc
            mamba_factory = Mamba

        self.d_model = int(d_model)
        self.norm = nn.LayerNorm(self.d_model)
        self.mamba = mamba_factory(
            d_model=self.d_model,
            d_state=int(d_state),
            d_conv=int(d_conv),
            expand=int(expand),
        )
        self.out_projection = nn.Linear(self.d_model, self.d_model)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))

    @staticmethod
    def _flatten_order(x, order):
        """Convert canonical [N, K, H, W, C] features to a token sequence."""
        if order == "slice_major":
            return x.contiguous().view(x.shape[0], -1, x.shape[-1])
        if order == "spatial_major":
            return x.permute(0, 2, 3, 1, 4).contiguous().view(x.shape[0], -1, x.shape[-1])
        raise ValueError(f"Unknown Mamba token order: {order}")

    @staticmethod
    def _restore_order(sequence, order, shape):
        """Restore a sequence to canonical [N, K, H, W, C] coordinates."""
        n, context_slices, height, width, channels = shape
        if order == "slice_major":
            return sequence.contiguous().view(n, context_slices, height, width, channels)
        if order == "spatial_major":
            return sequence.contiguous().view(
                n, height, width, context_slices, channels
            ).permute(0, 3, 1, 2, 4).contiguous()
        raise ValueError(f"Unknown Mamba token order: {order}")

    def forward(self, x):
        if x.ndim != 5:
            raise ValueError(f"Mamba mixer expects [N, K, C, H, W], got {tuple(x.shape)}")
        if x.shape[2] != self.d_model:
            raise ValueError(
                f"Mamba d_model={self.d_model} does not match feature channels={x.shape[2]}."
            )

        canonical = x.permute(0, 1, 3, 4, 2).contiguous()
        scan_specs = [
            ("slice_major", False),
            ("slice_major", True),
        ]
        if self.scan_orders == 4:
            scan_specs.extend([
                ("spatial_major", False),
                ("spatial_major", True),
            ])

        # Pack all scan orders into one Mamba call to avoid repeated kernel launches.
        sequences = []
        for order, reverse in scan_specs:
            sequence = self._flatten_order(canonical, order)
            sequences.append(torch.flip(sequence, dims=(1,)) if reverse else sequence)

        packed = torch.cat(sequences, dim=0)
        packed = self.mamba(self.norm(packed))
        chunks = packed.chunk(len(scan_specs), dim=0)

        restored = []
        for chunk, (order, reverse) in zip(chunks, scan_specs):
            if reverse:
                chunk = torch.flip(chunk, dims=(1,))
            restored.append(self._restore_order(chunk, order, canonical.shape))

        mixed = torch.stack(restored, dim=0).mean(dim=0)
        mixed = canonical + self.residual_scale * self.out_projection(mixed)
        return mixed.permute(0, 1, 4, 2, 3).contiguous()


class ContextReconstructionHead(nn.Module):
    """Reconstruct a one-channel residual at the original MRI resolution."""

    def __init__(self, in_channels, channels=(16, 8, 8), zero_init_output=True):
        super().__init__()
        if len(channels) != 3 or any(int(value) <= 0 for value in channels):
            raise ValueError("reconstruction_channels must contain three positive values.")
        c0, c1, c2 = (int(value) for value in channels)
        self.refine0 = ConvNormAct(in_channels, c0)
        self.refine1 = ConvNormAct(c0, c1)
        self.refine2 = ConvNormAct(c1, c2)
        self.output_projection = nn.Conv2d(c2, 1, kernel_size=1)

        if zero_init_output:
            nn.init.zeros_(self.output_projection.weight)
            nn.init.zeros_(self.output_projection.bias)

    @staticmethod
    def _upsample(x):
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x, output_size):
        x = self.refine0(self._upsample(x))
        x = self.refine1(self._upsample(x))
        x = self.refine2(self._upsample(x))
        if x.shape[-2:] != tuple(output_size):
            x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return self.output_projection(x)


class Mamba2_5DResidualAdapter(nn.Module):
    """Create one enriched center slice per modality without cross-modal mixing."""

    def __init__(
        self,
        num_modalities=4,
        context_slices=5,
        context_channels=(8, 16, 32),
        reconstruction_channels=(16, 8, 8),
        mamba_layers=1,
        d_model=32,
        d_state=16,
        d_conv=4,
        expand=2,
        scan_orders=4,
        mamba_residual_scale_init=0.1,
        adapter_scale_init=1.0,
        zero_init_delta=True,
        mamba_factory=None,
    ):
        super().__init__()
        self.num_modalities = int(num_modalities)
        self.context_slices = int(context_slices)
        self.center_index = self.context_slices // 2

        if self.num_modalities < 1:
            raise ValueError("num_modalities must be positive.")
        if self.context_slices < 1 or self.context_slices % 2 == 0:
            raise ValueError("context_slices must be a positive odd number.")
        if int(mamba_layers) < 1:
            raise ValueError("mamba_layers must be at least 1.")

        self.context_encoder = SharedContextEncoder(context_channels)
        if self.context_encoder.out_channels != int(d_model):
            raise ValueError(
                "The final context channel count must match Mamba d_model: "
                f"{self.context_encoder.out_channels} != {int(d_model)}."
            )
        self.d_model = int(d_model)

        # A small learned identity lets shared CNN/Mamba weights retain modality identity.
        self.modality_embedding = nn.Parameter(
            torch.zeros(1, self.num_modalities, 1, self.d_model, 1, 1)
        )
        self.mixers = nn.ModuleList([
            MultiOrderMambaMixer(
                d_model=self.d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                scan_orders=scan_orders,
                residual_scale_init=mamba_residual_scale_init,
                mamba_factory=mamba_factory,
            )
            for _ in range(int(mamba_layers))
        ])
        self.reconstruction = ContextReconstructionHead(
            in_channels=self.d_model,
            channels=reconstruction_channels,
            zero_init_output=bool(zero_init_delta),
        )
        self.adapter_scale = nn.Parameter(
            torch.full((self.num_modalities,), float(adapter_scale_init))
        )

    def _split_streams(self, x):
        if x.ndim != 4:
            raise ValueError(f"Exp044 expects [B, M*K, H, W], got {tuple(x.shape)}")
        batch, channels, height, width = x.shape
        expected_channels = self.num_modalities * self.context_slices
        if channels != expected_channels:
            raise ValueError(f"Exp044 expects {expected_channels} input channels, got {channels}.")
        if height % 8 != 0 or width % 8 != 0:
            raise ValueError("Input height and width must be divisible by 8.")

        # Dataset order: FLAIR[K], T1[K], T1ce[K], T2[K].
        return x.view(batch, self.num_modalities, self.context_slices, 1, height, width)

    def encode_context(self, x):
        streams = self._split_streams(x)
        batch, modalities, slices, _, height, width = streams.shape
        encoded = self.context_encoder(
            streams.reshape(batch * modalities * slices, 1, height, width)
        )
        encoded = encoded.view(
            batch,
            modalities,
            slices,
            self.d_model,
            encoded.shape[-2],
            encoded.shape[-1],
        )
        encoded = encoded + self.modality_embedding

        mixed = encoded.view(
            batch * modalities,
            slices,
            self.d_model,
            encoded.shape[-2],
            encoded.shape[-1],
        )
        for mixer in self.mixers:
            mixed = mixer(mixed)
        return mixed[:, self.center_index]

    def enrich_center_slices(self, x, return_delta=False):
        streams = self._split_streams(x)
        batch, modalities, _, _, height, width = streams.shape
        center_raw = streams[:, :, self.center_index]
        center_context = self.encode_context(x)
        delta = self.reconstruction(center_context, output_size=(height, width))
        delta = delta.view(batch, modalities, 1, height, width)
        scale = self.adapter_scale.view(1, modalities, 1, 1, 1)
        enriched = center_raw + scale * delta
        enriched = enriched.squeeze(2)
        if return_delta:
            return enriched, delta.squeeze(2)
        return enriched

    def forward(self, x):
        return self.enrich_center_slices(x)


class Hybrid2_5DMambaRegionHeadsUNet(nn.Module):
    """Lightweight pre-fusion 2.5D Mamba adapter followed by a ResNet34 region-heads U-Net."""

    def __init__(
        self,
        n_channels=20,
        n_classes=3,
        init_features=64,
        num_modalities=4,
        context_slices=5,
        context_channels=(8, 16, 32),
        reconstruction_channels=(16, 8, 8),
        mamba_layers=1,
        d_model=32,
        d_state=16,
        d_conv=4,
        expand=2,
        scan_orders=4,
        mamba_residual_scale_init=0.1,
        adapter_scale_init=1.0,
        zero_init_delta=True,
        encoder_weights="imagenet",
        require_encoder_weights=False,
        mamba_factory=None,
    ):
        super().__init__()
        expected_channels = int(num_modalities) * int(context_slices)
        if int(n_channels) != expected_channels:
            raise ValueError(
                f"Expected in_channels={expected_channels} ({num_modalities} modalities x "
                f"{context_slices} slices), got {n_channels}."
            )
        if int(n_classes) != 3:
            raise ValueError("Exp044 expects three WT/TC/ET output channels.")

        self.adapter = Mamba2_5DResidualAdapter(
            num_modalities=num_modalities,
            context_slices=context_slices,
            context_channels=context_channels,
            reconstruction_channels=reconstruction_channels,
            mamba_layers=mamba_layers,
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            scan_orders=scan_orders,
            mamba_residual_scale_init=mamba_residual_scale_init,
            adapter_scale_init=adapter_scale_init,
            zero_init_delta=zero_init_delta,
            mamba_factory=mamba_factory,
        )
        self.backbone = ResNet34RegionHeadsUNet2D(
            n_channels=num_modalities,
            n_classes=n_classes,
            init_features=init_features,
            encoder_weights=encoder_weights,
            require_encoder_weights=require_encoder_weights,
        )

    def enrich_center_slices(self, x, return_delta=False):
        return self.adapter.enrich_center_slices(x, return_delta=return_delta)

    def forward(self, x):
        enriched_center = self.adapter(x)
        return self.backbone(enriched_center)
