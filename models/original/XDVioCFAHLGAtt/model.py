"""Single-output RGB/VGGish CFA -> HLGAtt -> hyperbolic anomaly detector.

This is an assumption-dependent implementation, not an exact reproduction;
see layers.py for source references and choices resolving ambiguous equations.
The former online branch and architecture-specific optimizer attributes are
intentionally absent. Existing training/evaluation callers need integration.
"""

import math

import torch
from torch import nn

from layers import (CrossModalFusionAdapter, HLGAttention, HyperbolicClassifier,
                    bound_tangent, expmap0)


class Model(nn.Module):
    """Inputs [B,T,1152], optional integer lengths [B]; logits [B,T,1].

    Optional args (no configuration-file changes required):
      cfa_dim=512, cfa_heads=8, prefix_size=64, bottleneck_size=256,
      dropout=0.1, hyperbolic_dim=32, leaky_relu_slope=-2.,
      classifier_epsilon=2., max_tangent_norm=5., curvature=-1.

    Widths 512 and D_H=32 are implementation defaults, not reported dimensions.
    We interpret the paper's 2D_H as spatial fused width: 2D_H+1 ambient
    coordinates after expmap; each branch has D_H+1 ambient coordinates.
    This resolves ambiguous dimension notation explicitly. Curvature is fixed
    at -1 despite the paper's separate discussion of learned curvature.
    max_seqlen is deliberately ignored: it never determines parameter shapes.

    Parameters/CFA support float32 or float64. Geometry always runs float64,
    with autocast disabled, and output is returned in the input dtype.
    Explicit half/bfloat16 inputs or parameters are unsupported. Padded logits
    are zero, which is probability 0.5 after sigmoid; downstream losses and
    metrics must still exclude padding.
    """

    def __init__(self, args):
        super().__init__()
        if getattr(args, 'feature_size', 1152) != 1152:
            raise ValueError('Model requires feature_size=1152 (1024 RGB + 128 audio)')
        if getattr(args, 'num_classes', 1) != 1:
            raise ValueError('Model supports num_classes=1 only')
        if getattr(args, 'curvature', -1.) != -1.:
            raise ValueError('Only fixed curvature -1 is supported')
        dim = getattr(args, 'hyperbolic_dim', 32)
        if not isinstance(dim, int) or dim < 1:
            raise ValueError('hyperbolic_dim must be a positive spatial dimension')
        self.max_tangent_norm = getattr(args, 'max_tangent_norm', 5.)
        if not math.isfinite(self.max_tangent_norm) or not 0 < self.max_tangent_norm <= 10:
            raise ValueError('max_tangent_norm must be in (0,10] for float64 geometry')
        slope = getattr(args, 'leaky_relu_slope', -2.)
        epsilon = getattr(args, 'classifier_epsilon', 2.)
        if not math.isfinite(slope) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError('Require finite LeakyReLU slope and positive classifier epsilon')
        self.cfa = CrossModalFusionAdapter(
            out_dim=2 * dim, width=getattr(args, 'cfa_dim', 512),
            heads=getattr(args, 'cfa_heads', 8),
            prefix_size=getattr(args, 'prefix_size', 64),
            bottleneck_size=getattr(args, 'bottleneck_size', 256),
            dropout=getattr(args, 'dropout', 0.1))
        self.hlgatt = HLGAttention(2 * dim, dim, negative_slope=slope)
        self.classifier = HyperbolicClassifier(dim, epsilon, self.max_tangent_norm)

    def forward(self, inputs, seq_len=None):
        if inputs.ndim != 3 or inputs.shape[-1] != 1152:
            raise ValueError('inputs must have shape [B,T,1152]')
        if inputs.shape[0] < 1 or inputs.shape[1] < 1:
            raise ValueError('B and T must be positive; zero valid lengths are supported')
        if inputs.dtype not in (torch.float32, torch.float64):
            raise TypeError('inputs must be float32 or float64')
        if self.cfa.query.weight.dtype not in (torch.float32, torch.float64):
            raise TypeError('Model parameters must be float32 or float64')
        batch, time, _ = inputs.shape
        if seq_len is None:
            valid = torch.ones(batch, time, dtype=torch.bool, device=inputs.device)
        else:
            if seq_len.ndim != 1 or seq_len.shape[0] != batch:
                raise ValueError('seq_len must have shape [B]')
            if seq_len.dtype not in (torch.int8, torch.int16, torch.int32,
                                     torch.int64, torch.uint8):
                raise TypeError('seq_len must contain integers')
            lengths = seq_len.to(device=inputs.device, dtype=torch.int64)
            torch._assert_async(((lengths >= 0) & (lengths <= time)).all(),
                                'seq_len must be between zero and T')
            valid = torch.arange(time, device=inputs.device)[None, :] < lengths[:, None]
        # Sanitize padding before projections, even if it contains NaNs/garbage.
        clean = inputs.masked_fill(~valid[..., None], 0.)
        torch._assert_async(torch.isfinite(clean).all(), 'Valid inputs must be finite')
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            clean = clean.to(dtype=self.cfa.query.weight.dtype)
            fused = self.cfa(clean[..., :1024], clean[..., 1024:], valid)
            tangent = bound_tangent(fused.to(torch.float64), self.max_tangent_norm)
            hyperbolic = expmap0(tangent)
            attended = self.hlgatt(hyperbolic, valid)
            logits = self.classifier(attended).to(dtype=inputs.dtype)
        return logits.masked_fill(~valid[..., None], 0.)
