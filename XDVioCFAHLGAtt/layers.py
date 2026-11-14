"""CFA and HLGAtt components; an assumption-dependent implementation.

Sources:
  CFA/HLGAtt: https://arxiv.org/html/2412.20455v1 (Figure 2, Sections 3.2-3.4).
  Lorentz linear map: https://arxiv.org/html/2105.14686v3 (Equation 1).
  Classifier: https://arxiv.org/html/2305.18797v2 (Equation 18), checked against
  https://github.com/xiaogangpeng/HyperVD/blob/master/model.py (HypClassifier).

Geometry uses curvature K=-1: <x,x>_L=-1 and x[...,0]>0. A spatial
dimension d requires d+1 ambient coordinates, including the time-like one.
The time-like coordinate is geometric, not video time. Geometry helpers promote
to float64; Model also disables autocast around geometry and Euclidean fusion.
Parameters are unconstrained and mapped to valid points; no manifold optimizer
or third-party geometry dependency is required.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def lorentz_inner(x, y, keepdim=False):
    """Broadcasting inner product on the last (ambient coordinate) axis."""
    x, y = x.to(torch.float64), y.to(torch.float64)
    return (x[..., 1:] * y[..., 1:]).sum(-1, keepdim=keepdim) - (
        x[..., :1] * y[..., :1]
    ).sum(-1, keepdim=keepdim)


def on_hyperboloid(x, atol=1e-8, rtol=1e-8):
    """Per-point Boolean validity, including finite coordinates and upper sheet."""
    x = x.to(torch.float64)
    return (torch.isfinite(x).all(-1) & (x[..., 0] > 0)
            & torch.isclose(lorentz_inner(x, x), x.new_tensor(-1.),
                            atol=atol, rtol=rtol))


def lift_spatial(spatial):
    """Reconstruct the positive time coordinate, preserving K=-1."""
    spatial = spatial.to(torch.float64)
    time = torch.sqrt(1. + spatial.square().sum(-1, keepdim=True))
    return torch.cat((time, spatial), dim=-1)


def bound_tangent(spatial, max_norm):
    """Smooth radial bound r -> r/(1+r/max_norm), an explicit numerical addition.

    This precedes the exact exponential map, rather than clamping its output.
    It bounds exponential growth while retaining radial/directional gradients.
    """
    spatial = spatial.to(torch.float64)
    norm = torch.linalg.vector_norm(spatial, dim=-1, keepdim=True)
    return spatial / (1. + norm / max_norm)


def expmap0(spatial):
    """Exact origin exponential of tangent (0, spatial), adding one coordinate.

    The small-radius Taylor branch avoids 0/0 and has the correct derivative at
    the origin. Large unbounded tangents can overflow; bound them explicitly
    with bound_tangent before this function when required.
    """
    spatial = spatial.to(torch.float64)
    radius = torch.linalg.vector_norm(spatial, dim=-1, keepdim=True)
    radius_sq = radius.square()
    ratio = torch.where(radius < 1e-4,
                        1. + radius_sq / 6. + radius_sq.square() / 120.,
                        torch.sinh(radius) / radius.clamp_min(1e-4))
    return torch.cat((torch.cosh(radius), ratio * spatial), dim=-1)


def lorentz_normalize(x):
    """Normalize a future timelike sum. Zero sums become the origin.

    Nonzero spacelike/lightlike inputs are errors, not repaired by taking abs
    or clamping their norm. Convex sums of upper-sheet points are timelike.
    """
    x = x.to(torch.float64)
    origin = lift_spatial(torch.zeros_like(x[..., 1:]))
    x = torch.where((x == 0).all(-1, keepdim=True), origin, x)
    norm_sq = -lorentz_inner(x, x, keepdim=True)
    torch._assert_async(((norm_sq > 0) & (x[..., :1] > 0)
                         & torch.isfinite(norm_sq)).all(),
                        'Lorentz normalization requires future timelike vectors')
    return x / torch.sqrt(norm_sq)


def _distance_from_inner(inner, scale):
    u = -inner - 1.
    tolerance = 64 * torch.finfo(inner.dtype).eps * scale
    torch._assert_async((u >= -tolerance).all(),
                        'Lorentz distance requires points on the same hyperboloid')
    eps = 1e-12
    return torch.acosh(1. + u.clamp_min(0.) + eps) - math.acosh(1. + eps)


def lorentz_distance(x, y):
    """Geodesic distance for valid unit hyperboloid points, broadcasting x/y.

    acosh has an infinite derivative at 1. Use acosh(1+u+eps)-acosh(1+eps)
    (eps=1e-12 in float64) as a zero-preserving near-coincidence regularization.
    Only roundoff-sized negative u is clipped; larger violations are rejected.
    The tolerance accounts for cancellation in the original coordinate products.
    """
    x, y = x.to(torch.float64), y.to(torch.float64)
    scale = (x[..., 1:] * y[..., 1:]).abs().sum(-1) + (x[..., 0] * y[..., 0]).abs()
    return _distance_from_inner(lorentz_inner(x, y), scale)


def pairwise_lorentz_distance(x, y):
    """[B,N,d+1] x [B,M,d+1] -> [B,N,M], without an O(B*N*M*d) tensor."""
    x, y = x.to(torch.float64), y.to(torch.float64)
    spatial = x[..., 1:] @ y[..., 1:].transpose(-1, -2)
    time = x[..., :1] @ y[..., :1].transpose(-1, -2)
    scale = (x[..., 1:].abs() @ y[..., 1:].abs().transpose(-1, -2)) + time.abs()
    return _distance_from_inner(spatial - time, scale)


def masked_softmax(scores, valid, dim=-1):
    """valid=True participates. All-masked rows have zero values/finite backward.

    valid must broadcast to scores. Replacing all-masked rows before softmax
    avoids both softmax(-inf,...,-inf) and NaNs in its backward pass.
    """
    masked = scores.masked_fill(~valid, -torch.inf)
    any_valid = valid.any(dim=dim, keepdim=True)
    masked = torch.where(any_valid, masked, torch.zeros_like(masked))
    return torch.softmax(masked, dim=dim).masked_fill(~valid, 0.)


class CrossModalFusionAdapter(nn.Module):
    """Temporal prefix interpretation of CFA, with explicit projected attention.

    Inputs: visual [B,T,1024], audio [B,T,128], valid [B,T]. The paper's
    [B,D_A,D_p] prefixes are interpreted as D_p temporal tokens: parameters
    [1,128,P] are transposed to [1,P,128], expanded across B, then projected.
    Concatenation is on the key/value sequence axis: [B,P+T,C]. This axis choice
    is an assumption; it is not unambiguously specified by the paper.

    Q:1024->C (also the visual residual), K/V:128->C, H heads of width C/H.
    Attention scores [B,H,T,P+T] softmax over P+T. Prefixes are always available;
    padded audio keys are excluded. Figure 2's norm/residual paths are realized
    as post-attention and post-adapter LayerNorm, per snippet, never over T/B.
    Final refinement maps C->out_dim after the modulated visual residual.
    """

    def __init__(self, out_dim, width=512, heads=8, prefix_size=64,
                 bottleneck_size=256, dropout=0.1):
        super().__init__()
        if min(out_dim, width, heads, prefix_size, bottleneck_size) <= 0:
            raise ValueError('CFA dimensions must be positive')
        if width % heads:
            raise ValueError('cfa_dim must be divisible by cfa_heads')
        self.heads = heads
        self.head_dim = width // heads
        self.prefix_size = prefix_size
        self.prefix_key = nn.Parameter(torch.zeros(1, 128, prefix_size))
        self.prefix_value = nn.Parameter(torch.zeros(1, 128, prefix_size))
        self.query = nn.Linear(1024, width)
        # No biases: zero-initialized prefixes also project to zero initially.
        self.key = nn.Linear(128, width, bias=False)
        self.value = nn.Linear(128, width, bias=False)
        self.attention_output = nn.Linear(width, width)
        self.norm_attention = nn.LayerNorm(width)
        self.adapter_input = nn.Linear(width, width)
        self.adapter = nn.Sequential(nn.Linear(width, bottleneck_size), nn.GELU(),
                                     nn.Dropout(dropout),
                                     nn.Linear(bottleneck_size, width))
        self.norm_adapter = nn.LayerNorm(width)
        self.modulation = nn.Linear(128, width)
        self.refine = nn.Linear(width, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, visual, audio, valid):
        batch, time, _ = visual.shape
        visual = visual.masked_fill(~valid[..., None], 0.)
        audio = audio.masked_fill(~valid[..., None], 0.)
        residual = self.query(visual)
        pk = self.prefix_key.transpose(1, 2).expand(batch, -1, -1)
        pv = self.prefix_value.transpose(1, 2).expand(batch, -1, -1)
        keys = self.key(torch.cat((pk, audio), dim=1))
        values = self.value(torch.cat((pv, audio), dim=1))
        q = residual.reshape(batch, time, self.heads, self.head_dim).transpose(1, 2)
        k = keys.reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        v = values.reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        key_valid = torch.cat((valid.new_ones(batch, self.prefix_size), valid), 1)
        weights = masked_softmax(q @ k.transpose(-1, -2) / math.sqrt(self.head_dim),
                                 key_valid[:, None, None, :])
        attended = (self.dropout(weights) @ v).transpose(1, 2).reshape(batch, time, -1)
        attended = self.norm_attention(residual + self.dropout(
            self.attention_output(attended)))
        adapted = self.norm_adapter(attended + self.dropout(
            self.adapter(self.adapter_input(attended))))
        fused = self.refine(residual + adapted * torch.sigmoid(self.modulation(audio)))
        return fused.masked_fill(~valid[..., None], 0.)


class LorentzLinear(nn.Module):
    """Chen et al. Equation 1, without the canceling v^T x quotient.

    Spatial output W x; time sqrt(1+||W x||^2). W uses all input coordinates,
    allowing boosts as well as rotations. This is not a tangent-space map.
    in_dim/out_dim count spatial coordinates. Standard Linear initialization is
    used only for unconstrained W; there is no blanket model initializer.
    """

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim + 1))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x):
        return lift_spatial(F.linear(x, self.weight.to(dtype=x.dtype)))


def lorentz_adjacency(x, valid):
    """Equation 5 exactly: softmax_j(exp(-d_L(x_i,x_j))), not softmax(-d)."""
    distance = pairwise_lorentz_distance(x, x)
    pair_valid = valid[:, :, None] & valid[:, None, :]
    return masked_softmax(torch.exp(-distance), pair_valid)


class LorentzGraphBranch(nn.Module):
    """Independent f_HL, neighboring-node aggregation and Equations 7-10.

    Equation 6 is interpreted as sum_j A_ij f_HL(x_j), with k in the norm's
    corresponding sum. Repeated i in the paper appears to be an indexing error.
    Exact spatial normalization realizes Equation 9's epsilon -> 0 limit;
    an exactly zero direction uses a fixed unit axis instead of producing an
    off-manifold vector. Padded outputs are the origin, not ambient zeros.
    """

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.transform = LorentzLinear(in_dim, out_dim)
        self.gamma = nn.Parameter(torch.zeros(()))
        axis = torch.zeros(out_dim)
        axis[0] = 1.
        self.register_buffer('zero_direction', axis)

    def aggregate(self, x, adjacency):
        return lorentz_normalize(adjacency @ self.transform(x))

    def forward(self, x, adjacency, valid):
        z = self.aggregate(x, adjacency)
        tau = torch.sigmoid(z[..., :1]) * torch.exp(self.gamma.to(z.dtype)) + 1.1
        spatial = z[..., 1:]
        norm = torch.linalg.vector_norm(spatial, dim=-1, keepdim=True)
        # Only the degenerate direction needs a guard; ordinary norms are exact.
        direction = spatial / norm.clamp_min(torch.finfo(z.dtype).tiny)
        direction = torch.where(norm > 0, direction, self.zero_direction.to(z.dtype))
        enhanced = torch.cat((tau, direction * torch.sqrt(tau.square() - 1.)), -1)
        origin = lift_spatial(torch.zeros_like(spatial))
        return torch.where(valid[..., None], enhanced, origin)


class HLGAttention(nn.Module):
    """Two branches, without assigning normal/abnormal labels to either one.

    Equation 11 and Figure 2 leave matrix orientations unspecified. Assumption:
    build Branch A's snippet affinity E=A_s A_s^T/sqrt(d), [B,T,T], then apply
    its LeakyReLU and softmax over valid neighbors j. Its attention matrix
    multiplies enhanced Branch B [B,T,d+1]; ReLU preserves snippet count.
    This extra spatial Gram construction makes the illustrated attention product
    dimensionally coherent for arbitrary T; it is not verified author code.
    The reported unusual negative_slope=-2 is retained.

    Neither coordinatewise activation nor the final product guarantees Lorentz
    membership. Retain the ReLU output's spatial coordinates and reconstruct
    its positive time coordinate before classification. This projection is an
    additional mathematical-validity operation.
    """

    def __init__(self, in_dim, out_dim, negative_slope=-2.):
        super().__init__()
        self.branch_a = LorentzGraphBranch(in_dim, out_dim)
        self.branch_b = LorentzGraphBranch(in_dim, out_dim)
        self.negative_slope = negative_slope
        self.scale = math.sqrt(out_dim)

    def forward(self, x, valid):
        adjacency = lorentz_adjacency(x, valid)
        a = self.branch_a(x, adjacency, valid)
        b = self.branch_b(x, adjacency, valid)
        affinity = a[..., 1:] @ a[..., 1:].transpose(-1, -2) / self.scale
        pair_valid = valid[:, :, None] & valid[:, None, :]
        attention = masked_softmax(F.leaky_relu(affinity, self.negative_slope), pair_valid)
        combined = F.relu(attention @ b)
        return lift_spatial(combined[..., 1:])


class HyperbolicClassifier(nn.Module):
    """HyperVD Equation 18, pre-sigmoid: epsilon*(1+<x,w>_L)+bias.

    HyperVD's released HypClassifier confirms epsilon=2 and a manifold-valued
    class weight. Here w=exp_0(u) with an unconstrained spatial parameter u,
    instead of a ManifoldParameter needing manifold-aware optimizer updates.
    There is one anomaly prototype and free bias, not two Euclidean classes.
    The tangent radius bound is the same documented numerical addition as for
    the input map. This parameterization changes optimization, not the scoring
    equation. No sigmoid is applied here.
    """

    def __init__(self, spatial_dim, epsilon=2., max_tangent_norm=5.):
        super().__init__()
        self.prototype = nn.Parameter(torch.empty(spatial_dim))
        nn.init.normal_(self.prototype, std=1. / math.sqrt(spatial_dim))
        self.bias = nn.Parameter(torch.zeros(1))
        self.epsilon = epsilon
        self.max_tangent_norm = max_tangent_norm

    def forward(self, x):
        tangent = bound_tangent(self.prototype.to(x.dtype), self.max_tangent_norm)
        weight = expmap0(tangent)
        return self.epsilon * (1. + lorentz_inner(x, weight, keepdim=True)) + self.bias.to(x.dtype)
