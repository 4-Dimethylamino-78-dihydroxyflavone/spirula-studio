// Spatial resampling on channel-last [H, W, C] maps.
//
// The bilinear kernel follows torch's `align_corners=False` mapping exactly --
// src = (dst + 0.5) * scale - 0.5, clamped, with the low index taken by floor
// and the high index clamped to H-1. Mask upsampling runs through it on every
// frame of a video, and an off-by-half here shifts every boundary by a pixel.
//
// `align_corners=True` is the OTHER mapping -- src = dst * (Hi-1)/(Ho-1) -- and
// is not interchangeable with it: ALIKED's encoder upsamples every block that
// way, and its keypoints are normalized on the same convention, so mixing the
// two moves features by up to half a pixel at every pyramid level. It is a
// specialization constant so each caller states which it means and neither
// pays a branch.

#include "_common.slang"

// Spec ids 0..2.
[SpecializationConstant] const int kInputF16     = 0;
[SpecializationConstant] const int kAct          = 0;
[SpecializationConstant] const int kAlignCorners = 0;

static const int WG = 256;

struct CorrelationParams {
    float* out;
    uint* a;
    uint* b;
    uint* warp;
    uint h, w, c, radius, start, count, groups_per_row;
    float inv_sqrt_channels;
};

[shader("compute")]
[numthreads(WG, 1, 1)]
void local_correlation(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
                       uniform CorrelationParams p) {
    uint local = fold_index(gid, tid, p.groups_per_row, uint(WG));
    if (local >= p.count) return;
    uint i = p.start + local;
    uint window = 2 * p.radius + 1;
    uint taps = window * window;
    uint pixel = i / taps, tap = i % taps;
    float gx = load_at(p.warp, pixel * 2, false);
    float gy = load_at(p.warp, pixel * 2 + 1, false);
    float sum = 0;
    if (isfinite(gx) && isfinite(gy)) {
        // Add the window in normalized coordinates before pixel conversion.
        precise float nx = gx + 2.0f * float(int(tap % window) - int(p.radius)) / float(p.w);
        precise float ny = gy + 2.0f * float(int(tap / window) - int(p.radius)) / float(p.h);
        precise float sx = ((nx + 1) * float(p.w) - 1) * 0.5f;
        precise float sy = ((ny + 1) * float(p.h) - 1) * 0.5f;
        for (uint ch = 0; ch < p.c; ++ch) {
            float a = load_at(p.a, pixel * p.c + ch, kInputF16 != 0) * p.inv_sqrt_channels;
            float b = sample_bilinear_zero(p.b, kInputF16 != 0, int(p.h), int(p.w),
                                          int(p.c), int(ch), sy, sx);
            sum += a * b;
        }
    }
    store_at(p.out, i, sum);
}

struct ResizeParams {
    float* out;
    uint*  x;
    uint   Ho;
    uint   Wo;
    uint   Hi;
    uint   Wi;
    uint   C;
    uint   groups_per_row;
};

struct ScaledResizeParams {
    float* out;
    uint*  x;
    uint   Ho;
    uint   Wo;
    uint   Hi;
    uint   Wi;
    uint   C;
    uint   groups_per_row;
    float  inv_scale_y;
    float  inv_scale_x;
};

// Source coordinate for output index `o` along one axis.
float src_coord(uint o, uint n_out, uint n_in) {
    if (kAlignCorners != 0) {
        // A single output sample maps to 0, matching torch (which divides by
        // max(n_out - 1, 1) and would otherwise produce a NaN).
        if (n_out <= 1u) return 0.0f;
        return float(o) * (float(n_in) - 1.0f) / (float(n_out) - 1.0f);
    }
    return max((float(o) + 0.5f) * (float(n_in) / float(n_out)) - 0.5f, 0.0f);
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void resize_bilinear(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
                     uniform ResizeParams p) {
    uint i = fold_index(gid, tid, p.groups_per_row, uint(WG));
    if (i >= p.Ho * p.Wo * p.C) return;
    uint c = i % p.C;
    uint rest = i / p.C;
    uint xo = rest % p.Wo;
    uint yo = rest / p.Wo;

    float sy = src_coord(yo, p.Ho, p.Hi);
    float sx = src_coord(xo, p.Wo, p.Wi);
    store_at(p.out, i, sample_bilinear(p.x, kInputF16 != 0, int(p.Hi), int(p.Wi),
                                      int(p.C), int(c), sy, sx));
}

// torch's bicubic, a = -0.75. Two rules bilinear does not share: the source
// coordinate is not clamped to zero, and an out-of-range tap keeps its weight
// and reads the edge pixel (ONNX exclude_outside=0), or the border shifts.
float cubic_weight(float t, float a) {
    t = abs(t);
    if (t <= 1.0f) return ((a + 2.0f) * t - (a + 3.0f)) * t * t + 1.0f;
    if (t < 2.0f) return ((a * t - 5.0f * a) * t + 8.0f * a) * t - 4.0f * a;
    return 0.0f;
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void resize_bicubic(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
                    uniform ResizeParams p) {
    uint i = fold_index(gid, tid, p.groups_per_row, uint(WG));
    if (i >= p.Ho * p.Wo * p.C) return;
    uint c = i % p.C;
    uint rest = i / p.C;
    uint xo = rest % p.Wo;
    uint yo = rest / p.Wo;

    const float a = -0.75f;
    float sy = (float(yo) + 0.5f) * (float(p.Hi) / float(p.Ho)) - 0.5f;
    float sx = (float(xo) + 0.5f) * (float(p.Wi) / float(p.Wo)) - 0.5f;
    int y0 = int(floor(sy)), x0 = int(floor(sx));

    float wy[4], wx[4];
    for (int k = 0; k < 4; ++k) {
        wy[k] = cubic_weight(sy - float(y0 - 1 + k), a);
        wx[k] = cubic_weight(sx - float(x0 - 1 + k), a);
    }

    float acc = 0.0f;
    for (int ky = 0; ky < 4; ++ky) {
        int yy = clamp(y0 - 1 + ky, 0, int(p.Hi) - 1);
        for (int kx = 0; kx < 4; ++kx) {
            int xx = clamp(x0 - 1 + kx, 0, int(p.Wi) - 1);
            acc += wy[ky] * wx[kx] *
                   load_at(p.x, (uint(yy) * p.Wi + uint(xx)) * p.C + c, kInputF16 != 0);
        }
    }
    store_at(p.out, i, acc);
}

// Nearest-neighbour resample at an arbitrary scale.
//
// `scale` is the factor the CALLER asked torch for, not `n_out / n_in`, and
// the two differ: F.interpolate(scale_factor=s, mode='nearest') sizes the
// output floor(n_in * s) and then maps src = floor(dst / s) with the original
// s. Metric3D's DPT read_0 upsamples by exactly 7/2, where reconstructing the
// scale from the sizes lands on a different source row every few outputs.
[shader("compute")]
[numthreads(WG, 1, 1)]
void resize_nearest(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
                    uniform ScaledResizeParams p) {
    uint i = fold_index(gid, tid, p.groups_per_row, uint(WG));
    if (i >= p.Ho * p.Wo * p.C) return;
    uint c = i % p.C;
    uint rest = i / p.C;
    uint xo = rest % p.Wo;
    uint yo = rest / p.Wo;
    uint ys = min(uint(floor(float(yo) * p.inv_scale_y)), p.Hi - 1u);
    uint xs = min(uint(floor(float(xo) * p.inv_scale_x)), p.Wi - 1u);
    store_at(p.out, i, load_at(p.x, (ys * p.Wi + xs) * p.C + c, kInputF16 != 0));
}

// Nearest-neighbour 2x upsample -- what the seg head's PixelDecoder uses
// between FPN levels (F.interpolate(mode="nearest")).
[shader("compute")]
[numthreads(WG, 1, 1)]
void upsample_nearest2x(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
                        uniform ResizeParams p) {
    uint i = fold_index(gid, tid, p.groups_per_row, uint(WG));
    if (i >= p.Ho * p.Wo * p.C) return;
    uint c = i % p.C;
    uint rest = i / p.C;
    uint xo = rest % p.Wo;
    uint yo = rest / p.Wo;
    uint ys = min(yo >> 1, p.Hi - 1u);
    uint xs = min(xo >> 1, p.Wi - 1u);
    store_at(p.out, i, load_at(p.x, (ys * p.Wi + xs) * p.C + c, kInputF16 != 0));
}

// 2x2 max pool, stride 2 -- the neck's 0.5x scale.
[shader("compute")]
[numthreads(WG, 1, 1)]
void maxpool2x2(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
                uniform ResizeParams p) {
    uint i = fold_index(gid, tid, p.groups_per_row, uint(WG));
    if (i >= p.Ho * p.Wo * p.C) return;
    uint c = i % p.C;
    uint rest = i / p.C;
    uint xo = rest % p.Wo;
    uint yo = rest / p.Wo;
    float best = -3.402823466e+38f;
    for (uint dy = 0; dy < 2u; ++dy) {
        uint y = yo * 2u + dy;
        if (y >= p.Hi) continue;
        for (uint dx = 0; dx < 2u; ++dx) {
            uint x = xo * 2u + dx;
            if (x >= p.Wi) continue;
            best = max(best, load_at(p.x, (y * p.Wi + x) * p.C + c, kInputF16 != 0));
        }
    }
    store_at(p.out, i, best);
}

// nn.AvgPool2d(kernel, stride, padding). ALIKED's encoder feeds blocks 3 and 4
// from 2x and 4x pooled copies of the input; Metric3D's GRU cascade pools with
// padding=1 between resolutions.
//
// The divisor is always kh*kw, never the number of taps actually inside the
// image -- that is torch's `count_include_pad=True` default, and it is what
// makes an edge window darker than an interior one. ceil_mode=False sizes the
// output so no window starts past the padded edge.
struct PoolParams {
    float* out;
    uint*  x;
    uint   Ho;
    uint   Wo;
    uint   Hi;
    uint   Wi;
    uint   C;
    uint   kh;
    uint   kw;
    uint   stride_y;
    uint   stride_x;
    uint   pad_y;
    uint   pad_x;
    uint   groups_per_row;
};

[shader("compute")]
[numthreads(WG, 1, 1)]
void avgpool(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
             uniform PoolParams p) {
    uint i = fold_index(gid, tid, p.groups_per_row, uint(WG));
    if (i >= p.Ho * p.Wo * p.C) return;
    uint c = i % p.C;
    uint rest = i / p.C;
    uint xo = rest % p.Wo;
    uint yo = rest / p.Wo;

    float sum = 0.0f;
    for (uint ky = 0; ky < p.kh; ++ky) {
        int y = int(yo * p.stride_y + ky) - int(p.pad_y);
        if (y < 0 || y >= int(p.Hi)) continue;
        for (uint kx = 0; kx < p.kw; ++kx) {
            int x = int(xo * p.stride_x + kx) - int(p.pad_x);
            if (x < 0 || x >= int(p.Wi)) continue;
            sum += load_at(p.x, (uint(y) * p.Wi + uint(x)) * p.C + c, kInputF16 != 0);
        }
    }
    store_at(p.out, i, sum / float(p.kh * p.kw));
}

// nn.MaxPool2d(kernel, stride, padding): a tap past the edge is skipped, which
// is what -inf padding comes to.
[shader("compute")]
[numthreads(WG, 1, 1)]
void maxpool(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
             uniform PoolParams p) {
    uint i = fold_index(gid, tid, p.groups_per_row, uint(WG));
    if (i >= p.Ho * p.Wo * p.C) return;
    uint c = i % p.C;
    uint rest = i / p.C;
    uint xo = rest % p.Wo;
    uint yo = rest / p.Wo;

    float best = -3.402823466e+38f;
    for (uint ky = 0; ky < p.kh; ++ky) {
        int y = int(yo * p.stride_y + ky) - int(p.pad_y);
        if (y < 0 || y >= int(p.Hi)) continue;
        for (uint kx = 0; kx < p.kw; ++kx) {
            int x = int(xo * p.stride_x + kx) - int(p.pad_x);
            if (x < 0 || x >= int(p.Wi)) continue;
            best = max(best, load_at(p.x, (uint(y) * p.Wi + uint(x)) * p.C + c,
                                     kInputF16 != 0));
        }
    }
    store_at(p.out, i, best);
}

// ---------------------------------------------------------------------------
// Mask export: resize + threshold + pack to bytes, in one pass
// ---------------------------------------------------------------------------

struct MaskExportParams {
    uint*  out;    // ceil(Ho*Wo/4) u32 words, 4 mask bytes each
    uint*  x;      // [Hi, Wi] single-channel logits
    uint   Ho;
    uint   Wo;
    uint   Hi;
    uint   Wi;
    float  threshold;
    uint   groups_per_row;
};

// A tracked video frame can carry 200 instance masks at 1920x1080; pulling
// those back as floats would be 1.6 GB. Thresholding on device and returning
// packed bytes (0 / 255) makes it 400 MB of u8, and the host never sees a
// float mask. Four consecutive x per thread so the store is a whole word --
// byte stores would need the 8-bit-storage feature, which is off-baseline.
[shader("compute")]
[numthreads(WG, 1, 1)]
void resize_binarize(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
                     uniform MaskExportParams p) {
    uint w = fold_index(gid, tid, p.groups_per_row, uint(WG));
    uint total = p.Ho * p.Wo;
    uint n_words = (total + 3u) / 4u;
    if (w >= n_words) return;

    uint packed = 0u;
    for (uint b = 0; b < 4u; ++b) {
        uint idx = w * 4u + b;
        if (idx >= total) break;
        uint xo = idx % p.Wo;
        uint yo = idx / p.Wo;
        float sy = max((float(yo) + 0.5f) * (float(p.Hi) / float(p.Ho)) - 0.5f, 0.0f);
        float sx = max((float(xo) + 0.5f) * (float(p.Wi) / float(p.Wo)) - 0.5f, 0.0f);
        float v = sample_bilinear(p.x, kInputF16 != 0, int(p.Hi), int(p.Wi), 1, 0, sy, sx);
        if (v > p.threshold) packed |= 255u << (b * 8u);
    }
    store_u32_at(p.out, w, packed);
}

// ---------------------------------------------------------------------------
// Guided mask export: resize_binarize, each pixel also judged by its colour
// ---------------------------------------------------------------------------

// nn::kGuideChannels: per class (the named one, then the rest) mean, inverse
// covariance upper triangle and log normaliser; then a luminance threshold.
static const int GUIDE_CH = 21;

struct GuidedMaskParams {
    uint*  out;      // as MaskExportParams
    uint*  x;        // [Hi, Wi] class probability
    uint*  models;   // [Hi, Wi, GUIDE_CH] f32
    uint*  rgb;      // [img_h, img_w, 3] u8, four to a word
    uint   Ho;
    uint   Wo;
    uint   Hi;
    uint   Wi;
    uint   img_h;
    uint   img_w;
    float  threshold;
    float  floor_p;
    float  log_eps;
    uint   groups_per_row;
};

float load_byte(uint* base, uint i) {
    return float((load_u32_at(base, i >> 2u) >> ((i & 3u) * 8u)) & 255u);
}

// Squared Mahalanobis distance of `x` from the model at m[o].
float guide_quad(float m[GUIDE_CH], int o, float3 x) {
    float3 d = x - float3(m[o], m[o + 1], m[o + 2]);
    return d.x * (m[o + 3] * d.x + 2.0f * (m[o + 4] * d.y + m[o + 5] * d.z)) +
           d.y * (m[o + 6] * d.y + 2.0f * m[o + 7] * d.z) + d.z * m[o + 8] * d.z;
}

// log(N(x) * e^c + e^log_eps): a Gaussian plus a uniform floor, so a colour
// far from both models leaves the probability to decide.
float guide_log_density(float m[GUIDE_CH], int o, float3 x, float log_eps) {
    float a = m[o + 9] - 0.5f * guide_quad(m, o, x);
    float hi = max(a, log_eps);
    return hi + log(exp(a - hi) + exp(log_eps - hi));
}

// guide_models: moments per cell, their frame total, then each cell's window
// pooled into a Gaussian -- once for the class, once for the rest.
struct GuideStatsParams {
    float* moments;  // [h, w, 10]: 1, rgb, the upper triangle of rgb rgb^T
    uint*  x;        // [h, w] class probability
    uint*  canvas;   // [H, W, 3] f32, H / h pixels a cell
    float* models;   // [h, w, GUIDE_CH]
    float* total;    // [10]
    uint   h;
    uint   w;
    uint   H;
    uint   W;
    uint   fit_h;
    uint   fit_w;
    float  hi;
    float  lo;
    float  tau;
    uint   r_near;
    uint   r_wide;
    float  prior;
    float  min_var;
    float  log_keep;
    float  darker;
    uint   rest;
    uint   groups_per_row;
};

[shader("compute")]
[numthreads(WG, 1, 1)]
void guide_moments(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
                   uniform GuideStatsParams p) {
    uint cell = fold_index(gid, tid, p.groups_per_row, uint(WG));
    if (cell >= p.h * p.w) return;
    uint s = p.H / p.h;
    uint y0 = (cell / p.w) * s, x0 = (cell % p.w) * s;
    float g[GUIDE_CH];
    for (int k = 0; k < GUIDE_CH; ++k)
        g[k] = (p.rest != 0u && k < 10) ? load_f_at(p.models, cell * uint(GUIDE_CH) + uint(k))
                                        : 0.0f;
    float m[10];
    for (int k = 0; k < 10; ++k) m[k] = 0.0f;
    // Every other row and column: a quarter of the reads, the same moments.
    for (uint y = y0; y < min(y0 + s, p.fit_h); y += 2u)
        for (uint x = x0; x < min(x0 + s, p.fit_w); x += 2u) {
            float sy = max((float(y) + 0.5f) * (float(p.h) / float(p.H)) - 0.5f, 0.0f);
            float sx = max((float(x) + 0.5f) * (float(p.w) / float(p.W)) - 0.5f, 0.0f);
            float v = sample_bilinear(p.x, kInputF16 != 0, int(p.h), int(p.w), 1, 0, sy, sx);
            uint o = (y * p.W + x) * 3u;
            float3 c = float3(load_at(p.canvas, o, false), load_at(p.canvas, o + 1u, false),
                              load_at(p.canvas, o + 2u, false));
            // A rest sample that already looks like the class is the network's
            // mistake (sky it called vegetation) and would teach the rest sky.
            bool take = p.rest == 0u ? v > p.hi : (v < p.lo && guide_quad(g, 0, c) > p.tau);
            if (!take) continue;
            m[0] += 1.0f;
            m[1] += c.x;
            m[2] += c.y;
            m[3] += c.z;
            m[4] += c.x * c.x;
            m[5] += c.x * c.y;
            m[6] += c.x * c.z;
            m[7] += c.y * c.y;
            m[8] += c.y * c.z;
            m[9] += c.z * c.z;
        }
    for (int k = 0; k < 10; ++k) store_at(p.moments, cell * 10u + uint(k), m[k]);
}

groupshared float guide_acc[WG * 10];

// One workgroup.
[shader("compute")]
[numthreads(WG, 1, 1)]
void guide_total(uint3 tid : SV_GroupThreadID, uniform GuideStatsParams p) {
    float m[10];
    for (int k = 0; k < 10; ++k) m[k] = 0.0f;
    for (uint c = tid.x; c < p.h * p.w; c += uint(WG))
        for (int k = 0; k < 10; ++k) m[k] += load_f_at(p.moments, c * 10u + uint(k));
    for (int k = 0; k < 10; ++k) guide_acc[tid.x * 10u + uint(k)] = m[k];
    GroupMemoryBarrierWithGroupSync();
    for (uint span = uint(WG) / 2u; span > 0u; span >>= 1u) {
        if (tid.x < span)
            for (int k = 0; k < 10; ++k)
                guide_acc[tid.x * 10u + uint(k)] += guide_acc[(tid.x + span) * 10u + uint(k)];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid.x < 10u) store_at(p.total, tid.x, guide_acc[tid.x]);
}

void guide_window(GuideStatsParams p, int cy, int cx, int r, out float s[10]) {
    for (int k = 0; k < 10; ++k) s[k] = 0.0f;
    for (int y = max(cy - r, 0); y <= min(cy + r, int(p.h) - 1); ++y)
        for (int x = max(cx - r, 0); x <= min(cx + r, int(p.w) - 1); ++x)
            for (int k = 0; k < 10; ++k)
                s[k] += load_f_at(p.moments, uint(y * int(p.w) + x) * 10u + uint(k));
}

// Each cell's own window shrunk toward a wider one and that toward the frame,
// so local samples win wherever there are some.
[shader("compute")]
[numthreads(WG, 1, 1)]
void guide_pool(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
                uniform GuideStatsParams p) {
    uint cell = fold_index(gid, tid, p.groups_per_row, uint(WG));
    if (cell >= p.h * p.w) return;
    uint base = cell * uint(GUIDE_CH) + (p.rest != 0u ? 10u : 0u);
    float t[10];
    for (int k = 0; k < 10; ++k) t[k] = load_f_at(p.total, uint(k));
    if (t[0] <= 0.0f) {
        // No samples in the frame: the uniform floor alone, and a threshold no
        // pixel is under, which leaves guided_binarize the plain threshold.
        for (uint k = 0u; k < 9u; ++k) store_at(p.models, base + k, 0.0f);
        store_at(p.models, base + 9u, -1e30f);
        if (p.rest == 0u) store_at(p.models, cell * uint(GUIDE_CH) + 20u, -1.0f);
        return;
    }
    int cy = int(cell / p.w), cx = int(cell % p.w);
    float wide[10], loc[10];
    guide_window(p, cy, cx, int(p.r_wide), wide);
    guide_window(p, cy, cx, int(p.r_near), loc);
    for (int k = 0; k < 10; ++k) wide[k] += t[k] * (p.prior / t[0]);
    float scale = p.prior / wide[0];
    for (int k = 0; k < 10; ++k) loc[k] += wide[k] * scale;

    float n = loc[0];
    float3 mu = float3(loc[1], loc[2], loc[3]) / n;
    float a = loc[4] / n - mu.x * mu.x + p.min_var, b = loc[5] / n - mu.x * mu.y;
    float c = loc[6] / n - mu.x * mu.z, d = loc[7] / n - mu.y * mu.y + p.min_var;
    float e = loc[8] / n - mu.y * mu.z, f = loc[9] / n - mu.z * mu.z + p.min_var;
    float det = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d);
    store_at(p.models, base + 0u, mu.x);
    store_at(p.models, base + 1u, mu.y);
    store_at(p.models, base + 2u, mu.z);
    store_at(p.models, base + 3u, (d * f - e * e) / det);
    store_at(p.models, base + 4u, (c * e - b * f) / det);
    store_at(p.models, base + 5u, (b * e - c * d) / det);
    store_at(p.models, base + 6u, (a * f - c * c) / det);
    store_at(p.models, base + 7u, (b * c - a * e) / det);
    store_at(p.models, base + 8u, (a * d - b * b) / det);
    store_at(p.models, base + 9u, p.log_keep - 0.5f * log(det) - 1.5f * log(2.0f * NN_PI));
    if (p.rest == 0u) {
        float3 l = float3(0.299f, 0.587f, 0.114f);
        float var = l.x * l.x * a + l.y * l.y * d + l.z * l.z * f +
                    2.0f * (l.x * l.y * b + l.x * l.z * c + l.y * l.z * e);
        store_at(p.models, cell * uint(GUIDE_CH) + 20u, dot(l, mu) - p.darker * sqrt(var));
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void guided_binarize(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
                     uniform GuidedMaskParams p) {
    uint w = fold_index(gid, tid, p.groups_per_row, uint(WG));
    uint total = p.Ho * p.Wo;
    uint n_words = (total + 3u) / 4u;
    if (w >= n_words) return;

    float t_logit = log(p.threshold / (1.0f - p.threshold));
    uint packed = 0u;
    for (uint b = 0; b < 4u; ++b) {
        uint idx = w * 4u + b;
        if (idx >= total) break;
        uint xo = idx % p.Wo;
        uint yo = idx / p.Wo;
        if (xo >= p.img_w || yo >= p.img_h) continue;
        float sy = max((float(yo) + 0.5f) * (float(p.Hi) / float(p.Ho)) - 0.5f, 0.0f);
        float sx = max((float(xo) + 0.5f) * (float(p.Wi) / float(p.Wo)) - 0.5f, 0.0f);
        float v = sample_bilinear(p.x, kInputF16 != 0, int(p.Hi), int(p.Wi), 1, 0, sy, sx);
        if (v < p.floor_p) continue;
        float m[GUIDE_CH];
        for (int c = 0; c < GUIDE_CH; ++c)
            m[c] = sample_bilinear(p.models, false, int(p.Hi), int(p.Wi), GUIDE_CH, c, sy, sx);
        uint px = (yo * p.img_w + xo) * 3u;
        float3 rgb = float3(load_byte(p.rgb, px), load_byte(p.rgb, px + 1u),
                            load_byte(p.rgb, px + 2u)) * (1.0f / 255.0f);
        float llr = guide_log_density(m, 0, rgb, p.log_eps) -
                    guide_log_density(m, 10, rgb, p.log_eps);
        float pc = clamp(v, 1e-6f, 1.0f - 1e-6f);
        // Only a pixel clearly darker than the class model leaves it: a cloud
        // or a paler patch of sky the rest's model happens to claim stays.
        bool keep = v > p.threshold && dot(rgb, float3(0.299f, 0.587f, 0.114f)) >= m[20];
        if (log(pc / (1.0f - pc)) + llr > t_logit || keep) packed |= 255u << (b * 8u);
    }
    store_u32_at(p.out, w, packed);
}
