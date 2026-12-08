"""The look: stars and nebula graded separately, then recombined.

Every radius-like parameter is in OUTPUT pixels, so a preset looks the same
whether a job is rendered at 1x or supersampled 2x.
"""
import numpy as np
import cv2

from .color import lin_to_oklab, oklab_to_lin, gamut_map, smoothstep, compress_chroma
from .denoise import denoise_lab
from .filters import blur, disk
from .stars import separate

DEFAULTS = dict(
    # star separation (output px)
    star_radius=1.5,        # opening radius: features smaller than this are stars
    star_threshold=4.0,     # detection threshold, in noise sigmas
    star_core=0.88,         # OKLab L of saturated bright-star cores
    star_grow=0.75,         # mask growth around every star
    star_grow_bright=3.0,   # extra growth around bright cores (halos)
    star_dense_lo=0.40,     # star-mask density where the starless layer starts to be smoothed ...
    star_dense_hi=0.70,     # ... and where it is fully smoothed (dense fields only)
    star_dense_smooth=4.0,  # smoothing sigma for dense fields (output px; 0 = off)
    # star finishing
    star_gain=0.85,         # brightness of the star layer
    star_shrink=0.35,       # 0..1 morphological star reduction
    star_saturation=1.35,   # chroma multiplier for stars (jewel colours)
    # noise reduction (0..1)
    denoise_luma=0.7,
    denoise_chroma=1.0,
    # tone: per-crop auto levels on the starless nebula
    black_percentile=0.3,   # this percentile of the nebula ...
    black_level=0.13,       # ... lands on this OKLab L (deep, not crushed)
    white_percentile=99.9,
    white_level=0.93,
    min_range=0.0,          # min OKLab L span stretched to black..white (limits gain on flat crops)
    gamma=1.0,
    contrast=0.35,          # S-curve strength
    pivot=0.45,
    # local contrast: [fine_sigma, coarse_sigma, amount] band-pass layers
    structure=[[0.0, 1.5, 0.15], [1.5, 6.0, 0.35], [6.0, 24.0, 0.30], [24.0, 96.0, 0.20]],
    # colour (OKLCh)
    vibrance=0.35,
    saturation=1.0,
    gamut_fill=0.90,        # soft chroma ceiling as a fraction of the sRGB boundary (1 = off)
    gamut_knee=0.70,        # roll-off starts at knee * fill
    shadow_saturation=0.75, # chroma kept in the deepest shadows (clean blacks)
    hue_bands=[],           # [center_deg, width_deg, hue_shift_deg, sat_mult, light_mult]
    shadow_tint=[0.0, 0.0],
    shadow_pow=3.0,
    highlight_tint=[0.0, 0.0],
    highlight_pow=3.0,
    # bloom on bright nebulosity
    glow=0.06,
    glow_radius=40.0,
    glow_threshold=0.55,
    # finishing
    vignette=0.0,
    vignette_roundness=0.6,
    top_fade=0.0,
    top_fade_h=0.2,
    bottom_fade=0.0,
    bottom_fade_h=0.12,
    sharpen=0.30,
    sharpen_radius=0.6,
)


def _tone(L, P):
    lo_l, hi_l = P['black_level'], P['white_level']
    t = L  # already normalised: 0 = black point, 1 = white point
    tc = np.clip(t, 0.0, 1.0)
    if P['gamma'] != 1.0:
        tc = tc ** P['gamma']
    k = P['contrast']
    if k > 0:
        pv = P['pivot']
        f = lambda x: 1.0 / (1.0 + np.exp(-k * 10.0 * (x - pv)))
        f0, f1 = f(0.0), f(1.0)
        tc = (f(tc) - f0) / (f1 - f0)
    out = lo_l + (hi_l - lo_l) * tc
    # below the black point: steep linear toe to true black
    out = np.where(t < 0, np.maximum(lo_l + t * lo_l * 4.0, 0.0), out)
    # above the white point: filmic shoulder toward 1.0
    head = 1.0 - hi_l
    over = np.maximum(t - 1.0, 0.0)
    out = out + np.where(t > 1, head * np.tanh(over * (hi_l - lo_l) / head * 1.5), 0.0)
    return out.astype(np.float32)


def _fades(shape, P):
    H, W = shape
    f = np.ones((H, W), np.float32)
    if P['vignette']:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        nx = (xx / (W - 1) - 0.5) * 2
        ny = (yy / (H - 1) - 0.5) * 2
        asp = (W / H) ** (1 - P['vignette_roundness'])
        r = np.sqrt((nx * asp) ** 2 + (ny / asp) ** 2)
        f *= 1 - P['vignette'] * smoothstep(0.35, 1.05, r / r.max())
    if P['top_fade'] or P['bottom_fade']:
        y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        f *= 1 - P['top_fade'] * (1 - smoothstep(0, P['top_fade_h'], y))
        f *= 1 - P['bottom_fade'] * smoothstep(1 - P['bottom_fade_h'], 1, y)
    return f


def process(lin, P, s, debug=None, info=None):
    """lin: float32 linear RGB at working resolution; s = work px per output px.

    debug: optional dict that receives the intermediate layers (starless, stars, mask).
    info:  optional dict that receives scalar stats (noise, star coverage, levels)."""
    info = {} if info is None else info
    P = {**DEFAULTS, **P}
    L0 = lin_to_oklab(lin)[..., 0]

    # 1. split stars from nebula
    starless, stars, mask, noise = separate(lin, L0, P, s)
    del L0
    if debug is not None:
        debug.update(starless=starless, stars=stars, mask=mask, noise=noise)

    # 2. nebula: denoise in OKLab
    lab = lin_to_oklab(starless)
    lab = denoise_lab(lab, mask, P['denoise_luma'], P['denoise_chroma'])
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    # 3. local contrast from band-pass layers of the starless lightness
    if P['structure']:
        blurred = {}

        def B(sig):
            if sig not in blurred:
                blurred[sig] = L if sig <= 0 else blur(L, sig * s)
            return blurred[sig]

        d = np.zeros_like(L)
        for lo, hi, amt in P['structure']:
            d += amt * (B(lo) - B(hi))
        Ls = L + 0.3 * np.tanh(d / 0.3)
    else:
        Ls = L

    # 4. per-crop auto levels -> tone curve; chroma follows lightness
    sel = mask < 0.05
    sample = Ls[sel][:: max(1, sel.sum() // 4_000_000)]
    lo = float(np.percentile(sample, P['black_percentile']))
    hi = float(np.percentile(sample, P['white_percentile']))
    lo = min(lo, hi - P['min_range'])     # flat, hazy crops: don't over-stretch
    info.update(noise=float(noise), stars=float((mask > 0.5).mean()), levels=(round(lo, 3), round(hi, 3)))
    Lt = _tone((Ls - lo) / max(hi - lo, 1e-3), P)
    ratio = np.clip(Lt / np.maximum(L, 1e-4), 0.0, 2.5)
    a = a * ratio
    b = b * ratio

    # 5. bloom: bright nebulosity glows (adds light, not colour)
    if P['glow'] > 0:
        Lt = Lt + P['glow'] * blur(np.maximum(Lt - P['glow_threshold'], 0.0), P['glow_radius'] * s)

    # 6. colour in OKLCh
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360
    Cn = C * P['saturation']
    if P['vibrance']:
        Cn = Cn * (1 + P['vibrance'] * (1 - smoothstep(0.0, 0.18, C)))
    Cn = Cn * (P['shadow_saturation'] + (1 - P['shadow_saturation'])
               * smoothstep(P['black_level'], P['black_level'] + 0.25, Lt))
    dh = np.zeros_like(h)
    for cen, wid, shift, smul, lmul in P['hue_bands']:
        dist = (h - cen + 180) % 360 - 180
        wgt = np.exp(-0.5 * (dist / wid) ** 2) * smoothstep(0.005, 0.035, C)
        dh += wgt * shift
        Cn = Cn * (1 + wgt * (smul - 1))
        Lt = Lt * (1 + wgt * (lmul - 1))
    hr = np.radians(h + dh)
    a = Cn * np.cos(hr)
    b = Cn * np.sin(hr)
    sw = np.clip(1 - Lt, 0, 1) ** P['shadow_pow']
    hw = np.clip(Lt, 0, 1) ** P['highlight_pow']
    a = a + sw * P['shadow_tint'][0] + hw * P['highlight_tint'][0]
    b = b + sw * P['shadow_tint'][1] + hw * P['highlight_tint'][1]
    Lt = np.clip(Lt, 0, 1.1)
    if P['gamut_fill'] < 1:
        a, b = compress_chroma(Lt, a, b, P['gamut_fill'], P['gamut_knee'])
    nebula = oklab_to_lin(np.stack([Lt, a, b], -1))
    del lab, L, a, b, C, h, Cn, dh, hr

    # 7. stars: reduce, shrink, enrich colour
    st = stars
    if P['star_shrink'] > 0:
        st = st * (1 - P['star_shrink']) + cv2.erode(st, disk(max(1, round(s / 2)))) * P['star_shrink']
    if P['star_saturation'] != 1.0:
        sl = lin_to_oklab(st)
        sl[..., 1:] *= P['star_saturation']
        st = np.clip(oklab_to_lin(sl), 0, None)
    st = st * P['star_gain']

    # 8. recombine (light adds), finish
    out = gamut_map(nebula + st)
    f = _fades(out.shape[:2], P)
    if not np.all(f == 1):
        out = out * (f ** 3)[..., None]
    return out.astype(np.float32)
