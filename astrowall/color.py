"""Colour science: sRGB transfer, OKLab, hue-safe gamut mapping.

All pipeline images are float32. "lin" means linear-light sRGB primaries,
"lab" means OKLab (L in 0..1, a/b roughly -0.4..0.4).
"""
import cv2
import numpy as np

# exact sRGB decode for every 8-bit code value (sources are 8-bit)
_codes = np.arange(256, dtype=np.float64) / 255.0
SRGB8_TO_LIN = np.where(_codes <= 0.04045, _codes / 12.92,
                        ((_codes + 0.055) / 1.055) ** 2.4).astype(np.float32)

M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
               [0.2119034982, 0.6806995451, 0.1073969566],
               [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
               [1.9779984951, -2.4285922050, 0.4505937099],
               [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)
M2_INV = np.array([[1.0, 0.3963377774, 0.2158037573],
                   [1.0, -0.1055613458, -0.0638541728],
                   [1.0, -0.0894841775, -1.2914855480]], np.float32)
M1_INV = np.array([[4.0767416621, -3.3077115913, 0.2309699292],
                   [-1.2684380046, 2.6097574011, -0.3413193965],
                   [-0.0041960863, -0.7034186147, 1.7076147010]], np.float32)
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def u8_to_lin(a):
    return SRGB8_TO_LIN[a]


def lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x,
                    1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def srgb_to_lin(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92,
                    np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def lin_to_oklab(rgb):
    lms = np.maximum(rgb @ M1.T, 0.0)
    return (np.cbrt(lms) @ M2.T).astype(np.float32)


def oklab_to_lin(lab):
    lms = lab @ M2_INV.T
    return ((lms * lms * lms) @ M1_INV.T).astype(np.float32)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gamut_map(rgb, knee=0.88):
    """Map linear RGB into [0,1] without hue shifts.

    Out-of-gamut saturated colours are desaturated toward their own luminance
    (keeps brightness and hue); overs get a smooth shoulder instead of a hard
    clip so bright cores roll off like film.
    """
    y = np.clip(rgb @ LUMA, 0.0, None)[..., None]
    mn = rgb.min(axis=-1, keepdims=True)
    t = np.where(mn < 0, y / np.maximum(y - mn, 1e-7), 1.0)
    rgb = y + (rgb - y) * np.clip(t, 0.0, 1.0)
    mx = rgb.max(axis=-1, keepdims=True)
    comp = knee + (1 - knee) * np.tanh((mx - knee) / (1 - knee))
    scale = np.where(mx > knee, comp / np.maximum(mx, 1e-7), 1.0)
    return np.clip(rgb * scale, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- gamut-relative chroma
_CMAX_LUT = None
_LUT_NL, _LUT_NH = 128, 360


def _cmax_lut():
    """Max in-gamut (sRGB) OKLCh chroma for a grid of lightness x hue, by bisection."""
    global _CMAX_LUT
    if _CMAX_LUT is None:
        L = np.linspace(0.0, 1.0, _LUT_NL)[:, None]
        h = np.radians(np.arange(_LUT_NH + 1) * 360.0 / _LUT_NH)[None, :]   # +1 col: hue wrap
        Lb = np.broadcast_to(L, (_LUT_NL, _LUT_NH + 1))
        lo = np.zeros(Lb.shape)
        hi = np.full(Lb.shape, 0.5)
        m1i, m2i = M1_INV.astype(np.float64), M2_INV.astype(np.float64)
        for _ in range(24):
            mid = (lo + hi) / 2
            lab = np.stack([Lb, mid * np.cos(h), mid * np.sin(h)], -1)
            rgb = ((lab @ m2i.T) ** 3) @ m1i.T
            ok = (rgb.min(-1) >= -1e-7) & (rgb.max(-1) <= 1 + 1e-7)
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        _CMAX_LUT = lo.astype(np.float32)
    return _CMAX_LUT


def max_chroma(L, h_deg):
    """Per-pixel sRGB gamut boundary chroma at OKLab lightness L and hue h (degrees)."""
    lut = _cmax_lut()
    mx = (np.mod(h_deg, 360.0) * (_LUT_NH / 360.0)).astype(np.float32)
    my = (np.clip(L, 0.0, 1.0) * (_LUT_NL - 1)).astype(np.float32)
    return cv2.remap(lut, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def compress_chroma(L, a, b, fill=0.9, knee=0.7):
    """Soft-limit chroma to `fill` of the gamut boundary for each pixel's hue and
    lightness. Colours below knee*fill are untouched; above, a tanh roll-off keeps
    texture in saturated regions instead of flattening it against the gamut wall."""
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a))
    lim = fill * max_chroma(L, h)
    k = knee * lim
    rng = np.maximum(lim - k, 1e-6)
    Cn = np.where(C > k, k + rng * np.tanh((C - k) / rng), C)
    s = Cn / np.maximum(C, 1e-9)
    return a * s, b * s
