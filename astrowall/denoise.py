"""Multiscale (starlet) noise reduction, luminance- and chroma-aware.

Noise is measured per wavelet scale on the darkest background (where signal
is weakest), then small coefficients are soft-thresholded. Shadows get more
reduction than bright nebula, chroma (a/b) much more than lightness: colour
blotches are what makes astro images look cheap, luminance grain much less.
"""
import numpy as np

from .filters import starlet

K_LUMA = (3.0, 2.0, 1.2, 0.6)
K_CHROMA = (4.0, 3.0, 2.0, 1.4, 0.8)


def _mad_sigma(w, sel):
    v = w[sel]
    if v.size < 1000:
        v = w.ravel()
    return float(np.median(np.abs(v - np.median(v)))) / 0.6745


def denoise_channel(x, sel, ks, amount, strength=None):
    if amount <= 0:
        return x
    layers, res = starlet(x, len(ks))
    out = res.copy()
    for w, k in zip(layers, ks):
        t = k * _mad_sigma(w, sel)
        if strength is not None:
            t = t * strength
        shrunk = np.sign(w) * np.maximum(np.abs(w) - t, 0.0)
        out += w + amount * (shrunk - w)
    return out.astype(np.float32)


def denoise_lab(lab, mask, luma, chroma):
    """lab: HxWx3 OKLab of the starless layer. mask: star mask (excluded from
    noise statistics)."""
    L = lab[..., 0]
    dark = L < np.percentile(L, 30)
    sel = dark & (mask < 0.05)
    # stronger in shadows (low SNR), gentler on bright, high-SNR nebula
    strength = 0.55 + 0.6 * np.clip((0.75 - L) / 0.6, 0.0, 1.0)
    out = np.empty_like(lab)
    out[..., 0] = denoise_channel(L, sel, K_LUMA, luma, strength)
    out[..., 1] = denoise_channel(lab[..., 1], sel, K_CHROMA, chroma)
    out[..., 2] = denoise_channel(lab[..., 2], sel, K_CHROMA, chroma)
    return out
