"""Star / nebula separation.

Stars are found as compact bright excesses over a morphological background,
removed by normalized-convolution infill (each hole is filled with the
weighted average of the surrounding nebula), and kept as a separate layer:
    image == starless + stars
so the nebula and the stars can be processed independently and recombined.
"""
import numpy as np
import cv2

from .filters import blur, disk


def star_mask(L, noise, radius, threshold, core_level, grow, grow_bright):
    """Soft 0..1 mask of stars on OKLab lightness L (all radii in work px).

    Three opening radii catch faint, medium and large stars; larger radii need
    a larger brightness excess so broad nebula ridges are not mistaken for
    stars. Bright saturated cores are grown in proportion to their size so the
    whole halo goes with the star.
    """
    m = np.zeros(L.shape, np.uint8)
    for mult, floor in ((1.0, 0.010), (2.2, 0.035), (4.5, 0.070)):
        bg = cv2.morphologyEx(L, cv2.MORPH_OPEN, disk(radius * mult))
        excess = L - bg
        m |= (excess > max(threshold * noise * mult, floor)).astype(np.uint8)
    m = cv2.dilate(m, disk(grow))
    # bright cores: grow by bucketed size (few components, cheap)
    bg = cv2.morphologyEx(L, cv2.MORPH_OPEN, disk(radius * 4.5))
    bright = ((L > core_level) & (L - bg > 0.05)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    if n > 1:
        r_eq = np.sqrt(stats[1:, cv2.CC_STAT_AREA] / np.pi)
        for lo, hi, g in ((0, 3, 1.0), (3, 8, 2.0), (8, 1e9, 3.5)):
            ids = np.nonzero((r_eq * 1.0 >= lo * radius / 1.5) & (r_eq < hi * radius / 1.5))[0] + 1
            if ids.size:
                sel = np.isin(lab, ids).astype(np.uint8)
                m = np.maximum(m, cv2.dilate(sel, disk(grow_bright * g)))
    m = m.astype(np.float32)
    return np.clip(blur(m, max(0.7, grow * 0.6)) * 1.6, 0.0, 1.0)


def fill(img, mask, sigmas):
    """Replace masked pixels with the weighted mean of unmasked neighbours,
    using the smallest radius that has enough support."""
    w = 1.0 - mask
    est = np.zeros_like(img)
    need = mask > 0.01
    for i, s in enumerate(sigmas):
        den = blur(w, s)
        num = blur(img * w[..., None], s)
        val = num / np.maximum(den, 1e-6)[..., None]
        ok = need & ((den > 0.25) | (i == len(sigmas) - 1))
        est[ok] = val[ok]
        need &= ~ok
        if not need.any():
            break
    m = mask[..., None]
    return img * (1.0 - m) + est * m


def separate(lin, L, P, s):
    """Returns (starless, stars, mask, noise). `s` = work px per output px."""
    fine = L - blur(L, 1.0)
    noise = float(np.median(np.abs(fine - np.median(fine)))) / 0.6745
    m = star_mask(L, noise,
                  radius=P['star_radius'] * s,
                  threshold=P['star_threshold'],
                  core_level=P['star_core'],
                  grow=max(1, P['star_grow'] * s),
                  grow_bright=max(2, P['star_grow_bright'] * s))
    starless = fill(lin, m, sigmas=[1.5 * s, 3 * s, 6 * s, 12 * s, 24 * s])
    # Dense star fields: when most pixels are masked, the few gaps between stars
    # are darker than the glow around them and the infill turns blotchy (local
    # contrast later amplifies that into dark speckles). Where the mask is dense,
    # relax the starless layer toward a smooth version; light it no longer holds
    # goes to the star layer, so nothing is lost where stars are sparse.
    if P['star_dense_smooth'] > 0:
        dens = blur(m, 10 * s)
        w = np.clip((dens - P['star_dense_lo']) / (P['star_dense_hi'] - P['star_dense_lo']), 0, 1)
        if w.max() > 0:
            w = (w * w * (3 - 2 * w))[..., None]
            smooth = blur(starless, P['star_dense_smooth'] * s)
            starless = starless + (smooth - starless) * w
    stars = np.clip(lin - starless, 0.0, None)
    return starless.astype(np.float32), stars.astype(np.float32), m, noise
