"""Crop geometry: center + scale + rotation -> resampled linear-light pixels.

A view is defined in master-pixel coordinates:
  center  (x, y)  where the view is centred
  scale   master pixels per OUTPUT pixel (1.0 = native detail, 2.0 = 2x
          supersampled, which also averages away noise)
  rotate  degrees the scene is turned counter-clockwise (negative = clockwise);
          multiples of 90 are exact, other angles are resampled with Lanczos.
"""
import math

import numpy as np
import cv2

from .color import SRGB8_TO_LIN


def _area_reduce(master, x0, y0, x1, y1, k):
    """Integer block-average in linear light, streamed in row bands."""
    w = (x1 - x0) // k * k
    h = (y1 - y0) // k * k
    out = np.empty((h // k, w // k, 3), np.float32)
    step = k * max(1, 768 // k)
    for y in range(0, h, step):
        blk = SRGB8_TO_LIN[np.asarray(master[y0 + y:y0 + min(y + step, h), x0:x0 + w])]
        n = blk.shape[0] // k
        out[y // k:y // k + n] = blk.reshape(n, k, w // k, k, 3).mean(axis=(1, 3))
    return out


def _region(master, x0, y0, x1, y1, scale):
    """Region resampled to exactly `scale` master px per returned px."""
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(master.shape[1], x1), min(master.shape[0], y1)
    k = int(scale) if scale >= 2 else 1
    if k > 1:
        img = _area_reduce(master, x0, y0, x1, y1, k)
    else:
        img = SRGB8_TO_LIN[np.asarray(master[y0:y1, x0:x1])]
    tw = max(1, round((x1 - x0) / scale))
    th = max(1, round((y1 - y0) / scale))
    if (img.shape[1], img.shape[0]) != (tw, th):
        interp = cv2.INTER_AREA if tw < img.shape[1] else cv2.INTER_LANCZOS4
        img = cv2.resize(img, (tw, th), interpolation=interp)
    return np.clip(img, 0, 1), (x0, y0)


def corners(center, scale, size, rotate):
    """Master-space corners of the view (for bounds checks)."""
    cx, cy = center
    w, h = size[0] * scale, size[1] * scale
    a = math.radians(rotate)
    ca, sa = math.cos(a), math.sin(a)
    pts = []
    for u, v in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        pts.append((cx + ca * u - sa * v, cy + sa * u + ca * v))
    return pts


def padding_fraction(valid, factor, center, scale, size, rotate):
    """Fraction of the view that lands on mosaic padding or outside the image."""
    pts = np.array(corners(center, scale, size, rotate), np.float32) / factor
    poly = np.zeros(valid.shape, np.uint8)
    cv2.fillConvexPoly(poly, np.round(pts).astype(np.int32), 1)
    inside = poly.sum()
    # any part of the polygon outside the low-res map counts as invalid
    H, W = valid.shape
    area = cv2.contourArea(pts)
    outside = max(0.0, area - inside)
    bad = (poly.astype(bool) & ~valid).sum() + outside
    return float(bad) / max(area, 1.0)


def extract(master, center, scale, size, rotate=0.0):
    """Linear-light float32 view of size `size` (w, h) at `scale`."""
    w, h = size
    r = rotate % 360
    exact = min(abs(r - q) for q in (0, 90, 180, 270, 360)) < 1e-6
    if exact:
        swap = round(r) % 180 == 90
        bw, bh = (h, w) if swap else (w, h)
        x0 = round(center[0] - bw * scale / 2)
        y0 = round(center[1] - bh * scale / 2)
        img, _ = _region(master, x0, y0, x0 + round(bw * scale), y0 + round(bh * scale), scale)
        img = cv2.resize(img, (bw, bh), interpolation=cv2.INTER_AREA) if img.shape[:2] != (bh, bw) else img
        code = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180,
                270: cv2.ROTATE_90_CLOCKWISE}.get(round(r) % 360)
        return np.ascontiguousarray(cv2.rotate(img, code) if code is not None else img)
    # arbitrary angle: resample the bounding box at the exact scale, then rotate
    pts = corners(center, scale, size, rotate)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    pad = 4 * scale
    x0, y0 = math.floor(min(xs) - pad), math.floor(min(ys) - pad)
    x1, y1 = math.ceil(max(xs) + pad), math.ceil(max(ys) + pad)
    img, (ox, oy) = _region(master, x0, y0, x1, y1, scale)
    # output (u, v) -> region pixel: p = (C - O)/s + R (u - w/2, v - h/2)
    a = math.radians(rotate)
    ca, sa = math.cos(a), math.sin(a)
    cx = (center[0] - ox) / scale
    cy = (center[1] - oy) / scale
    M = np.array([[ca, -sa, cx - ca * w / 2 + sa * h / 2],
                  [sa, ca, cy - sa * w / 2 - ca * h / 2]], np.float32)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REFLECT)
    return np.clip(out, 0, 1)
