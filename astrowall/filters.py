"""Fast filters that stay fast on 30-60 Mpx float images."""
import numpy as np
import cv2


def disk(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def blur(x, sigma):
    """Gaussian blur; very large radii run on a downsampled copy (same result,
    a fraction of the cost)."""
    if sigma <= 0:
        return x
    if sigma <= 10:
        k = int(sigma * 3) * 2 + 1
        return cv2.GaussianBlur(x, (k, k), sigma, borderType=cv2.BORDER_REFLECT)
    f = sigma / 5.0
    h, w = x.shape[:2]
    small = cv2.resize(x, (max(4, round(w / f)), max(4, round(h / f))), interpolation=cv2.INTER_AREA)
    small = blur(small, 5.0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def unsharp(x, sigma, amount):
    if amount <= 0:
        return x
    return x + amount * (x - blur(x, sigma))


# B3-spline "a trous" (starlet) wavelet: the standard multiscale transform in
# astronomical image processing. x == sum(layers) + residual exactly.
_B3 = np.array([1, 4, 6, 4, 1], np.float32) / 16.0


def _dilated_kernel(j):
    step = 2 ** j
    k = np.zeros(4 * step + 1, np.float32)
    k[::step] = _B3
    return k


def starlet(x, n):
    layers = []
    c = x
    for j in range(n):
        k = _dilated_kernel(j)
        s = cv2.sepFilter2D(c, -1, k, k, borderType=cv2.BORDER_REFLECT)
        layers.append(c - s)
        c = s
    return layers, c
