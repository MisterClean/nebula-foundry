"""Fetching and caching gigapixel masters.

A master TIFF is decoded once into an uncompressed .npy file that is then
memory-mapped: any crop of a 1+ gigapixel image loads in milliseconds and
only the rows a job touches are ever paged in.
"""
import os
import sys
import urllib.request

import numpy as np
import cv2

from .color import SRGB8_TO_LIN

UA = {'User-Agent': 'Mozilla/5.0 (astrowall)'}


def _remote_size(url):
    req = urllib.request.Request(url, method='HEAD', headers=UA)
    with urllib.request.urlopen(req) as r:
        return int(r.headers.get('Content-Length', 0))


def fetch(url, path):
    """Download with resume; skips the download when the file is complete."""
    total = _remote_size(url)
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if total and have == total:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    headers = dict(UA)
    if have:
        headers['Range'] = f'bytes={have}-'
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as r, open(path, 'ab' if have else 'wb') as f:
        done = have
        while True:
            chunk = r.read(8 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f'\r  downloading {done / 1e9:5.2f} / {total / 1e9:5.2f} GB', end='', file=sys.stderr)
    print(file=sys.stderr)
    if total and os.path.getsize(path) != total:
        raise IOError(f'incomplete download: {path}')
    return path


def decode_to_npy(tif_path, npy_path):
    """Decode a (Big)TIFF straight into a memory-mapped .npy (low peak RAM)."""
    import tifffile
    if os.path.exists(npy_path):
        return npy_path
    tmp = npy_path + '.part'
    with tifffile.TiffFile(tif_path) as tf:
        page = tf.pages[0]
        shape, dtype = page.shape, page.dtype
        if dtype != np.uint8 or len(shape) != 3 or shape[2] != 3:
            raise ValueError(f'expected 8-bit RGB, got {dtype} {shape}')
        out = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.uint8, shape=shape)
        page.asarray(out=out)
        out.flush()
        del out
    os.replace(tmp, npy_path)
    return npy_path


def open_master(npy_path):
    return np.load(npy_path, mmap_mode='r')


def valid_mask(master, cache_path, factor=8, thresh=14):
    """Low-res map of real data vs the mosaic's flat black padding.

    Padding is flat near-zero; real sky always has faint stars nearby, so a
    local max over a small window separates them reliably.
    """
    if os.path.exists(cache_path):
        return np.load(cache_path)
    H, W = master.shape[:2]
    h, w = H // factor, W // factor
    small = np.empty((h, w), np.uint8)
    rows = 256 // factor * factor
    for y in range(0, h * factor, rows):
        blk = np.asarray(master[y:min(y + rows, h * factor), :w * factor]).max(axis=2)
        bh = blk.shape[0] // factor
        small[y // factor:y // factor + bh] = blk[:bh * factor].reshape(bh, factor, w, factor).max(axis=(1, 3))
    m = cv2.dilate(small, np.ones((3, 3), np.uint8)) > thresh
    m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    np.save(cache_path, m)
    return m


def thumbnail(master, factor):
    """Block-averaged (linear light) thumbnail, returned as float32 linear RGB."""
    H, W = master.shape[:2]
    h, w = H // factor, W // factor
    out = np.empty((h, w, 3), np.float32)
    rows = max(factor, (512 // factor) * factor)
    for y in range(0, h * factor, rows):
        blk = SRGB8_TO_LIN[np.asarray(master[y:min(y + rows, h * factor), :w * factor])]
        bh = blk.shape[0] // factor
        out[y // factor:y // factor + bh] = blk[:bh * factor].reshape(bh, factor, w, factor, 3).mean(axis=(1, 3))
    return out
