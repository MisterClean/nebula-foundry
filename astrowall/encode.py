"""JPEG output sized by perceptual quality, not a fixed quality number.

Each image is encoded at the lowest quality whose SSIMULACRA2 score (vs the
8-bit master of that output) reaches the target. 4:4:4 chroma keeps tiny star
colours crisp. Falls back to a fixed quality if ssimulacra2 is not installed
(it ships with libjxl: `brew install jpeg-xl`).
"""
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageCms

SSIM2 = shutil.which('ssimulacra2') or next(
    (p for p in ('/opt/homebrew/opt/jpeg-xl/bin/ssimulacra2', '/usr/local/opt/jpeg-xl/bin/ssimulacra2')
     if os.path.exists(p)), None)

_ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()


def _score(ref, cand):
    out = subprocess.run([SSIM2, ref, cand], capture_output=True, text=True, check=True).stdout
    return float(out.strip().split()[-1])


def save_jpeg(srgb, path, credit=None, target=82.0, ladder=(82, 85, 88, 91), fallback=90):
    """srgb: float32 0..1 display-encoded image. Returns (quality, score)."""
    q8 = np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    im = Image.fromarray(q8, 'RGB')
    exif = Image.Exif()
    if credit:
        exif[0x010E] = credit
        exif[0x8298] = credit
    kw = dict(subsampling=0, optimize=True, progressive=True, icc_profile=_ICC, exif=exif.tobytes())
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not SSIM2:
        im.save(path, 'JPEG', quality=fallback, **kw)
        return fallback, None
    with tempfile.TemporaryDirectory() as td:
        ref = os.path.join(td, 'ref.png')
        im.save(ref, compress_level=1)
        chosen = None
        for q in ladder:
            cand = os.path.join(td, f'q{q}.jpg')
            im.save(cand, 'JPEG', quality=q, **kw)
            chosen = (q, _score(ref, cand), cand)
            if chosen[1] >= target:
                break
        shutil.move(chosen[2], path)
    return chosen[0], chosen[1]
