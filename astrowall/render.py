"""Project runner: a TOML file describes the source, grade presets and views."""
import os
import time
import tomllib

import numpy as np
import cv2

from . import source, geometry, grade, encode
from .color import lin_to_srgb
from .filters import unsharp

# output formats; `finish` keys apply unless the job sets them itself
KINDS = {
    'desktop': dict(size=(3840, 2160), tag='4k', finish=dict()),
    'desktop-5k': dict(size=(5120, 2880), tag='5k', finish=dict()),
    'ultrawide': dict(size=(5120, 2160), tag='ultrawide-5k2k', finish=dict()),
    'phone': dict(size=(1320, 2868), tag='1320x2868',
                  finish=dict(top_fade=0.18, top_fade_h=0.22, bottom_fade=0.12, bottom_fade_h=0.12)),
    'instagram': dict(size=(1080, 1350), tag='1080x1350', finish=dict()),
}
FINISH_KEYS = {'vignette', 'top_fade', 'top_fade_h', 'bottom_fade', 'bottom_fade_h'}
JOB_KEYS = {'name', 'kind', 'center', 'scale', 'rotate', 'grade', 'size'}


class Project:
    def __init__(self, path, cache=None):
        self.path = os.path.abspath(path)
        self.root = os.path.dirname(self.path)
        with open(self.path, 'rb') as f:
            self.cfg = tomllib.load(f)
        self.src = self.cfg['source']
        self.name = self.src['name']
        self.cache = os.path.abspath(cache or os.environ.get('ASTROWALL_CACHE')
                                     or os.path.join(self.root, '..', '.cache'))
        os.makedirs(self.cache, exist_ok=True)
        self.master = None
        self.valid = None
        self.vfactor = 8

    def load(self):
        tif = os.path.join(self.cache, f'{self.name}_master.tif')
        npy = os.path.join(self.cache, f'{self.name}_master.npy')
        if not os.path.exists(npy):
            print(f'fetching {self.src["url"]}')
            source.fetch(self.src['url'], tif)
            print('decoding master (one-time)...')
            source.decode_to_npy(tif, npy)
        self.master = source.open_master(npy)
        self.valid = source.valid_mask(self.master, os.path.join(self.cache, f'{self.name}_valid{self.vfactor}.npy'),
                                       factor=self.vfactor)
        return self

    def grade_for(self, job):
        presets = self.cfg.get('grades', {})
        P = dict(presets.get('base', {}))
        name = job.get('grade')
        if name:
            chain, seen = [], set()
            while name and name not in seen:   # presets may inherit: inherit = "other"
                seen.add(name)
                chain.append(presets[name])
                name = presets[name].get('inherit')
            for p in reversed(chain):
                P.update({k: v for k, v in p.items() if k != 'inherit'})
        for k, v in KINDS[job['kind']]['finish'].items():
            if k not in job:
                P[k] = v
        P.update({k: v for k, v in job.items() if k not in JOB_KEYS})
        return P

    def jobs(self, only=None):
        out = []
        for j in self.cfg.get('job', []):
            key = f"{j['kind']}/{j['name']}"
            if only and not ({j['name'], j['kind'], key} & only):
                continue
            out.append(j)
        return out


def render_job(prj, job, out_dir, review_dir=None, supersample=2.0, verbose=True):
    t0 = time.time()
    kind = KINDS[job['kind']]
    size = tuple(job.get('size', kind['size']))
    scale = float(job['scale'])
    rot = float(job.get('rotate', 0.0))
    center = tuple(job['center'])
    bad = geometry.padding_fraction(prj.valid, prj.vfactor, center, scale, size, rot)
    if bad > 0.0005:
        raise ValueError(f"{job['name']}: {bad * 100:.2f}% of the view is mosaic padding / outside the image")
    ss = max(1.0, min(supersample, scale))          # work px per output px
    work = (round(size[0] * ss), round(size[1] * ss))
    raw = geometry.extract(prj.master, center, scale / ss, work, rot)
    P = prj.grade_for(job)
    info = {}
    lin = grade.process(raw, P, ss, info=info)
    if ss > 1:
        lin = cv2.resize(lin, size, interpolation=cv2.INTER_AREA)
    srgb = np.clip(unsharp(lin_to_srgb(lin), P.get('sharpen_radius', 0.6), P.get('sharpen', 0.3)), 0, 1)
    path = os.path.join(out_dir, job['kind'].split('-')[0] if job['kind'] != 'ultrawide' else 'desktop',
                        f"{job['name']}_{kind['tag'] if 'size' not in job else f'{size[0]}x{size[1]}'}.jpg")
    q, score = encode.save_jpeg(srgb, path, credit=prj.src.get('credit'))
    if review_dir:
        os.makedirs(review_dir, exist_ok=True)
        before = lin_to_srgb(cv2.resize(raw, size, interpolation=cv2.INTER_AREA) if ss > 1 else raw)
        pair = np.concatenate([before, np.ones((size[1], max(8, size[0] // 200), 3), np.float32), srgb], 1)
        hgt = 900 if size[1] > size[0] else 700
        pair = cv2.resize(pair, (round(pair.shape[1] * hgt / pair.shape[0]), hgt), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(review_dir, f"{job['kind']}_{job['name']}.jpg"),
                    cv2.cvtColor((pair * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    if verbose:
        kb = os.path.getsize(path) / 1024
        sc = f'ssim2 {score:5.1f}' if score is not None else ''
        print(f"{job['kind'] + '/' + job['name']:40s} {size[0]}x{size[1]}  scale {scale:5.2f}  "
              f"{kb:7.0f} KB  q{q} {sc}  {time.time() - t0:5.1f}s  "
              f"levels {info['levels'][0]:.3f}..{info['levels'][1]:.3f}", flush=True)
    return path


def scout(prj, out_path, grid=2500, width=2400):
    """Gridded overview (labels in master pixels) for choosing view centres."""
    th = source.thumbnail(prj.master, 8)
    img = (lin_to_srgb(th) * 255 + 0.5).astype(np.uint8)
    s = width / img.shape[1]
    im = cv2.resize(img, (width, round(img.shape[0] * s)), interpolation=cv2.INTER_AREA).copy()
    f = s / 8
    H, W = prj.master.shape[:2]
    for x in range(0, W, grid):
        X = int(x * f)
        major = x % (grid * 2) == 0
        cv2.line(im, (X, 0), (X, im.shape[0]), (255, 255, 255) if major else (110, 110, 110), 1)
        if major:
            cv2.putText(im, f'{x // 1000}k', (X + 3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    for y in range(0, H, grid):
        Y = int(y * f)
        major = y % (grid * 2) == 0
        cv2.line(im, (0, Y), (im.shape[1], Y), (255, 255, 255) if major else (110, 110, 110), 1)
        if major:
            cv2.putText(im, f'{y // 1000}k', (3, Y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    cv2.imwrite(out_path, cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out_path


def peek(prj, out_path, center, scale, size, rotate=0.0):
    """Ungraded view, for composing new jobs quickly."""
    raw = geometry.extract(prj.master, center, scale, size, rotate)
    bad = geometry.padding_fraction(prj.valid, prj.vfactor, center, scale, size, rotate)
    cv2.imwrite(out_path, cv2.cvtColor((lin_to_srgb(raw) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    return bad


def contact_sheet(out_dir, path, width=2400, title=None):
    """One overview image of every render in out_dir: desktop, then phone, then instagram."""
    import glob
    bg = (18, 13, 11)                                   # BGR near-black navy
    gap, pad = 14, 28
    rows_out = []
    if title:
        head = np.full((70, width, 3), bg, np.uint8)
        cv2.putText(head, title, (pad, 46), cv2.FONT_HERSHEY_DUPLEX, 1.0, (235, 235, 235), 1, cv2.LINE_AA)
        rows_out.append(head)
    for folder, h in (('desktop', 380), ('phone', 500), ('instagram', 440)):
        files = sorted(glob.glob(os.path.join(out_dir, folder, '*.jpg')))
        if not files:
            continue
        label = np.full((44, width, 3), bg, np.uint8)
        cv2.putText(label, f'{folder}  ({len(files)})', (pad, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (150, 170, 190), 1, cv2.LINE_AA)
        rows_out.append(label)
        thumbs = []
        for f in files:
            im = cv2.imread(f)
            w = round(im.shape[1] * h / im.shape[0])
            thumbs.append(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA))
        row, used = [], pad
        def flush(row, used):
            canvas = np.full((h + gap, width, 3), bg, np.uint8)
            x = pad + (width - pad - used) // 2              # centre each row
            for t in row:
                canvas[:h, x:x + t.shape[1]] = t
                x += t.shape[1] + gap
            rows_out.append(canvas)
        for t in thumbs:
            if t.shape[1] > width - 2 * pad:
                t = cv2.resize(t, (width - 2 * pad, round(t.shape[0] * (width - 2 * pad) / t.shape[1])),
                               interpolation=cv2.INTER_AREA)[:h]
            if row and used + t.shape[1] + pad > width:
                flush(row, used); row, used = [], pad
            row.append(t); used += t.shape[1] + gap
        if row:
            flush(row, used)
    sheet = np.vstack(rows_out + [np.full((pad, width, 3), bg, np.uint8)])
    cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path
