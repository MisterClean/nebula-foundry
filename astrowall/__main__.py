"""CLI.

  python -m astrowall render  projects/carina.toml [--only a,b] [--out DIR] [--review DIR]
  python -m astrowall scout   projects/carina.toml [--out FILE]
  python -m astrowall peek    projects/carina.toml --center X Y --scale S [--size W H] [--rotate DEG]
  python -m astrowall sheet   projects/carina.toml [--out FILE]      # contact sheet of all renders
"""
import argparse
import os
import sys
import time

from .render import Project, render_job, scout, peek, contact_sheet


def main(argv=None):
    ap = argparse.ArgumentParser(prog='nebula-foundry')
    sub = ap.add_subparsers(dest='cmd', required=True)

    r = sub.add_parser('render', help='render the views in a project file')
    r.add_argument('project')
    r.add_argument('--only', default='', help='comma list of job names, kinds or kind/name')
    r.add_argument('--out', default=None, help='output dir (default: output/<project>)')
    r.add_argument('--review', default=None, help='also write before/after comparisons here')
    r.add_argument('--supersample', type=float, default=2.0)
    r.add_argument('--cache', default=None)

    s = sub.add_parser('scout', help='gridded overview for choosing view centres')
    s.add_argument('project')
    s.add_argument('--out', default=None)
    s.add_argument('--grid', type=int, default=2500)
    s.add_argument('--cache', default=None)

    p = sub.add_parser('peek', help='ungraded crop, for composing')
    p.add_argument('project')
    p.add_argument('--center', type=float, nargs=2, required=True)
    p.add_argument('--scale', type=float, required=True)
    p.add_argument('--size', type=int, nargs=2, default=(1600, 900))
    p.add_argument('--rotate', type=float, default=0.0)
    p.add_argument('--out', default='peek.jpg')
    p.add_argument('--cache', default=None)

    c = sub.add_parser('sheet', help='contact sheet of everything rendered')
    c.add_argument('project')
    c.add_argument('--out', default=None)

    a = ap.parse_args(argv)
    here = os.path.dirname(os.path.abspath(a.project))
    if a.cmd == 'sheet':                      # needs no master
        import tomllib
        with open(a.project, 'rb') as f:
            src = tomllib.load(f)['source']
        out_dir = os.path.join(here, '..', 'output', src['name'])
        out = a.out or os.path.join(out_dir, f"{src['name']}_overview.jpg")
        print(contact_sheet(out_dir, out, title=src.get('title', src['name'])))
        return 0
    prj = Project(a.project, cache=a.cache).load()

    if a.cmd == 'render':
        out = a.out or os.path.join(here, '..', 'output', prj.name)
        only = {x for x in a.only.split(',') if x} or None
        t0 = time.time()
        failed = []
        for job in prj.jobs(only):
            try:
                render_job(prj, job, out, a.review, a.supersample)
            except ValueError as e:
                failed.append(str(e))
                print('SKIPPED', e, file=sys.stderr)
        print(f'done in {time.time() - t0:.0f}s -> {os.path.abspath(out)}')
        return 1 if failed else 0
    if a.cmd == 'scout':
        out = a.out or os.path.join(here, '..', 'output', prj.name, f'{prj.name}_scout.jpg')
        os.makedirs(os.path.dirname(out), exist_ok=True)
        print(scout(prj, out, a.grid))
    if a.cmd == 'peek':
        bad = peek(prj, a.out, tuple(a.center), a.scale, tuple(a.size), a.rotate)
        print(f'{a.out}  (padding: {bad * 100:.2f}%)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
