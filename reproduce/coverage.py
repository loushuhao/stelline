# -*- coding: utf-8 -*-
"""coverage.py -- rebuild the Section 4.2 coverage table from the archived no-reader runs.

Reads 06_data/coverage/COV_runs.tgz (254 runs: method x exam x budget, with per-question judges)
and the per-cell records for this layer, then averages each (exam, budget) cell over its questions
and the cells over the grid *that both sides share*, so the comparison is like-for-like.

The measure is `cover_strict`, the field Appendix A names for the no-reader plane.

    python reproduce/coverage.py              # print the table
    python reproduce/coverage.py --write      # also write 06_data/tables/COVERAGE_EN.md
"""
import argparse
import io
import json
import os
import statistics as st
import sys
import tarfile
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, '..', '..', '06_data'))
MANUSCRIPT = ['bm25', 'bm25p', 'bm25l', 'bm25_win', 'bm25_prox', 'bge', 'rerank', 'rrfbge']
EXAMS = ['msc', 'musique', 'longmemeval', 'locomo', 'ruler', 'helmet',
         'babilong', '2wiki', 'infinitebench']
BUDGETS = [512, 1280, 5120, 32768]
FIELD = 'cover_strict'


def load_cov(data):
    tgz = os.path.join(data, 'coverage', 'COV_runs.tgz')
    if not os.path.exists(tgz):
        print('[abort] %s not found' % tgz)
        sys.exit(2)
    cells = defaultdict(lambda: defaultdict(list))
    with tarfile.open(tgz, 'r:gz') as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith('.json'):
                continue
            d = json.load(io.BytesIO(tf.extractfile(m).read()))
            meth = d.get('method') or '?'
            exam = d.get('exam') or '?'
            for r in (d.get('rows') or []):
                v = r.get(FIELD)
                if isinstance(v, (int, float)):
                    cells[meth][(exam, str(r.get('budget')))].append(float(v))
    return cells


def load_layer(data):
    cells = defaultdict(list)
    for exam in EXAMS:
        for b in BUDGETS:
            for prefix in ('F', 'R7B', 'R14B'):
                p = os.path.join(data, exam, '%s_v10_%s_W%d.json' % (prefix, exam, b))
                if not os.path.exists(p):
                    continue
                d = json.load(io.open(p, encoding='utf-8'))
                for r in (d.get('rows') or []):
                    v = r.get(FIELD)
                    if isinstance(v, (int, float)):
                        cells[(exam, str(b))].append(float(v))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    cov = load_cov(a.data)
    layer = load_layer(a.data)
    shared = set.intersection(*[set(cov[m]) for m in MANUSCRIPT if m in cov])
    shared &= set(layer)
    rows = []
    for name, cells in [('this layer', layer)] + [(m, cov[m]) for m in MANUSCRIPT]:
        vals = [st.mean(v) for k, v in cells.items() if k in shared]
        rows.append((name, len(vals), st.mean(vals) if vals else None))
    rows.sort(key=lambda r: -(r[2] or 0))
    print('measure = %s ｜ shared cells = %d' % (FIELD, len(shared)))
    print('| system | cells | mean %s |' % FIELD)
    print('|---|---:|---:|')
    for name, n, m in rows:
        print('| %s | %d | %s |' % (name, n, '—' if m is None else '%.4f' % m))
    if a.write:
        out = [HERE, '..', '..', '06_data', 'tables', 'COVERAGE_EN.md']
        p = os.path.normpath(os.path.join(*out))
        L = ['# Coverage, rebuilt from the archive', '',
             'Measure: `%s` (Appendix A). Cells: the %d (exam, budget) grid points that both this '
             'layer and the eight baselines record; each cell is averaged over its questions, then '
             'the cells are averaged.' % (FIELD, len(shared)), '',
             '| system | cells | mean %s |' % FIELD, '|---|---:|---:|']
        for name, n, m in rows:
            L.append('| %s | %d | %s |' % (name, n, '—' if m is None else '%.4f' % m))
        L += ['', 'Regenerate with `python reproduce/coverage.py --write`.']
        io.open(p, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
        print('wrote %s' % p)
    return 0


if __name__ == '__main__':
    sys.exit(main())
