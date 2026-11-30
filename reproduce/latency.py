#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""latency.py -- recompute the paper's query-latency table on the common-cell caliber.

Why this caliber and not "each system's own median":
  `ms_qry_warm_p50` is not recorded in every archived cell -- early batches used an older runner
  that did not record it. Measured: this layer has the field in 52 of 108 cells, the other rows in
  76 to 84 of 108. Taking each system's own median is therefore neither comparable nor able to
  reproduce a single-system figure: no simple caliber over this layer yields the number an earlier
  draft quoted. The only defensible comparison is the set of cells where both systems have a value.

The caliber used here:
  S(row) = the (exam, budget, plane) cells where BOTH this layer and that row record a warm time;
  each row is summarised by the median of ms_qry_warm_p50 over S(row); the relative multiplier takes
  this layer's median over the same S as 1. The size of S is printed with each row, together with the
  all-cell median as a control.

Usage:
  unzip the data area so the per-run JSON files sit in ./results, then
    python reproduce/latency.py
    python reproduce/latency.py --data /path/to/06_data
"""
import argparse
import json
import os
import statistics as st
import sys

ROWS = ['bm25', 'bm25p', 'bm25l', 'bge', 'rerank', 'rrfbge',
        'trunc_first', 'trunc_last', 'random_seg', 'bm25_win', 'bm25_prox', 'v10']
LABEL = {'bm25': 'BM25', 'bm25p': 'BM25+', 'bm25l': 'BM25L', 'bge': 'BGE-M3',
         'rerank': 'BGE rerank', 'rrfbge': 'RRF(BM25+BGE)',
         'trunc_first': 'truncate-first', 'trunc_last': 'truncate-last',
         'random_seg': 'random-order packing', 'bm25_win': 'sentence-window (ours)',
         'bm25_prox': 'proximity (ours)', 'v10': 'this layer'}
BUDGETS = [512, 1280, 5120, 32768]
EXAMS = ['longmemeval', 'locomo', 'msc', '2wiki', 'musique',
         'helmet', 'babilong', 'ruler', 'infinitebench']
PLANES = ['F', 'R7B', 'R14B']


def warm(data, exam, fn):
    """The cell file lives under <data>/<exam>/."""
    for cand in (os.path.join(data, exam, fn), os.path.join(data, fn)):
        if not os.path.exists(cand):
            continue
        try:
            d = json.load(open(cand, encoding='utf-8'))
        except Exception:
            return None
        v = (d.get('metrics') or {}).get('ms_qry_warm_p50')
        return v if isinstance(v, (int, float)) else None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '06_data')),
                    help='directory holding the archived per-run JSON files (default: results)')
    a = ap.parse_args()
    if not os.path.isdir(a.data):
        print('[abort] no data directory at %s' % a.data)
        return 1

    W = {}
    for row in ROWS:
        for exam in EXAMS:
            for b in BUDGETS:
                for pl in PLANES:
                    W[(row, exam, b, pl)] = warm(
                        a.data, exam, '%s_%s_%s_W%d.json' % (pl, row, exam, b))

    v10keys = {k[1:] for k in W if k[0] == 'v10' and W[k] is not None}
    print('[cells] this layer records a warm-query time in %d cells' % len(v10keys))
    if not v10keys:
        print('[abort] no warm-query time recorded for this layer')
        return 1

    rows = []
    for row in ROWS:
        common = {k[1:] for k in W if k[0] == row and W[k] is not None} & v10keys
        vals = [W[(row,) + c] for c in common]
        allv = [v for k, v in W.items() if k[0] == row and v is not None]
        if vals:
            rows.append((row, len(common), st.median(vals), len(allv), st.median(allv)))
    base = dict((r[0], r[2]) for r in rows)['v10']
    rows.sort(key=lambda t: t[2])

    print()
    print('| system | common cells | median query (ms) | relative | all-cell median (n) |')
    print('|---|---:|---:|---:|---:|')
    for row, nc, mc, na, ma in rows:
        print('| %s | %d | %.3f | %.2f | %.3f (%d) |'
              % (LABEL[row], nc, mc, mc / base, ma, na))
    print()
    print('[base] this layer, common-cell median = %.3f ms' % base)

    # Per-exam medians over each exam's OWN recorded cells. This is a different cell set from the
    # common-cell table above: some exams (locomo, 2wiki, ruler, infinitebench) contribute no cell
    # there at all, so their cost can only be quoted on this second caliber.
    per = {}
    for (row, exam, b, pl), v in W.items():
        if row == 'v10' and v is not None:
            per.setdefault(exam, []).append(v)
    if per:
        print()
        print('| exam | cells with a warm time | median query (ms) |')
        print('|---|---:|---:|')
        for exam in sorted(per, key=lambda e: st.median(per[e])):
            print('| %s | %d | %.3f |' % (exam, len(per[exam]), st.median(per[exam])))
        print()
        print('[caliber] the table above uses the %d cells where all twelve rows record a warm time; '
              'this one uses each exam\'s own cells, and the two are not interchangeable.'
              % len(v10keys))
    return 0


if __name__ == '__main__':
    sys.exit(main())
