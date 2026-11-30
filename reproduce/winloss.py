#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""winloss.py -- rebuild the win/loss table of Section 4.1 from the archived results.

The paper's primary metric is acc_any (Section 3). This script recomputes, for each of
the eleven baselines, how many of the 108 cells the layer wins, loses and ties, and the
mean per-cell difference, pooling every archived per-question result by cell.

A cell is (reader plane, exam, packing budget). The three reader planes are Qwen2.5
3B/7B/14B, the nine exams are fixed below and the budgets are 512/1280/5120/32768
segments, which gives 3 x 9 x 4 = 108 cells.

Discipline inherited from the archive:
  * only contract files (prefixes F_ / R7B_ / R14B_) are read; diagnostic files are skipped;
  * the a9b4 variant is excluded (same name, different implementation);
  * a sharded partial (_S<i>of<n>) whose complete counterpart exists in the same
    directory is not authoritative and is skipped, because an interrupted sharded run
    can disagree with the complete run on individual questions.

Usage:
    unzip the data area so that the per-run JSON files sit in ./results, then
    python reproduce/winloss.py
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

RESULTS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '06_data'))
PREFIX = ("F_", "R7B_", "R14B_")
WINDOWS = [512, 1280, 5120, 32768]
EXAMS = ["longmemeval", "locomo", "msc", "2wiki", "musique",
         "helmet", "babilong", "ruler", "infinitebench"]
BASELINES = ["bge", "random_seg", "rerank", "rrfbge", "bm25_win", "trunc_first",
             "trunc_last", "bm25l", "bm25", "bm25_prox", "bm25p"]
METRIC = "acc_any"
SHARD = re.compile(r"_S(\d+)of(\d+)\.json$")


def norm_reader(rd):
    s = (rd or "").lower()
    if "14b" in s:
        return "14B"
    if "7b" in s:
        return "7B"
    if "3b" in s:
        return "3B"
    return None


def orphan_shard(path):
    fn = os.path.basename(path)
    m = SHARD.search(fn)
    if not m:
        return False
    return os.path.exists(os.path.join(os.path.dirname(path), fn[:m.start()] + ".json"))


def _cell_files():
    """The archived cell files, at the root and in the nine exam subdirectories.

    The delivered data area keeps one subdirectory per exam (2wiki/, locomo/ ...) while a working
    checkout keeps the cell files flat and parks everything else -- archives, ablations, stale runs --
    in directories that are not exam names. So the scan is a whitelist over EXAMS, not a recursive
    walk: a blanket recursive glob pulls in superseded runs and turns every cell into a conflict.
    """
    out = sorted(glob.glob(os.path.join(RESULTS, "*.json")))
    for exam in EXAMS:
        d = os.path.join(RESULTS, exam)
        if os.path.isdir(d):
            out.extend(sorted(glob.glob(os.path.join(d, "*.json"))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '06_data')),
                    help="directory holding the archived per-run JSON files (default: results)")
    _a = ap.parse_args()
    global RESULTS
    RESULTS = _a.data
    cell = defaultdict(dict)
    used = skip = 0
    for path in _cell_files():
        fn = os.path.basename(path)
        if not fn.startswith(PREFIX) or "a9b4" in fn or orphan_shard(path):
            skip += 1
            continue
        try:
            d = json.load(open(path, encoding="utf-8"))
        except Exception:
            skip += 1
            continue
        if not isinstance(d, dict):
            skip += 1
            continue
        rd = norm_reader(d.get("reader"))
        exam, method, rows = d.get("exam"), d.get("method"), d.get("rows")
        bud = d.get("pack_budget", d.get("budget"))
        if not (rd and isinstance(exam, str) and isinstance(method, str)
                and isinstance(rows, list) and rows):
            skip += 1
            continue
        try:
            bud = int(bud)
        except Exception:
            skip += 1
            continue
        used += 1
        per = cell[(rd, exam, method, bud)]
        for r in rows:
            if isinstance(r, dict) and r.get("qid") is not None:
                per[r["qid"]] = float(r.get(METRIC, 0) or 0)

    agg = {}
    for k, per in cell.items():
        if per:
            agg[k] = sum(per.values()) / len(per)
    if not agg:
        print("[abort] no results found under ./%s" % RESULTS)
        return 1

    print("[scan] contract files used %d, skipped %d (metric %s)" % (used, skip, METRIC))
    print()
    print("| baseline | cells won | cells lost | ties | win rate | mean delta |")
    print("|---|---:|---:|---:|---:|---:|")
    allcells = 0
    for m in BASELINES:
        won = lost = tie = 0
        ds = []
        for rd in ("3B", "7B", "14B"):
            for exam in EXAMS:
                for w in WINDOWS:
                    a = agg.get((rd, exam, "v10", w))
                    b = agg.get((rd, exam, m, w))
                    if a is None or b is None:
                        continue
                    ds.append(a - b)
                    if a > b:
                        won += 1
                    elif a < b:
                        lost += 1
                    else:
                        tie += 1
        n = won + lost + tie
        allcells = max(allcells, n)
        d = sum(ds) / len(ds) if ds else 0.0
        print("| %s | %d | %d | %d | %.1f%% | %+.4f |"
              % (m, won, lost, tie, 100.0 * won / n if n else 0.0, d))
    print()
    print("[cells] %d per baseline (expected 108 = 3 readers x 9 exams x 4 budgets)" % allcells)
    return 0


if __name__ == "__main__":
    sys.exit(main())
