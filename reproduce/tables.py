#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""main-table generator -- rebuild the paper's result tables from the archived results.

Caliber discipline carried over from earlier rounds:
  * only contract files are read (prefixes F_ / R7B_ / R14B_); diagnostic and historical files are skipped;
  * reader names are normalised to 3B / 7B / 14B (the two names for 7B are md5-equivalent);
  * the a9b4 variant is excluded (same name, different implementation, it would pollute the method axis);
  * sharded partials are merged by qid and never overwritten; a sharded partial whose complete counterpart
    exists in the same directory is skipped, because an interrupted sharded run can disagree with the
    complete run on individual questions.

Output:
  * a completeness matrix: for each (reader, exam, method), are all four budgets present, and how many qids;
  * the main table: acc_a1 and acc_any for reader x budget (rows = exam, columns = method);
  * one markdown file at results/main_table.md, with only the summary and one key table on stdout.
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
METHODS = ["bm25", "bm25l", "bm25p", "bm25_win", "bm25_prox", "bge", "rrfbge",
           "rerank", "random_seg", "trunc_first", "trunc_last", "v10"]
REF_N = {"longmemeval": 500, "locomo": 1542, "msc": 501, "2wiki": 12576,
         "musique": 2417, "helmet": 323, "babilong": 300, "ruler": 1300,
         "infinitebench": 3946}
OUT = "main_table.md"   # written to the working directory, never into the data area


def norm_reader(rd):
    s = (rd or "").lower()
    if "14b" in s:
        return "14B"
    if "7b" in s:
        return "7B"
    if "3b" in s:
        return "3B"
    return None


SHARD = re.compile(r"_S(\d+)of(\d+)\.json$")


def _orphan_shard(path):
    """A sharded partial whose complete counterpart already exists is not authoritative."""
    fn = os.path.basename(path)
    m = SHARD.search(fn)
    if not m:
        return False
    base = fn[:m.start()] + ".json"
    return os.path.exists(os.path.join(os.path.dirname(path), base))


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

    # (rd, exam, method, bud) -> qid -> (acc_a1, acc_any, exact)
    cell = defaultdict(dict)
    used = skip = 0
    conflicts = 0
    for path in _cell_files():
        fn = os.path.basename(path)
        if _orphan_shard(path):
            print("[skip orphan shard] %s" % fn)
            skip += 1
            continue
        if not fn.startswith(PREFIX) or "a9b4" in fn:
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
            if not isinstance(r, dict):
                continue
            q = r.get("qid")
            if q is None:
                continue
            v = (float(r.get("acc_a1", 0) or 0),
                 float(r.get("acc_any", 0) or 0),
                 float(r.get("exact", 0) or 0))
            old = per.get(q)
            if old is not None and abs(old[0] - v[0]) > 1e-9:
                conflicts += 1
            per[q] = v

    print("[scan] contract files used %d, skipped %d" % (used, skip))
    print("[conflict] same (reader, exam, method, budget) and same qid, different acc_a1: %d"
          % conflicts)
    if conflicts:
        print("[abort] conflicts are not zero; the tables are unusable until the duplicate source "
          "is found.")
        return 1

    # aggregate
    agg = {}
    for (rd, exam, method, bud), per in cell.items():
        n = len(per)
        if n == 0:
            continue
        agg[(rd, exam, method, bud)] = {
            "n": n,
            "a1": sum(v[0] for v in per.values()) / n,
            "any": sum(v[1] for v in per.values()) / n,
            "ex": sum(v[2] for v in per.values()) / n,
        }

    # completeness
    full = defaultdict(list)
    for rd in ("3B", "7B", "14B"):
        for exam in EXAMS:
            for method in METHODS:
                have = [w for w in WINDOWS if (rd, exam, method, w) in agg]
                full[(rd, exam, method)] = have

    lines = []
    lines.append("# Main result tables (auto-generated)\n")
    lines.append("Caliber: contract files only (%s); readers normalised to 3B/7B/14B; the "
                 "a9b4 variant excluded; the metric is **acc_a1**, with acc_any in brackets.\n"
                 % ", ".join(p + "*" for p in PREFIX))

    lines.append("\n## 1. Completeness (are all four budgets present?)\n")
    lines.append("| reader | exam | methods with all four budgets | methods missing a budget |\n|---|---|---|---|")
    for rd in ("3B", "7B", "14B"):
        for exam in EXAMS:
            ok = sum(1 for m in METHODS if len(full[(rd, exam, m)]) == 4)
            miss = [m for m in METHODS
                    if 0 < len(full[(rd, exam, m)]) < 4]
            lines.append("| %s | %s | %d/%d | %s |"
                         % (rd, exam, ok, len(METHODS),
                            (", ".join(miss) if miss else "—")))

    # main tables: one per reader, one per budget
    for rd in ("3B", "7B", "14B"):
        lines.append("\n## 2. Main table -- reader %s\n" % rd)
        for w in WINDOWS:
            lines.append("\n### W=%d (acc_a1, acc_any in brackets)\n" % w)
            hdr = "| exam (n) | " + " | ".join(METHODS) + " |"
            sep = "|---" * (len(METHODS) + 1) + "|"
            lines.append(hdr)
            lines.append(sep)
            for exam in EXAMS:
                cells = []
                for m in METHODS:
                    a = agg.get((rd, exam, m, w))
                    cells.append("%.4f (%.3f)" % (a["a1"], a["any"]) if a else "—")
                lines.append("| %s (%d) | %s |" % (exam, REF_N[exam], " | ".join(cells)))

    lines.append("\n## 3. Caliber and known limits (report these with the table)\n")
    lines.append("1. **The primary metric is acc_a1** (first answer position). `acc_any` is a "
                 "diagnostic only; where the two disagree, explain the mechanism before drawing a "
                 "conclusion.\n")
    lines.append("2. **Exams whose budget axis degenerates**: msc has the same `ctx_tok` at 5120 and "
                 "32768 (about 2,004 tokens; the library is saturated), so the delta is identically "
                 "0; musique 7B and 2wiki 7B are mostly the same. These exams support comparisons "
                 "between methods, not conclusions about the budget axis.\n")
    lines.append("3. **The two 7B weight directories are proven equivalent**: `QWEN7B` and "
                 "`QWEN7B_FP16` have identical md5 and byte counts for all four safetensors files "
                 "(both configs are bfloat16), so they are pooled.\n")
    lines.append("4. **The `a9b4` variant is excluded**: its JSON method name matches a normal "
                 "method while its measured results differ; it is a separate experimental axis and "
                 "is not pooled into the main table.\n")
    lines.append("5. **A cell that has not been produced shows as an em dash**: this table is "
                 "regenerated from the archived results, so a blank means not yet produced, not "
                 "failed.\n")

    _od = os.path.dirname(OUT)
    if _od and not os.path.isdir(_od):
        os.makedirs(_od, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("[written] %s (%d lines)" % (OUT, len(lines)))

    # stdout carries only the completeness summary plus one 7B@W5120 table
    print()
    print("[completeness] methods with all four budgets, per reader / total possible")
    for rd in ("3B", "7B", "14B"):
        ok = sum(1 for exam in EXAMS for m in METHODS
                 if len(full[(rd, exam, m)]) == 4)
        print("   %-4s %3d / %d" % (rd, ok, len(EXAMS) * len(METHODS)))
    print()
    print("[7B @ W5120] acc_a1")
    print("%-13s %s" % ("exam", " ".join("%11s" % m for m in METHODS)))
    for exam in EXAMS:
        row = []
        for m in METHODS:
            a = agg.get(("7B", exam, m, 5120))
            row.append("%11.4f" % a["a1"] if a else "%11s" % "—")
        print("%-13s %s" % (exam, " ".join(row)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
