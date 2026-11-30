#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_data.py -- verify every file in the data area against CHECKSUMS.md5.

Until this passes, no table below it means anything. It prints the number of files verified and the
number of mismatches or missing files, and exits non-zero if there is any.

Usage:
  python reproduce/check_data.py --data /path/to/06_data
"""
import argparse
import hashlib
import os
import sys


def md5(p, blk=1 << 20):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while True:
            b = f.read(blk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '06_data')))
    a = ap.parse_args()
    man = os.path.join(a.data, 'CHECKSUMS.md5')
    if not os.path.exists(man):
        print('missing %s' % man)
        return 2
    ok = bad = miss = 0
    for line in open(man, encoding='utf-8'):
        line = line.strip()
        if not line:
            continue
        want, name = line.split(None, 1)
        # the data area keeps one subdirectory per exam: try the root first, then each exam
        cand = [os.path.join(a.data, name)]
        for d in sorted(os.listdir(a.data)):
            p = os.path.join(a.data, d, name)
            if os.path.exists(p):
                cand.append(p)
        p = next((x for x in cand if os.path.exists(x)), None)
        if p is None:
            print('MISS %s' % name)
            miss += 1
            continue
        got = md5(p)
        if got != want:
            print('MISMATCH %s  expected %s  got %s' % (name, want, got))
            bad += 1
        else:
            ok += 1
    print('verified=%d mismatch=%d missing=%d' % (ok, bad, miss))
    return 0 if (bad == 0 and miss == 0) else 1


if __name__ == '__main__':
    sys.exit(main())
