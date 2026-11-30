# Reproducing the tables

The scripts resolve the data area by their own location (`../../06_data` relative to this directory), so they run
from the repository root without arguments. The data area is `06_data`; a working checkout that
keeps the per-run JSON files flat in `./results` can still be pointed at with `--data`.

How to reproduce the tables this repository carries.

## Step 0 -- verify the data

```bash
python reproduce/check_data.py
```

It walks `CHECKSUMS.md5` in the data area and recomputes each md5. It prints the number of files
verified and the number of mismatches, and exits 1 if any file is missing or altered. Nothing
downstream is meaningful until this passes.

## Step 1 -- rebuild the base table

```bash
python reproduce/tables.py
```

This writes `main_table.md` in the working directory and prints the completeness matrix and the
main acc_a1 / acc_any
table for each reader plane. It reads only the data area and never the manuscript.

## Step 2 -- rebuild the Section 4.1 win/loss table

```bash
python reproduce/winloss.py
```

This prints, for each of the eleven baselines, the cells won, lost and tied over the 108 cells of the
comparison, the win rate and the mean per-cell difference, on the paper's primary metric. A
difference between its output and Section 4.1 is a defect in one of the two and should be reported.


## Step 3 -- rebuild the Section 4.2 coverage table

```bash
python reproduce/coverage.py
```

It reads `06_data/coverage/COV_runs.tgz` (254 no-reader runs), averages each (exam, budget) cell over
its questions, and compares the layer against the eight baselines on the 32 cells all nine record.
`--write` regenerates `06_data/tables/COVERAGE_EN.md`; `06_data/tables/COVERAGE_CN.md` is its
Chinese mirror.

## What is not here

Scripts that produce the paper's remaining tables are not part of this repository. The paper's appendix
documents them to the level of individual source lines, and that description is the checkable artefact
for those tables.

