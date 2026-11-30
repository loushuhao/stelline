# Stelline

**Stelline: A Long-Term Memory Retrieval System Built at Ingest, by Construction**

This repository is the release artifact accompanying the system and architecture release. It contains the code that produces
the numbers, the manifests that let you check them, and a script that regenerates every table in the
paper from the archived results.

An index-side retrieval layer for long-term memory. A query costs a table lookup: the library is cut into fixed 256-token segments, five pre-built tables describe each segment, four scoring channels read those tables with dense products, a fifth nominates neighbours over a fixed k-nearest-neighbour graph, and the candidate set is the union of all five per-segment top tens. Median query latency, over the 52 cells that record a warm-query time, is 0.570 ms against 0.98 ms for word-level scoring, 7.3 ms for the dense bi-encoder and 76.4 ms for the cross-encoder reranker, on the same host with the library already built.

## What is in this repository, and what is not

In: the retrieval layer's source, the evaluation harness, the analysis scripts named in every table
caption, the data manifests with per-file checksums, and the scripts that recompute each table.

Out: the exam corpora and the model weights. Both are third-party artifacts with their own licences;
`DATA.md` says where each comes from and how to obtain it. The archived result files that the papers'
tables are computed from are published separately (see `DATA.md`) because they total
4.59 GB, which is not a reasonable git checkout.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Two optional extras are needed only for the arms that use a dense encoder or a cross-encoder; they are
listed as comments in `requirements.txt`. Everything in the main results table runs on CPU except the
reader, which needs one GPU with at least 24 GB.

## Reproduce

The scripts read the data area at `../../06_data` relative to `reproduce/`, that is, a directory
named `06_data` next to this repository's root. Every script also takes `--data <dir>`, so the
archive can stay wherever it was unpacked and the flag can point at it.

```bash
python reproduce/check_data.py --data ./results   # verify every file in the data area by md5
python reproduce/tables.py                        # base table: reader x exam x method x budget
python reproduce/winloss.py                       # the eleven-row win/loss table of Section 4.1
python reproduce/latency.py                       # the Section 5 latency table, common-cell caliber
python reproduce/coverage.py                      # the Section 4.2 coverage table (--write also emits 06_data/tables/COVERAGE_EN.md)
```

`check_data.py` exits non-zero if any file listed in `CHECKSUMS.md5` is missing or altered, so a
reviewer can establish that the numbers came from these files in one command. `tables.py` prints the
completeness and main tables and writes `main_table.md` in the working directory. `winloss.py` prints the table whose
values are the ones printed in Section 4.1, on the primary metric the paper declares there.

Every script accepts `--data <dir>`, so the data area can stay where it was unpacked; without
the flag they read `./results`. `latency.py` prints the query-latency table of Section 5 on the
common-cell caliber -- the set of
cells where both this layer and the row in question record a warm-query time -- and reads only the
data area. It prints the size of that set with every row, because the field is not present in every
archived cell and a per-system median over unequal cell sets is not a comparison.

Scripts that produce the paper's other tables are not part of this repository. The paper documents
them at the level of individual source lines in its appendix, and that description is the checkable
artefact for those tables.

## Layout

```
.
├── README.md
├── LICENSE                 non-commercial research (code) and CC-BY-4.0 (text, data)
├── CITATION.cff
├── DATA.md                 where the data area is, its size, its checksums
├── LIMITATIONS.md          known boundaries and defects; read this before quoting a number
├── RELEASE_NOTES.md
├── requirements.txt
├── environment.yml
├── reproduce/
│   ├── README.md
│   ├── check_data.py
│   ├── tables.py
│   ├── winloss.py
│   └── latency.py

└── src/                    the layer and the evaluation harness
```

## Scope of the claims

The paper states what this artifact supports and what it does not. Two of those statements are worth
repeating here because they are easy to get wrong when a number is quoted out of context:

- Query cost excludes library construction and query encoding. Both are recorded per cell and
  reported separately; including them would compare a system that builds a library per question
  against baselines that build one per corpus.
- Four of the nine exams were designed to grade a long-context model handed the whole corpus.
  This artifact uses them at a retrieval budget. `LIMITATIONS.md` explains what that changes.

## Citing

See `CITATION.cff`. If you cite a specific table, cite the script that produced it as well; the
captions name it.
