# Contributing, and the two rules that are not negotiable

Contributions are welcome, including corrections to the numbers. Two conventions are enforced because
violating either produces results that look fine and are not.

## 1. No subsampling, no metric substitution, no cell selection

Every cell in a table is a full-question-set run. Sharding is by question rotation and the union of
the shards must equal the full set with an empty intersection. A number computed on a subset is
labelled as a subset in its own caption, and no subset number appears in a table of full-set numbers.

If you change the judge, you report both judges. If you change the budget, you report both budgets.
Not doing so is the failure mode the companion theory paper catalogues.

## 2. Every published number names its producing script

Table captions name a script. That script must recompute the table from the archived results without
manual intervention. A pull request that adds a number without a script, or a script that reads a
number typed into the manuscript, will be asked to change.

## Practical conventions

- Latencies in milliseconds, medians over per-cell medians, and the definition of the interval
  stated in the caption: from issued query to returned package, excluding library construction and
  query encoding.
- A cell whose package is the whole library is marked ⊤ and is excluded from claims about ranking.
- Anything that could be read as "method X does not work" must first rule out wiring, encoding and
  trigger rate. Three of the defects in `LIMITATIONS.md` were found that way and two of them had been
  read as method failures for hours.

## Reporting a problem

Open an issue with the cell identifier, the file name from the data area, and the md5 recorded in
`CHECKSUMS.md5`. With those three, a discrepancy is reproducible.
