# Release notes

## 1.0.0 (2026-11-21)

First release of the artifact accompanying the paper. Contents:

- The archived results every number in the paper is computed from, and the scripts under
  `reproduce/` that verify and re-derive them.
- Manifests for 2,957 archived result files (4.59 GB) with per-file md5. Every file
  carries its own provenance inline.
- `reproduce/check_data.py`, which verifies the data area by checksum and exits non-zero on any
  mismatch.
- `LIMITATIONS.md`, listing ten boundaries and defects found during the work. Three of them were
  defects in our own measurement code, and two of those had been read as properties of a method.

### What changed relative to the earlier draft

The earlier draft of this work was withdrawn from circulation. It reported a system advantage that
turned out to be an artefact of truncating each exam's library to the value of the "window": on one
exam the same system scored 0.0372 with the library cut to 1,280 tokens and 0.4675 without the cut, a
factor of 12.6 with an identical package size, and the truncation decided answers before any method
ran. With ingestion unconditional the reference systems recover most of the apparent gap. Every table
in this release is computed under the corrected protocol.

A second correction concerns the budget axis. The widest budgets were first reported as showing that
more context is worse. They were showing that a package longer than the reader's attention window puts
its most relevant material where the reader cannot use it. `LIMITATIONS.md` §5 has the numbers.

### Not in this release

Exam corpora and model weights, both third-party. `DATA.md` names the sources and licences.
