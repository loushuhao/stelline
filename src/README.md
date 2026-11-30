# Source

This directory carries the Stelline v10 implementation: the retrieval layer that produced every number in
the paper, at the configuration the paper measures. It is shipped here because the appendix makes
mechanism claims by file and line range, and a claim that cannot be opened is not checkable.

| file | lines | what it is |
|---|--:|---|
| `lib65_v10.py` | 468 | the layer: index() cuts the library into fixed 256-token segments, builds the tables at ingest, and packs a budget |
| `v9max_graph.py` | 961 | the graph object: per-segment tables, four candidate channels, the diffusion step, the MaxSim readout, the fused score |
| `patch_five.py` | 153 | the five-table channel (positional tables), gated by `V10_FIVE` |
| `lib65_genrun.py` | 812 | the run harness: one JSON record per cell, with the configuration fingerprint |
| `lib65_metrics.py` | 97 | the answer-in-package metric (no threshold, no tokeniser split) |
| `lib65_reader_c.py` | 284 | the causal reader wrapper used by the perplexity instrument |
| `lib65_hipporag.py`, `lib65_hipporag2.py` | 182 / 211 | the graph-traversal control of Section 7.3 |

## What is not here, and why

- **Pretrained weights** (the encoder and the readers) and **exam corpora** are third-party assets with
  their own licences; several corpora are research-only. Obtain them from their official sources.
- **Machine-local assets** are referenced through environment variables, not absolute paths: the places
  where a path appears read `<DATA_ROOT>`, `<HOME>` or `os.environ[...]`. Set them to your own checkout.
- The archived per-cell records are the separate data area published as a HuggingFace dataset record; the
  scripts in `../reproduce/` read them, and `check_data.py` verifies them against their manifest first.

## Line numbers

The line numbers in the appendix were taken at the release commit and are regenerated from these files.
If you reflow a file, most of them stay valid because each reference is to a short region rather than to a
single line, but re-run the checks in `../reproduce/` before quoting one.
