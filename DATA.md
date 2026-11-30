# The data area

Archived result files live in a separate data area because they total 4.59 GB.

- files: **2957**
- bytes: **4589904853** (the md5 list covers 2,954 of them; the other three are the manifests)
- the dataset card: `README.md`, which is not counted in the two numbers above
- on disk: 2,958 files, the card being the one that `MANIFEST.json` does not count
- manifest: `MANIFEST.json` (one record per file: md5, bytes, row count, and the provenance fields the file itself carries: configuration, code fingerprint, reader, tokeniser, library cap, budget, pack budget, machine, timestamp)
- checksums: `CHECKSUMS.md5`
- human-readable provenance: `PROVENANCE.md`
- the records keep the runner identifier and the data root as they were at generation time; they are provenance, not labels, and are not rewritten

## Verification

```bash
python reproduce/check_data.py --data /path/to/06_data
```

## Third-party corpora and weights

Not redistributed here. Each exam corpus and each pretrained model retains its own licence; several corpora are research-only. Obtain them from their official sources and cite the original papers, which the manuscript references.
