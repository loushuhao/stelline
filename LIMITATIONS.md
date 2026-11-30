# Known boundaries and defects

This file exists so that a reader who quotes a number from the paper can find out what it does not
mean. Each entry is something we found, not something we anticipate.

## 1. Four exams are used off-label

RULER, InfiniteBench, HELMET and BABILong were designed to grade a long-context model handed the whole
corpus. InfiniteBench in particular was designed so that returning a few passages is *not* sufficient.
This artifact uses all four at a retrieval budget: a package of at most *B* tokens goes to the reader.
The native reading and ours do not measure the same thing. InfiniteBench's widest-budget cell is
reported as a negative result for that reason.

Scope and closure. It touches the absolute accuracy on those four exams and nothing else: the packing and coverage claims are computed on the same cells but do not depend on the reader's native protocol, which is why the retired-baseline comparisons in Section 4.1 keep their sign. Closing it means running all four exams the way they were designed (whole corpus, no package), which is a different experiment from this one and is not run here.

## 2. Two ceiling instruments exist and they are not interchangeable

One instrument injects the gold span; the other returns the whole library. On 29 of 36 exam-by-budget
cells the gold-injected value is *lower* than the whole-library value, sometimes by a factor of thirty.
For a 124M-parameter reader that was never instruction-tuned, stripping the context down to the answer
removes what the reader needs to produce the answer in the expected form. The gold-injected number is
therefore not an upper bound on accuracy from a budget-limited package, and a ratio against it is not
a fraction of anything. The companion theory paper states the precondition this violates.

Scope and closure. It touches every statement that compares a budget-limited package against the whole library, which is the ceiling column of Section 4.9 and any ratio computed from it. Closing it needs a ceiling instrument that holds the answer's surface form fixed while varying what surrounds it; that instrument is not built here, so the two ceiling numbers are reported separately and a ratio between them is not read as a fraction.

## 3. The judges degenerate on Chinese

The content-word extractor splits on whitespace. Chinese has none, so a sentence becomes a single
token and content-word matching requires the whole run to match. On InfiniteBench's Chinese subset the
containment judge (0.0476) falls *below* the accuracy judge (0.1323), which is impossible under a valid
judge because answering correctly entails the answer having been returned. A character-bigram judge is
reported as an additional column for Chinese; the containment judge is not used there. Rescoring needs
no forward passes because the prediction and the truncated gold are already stored.

Scope and closure. It touches the Chinese rows: the paired Chinese test of Section 6 and every Chinese cell in the tables. Closing it needs a content-word extractor that knows about word boundaries in languages without spaces; that is a code change and it is not made here. The character-bigram judge stands in meanwhile, and it is reported as an additional column rather than replacing the judge it corrects.

## 4. Query cost excludes two real costs

Library construction and query encoding are measured and reported separately. The layer builds one
library per question in this protocol, which is a property of the protocol rather than of the layer,
and the numbers in the latency table are for the interval from an issued query to a returned package
with both of those already paid. Any comparison against a system that amortises index construction
across questions must add those back.

Scope and closure. It touches every latency ratio in Section 4.8 against a system that builds one index per corpus, and it does not touch the accuracy tables, which do not read time at all. Closing it means a baseline run at a fixed corpus and a fixed set of questions so that construction cost is paid once; that run is not in this artifact.

## 5. Package size is bounded by the reader's attention, not by its input limit

On 82 InfiniteBench questions a 512-token package lowers the gold answer's negative log-likelihood by
4.06 nats for a reader with a 512-token attention window, while a 4,096-token package raises it by
0.97 nats, unanimously across the 82 questions. The widest budgets in the grid therefore measure how
far past the reader's precise window the package extends, not the quality of the ranking. The cells
are kept and labelled.

Scope and closure. It touches the reading of the two widest budgets and the finding that more context is worse: what that measures is the distance between the package and the reader's precise window, not the quality of the ranking. Closing it needs a reader whose attention covers the widest budget (a different checkpoint, not a different experiment), and until then those cells stay in the table with the label attached.

## 6. Two rows of the grid are our own constructions

The proximity weighting and the sentence-window packing are ours and are labelled as such in every
table. The sentence-window construction itself is a named technique in shipping retrieval frameworks;
what is ours is the scheduling of it against a token budget, not the idea.

Scope and closure. It touches no result: both rows are marked as ours in every table they appear in, and the comparison against them is a comparison against our own construction. Closing it is a presentation question (a separate column naming the two rows as ours) rather than an experiment.

## 7. A per-exam mean hides conflicting subsets

On RULER the layer wins multi-key needle retrieval by wide margins and loses multi-query retrieval
almost entirely; a hundred questions out of 1,300 flip the exam-level sign. Exam-level means are the
numbers that get quoted and the subset numbers are the ones that say what the layer is for.

Scope and closure. It touches every exam-level mean, including the abstract's count of exams on which a given constraint binds. Closing it means reporting the subset split alongside the mean for the other eight exams, as Section 4.6 already does for RULER; that is open, and named here so that a reader can find which means are known to be hiding a sign flip.

## 8. Unverified citations

Four references the manuscript needs are not in its bibliography yet: the originals for
pseudo-relevance feedback, the specific form of second-round expansion, maximal marginal relevance,
and the BM25 root paper. Rather than reconstruct them from memory the draft names them as
citations-to-add. Do not read a missing citation as a claim of priority.

Scope and closure. It touches the priority framing around four specific ideas and no number in the paper. Closing it is a bibliography pass against the originals rather than an experiment, and it is left open on purpose: reconstructing a citation from memory is the failure this entry exists to avoid.

## 9. The latency grid was not run on one host

Every result file carries the identifier of the container its runner executed in. Grouping the
paper's 52 warm-query cells by that field gives 10 containers on 9 instances, and of the 572
cell-level pairs between this layer and a baseline only 22 were produced in the same container. The
per-system medians in Section 4.8 are therefore medians over cells rather than matched pairs, and a
ratio between two systems carries a container difference unless the pair is one of those 22.

Where the pair is matched the comparison is controlled, and Section 4.8 reports it: the layer is
faster on all eight BM25L pairs (1.06 to 2.12); the truncation control costs 0.02 to 0.08 of the
layer's time; and the five BM25+ pairs do not reproduce the table's 1.76, sitting between 0.79 and
1.85 with a median of 0.87, so that row should be read as uncontrolled. There is no same-container
pair at all for the dense bi-encoder, the fusion or the cross-encoder: their direction is not in
doubt, because they score densely, but their magnitudes are not controlled measurements.

This was found while auditing the draft against its own archive. An earlier draft said the timing was
taken on one host, which the archive does not support; the claim is corrected in Section 4.8 and in
Appendix B rather than dropped, because the direction survives and only the precision does not.
The field that makes the check possible (`machine`) is present in every record, and
`results/ANA_LAT_HOST.json` in the artifact is the grouping, produced by `x_lat_host.py`.

Scope and closure. It touches the precision of the latency ratios in Section 4.8, not their direction: the same-container pairs put the layer ahead on all eight BM25L pairs and behind on none. Closing it means re-running the grid inside one container, which the archive cannot do retroactively; the controlled subset is reported instead of a corrected number.

## 10. The coverage means in Section 4.2 were not reproducible

Earlier drafts printed seven mean-coverage values: 0.6347 to 0.6469 for the lexical family, 0.5245
for the dense bi-encoder, 0.5730 for the cross-encoder and 0.5954 for the lexical-dense fusion.
Re-deriving them from the archived coverage runs does not reproduce those numbers under any
aggregation we tried (per question, per cell, per exam, over the full grid or over subsets of it),
and the cell set and denominator behind them were not preserved with the release.

Section 4.2 now quotes what the archive does support: mean `cover_strict` over the 32 (exam, budget)
cells that this layer and all eight baselines record, each cell averaged over its questions and then
the cells averaged. That gives 0.7098 to 0.7265 for the lexical family, 0.6034 for the dense
bi-encoder, 0.6517 for the cross-encoder and 0.6765 for the fusion, with this layer at 0.7428.
`reproduce/coverage.py` regenerates the table from `06_data/coverage/COV_runs.tgz`, and
`06_data/tables/COVERAGE_EN.md` states the field and the cell count. The ordering is the same under
either set of numbers, which is what the section's argument rests on.
