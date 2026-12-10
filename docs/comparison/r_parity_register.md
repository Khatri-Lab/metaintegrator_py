# R Parity Register

This page lists every place where metaintegrator_py knowingly differs
from R MetaIntegrator, or knowingly copies a weakness of R.

The goal of the library is to give the same answers as R.
When it does not, you should be able to find out where, why, and how
much it matters.
Nothing on this page is a secret bug.
Each entry says what R does, what we do, the size of the effect, and
the test that keeps the behavior from changing by accident.

This page is about *our* differences from R.
Whether R itself is sound is a separate question with a stricter
evidence bar.
See [Potential Weaknesses in R](r_potential_weaknesses.md).

---

## The policy

We follow four steps, in this order.

1. **Inherit.** Match R, even when R is odd.
   A user who compares our result with an R result should see the same numbers.
2. **Document.** Every known difference gets an entry here.
   A difference that is not written down is a bug.
3. **Measure.** Give the size of the effect as a number, with a command
   anyone can run again.
   "Rare" and "small" are not measurements.
4. **Deviate deliberately.** Differ from R only for a stated reason.
   Count the effect in the output, keep a test that pins the behavior,
   and record the decision here.

The web app follows the same policy.
Its decision record is ADR 0019 in the web app repository.
That record also says which exported files each entry touches.

---

## Entries at a glance

| Id | Topic | Kind | Status |
|---|---|---|---|
| [REG-001](#reg-001-an-exact-zero-before-log2) | An exact zero before `log2` | Deliberate deviation | Decided: keep. Gene-level values now agree with R. |
| [REG-002](#reg-002-rs-rule-for-is-this-data-on-a-log-scale) | R's rule for "is this data on a log scale" | Copied R weakness | Decided: keep parity, warn the user. |
| [REG-003](#reg-003-the-probe-average-and-missing-values) | The probe average and missing values | Unplanned deviation | **Resolved in 0.12.0: now matches R.** |
| [REG-004](#reg-004-combat-batch-numbering) | ComBat batch numbering | Unplanned deviation | **Resolved in 1.0.1: now matches R.** |
| [REG-005](#reg-005-quantile-normalization-and-ties) | Quantile normalization and ties | Unplanned deviation | **Resolved in 1.0.2: now matches R.** |
| [REG-006](#reg-006-when-the-combat-solver-stops) | When the ComBat solver stops | Unplanned deviation | **Resolved in 1.0.1: now matches R.** |

---

## How to read an entry

| Field | Meaning |
|---|---|
| What R does | The behavior, with the R function that does it. |
| What we do | The behavior here, with the function that does it. |
| Why | The reason for the difference, or why we copy R. |
| How big | The measured effect, and the command that measures it. |
| Pinned by | The tests that fail if the behavior changes. |
| Reported upstream | Whether R's maintainers know, and how we would tell them. |
| Next step | What is left to decide or do. |

### Reporting to R's maintainers

The R maintainers do not use GitHub issues.
The package's `DESCRIPTION` file names a maintainer and has no
`BugReports` field.
So for every entry the field reads "no", with the report we would send.

A report would be an email to the maintainer listed in `DESCRIPTION`.
It would have a subject such as `MetaIntegrator: <short title>`, a
reproducible R snippet of ten lines or fewer, the R and package versions,
what R returns and what we expected, and a link to the entry.
Nothing has been sent yet.

---

## REG-001: An exact zero before log2

**Kind:** Deliberate deviation.

**What R does.**
`getGEOData()` takes `log2` of the whole matrix when the data is not on
a log scale.
`log2(0)` is `-Inf` in R [1].
The matrix keeps the `-Inf`.
`getSampleLevelGeneData()` later sets every value at or below zero to 1,
so `-Inf` ends up as 1 in gene-level values.

**What we do.**
`apply_r_log2()` turns an exact zero into a missing value (`NaN`) and
counts how many it changed.
The count is stored as `zero_values_set_missing` and is shown on the
web app's Results page and in `dataset_preprocessing.csv`.

**Why.**
`-Inf` breaks means, variances and effect sizes further down the
pipeline.
A missing value is skipped by pandas and numpy.
The library has always worked this way.

**How big.**
The difference exists only in datasets that are log2-transformed and
contain exact zeros.
It touches one cell per zero value.
We have not yet counted zeros in real GEO series.
The web app records the count for every run, so real numbers will
accumulate.
Since REG-003 was resolved, the difference no longer reaches gene-level
values: a zero makes the gene 1 in R (through `-Inf`) and here (through
a missing value).
It remains visible in a full "as analyzed" matrix, where a zero is an
empty cell here and `-Inf` in R.

**Pinned by.**

* `tests/parity/test_log_check_parity.py`: compares our matrix with R's
  own output cell by cell (to 1e-9). R's `-Inf` cells must be `NaN` here
  and nowhere else. The R results in the repository were made with
  R 4.5.2 and MetaIntegrator 2.1.3.
* `tests/preprocessing/test_log_scale.py::TestApplyRLog2::test_zeros_become_missing_and_are_counted`.
* `tests/parity/test_register_pins.py::TestReg001ZeroBecomesMissing`.
* `tests/parity/test_register_pins.py::TestReg003ProbeMeanKeepsMissing::test_a_zero_that_log2_made_missing_gives_one_like_r_s_minus_inf`: R's `-Inf` and our `NaN` both give 1.

**Reported upstream.** No.
We would not report it.
`log2(0)` is `-Inf` by definition, and R's later step turns it into 1 on
purpose.
The difference is ours, not a defect in R.

**Next step.**
None for gene-level values.
For the "as analyzed" matrix download (Phase B), write the empty cell
and say so in the caption.

---

## REG-002: R's rule for "is this data on a log scale"

**Kind:** Copied R weakness.

**What R does.**
`.GEM_log_check()` looks at one sample only: the first column that is
not constant and not all missing.
It compares three normal QQ plots of that column (values as they are,
`exp()` of them, and `log(abs(x) + 1e-5)`) and scores them [2].
A score of 0 or below means "already on a log scale".
If the check cannot be computed, R warns and leaves the data alone.

**What we do.**
`gem_log_check()` and `apply_r_log2()` are exact ports.
They reproduce every branch, including R's unused shift of negative
values.
The library's former rule ("log2 when the median is above 20") is kept
only as a comparison, so a change in behavior can be explained.

**Why.**
Parity.
A dataset must be treated the same way in Python and in R.
We copy the weakness on purpose, and the web app warns the user when R's
rule and the median rule disagree.

**How big.**
The rule is sensitive to the shape of one sample.
Raw intensities with a low median and a narrow spread can look
"normal enough" to pass as log values.
The table shows how often R's rule wrongly leaves simulated raw
lognormal intensities untransformed.
Each row has 40 simulated matrices.

| Typical intensity | Values per sample | R leaves raw data as is | Former median rule would transform |
|---|---|---|---|
| about 1,100 | 500 | 34 of 40 | 40 of 40 |
| about 3,000 | 500 | 4 of 40 | 40 of 40 |
| about 3,000 | 20,000 | 0 of 40 | 40 of 40 |
| about 22,000 | 20,000 | 0 of 40 | 40 of 40 |

Measured on 2026-10-20 with a fixed random seed:

```sh
python tests/parity/measurements/measure_register_effects.py fragility
```

These are simulated data.
How often real series fall into the risky zone is not measured.
The web app's yellow warning box marks each real dataset where the two
rules disagree, so the cases will be found when they happen.

**Pinned by.**

* `tests/parity/test_log_check_parity.py`: ten fixed inputs, with R's
  decision, branch, score and correlations.
  The decision must match exactly.
* `tests/parity/test_register_pins.py::TestReg002RLog2Rule`: low raw
  intensities pass as log values; the same shape at higher intensity is
  transformed; only the first usable sample decides.

**Reported upstream.** No.
We would report it as a suggestion, not a bug.
The email would say that `.GEM_log_check()` reads one sample, include
the QQ scores for a raw-intensity matrix that R leaves untransformed,
and suggest checking several samples or a robust summary of the matrix.

**Next step.**
Keep parity and the warning.
Offer a "force log2" or "keep as is" override in the web app only if
scientists ask for it.
It would need its own decision record.

---

## REG-003: The probe average and missing values

**Kind:** Unplanned deviation, found on 2026-10-20 while designing the
signature export. **Resolved on 2026-10-22: the library now matches R.**

**What R does.**
In `R/getSampleLevelGeneData.R`, `.extractDataFromGEM()` calls
`.summarizeSplit()`, which averages the probes of a gene with
`colMeans()` and no `na.rm` [3].
One missing (or `-Inf`) probe value makes the gene value missing (or
`-Inf`) for that sample.
`getSampleLevelGeneData()` then runs `.replaceValues()` (at or below
zero becomes 1), `.replaceNaNs()` and `.replaceNAs()` (missing becomes 1).
So a gene with a missing probe value gets **1** in that sample.
The separate replace steps show that this is intended.

**What we did before 0.12.0.**
Both library copies of the function averaged with pandas, which skips
missing values [4]:

* `metaintegrator/coconut_integration.py`, `SampleLevelGeneExtractor._extract_data_from_gem()`
  (used by the web app's signature export) with `groupby("keys").mean()`.
* `metaintegrator/sample_level_gene_data.py`, `SampleLevelGeneDataProcessor._summarize_split()`
  (used by `score_calculation.py`) with `.mean(axis=0)`.

A gene with probes `[missing, 8]` got **8**, where R gives **1**.

**What we do now.**
Both copies keep the missing value in the average, so the gene becomes
missing and then 1, as in R.
A zero that the log2 step turned into a missing value (REG-001) now
gives 1 as well, the same as R's `-Inf`.

**Why.**
Not a decision at first.
The docstring said the code mirrors R, and nobody had compared the two
on missing probe values.
After it was found, the project owner decided to match R, in line with
the policy of this page.

**How big (the old difference).**
A cell changed only when the gene has two or more probes and at least
one of them is missing, or is an exact zero in a log2-transformed
dataset, in that sample.
Simulated raw data, 200 genes with 3 probes each and 100 samples
(20,000 gene cells), with some exact zeros set at random:

| Share of probe values that are zero | Zero values | Cells that changed | Share of cells |
|---|---|---|---|
| 0 | 0 | 0 | 0.00% |
| 0.01% | 9 | 9 | 0.04% |
| 0.1% | 53 | 53 | 0.27% |
| 1% | 655 | 646 | 3.23% |

```sh
python tests/parity/measurements/measure_register_effects.py signature-cells
```

The column "differ from R" in the tool's output is 0 in every row.
That column is the parity check.
It models R from its source and has not been compared with a live R
session; see the R snippet below.

On your own data (raw probe matrix and a probe-to-gene table), the tool
tells you how many gene cells a run made before 0.12.0 would change:

```sh
python tests/parity/measurements/measure_register_effects.py signature-cells \
    --expr raw_matrix.csv --keys probe_to_gene.csv --genes IFI27,CD3E
```

The table is simulated.
**The share on real series is not measured yet.**

**What it touches.**
Every value built by these functions: the signature expression export
in the web app (`signature_gene_expression.csv`), and the library's
score calculation, which goes through `SampleLevelGeneDataProcessor`.
Runs finished before this change keep the values they were computed
with.
The `value_rule` stored with such a run says that a missing probe value
was skipped.
New runs state the R rule.
Re-running a signature optimization on an old run can give slightly
different scores in the affected cells.

**To confirm the R side.**
Run this once in R and write the result here:

```r
library(MetaIntegrator)
expr <- as.matrix(data.frame(s1 = c(NA, 8, 5), s2 = c(6, 8, 5),
                             row.names = c("p1", "p2", "p3")))
getSampleLevelGeneData(list(expr = expr, keys = c("A", "A", "B")), c("A", "B"))
# From the source we expect gene A, sample s1 = 1, and this library agrees.
```

**Pinned by.**
`tests/parity/test_register_pins.py::TestReg003ProbeMeanKeepsMissing`.
It runs against both library copies of the function.
If it fails, a missing probe value is being skipped again.

**Reported upstream.** No.
We would not report it.
R's behavior is intended (see the replace steps).
The difference was ours, and it is fixed.

**Next step.**
Run the R snippet once.
Optionally, run the measurement tool on two or three real series to see
how many cells in old runs were affected.

---

## REG-004: ComBat batch numbering

**Kind:** Unplanned deviation, found on 2026-12-02 when a run by platform
returned no genes. **Resolved in 1.0.1: the library now matches R.**

**What R does.**
In `R/COCONUT.R`, `.ComBatGetParamsNoCov()` and
`.ComBatApplyParamsNoCov()` both call `as.factor(batch)` [6].
The design matrix comes from `model.matrix(~-1 + batch)`, and the list of
samples per batch comes from `levels(batch)`.
Both follow the factor levels, which are sorted.
So in both steps, parameter row `j` belongs to the `j`-th sorted batch.
By study, R's batch labels are integers, so they sort as numbers.

**What we did before 1.0.1.**
`_combat_get_params_no_cov()` in `coconut/coconut.py` used two orders.
The design matrix came from `pd.get_dummies()`, which sorts the names.
The batch index lists came from `unique()`, which keeps the order of first
appearance.
The OLS fit gave its batch rows in sorted order.
The empirical Bayes step and the final adjustment read them in order of
first appearance.
The grand mean mixed the two orders as well.
`_combat_apply_params_no_cov()` then paired the stored rows with the
batches in order of first appearance in the disease samples.
The check between the two steps compared sorted lists, so it could not see
any of this.

When the names sorted in the order the samples arrived, the two orders
agreed and the result was right.
When they did not, each batch got the effect of another batch.
By platform, this happened for example with `GPL6244` listed before
`GPL570`.
By study, the labels are the strings `"0"`, `"1"` and so on.
With 11 or more datasets, `"10"` sorts before `"2"`, so the default mode
was affected too.

**What we do now.**
One helper, `_batch_classes()`, returns the sorted batch names.
The get step, the apply step, the design matrix and the check between the
two steps all use it.
The design matrix is built from those names, not with `pd.get_dummies()`.
A guard, `_check_batch_numbering()`, checks that each design column flags
exactly the samples in the matching index list.

String sorting differs from R's numeric sorting of study labels (`"10"`
before `"2"`).
That does not matter.
ComBat estimates each batch on its own, so any fixed order gives the same
corrected values.
What matters is that every step uses the same order.

**Why.**
Not a decision.
The code was meant to mirror R, and its test data used batch names that
already sorted in order of appearance.
After it was found, it was fixed to match R, in line with the policy of
this page.

**How big (the old difference).**
On real data, a run by platform on two datasets returned 0 genes with the
`GPL6244` dataset listed first, and 591 genes with the same two datasets in
the other order.

On synthetic data with 11 batches and a raw spread of batch means of 4.0,
the spread after correction was 1.666 with labels `"0"` to `"10"`.
With zero-padded labels (`"00"` to `"10"`), which sort in order of
appearance, it was 0.004.
The tests below use the same kind of synthetic data.

Results did not change when the batch names already sorted in the order of
the datasets.
That covers every run by study with 10 datasets or fewer.
For those inputs, the old and the new code give identical values.

**What it touches.**
Every COCONUT run by platform whose platform names do not sort in dataset
order, and every run by study with 11 or more datasets.
That includes the web app, which allows up to 20 datasets per run.
Runs finished before this change keep the values they were computed with.
Re-running one of them can give different values, and a different number
of genes.

**Pinned by.**
`tests/coconut/test_coconut.py::TestComBatchOrder`.
It checks that the batch names do not change the result, that the batch
effect is removed when the first batch sorts last, that 11 unpadded labels
give the same result as padded ones, and that the disease samples can
arrive in a different order than the controls.
Two tests run `coconut()` end to end, by platform with `GPL6244` first and
by study with 11 datasets.
Other tests cover the guard and the error message.
If one of the first six tests fails, the batch order matters again.

`tests/parity/test_coconut_parity.py` compares the corrected values and
`gamma_star` with R COCONUT itself.
Its cases include 11 studies, platforms out of order, `GPL96` with
`GPL570`, and a dataset without controls.

**Reported upstream.** No.
We would not report it.
R numbers the batches correctly.
The difference was ours, and it is fixed.

**Next step.**
Commit R's results for `tests/parity/test_coconut_parity.py`, so the
comparison with R COCONUT runs on every test run.

---

## REG-005: Quantile normalization and ties

**Kind:** Unplanned deviation, found while preparing the COCONUT parity
test. **Resolved in 1.0.2: the library now matches R.**

**What R does.**
With `byPlatform = TRUE`, R COCONUT's `.CombatCustom()` quantile
normalizes the datasets of each platform together with
`limma::normalizeQuantiles()` [7].
Its default is `ties = TRUE`.
Tied values in a sample share one rank, and get the same normalized
value.
That value is the reference distribution, interpolated at the average
rank of the tied values.
For two tied values, it is the average of the two quantiles they cover.
For three, it is the middle one.

**What we did before 1.0.2.**
`_apply_quantile_normalization()` in `coconut/coconut.py` ranked with
`rank(method="first")`.
Tied values got distinct ranks in order of appearance, so they got
different normalized values.

**What we do now.**
`_quantile_normalize_block()` ranks ties with their average rank.
It then interpolates the mean of each sorted rank at that rank, as
limma does.
Tied values get one shared value.
Without ties, the result is the same as before.

A platform block with missing values (`NaN`) keeps the old rule.
limma has its own rule for missing values, and it is not copied here.
In practice the block has none, because the gene-level values that were
missing are set to 1 before COCONUT runs (REG-003).

**Why.**
Parity, the first step of the policy.
The port did not copy limma's tie rule, and nobody had compared the two
on tied data until the COCONUT parity test existed.
Matching R builds trust for users who compare the two versions.

**How big (the old difference).**
Only runs by platform are affected, because only they use quantile
normalization.
Within those, only samples with tied values change.
Ties are rare in log-scale values with many decimals.
They are common when values are stored with few decimals, or when many
values sit at the same floor.

On the synthetic case `platform_ties` (3 datasets, 100 genes each, values
rounded to one decimal), the old rule differed from R by up to 0.373 in
the corrected values (7.6% relative, dataset 1 disease samples).
`gamma_star` differed by up to 0.340 (7.8% relative).
With the new rule, the largest difference to R over all seven comparisons
is 9.8e-15 (5.6e-15 relative).
Tie handling was the only cause.

These numbers come from a synthetic case.
They show that the rule is the cause. They do not show how large the
effect is on real series.

**How big on real series.**
Measured on 2026-12-10 with `export-gene-level` and `quantile-ties`, one
series on each of three platforms: GSE39088 (GPL570), GSE50635 (GPL6244)
and GSE100163 (GPL6884), 13,623 genes that all three have.
Control samples and disease samples are separate rows, as COCONUT
normalizes them in two steps.
"Tied" is the share of values that share their value with another gene in
the same sample. "Changed" is the share of values that differ by more
than 1e-8 between the old rule and the new one.

| Platform | Group | Samples | Tied | Changed | Largest absolute | Largest relative |
|----------|-------|--------:|-----:|--------:|-----------------:|-----------------:|
| GPL570 | control | 64 | 50.7% | 12.7% | 1.66 | 1.66 |
| GPL570 | disease | 78 | 49.6% | 29.2% | 0.85 | 0.85 |
| GPL6244 | control | 16 | 1.12% | 1.04% | 5.1e-3 | 2.0e-3 |
| GPL6244 | disease | 33 | 1.22% | 1.12% | 6.6e-3 | 2.5e-3 |
| GPL6884 | control | 14 | 0.54% | 0.54% | 5.2e-4 | 5.9e-5 |
| GPL6884 | disease | 55 | 0.55% | 0.55% | 4.7e-4 | 5.1e-5 |

* **GPL6244 and GPL6884: ordinary rounding ties.**
  About 1% or less of the values tie, almost every tied value changes, and
  the largest relative difference is 2.5e-3 or less.
* **GPL570 (GSE39088): large tie blocks.**
  In every sample profiled, 43% to 54% of the genes have exactly 1.0.
  The overall median is 1.0 and the range is 0 to 8.7 (control) or 6.3
  (disease), where the other two series are on the usual log2 scale.
  A gene value that is missing, `-Inf`, or at or below zero is set to 1
  before COCONUT runs, as in R (REG-003), so these are placeholders.
  The old rule gave the genes in such a block different values, between
  the quantiles that the block covers. The new rule gives them one.
  The two rules agree in the middle of a block, where every sample has a 1
  at the same rank, and differ at its edges.
  This is why only 12.7% (control) and 29.2% (disease) of the values
  changed, though half are tied.
  The largest absolute and relative differences are equal because the
  affected values are about 1.
* **What the 1s look like.**
  No gene is at 1 in every sample.
  For 97% of the genes (controls) and 99% (disease samples), the gene is at
  1 in between a quarter and three quarters of its samples.
  Which samples they are is almost unrelated from gene to gene (the mean
  correlation of the "is 1" pattern between two samples is 0.03 or less).
  Of the values that are not 1, 98% (controls) and 97% (disease) are below
  1, with a median of 0.15 and 0.18.
  This is the shape of values centered on zero, such as log ratios, after
  everything at or below zero was set to 1.
  It is not the shape of missing probes, which would hit the same genes in
  every sample, and not the shape of log2 intensities, as in the other two
  series (about 2 to 16, with no value at 1).
* **Not confirmed:** what GSE39088's values are.
  The GEO abstract describes a placebo-controlled trial of an interferon
  kinoid in patients with SLE.
  The processing of the values was not read, because the series matrix was
  not available for this measurement.
  Counting the values at or below zero in the raw series matrix would
  settle it.

Each platform in this measurement holds one series.
A platform with several series is one block in COCONUT, and the result
can differ.

**What it changes in a run (old tag against new).**
The same three series were run through COCONUT by platform with the code of
1.0.1 and with the fix (`old_vs_new_tag.py`, results from 2026-12-10).
With the old rule forced on, the new code reproduces 1.0.1 to 3e-14, so the
tie rule is the only difference.

* **Every platform's values move.**
  ComBat estimates its parameters from all platforms together, so a change
  in one platform changes the others.
  The mean absolute change of a corrected value is 0.012 to 0.015, and the
  largest is 0.5 to 1.4.
* **GPL570 causes it.**
  With the new rule on GPL570 only, the largest change is 1.40.
  On GPL6244 only it is 0.016, and on GPL6884 only it is 0.0013.
* **The contrast inside one series barely moves, except for GSE39088.**
  The largest change in the disease-versus-control effect size (Hedges g) is
  0.46 for GSE39088, 0.003 for GSE50635 and 0.0003 for GSE100163.
* **A signature-like gene set changes by about 6%.**
  On the merged corrected data, which is what the web app analyses, the rank
  correlation of g is 0.996 and 97 and 91 of the top 100 up and down genes
  are the same.
  The genes with FDR below 0.05 are 1527 with the old rule and 1514 with the
  new one, and 1473 are in both (overlap 94%).
  With an effect size of at least 0.5 added, the sets are 427 and 418, with
  401 in both (overlap 90%).
  This is a proxy: the meta-analysis, filter and gene search stages were not
  run.

**What it touches.**
Runs by platform, for samples with tied values.
Corrected values and `gamma_star` change.
The change is small for series with ordinary rounding ties, and can reach
more than one log2 unit for a series where many values were replaced by 1.
Runs by study do not change.
Runs by platform without ties do not change.

**Pinned by.**

* `tests/parity/test_coconut_parity.py`, case `platform_ties`.
  It is now a normal test, at `rtol = 1e-8` and `atol = 1e-10`.
* `tests/coconut/test_coconut.py::TestQuantileNormalizationTies`:
  hand-checked answers for a tie group of three and of two, shared values
  inside a tie group, platforms that do not mix, one gene, and a block
  with missing values.
* `tests/parity/test_measure_quantile_ties.py` and
  `tests/parity/test_measure_export_gene_level.py`: the measurement tool
  below.

**Reported upstream.** No.
We would not report it.
limma's rule is documented and intended.
The difference was ours.

**Next step.**
Measure two or three real series by platform.
The tool makes the input files for you.
Write a pipeline config with the series (the `datasets` and `labeling`
sections, as for `python -m src meta_analysis`), then run:

```bash
python tests/parity/measurements/measure_register_effects.py export-gene-level \
    --config my_config.yaml --output-dir gene_level
```

It downloads the series, labels the samples, and writes the gene-level
values that go into COCONUT: one control file and one disease file for
each series, with the genes that every series has.
COCONUT normalizes the controls and the disease samples in two steps, so
they are measured in two runs.
The tool prints both commands, ready to run.
They look like this:

```bash
python tests/parity/measurements/measure_register_effects.py quantile-ties \
    --series GSE50635_GPL6244_control=GPL6244=gene_level/GSE50635_GPL6244_control.csv \
    --series GSE39088_GPL6244_control=GPL6244=gene_level/GSE39088_GPL6244_control.csv
```

If you already have gene-level files, write the same `--series` lines
yourself.
The tool prints the share of tied values, and the largest absolute and
relative difference between the old rule and the new one, for each
platform.
It adds a callout when a difference is above `--threshold` (default 1e-8).
Three series were measured on 2026-12-10 (see "How big on real series").
Measure more series the same way, and add rows to the table.

Open: confirm what GSE39088's values are, by counting the values at or
below zero in the raw series matrix.
If they are log ratios or centered values, the series does not belong in a
COCONUT run with log2 intensities, and the web app could warn when a large
share of a series' values is replaced by 1.
That would need its own decision record. It is in the web app's backlog.

---

## REG-006: When the ComBat solver stops

**Kind:** Unplanned deviation, found on 2026-12-07 while writing the
COCONUT parity test. **Resolved in 1.0.1: the library now matches R.**

**What R does.**
In `R/COCONUT.R`, `.sva.it.sol()` updates gamma and delta until

```r
change <- max(abs(g.new - g.old) / g.old, abs(d.new - d.old) / d.old)
```

is at or below `itConv` (1e-4 by default) [6].
R COCONUT marks the function as taken from `sva:::it.sol`.
The change is divided by the old value **with its sign**.
A gene with a negative gamma gives a negative ratio, so it never keeps
the solver going.

**What we did before 1.0.1.**
`_calculate_convergence()` in `coconut/coconut.py` divided by
`abs(g_old)`.
Genes with a negative gamma then counted like the others.
On some inputs the solver ran more iterations than R, and the shrunken
estimates (`gamma_star`, `delta_star`) and the corrected values were a
little different.

**What we do now.**
`_calculate_convergence()` divides by the signed old value, as R does.
The guard for an old value at zero stays.
R would divide by zero there.

**Why.**
Parity, the first step of the policy.
R's rule is odd: genes with a negative gamma can stop less converged
than the others.
We copy it so that a user who compares results with R sees the same
numbers.

**How big (the old difference).**
The solver stops at the same iteration in most cases, and then the
results agree to about 1e-14.
When it stops at a different iteration, they differ by about the size
of the last step.
In a numpy model of R's solver, the case `study_11` of the parity test
differed by up to 2e-5 in the corrected values and in `gamma_star`.
The other six cases agreed to about 1e-14.
These numbers come from the model, not from R.
The parity test checks the same thing against R once R's results are
committed.

**What it touches.**
Every COCONUT run with the parametric prior (`par_prior=True`, the
default).
Values change only when the iteration count changes, and then by about
1e-5.
The non-parametric prior uses another solver and does not change.

**Pinned by.**

* `tests/coconut/test_coconut.py::TestSolverStoppingRuleMatchesR`:
  a large change of a negative gamma does not count, a positive one
  counts by its relative change, and a zero gamma counts by its absolute
  change.
* `tests/parity/test_coconut_parity.py`, case `study_11`.

**Reported upstream.** No.
We would report it as a suggestion, not a bug.
The email would show a gene with a negative gamma that is still moving
when the solver stops, and suggest dividing by `abs(g.old)`.
The same rule is in `sva`, so that is where a change would start.

**Next step.**
Confirm the case `study_11` against R once R's results are committed.

---

## Adding an entry

1. Copy an entry above and give it the next number.
2. Fill in every field.
   If a number is not measured, say so in the entry. Do not guess.
3. Add a test that pins the behavior and name it in "Pinned by".
4. Add a row to the table at the top.
5. Add a line to the release notes.

---

## References

1. R documentation, `log`: logarithms and exponentials. https://www.stat.ethz.ch/R-manual/R-devel/library/base/html/Log.html
2. R MetaIntegrator source, `R/getGEOData.R`: `getGEOData()` and `.GEM_log_check()`. The package description points to the method paper at http://biorxiv.org/content/early/2016/08/25/071514.
3. R documentation, `colSums` and `colMeans` (the `na.rm` argument defaults to `FALSE`). https://search.r-project.org/R/refmans/base/html/colSums.html
   R MetaIntegrator source, `R/getSampleLevelGeneData.R`.
4. pandas documentation, `DataFrameGroupBy.mean`. https://pandas.pydata.org/docs/reference/api/pandas.core.groupby.DataFrameGroupBy.mean.html
5. R documentation, `qqnorm` and `ppoints` (used by the log-scale rule). https://stat.ethz.ch/R-manual/R-devel/library/stats/html/qqnorm.html
6. R COCONUT source, `R/COCONUT.R`: `.ComBatGetParamsNoCov()`, `.ComBatApplyParamsNoCov()`, `.CombatCustom()` and `.sva.it.sol()`. https://CRAN.R-project.org/package=COCONUT
7. limma documentation, `normalizeQuantiles` (the `ties` argument). https://bioconductor.org/packages/limma/
