"""Measure how large the known differences from R are (R parity register).

The register in ``docs/comparison/r_parity_register.md`` lists each place
where this library knowingly differs from R MetaIntegrator. This script
puts numbers on three of them, so a decision about each one rests on
data and not on a guess. It is a tool, not a test: pytest does not
collect it, and it prints a report.

Commands (run from the repository root)::

    python tests/parity/measurements/measure_register_effects.py fragility
    python tests/parity/measurements/measure_register_effects.py unused-shift
    python tests/parity/measurements/measure_register_effects.py signature-cells
    python tests/parity/measurements/measure_register_effects.py signature-cells \\
        --expr raw_matrix.csv --keys probe_to_gene.csv --genes IFI27,CD3E
    python tests/parity/measurements/measure_register_effects.py quantile-ties
    python tests/parity/measurements/measure_register_effects.py quantile-ties \\
        --series GSE_A=GPL570=a_genes.csv --series GSE_B=GPL570=b_genes.csv
    python tests/parity/measurements/measure_register_effects.py export-gene-level \\
        --config my_config.yaml --output-dir gene_level

``unused-shift`` (weaknesses page, W-02) counts how often R's log-scale
decision would flip if the shift that ``.GEM_log_check()`` computes for
negative values were really used. R computes the shift and then ignores it.

``fragility`` (REG-002) draws raw-intensity matrices and counts how often
R's own log-scale rule wrongly says "already log scale". Raw intensities
that R leaves untransformed are the risk.

``signature-cells`` (REG-001 and REG-003) works on a raw (not yet
log2-transformed) matrix and needs no R. The R side is modeled from R's
source: R turns a zero into ``-Inf`` on ``log2``, averages a gene's probes
with ``colMeans()`` (no ``na.rm``), then sets values at or below zero, and
missing values, to 1. It reports two counts:

* ``cells_differ``: gene cells where this library differs from that model.
  Since 0.12.0 this should be 0. A number above 0 means parity was lost.
* ``cells_changed_by_matching_r``: gene cells whose value changed when the
  library began to match R, because the old code skipped missing probe
  values in the average. This is the size of the old difference, and so
  of the change for runs made before 0.12.0.

``quantile-ties`` (REG-005) compares the two ways to rank tied values in the
quantile normalization that COCONUT runs by platform. The old rule ranked
ties in order of appearance. The current rule averages them, as
``limma::normalizeQuantiles(ties = TRUE)`` does. It needs no R. For each
platform it reports the share of values that sit in a tie group, the largest
absolute and relative difference between the two rules, and a callout when a
difference is above ``--threshold`` (default 1e-8). Without arguments it runs
synthetic data rounded to 0 to 3 decimals. With ``--series`` it reads your own
data, see below.

With ``--expr`` and ``--keys`` it reads your own data:

* ``--expr``: raw values, probes in rows, samples in columns, the first
  column holding the probe ids (as downloaded from GEO).
* ``--keys``: two columns, ``probe`` and ``gene``. A probe that maps to
  several genes lists them separated by commas.
* ``--genes``: comma-separated gene symbols. Default: every mapped gene.

With ``--series NAME=PLATFORM=FILE`` (repeat it for each series) the
``quantile-ties`` command reads your own gene-level data:

* ``FILE``: a CSV with genes in rows and samples in columns. The first
  column holds the gene ids. Use the values that go into COCONUT.
* ``PLATFORM``: the platform id. Series with the same id form one block, as
  they do in COCONUT.
* COCONUT quantile normalizes the control samples and the disease samples in
  two separate steps. To mirror that, pass them as separate files of the
  same platform.
* Only genes that every series has are used, as in COCONUT. A block with
  missing values is skipped and named in the output.

``export-gene-level`` (REG-005) makes those files for you. It runs the first
stages of the library's own pipeline (download, build, label, as in
``python -m src meta_analysis``) and then writes the gene-level values that
go into COCONUT, one CSV per dataset and class:

* ``--config``: the same YAML or JSON file the pipeline uses. It needs the
  ``datasets`` and ``labeling`` sections. ``examples/meta_analysis_config_sle.yaml``
  works as a starting point. Add a ``labeling`` entry for any other series.
* ``--output-dir``: where the files go. Names look like
  ``GSE50635_GPL6244_control.csv`` and ``GSE50635_GPL6244_disease.csv``.
* It follows COCONUT's own rules. Only genes that every dataset has are
  written. Controls are the samples with class 0. Disease samples are every
  other sample in the pheno table.
* The platform comes from the dataset name (``GSE50635_GPL6244``). A name
  without a platform gets the placeholder ``UNKNOWN_PLATFORM``, and the tool
  says so.
* A dataset with no class labels is skipped and named in the output. So is
  a dataset with no control samples, or no disease samples, for that class.
* At the end it prints the two ``quantile-ties`` commands to run, one for the
  controls and one for the disease samples.

It needs the network for the GEO download, and the library's usual
dependencies.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_SRC = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
sys.path.insert(0, _SRC)

from coconut.coconut import (  # noqa: E402
    CONTROL_LABEL,
    _get_common_genes,
    _quantile_normalize_block,
)
from preprocessing.utils.log_scale import (  # noqa: E402
    LogScaleReport,
    apply_r_log2,
    gem_log_check,
    legacy_median_rule_log2,
)


def log_check_fragility(
    meanlog: float, sdlog: float, n_values: int, draws: int, seed: int
) -> dict[str, float]:
    """Count how often R's rule misjudges raw lognormal intensities.

    Args:
        meanlog: Mean of the log of the simulated intensities.
        sdlog: Standard deviation of the log of the intensities.
        n_values: Probes per simulated sample.
        draws: Number of simulated matrices.
        seed: Seed of the random generator, so the run can be repeated.

    Returns:
        ``median`` (the typical intensity), ``r_keeps_raw`` (draws that
        R's rule wrongly calls "already on a log scale") and
        ``median_rule_transforms`` (draws the former "median above 20"
        rule would transform). Counts, out of ``draws``.
    """
    rng = np.random.default_rng(seed)
    kept = 0
    legacy = 0
    for _ in range(draws):
        matrix = pd.DataFrame(
            rng.lognormal(meanlog, sdlog, size=(n_values, 3)),
            columns=["S1", "S2", "S3"],
        )
        kept += int(gem_log_check(matrix).is_log_scale)
        legacy += int(legacy_median_rule_log2(matrix))
    return {
        "median": float(np.exp(meanlog)),
        "r_keeps_raw": kept,
        "median_rule_transforms": legacy,
    }


def shift_negative_columns(matrix: pd.DataFrame) -> pd.DataFrame:
    """Shift every column with a negative minimum up so its minimum is 1.

    This is the shift that R's ``.GEM_log_check()`` computes for the
    reference column (``x - min + 1``) and then does not use.
    """
    shifted = matrix.copy()
    for column in shifted.columns:
        low = shifted[column].min()
        if low < 0:
            shifted[column] = shifted[column] - low + 1
    return shifted


def unused_shift_flips(make_matrix, draws: int, seed: int) -> dict[str, int]:
    """Count decisions that change when R's unused shift is applied.

    Args:
        make_matrix: Called with a numpy generator, returns a matrix.
        draws: Number of simulated matrices.
        seed: Seed of the random generator.

    Returns:
        ``negative`` (draws whose first column has a negative value) and
        ``flips`` (draws where the log-scale decision differs between the
        matrix as it is, which is what R uses, and the shifted matrix,
        which is what R's comment says it intends).
    """
    rng = np.random.default_rng(seed)
    negative = flips = 0
    for _ in range(draws):
        matrix = make_matrix(rng)
        negative += int(matrix.iloc[:, 0].min() < 0)
        as_is = gem_log_check(matrix).is_log_scale
        shifted = gem_log_check(shift_negative_columns(matrix)).is_log_scale
        flips += int(as_is != shifted)
    return {"negative": negative, "flips": flips}


def r_style_matrix(raw: pd.DataFrame, report: LogScaleReport) -> pd.DataFrame:
    """The matrix R holds after ``getGEOData()``: zeros become ``-Inf``.

    Args:
        raw: The matrix as downloaded.
        report: The library's report for ``raw``, so both sides make the
            same log2 decision.

    Returns:
        ``raw`` itself when no log2 was applied, otherwise R's result.
    """
    if not report.log2_applied:
        return raw
    values = raw.to_numpy(dtype=float)
    low = np.nanmin(values)
    if low < 0:
        values = values - low + 1
    with np.errstate(divide="ignore"):
        return pd.DataFrame(np.log2(values), index=raw.index, columns=raw.columns)


def r_style_gene_level(
    expr: pd.DataFrame, keys: Sequence[str], genes: Sequence[str]
) -> pd.DataFrame:
    """Model R's ``getSampleLevelGeneData()`` on a probe matrix.

    Probes are averaged per gene with no skipping of missing values
    (R's ``colMeans()`` default). Then values at or below zero, and
    missing values, become 1.

    Args:
        expr: Probes x samples.
        keys: One entry per probe. Several genes are comma-separated.
        genes: Genes to return, in this order.

    Returns:
        Genes x samples. A gene with no probe is a row of 1, as in R.
    """
    members: dict[str, list[int]] = {}
    for row, key in enumerate(keys):
        for gene in str(key).split(","):
            members.setdefault(gene.strip(), []).append(row)
    values = expr.to_numpy(dtype=float)
    out = np.ones((len(genes), expr.shape[1]))
    for i, gene in enumerate(genes):
        rows = members.get(gene)
        if rows:
            mean = values[rows].mean(axis=0)  # numpy keeps NaN and -Inf
            mean = np.where(mean <= 0, 1.0, mean)
            out[i] = np.where(np.isnan(mean), 1.0, mean)
    return pd.DataFrame(out, index=list(genes), columns=expr.columns)


def legacy_gene_level(
    expr: pd.DataFrame, keys: Sequence[str], genes: Sequence[str]
) -> pd.DataFrame:
    """The gene-level values the library gave before 0.12.0 (REG-003).

    Same as :func:`r_style_gene_level`, except that missing probe values
    are skipped in the average.
    """
    members: dict[str, list[int]] = {}
    for row, key in enumerate(keys):
        for gene in str(key).split(","):
            members.setdefault(gene.strip(), []).append(row)
    values = expr.to_numpy(dtype=float)
    out = np.ones((len(genes), expr.shape[1]))
    for i, gene in enumerate(genes):
        rows = members.get(gene)
        if rows:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-missing column
                mean = np.nanmean(values[rows], axis=0)
            mean = np.where(mean <= 0, 1.0, mean)
            out[i] = np.where(np.isnan(mean), 1.0, mean)
    return pd.DataFrame(out, index=list(genes), columns=expr.columns)


def signature_cells(raw: pd.DataFrame, keys: Sequence[str], genes: Sequence[str]) -> dict[str, int]:
    """Count gene-level cells that differ from R on a raw matrix.

    Args:
        raw: Raw probe values, probes x samples.
        keys: One entry per probe.
        genes: The signature genes to compare.

    Returns:
        ``cells`` (genes x samples), ``log2_applied`` (1 or 0),
        ``zero_values`` (probe values of exactly 0 that R turns into
        ``-Inf``), ``raw_missing_values``, ``cells_differ`` (library
        against the R model, should be 0) and
        ``cells_changed_by_matching_r`` (library against the pre-0.12.0
        rule).
    """
    from metaintegrator.coconut_integration import get_sample_level_gene_data

    ours_matrix, report = apply_r_log2(raw)
    theirs = r_style_gene_level(r_style_matrix(raw, report), keys, genes)
    ours = get_sample_level_gene_data({"expr": ours_matrix, "keys": list(keys)}, list(genes))
    legacy = legacy_gene_level(ours_matrix, keys, genes)
    present = [g for g in genes if g in ours.index]
    a = ours.loc[present].to_numpy(dtype=float)
    b = theirs.loc[present].to_numpy(dtype=float)
    c = legacy.loc[present].to_numpy(dtype=float)
    differ = ~np.isclose(a, b, rtol=1e-9, atol=0.0)
    changed = ~np.isclose(a, c, rtol=1e-9, atol=0.0)
    return {
        "cells": int(a.size),
        "log2_applied": int(report.log2_applied),
        "zero_values": int(report.zero_values_set_missing),
        "raw_missing_values": int(raw.isna().to_numpy().sum()),
        "cells_differ": int(differ.sum()),
        "cells_changed_by_matching_r": int(changed.sum()),
    }


def legacy_quantile_normalize(block: np.ndarray) -> np.ndarray:
    """Quantile-normalize a block with the rule used up to library 1.0.1.

    Each sample is ranked with ties in order of appearance (rank method
    ``first``). Every value becomes the mean of its rank over the samples.
    Tied values therefore get different results.

    Args:
        block: Matrix of shape (n_genes, n_samples) with no ``NaN``.

    Returns:
        A new float matrix of the same shape.
    """
    ranks = np.argsort(np.argsort(block, axis=0, kind="stable"), axis=0, kind="stable")
    reference = np.sort(block, axis=0).mean(axis=1)
    return reference[ranks]


def quantile_ties_effect(
    blocks: dict[str, pd.DataFrame], threshold: float = 1e-8
) -> list[dict[str, object]]:
    """Compare the old and the current tie rule on each platform block.

    Args:
        blocks: Platform id to a genes by samples matrix. All matrices must
            have the same genes in the same order.
        threshold: A largest absolute or relative difference above this
            value is a callout.

    Returns:
        One dictionary per platform with ``platform``, ``genes``,
        ``samples``, ``tied_cells`` (values that share their value with
        another gene in the same sample), ``tied_share``,
        ``samples_with_ties``, ``max_abs``, ``max_rel``,
        ``cells_over_threshold`` and ``callout``. A block with missing
        values has ``skipped`` set to ``True`` and no numbers.
    """
    rows: list[dict[str, object]] = []
    for platform, frame in sorted(blocks.items()):
        values = frame.to_numpy(dtype=float)
        row: dict[str, object] = {
            "platform": platform,
            "genes": values.shape[0],
            "samples": values.shape[1],
            "skipped": bool(np.isnan(values).any()),
        }
        if row["skipped"]:
            rows.append(row)
            continue
        tied = np.array(
            [pd.Series(values[:, j]).duplicated(keep=False).sum() for j in range(values.shape[1])]
        )
        current = _quantile_normalize_block(values)
        legacy = legacy_quantile_normalize(values)
        gap = np.abs(current - legacy)
        relative = gap / np.maximum(np.abs(current), np.finfo(float).tiny)
        max_abs = float(gap.max()) if gap.size else 0.0
        max_rel = float(relative.max()) if relative.size else 0.0
        row.update(
            {
                "tied_cells": int(tied.sum()),
                "tied_share": float(tied.sum() / values.size) if values.size else 0.0,
                "samples_with_ties": int((tied > 0).sum()),
                "max_abs": max_abs,
                "max_rel": max_rel,
                "cells_over_threshold": int(((gap > threshold) & (relative > threshold)).sum()),
                "callout": max_abs > threshold and max_rel > threshold,
            }
        )
        rows.append(row)
    return rows


def _read_series(specs: Sequence[str]) -> dict[str, pd.DataFrame]:
    """Read ``NAME=PLATFORM=FILE`` specs into one block per platform.

    Args:
        specs: The ``--series`` values.

    Returns:
        Platform id to the matrix of all its series, on the genes that every
        series has.

    Raises:
        ValueError: If a spec is malformed, or no gene is shared.
    """
    frames: list[tuple[str, pd.DataFrame]] = []
    for spec in specs:
        parts = spec.split("=", 2)
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"Expected NAME=PLATFORM=FILE, got {spec!r}")
        name, platform, path = parts
        frame = pd.read_csv(path, index_col=0)
        frame.columns = [f"{name}:{c}" for c in frame.columns]
        frames.append((platform, frame))
    common = sorted(set.intersection(*(set(f.index) for _, f in frames)))
    if not common:
        raise ValueError("The series share no gene.")
    blocks: dict[str, list[pd.DataFrame]] = {}
    for platform, frame in frames:
        blocks.setdefault(platform, []).append(frame.loc[common])
    return {p: pd.concat(parts, axis=1) for p, parts in blocks.items()}


#: Platform ids at the end of a dataset name, such as ``GSE11909_GPL96``.
_PLATFORM_SUFFIX = re.compile(r"_(GPL\d+)$")

#: Written in place of a platform that the dataset name does not give.
UNKNOWN_PLATFORM = "UNKNOWN_PLATFORM"

#: The two sample groups COCONUT quantile normalizes in separate steps.
GROUPS = ("control", "disease")

#: The command that runs ``quantile-ties``, as printed after an export.
_TIES_COMMAND = "python tests/parity/measurements/measure_register_effects.py quantile-ties"


@dataclass(frozen=True)
class GeneLevelBlock:
    """The gene-level values of one dataset and one sample group.

    Attributes:
        name: The dataset name, for example ``GSE50635_GPL6244``.
        platform: The platform id taken from the name, or ``None``.
        group: ``"control"`` or ``"disease"``.
        frame: Genes in rows, samples in columns.
    """

    name: str
    platform: str | None
    group: str
    frame: pd.DataFrame

    @property
    def file_name(self) -> str:
        """The CSV file name: dataset name and group, with safe characters only."""
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", self.name)
        return f"{safe}_{self.group}.csv"


def platform_of(dataset_name: str) -> str | None:
    """Return the platform id at the end of a dataset name.

    Args:
        dataset_name: A name such as ``"GSE11909_GPL96"``.

    Returns:
        ``"GPL96"`` for that name, or ``None`` when the name ends in no
        platform id.
    """
    match = _PLATFORM_SUFFIX.search(dataset_name)
    return match.group(1) if match else None


def split_gene_level(
    gene_level: Mapping[str, Mapping[str, Any]],
) -> tuple[list[GeneLevelBlock], list[str]]:
    """Split gene-level datasets into control and disease blocks, as COCONUT does.

    COCONUT keeps the genes that every dataset has. A control sample has the
    class ``CONTROL_LABEL``. A disease sample is any other sample in the
    pheno table. Samples are matched to the data by name.

    Args:
        gene_level: ``{dataset name: {"genes": genes x samples, "pheno": table
            with a "class" column}}``, as ``COCONUTIntegrator.gene_level_meta``
            returns it.

    Returns:
        The blocks, in dataset order with the control block first, and a list
        of notes. A note names each dataset or group that was left out, and
        why.

    Raises:
        ValueError: If the datasets share no gene.
    """
    datasets = list(gene_level.items())
    common = _get_common_genes([dataset for _, dataset in datasets])
    if not common:
        raise ValueError("No common genes found across datasets")

    blocks: list[GeneLevelBlock] = []
    notes: list[str] = []
    for name, dataset in datasets:
        genes: pd.DataFrame = dataset["genes"]
        pheno: pd.DataFrame = dataset["pheno"]
        if "class" not in pheno.columns or pheno["class"].isna().all():
            notes.append(f"{name}: skipped, the samples have no class labels")
            continue
        labels = pheno["class"]
        labels = labels[~labels.index.duplicated()]
        shared = [sample for sample in labels.index if sample in genes.columns]
        if not shared:
            notes.append(f"{name}: skipped, no sample name is in both the data and the pheno table")
            continue
        labels = labels.loc[shared]
        samples = {
            "control": [s for s in shared if labels.loc[s] == CONTROL_LABEL],
            "disease": [s for s in shared if labels.loc[s] != CONTROL_LABEL],
        }
        for group in GROUPS:
            if not samples[group]:
                notes.append(f"{name}: no {group} samples, no {group} file")
                continue
            blocks.append(
                GeneLevelBlock(
                    name=name,
                    platform=platform_of(name),
                    group=group,
                    frame=genes.loc[common, samples[group]],
                )
            )
    return blocks, notes


def write_gene_level_blocks(blocks: Sequence[GeneLevelBlock], output_dir: Path) -> list[Path]:
    """Write each block as a CSV file that ``quantile-ties --series`` reads.

    Args:
        blocks: The blocks from :func:`split_gene_level`.
        output_dir: The folder. It is created when missing.

    Returns:
        The file paths, in the order of ``blocks``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for block in blocks:
        path = output_dir / block.file_name
        block.frame.to_csv(path, index_label="gene")
        paths.append(path)
    return paths


def quantile_ties_commands(blocks: Sequence[GeneLevelBlock], paths: Sequence[Path]) -> list[str]:
    """Build the ``quantile-ties`` commands for written files.

    Args:
        blocks: The blocks that were written.
        paths: Their file paths, in the same order.

    Returns:
        One shell command for the control files and one for the disease
        files, in that order. A group with no file has no command.
    """
    commands: list[str] = []
    for group in GROUPS:
        specs = [
            shlex.quote(f"{path.stem}={block.platform or UNKNOWN_PLATFORM}={path}")
            for block, path in zip(blocks, paths, strict=True)
            if block.group == group
        ]
        if specs:
            lines = [f"{_TIES_COMMAND} \\"] + [f"    --series {spec} \\" for spec in specs]
            lines[-1] = lines[-1].removesuffix(" \\")
            commands.append("\n".join(lines))
    return commands


def build_gene_level(config_path: str) -> dict[str, dict[str, Any]]:
    """Run the first pipeline stages and return the gene-level datasets.

    These are the stages of ``python -m src meta_analysis`` up to the input
    of COCONUT: download the GEO datasets, build the meta object, label the
    samples, then take gene-level values. It needs the network.

    Args:
        config_path: A YAML or JSON config with ``datasets`` and ``labeling``.

    Returns:
        ``{dataset name: {"genes": ..., "pheno": ...}}``.

    Raises:
        ValueError: If the config is not valid.
    """
    from metaintegrator.coconut_integration import COCONUTIntegrator
    from metaintegrator.meta_analysis_config import load_config_file, validate_config
    from metaintegrator.meta_analysis_runner import (
        _build_meta_object,
        _download_datasets,
        _label_samples,
    )

    config, errors = validate_config(load_config_file(config_path))
    if errors:
        raise ValueError("The config is not valid:\n  " + "\n  ".join(errors))
    meta_object = _label_samples(_build_meta_object(_download_datasets(config)), config)
    return COCONUTIntegrator().gene_level_meta(meta_object)


def _synthetic_raw(
    n_genes: int, probes_per_gene: int, n_samples: int, zero_fraction: float, seed: int
) -> tuple[pd.DataFrame, list[str]]:
    """Raw lognormal intensities, some set to exactly 0."""
    rng = np.random.default_rng(seed)
    n_probes = n_genes * probes_per_gene
    values = rng.lognormal(8.0, 1.5, size=(n_probes, n_samples))
    values[rng.random(values.shape) < zero_fraction] = 0.0
    keys = [f"G{i}" for i in range(n_genes) for _ in range(probes_per_gene)]
    frame = pd.DataFrame(
        values,
        index=[f"p{i}" for i in range(n_probes)],
        columns=[f"S{j}" for j in range(n_samples)],
    )
    return frame, keys


def _cmd_fragility(args: argparse.Namespace) -> None:
    print(f"Raw intensities, {args.draws} draws per row, seed {args.seed}.")
    print("'R keeps raw' counts draws that R's rule wrongly calls log scale.\n")
    print(
        f"{'meanlog':>8} {'sdlog':>6} {'values':>7} {'median':>8} "
        f"{'R keeps raw':>12} {'median rule transforms':>23}"
    )
    for meanlog, sdlog, n_values in (
        (7.0, 1.0, 500),
        (8.0, 1.5, 500),
        (8.0, 1.5, 20000),
        (10.0, 1.2, 20000),
    ):
        r = log_check_fragility(meanlog, sdlog, n_values, args.draws, args.seed)
        print(
            f"{meanlog:>8} {sdlog:>6} {n_values:>7} {r['median']:>8.0f} "
            f"{r['r_keeps_raw']:>9}/{args.draws} "
            f"{r['median_rule_transforms']:>20}/{args.draws}"
        )


def _print_unused_shift_golden() -> None:
    """Compare the score as R computes it with the score if shifted.

    Only the golden inputs whose reference column has a negative value
    are listed. The first score column is what R reports (the port
    matches it exactly in ``test_log_check_parity.py``).
    """
    folder = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "log_check", "inputs"
    )
    print("Golden inputs with a negative value in the first column")
    print(f"{'case':<32} {'score as R':>11} {'if shifted':>11} {'same decision':>14}")
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".csv"):
            continue
        matrix = pd.read_csv(os.path.join(folder, name), index_col=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            as_is = gem_log_check(matrix)
            shifted = gem_log_check(shift_negative_columns(matrix))
        reference = as_is.reference_column
        if reference is None or matrix[reference].min() >= 0:
            continue
        same = as_is.is_log_scale == shifted.is_log_scale
        print(
            f"{name[:-4]:<32} {as_is.score:>11.4f} {shifted.score:>11.4f} "
            f"{'yes' if same else 'no':>14}"
        )
    print()


def _cmd_unused_shift(args: argparse.Namespace) -> None:
    cols = ["S1", "S2", "S3"]

    def lognormal_minus(meanlog: float, sdlog: float, offset: float):
        return lambda rng: pd.DataFrame(
            rng.lognormal(meanlog, sdlog, size=(500, 3)) - offset, columns=cols
        )

    scenarios = (
        ("raw lognormal(7, 1.2) minus 300", lognormal_minus(7.0, 1.2, 300)),
        ("raw lognormal(8, 1.5) minus 500", lognormal_minus(8.0, 1.5, 500)),
        ("raw lognormal(5, 1.5) minus 100", lognormal_minus(5.0, 1.5, 100)),
        (
            "log scale normal(8, 2) minus 6",
            lambda rng: pd.DataFrame(rng.normal(8, 2, (500, 3)) - 6, columns=cols),
        ),
        (
            "log ratios normal(0, 1)",
            lambda rng: pd.DataFrame(rng.normal(0, 1, (500, 3)), columns=cols),
        ),
    )
    _print_unused_shift_golden()
    print(f"{args.draws} draws per row, seed {args.seed}.\n")
    print(f"{'scenario':<36} {'negative':>9} {'decision flips':>15}")
    for name, make in scenarios:
        r = unused_shift_flips(make, args.draws, args.seed)
        print(f"{name:<36} {r['negative']:>9} {r['flips']:>15}")


def _cmd_signature_cells(args: argparse.Namespace) -> None:
    if args.expr:
        raw = pd.read_csv(args.expr, index_col=0)
        mapping = pd.read_csv(args.keys).set_index("probe")["gene"]
        keys = [str(mapping.get(probe, "NA")) for probe in raw.index]
        if args.genes:
            genes = [g.strip() for g in args.genes.split(",")]
        else:
            genes = sorted({g for k in keys for g in k.split(",") if g not in ("", "NA")})
        print(f"{raw.shape[0]} probes x {raw.shape[1]} samples, {len(genes)} genes.")
        _print_cells(signature_cells(raw, keys, genes))
        return
    print("Synthetic raw lognormal(8, 1.5) data, 3 probes per gene, 200 genes, " "100 samples.\n")
    print(
        f"{'zero fraction':>14} {'zero values':>12} {'cells':>7} {'differ from R':>14} "
        f"{'changed':>8} {'share':>7}"
    )
    for fraction in (0.0, 0.0001, 0.001, 0.01):
        raw, keys = _synthetic_raw(200, 3, 100, fraction, args.seed)
        genes = sorted(set(keys))
        r = signature_cells(raw, keys, genes)
        print(
            f"{fraction:>14} {r['zero_values']:>12} {r['cells']:>7} "
            f"{r['cells_differ']:>14} {r['cells_changed_by_matching_r']:>8} "
            f"{r['cells_changed_by_matching_r'] / r['cells']:>7.2%}"
        )


def _print_quantile_ties(rows: list[dict[str, object]], threshold: float) -> None:
    print(
        f"{'platform':>10} {'genes':>7} {'samples':>8} {'tied share':>11} {'max abs':>10} "
        f"{'max rel':>10} {'cells over':>11}  note"
    )
    for r in rows:
        if r["skipped"]:
            print(
                f"{r['platform']!s:>10} {r['genes']:>7} {r['samples']:>8} "
                f"{'':>11} {'':>10} {'':>10} {'':>11}  skipped: the block has missing values"
            )
            continue
        note = f"CALLOUT: above {threshold:g}" if r["callout"] else "within tolerance"
        print(
            f"{r['platform']!s:>10} {r['genes']:>7} {r['samples']:>8} {r['tied_share']:>11.2%} "
            f"{r['max_abs']:>10.3e} {r['max_rel']:>10.3e} {r['cells_over_threshold']:>11}  {note}"
        )


def _cmd_quantile_ties(args: argparse.Namespace) -> None:
    if args.series:
        blocks = _read_series(args.series)
        print(f"{sum(f.shape[1] for f in blocks.values())} samples, {len(blocks)} platform(s).\n")
        _print_quantile_ties(quantile_ties_effect(blocks, args.threshold), args.threshold)
        return
    print("Synthetic log2-like data, 2000 genes, 3 series of 20 samples on one platform.")
    print("Values are rounded to the number of decimals shown.\n")
    rng = np.random.default_rng(args.seed)
    raw = pd.DataFrame(rng.normal(7.0, 2.0, size=(2000, 60)))
    for decimals in (3, 2, 1, 0):
        rounded = raw.round(decimals)
        print(f"Rounded to {decimals} decimal(s):")
        _print_quantile_ties(
            quantile_ties_effect({"GPL_SYN": rounded}, args.threshold), args.threshold
        )
        print()


def _print_export(
    blocks: Sequence[GeneLevelBlock],
    paths: Sequence[Path],
    notes: Sequence[str],
    output_dir: Path,
) -> None:
    print(f"Wrote {len(paths)} file(s) to {output_dir}.\n")
    if blocks:
        print(f"{'file':<40} {'platform':>16} {'group':>8} {'genes':>7} {'samples':>8}")
        for block, path in zip(blocks, paths, strict=True):
            print(
                f"{path.name:<40} {block.platform or UNKNOWN_PLATFORM:>16} {block.group:>8} "
                f"{block.frame.shape[0]:>7} {block.frame.shape[1]:>8}"
            )
    if notes:
        print("\nLeft out:")
        for note in notes:
            print(f"  {note}")
    if any(block.platform is None for block in blocks):
        print(
            f"\nA dataset name has no platform id. Replace {UNKNOWN_PLATFORM} in the "
            "commands below with the real platform."
        )
    commands = quantile_ties_commands(blocks, paths)
    if commands:
        print("\nNext, measure the controls and the disease samples separately:")
        for command in commands:
            print(f"\n{command}")


def _cmd_export_gene_level(args: argparse.Namespace) -> None:
    try:
        blocks, notes = split_gene_level(build_gene_level(args.config))
    except ValueError as exc:
        sys.exit(f"error: {exc}")
    output_dir = Path(args.output_dir)
    paths = write_gene_level_blocks(blocks, output_dir)
    _print_export(blocks, paths, notes, output_dir)


def _print_cells(result: dict[str, int]) -> None:
    for name, value in result.items():
        print(f"{name:>20}: {value}")
    share = result["cells_changed_by_matching_r"] / max(result["cells"], 1)
    print(f"{'share changed':>20}: {share:.2%}")


def main(argv: Sequence[str] | None = None) -> None:
    """Run one measurement command."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    frag = sub.add_parser("fragility", help="REG-002")
    frag.add_argument("--draws", type=int, default=40)
    frag.add_argument("--seed", type=int, default=20261020)
    frag.set_defaults(run=_cmd_fragility)
    shift = sub.add_parser("unused-shift", help="W-02")
    shift.add_argument("--draws", type=int, default=200)
    shift.add_argument("--seed", type=int, default=20261022)
    shift.set_defaults(run=_cmd_unused_shift)
    cells = sub.add_parser("signature-cells", help="REG-001 and REG-003")
    cells.add_argument("--expr")
    cells.add_argument("--keys")
    cells.add_argument("--genes")
    cells.add_argument("--seed", type=int, default=20261020)
    cells.set_defaults(run=_cmd_signature_cells)
    ties = sub.add_parser("quantile-ties", help="REG-005")
    ties.add_argument("--series", action="append", metavar="NAME=PLATFORM=FILE")
    ties.add_argument("--threshold", type=float, default=1e-8)
    ties.add_argument("--seed", type=int, default=20261208)
    ties.set_defaults(run=_cmd_quantile_ties)
    export = sub.add_parser("export-gene-level", help="REG-005, input files")
    export.add_argument("--config", required=True, help="YAML or JSON config of the pipeline")
    export.add_argument("--output-dir", required=True, help="folder for the CSV files")
    export.set_defaults(run=_cmd_export_gene_level)
    args = parser.parse_args(argv)
    if args.command == "signature-cells" and bool(args.expr) != bool(args.keys):
        parser.error("--expr and --keys go together")
    args.run(args)


if __name__ == "__main__":
    main()
