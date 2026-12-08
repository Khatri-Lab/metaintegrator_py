"""Write the input datasets for the COCONUT parity test.

Run from the repository root::

    python tests/parity/data/coconut/make_inputs.py

Each case is a folder of small synthetic datasets for COCONUT batch
correction. R COCONUT reads the same files
(``tests/parity/r_scripts/make_coconut_golden.R``) and writes its
results to ``expected/``. ``tests/parity/test_coconut_parity.py`` then
runs the Python port on the same files and compares.

Layout of one case folder in ``inputs/``:

* ``<dataset>_genes.csv``: genes x samples. The first column is the
  gene id.
* ``<dataset>_pheno.csv``: one row per sample. The first column is the
  sample id. ``Control0`` is 0 for a control and 1 for a disease
  sample. ``platform`` is a GPL id.
* ``case.csv``: one row. ``by_platform`` is ``TRUE`` or ``FALSE``.
  ``datasets`` lists the dataset names in order, separated by ``;``.

Dataset names are ``DS01``, ``DS02`` and so on, so file order is
dataset order. Gene rows are shuffled in every dataset, so the two
implementations must line genes up by id and not by position.

The inputs are fixed by seed, so rerunning this script reproduces them
byte for byte.
"""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INPUT_DIR = HERE / "inputs"

SEED = 20261203
N_GENES = 100
N_SIGNAL_GENES = 10
SIGNAL = 1.2
MIN_SAMPLES = 6
MAX_SAMPLES = 14

#: Platform offsets, so each platform has its own known shift.
PLATFORM_OFFSET = {"GPL570": 1.0, "GPL6244": -0.8, "GPL96": 0.5}

#: Decimals written for continuous values. Six keeps the files small
#: and, as ``_check_ties`` makes sure, leaves no ties.
DECIMALS = 6

#: Decimals for the tied-values case.
TIES_DECIMALS = 1


@dataclass(frozen=True)
class DatasetSpec:
    """How to build one dataset of a case.

    Attributes:
        platform: GPL id written to the ``platform`` column.
        controls: Whether the dataset has control samples. A dataset
            without controls borrows the controls of its platform.
    """

    platform: str
    controls: bool = True


@dataclass(frozen=True)
class CaseSpec:
    """One parity case.

    Attributes:
        name: Folder name of the case.
        by_platform: Treat platforms as batches (``True``) or datasets
            as batches (``False``).
        datasets: One spec per dataset, in dataset order.
        decimals: Decimals written. Fewer decimals create ties.
    """

    name: str
    by_platform: bool
    datasets: Tuple[DatasetSpec, ...]
    decimals: int = DECIMALS

    @property
    def expects_ties(self) -> bool:
        """Whether the case is meant to have tied values."""
        return self.decimals < DECIMALS


CASES: Tuple[CaseSpec, ...] = (
    CaseSpec("study_3", False, tuple(DatasetSpec("GPL570") for _ in range(3))),
    CaseSpec("study_11", False, tuple(DatasetSpec("GPL570") for _ in range(11))),
    CaseSpec("platform_sorted", True, (DatasetSpec("GPL570"), DatasetSpec("GPL6244"))),
    CaseSpec(
        "platform_unsorted",
        True,
        (DatasetSpec("GPL6244"), DatasetSpec("GPL570"), DatasetSpec("GPL570")),
    ),
    CaseSpec("platform_string_order", True, (DatasetSpec("GPL96"), DatasetSpec("GPL570"))),
    CaseSpec(
        "platform_rescue",
        True,
        (DatasetSpec("GPL6244"), DatasetSpec("GPL570"), DatasetSpec("GPL570", controls=False)),
    ),
    CaseSpec(
        "platform_ties",
        True,
        (DatasetSpec("GPL570"), DatasetSpec("GPL570"), DatasetSpec("GPL6244")),
        decimals=TIES_DECIMALS,
    ),
)


def dataset_names(n_datasets: int) -> List[str]:
    """Return the dataset names ``DS01``, ``DS02`` and so on.

    Args:
        n_datasets: Number of datasets.

    Returns:
        The names, in dataset order.
    """
    return [f"DS{i + 1:02d}" for i in range(n_datasets)]


def _gene_ids() -> List[str]:
    """Return the gene ids ``G001`` to ``G100``."""
    return [f"G{i + 1:03d}" for i in range(N_GENES)]


def _control_flags(rng: np.random.Generator, n_samples: int, controls: bool) -> np.ndarray:
    """Return ``Control0`` for each sample, shuffled.

    A dataset with controls gets about half controls and at least two
    of each kind. R drops a one-column block to a vector, so a single
    control or a single disease sample would break R COCONUT.

    Args:
        rng: Random generator.
        n_samples: Number of samples in the dataset.
        controls: Whether the dataset has control samples.

    Returns:
        One flag per sample: 0 for a control, 1 for a disease sample.
    """
    if not controls:
        return np.ones(n_samples, dtype=int)
    n_controls = n_samples // 2
    flags = np.array([0] * n_controls + [1] * (n_samples - n_controls))
    return rng.permutation(flags)


def _build_dataset(
    rng: np.random.Generator,
    name: str,
    spec: DatasetSpec,
    by_platform: bool,
    gene_mean: np.ndarray,
    gene_sd: np.ndarray,
    decimals: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build the genes and pheno frames of one dataset.

    Each value is the gene mean, plus a batch offset, plus a small
    gene-specific batch offset, plus noise scaled by the batch. Disease
    samples get a fixed signal on the first ``N_SIGNAL_GENES`` genes.

    By study, every dataset gets its own offset and scale. By platform,
    the platform offset dominates and each dataset adds a smaller one.

    Args:
        rng: Random generator.
        name: Dataset name, used as the sample id prefix.
        spec: The dataset spec.
        by_platform: Whether the case treats platforms as batches.
        gene_mean: Mean of each gene, shared by all datasets.
        gene_sd: Noise level of each gene, shared by all datasets.
        decimals: Decimals to round to.

    Returns:
        The genes frame (genes x samples, rows shuffled) and the pheno
        frame (one row per sample).
    """
    n_samples = int(rng.integers(MIN_SAMPLES, MAX_SAMPLES + 1))
    flags = _control_flags(rng, n_samples, spec.controls)

    if by_platform:
        offset = PLATFORM_OFFSET[spec.platform] + rng.uniform(-0.4, 0.4)
    else:
        offset = rng.uniform(-1.5, 1.5)
    scale = rng.uniform(0.7, 1.4)
    gene_batch_offset = rng.normal(0.0, 0.2, N_GENES)

    noise = rng.normal(0.0, 1.0, (N_GENES, n_samples))
    values = (gene_mean + offset + gene_batch_offset)[:, None] + scale * gene_sd[:, None] * noise
    values[:N_SIGNAL_GENES, flags == 1] += SIGNAL
    values = np.round(values, decimals)

    samples = [f"{name}_S{j + 1:02d}" for j in range(n_samples)]
    genes = pd.DataFrame(values, index=_gene_ids(), columns=samples)
    genes = genes.iloc[rng.permutation(N_GENES)]
    genes.index.name = "gene"

    pheno = pd.DataFrame(
        {"Control0": flags, "platform": [spec.platform] * n_samples},
        index=pd.Index(samples, name="sample"),
    )
    return genes, pheno


def build_case(
    rng: np.random.Generator, case: CaseSpec
) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
    """Build every dataset of one case.

    Args:
        rng: Random generator, shared by all cases so each case is fixed.
        case: The case spec.

    Returns:
        Dataset name to (genes, pheno), in dataset order.
    """
    gene_mean = rng.uniform(5.0, 11.0, N_GENES)
    gene_sd = rng.uniform(0.3, 0.8, N_GENES)
    names = dataset_names(len(case.datasets))
    return {
        name: _build_dataset(rng, name, spec, case.by_platform, gene_mean, gene_sd, case.decimals)
        for name, spec in zip(names, case.datasets)
    }


def _has_ties(genes: pd.DataFrame) -> bool:
    """Whether any sample (column) has two equal values."""
    return any(genes[col].duplicated().any() for col in genes.columns)


def _check_ties(case: CaseSpec, datasets: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]) -> None:
    """Make sure a case has ties exactly when it is meant to.

    Quantile normalization handles ties differently in Python and in R.
    A tie in a continuous case would make it fail for the wrong reason.
    A ties case without ties would test nothing.

    Args:
        case: The case spec.
        datasets: The built datasets.

    Raises:
        RuntimeError: If the ties do not match the case.
    """
    tied = any(_has_ties(genes) for genes, _ in datasets.values())
    if tied != case.expects_ties:
        state = "has" if tied else "has no"
        raise RuntimeError(f"Case {case.name} {state} tied values. Change SEED.")


def _write_frame(frame: pd.DataFrame, path: Path, decimals: Optional[int]) -> None:
    """Write a frame with fixed formatting and Unix line endings."""
    float_format = None if decimals is None else f"%.{decimals}f"
    frame.to_csv(path, float_format=float_format, lineterminator="\n")


def write_case(
    case: CaseSpec, datasets: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]], out_dir: Path
) -> None:
    """Write one case folder, replacing any old one.

    Args:
        case: The case spec.
        datasets: The built datasets, in dataset order.
        out_dir: The ``inputs/`` folder.
    """
    case_dir = out_dir / case.name
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    for name, (genes, pheno) in datasets.items():
        _write_frame(genes, case_dir / f"{name}_genes.csv", case.decimals)
        _write_frame(pheno, case_dir / f"{name}_pheno.csv", None)

    with open(case_dir / "case.csv", "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["by_platform", "datasets"])
        writer.writerow(["TRUE" if case.by_platform else "FALSE", ";".join(datasets)])


def build_all() -> Dict[str, Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]]:
    """Build every case from one seeded generator.

    Returns:
        Case name to its datasets.

    Raises:
        RuntimeError: If a case has ties when it should not, or none when it should.
    """
    rng = np.random.default_rng(SEED)
    built = {}
    for case in CASES:
        datasets = build_case(rng, case)
        _check_ties(case, datasets)
        built[case.name] = datasets
    return built


def main() -> None:
    """Write every case to ``inputs/``."""
    INPUT_DIR.mkdir(exist_ok=True)
    built = build_all()
    for case in CASES:
        write_case(case, built[case.name], INPUT_DIR)
    total = sum(p.stat().st_size for p in INPUT_DIR.rglob("*.csv"))
    print(f"Wrote {len(CASES)} cases to {INPUT_DIR} ({total / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
