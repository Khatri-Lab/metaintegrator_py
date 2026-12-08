"""Parity test: COCONUT batch correction against R COCONUT.

Inputs live in ``tests/parity/data/coconut/inputs/``, one folder per
case, written by ``make_inputs.py`` there. R's own results live in
``expected/``, written by ``tests/parity/r_scripts/make_coconut_golden.R``.
Until someone with R runs that script, ``expected/`` does not exist and
these tests are skipped with a message that says how to create it.

What must match R, for every case:

* The corrected control samples of every dataset.
* The corrected disease samples of every dataset.
* ``gamma_star``, the shrunken batch effect of every batch and gene.

Values are compared after lining up genes, samples and batches by name.
R keeps the gene order of the first dataset, and this library sorts the
genes, so positions differ.

By study, R numbers the batches ``1``, ``2`` and so on. This library
names them ``"0"``, ``"1"`` and so on. Python batch ``str(i)`` is R
batch ``i + 1``. By platform, both use the platform id.

One case is a known difference. ``platform_ties`` has tied values.
Quantile normalization ranks ties in order of appearance here, and
``limma::normalizeQuantiles`` averages them. The case is a strict
expected failure, so it starts to fail the day the two agree. See
REG-005 in ``docs/comparison/r_parity_register.md``.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(current_dir, "..", "..", "src")))

from coconut.coconut import coconut  # noqa: E402

from .parity_support import ATOL, RTOL  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data" / "coconut"
INPUT_DIR = DATA_DIR / "inputs"
EXPECTED_DIR = DATA_DIR / "expected"

CONTROL_COL = "Control0"
PLATFORM_COL = "platform"

pytestmark = [
    pytest.mark.parity,
    pytest.mark.skipif(
        not EXPECTED_DIR.is_dir(),
        reason=(
            "R golden files for COCONUT are missing. Create them with: "
            "Rscript tests/parity/r_scripts/make_coconut_golden.R"
        ),
    ),
]

CASES = sorted(p.name for p in INPUT_DIR.iterdir() if p.is_dir())

#: Cases that are known to differ from R, with the reason.
KNOWN_DIFFERENCES = {
    "platform_ties": (
        "REG-005: quantile normalization ranks tied values in order of appearance "
        "(rank method 'first'). limma::normalizeQuantiles averages them. "
        "Remove this mark when the tie handling matches R."
    ),
}


def _case_params() -> List[Any]:
    """Return one pytest parameter per case, with the strict mark where needed."""
    return [
        (
            pytest.param(case, marks=pytest.mark.xfail(strict=True, reason=KNOWN_DIFFERENCES[case]))
            if case in KNOWN_DIFFERENCES
            else case
        )
        for case in CASES
    ]


@dataclass(frozen=True)
class CaseInputs:
    """The inputs of one case, as read from ``inputs/<case>/``.

    Attributes:
        by_platform: Whether platforms are the batches.
        names: Dataset names, in dataset order.
        datasets: One ``coconut()`` input dataset per name, in order.
    """

    by_platform: bool
    names: List[str]
    datasets: List[Dict[str, Any]]


def load_case(case: str) -> CaseInputs:
    """Read one case folder into ``coconut()`` inputs.

    Args:
        case: Name of the case folder.

    Returns:
        The case inputs.
    """
    case_dir = INPUT_DIR / case
    row = pd.read_csv(case_dir / "case.csv").iloc[0]
    by_platform = str(row["by_platform"]).strip().upper() == "TRUE"
    names = str(row["datasets"]).split(";")
    datasets = [
        {
            "name": name,
            "genes": pd.read_csv(case_dir / f"{name}_genes.csv", index_col=0),
            "pheno": pd.read_csv(case_dir / f"{name}_pheno.csv", index_col=0),
        }
        for name in names
    ]
    return CaseInputs(by_platform, names, datasets)


@lru_cache(maxsize=None)
def run_python(case: str) -> Dict[str, Any]:
    """Run ``coconut()`` on one case, once per test session.

    Args:
        case: Name of the case folder.

    Returns:
        The ``coconut()`` result.
    """
    inputs = load_case(case)
    return coconut(
        inputs.datasets,
        control_0_col=CONTROL_COL,
        by_platform=inputs.by_platform,
        platform_col=PLATFORM_COL if inputs.by_platform else None,
    )


def read_r(path: Path) -> pd.DataFrame:
    """Read one of R's CSV files without losing precision.

    Args:
        path: The CSV file. Its first column holds the row names.

    Returns:
        The frame, with string row and column labels.
    """
    frame = pd.read_csv(path, index_col=0, float_precision="round_trip")
    frame.index = frame.index.astype(str)
    frame.columns = frame.columns.astype(str)
    return frame


def assert_frames_close(python: pd.DataFrame, r: pd.DataFrame, what: str) -> None:
    """Assert that two frames hold the same labels and close values.

    The frames are lined up by row and column label first. On failure
    the message gives the largest absolute and relative gap, so the
    size of a difference can be read straight from the test output.

    Args:
        python: The Python result.
        r: R's result.
        what: A short label for the message, such as ``DS01 controls``.

    Raises:
        AssertionError: If the labels differ or a value is out of tolerance.
    """
    assert set(python.index) == set(r.index), f"{what}: the row labels differ"
    assert set(python.columns) == set(r.columns), f"{what}: the column labels differ"

    expected = r.loc[python.index, python.columns].to_numpy(dtype=float)
    actual = python.to_numpy(dtype=float)
    gap = np.abs(actual - expected)
    if np.allclose(actual, expected, rtol=RTOL, atol=ATOL):
        return
    relative = gap / np.maximum(np.abs(expected), np.finfo(float).tiny)
    raise AssertionError(
        f"{what}: values differ from R. "
        f"Largest absolute gap {gap.max():.3e}, largest relative gap {relative.max():.3e}. "
        f"Tolerance rtol={RTOL}, atol={ATOL}."
    )


def _blocks_by_name(blocks: List[Dict[str, Any]]) -> Dict[str, pd.DataFrame]:
    """Map each dataset name to the genes frame of its block."""
    return {block["name"]: block["genes"] for block in blocks}


def _expected_blocks(case: str, suffix: str) -> Dict[str, Path]:
    """Map each dataset name to R's file for that block.

    R writes no file for a dataset without samples on that side.

    Args:
        case: Name of the case folder.
        suffix: ``control`` or ``disease``.

    Returns:
        Dataset name to file path.
    """
    ending = f"_{suffix}.csv"
    return {
        path.name[: -len(ending)]: path for path in sorted((EXPECTED_DIR / case).glob(f"*{ending}"))
    }


def _compare_blocks(case: str, blocks: List[Dict[str, Any]], suffix: str) -> None:
    """Compare every corrected block of one side with R's file."""
    python_blocks = _blocks_by_name(blocks)
    r_files = _expected_blocks(case, suffix)
    assert sorted(python_blocks) == sorted(r_files), f"{case}: datasets with {suffix} samples"
    for name, genes in python_blocks.items():
        assert_frames_close(genes, read_r(r_files[name]), f"{case} {name} {suffix}")


def r_batch_name(python_name: str, by_platform: bool) -> str:
    """Return R's name for a Python batch name.

    Args:
        python_name: The batch name in this library.
        by_platform: Whether platforms are the batches.

    Returns:
        The platform id unchanged, or by study the 1-based dataset number.
    """
    return python_name if by_platform else str(int(python_name) + 1)


def python_gamma_star(case: str) -> pd.DataFrame:
    """Return Python's ``gamma_star`` with R's batch names and gene ids.

    Args:
        case: Name of the case folder.

    Returns:
        One row per batch, named as R names it, and one column per gene.
    """
    result = run_python(case)
    control = result["controlList"]
    by_platform = load_case(case).by_platform
    rows = [r_batch_name(str(name), by_platform) for name in control["get_platforms"]]
    genes = control["GSEs"][0]["genes"].index.astype(str)
    return pd.DataFrame(control["bayes_params"]["gamma_star"], index=rows, columns=genes)


def test_every_input_case_has_r_results() -> None:
    """Every case in ``inputs/`` has R results, and no other case does."""
    expected_cases = sorted(p.name for p in EXPECTED_DIR.iterdir() if p.is_dir())
    assert expected_cases == CASES


@pytest.mark.parametrize("case", _case_params())
def test_corrected_controls_match_r(case: str) -> None:
    """Corrected controls match R, dataset by dataset."""
    _compare_blocks(case, run_python(case)["controlList"]["GSEs"], "control")


@pytest.mark.parametrize("case", _case_params())
def test_corrected_disease_samples_match_r(case: str) -> None:
    """Corrected disease samples match R, dataset by dataset."""
    _compare_blocks(case, run_python(case)["COCONUTList"], "disease")


@pytest.mark.parametrize("case", _case_params())
def test_gamma_star_matches_r(case: str) -> None:
    """gamma_star matches R, batch by batch."""
    expected = read_r(EXPECTED_DIR / case / "gamma_star.csv")
    assert_frames_close(python_gamma_star(case), expected, f"{case} gamma_star")
