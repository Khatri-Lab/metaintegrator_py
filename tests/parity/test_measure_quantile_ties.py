"""Tests for the ``quantile-ties`` command of the register measurement tool.

The tool lives in ``tests/parity/measurements/measure_register_effects.py``.
It is a script, so pytest does not collect it. These tests load it by path
and check the pure functions behind ``quantile-ties`` (REG-005) with answers
worked out by hand.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

_TOOL = Path(__file__).resolve().parent / "measurements" / "measure_register_effects.py"


@pytest.fixture(scope="module")
def tool() -> Iterator[ModuleType]:
    """Load the measurement script as a module."""
    spec = importlib.util.spec_from_file_location("measure_register_effects", _TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # A dataclass looks its module up in sys.modules, so register it first.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def _tied_block() -> pd.DataFrame:
    """Five genes, two samples. S1 has a tie group of three (see test_coconut)."""
    return pd.DataFrame(
        {"S1": [7.0, 7.0, 7.0, 1.0, 9.0], "S2": [1.0, 2.0, 6.0, 7.0, 9.0]},
        index=list("abcde"),
    )


class TestLegacyRule:
    """The old rule is kept in the tool so the two rules can be compared."""

    def test_ties_are_ranked_in_order_of_appearance(self, tool: ModuleType) -> None:
        """S1 of the hand-checked case gives [4.5, 6.5, 7, 1, 9] under the old rule."""
        result = tool.legacy_quantile_normalize(_tied_block().to_numpy())

        np.testing.assert_allclose(result[:, 0], [4.5, 6.5, 7.0, 1.0, 9.0])
        np.testing.assert_allclose(result[:, 1], [1.0, 4.5, 6.5, 7.0, 9.0])


class TestQuantileTiesEffect:
    """``quantile_ties_effect`` reports how far the two rules are apart."""

    def test_counts_and_gaps_for_the_hand_checked_case(self, tool: ModuleType) -> None:
        """Only S1 has ties. Its three tied cells move by 2.0, 0.0 and 0.5.

        Current rule: [6.5, 6.5, 6.5, 1, 9]. Old rule: [4.5, 6.5, 7, 1, 9].
        The largest absolute gap is 2.0. The largest relative gap is
        2.0 / 6.5, because the relative gap divides by the current value.
        """
        (row,) = tool.quantile_ties_effect({"GPL1": _tied_block()}, threshold=1e-8)

        assert row["tied_cells"] == 3
        assert row["tied_share"] == pytest.approx(3 / 10)
        assert row["samples_with_ties"] == 1
        assert row["max_abs"] == pytest.approx(2.0)
        assert row["max_rel"] == pytest.approx(2.0 / 6.5)
        assert row["cells_over_threshold"] == 2
        assert row["callout"] is True
        assert row["skipped"] is False

    def test_no_ties_means_no_callout(self, tool: ModuleType) -> None:
        """Without ties the two rules agree and nothing is called out."""
        rng = np.random.default_rng(11)
        frame = pd.DataFrame(rng.normal(size=(30, 4)))

        (row,) = tool.quantile_ties_effect({"GPL1": frame}, threshold=1e-8)

        assert row["tied_cells"] == 0
        assert row["max_abs"] < 1e-12
        assert row["callout"] is False

    def test_a_gap_below_the_threshold_is_not_called_out(self, tool: ModuleType) -> None:
        """A loose threshold turns the same difference into no callout."""
        (row,) = tool.quantile_ties_effect({"GPL1": _tied_block()}, threshold=10.0)

        assert row["callout"] is False

    def test_a_block_with_missing_values_is_skipped(self, tool: ModuleType) -> None:
        """A block with NaN is named and left out of the numbers."""
        frame = _tied_block()
        frame.iloc[0, 0] = np.nan

        (row,) = tool.quantile_ties_effect({"GPL1": frame})

        assert row["skipped"] is True
        assert "max_abs" not in row

    def test_platforms_are_reported_separately_and_in_order(self, tool: ModuleType) -> None:
        """One row per platform, sorted by platform id."""
        rows = tool.quantile_ties_effect({"GPL96": _tied_block(), "GPL570": _tied_block()})

        assert [r["platform"] for r in rows] == ["GPL570", "GPL96"]


class TestReadSeries:
    """``_read_series`` builds one block per platform on the shared genes."""

    @staticmethod
    def _write(path: Path, frame: pd.DataFrame) -> str:
        frame.to_csv(path)
        return str(path)

    def test_series_of_one_platform_are_joined_on_common_genes(
        self, tool: ModuleType, tmp_path: Path
    ) -> None:
        """Genes that only one series has are dropped, and columns get the series name."""
        a = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]}, index=["g1", "g2", "g3"])
        b = pd.DataFrame({"z": [7.0, 8.0]}, index=["g3", "g1"])
        c = pd.DataFrame({"w": [9.0, 9.0, 9.0]}, index=["g1", "g2", "g3"])

        blocks = tool._read_series(
            [
                f"A=GPL1={self._write(tmp_path / 'a.csv', a)}",
                f"B=GPL1={self._write(tmp_path / 'b.csv', b)}",
                f"C=GPL2={self._write(tmp_path / 'c.csv', c)}",
            ]
        )

        assert sorted(blocks) == ["GPL1", "GPL2"]
        assert list(blocks["GPL1"].index) == ["g1", "g3"]
        assert list(blocks["GPL1"].columns) == ["A:x", "A:y", "B:z"]
        assert blocks["GPL1"].loc["g3", "B:z"] == 7.0
        assert list(blocks["GPL2"].index) == ["g1", "g3"]

    @pytest.mark.parametrize("spec", ["only_a_name", "A=GPL1", "A==file.csv", "=GPL1=file.csv"])
    def test_malformed_spec_is_rejected(self, tool: ModuleType, spec: str) -> None:
        """A spec needs NAME, PLATFORM and FILE."""
        with pytest.raises(ValueError, match="NAME=PLATFORM=FILE"):
            tool._read_series([spec])

    def test_series_without_shared_genes_are_rejected(
        self, tool: ModuleType, tmp_path: Path
    ) -> None:
        """No common gene means nothing to compare."""
        a = pd.DataFrame({"x": [1.0]}, index=["g1"])
        b = pd.DataFrame({"y": [2.0]}, index=["g2"])

        with pytest.raises(ValueError, match="share no gene"):
            tool._read_series(
                [
                    f"A=GPL1={self._write(tmp_path / 'a.csv', a)}",
                    f"B=GPL1={self._write(tmp_path / 'b.csv', b)}",
                ]
            )


def test_command_line_prints_a_callout_for_tied_data(
    tool: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command reads the files and prints one line per platform."""
    path = tmp_path / "ties.csv"
    _tied_block().to_csv(path)

    tool.main(["quantile-ties", "--series", f"A=GPL1={path}"])

    out = capsys.readouterr().out
    assert "GPL1" in out
    assert "CALLOUT" in out
