"""Tests for the ``export-gene-level`` command of the register measurement tool.

The command writes the gene-level values that go into COCONUT as CSV files,
so that ``quantile-ties`` can run on real series (REG-005). The tool lives in
``tests/parity/measurements/measure_register_effects.py``. It is a script, so
pytest does not collect it. These tests load it by path.

The download of GEO data needs the network, so the pipeline stages are
replaced by small fakes. Everything else runs for real: the split into
control and disease samples, the CSV files, the printed commands, and a
round trip into ``quantile-ties``.
"""

from __future__ import annotations

import importlib.util
import shlex
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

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


def _dataset(
    classes: dict[str, Any],
    genes: list[str],
    *,
    start: float = 1.0,
    pheno_names: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """One gene-level dataset: ``genes`` (genes x samples) and ``pheno``.

    Values count up from ``start`` along the genes of each sample, so every
    cell is easy to find in a test.
    """
    samples = list(classes)
    values = {
        sample: [start + 10 * column + row for row in range(len(genes))]
        for column, sample in enumerate(samples)
    }
    frame = pd.DataFrame(values, index=genes)
    pheno = pd.DataFrame({"class": list(classes.values())}, index=pheno_names or samples)
    return {"genes": frame, "pheno": pheno}


def _two_platforms() -> dict[str, dict[str, pd.DataFrame]]:
    """Two datasets on two platforms, each with controls and disease samples."""
    genes = ["g1", "g2", "g3"]
    return {
        "GSE1_GPL570": _dataset({"a1": 0, "a2": 1, "a3": 0, "a4": 1}, genes, start=1.0),
        "GSE2_GPL6244": _dataset({"b1": 0, "b2": 1, "b3": 1}, genes, start=100.0),
    }


class TestPlatformOf:
    @pytest.mark.parametrize(
        ("name", "platform"),
        [
            ("GSE11909_GPL96", "GPL96"),
            ("GSE50635_GPL6244", "GPL6244"),
            ("GSE1_GPL570", "GPL570"),
        ],
    )
    def test_reads_the_platform_at_the_end_of_the_name(
        self, tool: ModuleType, name: str, platform: str
    ) -> None:
        assert tool.platform_of(name) == platform

    @pytest.mark.parametrize("name", ["GSE1", "GSE1_GPL570_extra", "GPL570", "GSE1_GPLx", ""])
    def test_a_name_without_a_platform_at_the_end_gives_none(
        self, tool: ModuleType, name: str
    ) -> None:
        assert tool.platform_of(name) is None


class TestSplitGeneLevel:
    def test_each_dataset_gives_a_control_and_a_disease_block(self, tool: ModuleType) -> None:
        blocks, notes = tool.split_gene_level(_two_platforms())

        assert notes == []
        assert [(b.name, b.group) for b in blocks] == [
            ("GSE1_GPL570", "control"),
            ("GSE1_GPL570", "disease"),
            ("GSE2_GPL6244", "control"),
            ("GSE2_GPL6244", "disease"),
        ]
        assert [b.platform for b in blocks] == ["GPL570", "GPL570", "GPL6244", "GPL6244"]

    def test_samples_go_to_the_group_of_their_class(self, tool: ModuleType) -> None:
        blocks, _ = tool.split_gene_level(_two_platforms())

        by_key = {(b.name, b.group): b for b in blocks}
        assert list(by_key[("GSE1_GPL570", "control")].frame.columns) == ["a1", "a3"]
        assert list(by_key[("GSE1_GPL570", "disease")].frame.columns) == ["a2", "a4"]
        assert list(by_key[("GSE2_GPL6244", "control")].frame.columns) == ["b1"]
        assert list(by_key[("GSE2_GPL6244", "disease")].frame.columns) == ["b2", "b3"]

    def test_values_are_the_gene_level_values_of_those_samples(self, tool: ModuleType) -> None:
        blocks, _ = tool.split_gene_level(_two_platforms())

        control = next(b for b in blocks if (b.name, b.group) == ("GSE1_GPL570", "control"))
        # Sample a3 is the third column: 1 + 10 * 2 = 21 on g1, then 22, 23.
        assert control.frame["a3"].tolist() == [21.0, 22.0, 23.0]
        assert control.frame["a1"].tolist() == [1.0, 2.0, 3.0]

    def test_only_genes_that_every_dataset_has_are_kept(self, tool: ModuleType) -> None:
        data = {
            "GSE1_GPL570": _dataset({"a1": 0, "a2": 1}, ["g1", "g2", "g3", "g4"]),
            "GSE2_GPL570": _dataset({"b1": 0, "b2": 1}, ["g2", "g3", "g4", "g5"]),
        }

        blocks, _ = tool.split_gene_level(data)

        for block in blocks:
            assert list(block.frame.index) == ["g2", "g3", "g4"]

    def test_datasets_without_a_shared_gene_are_rejected(self, tool: ModuleType) -> None:
        data = {
            "GSE1_GPL570": _dataset({"a1": 0, "a2": 1}, ["g1"]),
            "GSE2_GPL570": _dataset({"b1": 0, "b2": 1}, ["g2"]),
        }

        with pytest.raises(ValueError, match="No common genes"):
            tool.split_gene_level(data)

    def test_a_disease_sample_is_any_sample_that_is_not_a_control(self, tool: ModuleType) -> None:
        """COCONUT takes controls as class 0 and disease as ``!= 0``. A missing label counts."""
        data = {"GSE1_GPL570": _dataset({"s1": 0, "s2": 1, "s3": np.nan, "s4": 2}, ["g1", "g2"])}

        blocks, _ = tool.split_gene_level(data)

        by_group = {b.group: b for b in blocks}
        assert list(by_group["control"].frame.columns) == ["s1"]
        assert list(by_group["disease"].frame.columns) == ["s2", "s3", "s4"]

    def test_a_dataset_with_no_labels_is_skipped_and_named(self, tool: ModuleType) -> None:
        data = {
            "GSE1_GPL570": _dataset({"a1": 0, "a2": 1}, ["g1", "g2"]),
            "GSE2_GPL6244": _dataset({"b1": np.nan, "b2": np.nan}, ["g1", "g2"]),
        }

        blocks, notes = tool.split_gene_level(data)

        assert {b.name for b in blocks} == {"GSE1_GPL570"}
        assert notes == ["GSE2_GPL6244: skipped, the samples have no class labels"]

    def test_a_pheno_table_without_a_class_column_is_skipped(self, tool: ModuleType) -> None:
        data = {"GSE1_GPL570": _dataset({"a1": 0, "a2": 1}, ["g1"])}
        data["GSE1_GPL570"]["pheno"] = data["GSE1_GPL570"]["pheno"].rename(columns={"class": "x"})

        blocks, notes = tool.split_gene_level(data)

        assert blocks == []
        assert "no class labels" in notes[0]

    def test_a_dataset_without_controls_has_no_control_block(self, tool: ModuleType) -> None:
        data = {"GSE1_GPL570": _dataset({"a1": 1, "a2": 1}, ["g1"])}

        blocks, notes = tool.split_gene_level(data)

        assert [b.group for b in blocks] == ["disease"]
        assert notes == ["GSE1_GPL570: no control samples, no control file"]

    def test_a_dataset_without_disease_samples_has_no_disease_block(self, tool: ModuleType) -> None:
        data = {"GSE1_GPL570": _dataset({"a1": 0, "a2": 0}, ["g1"])}

        blocks, notes = tool.split_gene_level(data)

        assert [b.group for b in blocks] == ["control"]
        assert notes == ["GSE1_GPL570: no disease samples, no disease file"]

    def test_samples_are_matched_by_name_like_coconut(self, tool: ModuleType) -> None:
        """A pheno row with no data column is ignored. No matching name at all skips the dataset."""
        extra = _dataset({"a1": 0, "a2": 1, "a3": 1}, ["g1"])
        extra["genes"] = extra["genes"][["a1", "a2"]]  # a3 has no data
        renamed = _dataset({"b1": 0, "b2": 1}, ["g1"], pheno_names=["X1", "X2"])
        data = {"GSE1_GPL570": extra, "GSE2_GPL570": renamed}

        blocks, notes = tool.split_gene_level(data)

        by_key = {(b.name, b.group): b for b in blocks}
        assert list(by_key[("GSE1_GPL570", "disease")].frame.columns) == ["a2"]
        assert {b.name for b in blocks} == {"GSE1_GPL570"}
        assert "no sample name is in both" in notes[0]

    def test_a_name_without_a_platform_gives_a_block_with_none(self, tool: ModuleType) -> None:
        blocks, _ = tool.split_gene_level({"MY_SERIES": _dataset({"a": 0, "b": 1}, ["g1"])})

        assert [b.platform for b in blocks] == [None, None]

    def test_the_input_is_not_changed(self, tool: ModuleType) -> None:
        data = _two_platforms()
        before = {name: ds["genes"].copy() for name, ds in data.items()}

        tool.split_gene_level(data)

        for name, frame in before.items():
            pd.testing.assert_frame_equal(data[name]["genes"], frame)


class TestWriteBlocks:
    def test_one_file_per_block_named_by_dataset_and_group(
        self, tool: ModuleType, tmp_path: Path
    ) -> None:
        blocks, _ = tool.split_gene_level(_two_platforms())

        paths = tool.write_gene_level_blocks(blocks, tmp_path / "out")

        assert [p.name for p in paths] == [
            "GSE1_GPL570_control.csv",
            "GSE1_GPL570_disease.csv",
            "GSE2_GPL6244_control.csv",
            "GSE2_GPL6244_disease.csv",
        ]
        assert all(p.exists() for p in paths)

    def test_the_folder_is_created_when_missing(self, tool: ModuleType, tmp_path: Path) -> None:
        blocks, _ = tool.split_gene_level(_two_platforms())
        folder = tmp_path / "a" / "b"

        tool.write_gene_level_blocks(blocks, folder)

        assert folder.is_dir()

    def test_unsafe_characters_in_a_name_become_underscores(self, tool: ModuleType) -> None:
        block = tool.GeneLevelBlock("GSE 1/x&y_GPL1", "GPL1", "control", pd.DataFrame())

        assert block.file_name == "GSE_1_x_y_GPL1_control.csv"

    def test_the_file_has_genes_in_rows_and_a_gene_header(
        self, tool: ModuleType, tmp_path: Path
    ) -> None:
        blocks, _ = tool.split_gene_level(_two_platforms())

        first, *_ = tool.write_gene_level_blocks(blocks, tmp_path)

        lines = first.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "gene,a1,a3"
        assert lines[1] == "g1,1.0,21.0"

    def test_the_files_are_read_back_by_quantile_ties(
        self, tool: ModuleType, tmp_path: Path
    ) -> None:
        """Two datasets on one platform join into one block, on the shared samples."""
        data = {
            "GSE1_GPL570": _dataset({"a1": 0, "a2": 1}, ["g1", "g2", "g3"]),
            "GSE2_GPL570": _dataset({"b1": 0, "b2": 1}, ["g1", "g2", "g3"], start=50.0),
        }
        blocks, _ = tool.split_gene_level(data)
        paths = tool.write_gene_level_blocks(blocks, tmp_path)
        controls = [
            f"{p.stem}={b.platform}={p}"
            for b, p in zip(blocks, paths, strict=True)
            if b.group == "control"
        ]

        joined = tool._read_series(controls)

        assert list(joined) == ["GPL570"]
        assert joined["GPL570"].shape == (3, 2)
        assert list(joined["GPL570"].columns) == [
            "GSE1_GPL570_control:a1",
            "GSE2_GPL570_control:b1",
        ]


class TestCommands:
    def _write(self, tool: ModuleType, tmp_path: Path, data: dict[str, Any]):
        blocks, _ = tool.split_gene_level(data)
        return blocks, tool.write_gene_level_blocks(blocks, tmp_path)

    def test_one_command_for_the_controls_then_one_for_the_disease_samples(
        self, tool: ModuleType, tmp_path: Path
    ) -> None:
        blocks, paths = self._write(tool, tmp_path, _two_platforms())

        commands = tool.quantile_ties_commands(blocks, paths)

        assert len(commands) == 2
        assert commands[0].count("--series") == 2
        assert "GSE1_GPL570_control=GPL570=" in commands[0]
        assert "GSE2_GPL6244_control=GPL6244=" in commands[0]
        assert "_disease" not in commands[0]
        assert "GSE1_GPL570_disease=GPL570=" in commands[1]
        assert "_control" not in commands[1]

    def test_a_command_is_a_valid_shell_line_that_ends_without_a_backslash(
        self, tool: ModuleType, tmp_path: Path
    ) -> None:
        blocks, paths = self._write(tool, tmp_path, _two_platforms())

        command = tool.quantile_ties_commands(blocks, paths)[0]

        assert not command.rstrip().endswith("\\")
        words = shlex.split(command.replace("\\\n", " "))
        assert words[:3] == [
            "python",
            "tests/parity/measurements/measure_register_effects.py",
            "quantile-ties",
        ]
        assert words[3] == "--series"

    def test_a_path_with_a_space_is_quoted(self, tool: ModuleType, tmp_path: Path) -> None:
        blocks, paths = self._write(tool, tmp_path / "my folder", _two_platforms())

        command = tool.quantile_ties_commands(blocks, paths)[0]

        words = shlex.split(command.replace("\\\n", " "))
        spec = words[4]
        assert spec.endswith("GSE1_GPL570_control.csv")
        assert "my folder" in spec

    def test_a_group_without_files_has_no_command(self, tool: ModuleType, tmp_path: Path) -> None:
        blocks, paths = self._write(
            tool, tmp_path, {"GSE1_GPL570": _dataset({"a1": 0, "a2": 0}, ["g1"])}
        )

        commands = tool.quantile_ties_commands(blocks, paths)

        assert len(commands) == 1
        assert "_control=" in commands[0]

    def test_an_unknown_platform_gets_the_placeholder(
        self, tool: ModuleType, tmp_path: Path
    ) -> None:
        blocks, paths = self._write(
            tool, tmp_path, {"MY_SERIES": _dataset({"a": 0, "b": 1}, ["g1"])}
        )

        commands = tool.quantile_ties_commands(blocks, paths)

        assert f"MY_SERIES_control={tool.UNKNOWN_PLATFORM}=" in commands[0]

    def test_no_blocks_give_no_commands(self, tool: ModuleType) -> None:
        assert tool.quantile_ties_commands([], []) == []


def _install_fake_pipeline(
    monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, Any]], errors: list[str] | None = None
) -> None:
    """Replace the three library modules ``build_gene_level`` imports."""
    errors = errors or []
    parent = ModuleType("metaintegrator")
    parent.__path__ = []  # type: ignore[attr-defined]
    config_module = ModuleType("metaintegrator.meta_analysis_config")
    runner = ModuleType("metaintegrator.meta_analysis_runner")
    integration = ModuleType("metaintegrator.coconut_integration")

    def load_config_file(path: str) -> dict[str, Any]:
        calls.append(("load", path))
        return {"raw": path}

    def validate_config(raw: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        calls.append(("validate", raw))
        return {"validated": raw}, errors

    def download(config: dict[str, Any]) -> list[str]:
        calls.append(("download", config))
        return ["dataset"]

    def build(datasets: list[str]) -> dict[str, Any]:
        calls.append(("build", datasets))
        return {"meta": datasets}

    def label(meta: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        calls.append(("label", (meta, config)))
        return {"labeled": meta}

    class Integrator:
        def gene_level_meta(self, meta: dict[str, Any]) -> dict[str, Any]:
            calls.append(("gene_level", meta))
            return {"GSE1_GPL570": "gene-level"}

    config_module.load_config_file = load_config_file  # type: ignore[attr-defined]
    config_module.validate_config = validate_config  # type: ignore[attr-defined]
    runner._download_datasets = download  # type: ignore[attr-defined]
    runner._build_meta_object = build  # type: ignore[attr-defined]
    runner._label_samples = label  # type: ignore[attr-defined]
    integration.COCONUTIntegrator = Integrator  # type: ignore[attr-defined]
    for name, module in {
        "metaintegrator": parent,
        "metaintegrator.meta_analysis_config": config_module,
        "metaintegrator.meta_analysis_runner": runner,
        "metaintegrator.coconut_integration": integration,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


class TestBuildGeneLevel:
    def test_runs_the_pipeline_stages_in_order(
        self, tool: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, Any]] = []
        _install_fake_pipeline(monkeypatch, calls)

        result = tool.build_gene_level("config.yaml")

        assert [name for name, _ in calls] == [
            "load",
            "validate",
            "download",
            "build",
            "label",
            "gene_level",
        ]
        assert calls[0][1] == "config.yaml"
        assert result == {"GSE1_GPL570": "gene-level"}

    def test_each_stage_gets_the_output_of_the_one_before(
        self, tool: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, Any]] = []
        _install_fake_pipeline(monkeypatch, calls)

        tool.build_gene_level("config.yaml")

        by_name = dict(calls)
        assert by_name["download"] == {"validated": {"raw": "config.yaml"}}
        assert by_name["build"] == ["dataset"]
        assert by_name["label"] == ({"meta": ["dataset"]}, {"validated": {"raw": "config.yaml"}})
        assert by_name["gene_level"] == {"labeled": {"meta": ["dataset"]}}

    def test_an_invalid_config_lists_every_error_and_downloads_nothing(
        self, tool: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, Any]] = []
        _install_fake_pipeline(monkeypatch, calls, errors=["no datasets", "no labeling"])

        with pytest.raises(ValueError, match="no datasets\n  no labeling"):
            tool.build_gene_level("config.yaml")

        assert "download" not in [name for name, _ in calls]


class TestCommandLine:
    def _run(self, tool: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, data: Any):
        monkeypatch.setattr(tool, "build_gene_level", lambda path: data)
        out = tmp_path / "gene_level"
        tool.main(["export-gene-level", "--config", "c.yaml", "--output-dir", str(out)])
        return out

    def test_writes_the_files_and_prints_a_table_and_the_next_commands(
        self,
        tool: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        out = self._run(tool, monkeypatch, tmp_path, _two_platforms())

        text = capsys.readouterr().out
        assert sorted(p.name for p in out.iterdir()) == [
            "GSE1_GPL570_control.csv",
            "GSE1_GPL570_disease.csv",
            "GSE2_GPL6244_control.csv",
            "GSE2_GPL6244_disease.csv",
        ]
        assert "Wrote 4 file(s)" in text
        assert "GSE1_GPL570_control.csv" in text
        assert "Next, measure the controls and the disease samples separately:" in text
        assert text.count("quantile-ties") == 2
        assert "Left out" not in text
        assert tool.UNKNOWN_PLATFORM not in text

    def test_names_what_was_left_out(
        self,
        tool: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        data = {
            "GSE1_GPL570": _dataset({"a1": 0, "a2": 1}, ["g1", "g2"]),
            "GSE2_GPL6244": _dataset({"b1": np.nan, "b2": np.nan}, ["g1", "g2"]),
        }

        self._run(tool, monkeypatch, tmp_path, data)

        text = capsys.readouterr().out
        assert "Left out:" in text
        assert "GSE2_GPL6244: skipped, the samples have no class labels" in text

    def test_warns_when_a_platform_is_unknown(
        self,
        tool: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        self._run(tool, monkeypatch, tmp_path, {"MY_SERIES": _dataset({"a": 0, "b": 1}, ["g1"])})

        text = capsys.readouterr().out
        assert f"Replace {tool.UNKNOWN_PLATFORM} in the commands below" in text

    def test_an_invalid_config_exits_with_a_message(
        self, tool: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def broken(path: str) -> dict[str, Any]:
            raise ValueError("The config is not valid:\n  no datasets")

        monkeypatch.setattr(tool, "build_gene_level", broken)

        with pytest.raises(SystemExit) as info:
            tool.main(["export-gene-level", "--config", "c.yaml", "--output-dir", str(tmp_path)])

        assert "no datasets" in str(info.value)
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        "argv", [["export-gene-level"], ["export-gene-level", "--config", "c"]]
    )
    def test_both_options_are_required(self, tool: ModuleType, argv: list[str]) -> None:
        with pytest.raises(SystemExit):
            tool.main(argv)

    def test_the_printed_commands_run_and_measure_each_platform(
        self,
        tool: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Export, copy the printed control command, run it. This is the user's path."""
        rng = np.random.default_rng(7)
        genes = [f"g{i}" for i in range(40)]
        data: dict[str, Any] = {}
        for name in ("GSE1_GPL570", "GSE2_GPL6244"):
            frame = pd.DataFrame(
                rng.normal(8, 2, size=(40, 6)).round(1),
                index=genes,
                columns=[f"{name}_s{i}" for i in range(6)],
            )
            pheno = pd.DataFrame({"class": [0, 0, 0, 1, 1, 1]}, index=frame.columns)
            data[name] = {"genes": frame, "pheno": pheno}
        self._run(tool, monkeypatch, tmp_path, data)
        printed = capsys.readouterr().out
        control = next(
            block
            for block in printed.split("\n\n")
            if block.startswith("python") and "_control=" in block
        )

        argv = shlex.split(control.replace("\\\n", " "))
        tool.main(argv[2:])

        text = capsys.readouterr().out
        assert "6 samples, 2 platform(s)." in text
        assert "GPL570" in text and "GPL6244" in text
