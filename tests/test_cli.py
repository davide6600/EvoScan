"""
Unit tests for the EvoScan CLI entrypoint (evoscan.cli).
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from evoscan import __version__
from evoscan.cli import run_cli


def test_cli_local_biophysics_outputs(tmp_path: Path):
    out_csv = tmp_path / "tidy.csv"
    out_wide = tmp_path / "wide.csv"
    out_json = tmp_path / "meta.json"

    meta = run_cli(
        [
            "--engine",
            "local",
            "--model-id",
            "simulation-biophysics-engine",
            "--sequence",
            "ATGCATGCATGC",
            "--out-csv",
            str(out_csv),
            "--out-wide-csv",
            str(out_wide),
            "--out-json",
            str(out_json),
        ]
    )

    assert meta["sequence_length"] == 12
    assert meta["variants_scored"] == 48
    assert out_csv.exists()
    assert out_wide.exists()
    assert out_json.exists()

    tidy_df = pd.read_csv(out_csv)
    assert len(tidy_df) == 48
    assert {"Position", "WT_Base", "Mutant_Base", "Delta_Score_LLR"}.issubset(tidy_df.columns)

    wide_df = pd.read_csv(out_wide, index_col=0)
    assert wide_df.shape == (4, 12)

    loaded_meta = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded_meta["elapsed_seconds"] >= 0.0


def test_cli_fasta_input(tmp_path: Path):
    fasta_file = tmp_path / "test.fasta"
    fasta_file.write_text(">test_locus\nGCTATAAAAGGG\n", encoding="utf-8")

    meta = run_cli(
        [
            "--engine",
            "local",
            "--model-id",
            "simulation-biophysics-engine",
            "--fasta",
            str(fasta_file),
        ]
    )
    assert meta["sequence_length"] == 12


def test_cli_validation_errors():
    with pytest.raises(ValueError, match="Provide either --sequence or --fasta"):
        run_cli(["--engine", "local", "--model-id", "simulation-biophysics-engine"])

    with pytest.raises(ValueError, match="Provide --region"):
        run_cli(["--engine", "alphagenome"])


def test_cli_module_invocation(tmp_path: Path):
    out_json = tmp_path / "subprocess_meta.json"
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evoscan.cli",
            "--engine",
            "local",
            "--model-id",
            "simulation-biophysics-engine",
            "--sequence",
            "ACGTACGTACGT",
            "--out-json",
            str(out_json),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_json.exists()


def test_cli_version_flag():
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "-m", "evoscan.cli", "--version"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == f"evoscan {__version__}"
