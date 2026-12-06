"""
EvoScan Command-Line Interface (CLI): Reproducible batch saturation mutagenesis
via either the local Foundation Model / Bio-Physics engine or Google DeepMind
AlphaGenome Atlas gRPC engine.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from evoscan import __version__
from evoscan.alphagenome_engine import (
    AlphaGenomeEngine,
    MODALITY_OPTIONS,
    parse_genomic_region,
)
from evoscan.model import DEFAULT_MODEL_ID, EvoScanEngine
from evoscan.utils import (
    clean_and_validate_dna,
    format_results_to_dataframe,
    parse_fasta,
)


def _load_sequence_from_args(sequence: Optional[str], fasta_path: Optional[str]) -> str:
    """Resolves and validates a DNA sequence from --sequence or --fasta."""
    if sequence:
        raw = sequence
    elif fasta_path:
        text = Path(fasta_path).read_text(encoding="utf-8")
        records = parse_fasta(text)
        if not records:
            raise ValueError(f"No FASTA records found in {fasta_path}.")
        raw = next(iter(records.values()))
    else:
        raise ValueError("Provide either --sequence or --fasta when using --engine local.")

    cleaned, is_valid, msg, _ = clean_and_validate_dna(raw, allow_n=False)
    if not is_valid:
        raise ValueError(msg)
    return cleaned


def build_parser() -> argparse.ArgumentParser:
    """Constructs the argument parser for the EvoScan CLI."""
    parser = argparse.ArgumentParser(
        prog="evoscan",
        description="EvoScan CLI for dual-engine zero-shot in silico saturation mutagenesis.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--engine",
        choices=["local", "alphagenome"],
        default="local",
        help="Scoring engine: 'local' (Nucleotide Transformer / Bio-Physics) or 'alphagenome' (Cloud gRPC).",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        default=None,
        help="Raw DNA sequence for local engine.",
    )
    parser.add_argument(
        "--fasta",
        type=str,
        default=None,
        help="Path to FASTA file for local engine (uses first record).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID or 'simulation-biophysics-engine' (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--mode",
        choices=["marginal", "masked"],
        default="marginal",
        help="Local scoring mode: 'marginal' (1-pass WT) or 'masked' (per-6-mer MLM scan).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="PyTorch compute device for local engine.",
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable FP16 half precision on CUDA.",
    )
    parser.add_argument(
        "--region",
        type=str,
        default=None,
        help="GRCh38 genomic interval ('chr:start-end') for AlphaGenome engine.",
    )
    parser.add_argument(
        "--modality",
        choices=list(MODALITY_OPTIONS.keys()),
        default="AVI_SCORE",
        help="AlphaGenome scoring modality.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional AlphaGenome API key (defaults to ALPHAGENOME_API_KEY env var, then ~/.env when omitted; pass '' to skip ~/.env).",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default=None,
        help="Output path for tidy long-format variant CSV.",
    )
    parser.add_argument(
        "--out-wide-csv",
        type=str,
        default=None,
        help="Output path for 4 x L wide-format score matrix CSV.",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Output path for run metadata and hardware telemetry JSON.",
    )
    return parser


def run_cli(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    """Executes the EvoScan CLI workflow and returns run metadata."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.engine == "local":
        seq = _load_sequence_from_args(args.sequence, args.fasta)
        device = None if args.device == "auto" else args.device
        engine = EvoScanEngine(
            model_id=args.model_id,
            device=device,
            use_half_precision=not args.no_fp16,
        )
        loaded = engine.load_model()

        use_cuda = engine.device == "cuda" and torch.cuda.is_available() and not engine._is_simulation
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        score_matrix, meta = engine.score_sequence(seq, mode=args.mode)
        if use_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if use_cuda else 0.0
        )

        wide_df, tidy_df = format_results_to_dataframe(score_matrix, seq, is_phred=False)
        run_meta: Dict[str, Any] = {
            **meta,
            "requested_model_id": args.model_id,
            "model_loaded_from_hf": bool(loaded and not engine._is_simulation),
            "sequence_length": len(seq),
            "variants_scored": int(len(tidy_df)),
            "elapsed_seconds": round(elapsed, 4),
            "peak_vram_mb": peak_vram_mb,
            "use_half_precision": bool(engine.use_half_precision),
        }
    else:
        if not args.region:
            raise ValueError("Provide --region 'chr:start-end' when using --engine alphagenome.")
        chrom, start, end = parse_genomic_region(args.region)
        ag_engine = AlphaGenomeEngine(api_key=args.api_key)

        t0 = time.perf_counter()
        score_matrix, ref_seq, tidy_df, meta = ag_engine.score_genomic_interval(
            chrom=chrom,
            start_1_based=start,
            end_1_based=end,
            modality=args.modality,
        )
        elapsed = time.perf_counter() - t0
        wide_df, _ = format_results_to_dataframe(
            score_matrix, ref_seq, is_phred=(args.modality == "AVI_SCORE"), metric_name=args.modality
        )
        run_meta = {
            **meta,
            "engine": "alphagenome-atlas-grpc",
            "elapsed_seconds": round(elapsed, 4),
            "peak_vram_mb": 0.0,
        }

    if args.out_csv:
        out_csv_path = Path(args.out_csv)
        out_csv_path.parent.mkdir(parents=True, exist_ok=True)
        tidy_df.to_csv(out_csv_path, index=False)

    if args.out_wide_csv:
        out_wide_path = Path(args.out_wide_csv)
        out_wide_path.parent.mkdir(parents=True, exist_ok=True)
        wide_df.to_csv(out_wide_path)

    if args.out_json:
        out_json_path = Path(args.out_json)
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    return run_meta


def main() -> int:
    """CLI entrypoint."""
    try:
        meta = run_cli()
        print(json.dumps(meta, indent=2))
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
