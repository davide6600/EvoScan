"""
Genomic Context Window Ablation for Nucleotide Transformer in EvoScan.
Evaluates native MaveDB length (187 bp HBB / 600 bp SORT1), 1,000 bp, and 4,000 bp
GRCh38 centered contexts across nt-v2-100m, nt-v2-500m, and nt-500m-human-ref,
always scoring the exact same central 561 (HBB) and 1,790 (SORT1) SNVs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import requests
import torch

from run_benchmark import (
    ALPHABET,
    _ensure_evoscan_importable,
    _normalize_evoscan_repo,
    evaluate_predictions,
    resolve_paper_path,
)

ENSEMBL_BASE = "https://rest.ensembl.org/sequence/region/human"

NT_MODELS = [
    "InstaDeepAI/nucleotide-transformer-v2-100m-multi-species",
    "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
    "InstaDeepAI/nucleotide-transformer-500m-human-ref",
]


def fetch_centered_grch38_windows(manifest: Dict[str, Any], cache_path: Path) -> Dict[str, Any]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    out: Dict[str, Any] = {}
    for ds_name in ("HBB", "SORT1"):
        w = manifest["datasets"][ds_name]["windows"][0]
        chrom = w["chrom"]
        c_start = int(w["start_1based"])
        c_end = int(w["end_1based"])
        native_seq = w["sequence_grch38_fwd"]
        native_len = len(native_seq)
        mid = (c_start + c_end) // 2

        ds_windows: List[Dict[str, Any]] = [
            {
                "context_label": f"native_{native_len}bp",
                "target_bp": native_len,
                "start_1based": c_start,
                "end_1based": c_end,
                "offset_in_window": 0,
                "sequence": native_seq,
            }
        ]
        for width in (1000, 4000):
            ws = mid - (width // 2) + 1
            we = ws + width - 1
            url = f"{ENSEMBL_BASE}/{chrom.replace('chr', '')}:{ws}..{we}:1?content-type=text/plain"
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            seq = resp.text.strip().upper()
            offset = c_start - ws
            if seq[offset : offset + native_len] != native_seq:
                raise ValueError(f"{ds_name} {width}bp sequence does not center cleanly on native locus.")
            ds_windows.append(
                {
                    "context_label": f"{width}bp",
                    "target_bp": width,
                    "start_1based": ws,
                    "end_1based": we,
                    "offset_in_window": offset,
                    "sequence": seq,
                }
            )
        out[ds_name] = ds_windows

    cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EvoScan genomic context window ablation.")
    env_evoscan = os.environ.get("EVOSCAN_REPO", "").strip()
    parser.add_argument(
        "--evoscan-repo",
        type=_normalize_evoscan_repo,
        default=Path(env_evoscan) if env_evoscan else None,
        help="Optional path to local EvoScan repository (defaults to EVOSCAN_REPO env var or installed evoscan package).",
    )
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    _ensure_evoscan_importable(args.evoscan_repo)
    from evoscan.model import EvoScanEngine

    paper_root = Path(__file__).resolve().parents[2]
    proc_dir = paper_root / "02_data" / "processed"
    manifest = json.loads((proc_dir / "loci_manifest.json").read_text(encoding="utf-8"))
    context_windows = fetch_centered_grch38_windows(manifest, proc_dir / "context_windows_grch38.json")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows: List[Dict[str, Any]] = []

    for model_id in NT_MODELS:
        engine = EvoScanEngine(model_id=model_id, device=device, use_half_precision=True)
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        loaded = engine.load_model()
        if not loaded or engine._is_simulation:
            raise RuntimeError(f"Could not load {model_id} on {device}")

        # Explicit warmup pass for both marginal and masked CUDA kernels
        _ = engine.score_sequence("ATGCATGCATGCATGCATGCATGCATGCAT", mode="marginal")
        _ = engine.score_sequence("ATGCATGCATGCATGCATGCATGCATGCAT", mode="masked")
        if device == "cuda":
            torch.cuda.synchronize()

        n_reps = 3
        for ds_name in ("HBB", "SORT1"):
            variants_df = pd.read_csv(
                resolve_paper_path(manifest["datasets"][ds_name]["processed_csv"], paper_root)
            )
            native_len = len(manifest["datasets"][ds_name]["windows"][0]["sequence_grch38_fwd"])

            for cw in context_windows[ds_name]:
                seq = cw["sequence"]
                offset = int(cw["offset_in_window"])
                for mode in ("marginal", "masked"):
                    print(f"Context Ablation | {ds_name} | {model_id.split('/')[-1]} | {cw['context_label']} | {mode}", flush=True)
                    rep_durations: List[float] = []
                    peak_vram = 0.0
                    matrix = None
                    for rep in range(n_reps):
                        if device == "cuda":
                            torch.cuda.reset_peak_memory_stats()
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        mat_rep, _ = engine.score_sequence(seq, mode=mode)
                        if device == "cuda":
                            torch.cuda.synchronize()
                            peak_vram = max(peak_vram, round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2))
                        rep_durations.append(time.perf_counter() - t0)
                        if rep == 0:
                            matrix = mat_rep

                    med_elapsed = float(np.median(rep_durations))
                    min_elapsed = float(np.min(rep_durations))
                    max_elapsed = float(np.max(rep_durations))

                    # Extract strictly the central native_len positions (1..native_len)
                    sub_matrix = matrix[:, offset : offset + native_len]
                    pred_rows = []
                    for pos_idx in range(native_len):
                        for b_idx, alt_base in enumerate(ALPHABET):
                            pred_rows.append(
                                {
                                    "local_pos_1based": pos_idx + 1,
                                    "alt_grch38": alt_base,
                                    "pred_raw": float(sub_matrix[b_idx, pos_idx]),
                                }
                            )
                    pred_df = pd.DataFrame(pred_rows)
                    merged = variants_df.merge(pred_df, on=["local_pos_1based", "alt_grch38"], how="inner")
                    if len(merged) != len(variants_df):
                        raise RuntimeError(f"Mismatch: {len(merged)} != {len(variants_df)}")

                    metrics = evaluate_predictions(merged, ds_name, is_phred=False, n_bootstrap=2000, seed=42)
                    rows.append(
                        {
                            "dataset": ds_name,
                            "model": model_id.split("/")[-1],
                            "context_label": cw["context_label"],
                            "context_bp": int(cw["target_bp"]),
                            "mode": mode,
                            "timing_reps": n_reps,
                            "inference_seconds": round(med_elapsed, 4),
                            "inference_min_max_s": f"[{min_elapsed:.4f}, {max_elapsed:.4f}]",
                            "peak_vram_mb": peak_vram,
                            "n_variants": int(len(merged)),
                            **metrics,
                        }
                    )

        del engine
        if device == "cuda":
            torch.cuda.empty_cache()

    out_df = pd.DataFrame(rows)
    out_path = proc_dir / "context_ablation_summary.csv"
    out_df.to_csv(out_path, index=False)
    print("\n=== CONTEXT ABLATION SUMMARY ===")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
