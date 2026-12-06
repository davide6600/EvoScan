"""
BRCA1 NT-v2-500m Diagnostic Script:
Evaluates InstaDeepAI/nucleotide-transformer-v2-500m-multi-species (FP16) across all
13 BRCA1 SGE windows (N = 3,893 SNVs) to diagnose sub-random masked scoring and
fragment-vs-context effects:
  (a) native (122-133 bp) single-frame marginal & masked + native 6-frame shift-avg marginal
  (b) centered 1,000 bp GRCh38 context single-frame marginal & masked
  (c) centered 1,000 bp GRCh38 context 6-frame shift-averaged marginal
(6-frame masked on 1,000 bp is omitted by design to stay within the < 2 min budget.)
Outputs 02_data/processed/brca1_nt_diagnostic.csv and caches 1,000 bp windows in
02_data/processed/brca1_context_windows_grch38.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
import torch

from run_benchmark import (
    ALPHABET,
    _ensure_evoscan_importable,
    _normalize_evoscan_repo,
    compute_brca1_strata,
    evaluate_predictions,
    resolve_paper_path,
)

ENSEMBL_BASE = "https://rest.ensembl.org/sequence/region/human"
MODEL_ID = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"


def fetch_brca1_context_windows(
    manifest: Dict[str, Any],
    cache_path: Path,
    force_refresh: bool = False,
) -> List[Dict[str, Any]]:
    """
    Fetch and cache centered 1,000 bp GRCh38 chr17 sequences for all 13 BRCA1 windows.
    Offline-first: reuses `cache_path` when present unless `force_refresh=True`.
    """
    if cache_path.exists() and not force_refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) == len(manifest["datasets"]["BRCA1"]["windows"]):
            return cached

    out: List[Dict[str, Any]] = []
    for w in manifest["datasets"]["BRCA1"]["windows"]:
        wid = str(w["window_id"])
        chrom = str(w["chrom"])
        c_start = int(w["start_1based"])
        c_end = int(w["end_1based"])
        native_seq = str(w["sequence_grch38_fwd"])
        native_len = len(native_seq)
        mid = (c_start + c_end) // 2
        width = 1000
        ws = mid - (width // 2) + 1
        we = ws + width - 1
        url = f"{ENSEMBL_BASE}/{chrom.replace('chr', '')}:{ws}..{we}:1?content-type=text/plain"

        last_err: Exception | None = None
        seq = ""
        for attempt in range(1, 4):
            try:
                resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                seq = resp.text.strip().upper()
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < 3:
                    time.sleep(0.75 * attempt)
        if not seq:
            raise RuntimeError(f"Failed to fetch 1,000 bp GRCh38 context for {wid}: {last_err}") from last_err

        offset = c_start - ws
        if len(seq) != width or seq[offset : offset + native_len] != native_seq:
            raise ValueError(
                f"{wid} 1,000 bp Ensembl sequence (len={len(seq)}) does not center cleanly on native locus."
            )

        out.append(
            {
                "window_id": wid,
                "chrom": chrom,
                "native_start_1based": c_start,
                "native_end_1based": c_end,
                "native_len": native_len,
                "native_sequence": native_seq,
                "context_1000_start_1based": ws,
                "context_1000_end_1based": we,
                "offset_in_1000bp": offset,
                "sequence_1000bp": seq,
            }
        )

    cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def score_window_with_framing(
    engine: Any,
    sequence: str,
    mode: str,
    offset: int,
    native_len: int,
    six_frame: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Score a window with either single-frame (`s=0`) or 6-frame shift averaging (`s=0..5`),
    returning `(4 x native_len)` matrix and per-position frame coverage counts.
    """
    if not six_frame:
        mat, _ = engine.score_sequence(sequence, mode=mode)
        sub = mat[:, offset : offset + native_len].astype(np.float64)
        counts = np.ones(native_len, dtype=int)
        return sub, counts

    sum_mat = np.zeros((4, native_len), dtype=np.float64)
    counts = np.zeros(native_len, dtype=int)
    for s in range(6):
        shifted = sequence[s:]
        mat_s, _ = engine.score_sequence(shifted, mode=mode)
        start_local = max(0, s - offset)
        end_local = min(native_len, int(mat_s.shape[1]) + s - offset)
        if end_local > start_local:
            sh_start = offset + start_local - s
            sh_end = offset + end_local - s
            sum_mat[:, start_local:end_local] += mat_s[:, sh_start:sh_end]
            counts[start_local:end_local] += 1

    avg_mat = sum_mat / np.maximum(counts, 1)[None, :]
    return avg_mat, counts


def main() -> None:
    t_script0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="Run BRCA1 NT-v2-500m context & 6-frame diagnostic.")
    env_evoscan = os.environ.get("EVOSCAN_REPO", "").strip()
    parser.add_argument(
        "--evoscan-repo",
        type=_normalize_evoscan_repo,
        default=Path(env_evoscan) if env_evoscan else None,
        help="Optional path to local EvoScan repository (defaults to EVOSCAN_REPO env var or installed evoscan package).",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-refresh-windows", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    _ensure_evoscan_importable(args.evoscan_repo)
    from evoscan.model import EvoScanEngine

    paper_root = Path(__file__).resolve().parents[2]
    proc_dir = resolve_paper_path("02_data/processed", paper_root)
    manifest = json.loads((proc_dir / "loci_manifest.json").read_text(encoding="utf-8"))
    variants_df = pd.read_csv(resolve_paper_path(manifest["datasets"]["BRCA1"]["processed_csv"], paper_root))
    brca1_windows = fetch_brca1_context_windows(
        manifest,
        proc_dir / "brca1_context_windows_grch38.json",
        force_refresh=args.force_refresh_windows,
    )

    use_fp16 = not args.no_fp16
    use_cuda = args.device == "cuda" and torch.cuda.is_available()
    engine = EvoScanEngine(model_id=MODEL_ID, device=args.device, use_half_precision=use_fp16)
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    loaded = engine.load_model()
    if not loaded or engine._is_simulation:
        raise RuntimeError(f"Failed to load {MODEL_ID} on {args.device}")

    # Explicit warmup for both marginal and masked CUDA kernels
    _ = engine.score_sequence("ATGCATGCATGCATGCATGCATGCATGCAT", mode="marginal")
    _ = engine.score_sequence("ATGCATGCATGCATGCATGCATGCATGCAT", mode="masked")
    if use_cuda:
        torch.cuda.synchronize()

    conditions = [
        ("native_single_marginal", "native_122-133bp", "single_frame", "marginal", False, False),
        ("native_single_masked", "native_122-133bp", "single_frame", "masked", False, False),
        ("native_6frame_marginal", "native_122-133bp", "6frame_shift_avg", "marginal", False, True),
        ("context1000_single_marginal", "1000bp", "single_frame", "marginal", True, False),
        ("context1000_single_masked", "1000bp", "single_frame", "masked", True, False),
        ("context1000_6frame_marginal", "1000bp", "6frame_shift_avg", "marginal", True, True),
    ]

    diagnostic_rows: List[Dict[str, Any]] = []
    target_splits = {"Coding_Exonic", "Missense", "Intronic/Splice"}

    for cond_name, ctx_label, framing_label, mode, use_1000, six_frame in conditions:
        print(f"BRCA1 Diagnostic | {cond_name} ({ctx_label}, {framing_label}, {mode})...", flush=True)
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        pred_rows: List[Dict[str, Any]] = []
        min_snv_frame_cov = 6 if six_frame else 1
        for w in brca1_windows:
            wid = w["window_id"]
            native_len = int(w["native_len"])
            seq = w["sequence_1000bp"] if use_1000 else w["native_sequence"]
            offset = int(w["offset_in_1000bp"]) if use_1000 else 0

            mat, counts = score_window_with_framing(
                engine=engine,
                sequence=seq,
                mode=mode,
                offset=offset,
                native_len=native_len,
                six_frame=six_frame,
            )
            w_vars = variants_df[variants_df["window_id"] == wid]
            for pos_1based in w_vars["local_pos_1based"].unique():
                min_snv_frame_cov = min(min_snv_frame_cov, int(counts[int(pos_1based) - 1]))

            for pos_idx in range(native_len):
                local_pos = pos_idx + 1
                for b_idx, alt_base in enumerate(ALPHABET):
                    pred_rows.append(
                        {
                            "window_id": wid,
                            "local_pos_1based": local_pos,
                            "alt_grch38": alt_base,
                            "pred_raw": float(mat[b_idx, pos_idx]),
                        }
                    )

        if use_cuda:
            torch.cuda.synchronize()
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        else:
            peak_vram_mb = 0.0
        infer_s = round(time.perf_counter() - t0, 4)

        if six_frame and min_snv_frame_cov != 6:
            raise RuntimeError(f"{cond_name}: expected 6-frame coverage for all SNVs, got min={min_snv_frame_cov}")

        pred_df = pd.DataFrame(pred_rows)
        merged = variants_df.merge(pred_df, on=["window_id", "local_pos_1based", "alt_grch38"], how="inner")
        if len(merged) != len(variants_df):
            raise RuntimeError(f"{cond_name}: matched {len(merged)}/{len(variants_df)} variants.")

        full_metrics = evaluate_predictions(
            merged, "BRCA1", is_phred=False, n_bootstrap=args.n_bootstrap, seed=args.seed
        )
        diagnostic_rows.append(
            {
                "condition": cond_name,
                "context_label": ctx_label,
                "framing": framing_label,
                "mode": mode,
                "model": MODEL_ID,
                "split": "Full",
                "n_variants": int(len(merged)),
                "inference_seconds": infer_s,
                "peak_vram_mb": peak_vram_mb,
                "min_frame_coverage": min_snv_frame_cov,
                **full_metrics,
            }
        )

        for split_name, sub_mask in compute_brca1_strata(merged):
            if split_name not in target_splits:
                continue
            sub_df = merged.loc[sub_mask].reset_index(drop=True)
            sm = evaluate_predictions(
                sub_df, "BRCA1", is_phred=False, n_bootstrap=args.n_bootstrap, seed=args.seed
            )
            diagnostic_rows.append(
                {
                    "condition": cond_name,
                    "context_label": ctx_label,
                    "framing": framing_label,
                    "mode": mode,
                    "model": MODEL_ID,
                    "split": split_name,
                    "n_variants": int(len(sub_df)),
                    "inference_seconds": infer_s,
                    "peak_vram_mb": peak_vram_mb,
                    "min_frame_coverage": min_snv_frame_cov,
                    **sm,
                }
            )

    del engine
    if use_cuda:
        torch.cuda.empty_cache()

    total_script_s = round(time.perf_counter() - t_script0, 3)
    out_df = pd.DataFrame(diagnostic_rows)
    out_df["total_script_seconds"] = total_script_s
    out_path = proc_dir / "brca1_nt_diagnostic.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\n=== BRCA1 NT-v2-500m DIAGNOSTIC (total runtime {total_script_s:.2f} s) ===")
    print(out_df[["condition", "split", "inference_seconds", "peak_vram_mb", "spearman_abs", "auroc", "auroc_cluster_ci95", "auprc"]].to_string(index=False))


if __name__ == "__main__":
    main()
