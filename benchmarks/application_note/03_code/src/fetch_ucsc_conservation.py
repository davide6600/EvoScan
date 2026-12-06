"""
Fetch and cache raw GRCh38 evolutionary conservation tracks (phyloP470wayBW and
phastCons470way) from the UCSC Genome Browser REST API across all human benchmark
windows defined in 02_data/processed/loci_manifest.json.

Offline-first: reuses existing per-window cache files under
02_data/processed/ucsc_cache/ unless --force-refresh is specified.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

UCSC_API_URL = "https://api.genome.ucsc.edu/getData/track"
UCSC_TRACKS: Tuple[str, ...] = ("phyloP470wayBW", "phastCons470way")


def resolve_paper_path(raw_path: str | Path, paper_root: Path) -> Path:
    """Resolve a manifest path relative to `paper_root` when not already absolute."""
    p = Path(raw_path)
    return p if p.is_absolute() else (paper_root / p)


def _fetch_ucsc_track_window(
    chrom: str,
    start_1based: int,
    end_1based: int,
    track: str,
    timeout: int = 30,
    max_retries: int = 3,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Query UCSC REST API `/getData/track` using 0-based half-open [start_1based - 1, end_1based)
    coordinates and expand bigWig intervals into a per-base float64 array.
    """
    start_0 = int(start_1based) - 1
    end_0 = int(end_1based)
    length_bp = end_0 - start_0
    if length_bp <= 0:
        raise ValueError(f"Invalid window bounds [{start_1based}, {end_1based}] for {chrom}.")

    params = {
        "genome": "hg38",
        "track": track,
        "chrom": chrom,
        "start": start_0,
        "end": end_0,
    }

    last_err: Optional[Exception] = None
    payload: Optional[Dict[str, Any]] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(UCSC_API_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            if "error" in payload:
                raise RuntimeError(f"UCSC API error for {track} {chrom}:{start_0}-{end_0}: {payload['error']}")
            break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < max_retries:
                time.sleep(0.75 * attempt)

    if payload is None:
        raise RuntimeError(
            f"Failed to fetch UCSC track '{track}' for {chrom}:{start_0}-{end_0}: {last_err}"
        ) from last_err

    values = np.full(length_bp, np.nan, dtype=np.float64)
    items = payload.get(track, [])
    for item in items:
        s0 = max(start_0, int(item["start"]))
        e0 = min(end_0, int(item["end"]))
        if e0 > s0:
            values[s0 - start_0 : e0 - start_0] = float(item["value"])

    return values, payload


def fetch_or_load_ucsc_cache(
    windows: List[Dict[str, Any]],
    cache_dir: Path,
    force_refresh: bool = False,
) -> Tuple[pd.DataFrame, float, int, List[Dict[str, Any]]]:
    """
    Load per-window UCSC conservation tracks from disk cache, or fetch missing windows
    from the UCSC hg38 REST API and persist both raw JSON and per-window CSV.gz caches.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_dfs: List[pd.DataFrame] = []
    window_logs: List[Dict[str, Any]] = []
    total_fetch_s = 0.0
    cache_hits = 0

    for w in windows:
        wid = str(w["window_id"])
        chrom = str(w["chrom"])
        start_1 = int(w["start_1based"])
        end_1 = int(w["end_1based"])
        length_bp = int(w["length_bp"])
        cache_csv = cache_dir / f"{wid}__ucsc_conservation.csv.gz"

        if cache_csv.exists() and not force_refresh:
            t0 = time.perf_counter()
            w_df = pd.read_csv(cache_csv)
            elapsed = time.perf_counter() - t0
            if len(w_df) != length_bp or not all(t in w_df.columns for t in UCSC_TRACKS):
                raise RuntimeError(
                    f"Corrupt UCSC cache file {cache_csv}: expected {length_bp} rows and {UCSC_TRACKS}."
                )
            all_dfs.append(w_df)
            cache_hits += 1
            window_logs.append(
                {
                    "window_id": wid,
                    "chrom": chrom,
                    "length_bp": length_bp,
                    "source": "disk_cache",
                    "elapsed_seconds": round(elapsed, 4),
                    "missing_phyloP": int(w_df["phyloP470wayBW"].isna().sum()),
                    "missing_phastCons": int(w_df["phastCons470way"].isna().sum()),
                }
            )
            continue

        t0 = time.perf_counter()
        track_arrays: Dict[str, np.ndarray] = {}
        for track in UCSC_TRACKS:
            arr, payload = _fetch_ucsc_track_window(chrom, start_1, end_1, track=track)
            track_arrays[track] = arr
            raw_json_path = cache_dir / f"{wid}__{track}.json"
            raw_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        elapsed = time.perf_counter() - t0
        total_fetch_s += elapsed

        w_df = pd.DataFrame(
            {
                "window_id": wid,
                "chrom": chrom,
                "pos_1based": np.arange(start_1, end_1 + 1, dtype=int),
                "local_pos_1based": np.arange(1, length_bp + 1, dtype=int),
                "phyloP470wayBW": track_arrays["phyloP470wayBW"],
                "phastCons470way": track_arrays["phastCons470way"],
            }
        )
        w_df.to_csv(cache_csv, index=False, compression="gzip")
        all_dfs.append(w_df)
        window_logs.append(
            {
                "window_id": wid,
                "chrom": chrom,
                "length_bp": length_bp,
                "source": "ucsc_rest_api",
                "elapsed_seconds": round(elapsed, 4),
                "missing_phyloP": int(w_df["phyloP470wayBW"].isna().sum()),
                "missing_phastCons": int(w_df["phastCons470way"].isna().sum()),
            }
        )

    combined = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    return combined, total_fetch_s, cache_hits, window_logs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch and cache raw UCSC hg38 phyloP470wayBW and phastCons470way conservation tracks."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["HBB", "SORT1", "BRCA1"],
        choices=["HBB", "SORT1", "BRCA1"],
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-query UCSC REST API even if cached files already exist.",
    )
    args = parser.parse_args()

    paper_root = Path(__file__).resolve().parents[2]
    proc_dir = paper_root / "02_data" / "processed"
    manifest_path = resolve_paper_path("02_data/processed/loci_manifest.json", paper_root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cache_dir = resolve_paper_path("02_data/processed/ucsc_cache", paper_root)

    windows_to_fetch: List[Dict[str, Any]] = []
    for ds_name in args.datasets:
        ds_meta = manifest["datasets"][ds_name]
        if not ds_meta.get("human_grch38_eligible", False):
            continue
        windows_to_fetch.extend(ds_meta["windows"])

    df, fetch_s, cache_hits, logs = fetch_or_load_ucsc_cache(
        windows=windows_to_fetch,
        cache_dir=cache_dir,
        force_refresh=args.force_refresh,
    )
    print(
        f"UCSC conservation ready: {len(logs)} windows ({len(df)} bases), "
        f"cache_hits={cache_hits}, live_fetch_seconds={fetch_s:.3f}"
    )
    for row in logs:
        print(
            f"  {row['window_id']}: {row['chrom']} ({row['length_bp']} bp) | "
            f"source={row['source']} | missing_phyloP={row['missing_phyloP']} | "
            f"missing_phastCons={row['missing_phastCons']}"
        )


if __name__ == "__main__":
    main()
