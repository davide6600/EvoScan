"""
Prepare and verify GRCh38-aligned MaveDB benchmark datasets for EvoScan.
Reads raw MaveDB files in 02_data/raw/ (read-only), verifies 100% reference
base identity against Ensembl GRCh38, and writes normalized CSVs and a
loci manifest into 02_data/processed/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

COMPLEMENT = str.maketrans("ACGT", "TGCA")
ENSEMBL_BASE = "https://rest.ensembl.org/sequence/region/human"


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


def load_cached_loci_sequences(manifest_path: Path) -> Dict[Tuple[str, int, int], str]:
    """Load verified GRCh38 forward-strand sequences from an existing loci_manifest.json."""
    if not manifest_path.is_file():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    cached: Dict[Tuple[str, int, int], str] = {}
    for info in (manifest.get("datasets") or {}).values():
        if not info.get("human_grch38_eligible", False):
            continue
        for win in info.get("windows") or []:
            chrom = str(win.get("chrom", ""))
            start = win.get("start_1based")
            end = win.get("end_1based")
            seq = str(win.get("sequence_grch38_fwd", "")).strip().upper()
            if chrom and start is not None and end is not None and seq:
                if len(seq) == int(end) - int(start) + 1:
                    cached[(chrom, int(start), int(end))] = seq
    return cached


def fetch_ensembl_grch38(
    chrom_no_chr: str,
    start: int,
    end: int,
    *,
    cached_windows: Optional[Dict[Tuple[str, int, int], str]] = None,
    offline: bool = False,
) -> str:
    chrom_clean = str(chrom_no_chr).replace("chr", "")
    cache_key = (f"chr{chrom_clean}", int(start), int(end))
    expected_len = int(end) - int(start) + 1

    if offline:
        if cached_windows and cache_key in cached_windows and len(cached_windows[cache_key]) == expected_len:
            return cached_windows[cache_key]
        raise RuntimeError(
            f"Offline mode requested, but {cache_key[0]}:{start}-{end} was not found in loci_manifest.json cache."
        )

    url = f"{ENSEMBL_BASE}/{chrom_clean}:{start}..{end}:1?content-type=text/plain"
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        return resp.text.strip().upper()
    except requests.RequestException as exc:
        if cached_windows and cache_key in cached_windows and len(cached_windows[cache_key]) == expected_len:
            warnings.warn(
                f"Ensembl REST unreachable ({exc}); falling back to cached sequence for {cache_key[0]}:{start}-{end}.",
                RuntimeWarning,
                stacklevel=2,
            )
            return cached_windows[cache_key]
        raise


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative_posix(path: Path, paper_root: Path) -> str:
    return path.relative_to(paper_root).as_posix() if path.is_relative_to(paper_root) else path.as_posix()


def normalize_sul1_dataset(
    raw_dir: Path, proc_dir: Path, paper_root: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Normalize Saccharomyces cerevisiae SUL1 promoter saturation mutagenesis
    (urn:mavedb:00000009-a-1, Rich et al. Genetics 2016) as a non-human
    control where AlphaGenome Atlas (GRCh38/mm10) cannot operate.
    """
    urn = "urn:mavedb:00000009-a-1"
    slug = urn.replace(":", "_")
    meta = json.loads((raw_dir / f"{slug}_meta.json").read_text(encoding="utf-8"))
    df = pd.read_csv(raw_dir / f"{slug}_scores.csv", low_memory=False)

    target_seq = meta["targetGenes"][0]["targetSequence"]["sequence"].strip().upper()
    snv_re = re.compile(r"^n\.(\d+)([ACGT])>([ACGT])$")

    rows: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        hgvs = str(r["hgvs_nt"])
        m = snv_re.match(hgvs)
        if not m or pd.isna(r["score"]):
            continue
        local_pos = int(m.group(1))
        ref_b = m.group(2)
        alt_b = m.group(3)
        if target_seq[local_pos - 1] != ref_b:
            raise ValueError(f"SUL1: ref mismatch at {hgvs}: expected {target_seq[local_pos - 1]}, got {ref_b}")

        score = float(r["score"])
        rows.append(
            {
                "dataset": "SUL1",
                "urn": urn,
                "organism": "Saccharomyces cerevisiae",
                "window_id": "SUL1_locus",
                "chrom": "sacCer_SUL1_promoter",
                "window_start": 1,
                "window_end": len(target_seq),
                "pos_1based": local_pos,
                "local_pos_1based": local_pos,
                "strand": "+",
                "ref_grch38": ref_b,
                "alt_grch38": alt_b,
                "hgvs_nt": hgvs,
                "score": score,
                "abs_score": abs(score),
                "is_effect_5pct": int(abs(score) >= 0.05),
                "is_deleterious_5pct": int(score <= -0.05),
            }
        )

    out_df = pd.DataFrame(rows).sort_values(["pos_1based", "alt_grch38"]).reset_index(drop=True)
    out_csv = proc_dir / "sul1_variants.csv"
    out_df.to_csv(out_csv, index=False)

    base_root = paper_root if paper_root is not None else proc_dir.parents[1]
    return {
        "dataset": "SUL1",
        "urn": urn,
        "organism": "Saccharomyces cerevisiae",
        "human_grch38_eligible": False,
        "grch38_verified": False,
        "n_snvs": int(len(out_df)),
        "n_effect_5pct": int(out_df["is_effect_5pct"].sum()),
        "n_deleterious_5pct": int(out_df["is_deleterious_5pct"].sum()),
        "processed_csv": _relative_posix(out_csv, base_root),
        "processed_sha256": sha256_file(out_csv),
        "windows": [
            {
                "window_id": "SUL1_locus",
                "chrom": "sacCer_SUL1_promoter",
                "start_1based": 1,
                "end_1based": len(target_seq),
                "length_bp": len(target_seq),
                "sequence_grch38_fwd": target_seq,
            }
        ],
    }


def normalize_mpra_dataset(
    name: str,
    urn: str,
    chrom: str,
    expected_start: int,
    expected_end: int,
    raw_dir: Path,
    proc_dir: Path,
    paper_root: Optional[Path] = None,
    cached_windows: Optional[Dict[Tuple[str, int, int], str]] = None,
    offline: bool = False,
) -> Dict[str, Any]:
    slug = urn.replace(":", "_")
    meta = json.loads((raw_dir / f"{slug}_meta.json").read_text(encoding="utf-8"))
    df = pd.read_csv(raw_dir / f"{slug}_scores.csv")

    target_seq = meta["targetGenes"][0]["targetSequence"]["sequence"].strip().upper()
    grch38_seq = fetch_ensembl_grch38(
        chrom.replace("chr", ""),
        expected_start,
        expected_end,
        cached_windows=cached_windows,
        offline=offline,
    )
    if target_seq != grch38_seq:
        raise ValueError(
            f"{name}: MaveDB targetSequence does not match Ensembl GRCh38 {chrom}:{expected_start}-{expected_end}"
        )

    rows: List[Dict[str, Any]] = []
    snv_re = re.compile(r"^n\.(\d+)([ACGT])>([ACGT])$")
    for _, r in df.iterrows():
        hgvs = str(r["hgvs_nt"])
        m = snv_re.match(hgvs)
        if not m:
            continue
        local_pos = int(m.group(1))
        ref_b = m.group(2)
        alt_b = m.group(3)
        if target_seq[local_pos - 1] != ref_b:
            raise ValueError(f"{name}: ref mismatch at {hgvs}: expected {target_seq[local_pos - 1]}, got {ref_b}")

        g_pos = expected_start + local_pos - 1
        p_val = float(r["p-value"])
        score = float(r["score"])
        rows.append(
            {
                "dataset": name,
                "urn": urn,
                "window_id": f"{name}_locus",
                "chrom": chrom,
                "window_start": expected_start,
                "window_end": expected_end,
                "pos_1based": g_pos,
                "local_pos_1based": local_pos,
                "strand": "+",
                "ref_grch38": ref_b,
                "alt_grch38": alt_b,
                "hgvs_nt": hgvs,
                "score": score,
                "abs_score": abs(score),
                "p_value": p_val,
                "is_functional_p05": int(p_val < 0.05),
                "is_functional_p01": int(p_val < 0.01),
            }
        )

    out_df = pd.DataFrame(rows).sort_values(["pos_1based", "alt_grch38"]).reset_index(drop=True)
    out_csv = proc_dir / f"{name.lower()}_variants.csv"
    out_df.to_csv(out_csv, index=False)

    base_root = paper_root if paper_root is not None else proc_dir.parents[1]
    return {
        "dataset": name,
        "urn": urn,
        "organism": "Homo sapiens",
        "human_grch38_eligible": True,
        "grch38_verified": True,
        "n_snvs": int(len(out_df)),
        "n_functional_p05": int(out_df["is_functional_p05"].sum()),
        "processed_csv": _relative_posix(out_csv, base_root),
        "processed_sha256": sha256_file(out_csv),
        "windows": [
            {
                "window_id": f"{name}_locus",
                "chrom": chrom,
                "start_1based": expected_start,
                "end_1based": expected_end,
                "length_bp": len(grch38_seq),
                "sequence_grch38_fwd": grch38_seq,
            }
        ],
    }


def normalize_brca1_dataset(
    raw_dir: Path,
    proc_dir: Path,
    paper_root: Optional[Path] = None,
    cached_windows: Optional[Dict[Tuple[str, int, int], str]] = None,
    offline: bool = False,
) -> Dict[str, Any]:
    urn = "urn:mavedb:00000097-0-2"
    slug = urn.replace(":", "_")
    df_scores = pd.read_csv(raw_dir / f"{slug}_scores.csv")
    variants_json = json.loads((raw_dir / f"{slug}_variants.json").read_text(encoding="utf-8"))

    # Map variantUrn -> mapped GRCh38 genomic info, protein consequence & cDNA position (including 5' UTR c.-N)
    cdna_to_genomic: Dict[int, int] = {}
    urn_to_genomic: Dict[str, Tuple[int, str, str]] = {}
    urn_to_protein: Dict[str, Tuple[str, str]] = {}
    cdna_anchor_re = re.compile(r"^NM_007294\.3:c\.(-?\d+)[ACGT]>[ACGT]$")

    for item in variants_json:
        v_urn = item["variantUrn"]
        g = (item.get("mapped") or {}).get("genomic")
        c = (item.get("mapped") or {}).get("cdna") or item.get("hgvsNt")
        p_info = (item.get("mapped") or {}).get("protein")
        if p_info:
            p_hgvs = str(p_info.get("hgvs", ""))
            p_alt = p_info.get("alt")
            if p_alt == "=":
                p_conseq = "Synonymous"
            elif p_alt in ("Ter", "*"):
                p_conseq = "Nonsense"
            elif p_alt is None:
                p_conseq = "Start_loss"
            else:
                p_conseq = "Missense"
        else:
            p_hgvs = ""
            p_conseq = "Noncoding_or_UTR"
        urn_to_protein[v_urn] = (p_hgvs, p_conseq)
        if g and g.get("position"):
            g_pos = int(g["position"])
            g_ref = str(g["ref"]).upper()
            g_alt = str(g["alt"]).upper()
            urn_to_genomic[v_urn] = (g_pos, g_ref, g_alt)
            if c and isinstance(c.get("position"), int):
                cdna_to_genomic[int(c["position"])] = g_pos
            else:
                hgvs_str = str((item.get("hgvsNt") or {}).get("hgvs", ""))
                m_c = cdna_anchor_re.match(hgvs_str)
                if m_c:
                    cdna_to_genomic[int(m_c.group(1))] = g_pos

    # Resolve intronic splice-flanking variants (BRCA1 is on '-' strand of chr17)
    intron_re = re.compile(r"^NM_007294\.3:c\.(-?\d+)([+-])(\d+)([ACGT])>([ACGT])$")
    utr5_exonic_re = re.compile(r"^NM_007294\.3:c\.-\d+[ACGT]>[ACGT]$")

    resolved_records: List[Dict[str, Any]] = []
    unmapped_count = 0

    for _, row in df_scores.iterrows():
        v_urn = str(row["accession"])
        hgvs = str(row["hgvs_nt"])
        score = float(row["score"])

        if v_urn in urn_to_genomic:
            g_pos, g_ref, g_alt = urn_to_genomic[v_urn]
        else:
            m_int = intron_re.match(hgvs)
            if not m_int:
                unmapped_count += 1
                continue
            anchor_c = int(m_int.group(1))
            sign = m_int.group(2)
            offset = int(m_int.group(3))
            c_ref = m_int.group(4)
            c_alt = m_int.group(5)
            if anchor_c not in cdna_to_genomic:
                unmapped_count += 1
                continue
            anchor_g = cdna_to_genomic[anchor_c]
            # BRCA1 is on minus strand: +offset moves 3' on transcript -> smaller chr17 pos
            g_pos = anchor_g - offset if sign == "+" else anchor_g + offset
            g_ref = c_ref.translate(COMPLEMENT)
            g_alt = c_alt.translate(COMPLEMENT)

        # Official Findlay et al. (2018) functional thresholds in MaveDB metadata
        if score <= -1.328:
            func_class = "Non-functional"
        elif score < -0.748:
            func_class = "Intermediate"
        else:
            func_class = "Functional"

        p_hgvs, p_conseq = urn_to_protein.get(v_urn, ("", "Noncoding_or_UTR"))
        if intron_re.match(hgvs):
            var_region = "Intronic_Splice"
        elif utr5_exonic_re.match(hgvs):
            var_region = "UTR5_Exonic"
        else:
            var_region = "Coding_Exonic"

        resolved_records.append(
            {
                "dataset": "BRCA1",
                "urn": urn,
                "chrom": "chr17",
                "pos_1based": g_pos,
                "strand": "-",
                "ref_grch38": g_ref,
                "alt_grch38": g_alt,
                "hgvs_nt": hgvs,
                "hgvs_pro": p_hgvs,
                "protein_consequence": p_conseq,
                "variant_region": var_region,
                "score": score,
                "abs_score": abs(score),
                "functional_class": func_class,
                "is_non_functional": int(score <= -1.328),
            }
        )

    if unmapped_count > 0:
        raise ValueError(f"BRCA1: {unmapped_count} variants could not be mapped to GRCh38.")

    # Cluster into exon windows (<= 1000 bp each, with 12 bp flanking padding for 6-mer context)
    positions_sorted = sorted(set(r["pos_1based"] for r in resolved_records))
    clusters: List[Tuple[int, int]] = []
    c_start = positions_sorted[0]
    c_end = positions_sorted[0]
    for p in positions_sorted[1:]:
        if p - c_start + 1 <= 800 and p - c_end <= 200:
            c_end = p
        else:
            clusters.append((c_start, c_end))
            c_start = c_end = p
    clusters.append((c_start, c_end))

    windows_meta: List[Dict[str, Any]] = []
    pos_to_window: Dict[int, Tuple[str, int, int]] = {}
    for idx, (cs, ce) in enumerate(clusters, start=1):
        # Pad 12 bp on each side (2 x 6-mer context) while keeping length well below 1000 bp
        ws = cs - 12
        we = ce + 12
        wid = f"BRCA1_win_{idx:02d}"
        seq_fwd = fetch_ensembl_grch38("17", ws, we, cached_windows=cached_windows, offline=offline)
        windows_meta.append(
            {
                "window_id": wid,
                "chrom": "chr17",
                "start_1based": ws,
                "end_1based": we,
                "length_bp": len(seq_fwd),
                "sequence_grch38_fwd": seq_fwd,
            }
        )
        for p in range(cs, ce + 1):
            pos_to_window[p] = (wid, ws, we)

    # Verify 100% GRCh38 reference base match across all 3,893 BRCA1 variants
    seq_lookup = {w["window_id"]: w["sequence_grch38_fwd"] for w in windows_meta}
    for rec in resolved_records:
        wid, ws, we = pos_to_window[rec["pos_1based"]]
        local_pos = rec["pos_1based"] - ws + 1
        expected_ref = seq_lookup[wid][local_pos - 1]
        if rec["ref_grch38"] != expected_ref:
            raise ValueError(
                f"BRCA1 GRCh38 ref mismatch at chr17:{rec['pos_1based']} ({rec['hgvs_nt']}): "
                f"computed {rec['ref_grch38']} != Ensembl {expected_ref}"
            )
        rec["window_id"] = wid
        rec["window_start"] = ws
        rec["window_end"] = we
        rec["local_pos_1based"] = local_pos

    out_df = pd.DataFrame(resolved_records).sort_values(["pos_1based", "alt_grch38"]).reset_index(drop=True)
    out_csv = proc_dir / "brca1_variants.csv"
    out_df.to_csv(out_csv, index=False)

    base_root = paper_root if paper_root is not None else proc_dir.parents[1]
    return {
        "dataset": "BRCA1",
        "urn": urn,
        "organism": "Homo sapiens",
        "human_grch38_eligible": True,
        "grch38_verified": True,
        "n_snvs": int(len(out_df)),
        "n_non_functional": int(out_df["is_non_functional"].sum()),
        "n_windows": len(windows_meta),
        "processed_csv": _relative_posix(out_csv, base_root),
        "processed_sha256": sha256_file(out_csv),
        "windows": windows_meta,
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare and verify MaveDB benchmark datasets.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use cached GRCh38 sequences from loci_manifest.json without querying Ensembl REST.",
    )
    parser.add_argument(
        "--manifest-cache",
        type=Path,
        default=None,
        help="Optional path to an existing loci_manifest.json cache (defaults to 02_data/processed/loci_manifest.json).",
    )
    args = parser.parse_args(argv)

    paper_root = Path(__file__).resolve().parents[2]
    raw_dir = paper_root / "02_data" / "raw"
    proc_dir = paper_root / "02_data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = proc_dir / "loci_manifest.json"
    cache_path = args.manifest_cache if args.manifest_cache is not None else manifest_path
    cached_windows = load_cached_loci_sequences(cache_path)

    hbb_info = normalize_mpra_dataset(
        name="HBB",
        urn="urn:mavedb:00000018-a-1",
        chrom="chr11",
        expected_start=5227022,
        expected_end=5227208,
        raw_dir=raw_dir,
        proc_dir=proc_dir,
        paper_root=paper_root,
        cached_windows=cached_windows,
        offline=args.offline,
    )
    sort1_info = normalize_mpra_dataset(
        name="SORT1",
        urn="urn:mavedb:00000029-a-1",
        chrom="chr1",
        expected_start=109274652,
        expected_end=109275251,
        raw_dir=raw_dir,
        proc_dir=proc_dir,
        paper_root=paper_root,
        cached_windows=cached_windows,
        offline=args.offline,
    )
    brca1_info = normalize_brca1_dataset(
        raw_dir=raw_dir,
        proc_dir=proc_dir,
        paper_root=paper_root,
        cached_windows=cached_windows,
        offline=args.offline,
    )
    sul1_info = normalize_sul1_dataset(raw_dir=raw_dir, proc_dir=proc_dir, paper_root=paper_root)

    manifest = {
        "assembly": "GRCh38",
        "datasets": {
            "HBB": hbb_info,
            "SORT1": sort1_info,
            "BRCA1": brca1_info,
            "SUL1": sul1_info,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for k, v in manifest["datasets"].items():
        print(f"{k}: n_snvs={v['n_snvs']}, windows={len(v['windows'])}, grch38_verified={v['grch38_verified']}")


if __name__ == "__main__":
    main()
