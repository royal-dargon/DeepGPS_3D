#!/usr/bin/env python
"""
build_opencell_loc_labels.py — Build localization label table for all OpenCell proteins.

Label sources (in priority order):
  1. opencell-localization-annotations.csv  [PRIMARY — directly from OpenCell imaging database]
     Grade selection: grade_3 first; if empty, grade_2.
     Multi-annotation: keep FIRST term only (highest confidence per OpenCell grading).
  2. protein_misloc_dataset_split.csv  [cross-check for WT reference proteins]
     Used for genes NOT in OpenCell annotations or as consistency verification.
  3. UniProt REST API  [fallback for proteins missing OpenCell annotations]

OpenCell → 8-class mapping (biologically motivated):
  ─────────────────────────────────────────────────────────────────────
  cytoplasmic     → cytoplasm (0)   Diffuse cytoplasmic distribution
  big_aggregates  → cytoplasm (0)   Large aggregates, typically cytoplasmic
  er              → ER (1)          Endoplasmic reticulum
  nucleoplasm     → nucleus (2)     Diffuse nuclear (nucleoplasm)
  chromatin       → nucleus (2)     Chromatin-associated (nuclear DNA regions)
  nuclear_punctae → nucleus (2)     Nuclear speckles/bodies (sub-nuclear structures)
  nuclear_membrane→ nucleus (2)     Nuclear envelope (boundary of nucleus; also continuous
                                    with ER outer membrane, but functionally nuclear)
  nucleolus_gc    → nucleus (2)     Nucleolus granular component (sub-nuclear)
  nucleolus_fc_dfc→ nucleus (2)     Nucleolus fibrillar center/dense fibrillar component
  mitochondria    → mitochondria(3) Mitochondria
  membrane        → plasma_membrane(4) Cell/plasma membrane (outer boundary)
  cell_contact    → plasma_membrane(4) Cell-cell junctions (adherens, tight junctions) at PM
  focal_adhesions → plasma_membrane(4) ECM-plasma membrane interface (integrin complexes)
  golgi           → Golgi (5)       Golgi apparatus
  vesicles        → vesicles (6)    Secretory/endocytic vesicles, lysosomes, endosomes
  centrosome      → cytoskeleton(7) Centrosome/MTOC (microtubule organizing center)
  cytoskeleton    → cytoskeleton(7) Cytoskeleton (actin, microtubules, intermediate filaments)
  ─────────────────────────────────────────────────────────────────────

Outputs:
  data/opencell_loc_labels.csv:
    gene, loc_class, loc_name, opencell_primary_term, opencell_grade, source, raw_annotation

Usage:
    python build_opencell_loc_labels.py \\
        --opencell_annot opencell-localization-annotations.csv \\
        --opencell_tsv   ../../../data/opencell_proteins.tsv \\
        --misloc_csv     ../../../data/mutation_localization/train_pairs.csv \\
        --out            ../../../data/mutation_localization/opencell_loc_labels.csv \\
        [--query_uniprot true]   # optional UniProt fallback
"""

import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Tuple
import urllib.request
import urllib.parse

# ── 8-class label system (matches finetune_esm / mutloc_conditioner.py) ──
LOCATION_NAMES = [
    "cytoplasm", "ER", "nucleus", "mitochondria",
    "plasma_membrane", "Golgi", "vesicles", "cytoskeleton",
]
LOC_MAP = {n: i for i, n in enumerate(LOCATION_NAMES)}
LOC_MAP["Vesicles"] = 6

# ── OpenCell term → 8-class (all 17 atomic terms, biologically motivated) ──
OPENCELL_TERM_MAP: Dict[str, str] = {
    # Cytoplasm
    "cytoplasmic":      "cytoplasm",
    "big_aggregates":   "cytoplasm",   # large protein aggregates; co-annotated with cytoplasmic
    # Endoplasmic reticulum
    "er":               "ER",
    # Nucleus (all sub-nuclear compartments)
    "nucleoplasm":      "nucleus",
    "chromatin":        "nucleus",
    "nuclear_punctae":  "nucleus",     # nuclear speckles / Cajal bodies / PML bodies
    "nuclear_membrane": "nucleus",     # nuclear envelope (outer membrane → also ER, but nuclear boundary)
    "nucleolus_gc":     "nucleus",     # nucleolus granular component
    "nucleolus_fc_dfc": "nucleus",     # nucleolus fibrillar center / dense fibrillar component
    # Mitochondria
    "mitochondria":     "mitochondria",
    # Plasma membrane
    "membrane":         "plasma_membrane",
    "cell_contact":     "plasma_membrane",   # cell-cell junctions (E-cadherin, ZO-1, etc.)
    "focal_adhesions":  "plasma_membrane",   # integrin-based ECM-PM interface
    # Golgi
    "golgi":            "Golgi",
    # Vesicles (endo-/secretory compartments)
    "vesicles":         "vesicles",
    # Cytoskeleton
    "centrosome":       "cytoskeleton",  # MTOC; microtubule organizing center
    "cytoskeleton":     "cytoskeleton",
}


def opencell_term_to_class(raw: str) -> Tuple[Optional[int], str, str]:
    """
    Select primary term and map to 8-class from raw OpenCell annotation string.
    Takes the FIRST semicolon-separated term (highest confidence).

    Returns: (loc_class_int or None, loc_name, primary_term)
    """
    if not raw or not raw.strip():
        return None, "unknown", ""
    # First term only (user requirement: keep the first localization)
    first = raw.strip().split(";")[0].strip()
    loc_name = OPENCELL_TERM_MAP.get(first)
    if loc_name is None:
        return None, "unknown", first
    lc = LOC_MAP.get(loc_name, -1)
    return lc if lc >= 0 else None, loc_name, first


# ── UniProt fallback mapping (same as before) ───────────────────────────────
UNIPROT_TERM_MAP = [
    ("nuclear pore",        "nucleus"), ("nuclear envelope", "nucleus"),
    ("nucleoplasm",         "nucleus"), ("nucleolus",         "nucleus"),
    ("nucleus",             "nucleus"), ("chromatin",         "nucleus"),
    ("mitochondrion",       "mitochondria"), ("mitochondrial", "mitochondria"),
    ("endoplasmic reticulum", "ER"),    ("sarcoplasmic reticulum", "ER"),
    ("golgi apparatus",     "Golgi"),   ("golgi",             "Golgi"),
    ("trans-golgi",         "Golgi"),
    ("cell membrane",       "plasma_membrane"), ("plasma membrane", "plasma_membrane"),
    ("lysosome",            "vesicles"), ("endosome",          "vesicles"),
    ("vesicle",             "vesicles"), ("vacuole",           "vesicles"),
    ("peroxisome",          "vesicles"),
    ("cytoskeleton",        "cytoskeleton"), ("microtubule",   "cytoskeleton"),
    ("centrosome",          "cytoskeleton"), ("actin",          "cytoskeleton"),
    ("cytoplasm",           "cytoplasm"), ("cytosol",          "cytoplasm"),
]

def map_uniprot_annotation(raw: str) -> Optional[Tuple[str, str]]:
    text = raw.lower()
    for term, loc_name in UNIPROT_TERM_MAP:
        if term in text:
            return loc_name, term
    return None


def fetch_uniprot_batch(uniprot_ids: list, cache_dir: Path, retries=3) -> Dict[str, str]:
    results = {}
    to_fetch = []
    for uid in uniprot_ids:
        cache_f = cache_dir / f"{uid}.txt"
        if cache_f.exists():
            results[uid] = cache_f.read_text().strip()
        else:
            to_fetch.append(uid)

    if not to_fetch:
        return results

    print(f"  Querying UniProt for {len(to_fetch)} proteins...")
    for batch_start in range(0, len(to_fetch), 200):
        batch = to_fetch[batch_start: batch_start + 200]
        query = " OR ".join(f"accession:{uid}" for uid in batch)
        url   = (
            "https://rest.uniprot.org/uniprotkb/stream?"
            + urllib.parse.urlencode({"query": query,
                                      "fields": "accession,subcellular_location_cc",
                                      "format": "tsv"})
        )
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    content = resp.read().decode("utf-8")
                break
            except Exception as e:
                if attempt == retries - 1:
                    print(f"  WARNING: UniProt query failed: {e}"); content = ""
                else:
                    time.sleep(2 ** attempt)
        for line in content.strip().split("\n")[1:]:
            parts = line.split("\t")
            if len(parts) < 1:
                continue
            uid_resp = parts[0].strip()
            annot    = parts[1].strip() if len(parts) > 1 else ""
            if uid_resp:
                results[uid_resp] = annot
                (cache_dir / f"{uid_resp}.txt").write_text(annot)
        for uid in batch:
            if uid not in results:
                results[uid] = ""
                (cache_dir / f"{uid}.txt").write_text("")
        time.sleep(0.5)
    return results


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--opencell_annot",
                        default="data/mutation_localization/opencell-localization-annotations.csv",
                        help="OpenCell annotation CSV downloaded from opencell.czbiohub.org")
    parser.add_argument("--opencell_tsv",
                        default="data/mutation_localization/opencell_protein_sequence.tsv",
                        help="OpenCell protein list with UniProt IDs (for fallback)")
    parser.add_argument("--misloc_csv",
                        default="data/mutation_localization/protein_misloc_dataset_split.csv",
                        help="misloc pair split CSV (cross-check / overlap verification)")
    parser.add_argument("--out",     default="data/mutation_localization/opencell_loc_labels.csv")
    parser.add_argument("--query_uniprot", default="false",
                        help="'true' to query UniProt API for any unmapped proteins")
    args = parser.parse_args()

    out_path  = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = out_path.parent / "uniprot_cache"; cache_dir.mkdir(exist_ok=True)
    query_uniprot = args.query_uniprot.lower() in ("true", "1", "yes")

    # ── Source 1: OpenCell annotation (PRIMARY) ────────────────────────────
    opencell_rows = {}   # gene → row
    oc_path = Path(args.opencell_annot)
    if not oc_path.exists():
        raise FileNotFoundError(f"OpenCell annotation file not found: {oc_path}\n"
                                 "Download from: opencell.czbiohub.org/download")
    with open(oc_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            opencell_rows[r["target_name"].strip()] = r
    print(f"Source 1 (OpenCell DB):  {len(opencell_rows)} proteins")

    # ── Source 2: misloc_csv (cross-check, not override) ──────────────────
    misloc_gene_loc: Dict[str, Tuple[int, str]] = {}
    misloc_path = Path(args.misloc_csv)
    if misloc_path.exists():
        with open(misloc_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["Mutation"].strip() == "reference":
                    lc = LOC_MAP.get(r["Primary_location"], -1)
                    if lc >= 0:
                        misloc_gene_loc[r["Gene"]] = (lc, r["Primary_location"])
        print(f"Source 2 (misloc_csv):   {len(misloc_gene_loc)} reference proteins")

    # ── Source 3: UniProt IDs for any gaps ────────────────────────────────
    gene_to_uid: Dict[str, str] = {}
    tsv_path = Path(args.opencell_tsv)
    if tsv_path.exists():
        with open(tsv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                gene_to_uid[r["Gene_name"].strip()] = r["Uniprot_id"].strip()
        print(f"Source 3 (UniProt IDs):  {len(gene_to_uid)} proteins from TSV")

    uniprot_loc: Dict[str, Tuple[int, str, str]] = {}
    if query_uniprot and gene_to_uid:
        uid_annots = fetch_uniprot_batch(list(gene_to_uid.values()), cache_dir)
        for uid, raw in uid_annots.items():
            if raw:
                result = map_uniprot_annotation(raw)
                if result:
                    loc_name, _ = result
                    lc = LOC_MAP.get(loc_name, -1)
                    if lc >= 0:
                        uniprot_loc[uid] = (lc, loc_name, raw[:200])
        print(f"  UniProt mapped {len(uniprot_loc)} proteins")

    # ── Process and merge ─────────────────────────────────────────────────
    all_genes = sorted(set(opencell_rows.keys()) | set(gene_to_uid.keys()))
    rows_out = []
    n_oc = n_oc_fallback = n_misloc_check = n_uniprot = n_unknown = 0
    mismatch_genes = []

    for gene in all_genes:
        uid = gene_to_uid.get(gene, "")
        row = {"gene": gene, "uniprot_id": uid,
               "loc_class": -1, "loc_name": "unknown",
               "opencell_primary_term": "", "opencell_grade": "",
               "source": "none", "confidence": "none", "raw_annotation": ""}

        # ── Try OpenCell grade 3 ────────────────────────────────────────
        oc = opencell_rows.get(gene)
        if oc:
            g3 = oc["annotations_grade_3"].strip()
            g2 = oc["annotations_grade_2"].strip()

            # Grade 3 first, fallback to grade 2
            if g3:
                lc, loc_name, primary_term = opencell_term_to_class(g3)
                used_grade = "grade_3"
            elif g2:
                lc, loc_name, primary_term = opencell_term_to_class(g2)
                used_grade = "grade_2"
            else:
                lc = None; loc_name = "unknown"; primary_term = ""; used_grade = ""

            if lc is not None:
                row.update({
                    "loc_class": lc, "loc_name": loc_name,
                    "opencell_primary_term": primary_term,
                    "opencell_grade": used_grade,
                    "source": "opencell_db",
                    "confidence": "high" if used_grade == "grade_3" else "medium",
                    "raw_annotation": g3 or g2,
                })
                n_oc += 1 if used_grade == "grade_3" else 0
                n_oc_fallback += 1 if used_grade == "grade_2" else 0

                # Cross-check with misloc_csv (log mismatches, don't override)
                if gene in misloc_gene_loc:
                    m_lc, m_name = misloc_gene_loc[gene]
                    if m_lc != lc:
                        mismatch_genes.append(
                            f"{gene}: opencell={loc_name}({used_grade})"
                            f" vs misloc_csv={m_name}"
                        )
                rows_out.append(row); continue

        # ── Fallback: UniProt ───────────────────────────────────────────
        if uid in uniprot_loc:
            lc, loc_name, raw = uniprot_loc[uid]
            row.update({"loc_class": lc, "loc_name": loc_name,
                        "source": "uniprot", "confidence": "medium",
                        "raw_annotation": raw})
            n_uniprot += 1
            rows_out.append(row); continue

        # ── Fallback: misloc_csv ────────────────────────────────────────
        if gene in misloc_gene_loc:
            lc, loc_name = misloc_gene_loc[gene]
            row.update({"loc_class": lc, "loc_name": loc_name,
                        "source": "misloc_csv", "confidence": "high",
                        "raw_annotation": f"misloc_csv Primary_location={loc_name}"})
            n_misloc_check += 1
            rows_out.append(row); continue

        n_unknown += 1
        rows_out.append(row)

    # ── Write ─────────────────────────────────────────────────────────────
    fieldnames = ["gene", "uniprot_id", "loc_class", "loc_name",
                  "opencell_primary_term", "opencell_grade",
                  "source", "confidence", "raw_annotation"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    # ── Report ────────────────────────────────────────────────────────────
    labeled = [r for r in rows_out if r["loc_class"] >= 0]
    loc_dist = Counter(r["loc_name"] for r in labeled)

    print(f"\n{'='*65}")
    print(f"Output: {out_path}  ({len(rows_out)} proteins)")
    print(f"  OpenCell grade_3 (high):   {n_oc}")
    print(f"  OpenCell grade_2 (medium): {n_oc_fallback}")
    print(f"  misloc_csv fallback:       {n_misloc_check}")
    print(f"  UniProt fallback:          {n_uniprot}")
    print(f"  Unknown:                   {n_unknown}")
    print(f"\nLocalization distribution ({len(labeled)} labeled / {len(rows_out)} total):")
    for name in LOCATION_NAMES:
        n = loc_dist.get(name, 0)
        bar = "█" * (n // 10)
        print(f"  {name:<20} {n:>4}  {bar}")

    if mismatch_genes:
        print(f"\nOpenCell ↔ misloc_csv mismatches ({len(mismatch_genes)}):")
        for m in mismatch_genes:
            print(f"  {m}")

    print(f"\nReady for training. Use: loc_labels_csv: {out_path}")


if __name__ == "__main__":
    main()
