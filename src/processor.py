"""
processor.py — Bulk omics preprocessing for Glioma & Wilms Tumor

Goals
-----
1) Load clinical tables and bulk omics matrices fetched from cBioPortal (CSV/TSV) that
   the extractor wrote under: data/fetch/cbioportal_api_request/<cbio|pedcbio>/<Cancer_Type>/.
2) Align sample-level omics with patient-level clinical labels.
   - Glioma: patient/sample IDs often align directly (or derive patient by trimming '-NN').
   - Wilms Tumor: map sampleId -> patientId using CCDI mapping
     data/fetch/ccdi_api_request/sample_ids/<cancer_type>.csv (columns: sample_id, subject_id).
   - If multiple samples per patient, aggregate to patient-level features (median per gene).
3) Pre-select the top-k features per modality (basic filter -> VarianceThreshold -> FDR(ANOVA F) -> KBest,
   as in the PCGS preprocessing), then scale (min-max) the selected features. The selection is fitted
   on all labelled patients before the train/test split; benchmark.py refits it inside each CV fold.
   Modalities: mrna, mirna, methylation, linear_cna (continuous copy-number values).
4) Output:
   - Clean feature matrices per modality (patients × features), aligned to the label index.
   - Encoded binary labels (y) with an inverse label map {0: classA, 1: classB}.
   - Train/test splits (and persisted files) compatible with downstream graph builder/GNN.

Notes
-----
- cBioPortal expression TSVs typically come as (genes × samples) with leading columns:
  ['hugoGeneSymbol', 'entrezGeneId']. We set 'hugoGeneSymbol' as index and transpose to (samples × genes).
- Without CCDI mapping:
    • If labels are patient-based, we attempt a light coercion from sampleId -> patientId by trimming a final
      '-NN' suffix (e.g., TARGET-xx-xxxx-01 -> TARGET-xx-xxxx). If that fails, provide the CCDI mapping CSV.
    • If labels are sample-based, keep sample indexing; however, this processor currently expects patient-level labels
      for multi-modal alignment and will error without a mapping.
- Feature selection pipeline (per-modality var_threshold / alpha / top_k from processor.labels):
    non-zero in >= 50% of patients, non-zero mean, no NaN
    -> VarianceThreshold(var_threshold) -> SelectFdr(f_classif, alpha) -> SelectKBest(f_classif, k=top_k)
  If fewer than k features pass the FDR test (fdr_fallback: true, default), the k features with the
  highest F-values after the variance filter are kept. After selection, min-max scaling to [0, 1].
- Files written to: data/gdm/filtered/<portal>/<ct_slug>/<study_id>/
    mrna.parquet, mirna.parquet, methylation.parquet, linear_cna.parquet   # selected matrices (patients × features)
    feature_selection.tsv                                          # features left after each selection step
    mrna_train.parquet, mrna_test.parquet, ...                    # split matrices
    labels_train.csv, labels_test.csv                              # encoded labels aligned to splits
  CSV mirrors (*_all.csv, *_train.csv, *_test.csv) are written for debugging.

Config-driven usage (recommended via main.py)
---------------------------------------------
pipeline_config.yaml:
  expression_profiles:
    "Wilms Tumor": [mrna, mirna, methylation]
  processor:
    labels:
      "Wilms Tumor":
        source: samples
        column: HISTOLOGY_CLASSIFICATION_IN_PRIMARY_TUMOR
        map: "FHWT=0,DAWT=1"
        top_k: 500
        test_size: 0.2
        seed: 42

Run:
  python -m src.main --call data_process
  # or as part of the chain:
  python -m src.main --call data_fetch,data_extract,data_process

Ad-hoc CLI usage
----------------
Wilms Tumor:
  python src/processor.py \
    --cbio-dir data/fetch/cbioportal_api_request/cbio/wilms_tumor/wt_target_2018_pub \
    --ccdi-csv data/fetch/ccdi_api_request/sample_ids/wilms_tumor.csv \
    --cancer-type "Wilms Tumor" \
    --modalities mrna mirna methylation \
    --label-source samples \
    --label-column HISTOLOGY_CLASSIFICATION_IN_PRIMARY_TUMOR \
    --label-map "FHWT=0,DAWT=1" \
    --top-k 500 --test-size 0.2 --seed 42

Glioma (example single-modality):
  python src/processor.py \
    --cbio-dir data/fetch/cbioportal_api_request/pedcbio/glioma/pbta_all \
    --cancer-type "Glioma" \
    --modalities mrna \
    --label-source samples \
    --label-column CANCER_TYPE \
    --label-map "low-grade=0,high-grade=1" \
    --top-k 500 --test-size 0.2 --seed 42
"""
# src/processor.py
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold, SelectFdr, SelectKBest, f_classif
from sklearn.pipeline import Pipeline
import yaml

# ==========================
# Feature selection helper
# ==========================

def feature_filter_scaler(
    data: pd.DataFrame,
    labels: pd.Series,
    var_threshold,               # float or List[float]
    alpha,                       # float or List[float]
    topFeature,                  # int   or List[int]
    *,
    standard: bool = False,
    minimax: bool = True,
    mod_idx: int = 0,            # which modality's hyperparameters to use
    min_nonzero_frac: float = 0.5,
    fallback_if_fdr_too_few: bool = True,
    return_meta: bool = False,
):
    """
    Feature selection + scaling, as in the PCGS preprocessing (data_process.py):

      0) numeric columns only
      1) keep features that are non-zero in >= min_nonzero_frac of the patients, have a
         non-zero mean and no missing values
      2) VarianceThreshold(var_threshold) -> SelectFdr(ANOVA F, Benjamini-Hochberg, alpha)
         -> SelectKBest(ANOVA F, k = topFeature)
         If fewer than k features pass the FDR test and fallback_if_fdr_too_few is true,
         the k features with the highest F-values after the variance filter are kept instead.
      3) optional z-score (standard) and/or min-max (minimax) scaling of the selected features

    var_threshold, alpha and topFeature can be scalars or per-modality lists (picked by mod_idx).
    Returns the selected, scaled DataFrame; with return_meta=True, also a dict with the number of
    features after each step and whether the fallback was used.
    """
    vt = float(_pick_for_mod(var_threshold, mod_idx))
    a = float(_pick_for_mod(alpha, mod_idx))
    k = int(_pick_for_mod(topFeature, mod_idx))

    tmp = data.select_dtypes(include=["number"]).copy()
    meta = {"input": int(tmp.shape[1])}
    tmp = tmp.loc[:, (tmp != 0).sum(axis=0) >= (min_nonzero_frac * tmp.shape[0])]
    tmp = tmp.loc[:, tmp.mean(axis=0) != 0].dropna(axis=1)
    meta["after_basic"] = int(tmp.shape[1])
    y = labels.reindex(tmp.index)

    cols_var = cols_fdr = pd.Index([])
    n_var = n_fdr = 0
    if tmp.shape[1]:
        vt_sel = VarianceThreshold(threshold=vt).fit(tmp)
        cols_var = tmp.columns[vt_sel.get_support()]
        n_var = len(cols_var)
        if n_var:
            fdr = SelectFdr(score_func=f_classif, alpha=a).fit(tmp[cols_var], y)
            cols_fdr = cols_var[fdr.get_support()]
            n_fdr = len(cols_fdr)
    meta.update(after_var=n_var, after_fdr=n_fdr, requested_k=k)

    used_fallback = bool(fallback_if_fdr_too_few and n_fdr < k)
    pool = cols_var if used_fallback else cols_fdr
    if len(pool) == 0:
        final_cols = pd.Index([])
    else:
        kb = SelectKBest(score_func=f_classif, k=min(k, len(pool))).fit(tmp[pool], y)
        final_cols = pool[kb.get_support()]
    filtered_df = tmp[final_cols].astype(float)
    meta.update(final=int(filtered_df.shape[1]), used_fallback=used_fallback)

    if standard:
        std = filtered_df.std(ddof=0).replace(0, np.nan)
        filtered_df = ((filtered_df - filtered_df.mean()) / std).fillna(0.0)
    if minimax:
        denom = (filtered_df.max() - filtered_df.min()).replace(0, np.nan)
        filtered_df = ((filtered_df - filtered_df.min()) / denom).fillna(0.0)

    filtered_df.columns.name = None
    return (filtered_df, meta) if return_meta else filtered_df

# ==========================
# Label & output helpers
# ==========================

def _pick_for_mod(x, mod_idx: int):
    """Return scalar for this modality even if x is a list/tuple."""
    if isinstance(x, (list, tuple)):
        if not x:
            raise ValueError("Empty list provided for a per-modality parameter.")
        if mod_idx >= len(x):
            raise IndexError(f"mod_idx={mod_idx} out of range for list of length {len(x)}")
        return x[mod_idx]
    return x

def _collapse_mirna_rows(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse miRNA rows that share the same base symbol (substring before '/').
    Example:
      LET-7A-1/3P, LET-7A-1/5P, LET-7A-1/7A*, LET-7A-1/7A-1L  -> base 'LET-7A-1'
    Policy:
      - If all rows for a base are identical across samples, keep the first.
      - Otherwise, aggregate by median (row-wise).
    Returns a dataframe with index = base miRNA symbol, columns = sampleIds
    (i.e., still 'genes x samples' orientation — same as input), ready to transpose.
    """
    # Copy to avoid mutating caller
    df = df_raw.copy()

    # Drop non-expression columns if present
    df = df.drop(columns=[c for c in ["entrezGeneId"] if c in df.columns], errors="ignore")

    if "hugoGeneSymbol" not in df.columns:
        raise ValueError("Expected column 'hugoGeneSymbol' in miRNA TSV")

    # Build base symbol: keep everything before the first '/'
    base = df["hugoGeneSymbol"].astype(str).str.replace(r"/.*$", "", regex=True)
    df["_base"] = base

    # Expression-only matrix
    expr_cols = [c for c in df.columns if c not in ("hugoGeneSymbol", "_base")]
    expr = df[expr_cols]

    # Group by base and collapse
    pieces = []
    for b, g in df.groupby("_base"):
        g_expr = g[expr_cols]
        # If all rows in this group are identical across all samples, keep the first
        if g_expr.drop_duplicates().shape[0] == 1:
            rep = g_expr.iloc[0].to_frame().T
            rep.index = [b]
            pieces.append(rep)
        else:
            # Otherwise, take the median across the group
            med = g_expr.median(axis=0, numeric_only=True).to_frame().T
            med.index = [b]
            pieces.append(med)

    out = pd.concat(pieces, axis=0)
    out.index.name = "hugoGeneSymbol_base"
    return out

def _parse_label_map_str(label_map_str) -> Optional[Dict[str, int]]:
    """
    Label map from the config: either a string "FHWT=0,DAWT=1" or a YAML mapping
    {"Low-Grade Glioma, NOS or NEC": 0, ...}. Use the mapping form when a label value contains
    a comma, which the string form cannot hold.
    """
    if not label_map_str:
        return None
    mp: Dict[str, int] = {}
    if isinstance(label_map_str, dict):
        for k, v in label_map_str.items():
            if str(v).strip() not in {"0", "1"}:
                raise ValueError(f"Label map values must be 0 or 1; got {k!r}: {v!r}.")
            mp[str(k).strip()] = int(str(v).strip())
        return mp or None
    for tok in str(label_map_str).split(","):
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        k = k.strip()
        v = v.strip()
        if v not in {"0", "1"}:
            raise ValueError("Label map values must be 0 or 1, e.g., 'FHWT=0,DAWT=1'.")
        mp[k] = int(v)
    return mp or None


def _build_binary_labels_general(
    *,
    label_source: str,
    label_column: str,
    clin_pat: pd.DataFrame,
    clin_sam: pd.DataFrame,
    mapping_series: Optional[pd.Series],  # index=sampleId, values=patientId
    label_map_override: Optional[Dict[str, int]] = None,
    collapse_to_patient: bool = True,
    drop_unmapped: bool = False,
    ontology_cfg: Optional[dict] = None,
) -> Tuple[pd.Series, Dict[int, str]]:
    """
    Binary labels from one clinical column (label_source patients or samples) or from a value the
    ontology layer derives from each patient's diagnosis concept (label_source ontology; label_column
    is then a column of OntologyLayer.annotate_cases, by default gdc_tumor_grade). With a label
    map, every value must be in the map, unless drop_unmapped=True: then samples (or patients)
    whose value is missing or not in the map are left out and counted in LABELS_LEFT_OUT.
    With label_source ontology, the annotation of every patient is kept in LABEL_PROVENANCE.
    """
    LABELS_LEFT_OUT.clear()
    LABEL_PROVENANCE.clear()
    if label_source not in {"patients", "samples", "ontology"}:
        raise ValueError("label_source must be 'patients', 'samples' or 'ontology'")

    why_missing = None
    if label_source == "patients":
        ser = clin_pat.set_index("patientId")[label_column].astype(str).str.strip()
    elif label_source == "samples":
        ser = clin_sam.set_index("sampleId")[label_column].astype(str).str.strip()
    else:
        ann = _ontology_case_annotations(clin_pat, clin_sam, ontology_cfg)
        label_column = label_column or "gdc_tumor_grade"
        if label_column not in ann.columns:
            raise ValueError(f"'{label_column}' is not a column of the ontology annotation; "
                             f"available: {', '.join(c for c in ann.columns if c != 'subject_id')}")
        ann = ann.set_index("subject_id")
        ann.index.name = "patientId"
        ser = ann[label_column]
        # a patient without a value is listed by the reason: the diagnosis did not resolve, or the
        # resolved concept does not determine the value (e.g. no grade for Oligodendroglioma)
        why_missing = ann["disease_concept_label"].map(lambda c: f"concept '{c}' has no {label_column}")
        why_missing = why_missing.where(ann["disease_concept_id"].notna(), "diagnosis unresolved")
        LABEL_PROVENANCE["annotations"] = ann
        LABEL_PROVENANCE["column"] = label_column

    if label_map_override is not None:
        mapped = ser.map({k: int(v) for k, v in label_map_override.items()})
        bad = mapped.isna()
        if bad.any():
            # missing values are NaN (pandas >= 3 keeps them through astype(str)) or "nan" (pandas 2)
            shown = ser[bad].map(lambda v: "<missing>" if pd.isna(v) or str(v).strip() in ("", "nan", "None")
                                 else str(v))
            if why_missing is not None:
                shown = shown.where(shown != "<missing>", why_missing[bad])
            shown = shown.value_counts()
            listing = "; ".join(f"{k!r} ({n})" for k, n in shown.items())
            unit = "samples" if label_source == "samples" else "patients"
            if not drop_unmapped:
                raise ValueError(f"Label values not covered by label_map ({unit}): {listing}. Add them to "
                                 f"the map, or set drop_unmapped: true to leave those {unit} out.")
            LABELS_LEFT_OUT.update({str(k): int(n) for k, n in shown.items()})
            print(f"[processor] {label_column}: {int(bad.sum())} {unit} left out (value not in the label map): {listing}")
            mapped = mapped[~bad]
            if mapped.empty:
                raise ValueError(f"No {label_column} value matches the label map {sorted(label_map_override)}; "
                                 f"values found: {listing}")
        labels = mapped.astype(int)
        inv = {int(v): k for k, v in label_map_override.items()}
    else:
        uniq = sorted([u for u in ser.dropna().unique().tolist()])
        if len(uniq) != 2:
            raise ValueError(
                f"Column '{label_column}' has {len(uniq)} unique values; provide --label-map like 'A=0,B=1'."
            )
        inferred = {uniq[0]: 0, uniq[1]: 1}
        labels = ser.map(inferred).astype(int)
        inv = {0: uniq[0], 1: uniq[1]}

    if mapping_series is not None and label_source == "samples" and collapse_to_patient:
        idx = labels.index.intersection(mapping_series.index)
        if idx.empty:
            raise ValueError("No overlap between labels (samples) and mapping (sampleId->patientId).")
        tmp = pd.DataFrame({"y": labels.loc[idx], "patientId": mapping_series.loc[idx].values})
        labels = tmp.groupby("patientId")["y"].first().astype(int)
        labels.index.name = "patientId"
    else:
        if label_source in ("patients", "ontology"):
            labels.index.name = "patientId"

    return labels, inv


def _ontology_case_annotations(clin_pat: pd.DataFrame, clin_sam: pd.DataFrame,
                               ontology_cfg: Optional[dict] = None) -> pd.DataFrame:
    """One row per patient from the ontology layer (src/ontology.py), as data_model computes it:
    the NCIt concept of the diagnosis (source columns tried in the order of
    config/ontology/element_map.yaml) and the GDC values derived from it, e.g. gdc_tumor_grade."""
    from .ontology import OntologyLayer
    oc = ontology_cfg or {}

    def folder(value: str) -> Path:            # as given, else relative to the repository
        f = Path(value)
        return f if f.is_absolute() or f.exists() else Path(__file__).resolve().parents[1] / f

    layer = OntologyLayer(folder(oc.get("dir") or "config/ontology"),
                          folder(oc.get("schemas_dir") or "src/gdcdictionary/schemas"))
    ann = layer.annotate_cases(clin_pat, clin_sam, patient_id_col="patientId")
    return ann.join(_source_evidence(layer, clin_pat, clin_sam, ann), on="subject_id")


def _source_evidence(layer, clin_pat: pd.DataFrame, clin_sam: pd.DataFrame, ann: pd.DataFrame) -> pd.DataFrame:
    """What every diagnosis column says about a patient, beside the one that gave the concept:
      skipped_source_values  values without a curated mapping in the columns tried before the one
                             that gave the concept (all such columns for an unresolved patient),
                             as "COLUMN=value; ...". A concept taken from a coarser column after
                             such a value deserves a look.
      source_grades          the grade each filled column implies when resolved by itself, as
                             "COLUMN=Low Grade; COLUMN=no grade; COLUMN=unmapped; ..."
      grade_conflict         True when two columns imply different grades (e.g. the detailed type
                             says low grade and the WHO diagnosis high grade)."""
    from .ontology import sample_subject_ids
    tables = {"patients": clin_pat.assign(__subject_id=clin_pat["patientId"].astype(str)),
              "samples": clin_sam.assign(__subject_id=sample_subject_ids(clin_sam))}
    won = dict(zip(ann["subject_id"], ann["disease_source"]))
    skipped: Dict[str, List[str]] = {sid: [] for sid in won}
    grades: Dict[str, List[Tuple[str, str]]] = {sid: [] for sid in won}
    reached = set()
    grade_of: Dict[Tuple[str, str], str] = {}
    for src in layer.elements["disease"]["sources"]:
        df = tables.get(src.get("table"))
        if df is None or src.get("column") not in df.columns:
            continue
        key = f'{src["table"]}.{src["column"]}'
        per_subject = (df[["__subject_id", src["column"]]].dropna()
                       .groupby("__subject_id")[src["column"]].agg(lambda v: v.mode().iat[0]))
        for sid, raw in per_subject.items():
            if sid not in won:
                continue
            k = (src["system"], str(raw))
            if k not in grade_of:
                res = layer.resolve(src["system"], raw)
                g = layer.related(res.concept_id, "has_grade") if res.ok else None
                grade_of[k] = ("unmapped" if not res.ok else
                               (layer.gdc_value(g[0], "diagnosis", "tumor_grade") or g[1]) if g else "no grade")
            grades[sid].append((src["column"], grade_of[k]))
            if sid in reached:
                continue
            if won.get(sid) == key:
                reached.add(sid)
            elif grade_of[k] == "unmapped":
                skipped[sid].append(f'{src["column"]}={raw}')
    out = pd.DataFrame(index=pd.Index(list(won), name="subject_id"))
    out["skipped_source_values"] = ["; ".join(skipped[sid]) for sid in out.index]
    out["source_grades"] = ["; ".join(f"{c}={g}" for c, g in grades[sid]) for sid in out.index]
    out["grade_conflict"] = [len({g for _, g in grades[sid]} - {"unmapped", "no grade"}) > 1 for sid in out.index]
    return out

def _slug(s: str) -> str:
    return str(s).replace(" ", "_")

def _derive_os_binary(df_pat: pd.DataFrame, status_col: str = "OS_STATUS") -> pd.Series:
    """
    cBio OS_STATUS often looks like '1:DECEASED' or '0:LIVING'.
    Returns int 1 (deceased) / 0 (living/other). Missing -> 0.
    """
    if status_col not in df_pat.columns:
        return pd.Series([np.nan] * len(df_pat), index=df_pat.index).fillna(0).astype(int)
    s = df_pat[status_col].astype(str).str.strip().str.upper()
    out = pd.Series(0, index=s.index, dtype="int64")
    out = out.mask(s.str.startswith("1"), 1)
    out = out.mask(s.str.contains("DECEASED"), 1)
    return out.fillna(0).astype(int)

def _derive_patient_from_sample_index_like(series: pd.Series) -> pd.Series:
    """
    Convert sample IDs like TARGET-50-CAAAAC-01 -> TARGET-50-CAAAAC.
    Works on any string-ish series; leaves values unchanged if no '-NN' suffix.
    """
    s = series.astype(str)
    return s.str.replace(r"-\d+$", "", regex=True)

def _patient_aggregate_samples(clin_sam: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate clinical_samples to patientId level:
      - patientId: the portal's own patientId column of clinical_samples.csv. Only where it is
        missing is it derived from sampleId (strip '-NN': TARGET-50-CAAAAC-01 -> TARGET-50-CAAAAC);
        PBTA / CBTN sample IDs (7316-1781) do not contain their patient ID (PT_M1RYN7B0).
      - For duplicate patients, numeric columns -> mean; non-numeric -> first non-null.
    Returns a DataFrame indexed by patientId.
    """
    if "sampleId" not in clin_sam.columns:
        # Nothing to aggregate; return empty to avoid breaking joins downstream
        return pd.DataFrame()

    sam = clin_sam.copy()
    derived = _derive_patient_from_sample_index_like(sam["sampleId"])
    if "patientId" in sam.columns:
        own = sam["patientId"]
        has_own = own.notna() & (own.astype(str).str.strip() != "")
        sam["patientId"] = own.astype(object).where(has_own, derived).astype(str).str.strip()
    else:
        sam["patientId"] = derived

    # Split numeric vs. non-numeric
    num_cols = sam.select_dtypes(include=["number"]).columns.tolist()
    # exclude 'sampleId' and 'patientId' from non-numeric pool
    non_num_cols = [c for c in sam.columns if c not in num_cols and c not in ("sampleId", "patientId")]

    agg_parts = []
    if num_cols:
        agg_num = sam.groupby("patientId")[num_cols].mean(numeric_only=True)
        agg_parts.append(agg_num)
    if non_num_cols:
        # first non-null per column
        agg_non = sam.groupby("patientId")[non_num_cols].agg(lambda x: x.dropna().iloc[0] if x.dropna().size else np.nan)
        agg_parts.append(agg_non)

    if not agg_parts:
        return pd.DataFrame(index=sam["patientId"].unique()).sort_index()

    agg = pd.concat(agg_parts, axis=1)
    agg.index.name = "patientId"
    return agg

def _build_clinical_filtered(clin_pat: pd.DataFrame,
                             clin_sam: pd.DataFrame,
                             keep_patient_ids: List[str]) -> pd.DataFrame:
    """
    Merge patient-level clinical (clinical_patients) with patient-aggregated sample clinical,
    then restrict to keep_patient_ids (the IDs used in features/splits).
    Columns are not hard-coded; we keep everything available from both tables.
    """
    # Ensure patientId is the index on patients
    if "patientId" not in clin_pat.columns:
        raise KeyError("clinical_patients.csv must have a 'patientId' column.")
    pat = clin_pat.copy().set_index("patientId")

    sam_agg = _patient_aggregate_samples(clin_sam)
    # Align: left join keeps all patients; right columns get suffix if collide
    merged = pat.join(sam_agg, how="left", rsuffix="_sam")

    # Restrict to patients actually present in filtered features
    ids = pd.Index([str(x) for x in keep_patient_ids])
    # Some pipelines normalize IDs; try to match loosely
    have = merged.index.astype(str)
    merged = merged.loc[have.intersection(ids)]
    merged.index.name = "patientId"

    # Ensure stable dtypes (floats/ints stay numeric; objects remain)
    # Nothing fancy needed here; the write step will handle.
    return merged.reset_index()

# ==========================
# Main orchestration
# ==========================

def _find_omics_file(rawData_dir: Path, mod: str, override: Optional[str] = None) -> Path:
    """
    Find a TSV written by extractor for the requested modality.
    We accept common patterns per cBioPortal profile names (matched case-insensitively).
    """
    patterns = {
        "mrna": [
            "*_rna_seq_mrna_median_all_sample_Zscores.tsv",
            "*mrna*.tsv",
            "*rna*seq*.tsv",
        ],
        "mirna": [
            "*mirna*.tsv",
            "*microrna*.tsv",
        ],
        "methylation": [
            "*methyl*.tsv",
            "*hm450*.tsv",
        ],
        "linear_cna": [                      # linear (continuous) copy-number values, not GISTIC calls
            "*linear*cna*.tsv",
            "*cna*linear*.tsv",
            "*log2*cna*.tsv",
        ],
    }
    import fnmatch
    files = sorted(p for p in Path(rawData_dir).iterdir() if p.is_file())
    if override:                       # processor.labels.<type>.omics_files.<mod>: file name or glob
        hits = [p for p in files if fnmatch.fnmatch(p.name.lower(), str(override).lower())]
        if not hits:
            raise FileNotFoundError(f"omics_files.{mod} = {override!r} matches no file in {rawData_dir}")
        return hits[0]
    for pat in patterns.get(mod, []):
        hits = [p for p in files if fnmatch.fnmatch(p.name.lower(), pat.lower())]
        if hits:
            return hits[0]
    raise FileNotFoundError(f"No TSV found for modality '{mod}' in {rawData_dir}")

try:
    from .study_scope import modeling_studies
except ImportError:                      # run as a script from src/
    from study_scope import modeling_studies  # type: ignore

OMICS_MODALITIES = ("mrna", "mirna", "methylation", "linear_cna")
MODALITY_SYNONYMS = {"microrna": "mirna", "cna": "linear_cna", "cna_linear": "linear_cna"}

# per modality: features after each selection step (filled by load_and_prepare)
SELECTION_SUMMARY: List[dict] = []
# label values left out with drop_unmapped (value -> number of samples or patients)
LABELS_LEFT_OUT: Dict[str, int] = {}
# label_source ontology: {"annotations": one row per patient (index patientId), "column": label column}
LABEL_PROVENANCE: Dict[str, object] = {}


def load_and_prepare(
    rawData_dir: Path,
    ccdi_csv: Optional[Path],
    cancer_type: str,
    modalities: List[str],
    label_source: str,
    label_column: str,
    top_k: int = 500,
    test_size: float = 0.2,
    random_state: int = 42,
    label_map: Optional[str] = None,
    var_threshold=0.01,
    alpha=0.05,
    select_features: bool = True,
    drop_unmapped: bool = False,
    fdr_fallback: bool = True,
    omics_files: Optional[Dict[str, str]] = None,
    ontology_cfg: Optional[dict] = None,
):
    """select_features=False returns the aligned patient x feature matrices before feature
    selection and scaling (used by benchmark.py, which refits the selection inside each CV fold).
    Feature counts after each selection step are left in SELECTION_SUMMARY."""
    SELECTION_SUMMARY.clear()
    clin_pat = pd.read_csv(rawData_dir / "clinical_patients.csv")
    clin_sam = pd.read_csv(rawData_dir / "clinical_samples.csv")

    mapping_series = None
    if ccdi_csv is not None and Path(ccdi_csv).exists():
        ccdi = pd.read_csv(ccdi_csv)
        rename = {}
        if "sample_id" in ccdi.columns: rename["sample_id"] = "sampleId"
        if "subject_id" in ccdi.columns: rename["subject_id"] = "patientId"
        ccdi = ccdi.rename(columns=rename)
        ccdi = ccdi[["sampleId", "patientId"]].dropna().drop_duplicates()
        ccdi["sampleId"] = ccdi["sampleId"].astype(str).str.strip()
        ccdi["patientId"] = ccdi["patientId"].astype(str).str.strip()
        mapping_series = ccdi.set_index("sampleId")["patientId"]
        # samples fetched from the portal but not listed by CCDI (extract.samples: patients):
        # take their patient from the portal's own sample table
        if {"sampleId", "patientId"} <= set(clin_sam.columns):
            portal = clin_sam[["sampleId", "patientId"]].dropna().astype(str)
            portal = portal[~portal.sampleId.isin(mapping_series.index)].drop_duplicates("sampleId")
            if not portal.empty:
                mapping_series = pd.concat([mapping_series, portal.set_index("sampleId")["patientId"]])

    user_map = _parse_label_map_str(label_map)
    labels_enc, inv_map = _build_binary_labels_general(
        label_source=label_source,
        label_column=label_column,
        clin_pat=clin_pat,
        clin_sam=clin_sam,
        mapping_series=mapping_series,
        label_map_override=user_map,
        drop_unmapped=drop_unmapped,
        collapse_to_patient=True,
        ontology_cfg=ontology_cfg,
    )

    omics_dict: Dict[str, pd.DataFrame] = {}
    for mi, mod in enumerate(modalities):
        f = _find_omics_file(rawData_dir, mod, (omics_files or {}).get(mod))
        print(f"[processor] {cancer_type} {mod}: {f.name}")
        df_raw = pd.read_csv(f, sep="\t")

        if mod == "mirna":
            genes_by_samples = _collapse_mirna_rows(df_raw)
        else:
            df_tmp = df_raw.drop(columns=[c for c in ["entrezGeneId"] if c in df_raw.columns], errors="ignore")
            if "hugoGeneSymbol" not in df_tmp.columns:
                raise ValueError(f"Expected 'hugoGeneSymbol' in {f}")
            genes_by_samples = df_tmp.set_index("hugoGeneSymbol")

        df = genes_by_samples.T
        df.index = df.index.astype(str).str.strip()
        df.columns.name = None

        if mapping_series is not None:
            keep = df.index.intersection(mapping_series.index)
            if keep.empty:
                raise ValueError(f"[{cancer_type}] No overlapping sampleIds between {mod} and CCDI mapping.")
            df2 = df.loc[keep].copy()
            df2["patientId"] = mapping_series.loc[keep].values
            df = df2.groupby("patientId").aggregate("median")
            df.index.name = "patientId"
        else:
            if label_source in ("patients", "ontology"):
                df.index = df.index.astype(str).str.replace(r"-\d+$", "", regex=True)
                df.index.name = "patientId"
            else:
                df.index.name = "sampleId"

        if df.index.name != "patientId":
            raise ValueError("To use patient-level labels with sample-indexed features, provide CCDI mapping.")

        common = df.index.intersection(labels_enc.index)
        if common.empty:
            raise ValueError(
                f"[{cancer_type}] No overlap between {mod} features and labels after mapping.\n"
                "Check CCDI mapping and label_source/label_column."
            )
        df = df.loc[common]
        labels_aligned = labels_enc.loc[common]

        if not select_features:
            df_raw_num = df.select_dtypes(include=["number"]).astype("float32")
            df_raw_num.index.name = "patientId"
            omics_dict[mod] = df_raw_num
            continue

        df_filtered, sel_meta = feature_filter_scaler(
            df,
            labels_aligned,
            var_threshold=var_threshold,
            alpha=alpha,
            topFeature=top_k,
            standard=False,
            minimax=True,
            mod_idx=mi,
            fallback_if_fdr_too_few=fdr_fallback,
            return_meta=True,
        )
        SELECTION_SUMMARY.append({"modality": mod, **sel_meta})
        print(f"[processor] {cancer_type} {mod}: {sel_meta['input']} features -> basic filter "
              f"{sel_meta['after_basic']} -> variance {sel_meta['after_var']} -> FDR {sel_meta['after_fdr']} "
              f"-> kept {sel_meta['final']}" + (" (fewer than k passed FDR: top k by F after the variance "
                                                "filter)" if sel_meta["used_fallback"] else ""))
        df_filtered = df_filtered.astype("float32")
        df_filtered.index.name = "patientId"
        omics_dict[mod] = df_filtered

    commons = set(labels_enc.index)
    for m in modalities:
        commons &= set(omics_dict[m].index)
    common_ids = sorted(list(commons))
    if not common_ids:
        raise ValueError(f"[{cancer_type}] After processing, no common patientIds across all modalities and labels.")

    clinical_filtered_df = _build_clinical_filtered(clin_pat, clin_sam, common_ids)

    for mod in modalities:
        omics_dict[mod] = omics_dict[mod].loc[common_ids]
    labels_final = labels_enc.loc[common_ids]

    tr_ids, te_ids = train_test_split(
        common_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=labels_final.loc[common_ids],
    )
    X_tr_dict = {m: omics_dict[m].loc[tr_ids] for m in modalities}
    X_te_dict = {m: omics_dict[m].loc[te_ids] for m in modalities}
    y_tr = labels_final.loc[tr_ids]
    y_te = labels_final.loc[te_ids]
    clinical_tr = clinical_filtered_df.loc[clinical_filtered_df["patientId"].isin(tr_ids)]
    clinical_te = clinical_filtered_df.loc[clinical_filtered_df["patientId"].isin(te_ids)]

    return (
        X_tr_dict, X_te_dict, y_tr, y_te,
        tr_ids, te_ids, inv_map, omics_dict, clinical_filtered_df,
        clinical_tr, clinical_te
    )

# ==========================
# Config-driven pipeline entry
# ==========================

def _load_cfg() -> dict:
    cfg_path = os.getenv("CONFIG_PATH", "config/pipeline_config.yaml")
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f) or {}


def _normalize_study_map(study_map_raw: dict) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for ct, v in (study_map_raw or {}).items():
        if v is None:
            out[ct] = []
        elif isinstance(v, str):
            out[ct] = [v]
        elif isinstance(v, list):
            out[ct] = [str(x) for x in v]
        else:
            out[ct] = []
    return out


def _studies_for_ct(ct: str, c_map: Dict[str, List[str]], p_map: Dict[str, List[str]]) -> List[Tuple[str, str]]:
    """
    Returns list of (portal, study_id) for a given cancer type.
    portal in {"cbio", "pedcbio"}.
    """
    out: List[Tuple[str, str]] = []
    for sid in c_map.get(ct, []):
        out.append(("cbio", sid))
    for sid in p_map.get(ct, []):
        out.append(("pedcbio", sid))
    return out


def _ontology_cfg(cfg: dict, lc: dict) -> dict:
    """Where the ontology layer reads its mappings (label source ontology): the folders data_model
    uses by default, or processor.labels.<type>.ontology_dir / schemas_dir."""
    return {"dir": lc.get("ontology_dir") or (cfg.get("search") or {}).get("ontology_dir") or "config/ontology",
            "schemas_dir": lc.get("schemas_dir") or "src/gdcdictionary/schemas"}


PROVENANCE_COLUMNS = ["disease_concept_id", "disease_concept_label", "disease_predicate", "disease_source",
                      "disease_source_value", "skipped_source_values", "source_grades", "grade_conflict",
                      "grade_concept_id", "grade_concept_label", "gdc_tumor_grade"]


def _write_label_provenance(path: Path, y_tr: pd.Series, y_te: pd.Series) -> None:
    """label_source ontology: one row per modeled patient with the label, the split, and how the
    ontology layer arrived at it (source column and value, NCIt concept, match predicate, grade).
    Removed for the other label sources, so the file never describes an earlier run."""
    ann = LABEL_PROVENANCE.get("annotations")
    if ann is None:
        if path.exists():
            path.unlink()
        return
    y = pd.concat([y_tr.rename("label").to_frame().assign(split="train"),
                   y_te.rename("label").to_frame().assign(split="test")])
    y.index = y.index.astype(str)
    cols = list(dict.fromkeys(PROVENANCE_COLUMNS + [str(LABEL_PROVENANCE.get("column"))]))
    out = y.join(ann[[c for c in cols if c in ann.columns]])
    out.index.name = "patientId"
    out.to_csv(path, sep="\t")
    by = out.groupby(["disease_source", "disease_predicate"], dropna=False).size()
    print("[processor] labels from the ontology layer: "
          + "; ".join(f"{src} {pred}: {n}" for (src, pred), n in by.items()) + f" -> {path}")
    after_unmapped = out[out["skipped_source_values"].fillna("") != ""]
    if len(after_unmapped):
        top = after_unmapped["skipped_source_values"].value_counts().head(5)
        print(f"[processor] {len(after_unmapped)} of these labels come from a coarser column because a more "
              "specific value has no curated mapping (column skipped_source_values): "
              + "; ".join(f"{k} ({n})" for k, n in top.items()) + (" ..." if len(top) < after_unmapped[
                  "skipped_source_values"].nunique() else ""))
    conflict = out[out["grade_conflict"].fillna(False).astype(bool)]
    if len(conflict):
        print(f"[processor] {len(conflict)} modeled patients have diagnosis columns that imply different grades "
              "(column grade_conflict; the label follows the first column that resolves): "
              + "; ".join(f"{k} ({n})" for k, n in conflict["source_grades"].value_counts().head(4).items()))


def data_process():
    """
    Read config and run preprocessing per (portal, study_id) under:
      rawData_dir: data/fetch/cbioportal_api_request/<portal>/<ct_slug>/<study_id>
      outputs   : data/gdm/filtered/<portal>/<ct_slug>/<study_id>/
    """
    cfg = _load_cfg()
    ct_list = cfg.get("cancer_type_interest", [])
    c_map = _normalize_study_map(cfg.get("cBio_studyId", {}))
    p_map = _normalize_study_map(cfg.get("pedcBio_studyId", {}))
    expr = cfg.get("expression_profiles", {})
    labels_cfg = (cfg.get("processor", {}) or {}).get("labels", {})

    fetch_root = Path("data/fetch/cbioportal_api_request")
    mapping_root = Path("data/fetch/ccdi_api_request/sample_ids")

    for ct in ct_list:
        ct_slug = ct.replace(" ", "_").lower()
        studies = modeling_studies(cfg, ct, _studies_for_ct(ct, c_map, p_map))
        if not studies:
            print(f"[processor] SKIP {ct}: no studies configured.")
            continue

        # CCDI mapping is per cancer type (shared across studies)
        ccdi_csv = None
        ccdi_path = mapping_root / f"{ct_slug}.csv"
        if ccdi_path.exists():
            ccdi_csv = ccdi_path

        # modalities (normalize microrna->mirna)
        raw_mods = [m.lower() for m in (expr.get(ct, []) or [])]
        modalities = [MODALITY_SYNONYMS.get(m, m) for m in raw_mods]
        modalities = [m for m in modalities if m in OMICS_MODALITIES]
        if not modalities:
            print(f"[processor] SKIP {ct}: no valid modalities configured.")
            continue

        # labels config
        lc = labels_cfg.get(ct, {})
        label_source = lc.get("source", "samples")
        label_column = lc.get("column", None)
        if label_source == "ontology" and not label_column:
            label_column = "gdc_tumor_grade"
        label_map = lc.get("map", None)
        var_threshold = lc.get("var_threshold", 0.01)
        alpha = lc.get("alpha", 0.05)
        top_k = lc.get("top_k", 500)
        test_size = float(lc.get("test_size", 0.2))
        seed = int(lc.get("seed", 42))
        fdr_fallback = bool(lc.get("fdr_fallback", True))
        drop_unmapped = bool(lc.get("drop_unmapped", False))
        omics_files = lc.get("omics_files") or None
        ontology_cfg = _ontology_cfg(cfg, lc)

        for portal, study_id in studies:
            rawData_dir = fetch_root / portal / ct_slug / study_id
            if not rawData_dir.exists():
                print(f"[processor] SKIP {ct} [{portal}:{study_id}]: {rawData_dir} not found (run extractor first).")
                continue

            print(f"[processor] {ct} [{portal}:{study_id}]: mods={modalities} label={label_source}:{label_column} top_k={top_k}")

            (X_tr, X_te, y_tr, y_te, tr_ids, te_ids, inv_map,
             omics_dict, clinical_filtered_df, clinical_tr, clinical_te) = load_and_prepare(
                rawData_dir=rawData_dir,
                ccdi_csv=ccdi_csv,
                cancer_type=ct,
                modalities=modalities,
                label_source=label_source,
                label_column=label_column,
                top_k=top_k,
                test_size=test_size,
                random_state=seed,
                label_map=label_map,
                var_threshold=var_threshold,
                alpha=alpha,
                fdr_fallback=fdr_fallback,
                drop_unmapped=drop_unmapped,
                omics_files=omics_files,
                ontology_cfg=ontology_cfg,
            )

            out_dir = Path("data/gdm/filtered") / portal / ct_slug / study_id
            out_dir.mkdir(parents=True, exist_ok=True)
            _write_label_provenance(out_dir / "labels_provenance.tsv", y_tr, y_te)
            pd.DataFrame(SELECTION_SUMMARY).to_csv(out_dir / "feature_selection.tsv", sep="\t", index=False)

            # write clinical subsets
            if clinical_filtered_df is not None and not clinical_filtered_df.empty:
                clinical_filtered_df.to_parquet(out_dir / "clinical_filtered.parquet", index=False)
                clinical_filtered_df.to_csv(out_dir / "clinical_filtered.csv", index=False)
                clinical_tr.to_parquet(out_dir / "clinical_train.parquet", index=False)
                clinical_tr.to_csv(out_dir / "clinical_train.csv", index=False)
                clinical_te.to_parquet(out_dir / "clinical_test.parquet", index=False)
                clinical_te.to_csv(out_dir / "clinical_test.csv", index=False)

            # write per-modality full filtered + splits
            for mod, df in omics_dict.items():
                df.to_parquet(out_dir / f"{mod}.parquet")
                df.to_csv(out_dir / f"{mod}_all.csv")

            for mod, df in X_tr.items():
                df.to_parquet(out_dir / f"{mod}_train.parquet")
                df.to_csv(out_dir / f"{mod}_train.csv")

            for mod, df in X_te.items():
                df.to_parquet(out_dir / f"{mod}_test.parquet")
                df.to_csv(out_dir / f"{mod}_test.csv")

            y_tr.to_csv(out_dir / "labels_train.csv", header=True)
            y_te.to_csv(out_dir / "labels_test.csv", header=True)

            print(f"[processor] {ct} [{portal}:{study_id}]: wrote {len(tr_ids)} train / {len(te_ids)} test -> {out_dir}")

if __name__ == "__main__":
    # Optional: keep CLI for ad-hoc runs by pointing directly to a rawData_dir
    import argparse
    p = argparse.ArgumentParser(description="Process bulk omics data and output feature matrices + labels.")
    p.add_argument("--rawData-dir", type=str, required=True, help="Path like data/fetch/cbioportal_api_request/<portal>/<ct>/<study>")
    p.add_argument("--ccdi-csv", type=str, default=None)
    p.add_argument("--cancer-type", type=str, required=True)
    p.add_argument("--modalities", nargs="+", required=True)
    p.add_argument("--label-source", choices=["patients", "samples", "ontology"], required=True)
    p.add_argument("--label-column", type=str, required=True)
    p.add_argument("--label-map", type=str, default=None, help="Binary mapping like 'FHWT=0,DAWT=1'")
    p.add_argument("--top-k", type=int, default=500)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    rawData_dir = Path(args.rawData_dir)
    ccdi_csv = Path(args.ccdi_csv) if args.ccdi_csv else None

    (X_tr_dict, X_te_dict, y_tr, y_te, tr_ids, te_ids, inv_map,
     omics_dict, clinical_filtered_df, clinical_tr, clinical_te) = load_and_prepare(
        rawData_dir=rawData_dir,
        ccdi_csv=ccdi_csv,
        cancer_type=args.cancer_type,
        modalities=args.modalities,
        label_source=args.label_source,
        label_column=args.label_column,
        top_k=args.top_k,
        test_size=args.test_size,
        random_state=args.seed,
        label_map=args.label_map,
    )

    out_dir = Path("data/gdm/filtered") / rawData_dir.parts[-3] / rawData_dir.parts[-2] / rawData_dir.parts[-1]
    out_dir.mkdir(parents=True, exist_ok=True)

    if clinical_filtered_df is not None and not clinical_filtered_df.empty:
        clinical_filtered_df.to_parquet(out_dir / "clinical_filtered.parquet", index=False)
        clinical_filtered_df.to_csv(out_dir / "clinical_filtered.csv", index=False)
        clinical_tr.to_csv(out_dir / "clinical_train.csv", index=False)
        clinical_tr.to_parquet(out_dir / "clinical_train.parquet", index=False)
        clinical_te.to_csv(out_dir / "clinical_test.csv", index=False)
        clinical_te.to_parquet(out_dir / "clinical_test.parquet", index=False)

    for mod, df in omics_dict.items():
        df.to_parquet(out_dir / f"{mod}.parquet")
        df.to_csv(out_dir / f"{mod}_all.csv")
    for mod, df in X_tr_dict.items():
        df.to_parquet(out_dir / f"{mod}_train.parquet")
        df.to_csv(out_dir / f"{mod}_train.csv")
    for mod, df in X_te_dict.items():
        df.to_parquet(out_dir / f"{mod}_test.parquet")
        df.to_csv(out_dir / f"{mod}_test.csv")
    y_tr.to_csv(out_dir / "labels_train.csv", header=True)
    y_te.to_csv(out_dir / "labels_test.csv", header=True)

    print(f"[processor CLI] wrote {len(tr_ids)} train / {len(te_ids)} test -> {out_dir}")
