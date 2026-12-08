"""processor.labels.<type>.source: ontology - classes from the ontology layer's concept-derived grade."""
import numpy as np
import pandas as pd
import pytest
import yaml

from src import processor
from src.processor import LABEL_PROVENANCE, LABELS_LEFT_OUT, _build_binary_labels_general

LOW_DETAILED, HIGH_DETAILED = "Pilocytic astrocytoma", "Diffuse midline glioma, H3 K28-altered"
HIGH_TYPE = "High-grade glioma/astrocytoma (WHO grade III/IV)"

# one sample per patient unless noted; (CANCER_TYPE_DETAILED, ONCOTREE_CODE, CANCER_TYPE)
ROWS = [
    ("P1", LOW_DETAILED, "lggnos", "Low-grade glioma/astrocytoma (WHO grade I/II)"),
    ("P2", HIGH_DETAILED, np.nan, "Diffuse midline glioma"),
    ("P3", np.nan, "lggnos", np.nan),                       # detailed empty -> OncoTree code
    ("P4", np.nan, np.nan, HIGH_TYPE),                      # only the broad type is filled
    ("P5", "Medulloblastoma", "mbl", "Medulloblastoma"),    # resolves, but the concept has no grade
    ("P6", "Not Reported", np.nan, np.nan),                 # unresolved
    ("P7", "Low-grade glioma, KIAA1549-BRAF", np.nan, np.nan),      # three samples: the most
    ("P7", "Low-grade glioma, KIAA1549-BRAF", np.nan, np.nan),      # frequent value represents
    ("P7", HIGH_DETAILED, np.nan, np.nan),                          # the patient
]
SAMPLES = pd.DataFrame(ROWS, columns=["patientId", "CANCER_TYPE_DETAILED", "ONCOTREE_CODE", "CANCER_TYPE"])
SAMPLES.insert(0, "sampleId", [f"S{i}" for i in range(len(SAMPLES))])
PATIENTS = pd.DataFrame({"patientId": sorted(SAMPLES.patientId.unique())})
KW = dict(label_source="ontology", label_column=None, clin_pat=PATIENTS, clin_sam=SAMPLES, mapping_series=None,
          label_map_override={"Low Grade": 0, "High Grade": 1})


def test_grade_of_the_concept_is_the_class():
    y, inv = _build_binary_labels_general(**KW, drop_unmapped=True)
    assert y.to_dict() == {"P1": 0, "P2": 1, "P3": 0, "P4": 1, "P7": 0}
    assert y.index.name == "patientId" and inv == {0: "Low Grade", 1: "High Grade"}
    assert LABELS_LEFT_OUT == {"concept 'Medulloblastoma' has no gdc_tumor_grade": 1, "diagnosis unresolved": 1}
    ann = LABEL_PROVENANCE["annotations"]
    assert ann.loc["P1", "disease_source"] == "samples.CANCER_TYPE_DETAILED"
    assert ann.loc["P3", "disease_source"] == "samples.ONCOTREE_CODE"          # fallback order
    assert ann.loc["P4", "disease_source"] == "samples.CANCER_TYPE"
    assert ann.loc["P7", "disease_predicate"] == "skos:broadMatch"             # qualifier kept in the source
    # values without a curated mapping that were passed over (P6: nothing resolved at all)
    assert ann.loc["P6", "skipped_source_values"] == "CANCER_TYPE_DETAILED=Not Reported"
    assert (ann.loc[["P1", "P2", "P3", "P4", "P7"], "skipped_source_values"] == "").all()


def test_patients_without_a_grade_stop_the_run_unless_dropped():
    with pytest.raises(ValueError, match="has no gdc_tumor_grade.*drop_unmapped|drop_unmapped"):
        _build_binary_labels_general(**KW)
    with pytest.raises(ValueError, match="not a column of the ontology annotation"):
        _build_binary_labels_general(**{**KW, "label_column": "no_such_column"})


def test_other_label_sources_clear_the_provenance():
    _build_binary_labels_general(**KW, drop_unmapped=True)
    assert LABEL_PROVENANCE
    _build_binary_labels_general(label_source="samples", label_column="CANCER_TYPE", clin_pat=PATIENTS,
                                 clin_sam=SAMPLES, mapping_series=None, drop_unmapped=True,
                                 label_map_override={HIGH_TYPE: 1, "Medulloblastoma": 0})
    assert not LABEL_PROVENANCE


def _write_study(root, rng, n=40):
    d = root / "data/fetch/cbioportal_api_request/pedcbio/glioma/pbta_all"
    d.mkdir(parents=True)
    pts = [f"PT_{i:02d}" for i in range(n)]
    detailed = [LOW_DETAILED if i % 2 == 0 else HIGH_DETAILED for i in range(n)]
    detailed[0], detailed[1] = "Medulloblastoma", "Not Reported"          # left out of the cohort
    ctype = ["x"] * n
    oncotree = [np.nan] * n
    detailed[2], oncotree[2] = np.nan, "lggnos"                            # graded through the fallback
    detailed[4], oncotree[4] = "Inflammatory lesion", "lggnos"             # unmapped value, coarser code
    pd.DataFrame({"patientId": pts, "AGE": rng.integers(1, 15, n), "SEX": rng.choice(["Male", "Female"], n),
                  "OS_MONTHS": rng.uniform(5, 100, n), "OS_STATUS": ["0:LIVING"] * n}).to_csv(
        d / "clinical_patients.csv", index=False)
    pd.DataFrame({"sampleId": [f"BS_{i:02d}" for i in range(n)], "patientId": pts, "CANCER_TYPE": ctype,
                  "CANCER_TYPE_DETAILED": detailed, "ONCOTREE_CODE": oncotree}).to_csv(
        d / "clinical_samples.csv", index=False)
    high = np.array([v == HIGH_DETAILED for v in detailed], dtype=float)
    for fname, n_feat in [("pbta_all_rna_seq_v2_mrna.tsv", 30), ("pbta_all_linear_CNA.tsv", 30)]:
        X = rng.normal(5.0, 1.0, size=(n_feat, n))
        X[:6] += 2.0 * high
        df = pd.DataFrame(X, columns=[f"BS_{i:02d}" for i in range(n)])
        df.insert(0, "hugoGeneSymbol", [f"G{i}" for i in range(n_feat)])
        df.to_csv(d / fname, sep="\t", index=False)
    # CCDI sample-to-subject list (it lacks some samples: the portal's sample table covers those)
    m = root / "data/fetch/ccdi_api_request/sample_ids"
    m.mkdir(parents=True)
    pd.DataFrame({"sample_id": [f"BS_{i:02d}" for i in range(n - 5)], "subject_id": pts[:n - 5]}).to_csv(
        m / "glioma.csv", index=False)
    return pts


def test_data_process_with_ontology_labels(tmp_path, monkeypatch):
    pts = _write_study(tmp_path, np.random.default_rng(0))
    cfg = {"cancer_type_interest": ["Glioma"], "pedcBio_studyId": {"Glioma": "pbta_all"},
           "expression_profiles": {"Glioma": ["mrna", "linear_cna"]},
           "processor": {"labels": {"Glioma": {
               "source": "ontology", "map": {"Low Grade": 0, "High Grade": 1}, "drop_unmapped": True,
               "class_names": {0: "Low-grade", 1: "High-grade"},
               "omics_files": {"mrna": "pbta_all_rna_seq_v2_mrna.tsv", "linear_cna": "pbta_all_linear_CNA.tsv"},
               "var_threshold": [0.0, 0.0], "alpha": [0.5, 0.5], "top_k": [10, 10], "test_size": 0.25, "seed": 1}}}}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "cfg.yaml"))
    monkeypatch.chdir(tmp_path)                    # the ontology folders are found in the repository
    processor.data_process()

    out = tmp_path / "data/gdm/filtered/pedcbio/glioma/pbta_all"
    y = pd.concat([pd.read_csv(out / f"labels_{s}.csv", index_col=0) for s in ("train", "test")]).iloc[:, 0]
    assert len(y) == 38 and pts[0] not in y.index and pts[1] not in y.index
    assert y[pts[2]] == 0 and y[pts[3]] == 1 and y[pts[4]] == 0
    prov = pd.read_csv(out / "labels_provenance.tsv", sep="\t", index_col=0)
    assert set(prov.index) == set(y.index) and set(prov.split) == {"train", "test"}
    assert (prov.label == prov.gdc_tumor_grade.map({"Low Grade": 0, "High Grade": 1})).all()
    assert prov.loc[pts[2], "disease_source"] == "samples.ONCOTREE_CODE"
    # a label that rests on a coarser column after an unmapped value is marked for review
    assert prov.loc[pts[4], "skipped_source_values"] == "CANCER_TYPE_DETAILED=Inflammatory lesion"
    assert prov.skipped_source_values.fillna("").ne("").sum() == 1
    assert prov.loc[pts[3], "disease_concept_id"] == "NCIT:C185368"
    assert {"disease_source_value", "disease_predicate", "grade_concept_label"} <= set(prov.columns)

    from src.cohort import class_names, load_labels
    lab = load_labels("pedcbio", "Glioma", "pbta_all")
    assert len(lab) == 38 and class_names(cfg, "Glioma") == {0: "Low-grade", 1: "High-grade"}

    # back to a source column: the provenance file of the earlier run is removed
    cfg["processor"]["labels"]["Glioma"].update({"source": "samples", "column": "CANCER_TYPE_DETAILED",
                                                 "map": {LOW_DETAILED: 0, HIGH_DETAILED: 1}})
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    processor.data_process()
    assert not (out / "labels_provenance.tsv").exists()
