"""processor.labels.<type>.source: ontology - classes from the ontology layer's concept-derived grade."""
import numpy as np
import pandas as pd
import pytest
import yaml

from src import processor
from src.processor import LABEL_PROVENANCE, LABELS_LEFT_OUT, _build_binary_labels_general

LOW_DETAILED, HIGH_DETAILED = "Pilocytic astrocytoma", "Diffuse midline glioma, H3 K28-altered"
HIGH_TYPE = "High-grade glioma/astrocytoma (WHO grade III/IV)"

# one sample per patient unless noted; (CANCER_TYPE_DETAILED, ONCOTREE_CODE, CANCER_TYPE, WHO_CNS_DIAGNOSIS)
NA = np.nan
ROWS = [
    ("P1", LOW_DETAILED, "lggnos", "Low-grade glioma/astrocytoma (WHO grade I/II)", "Low-Grade Glioma, Pilocytic astrocytoma"),
    ("P2", HIGH_DETAILED, NA, "Diffuse midline glioma", NA),
    ("P3", NA, "lggnos", NA, NA),                           # detailed and WHO empty -> OncoTree code
    ("P4", NA, NA, HIGH_TYPE, NA),                          # only the broad type is filled
    ("P5", "Medulloblastoma", "mbl", "Medulloblastoma", NA),    # resolves, but the concept has no grade
    ("P6", "Not Reported", NA, NA, "Not Reported"),         # unresolved
    ("P7", "Low-grade glioma, KIAA1549-BRAF", NA, NA, NA),      # three samples: the most
    ("P7", "Low-grade glioma, KIAA1549-BRAF", NA, NA, NA),      # frequent value represents
    ("P7", HIGH_DETAILED, NA, NA, NA),                          # the patient
    # detailed empty: the WHO diagnosis comes before the OncoTree code, which here says the opposite
    ("P8", NA, "hggnos", NA, "Low-Grade Glioma, Pleomorphic xanthoastrocytoma"),
    # a glioneuronal tumor is not graded through the general OncoTree code any more
    ("P9", "Glial-neuronal tumor,  RTK", "lggnos", "Low-grade glioma/astrocytoma (WHO grade I/II)", "Low-Grade Glioma, NOS or NEC"),
    # the first column that resolves gives the label; the WHO diagnosis disagrees
    ("P10", "Low-grade glioma, IDH", "lggnos", NA, "High-Grade Glioma, Astrocytoma, IDH-mutant"),
]
SAMPLES = pd.DataFrame(ROWS, columns=["patientId", "CANCER_TYPE_DETAILED", "ONCOTREE_CODE", "CANCER_TYPE",
                                      "WHO_CNS_DIAGNOSIS"])
SAMPLES.insert(0, "sampleId", [f"S{i}" for i in range(len(SAMPLES))])
PATIENTS = pd.DataFrame({"patientId": sorted(SAMPLES.patientId.unique())})
KW = dict(label_source="ontology", label_column=None, clin_pat=PATIENTS, clin_sam=SAMPLES, mapping_series=None,
          label_map_override={"Low Grade": 0, "High Grade": 1})


def test_grade_of_the_concept_is_the_class():
    y, inv = _build_binary_labels_general(**KW, drop_unmapped=True)
    assert y.to_dict() == {"P1": 0, "P10": 0, "P2": 1, "P3": 0, "P4": 1, "P7": 0, "P8": 0}
    assert y.index.name == "patientId" and inv == {0: "Low Grade", 1: "High Grade"}
    assert LABELS_LEFT_OUT == {"concept 'Medulloblastoma' has no gdc_tumor_grade": 1, "diagnosis unresolved": 1,
                               "concept 'Glioneuronal and Neuronal Tumors' has no gdc_tumor_grade": 1}
    ann = LABEL_PROVENANCE["annotations"]
    assert ann.loc["P1", "disease_source"] == "samples.CANCER_TYPE_DETAILED"
    assert ann.loc["P3", "disease_source"] == "samples.ONCOTREE_CODE"          # fallback order
    assert ann.loc["P4", "disease_source"] == "samples.CANCER_TYPE"
    assert ann.loc["P7", "disease_predicate"] == "skos:broadMatch"             # qualifier kept in the source
    # values without a curated mapping that were passed over (P6: nothing resolved at all)
    assert ann.loc["P6", "skipped_source_values"] == "CANCER_TYPE_DETAILED=Not Reported; WHO_CNS_DIAGNOSIS=Not Reported"
    assert ann.loc["P6", "source_grades"] == "CANCER_TYPE_DETAILED=unmapped; WHO_CNS_DIAGNOSIS=unmapped"
    assert (ann.loc[["P1", "P2", "P3", "P4", "P7"], "skipped_source_values"] == "").all()


def test_who_diagnosis_comes_second_and_conflicts_are_flagged():
    _build_binary_labels_general(**KW, drop_unmapped=True)
    ann = LABEL_PROVENANCE["annotations"]
    # P8: no detailed type -> WHO diagnosis; PXA does not fix the grade, so the WHO family gives it
    assert ann.loc["P8", "disease_source"] == "samples.WHO_CNS_DIAGNOSIS"
    assert ann.loc["P8", "disease_concept_id"] == "NCIT:C132067" and ann.loc["P8", "disease_predicate"] == "skos:broadMatch"
    assert ann.loc["P8", "source_grades"] == "WHO_CNS_DIAGNOSIS=Low Grade; ONCOTREE_CODE=High Grade"
    assert bool(ann.loc["P8", "grade_conflict"])
    # P1: a WHO type under its family maps to the type (not used here: the detailed type resolves first)
    assert ann.loc["P1", "disease_source"] == "samples.CANCER_TYPE_DETAILED" and not ann.loc["P1", "grade_conflict"]
    assert ann.loc["P1", "source_grades"].count("Low Grade") == 4
    # P9: glioneuronal tumor by its detailed type, whatever the coarser columns say
    assert ann.loc["P9", "disease_concept_id"] == "NCIT:C4747" and pd.isna(ann.loc["P9", "gdc_tumor_grade"])
    assert ann.loc["P9", "gdc_primary_site"] == "Brain"            # typical site of the family
    assert not ann.loc["P9", "grade_conflict"]                     # "no grade" is not a conflict
    # P10: low grade by the detailed type, high grade by the WHO diagnosis
    assert ann.loc["P10", "gdc_tumor_grade"] == "Low Grade" and bool(ann.loc["P10", "grade_conflict"])
    assert "WHO_CNS_DIAGNOSIS=High Grade" in ann.loc["P10", "source_grades"]


def test_who_labels_follow_one_rule():
    """'<family>, <type>': the type's concept when it lies under the family's grade concept,
    otherwise the family's grade concept; labels are unique after normalization."""
    from src.ontology import OntologyLayer, normalize_label, read_sssom
    from pathlib import Path
    root = Path(processor.__file__).resolve().parents[1]
    layer = OntologyLayer(root / "config/ontology", root / "src/gdcdictionary/schemas")
    family = {"Low-Grade Glioma": "NCIT:C132067", "High-Grade Glioma": "NCIT:C4822"}
    terms = read_sssom(root / "config/ontology/source_terms.sssom.tsv")
    txt = terms[terms.subject_source == "TEXT"]
    # spellings that normalize to the same key must point to one concept
    assert (txt.groupby(txt.subject_label.map(normalize_label)).object_id.nunique() == 1).all()
    n = 0
    for r in txt.itertuples():
        fam = r.subject_label.split(",")[0].strip()
        if "," not in r.subject_label or fam not in family:
            continue
        n += 1
        lineage = [r.object_id] + layer.ancestors(r.object_id)
        assert family[fam] in lineage, r.subject_label           # never the other grade group, never ungraded
    assert n >= 20
    for label, concept, grade in [("Low-Grade Glioma, Pilocytic astrocytoma", "NCIT:C4047", "Low Grade"),
                                  ("High-Grade Glioma, Pleomorphic xanthoastrocytoma", "NCIT:C4822", "High Grade"),
                                  ("High-Grade Glioma, Glioblastoma, IDH-wildtype", "NCIT:C3058", "High Grade"),
                                  ("Low-Grade Glioma, Astrocytoma, IDH-mutant", "NCIT:C132067", "Low Grade")]:
        res = layer.resolve("TEXT", label)
        assert res.concept_id == concept and layer.related(concept, "has_grade")[1] == grade
    assert layer.resolve("TEXT", "Glioneuronal and neuronal tumors, Dysembryoplastic neuroepithelial tumor").concept_id == "NCIT:C9505"
    assert layer.related("NCIT:C9505", "has_grade") is None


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
    assert {"source_grades", "grade_conflict"} <= set(prov.columns) and not prov.grade_conflict.any()
    assert prov.loc[pts[3], "source_grades"] == "CANCER_TYPE_DETAILED=High Grade; CANCER_TYPE=unmapped"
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
