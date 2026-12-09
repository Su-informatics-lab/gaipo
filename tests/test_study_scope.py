"""modeling_studyId: fetch, extract and the data model use every configured study; data_process and the
model steps use the selected ones."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.study_scope import configured_studies, is_modeled, modeling_studies

ROOT = Path(__file__).resolve().parents[1]
CFG = {"cancer_type_interest": ["Glioma"],
       "cBio_studyId": {"Glioma": "brain_cptac_2020"},
       "pedcBio_studyId": {"Glioma": "pbta_all"}}


def test_selection():
    assert configured_studies(CFG, "Glioma") == [("cbio", "brain_cptac_2020"), ("pedcbio", "pbta_all")]
    assert modeling_studies(CFG, "Glioma") == configured_studies(CFG, "Glioma")       # no key: all, as before
    for sel in ("pbta_all", "pedcbio:pbta_all", ["pbta_all"]):
        cfg = dict(CFG, modeling_studyId={"Glioma": sel})
        assert modeling_studies(cfg, "Glioma") == [("pedcbio", "pbta_all")]
        assert not is_modeled(cfg, "Glioma", "cbio", "brain_cptac_2020")
    with pytest.raises(ValueError, match="pbta"):
        modeling_studies(dict(CFG, modeling_studyId={"Glioma": "pbta"}), "Glioma")   # typo is an error


def test_post_analysis_uses_the_modeled_study():
    pytest.importorskip("torch")
    from src import post_analysis
    assert post_analysis._study_for_ct(CFG, "Glioma") == ("cbio", "brain_cptac_2020")   # old behavior
    cfg = dict(CFG, modeling_studyId={"Glioma": "pbta_all"})
    assert post_analysis._study_for_ct(cfg, "Glioma") == ("pedcbio", "pbta_all")
    assert [s for _, _, s in post_analysis._iter_studies(cfg)] == ["pbta_all"]


def test_processor_skips_studies_that_are_not_modeled(tmp_path, monkeypatch, capsys):
    from src import processor
    cfg = dict(CFG, modeling_studyId={"Glioma": "pbta_all"}, expression_profiles={"Glioma": ["mrna"]},
               processor={"labels": {"Glioma": {"column": "CANCER_TYPE"}}})
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "cfg.yaml"))
    monkeypatch.chdir(tmp_path)
    processor.data_process()                       # no extracts here: each modeled study is reported as missing
    out = capsys.readouterr().out
    assert "pedcbio:pbta_all" in out and "brain_cptac_2020" not in out


def _two_glioma_studies(fetch):
    """brain_cptac_2020 (cBioPortal) and pbta_all (PedcBioPortal); patient PT_1 is in both, with one
    glioblastoma sample in the first study and two pilocytic astrocytoma samples in the second."""
    rows = {("cbio", "brain_cptac_2020"): (["PT_1", "PT_2"],
                                           [("7316-1", "PT_1", "Glioblastoma"), ("7316-2", "PT_2", "Glioblastoma")]),
            ("pedcbio", "pbta_all"): (["PT_1", "PT_3"],
                                      [("BS_1", "PT_1", "Pilocytic astrocytoma"), ("BS_2", "PT_1", "Pilocytic astrocytoma"),
                                       ("BS_3", "PT_3", "Pilocytic astrocytoma")])}
    for (portal, study), (pts, sams) in rows.items():
        d = fetch / portal / "glioma" / study
        d.mkdir(parents=True)
        pd.DataFrame({"patientId": pts, "SEX": ["Female", "Male"]}).to_csv(d / "clinical_patients.csv", index=False)
        pd.DataFrame(sams, columns=["sampleId", "patientId", "CANCER_TYPE_DETAILED"]).to_csv(
            d / "clinical_samples.csv", index=False)


def _build(tmp_path, monkeypatch):
    from src import data_model
    fetch = tmp_path / "fetch"
    _two_glioma_studies(fetch)
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(dict(CFG, modeling_studyId={"Glioma": "pbta_all"})))
    gm = yaml.safe_load(open(ROOT / "config/gdc_mapping.yaml"))
    gm["cancer_type_interest"] = ["Glioma"]
    (tmp_path / "gdc_mapping.yaml").write_text(yaml.safe_dump(gm))
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "cfg.yaml"))
    monkeypatch.setenv("GDC_MAPPING_PATH", str(tmp_path / "gdc_mapping.yaml"))
    monkeypatch.setenv("DM_CONFIG", str(tmp_path / "gdc_mapping.yaml"))
    data_model.build_data_model(gdm_root=str(tmp_path / "gdm"), fetch_root=str(fetch),
                                schemas_dir=str(ROOT / "src/gdcdictionary/schemas"))
    return data_model, fetch, tmp_path / "gdm"


def test_data_model_models_every_fetched_study(tmp_path, monkeypatch, capsys):
    """modeling_studyId limits data_process and the model steps; the data model holds every study."""
    pytest.importorskip("duckdb")
    _, _, gdm = _build(tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert "not modeled" not in out and "2 sources with 4 patient records pooled into 3 cases" in out
    assert sorted(p.name for p in (gdm / "by_source").glob("*/*/*")) == ["brain_cptac_2020", "pbta_all"]
    manifest = pd.read_parquet(gdm / "indexes/source_manifest.parquet")
    assert manifest.groupby("study_id").size().to_dict() == {"brain_cptac_2020": 2, "pbta_all": 2}
    assert sorted(manifest[manifest.submitter_id == "PT_1"].portal) == ["cbio", "pedcbio"]   # both sources kept
    case = pd.read_parquet(gdm / "nodes/case.parquet")
    assert sorted(case.submitter_id) == ["PT_1", "PT_2", "PT_3"]                           # one case per patient
    links = pd.read_parquet(gdm / "indexes/links_sample_case.parquet")
    assert sorted(links[links.case_submitter_id == "PT_1"].sample_submitter_id) == ["7316-1", "BS_1", "BS_2"]
    assert len(pd.read_parquet(gdm / "nodes/sample.parquet")) == 5


def test_a_patient_in_two_studies_is_resolved_from_the_samples_of_both(tmp_path, monkeypatch):
    """Project-level concept annotations = the pooled tables that scripts/ontology_report.py reports as ALL."""
    pytest.importorskip("duckdb")
    from src.ontology import OntologyLayer
    data_model, fetch, gdm = _build(tmp_path, monkeypatch)
    by_source = {s: pd.read_parquet(gdm / "by_source" / p / "glioma" / s / "indexes/concept_annotations.parquet")
                 .set_index("subject_id") for p, s in (("cbio", "brain_cptac_2020"), ("pedcbio", "pbta_all"))}
    assert by_source["brain_cptac_2020"].loc["PT_1", "gdc_tumor_grade"] == "High Grade"   # each study on its own
    assert by_source["pbta_all"].loc["PT_1", "gdc_tumor_grade"] == "Low Grade"
    project = pd.read_parquet(gdm / "indexes/concept_annotations.parquet").set_index("subject_id")
    assert len(project) == 3 and project.loc["PT_1", "gdc_tumor_grade"] == "Low Grade"    # 2 of its 3 samples
    assert project.loc["PT_2", "gdc_tumor_grade"] == "High Grade"                          # only in the first study
    assert len(pd.read_parquet(gdm / "nodes/diagnosis.parquet")) == 3                      # one diagnosis per case
    # the same pooling as the report script
    dirs = [fetch / "cbio/glioma/brain_cptac_2020", fetch / "pedcbio/glioma/pbta_all"]
    p, s = data_model.pool_clinical([pd.read_csv(d / "clinical_patients.csv") for d in dirs],
                                    [pd.read_csv(d / "clinical_samples.csv") for d in dirs])
    ann = OntologyLayer(str(ROOT / "config/ontology"), str(ROOT / "src/gdcdictionary/schemas")).annotate_cases(p, s)
    pooled = pd.read_parquet(gdm / "by_cancer_type/glioma/indexes/concept_annotations.parquet")
    pd.testing.assert_frame_equal(pooled.reset_index(drop=True), ann.reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(project.reset_index(), pooled.reset_index(drop=True), check_dtype=False)


def test_one_source_per_cancer_type_is_used_as_it_is(tmp_path, monkeypatch, capsys):
    pytest.importorskip("duckdb")
    from src import data_model
    d = tmp_path / "fetch/pedcbio/glioma/pbta_all"
    d.mkdir(parents=True)
    pd.DataFrame({"patientId": ["PT_1"], "SEX": ["Female"]}).to_csv(d / "clinical_patients.csv", index=False)
    pd.DataFrame({"sampleId": ["BS_1"], "patientId": ["PT_1"], "CANCER_TYPE_DETAILED": ["Pilocytic astrocytoma"]}
                 ).to_csv(d / "clinical_samples.csv", index=False)
    gm = yaml.safe_load(open(ROOT / "config/gdc_mapping.yaml"))
    gm["cancer_type_interest"] = ["Glioma"]
    (tmp_path / "gdc_mapping.yaml").write_text(yaml.safe_dump(gm))
    monkeypatch.setenv("GDC_MAPPING_PATH", str(tmp_path / "gdc_mapping.yaml"))
    monkeypatch.setenv("DM_CONFIG", str(tmp_path / "gdc_mapping.yaml"))
    data_model.build_data_model(gdm_root=str(tmp_path / "gdm"), fetch_root=str(tmp_path / "fetch"),
                                schemas_dir=str(ROOT / "src/gdcdictionary/schemas"))
    assert not (tmp_path / "gdm/by_cancer_type").exists() and "pooled" not in capsys.readouterr().out
    a = pd.read_parquet(tmp_path / "gdm/indexes/concept_annotations.parquet")
    b = pd.read_parquet(tmp_path / "gdm/by_source/pedcbio/glioma/pbta_all/indexes/concept_annotations.parquet")
    pd.testing.assert_frame_equal(a, b)
