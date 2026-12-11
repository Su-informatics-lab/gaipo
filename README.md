# GAIPO

**Graph Artificial Intelligence for Pediatric Oncology**

The Childhood Cancer Data Initiative (CCDI) ecosystem provides essential clinicogenomic data for deep learning in pediatric cancer research. To enable the efficient use of the CCDI resource for AI model training and implementation, we developed a generic graph AI platform, Graph Artificial Intelligence for Pediatric Oncology (GAIPO), as well as the standards of data, model, and pipeline, to streamline the use of CCDI clinicogenomics data of various data modalities from bulk and single-cell omics data to clinical information in AI development. GAIPO provides a comprehensive workflow: 

(1) Data fetching through CCDI Data Federation Resource API and cBioPortal API, and ScPCA for clinical metadata, multi-omics, and spatial transcriptomics data; 

(2) Data modeling through mapping and harmonizing the fetched clinical and genomics data according to the CCDI data model; 

(3) Graph construction functionalities through GraphML from NetworkX; 

(4) Implementation of previously published graph AI models and development of novel models; 

(5) Post-analysis, such as cancer type classification, patient stratification, clustering, survival analysis, and feature selection. 


![GAIPO overview](image/GAIPO.png)

## Overview

Advances in artificial intelligence (AI) are shifting the paradigm in precision medicine for pediatric cancer, including biomarker identification, drug discovery, and survival analysis. Studies of advanced AI models for Pediatric oncology research often combine heterogeneous clinical and omics data collected across multiple programs and platforms. GAIPO organizes this process into reproducible modules that can be run independently or as an end-to-end pipeline.

The framework is designed to support:

- Cohort and identifier discovery from CCDI Federation sources.
- Extraction of clinical and multi-omics data.
- Harmonization into CCDI/GDC-supported, analysis-ready data models.
- Modality-specific quality control, feature selection, and scaling.
- Patient-similarity graph construction (for clinicogenomic data).
- Graph AI model implementation (MOGONET) for patient classification, with a cross-validation benchmark.
- Model interpretation, biomarker prioritization, and post-model survival analysis.
- Reproducible execution through Docker Compose.

> [!IMPORTANT]
> GAIPO is research software. It is not intended for clinical diagnosis, treatment selection, or other direct clinical use.

## Workflow

![GAIPO workflow](image/GAIPO_WORKFLOW.png)

The pipeline contains seven ordered stages:

| Stage | CLI name | Purpose | Representative outputs |
| --- | --- | --- | --- |
| 1 | `data_fetch` | Discover and retrieve cohort-level subject and sample identifiers. | Subject IDs, sample IDs, cohort manifests |
| 2 | `data_extract` | Extract clinical and omics data from configured sources. | Raw or source-aligned TSV, Zarr, and Parquet files |
| 3 | `data_model` | Harmonize extracted records into a GDC-shaped data model. | Case, sample, demographic, ID-map, and file-node Parquets |
| 4 | `data_process` | Align patients, labels and omics; filter and pre-select the features of each modality; min-max scale them; split the patients into training and test sets. | Selected feature matrices (all, train, test), labels, `feature_selection.tsv` and `labels_provenance.tsv` |
| 5 | `graph_construct` | Build patient-similarity graphs from processed features. | Per view: `.adj.npz` adjacency matrices (the matrices the GCN uses: self-loops added, rows normalized) and, with `save_graphml: true`, GraphML files with the same edges and the cosine similarity as edge weight |
| 6 | `graph_ai_model` | Train MOGONET (a GCN encoder and a classifier per view, VCDN fusion) and evaluate it on the held-out test split. | Model weights (`.pt`), `meta.json` and `metrics.json` (accuracy, macro F1, AUC) |
| 7 | `post_analysis` | Interpret trained models and perform downstream statistical analyses. | Feature rankings, Kaplan–Meier analyses, log-rank results, and figures |

Each stage consumes the outputs of the preceding stage. Intermediate artifacts are retained so that a stage can be rerun without repeating the entire workflow.

## Data and Modeling Components

### Data sources

GAIPO is designed to work with pediatric cancer data available through the CCDI ecosystem and related genomic portals. Depending on the study configuration and access permissions, sources may include:

- PCDC
- Treehouse
- St. Jude Cloud
- Kids First
- CCDI ecDNA
- cBioPortal or PedcBioPortal-compatible studies
- Single-cell Pediatric Cancer Atlas Portal (ScPCA)

Availability varies by cohort. Users are responsible for complying with the data-use agreements, authentication requirements, and access controls of each source.

### Supported data types

The framework can integrate clinical variables with one or more genomics modalities, including:

- mRNA expression
- Copy-number alteration data
- DNA methylation
- miRNA expression

The exact modalities used in a run depend on the cohort configuration and data availability.

This repository holds GAIPO's functions for clinicogenomic data (clinical metadata and bulk omics). GAIPO's functions for clinicospatial data are reported separately.

### Graph construction

For clinicogenomic data, patients are the graph nodes and their processed clinical or omics features are the node features. Two patients are connected when their cosine distance is at most a cutoff. The cutoff is read from the training patients so that a patient has about `edges_per_node` neighbors on average, itself included (with `edges_per_node: 5`, about four neighbors plus a self-loop). The training graph holds the training patients. In the train–test graph, test patients are connected only to training patients, with the same cutoff.

### Graph AI and interpretation

This repository implements MOGONET for patient classification (in the example: histology for Wilms tumor and grade group for glioma):

- Each view has a graph convolutional network (GCN) encoder and a classifier. The views are the omics modalities and, when `model_mogonet.clinical_view.enabled` is true, the clinical variables.
- The clinical view either has its own patient-similarity graph and GCN encoder (`clinical_view.graph: true`) or goes directly to its classifier (`false`).
- With two or more views, a View Correlation Discovery Network (VCDN) fuses the predictions of the views.
- Training has two stages: the encoders and classifiers are pretrained, and then trained together with VCDN (`model_mogonet.epochs`, `lr`, `gcn_hidden`, `seed`).

The `benchmark` step compares MOGONET with Gaussian Naive Bayes and Random Forest by stratified k-fold cross-validation.

Post-analysis provides ablation-based feature importance per omics modality, hierarchical clustering of the model's latent features, Kaplan–Meier curves, and log-rank tests.

The processed features, graphs and outputs of these steps can also be used to develop new graph AI models. PCGS (see [Citation](#citation)), which combines omics-specific GNN encoders with cross-attention fusion and multi-head task losses, was developed on GAIPO and is reported separately.

## Getting Started

### Prerequisites

Choose one of the following execution options:

1. **Docker Compose** — recommended for a reproducible environment.
2. **Local Python environment** — useful for development and debugging.

For either option, clone the repository and enter its root directory:

```bash
git clone https://github.com/Su-informatics-lab/gaipo.git
cd GAIPO
```

Before running the pipeline, set the cancer types, search terms, studies, modalities and labels in `config/pipeline_config.yaml`; [Configuring a run](#configuring-a-run-configpipeline_configyaml) walks through every block with Wilms tumor and glioma as the example.

Do not commit access tokens, passwords, controlled-data identifiers, or other secrets to the repository.

### Local Python environment

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run commands from the repository root so that Python can resolve the `src` package and the pipeline can locate its configuration and output directories.

## Configuring a run (`config/pipeline_config.yaml`)

Every step reads one file, `config/pipeline_config.yaml` (or the file named by the `CONFIG_PATH` environment variable). Edit it in place before a run, and keep a copy of the version used for each set of published results. The blocks are keyed by **cancer type**: the same name (e.g. `"Wilms Tumor"`, `"Glioma"`) must be used in every block, and output folders use its lower-case form with underscores (`wilms_tumor`, `glioma`).

| Block | Read by | What it sets |
| --- | --- | --- |
| `cancer_type_interest` | every step | The cancer types to run. Types not listed are skipped. |
| `default_type_terms`, `custom_type_terms` | `data_fetch` | Search strings sent to the CCDI Data Federation per cancer type (case-insensitive substring match on the diagnosis). Put new cancer types in `custom_type_terms`. |
| `search` | `data_fetch` | `use_ontology: false` (default) searches with the lists above; `true` builds the search from the NCIt concept set named in `search.cohorts` (see `config/ontology/`). |
| `cBio_studyId`, `pedcBio_studyId` | `data_extract` onward | The cBioPortal / PedcBioPortal studies per cancer type (one ID or a list). Only CCDI subjects that are patients of these studies are extracted. |
| `modeling_studyId` | `data_process`, `graph_construct` onward | Optional subset of those studies to train models on per cancer type (e.g. Glioma: pbta_all). Unset: all. `data_model` always uses every study. |
| `expression_profiles` | `data_extract`, `data_process` | The omics per cancer type: `mrna`, `mirna`, `methylation`, `linear_cna`. |
| `processor.labels` | `data_process`, `benchmark` | Per cancer type: the label column, where it is (`samples` or `patients`), the map from its values to 0/1, and the feature-selection settings. |
| `patient_similarity_graph`, `model_mogonet`, `post_analysis`, `benchmark` | later steps | Graph, model, analysis and cross-validation settings. |

### Example: Wilms tumor and glioma

**1. Cancer types.** List both:

```yaml
cancer_type_interest:
  - "Wilms Tumor"
  - "Glioma"
```

**2. Search terms for `data_fetch`.** The fixed lists for both types are already defined; keep the ontology search off to use them:

```yaml
default_type_terms:
  Wilms Tumor: ["wilms", "nephroblastoma", "8960/3 : Nephroblastoma, NOS"]
  Glioma: ["glioma", "high-grade glioma", "low-grade glioma"]
search:
  use_ontology: false
```

To search with the ontology layer instead, set `use_ontology: true` (both types already have a cohort under `search.cohorts`). Also set `compare_with_config: false` unless you want the ontology-vs-fixed-list report: with `true`, both sets of queries are sent. For a cancer type not listed here, add its terms under `custom_type_terms`, for example `Neuroblastoma: ["neuroblastoma"]`.

**3. Studies for `data_extract`.** Wilms tumor comes from cBioPortal; glioma from PedcBioPortal (PBTA, used for modeling) and cBioPortal (CPTAC):

```yaml
cBio_studyId:
  "Wilms Tumor": "wt_target_2018_pub"
  "Glioma": "brain_cptac_2020"
pedcBio_studyId:
  "Glioma": "pbta_all"
```

To fetch, extract and harmonize both glioma studies but train models on only one study per cancer
type (wt_target_2018_pub for Wilms tumor, pbta_all for glioma), add `modeling_studyId`. It is read
by `data_process`, `graph_construct`, `graph_ai_model`, `post_analysis` and `benchmark`. `data_fetch`,
`data_extract` and `data_model` use every study above: the data model holds brain_cptac_2020 and
pbta_all, with a patient present in both studies as one case that keeps the samples of both
(`data/gdm/by_cancer_type/glioma/`; each study on its own is under `data/gdm/by_source/`), and
`scripts/ontology_report.py` and `scripts/label_concordance.py --compare` read both studies:

```yaml
modeling_studyId:
  "Wilms Tumor": "wt_target_2018_pub"
  "Glioma": "pbta_all"          # a study ID, "portal:study_id", or a list
```

Without `modeling_studyId` (or for a cancer type not listed in it), models are trained on every study.

By default `data_extract` keeps the samples that CCDI lists for the matched patients and that the
portal also has. CCDI can list only some of a patient's samples (in TARGET Wilms tumor, 126 of 657),
which drops omics samples. To take every portal sample of the matched patients instead:

```yaml
extract:
  samples:
    "Wilms Tumor": patients   # default for every type: ccdi; a single value applies to all types
```

CCDI lists PBTA and CPTAC samples under biospecimen IDs (`BS_…`), not the portal's sample IDs
(`7316-…`). When none of the CCDI sample IDs is a sample of the study, `data_extract` takes every
portal sample of the matched patients and says so in the log; `samples: {"Glioma": patients}` makes
this explicit. Omics are fetched 200 samples per request (`extract: chunk_samples: 200`).

PedcBioPortal needs a data-access token. Set it in the shell (or in a git-ignored `.env` file next to `docker-compose.yml`) and leave `auth:` in the YAML as `null`:

```bash
export PEDCBIOPORTAL_API_TOKEN="<your token>"
```

**4. Omics.**

```yaml
expression_profiles:
  "Wilms Tumor": [mrna, mirna, methylation]
  "Glioma": [mrna, linear_cna]
```

A study can have several files per modality (wt_target_2018_pub has microarray and RNA-seq mRNA).
`data_process` takes the first match (for mRNA, RNA-seq z-scores first) and prints the file it used.
To choose one, name it (or a glob) under the cancer type's `processor.labels` block:

```yaml
processor:
  labels:
    Wilms Tumor:
      omics_files: {mrna: "wt_target_2018_pub_mrna.tsv"}   # microarray
```

**5. Labels for `data_process`.** The map must cover every value of the label column in the extracted study (the processor stops otherwise), so look the values up after `data_extract`:

```bash
python -c "import pandas as pd; print(pd.read_csv('data/fetch/cbioportal_api_request/pedcbio/glioma/pbta_all/clinical_samples.csv')['CANCER_TYPE'].value_counts())"
```

```yaml
processor:
  labels:
    Wilms Tumor:
      source: samples
      column: HISTOLOGY_CLASSIFICATION_IN_PRIMARY_TUMOR
      map: "FHWT=0,DAWT=1"
    Glioma:
      source: samples
      column: CANCER_TYPE
      map:                     # mapping form: needed when a value contains a comma
        "Low-grade glioma/astrocytoma (WHO grade I/II)": 0
        "High-grade glioma/astrocytoma (WHO grade III/IV)": 1
      drop_unmapped: true      # leave out samples whose value is not in the map
```

`map` is either a string (`"FHWT=0,DAWT=1"`) or a YAML mapping as above; use the mapping when a value
contains a comma (e.g. "Low-Grade Glioma, NOS or NEC"). Several values can map to the same class.
Optional `class_names` (e.g. `class_names: {0: Low-grade, 1: High-grade}`) names the classes in the
cohort table and the KM plots; without it, names come from the map (the single value of a class, or
Low-grade / High-grade when every value of the class says so).

**Labels from the ontology layer.** With `source: ontology` the class is a value that the ontology
layer derives from each patient's diagnosis, so the labels follow the same standardization as the
data model instead of one source column:

```yaml
    Glioma:
      source: ontology
      column: gdc_tumor_grade            # default; any column of the ontology annotation
      map: {"Low Grade": 0, "High Grade": 1}
      drop_unmapped: true                # leave out patients without a grade
```

For every patient, the diagnosis columns are tried in the order of `config/ontology/element_map.yaml`
(for PBTA: `CANCER_TYPE_DETAILED`, then `WHO_CNS_DIAGNOSIS`, then `ONCOTREE_CODE`, then
`CANCER_TYPE`; fields that repeat one of these, such as `MOLECULAR_SUBTYPE` and `CANCER_GROUP`, and
the free-text pathology diagnosis are not read). An empty value or a
value without a curated mapping is skipped, and a patient with several samples is represented by
the most frequent value of the column. The first value that resolves gives the NCIt concept, and
the concept gives the grade (`has_grade` in `config/ontology/concept_relations.tsv`, inherited by
subtypes: e.g. Pilocytic Astrocytoma is Low Grade, Diffuse Midline Glioma, H3 K27-Altered is High
Grade). Patients whose diagnosis does not resolve, or whose concept has no grade (e.g.
Medulloblastoma, Oligodendroglioma), are left out and counted in the log. `data_process` writes
`labels_provenance.tsv` next to the labels: one row per modeled patient with the label, the split,
the source column and value, the NCIt concept, the match predicate and the grade. Its column
`skipped_source_values` lists values without a curated mapping in the columns tried before the one
that gave the concept (e.g. `CANCER_TYPE_DETAILED=Inflammatory lesion` for a patient whose concept
came from `ONCOTREE_CODE`). The log counts these patients: review them, and add a mapping for the
value to `config/ontology/source_terms.sssom.tsv` where the coarser code does not describe the tumor.
`source_grades` gives the grade every filled diagnosis column implies when it is resolved by itself
(e.g. `CANCER_TYPE_DETAILED=Low Grade; WHO_CNS_DIAGNOSIS=High Grade; ...`), and `grade_conflict`
is true when two columns imply different grades. The label still follows the first column that
resolves; the log counts the conflicts so they can be reported or reviewed.

A WHO diagnosis is written as "family, type" (e.g. "Low-Grade Glioma, Pilocytic astrocytoma"). It
maps to the concept of the type when that concept lies under the family's grade concept (Pilocytic
Astrocytoma under Low Grade Glioma), and otherwise to the family's grade concept as a broad match
(e.g. "High-Grade Glioma, Pleomorphic xanthoastrocytoma" to Malignant Glioma, because the type can
be grade 2 or 3), so a stated grade group is never lost.

The labels apply to every study of a cancer type. If two studies of one type use different values (as PBTA and CPTAC do), process one study at a time by commenting out the other study ID in step 3. To model only the classes in the map (e.g. low- vs high-grade glioma when the extract also holds other tumor types or blank values), add `drop_unmapped: true` under the cancer type: samples whose value is missing or not in the map are then left out, and the processor prints how many per value.

**6. Run and check.**

```bash
python -m src.main --call data_fetch      # both cancer types; about 2 h for these two with the fixed lists
python -m src.main --call data_extract
python scripts/fetch_counts.py            # counts for the run (see below)
```

`data_fetch` writes `data/fetch/ccdi_api_request/subject_ids/<type>.csv` and `sample_ids/<type>.csv` (one row per CCDI source and ID), `data/fetch/ccdi_api_request/search_skipped.tsv` (sources that returned no records, e.g. PCDC and ccdi-ecDNA), and `data/gdm/indexes/idmap.parquet`. `data_extract` writes `data/fetch/cbioportal_api_request/<portal>/<type>/<study_id>/` with `clinical_patients.csv`, `clinical_samples.csv` and one TSV per omics profile. Both steps overwrite earlier outputs, so copy `data/fetch/` before rerunning if you need the previous files.

`scripts/fetch_counts.py` reports the subject and sample IDs found per cancer type and CCDI source (and unique across sources), and the patients, samples and omics samples extracted per study. With `--compare <folder with an earlier ccdi_api_request/ and cbioportal_api_request/>` it also lists the IDs added or removed since that run.

## Running the Pipeline

### Run the complete pipeline

```bash
python -m src.main --all
```

This executes all stages in dependency order:

```text
data_fetch → data_extract → data_process → data_model → graph_construct → graph_ai_model → post_analysis
```

### Run one stage

```bash
# 1. Fetch subject and sample identifiers
python -m src.main --call data_fetch

# 2. Extract clinical and omics data
python -m src.main --call data_extract

# 3. Build GDC-shaped data-model tables
python -m src.main --call data_model

# 4. Process data and select features
python -m src.main --call data_process

# 5. Construct patient-similarity graphs
python -m src.main --call graph_construct

# 6. Train and evaluate Graph AI models
python -m src.main --call graph_ai_model

# 7. Run model interpretation and downstream analyses
python -m src.main --call post_analysis
```

When running a single downstream stage, confirm that all required upstream outputs already exist.

### Run selected stages

Pass stage names as a comma-separated list, with no spaces:

```bash
python -m src.main --call data_fetch,data_extract
```

For example, to rebuild the graph and rerun the model and post-analysis:

```bash
python -m src.main --call graph_construct,graph_ai_model,post_analysis
```

### Run through a specified stage

Use `--until` to start at the beginning of the pipeline and stop after the named stage:

```bash
python -m src.main --until graph_construct
```

### Cross-validation benchmark

`benchmark` is an on-demand stage (not part of `--all`). It compares MOGONET with Gaussian Naive Bayes and Random Forest by stratified k-fold cross-validation with one seed, and reports the mean and standard deviation of accuracy, macro F1, and AUC across the test folds.

```bash
python -m src.main --call benchmark
```

Settings are in the `benchmark` block of `config/pipeline_config.yaml` (`n_splits`, `seed`, `sd_ddof`, `models`, `feature_selection`); MOGONET uses the `model_mogonet` hyperparameters. With `feature_selection: in_fold` (default), the processor's feature selection and min-max scaling are refitted on each training fold, so test folds are not used before prediction; this needs the `data_extract` outputs. `feature_selection: precomputed` reuses the `data_process` matrices, which were selected on all patients. Results are written to `data/analysis/benchmark/` (`cv_folds.csv` per fold, `cv_splits.csv` with the fold assignment of every patient, and `cv_summary.csv` / `cv_summary.md` with mean ± SD).

### Figures of the evaluation metrics

`scripts/plot_metrics.py` draws the metrics that `benchmark` and `graph_ai_model` write as tables:

```bash
python scripts/plot_metrics.py
```

For each study it writes two figures (PNG and PDF) to `data/analysis/metrics_figures/<portal>/<type>/<study_id>/`:

- `cv_metrics`: mean accuracy, macro F1 and AUC of each model over the test folds, with the SD as whiskers and the value of every fold as a dot (from `cv_folds.csv`).
- `test_metrics`: accuracy, macro F1 and AUC of the trained model on the held-out test split (from `metrics.json`).

The numbers are those of `cv_summary.csv` and `metrics.json`. A color belongs to a model, whichever models were run. `--benchmark-dir`, `--models-dir`, `--out`, `--sd-ddof` and `--dpi` set the folders, the SD (default `benchmark.sd_ddof`) and the resolution.

### Cohort table (Table 2)

After `data_process`, `scripts/cohort_table.py` tabulates the modeled patients (`labels_train.csv` +
`labels_test.csv` of each modeled study) by class, with their clinical values from the extract
(`clinical_patients.csv`, then `clinical_samples.csv`): age at diagnosis (No. (%) and median (IQR),
overall and in 0-5, 6-11 and 12+ years), sex, ethnicity, race, OS status and follow-up, EFS status
and event-free follow-up, and clinical stage.

```bash
python scripts/cohort_table.py                 # every cancer type in cancer_type_interest
```

It writes `data/analysis/cohort_table/cohort_table.tsv` and `.md` (one column per class, then All),
`cohort_values.tsv` (every source value and the row it was counted in) and `cohort_patients.tsv` (one
row per patient), and prints the column used for each row. The first column found is used (e.g. age:
`AGE`, then `AGE_AT_DIAGNOSIS`, `AGE_IN_DAYS`, `AGE_AT_DIAGNOSIS_DAYS`; EFS: `EFS_STATUS`, then
`EVENT_TYPE`, where a blank TARGET event type is no event). To use another column or unit:

```bash
python scripts/cohort_table.py --column "Glioma:age=AGE_AT_DIAGNOSIS_DAYS:days"
```

### Kaplan–Meier curves (`post_analysis.survival`)

`post_analysis` draws KM curves for each modeled study. `group_col` is a clinical column or `label`
(the class modeled by `data_process`, named by `class_names`), given once or per cancer type;
`subset` restricts the curves to the `test` (or `train`) patients of the `data_process` split:

```yaml
post_analysis:
  survival:
    enabled: true
    group_col:
      "Wilms Tumor": HISTOLOGY_CLASSIFICATION_IN_PRIMARY_TUMOR
      "Glioma": label                # low- vs high-grade, as modeled
    subset: {"Glioma": test, "Wilms Tumor": test}   # all (default), train or test; one value or one per cancer type
    time_col: OS_MONTHS
    status_col: OS_STATUS
    title: {"Wilms Tumor": "OS by histology", "Glioma": "OS by Grade Group"}
    style: publication               # default, or publication: figure-panel layout (below)
    legend: below                    # publication: below (default) or inside
    xlim: {"Glioma": [0, 300], "Wilms Tumor": [0, 150]}   # optional x-axis range; one range or one per cancer type
    out_dir: data/analysis/km
```

It writes `data/analysis/km/<portal>/<type>/<study_id>/km.png` and `km_stats.tsv` (patients, events
and median survival per group, log-rank p-value). With `style: publication` the figure follows the
PCGS layout: the `title` text (plus the subset, e.g. "OS by Grade Group (test set)", without the
cancer type and study) and "log-rank p-value = …" above the axes, 22-pt titles, labels and ticks,
a 20-pt legend, and a 600-dpi PNG plus a PDF. Every figure has the same canvas and the same axes
box, with the titles and legend centered on the axes, so KM figures placed side by side (for
example the grade-group and cluster curves) line up. `legend: below` puts the legend under the
x-axis label, where it never covers a curve; `legend: inside` puts it inside the axes at the first
spot clear of every curve and confidence band, or below when there is none. Set `xlim` to give
the figures of a cancer type the same time axis.

### Hierarchical clustering (`post_analysis.clustering`)

`post_analysis` can also group the patients without their labels: each patient's latent features
are the outputs of the trained model's GCN encoders (last layer, one block per omics view,
concatenated). Training patients are embedded through the training graph, test patients through
the train–test graph, as when the model predicts them. Ward hierarchical clustering (Euclidean
distance) cuts them into `n_clusters` groups. With two clusters, the cluster whose patients have
the lower median `time_col` is "High-risk" and the other "Low-risk"; KM curves and the log-rank
test compare the groups (patients with survival data):

```yaml
post_analysis:
  clustering:
    enabled: true
    subset: test                     # test (default), train or all
    n_clusters: 2
    include_clinical: false          # true: also the clinical view
    standardize: false               # true: z-score each latent dimension first
    cancer_types: ["Glioma", "Wilms Tumor"]   # default: every type with a trained model
    time_col: OS_MONTHS
    status_col: OS_STATUS
    title: "OS by Hierarchical Clusters"
    style: publication               # style, legend, xlim: default as post_analysis.survival
    out_dir: data/analysis/clusters
```

Outputs in `data/analysis/clusters/<portal>/<type>/<study_id>/`: `clusters.tsv` (patient, split,
modeled class, cluster, risk group, survival time and status), `cluster_vs_class.tsv` (risk group by
modeled class), `km_clusters.png` (and `.pdf` with `style: publication`) and `km_clusters_stats.tsv`.
The same steps on any latent matrix are available as
`post_analysis.hierarchical_clustering_analysis(latent, clinical_df, ...)`.

### Feature importance (`post_analysis.feature_selection`)

`post_analysis` zeroes one omics feature at a time (training and test patients), rebuilds that
view's patient-similarity graph and predicts the test patients again with the trained model:

```yaml
post_analysis:
  feature_selection:
    enabled: true
    edges_per_node: 5
    score: prob          # prob (default): mean drop of the predicted probability of the true class
                         # f1: drop in macro F1 x number of features in the view, as in MOGONET
    evaluate_on: test    # test (default): the graph_ai_model model on its held-out test split
                         # cv: MOGONET retrained on each benchmark fold, every patient scored once
    out_dir: data/analysis/feature_selection
```

Both scores are written; `score` sets the ranking. With `f1`, a feature scores 0 unless a test
prediction changes class, so on a small test split most features tie at 0. `prob` gives a value for
almost every feature (positive: the model is less sure of the right class without it).
`evaluate_on: cv` uses the `data_process` features of all modeled patients and the folds and seed
of `benchmark` (n_splits models are trained), and adds the SD of the fold means and the number of
folds in which the score is positive. Outputs: `data/analysis/feature_selection/<portal>/<type>/<study_id>/<mod>_selection.csv`
(test) or `<mod>_selection_cv.csv` (cv).

## Docker Compose

Docker Compose provides the most reproducible way to build and run GAIPO.

### Build the image

```bash
docker compose build
```

Recent Docker Compose versions can optionally delegate builds to Bake:

```bash
export COMPOSE_BAKE=true
docker compose build
```

### Run the complete pipeline

```bash
docker compose run --rm app python -m src.main --all
```

### Run selected stages

```bash
docker compose run --rm app \
  python -m src.main --call data_fetch,data_extract
```

### Run through graph construction

```bash
docker compose run --rm app \
  python -m src.main --until graph_construct
```

The Compose configuration should mount persistent data, output, and model directories so that artifacts remain available after the temporary `app` container exits.

## Outputs

Output paths depend on the project configuration, but a complete run typically produces:

- Subject and sample ID lists per cancer type and the ID map (`data/fetch/ccdi_api_request/`, `data/gdm/indexes/`).
- Clinical tables and omics matrices per study (`data/fetch/cbioportal_api_request/`).
- Data model tables, the source manifest and the concept annotations (`data/gdm/`).
- Selected feature matrices, labels and the train/test split (`data/gdm/filtered/`).
- Patient-similarity graphs (`data/gdm/graphs/`).
- Trained model weights, `meta.json` and `metrics.json` (`data/models/`).
- Cross-validation results of the `benchmark` step (`data/analysis/benchmark/`), and figures of the evaluation metrics with `scripts/plot_metrics.py` (`data/analysis/metrics_figures/`).
- Feature-importance tables, cluster assignments, Kaplan–Meier plots and log-rank results (`data/analysis/`).

Large datasets, credentials, model checkpoints, and generated results should not be committed to Git unless intentionally managed through an appropriate large-file or artifact-storage system.

## Reproducibility and Leakage Prevention

What each step fits, and on which patients:

- **`data_process`**: the feature filters, the FDR pre-selection, the top-k selection and the min-max scaling are fitted per modality on all labeled patients of the cohort, before the train/test split. The test-split metrics of `graph_ai_model` can therefore be optimistic.
- **`graph_construct`**: the cosine-distance cutoff is read from the training patients only, and test patients are connected only to training patients, with the same cutoff. As in MOGONET, the test patients are nodes of the train–test graph when they are predicted (their features are used, not their labels).
- **`benchmark`**: with `feature_selection: in_fold` (default), the feature selection and the min-max scaling are refitted on each training fold, so a test fold is not used before prediction. Use these cross-validation results to report model performance.
- **`post_analysis`**: hierarchical clustering uses the latent features of the patients selected by `clustering.subset` (default: the test split), without their labels. With two clusters, the cluster with the lower median survival time is named "High-risk".

Record the configuration, software versions, random seeds, cohort manifest, and source-data release used for each experiment.

Three seeds in `config/pipeline_config.yaml` control the random parts of a run:

| Setting | Controls | Steps to rerun after a change |
|---|---|---|
| `processor.labels.<type>.seed` | the train/test split (feature selection uses all patients and does not change) | `data_process`, `graph_construct`, `graph_ai_model`, `post_analysis` |
| `model_mogonet.seed` | weight initialization and dropout of the model trained by `graph_ai_model` (default 1234; saved in `metrics.json`) | `graph_ai_model`, `post_analysis` |
| `benchmark.seed` | the cross-validation folds and the initialization of MOGONET and Random Forest in the benchmark | `benchmark` (and `post_analysis` when `feature_selection.evaluate_on` is `cv`) |

`model_mogonet.device` is `cpu`, `cuda` (or `gpu`, an NVIDIA GPU) or `mps` (Apple GPU), in any case.
A GPU that is not available, or that cannot run the sparse graph operations of the model, falls
back to `cpu` with a message; the device used is saved in `metrics.json`. Results can differ
slightly between devices, so keep one device for the runs you compare. The model settings
(`gcn_hidden`, `epochs`, `lr`, `edges_per_node`) are shared by `graph_ai_model` and `benchmark`:
compare settings on the cross-validation benchmark, not on the held-out test split, and rerun
`graph_ai_model`, `post_analysis` and `benchmark` after a change.

## Troubleshooting

- **A downstream stage cannot find its inputs:** run the required upstream stages or verify the configured artifact paths.
- **The `src` module cannot be imported:** run the command from the repository root and confirm that the environment is activated.
- **A container cannot read or write data:** check the host-directory mounts and permissions in `docker-compose.yml`.
- **Data extraction fails:** verify network access, source endpoints, credentials, and cohort availability.
- **Results differ across runs:** fix random seeds and confirm that the same cohort manifest, configuration, split, and dependency versions were used.
- **Test-split metrics are higher than the cross-validation benchmark:** the features of the trained model are pre-selected and scaled on all labeled patients before the split (see [Reproducibility and Leakage Prevention](#reproducibility-and-leakage-prevention)); report the `benchmark` results.

## Contributing

Issues and pull requests are welcome. For substantial changes, open an issue first to describe the proposed feature, affected pipeline stages, and validation plan. New contributions should preserve modular execution, configuration-driven behavior, and reproducible outputs.

## Citation

If you use GAIPO in a publication, please cite the associated manuscript and software release. Formal citation information will be added when available.

Based on GAIPO, we developed an end-to-end multimodal framework, PCGS (i.e., biomarker and risk group identification for Pediatric Cancers via GNNs with Shapley-value-based explainability) for pediatric cancer by incorporating omics-specific representation learning via GNN models with cross-attention fusion and multi-head task losses in model training for downstream tasks such as classification, clustering, and survival analysis. We applied Shapley value-based feature attribution to identify key biomarkers for patient stratification, with sensitivity to baseline background selection. Please cite:

Shi, Zanyu, Aishwarya Budhkar, Waqas Amin, Karen E. Pollok, Jing Su, and Kun Huang. "PCGS: biomarker and risk group identification for Pediatric Cancers via explainable Graph neural networks with Shapley values." medRxiv (2026): 2026-08.


## License

See the repository's `LICENSE` file for licensing terms.

## Contact

For questions, bug reports, or feature requests, please open a GitHub issue.
