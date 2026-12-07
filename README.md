# Reproducing OmniMatch

**An empirical investigation of graph-based joinability discovery in data products**

CSI 5137 · Advanced Topics in Data Management · University of Ottawa · Group 7 · Fall 2026

[Original paper (PVLDB 2025)](https://doi.org/10.14778/3749646.3749715) · [Upstream implementation](https://github.com/amazon-science/omnimatch) · [Official dataset](https://doi.org/10.5281/zenodo.15705578) · [Experiments](#experimental-workflow) · [Results](#results) · [Reproducibility](#reproduce-the-experiments)

## Overview

OmniMatch discovers joinable columns within data products by combining five similarity relations in a relational graph convolutional network (RGCN). This repository is an independent academic reproduction of the work by Koutras et al., not the authors' official implementation.

Our primary objective is the reproduction of **Figure 8(b)** (Culture Recreation) and the associated comparison in Table 3. We also reproduce Figure 8(a) on City Government, investigate stability across seeds, examine cross-product transfer, extend the original single-relation study with leave-one-out ablations, and investigate discrepancies in the released MLP baseline.

| Benchmarks | Final model evaluations | Core random seeds | Execution |
| :---: | :---: | :---: | :---: |
| 2 | 32 | 3 | CPU / Google Colab |

**Main finding:** OmniMatch achieved the highest AP and Best F1 in every evaluated core run. Its mean Average Precision was within 0.54 percentage points of the published results on both benchmarks. The baseline MLP discrepancies, however, prevent a claim of complete numerical reproduction.

## Results

### RQ1 — Reproduction of published effectiveness

<table>
<tr><th>Culture Recreation — Figure 8(b)</th><th>City Government — Figure 8(a)</th></tr>
<tr><td><img src="published_results/figures/Figure_8b_reproduction.png" alt="Culture Recreation precision recall curves"></td><td><img src="published_results/figures/Figure_8a_reproduction.png" alt="City Government precision recall curves"></td></tr>
</table>

*Precision–recall curves from the final clean rerun, seed 42. The MLP is our paper-aligned five-feature reconstruction, not the released MLP.*

OmniMatch retains high precision over much of the recall range; Random Forest remains competitive in portions of the high-recall region. The curves and aggregate metrics support the original comparative finding without implying dominance at every threshold.

### RQ2 — Stability across random seeds

| Benchmark | Model | Published AP | Reproduced AP (mean ± SD) | Reproduced Best F1 (mean ± SD) |
|---|---|---:|---:|---:|
| Culture Recreation | **OmniMatch** | 0.921 | **0.9224 ± 0.0011** | **0.8925 ± 0.0055** |
| Culture Recreation | Random Forest | 0.835 | 0.8373 ± 0.0177 | 0.8567 ± 0.0072 |
| Culture Recreation | Paper-aligned MLP | 0.618 | 0.7657 ± 0.0214 | 0.7461 ± 0.0379 |
| City Government | **OmniMatch** | 0.920 | **0.9147 ± 0.0119** | **0.8929 ± 0.0087** |
| City Government | Random Forest | 0.805 | 0.7923 ± 0.0280 | 0.8300 ± 0.0032 |
| City Government | Paper-aligned MLP | 0.788 | 0.7038 ± 0.0376 | 0.7462 ± 0.0342 |

![Average Precision across seeds](published_results/figures/Core_robustness_average_precision.png)

OmniMatch has the lowest observed AP variability on both products. The MLP discrepancy persists across the three seeds. Random Forest has lower F1 variability than OmniMatch on City Government, showing that stability depends on the metric. These are descriptive results with fixed training samples, not statistical significance claims.

[All core runs](published_results/tables/core_all_runs.csv) · [Aggregate results](published_results/tables/core_robustness_summary.csv) · [Published comparison](published_results/tables/published_vs_reproduced.csv) · [Best F1 figure](published_results/figures/Core_robustness_best_f1.png)

### RQ3 — Cross-product generalization

![Cross-product generalization](published_results/figures/Figure_9_OmniMatch_transfer.png)

At seed 42, training on Culture Recreation and testing on City Government reduces AP by 1.45 percentage points. The reverse transfer improves AP by 0.32 percentage points while reducing Best F1 by 1.24 percentage points. No target-domain fine-tuning is performed. This is a partial reproduction of Figure 9 (OmniMatch only); the two transfer runs do not establish robustness across arbitrary domains.

[Transfer results](published_results/tables/transfer_comparison.csv)

### RQ4 — Leave-one-relation-out ablation

![Leave-one-out ablation](published_results/figures/Leave_One_Out_Ablation.png)

Removing embedding edges improves AP and Best F1 on both benchmarks at seed 42. Distribution similarity and lexical similarity exhibit dataset-dependent effects. The figure reports performance **decrease** (full minus ablated), so negative bars indicate improvement. This is an independent extension, not a reproduction of Figure 10, which retains one relation rather than removes one. These observations are exploratory and are not a recommendation to select relations using test results.

[Ablation results](published_results/tables/ablation_comparison.csv)

### RQ5 — MLP implementation fidelity

<table>
<tr><th>Average Precision</th><th>Best F1</th></tr>
<tr><td><img src="published_results/figures/MLP_Comparison_average_precision.png" alt="MLP Average Precision comparison"></td><td><img src="published_results/figures/MLP_Comparison_best_f1.png" alt="MLP Best F1 comparison"></td></tr>
</table>

The published description uses pairwise similarity evidence; the released MLP concatenates individual 987-dimensional profiles. We separately evaluate a paper-aligned MLP and a memory-efficient adaptation of the released MLP. The latter attains AP of 0.0102 on Culture Recreation and 0.0086 on City Government, close to the respective positive-class prevalences. Small-scale dense/chunk gradient agreement validates the adapter on the tested examples, but does not establish full-run equivalence. Class-dependent training normalization and different inference normalization provide a plausible explanation, not an isolated causal finding.

[MLP comparison](published_results/tables/mlp_implementation_comparison.csv) · [Adapted MLP evaluations](published_results/tables/released_mlp_results.csv)

## Experimental workflow

| Notebook | Purpose | Runs |
|---|---|---:|
| [00 — Setup](notebooks/00_Setup.ipynb) | Pin upstream code, verify dataset, install compatible environment | — |
| [01 — Data audit](notebooks/01_Data_Audit.ipynb) | Validate tables, labels, features and source imports | — |
| [02 — Core reproduction](notebooks/02_Core_Reproduction.ipynb) | Three models, two benchmarks, seed 42 | 6 |
| [03 — Robustness](notebooks/03_Robustness.ipynb) | Additional seeds 43 and 44 | 12 |
| [04 — Transfer](notebooks/04_Transfer.ipynb) | Two transfer directions | 2 |
| [05 — Ablation](notebooks/05_Ablation.ipynb) | Five relation removals × two benchmarks | 10 |
| [06 — MLP investigation](notebooks/06_MLP_Investigation.ipynb) | Adapted released MLP | 2 |
| [07 — Results and export](notebooks/07_Results_and_Export.ipynb) | Validate completeness, consolidate outputs and export archive | — |
| | **Total** | **32** |

## Repository structure

```text
.
├── notebooks/           # Eight experiment-oriented notebooks
├── scripts/             # Shared implementation and execution scripts
├── configs/             # Fixed experimental protocol
├── data/                # Instructions; official archive acquired during setup
├── development/         # Preliminary evidence (not final results)
├── published_results/
│   ├── figures/         # Final PNG and vector PDF figures
│   ├── tables/          # Final CSV summaries
│   └── metadata/        # Final run manifest, checksums and environment evidence
├── tests/               # Metric smoke test
├── run_all.py           # Full pipeline or numbered stage execution
├── requirements.txt
├── CITATION.cff
└── README.md
```

`published_results/` is a static snapshot of the final archived results. It is distinct from `artifacts/`, which is generated during a new execution. Cloning this repository therefore does not import completed-run markers or previously trained weights.

## Reproduce the experiments

### Recommended: Google Colab (CPU)

1. Download the repository source from GitHub (**Code → Download ZIP**), or use the source-only ZIP attached to the project release when available.
2. Open a fresh [Google Colab](https://colab.research.google.com/) notebook and select a CPU runtime (high RAM if available).
3. Upload and extract the source-only archive. The following cell locates the project automatically, regardless of the ZIP's top-level folder name:

```python
from pathlib import Path
from google.colab import files
import zipfile, sys, subprocess

uploaded = files.upload()
assert len(uploaded) == 1
archive_path = Path(next(iter(uploaded)))
base = Path('/content/omnimatch_source')
base.mkdir(exist_ok=True)
with zipfile.ZipFile(archive_path) as archive:
    for member in archive.infolist():
        assert (base / member.filename).resolve().is_relative_to(base.resolve())
    archive.extractall(base)
roots = list(base.glob('*/run_all.py'))
assert len(roots) == 1, roots
root = roots[0].parent
subprocess.run([sys.executable, str(root / 'run_all.py')],
               cwd=root, check=True)
```

4. Download `OmniMatch_Group7_FINAL_RESULTS.zip` from the directory containing the extracted project (in this example, `/content/omnimatch_source/`).

```python
files.download(str(root.parent / 'OmniMatch_Group7_FINAL_RESULTS.zip'))
```

The original experiment notebooks are also executable individually in numerical order when the project directory is available. For the notebooks' built-in upload helper, use the source-only release ZIP with the original `OmniMatch_Group7_Reproduction/` top-level directory. A GitHub-generated source ZIP can instead be extracted using the cell above, and the notebook's `ROOT` adjusted to the extracted project folder. Retain the runtime or export a checkpoint if moving between Colab runtimes. The full runner is recommended to avoid repeatedly reinstalling dependencies.

**Use the source-only archive for a fresh run.** The complete final results archive is an evidence bundle and contains completed-run markers; it is intended for inspection, not an independent clean rerun.

### Linux (x86-64)

From the cloned or extracted source directory:

```bash
python run_all.py
```

To execute a single stage after its prerequisites, for example transfer:

```bash
python run_all.py --stage 4
```

Setup installs the isolated Python 3.11 environment, clones the pinned upstream revision and acquires the checksum-verified original data. No Google Drive mount is required. Network access, Git, sufficient disk space and RAM are required. Runtimes and exact numerical outputs may vary across hardware and dependency versions.

### Dataset and configuration

- **Dataset:** Oto Mraz, *Data Products Matching Dataset*, v0.1, Zenodo (2025), [DOI 10.5281/zenodo.15705578](https://doi.org/10.5281/zenodo.15705578).
- **MD5:** `daca6f90a26c346d945f4bdede97bfb2`.
- **Upstream commit:** `515f8ceda59856bc516d7a053c6f32d609111f96`.
- **Environment:** Python 3.11, PyTorch 2.2.2 CPU, DGL 1.1.3, and Setuptools 80.9.0 for the legacy TorchMetrics import.
- **Core settings:** 256-dimensional embeddings, 30 epochs, top-k = 3, triplet margin = 0.5, `samples_2_20.txt`; seeds 42, 43 and 44.
- **Extensions:** seed 42; transfer without target fine-tuning, ablations preserving remaining relation edges and all node features.

[Experiment plan](configs/experiment_plan.json) · [Resolved dependencies](published_results/metadata/requirements_reproduction.txt) · [Final manifest](published_results/metadata/final_run_manifest.json)

### Scope and limitations

Our study uses released precomputed features, rather than regenerating the similarity measures. The core RGCN and RF function are retained; an RF export adapter, a separately reconstructed five-input MLP, a relation-removal adapter and a memory-efficient released MLP adapter support the investigation. Exact original figure-specific settings could not be independently established. No parameter tuning was performed to force agreement with published test metrics. AP matches the released metric implementation; Best F1 is retrospective threshold selection. Test counts and positive-label prevalence were validated, but exact pair identities across all methods were not independently aligned. Only two related data products were evaluated; extended investigations use one seed. Timings exclude original similarity-feature generation.

**Overall assessment:** substantial but partial reproduction. Successful completion of all 32 runs does not imply exact reproduction of every published result.

## Full experimental archive

The complete archived evidence includes the original dataset ZIP, configurations, logs, prediction arrays, model outputs, figures and SHA-256 manifest. See the repository's **Releases** section once the archival release is published. The source-only archive contains no previous model predictions or training state.

## Attribution, licensing and citation

This independent reproduction credits the original OmniMatch authors and dataset creator. The pinned upstream code is marked **CC BY-NC 4.0** in its `LICENSE.txt`; the original dataset is **CC BY 4.0** according to Zenodo. The upstream code is acquired during execution; adapted upstream material and its redistribution remain subject to the applicable upstream terms. No permissive license is asserted for the combined bundle. See [ATTRIBUTION.md](ATTRIBUTION.md) for source and modification notices.

**Original research:** Koutras et al. (2025). *OmniMatch: Joinability Discovery in Data Products*. Proceedings of the VLDB Endowment, 18(11), 4588–4601. [DOI: 10.14778/3749646.3749715](https://doi.org/10.14778/3749646.3749715).

Please cite the original paper and dataset, and identify this independent reproduction when using its experimental results. [Citation metadata](CITATION.cff).

Generative AI assisted paper understanding, experimental planning, debugging, code adapters, notebook restructuring, interpretation and report drafting. The reported measurements originate from actual archived model executions, not language-model estimates. This is a Group 7 course reproduction project; it is not affiliated with or endorsed by the original authors.
