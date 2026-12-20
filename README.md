# Predictive Therapeutic Target & QSAR Explorer

A Streamlit web application for predicting the biological activity of small molecules against four therapeutic targets using QSAR (Quantitative Structure-Activity Relationship) models built with RDKit, scikit-learn, and XGBoost.

## Features

- Molecule lookup by common name (via the PubChem PUG REST API) or direct SMILES input
- 2D chemical structure rendering using RDKit
- Single-target activity prediction with class probability output
- Multi-target screening table comparing predictions across selected targets
- Drug-likeness evaluation against Lipinski's Rule of 5 and Veber's rules (with reference thresholds and compliance status)
- Batch screening from CSV files with downloadable prediction results

### Supported Targets

| Target   | ChEMBL ID  | Therapeutic Area            | Model             | Compounds | Test ROC-AUC |
| -------- | ---------- | --------------------------- | ----------------- | --------- | ------------ |
| Thrombin | CHEMBL204  | Cardiovascular / Thrombosis | Random Forest     | 971       | 0.9347       |
| BACE-1   | CHEMBL4822 | Alzheimer's Disease         | Gradient Boosting | 981       | 0.8718       |
| CDK2     | CHEMBL301  | Oncology (Cell Cycle)       | Random Forest     | 799       | 0.9557       |
| EGFR     | CHEMBL203  | Oncology (Growth Factor)    | Random Forest     | 1093      | 0.9084       |

### Drug-Likeness Rules

The application evaluates each compound against Lipinski's Rule of 5 and Veber's rules using RDKit descriptors:

| Rule     | Property               | Threshold |
| -------- | ---------------------- | --------- |
| Lipinski | Molecular Weight (Da)  | <= 500    |
| Lipinski | LogP                   | <= 5      |
| Lipinski | H-Bond Donors          | <= 5      |
| Lipinski | H-Bond Acceptors       | <= 10     |
| Veber    | Rotatable Bonds        | <= 10     |
| Veber    | TPSA (A^2)             | <= 140    |

## Interface

![QSAR Therapeutic Target Explorer interface](assets/app_overview.jpg)

## How It Works

1. Enter a molecule name or SMILES string in the application.
2. When a name is provided, the app queries PubChem to resolve its canonical SMILES.
3. RDKit converts the SMILES string into a 2048-bit Morgan fingerprint (radius 2).
4. Pre-trained classifiers predict whether the compound is active or inactive for each selected target and return the corresponding probability.

## Project Structure

```
predictive-qsar-explorer/
├── .github/workflows/ci.yml  # GitHub Actions pytest workflow
├── app.py                    # Streamlit application
├── qsar_core.py              # Cheminformatics, drug-likeness, and inference helpers
├── requirements.txt          # Python dependencies
├── LICENSE                   # MIT License
├── assets/                   # Interface screenshots
├── models/
│   ├── metrics.json          # Test-set ROC-AUC and dataset sizes
│   ├── model_thrombin.pkl    # Thrombin classifier
│   ├── model_bace1.pkl       # BACE-1 classifier
│   ├── model_cdk2.pkl        # CDK2 classifier
│   └── model_egfr.pkl        # EGFR classifier
├── notebooks/
│   └── qsar_training.ipynb   # Data retrieval, preprocessing, and model training
└── tests/
    └── test_qsar_core.py     # Unit tests for core helpers and model loading
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/PedroA35/predictive-qsar-explorer.git
cd predictive-qsar-explorer
```

### 2. Create and activate an environment

Using Conda:

```bash
conda create -n qsar python=3.11 -y
conda activate qsar
```

Or using `venv`:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The interface opens at `http://localhost:8501`. Pre-trained `.pkl` files must be present in the `models/` directory.

### 5. Run unit tests (optional)

```bash
pip install pytest
pytest
```

## Retraining the Models

The models can be retrained from scratch using `notebooks/qsar_training.ipynb`:

1. Open the notebook in Jupyter.
2. Run all cells (`Run All`). The pipeline iterates over all four targets (`thrombin`, `bace1`, `cdk2`, and `egfr`), saves the best-performing model for each target to `models/`, and records test-set ROC-AUC and dataset sizes in `models/metrics.json`.

Raw ChEMBL datasets and training fingerprints are fetched on demand by the notebook and are not committed to the repository to keep it lightweight.

## Methodology

### Dataset

- Bioactivity records (IC50) are retrieved from ChEMBL.
- Duplicate structures are aggregated by taking the median IC50 per molecule.
- Compounds are labelled **Active** (IC50 < 10 uM) or **Inactive** (IC50 >= 10 uM).

### Molecular Representation

- 2048-bit Morgan fingerprints with radius 2, generated via RDKit.

### Model Selection

Three classifiers are trained and compared for each target:

- Gradient Boosting Classifier (baseline)
- Random Forest with `class_weight="balanced"` and `RandomizedSearchCV`
- XGBoost with `scale_pos_weight` and `RandomizedSearchCV`

The model with the highest test-set ROC-AUC is saved for inference. Evaluation uses an 80/20 stratified random split; scaffold splitting is a natural extension to evaluate generalization across distinct chemical series.

## Interpreting Predictions

| Output    | Meaning                                                         |
| --------- | --------------------------------------------------------------- |
| Active    | Predicted IC50 < 10 uM                                          |
| Inactive  | Predicted IC50 >= 10 uM                                         |
| P(active) | Predicted probability that the compound belongs to Active class |

All outputs are computational predictions intended for preliminary screening and require experimental validation.

## Dependencies

- [Streamlit](https://streamlit.io/) (web interface)
- [RDKit](https://www.rdkit.org/) (cheminformatics and fingerprint generation)
- [scikit-learn](https://scikit-learn.org/) (Random Forest and Gradient Boosting)
- [XGBoost](https://xgboost.readthedocs.io/) (gradient boosted trees)
- [chembl-webresource-client](https://github.com/chembl/chembl_webresource_client) (ChEMBL data retrieval)
- [PubChem PUG REST API](https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest) (compound name resolution)

## Author

Pedro Afonso (Bioinformatics project, FCUP)
