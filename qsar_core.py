"""Core cheminformatics, drug-likeness, PubChem, and QSAR inference utilities."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import requests
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw, Lipinski, rdFingerprintGenerator

FP_RADIUS = 2
FP_NBITS = 2048
MODELS_DIR = Path(__file__).resolve().parent / "models"

TARGETS = {
    "Thrombin (CHEMBL204)": {
        "model_file": "model_thrombin.pkl",
        "model_type": "Random Forest",
        "description": "Serine protease involved in blood coagulation.",
        "disease": "Cardiovascular / Thrombosis",
    },
    "BACE-1 (CHEMBL4822)": {
        "model_file": "model_bace1.pkl",
        "model_type": "Gradient Boosting",
        "description": "Beta-secretase 1, protease involved in amyloid-beta production.",
        "disease": "Alzheimer's Disease",
    },
    "CDK2 (CHEMBL301)": {
        "model_file": "model_cdk2.pkl",
        "model_type": "Random Forest",
        "description": "Cyclin-dependent kinase 2, involved in cell cycle regulation.",
        "disease": "Oncology (Cell Cycle)",
    },
    "EGFR (CHEMBL203)": {
        "model_file": "model_egfr.pkl",
        "model_type": "Random Forest",
        "description": "Epidermal growth factor receptor, tyrosine kinase target.",
        "disease": "Oncology (Growth Factor)",
    },
}

_morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_NBITS)


def load_model_from_disk(model_file: str):
    """Load a serialized classifier from the models directory."""
    path = MODELS_DIR / model_file
    if not path.exists():
        return None, f"Model file not found: {path.name}"
    try:
        return joblib.load(path), None
    except Exception as exc:
        return None, f"Failed to load {path.name}: {exc}"


def load_metrics():
    """Load optional evaluation metrics from models/metrics.json if present."""
    path = MODELS_DIR / "metrics.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def smiles_to_fingerprint(smiles: str):
    """Convert a SMILES string into a (1, 2048) Morgan fingerprint array."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return np.array(_morgan_gen.GetFingerprint(mol)).reshape(1, -1)


def predict_activity(smiles: str, model):
    """Predict binary activity (0/1) and class probabilities for a SMILES string."""
    fp = smiles_to_fingerprint(smiles)
    if fp is None:
        return None, None, "Invalid SMILES string: could not generate fingerprint."
    proba = model.predict_proba(fp)[0]
    label = int(model.predict(fp)[0])
    return label, proba, None


def evaluate_drug_likeness(smiles: str):
    """Compute Lipinski's Rule of 5 and Veber's rules descriptors for a SMILES string.

    Returns (df, summary, error) where df has columns:
    Rule, Property, Value, Reference, Status.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None, None, "Empty SMILES string."
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None, None, "Invalid SMILES string."

    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    rot_bonds = Lipinski.NumRotatableBonds(mol)
    tpsa = Descriptors.TPSA(mol)

    checks = [
        ("Lipinski", "Molecular Weight (Da)", round(mw, 2), "<= 500", mw <= 500),
        ("Lipinski", "LogP", round(logp, 2), "<= 5", logp <= 5),
        ("Lipinski", "H-Bond Donors", int(hbd), "<= 5", hbd <= 5),
        ("Lipinski", "H-Bond Acceptors", int(hba), "<= 10", hba <= 10),
        ("Veber", "Rotatable Bonds", int(rot_bonds), "<= 10", rot_bonds <= 10),
        ("Veber", "TPSA (A^2)", round(tpsa, 2), "<= 140", tpsa <= 140),
    ]

    rows = [
        {
            "Rule": rule,
            "Property": prop,
            "Value": str(val),
            "Reference": ref,
            "Status": "Compliant" if passed else "Exceeds limit",
        }
        for rule, prop, val, ref, passed in checks
    ]
    df = pd.DataFrame(rows)

    lipinski_passed = sum(1 for c in checks if c[0] == "Lipinski" and c[4])
    veber_passed = sum(1 for c in checks if c[0] == "Veber" and c[4])
    summary = {
        "lipinski_passed": lipinski_passed,
        "lipinski_total": 4,
        "veber_passed": veber_passed,
        "veber_total": 2,
    }
    return df, summary, None


def name_to_smiles(name: str):
    """Resolve a compound name to canonical SMILES using the PubChem PUG REST API."""
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{requests.utils.quote(name.strip())}/property/CanonicalSMILES/JSON"
    )
    try:
        response = requests.get(url, timeout=8, headers={"User-Agent": "QSAR-Explorer/1.0"})
        if response.status_code == 200:
            props = response.json()["PropertyTable"]["Properties"][0]
            smiles = (
                props.get("CanonicalSMILES")
                or props.get("IsomericSMILES")
                or props.get("ConnectivitySMILES")
            )
            if smiles:
                return smiles, None
            return None, f"No SMILES found for '{name}'."
        return None, f"'{name}' not found in PubChem (HTTP {response.status_code})."
    except requests.exceptions.ConnectionError:
        return None, "Connection error while querying PubChem."
    except requests.exceptions.Timeout:
        return None, "PubChem request timed out. Please try again."
    except Exception as exc:
        return None, f"Unexpected error: {exc}"


def get_synonyms(name: str):
    """Fetch up to 8 short ASCII synonyms for a compound name from PubChem."""
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{requests.utils.quote(name.strip())}/synonyms/JSON"
    )
    try:
        response = requests.get(url, timeout=8, headers={"User-Agent": "QSAR-Explorer/1.0"})
        if response.status_code != 200:
            return []
        all_synonyms = response.json()["InformationList"]["Information"][0]["Synonym"]
        return [
            syn for syn in all_synonyms
            if len(syn) <= 40
            and not syn[0].isdigit()
            and "-" not in syn[:4]
            and syn.isascii()
            and syn.lower() != name.strip().lower()
        ][:8]
    except Exception:
        return []


def smiles_to_image(smiles: str):
    """Render a 2D molecular structure image from a SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Draw.MolToImage(mol, size=(420, 300))
