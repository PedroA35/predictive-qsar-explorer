"""Streamlit interface for QSAR bioactivity prediction against therapeutic targets."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw, rdFingerprintGenerator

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

morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_NBITS)


@st.cache_resource
def load_model(model_file: str):
    """Load a serialized scikit-learn/XGBoost model from the models directory."""
    path = MODELS_DIR / model_file
    if not path.exists():
        return None, f"Model file not found: {path.name}"
    try:
        return joblib.load(path), None
    except Exception as exc:
        return None, f"Failed to load {path.name}: {exc}"


def smiles_to_fingerprint(smiles: str):
    """Convert a SMILES string into a 2D numpy array of Morgan fingerprint bits."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return np.array(morgan_gen.GetFingerprint(mol)).reshape(1, -1)


def predict_activity(smiles: str, model):
    """Predict binary activity label and class probabilities for a SMILES string."""
    fp = smiles_to_fingerprint(smiles)
    if fp is None:
        return None, None, "Invalid SMILES string: could not generate fingerprint."
    proba = model.predict_proba(fp)[0]
    label = int(model.predict(fp)[0])
    return label, proba, None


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


def render_molecule_panel(smiles: str, label: str, synonyms: list):
    """Display SMILES, optional synonyms, and the 2D molecular structure."""
    st.subheader("Molecular Structure")
    st.code(smiles, language=None)
    if synonyms:
        st.caption("Synonyms: " + ", ".join(synonyms))

    img = smiles_to_image(smiles)
    if img is None:
        st.error("Invalid SMILES string: could not render 2D structure.")
        return False

    st.image(img, caption=label, use_container_width=True)
    with st.expander("Structure legend"):
        st.markdown(
            "- **Atom colors**: Carbon (black/unlabeled), Nitrogen (blue), Oxygen (red), "
            "Sulfur (yellow), Fluorine/Chlorine (green), Hydrogen (omitted where implicit)\n"
            "- **Bonds**: single, double, or triple lines indicate bond order\n"
            "- **Rings**: hexagons represent 6-membered rings; inner circles denote aromaticity"
        )
    return True


def render_single_prediction(smiles: str, target_name: str):
    """Run and display QSAR prediction for a single therapeutic target."""
    cfg = TARGETS[target_name]
    model, model_error = load_model(cfg["model_file"])
    if model_error:
        st.warning(model_error)
        return

    with st.spinner("Running prediction..."):
        label, proba, error = predict_activity(smiles, model)

    if error:
        st.error(error)
        return

    prob_active = float(proba[1])
    status_text = "Active" if label == 1 else "Inactive"

    st.subheader(f"Prediction: {target_name}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Class", status_text)
    m2.metric("P(active)", f"{prob_active * 100:.1f}%")
    m3.metric("Model", cfg["model_type"])

    st.progress(prob_active, text=f"Active probability: {prob_active * 100:.1f}%")

    with st.expander("Interpretation notes"):
        st.markdown(
            f"- **Active** indicates a predicted IC50 < 10 uM against **{target_name}**.\n"
            "- **Inactive** indicates a predicted IC50 >= 10 uM.\n"
            "- Predictions above 80% reflect higher model confidence.\n"
            "- Results are computational estimates and require experimental validation."
        )


def render_multi_prediction(smiles: str, selected_targets: list):
    """Run and display a comparison table across multiple targets."""
    st.subheader("Multi-Target Screening")

    rows = []
    errors = []

    with st.spinner("Running predictions across selected targets..."):
        for target_name in selected_targets:
            cfg = TARGETS[target_name]
            model, model_error = load_model(cfg["model_file"])
            if model_error:
                errors.append(f"{target_name}: {model_error}")
                continue
            label, proba, err = predict_activity(smiles, model)
            if err:
                errors.append(f"{target_name}: {err}")
                continue

            prob_active = float(proba[1])
            rows.append({
                "Target": target_name,
                "Therapeutic Area": cfg["disease"],
                "Model": cfg["model_type"],
                "Prediction": "Active" if label == 1 else "Inactive",
                "P(active)": round(prob_active * 100, 1),
            })

    for err in errors:
        st.warning(err)

    if not rows:
        st.error("No predictions could be completed. Check that model files are available.")
        return

    df = pd.DataFrame(rows).sort_values("P(active)", ascending=False).reset_index(drop=True)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "P(active)": st.column_config.ProgressColumn(
                "P(active)",
                min_value=0.0,
                max_value=100.0,
                format="%.1f%%",
            )
        },
    )

    active_rows = df[df["Prediction"] == "Active"]
    if not active_rows.empty:
        top = active_rows.iloc[0]
        st.success(
            f"Highest predicted activity: {top['Target']} ({top['P(active)']:.1f}%)"
        )
        if len(active_rows) > 1:
            others = ", ".join(active_rows["Target"].iloc[1:].tolist())
            st.info(f"Also predicted active against: {others}")
    else:
        st.info("Predicted inactive against all selected targets (IC50 >= 10 uM).")

    with st.expander("Table notes"):
        st.markdown(
            "- Rows are sorted by predicted probability of activity (`P(active)`).\n"
            "- **Active** corresponds to a predicted IC50 < 10 uM.\n"
            "- Multi-target activity can suggest either polypharmacology or off-target binding.\n"
            "- Use these values for candidate prioritization alongside experimental assays."
        )


def main():
    st.set_page_config(page_title="QSAR Explorer", layout="wide")

    with st.sidebar:
        st.header("Configuration")
        mode = st.radio(
            "Prediction mode",
            options=["Single target", "Multi-target comparison"],
        )

        if mode == "Single target":
            selected_target = st.selectbox(
                "Therapeutic target",
                options=list(TARGETS.keys()),
            )
            cfg = TARGETS[selected_target]
            st.caption(f"{cfg['description']} ({cfg['disease']}, {cfg['model_type']})")
            selected_targets = [selected_target]
        else:
            all_targets = list(TARGETS.keys())
            selected_targets = st.multiselect(
                "Targets to compare",
                options=all_targets,
                default=all_targets,
            )
            if len(selected_targets) < 2:
                st.warning("Select at least 2 targets to compare.")

        st.markdown("---")
        st.caption(
            "Activity threshold: IC50 < 10 uM\n\n"
            f"Descriptor: Morgan fingerprint (radius {FP_RADIUS}, {FP_NBITS} bits)"
        )

    st.title("QSAR Therapeutic Target Explorer")
    st.write(
        "Predict small-molecule bioactivity against therapeutic targets from a compound name or SMILES string."
    )

    input_col, type_col = st.columns([3, 1])
    with type_col:
        input_mode = st.radio("Input format", options=["Molecule name", "SMILES"], horizontal=False)

    with input_col:
        if input_mode == "Molecule name":
            query = st.text_input(
                "Molecule name",
                placeholder="e.g. aspirin, imatinib, warfarin, donepezil",
            )
        else:
            query = st.text_input(
                "SMILES string",
                placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O",
            )

    run_disabled = mode == "Multi-target comparison" and len(selected_targets) < 2
    submitted = st.button("Run prediction", type="primary", disabled=run_disabled)

    if not submitted:
        return

    cleaned_query = query.strip()
    if not cleaned_query:
        st.warning("Enter a molecule name or SMILES string first.")
        return

    synonyms = []
    display_label = cleaned_query

    if input_mode == "Molecule name":
        with st.spinner("Querying PubChem..."):
            smiles, error = name_to_smiles(cleaned_query)
        if error:
            st.error(error)
            return
        synonyms = get_synonyms(cleaned_query)
    else:
        smiles = cleaned_query
        display_label = "Input structure"

    mol_col, pred_col = st.columns([1, 1.4], gap="large")

    with mol_col:
        valid = render_molecule_panel(smiles, display_label, synonyms)

    if not valid:
        return

    with pred_col:
        if mode == "Single target":
            render_single_prediction(smiles, selected_targets[0])
        else:
            render_multi_prediction(smiles, selected_targets)


if __name__ == "__main__":
    main()
