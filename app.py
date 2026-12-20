"""Streamlit interface for QSAR bioactivity prediction and drug-likeness screening."""

import pandas as pd
import streamlit as st

from qsar_core import (
    FP_NBITS,
    FP_RADIUS,
    TARGETS,
    evaluate_drug_likeness,
    get_synonyms,
    load_metrics,
    load_model_from_disk,
    name_to_smiles,
    predict_activity,
    smiles_to_image,
)


@st.cache_resource
def load_model(model_file: str):
    """Cached wrapper around model loading."""
    return load_model_from_disk(model_file)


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


def render_drug_likeness_table(smiles: str):
    """Display Lipinski's Rule of 5 and Veber's rules compliance table."""
    st.subheader("Drug-Likeness (Lipinski & Veber)")
    df, summary, error = evaluate_drug_likeness(smiles)
    if error:
        st.warning(error)
        return

    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption(
        f"Lipinski: {summary['lipinski_passed']}/{summary['lipinski_total']} compliant  |  "
        f"Veber: {summary['veber_passed']}/{summary['veber_total']} compliant"
    )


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


def render_single_molecule_tab(mode: str, selected_targets: list, run_disabled: bool):
    """Render the single-molecule lookup, structure, prediction, and drug-likeness tab."""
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
        render_drug_likeness_table(smiles)


def render_batch_tab(selected_targets: list, run_disabled: bool):
    """Render CSV batch screening against the selected target(s)."""
    uploaded_file = st.file_uploader("Upload a CSV file containing SMILES", type=["csv"])
    if uploaded_file is None:
        return

    try:
        input_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    if input_df.empty:
        st.warning("The uploaded CSV file is empty.")
        return

    default_col = next(
        (c for c in input_df.columns if c.strip().lower() == "smiles"),
        input_df.columns[0],
    )
    smiles_col = st.selectbox(
        "Column containing SMILES",
        options=list(input_df.columns),
        index=list(input_df.columns).index(default_col),
    )

    if not st.button("Run batch screening", type="primary", disabled=run_disabled):
        return

    loaded_models = {}
    for target_name in selected_targets:
        model, err = load_model(TARGETS[target_name]["model_file"])
        if err:
            st.warning(f"{target_name}: {err}")
        else:
            loaded_models[target_name] = model

    if not loaded_models:
        st.error("No models could be loaded.")
        return

    results = []
    with st.spinner(f"Screening {len(input_df)} molecules..."):
        for _, row in input_df.iterrows():
            smiles = str(row[smiles_col]).strip()
            record = {"SMILES": smiles}

            _, dl_summary, dl_err = evaluate_drug_likeness(smiles)
            if dl_err:
                record["Lipinski"] = "Invalid SMILES"
                record["Veber"] = "Invalid SMILES"
            else:
                record["Lipinski"] = f"{dl_summary['lipinski_passed']}/4"
                record["Veber"] = f"{dl_summary['veber_passed']}/2"

            for target_name, model in loaded_models.items():
                short_name = target_name.split("(")[0].strip()
                label, proba, err = predict_activity(smiles, model)
                if err:
                    record[f"{short_name} Class"] = "Invalid"
                    record[f"{short_name} P(active) %"] = None
                else:
                    record[f"{short_name} Class"] = "Active" if label == 1 else "Inactive"
                    record[f"{short_name} P(active) %"] = round(float(proba[1]) * 100, 1)

            results.append(record)

    out_df = pd.DataFrame(results)
    st.dataframe(out_df, use_container_width=True, hide_index=True)

    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download results (CSV)",
        data=csv_bytes,
        file_name="qsar_batch_predictions.csv",
        mime="text/csv",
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
            metrics = load_metrics()
            target_key = cfg["model_file"].replace("model_", "").replace(".pkl", "")
            if target_key in metrics:
                m = metrics[target_key]
                st.caption(f"Test ROC-AUC: {m['roc_auc']:.3f} ({m['n_samples']} compounds)")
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
        "Predict small-molecule bioactivity against therapeutic targets and evaluate Lipinski and Veber drug-likeness rules."
    )

    run_disabled = mode == "Multi-target comparison" and len(selected_targets) < 2

    tab_single, tab_batch = st.tabs(["Single molecule", "Batch screening (CSV)"])
    with tab_single:
        render_single_molecule_tab(mode, selected_targets, run_disabled)
    with tab_batch:
        render_batch_tab(selected_targets, run_disabled)


if __name__ == "__main__":
    main()
