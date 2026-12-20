"""Unit tests for core QSAR and drug-likeness helpers."""

from qsar_core import (
    FP_NBITS,
    TARGETS,
    evaluate_drug_likeness,
    load_model_from_disk,
    predict_activity,
    smiles_to_fingerprint,
)

ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"


def test_smiles_to_fingerprint_valid():
    fp = smiles_to_fingerprint(ASPIRIN_SMILES)
    assert fp is not None
    assert fp.shape == (1, FP_NBITS)


def test_smiles_to_fingerprint_invalid():
    assert smiles_to_fingerprint("not_a_smiles") is None
    assert smiles_to_fingerprint("") is None


def test_evaluate_drug_likeness_aspirin():
    df, summary, err = evaluate_drug_likeness(ASPIRIN_SMILES)
    assert err is None
    assert list(df.columns) == ["Rule", "Property", "Value", "Reference", "Status"]
    assert len(df) == 6
    assert summary["lipinski_passed"] == 4
    assert summary["veber_passed"] == 2
    assert all(df["Status"] == "Compliant")


def test_evaluate_drug_likeness_exceeds_limits():
    # Large, highly polar, flexible chain that violates MW, TPSA, and rotatable bonds
    large_smiles = "CCCCCCCCCCCCCCCCCCCC(=O)NCCOCCOCCOCCOCCOCCOCCOCCOCCOCCO"
    df, summary, err = evaluate_drug_likeness(large_smiles)
    assert err is None
    assert summary["lipinski_passed"] < 4
    assert summary["veber_passed"] < 2
    assert "Exceeds limit" in df["Status"].values


def test_evaluate_drug_likeness_invalid():
    df, summary, err = evaluate_drug_likeness("invalid_smiles")
    assert df is None
    assert summary is None
    assert err is not None


def test_models_load_and_predict():
    for target_name, cfg in TARGETS.items():
        model, err = load_model_from_disk(cfg["model_file"])
        assert err is None, f"Failed to load {target_name}: {err}"
        label, proba, pred_err = predict_activity(ASPIRIN_SMILES, model)
        assert pred_err is None
        assert label in (0, 1)
        assert len(proba) == 2
        assert abs(sum(proba) - 1.0) < 1e-6


def test_missing_model_returns_error():
    model, err = load_model_from_disk("does_not_exist.pkl")
    assert model is None
    assert err is not None
