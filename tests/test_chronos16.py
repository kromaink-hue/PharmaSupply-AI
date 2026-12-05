"""Disponibilité, format officiel, adaptateurs et comparaison du paquet 16."""

import importlib.util
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pharmasupply.pharmademand.chronos16 import construire_entrees, metriques

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def paquet():
    p = ROOT / "data/metadata/chronos16_export_courant.json"
    if not p.exists():
        pytest.skip("Préparation 16 non exécutée")
    return ROOT / json.loads(p.read_text(encoding="utf-8"))["dossier"]


def test_dates_cohortes_et_mois_inconnus(paquet):
    base = pd.read_parquet(paquet / "historique_autorise.parquet")
    assert base.periode.max() == pd.Timestamp("2023-04-01")
    ref = pd.read_parquet(paquet / "references_validation.parquet")
    for w in [12, 24]:
        for lag in [2, 3, 4]:
            entrees, desc, meta = construire_entrees(paquet, fenetre=w, retard=lag)
            assert desc.atc3.nunique() == 16
            for ex in entrees:
                assert np.isnan(ex["target"][-lag:]).all() and np.isfinite(ex["target"][:-lag]).all()
                assert len(ex["target"]) == w and set(ex["future_covariates"]) == {k for k in ex["past_covariates"] if k.startswith("cal__")}
            for h in [1, 3, 6]:
                attendu = ref.query("configuration == 'essentielle' and fenetre == @w and retard_medicam == @lag and horizon == @h and modele == 'GRU B16'")
                assert set(meta.loc[meta.horizon.eq(h), "sample_id"]) == set(attendu.sample_id)
                assert meta.loc[meta.horizon.eq(h), "horizon_from_last_observed"].eq(h + lag).all()


def test_entrees_entrainement_et_manques(paquet):
    for w in [12, 24]:
        ex, desc, meta = construire_entrees(paquet, fenetre=w, jeu="train")
        assert meta.cible_mois.max() == pd.Timestamp("2021-12-01")
        assert meta.horizon.eq(6).all() and desc.atc3.nunique() == 16
        for e in ex:
            assert len(e["target"]) == w + 6
            assert np.isfinite(e["target"][-6:]).all()
            assert np.isnan(e["target"][w - 3:w]).all()
            for k, v in e["past_covariates"].items():
                assert np.isfinite(v[-6:]).all() if k.startswith("cal__") else np.isnan(v[-6:]).all()
        assert set(ex[0]["future_covariates"].values()) == {None}


def test_references_et_absence_resultats_inventes(paquet):
    m = json.loads((paquet / "manifeste.json").read_text(encoding="utf-8"))
    assert not m["finetuning_execute"] and not m["zero_shot_execute"] and not m["test_utilise"]
    refs = pd.read_parquet(paquet / "references_validation.parquet")
    assert set(refs.modele) == {"GRU B16", "MLP M1", "Naïve saisonnière"}
    globales, _ = metriques(refs)
    pd.testing.assert_frame_equal(globales, pd.read_parquet(paquet / "metriques_references.parquet"))


def test_dataset_officiel_preserve_gap_et_cibles(paquet):
    pytest.importorskip("chronos")
    from chronos import Chronos2Pipeline
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode
    from chronos.chronos2.preprocess import from_list_of_dicts
    assert "finetune_mode" in inspect.signature(Chronos2Pipeline.fit).parameters
    train, _, _ = construire_entrees(paquet, jeu="train")
    prepared = from_list_of_dicts(train[:2], prediction_length=6)
    ds = Chronos2Dataset(prepared, context_length=12, prediction_length=6, batch_size=32,
        output_patch_size=16, min_past=12, mode=DatasetMode.TRAIN)
    for _ in range(3):
        contexte, cible, futur, n = ds._construct_slice(0)
        assert contexte.shape == (11, 12) and n == 1
        assert torch.isnan(contexte[0, -3:]).all()
        np.testing.assert_allclose(cible[0], train[0]["target"][-6:])
        assert torch.isnan(cible[1:]).all()
        assert torch.isnan(futur[:6]).all() and torch.isfinite(futur[-5:]).all()
    val, _, _ = construire_entrees(paquet)
    ds = Chronos2Dataset(val[:1], context_length=12, prediction_length=6, batch_size=32,
        output_patch_size=16, mode=DatasetMode.TEST)
    contexte, cible, _, _ = ds._construct_slice(0)
    assert contexte.shape[1] == 12 and cible is None and torch.isnan(contexte[0, -3:]).all()


def test_adaptateur_officiel_recharge_sans_entrainement(tmp_path):
    pytest.importorskip("chronos")
    peft = pytest.importorskip("peft")
    from chronos import Chronos2Pipeline
    from chronos.chronos2 import Chronos2Model
    from chronos.chronos2.config import Chronos2CoreConfig
    torch.set_num_threads(1)
    cfg = Chronos2CoreConfig(d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2,
        chronos_config={"context_length": 24, "input_patch_size": 4, "input_patch_stride": 4,
            "output_patch_size": 4, "max_output_patches": 2, "quantiles": [i / 10 for i in range(1, 10)],
            "time_encoding_scale": 24, "use_arcsinh": True, "use_reg_token": True})
    modele = Chronos2Model(cfg)
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    modele.save_pretrained(base)
    modele.config._name_or_path = str(base)
    config = peft.LoraConfig(r=2, lora_alpha=4, target_modules=["self_attention.q", "self_attention.v"])
    modele = peft.get_peft_model(modele, config)
    modele.peft_config["default"].base_model_name_or_path = str(base)
    assert all("lora_" in n for n, p in modele.named_parameters() if p.requires_grad)
    pipe = Chronos2Pipeline(model=modele)
    pipe.model.eval()
    pipe.save_pretrained(adapter)
    recharge = Chronos2Pipeline.from_pretrained(adapter, device_map="cpu", local_files_only=True)
    entree = {"target": np.r_[np.arange(9), [np.nan] * 3].astype(np.float32)}
    q = pipe.predict_quantiles([entree], prediction_length=6, quantile_levels=[.1, .5, .9], context_length=12)[0][0]
    autre = recharge.predict_quantiles([entree], prediction_length=6, quantile_levels=[.1, .5, .9], context_length=12)[0][0]
    assert q.shape == (1, 6, 3) and torch.isfinite(q).all()
    torch.testing.assert_close(q, autre, rtol=1e-5, atol=1e-5)


def test_script_refuse_finetuning_cpu(paquet, tmp_path):
    p = ROOT / "scripts/finetuner_chronos16_gpu.py"
    spec = importlib.util.spec_from_file_location("gpu16", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if torch.cuda.is_available():
        pytest.skip("Machine GPU")
    module.executer(paquet, tmp_path)
    assert json.loads((tmp_path / "statut.json").read_text())["finetuning_execute"] is False
