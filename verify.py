"""Veri düzenini, altı paketi ve mevcut SHAP önbelleklerini salt okunur doğrular."""

import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score

import explain
from terrain import (
    ALGORITHMS, DATA, DERIVED, FINAL_TEST, INPUT_DECIMALS, RAW, VALIDATION,
    dataset, encode, from_record, load_bundle, matches_report, model_path,
    transform, water_distance_range,
)


def check_water_limits(raw, test):
    bounds = {k: (raw[k].min(), raw[k].max()) for k in RAW}
    assert water_distance_range(1600, bounds)[0] == 263
    assert water_distance_range(3900, bounds)[0] == 51
    assert water_distance_range(2700, bounds)[0] == 0
    for height, distance in zip(test["Hydrology_Elevation"], test["Euclidean_Distance_To_Hydrology"]):
        low, high = water_distance_range(height, bounds)
        assert low - 1e-9 <= distance <= high + 1e-9


def verify():
    assert sys.version_info[:2] == (3, 13)
    assert sklearn.__version__ == "1.6.1"
    raw, test, y, ids = dataset(include_ids=True)
    assert matches_report(DATA, "csv"), "CSV sürümü doğrulanmalı."
    _, val, y_val = dataset(validation=True)
    assert len(val) == len(test) and not len(val.index.intersection(test.index))
    subset = explain.select_sample(test)
    assert subset.equals(test.sample(n=300, random_state=42))
    assert y.loc[subset.index].value_counts().sort_index().tolist() == [48, 49, 46, 39, 36, 40, 42]
    assert test.shape == (2268, 56) and test.index.equals(y.index)
    assert y.value_counts().eq(324).all()
    assert test.index.get_loc(subset.index[0]) == 188 and ids.iloc[188] == 2379
    check_water_limits(raw, test)
    displayed = test[list(DERIVED)].map(lambda v: float(f"{v:.{INPUT_DECIMALS}f}"))
    idx = test.index[[0, 1, 27, 2267]]
    for i in idx:
        rebuilt = encode(from_record(raw.loc[i]))
        pd.testing.assert_series_equal(rebuilt[test.columns].iloc[0], test.loc[i], check_names=False)
    for scenario, size in (("A", 56), ("B", 5)):
        for algo in ALGORITHMS:
            key = scenario + "_" + algo
            assert matches_report(model_path(key), key), f"{key} paket sürümü doğrulanmalı."
            bundle = load_bundle(key)
            model = bundle["model"]
            # Ekip 2 model seçimini doğrulama sonuçlarına göre yaptı.
            val_pred = model.predict(transform(bundle, val))
            scores = (accuracy_score(y_val, val_pred), f1_score(y_val, val_pred, average="macro"))
            assert tuple(round(float(x), 4) for x in scores) == VALIDATION[key], (key, scores)
            print(f"{key} doğrulama OK", flush=True)
            scaled = transform(bundle, test)
            assert scaled.shape == (2268, size)
            assert list(model.classes_) == list(range(1, 8))
            probs = model.predict_proba(scaled)
            np.testing.assert_allclose(probs.sum(axis=1), 1)
            pred = model.predict(scaled)
            np.testing.assert_array_equal(pred, model.classes_[probs.argmax(axis=1)])
            if scenario == "B":
                # Ekranda görünen değerleri elle tekrar girme, tam hassasiyetli satırdan bağımsızdır.
                manual = model.predict_proba(transform(bundle, displayed))
                np.testing.assert_array_equal(pred, model.classes_[manual.argmax(axis=1)])
                np.testing.assert_allclose(manual, probs, atol=1e-8, rtol=0)
                print(f"{key} {len(test)} satırda yeniden giriş OK")
            if key == "A_RF":
                acc = accuracy_score(y, pred)
                macro = f1_score(y, pred, average="macro")
                assert (pred == y).sum() == 1938
                assert (round(acc, 4), round(macro, 4)) == FINAL_TEST
                print(f"Final test  {acc:.4f}  {macro:.4f}", flush=True)
            if algo != "KNN":
                sample = explain.scaled_sample(bundle, test)
                pd.testing.assert_frame_equal(sample, scaled.sample(n=300, random_state=42))
                assert sample.equals(transform(bundle, subset))
                sv = (explain.valid_sample(key, bundle, sample) if algo == "RF"
                      else explain.calculate(model, sample))
                if sv is None:
                    assert not explain.cache_path(key).exists(), f"{key} önbelleği uyumsuz."
                    print("Genel analiz ilk açılışta arka planda hazırlanacak.")
                else:
                    assert list(sv.feature_names) == list(scaled.columns)
                    np.testing.assert_allclose(
                        sv.base_values + sv.values.sum(axis=1), model.predict_proba(sample), atol=1e-7
                    )
                    if algo == "RF":
                        fresh = explain.calculate(model, sample.iloc[:2])
                        np.testing.assert_allclose(fresh.values, sv.values[:2], atol=1e-10)
                        np.testing.assert_allclose(fresh.base_values, sv.base_values[:2], atol=1e-10)
                    print(f"{key} genel SHAP doğrulandı {sv.shape}")
                local = explain.calculate(model, scaled.iloc[:2])
                assert local.shape == (2, size, 7)
                np.testing.assert_allclose(
                    local.values.sum(axis=1) + local.base_values, probs[:2], atol=1e-7
                )


if __name__ == "__main__":
    verify()
