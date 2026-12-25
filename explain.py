"""Örnek açıklamaları ve test kümesinden seçilen 300 kaydın analizi."""

import io
import os
import pickle
import sys
from threading import RLock

import joblib
import numpy as np

from terrain import ROOT, class_name, dataset, load_bundle, transform

CACHE = ROOT / "cache"
SAMPLE_SIZE = 300
SAMPLE_SEED = 42


def select_sample(test):
    return test.sample(n=SAMPLE_SIZE, random_state=SAMPLE_SEED)


def scaled_sample(bundle, test):
    # Ekip 3 / SHAP_Analizi.py: önce tüm X_test'i ölçekle, sonra aynı 300 satırı seç.
    return select_sample(transform(bundle, test))


PLOT_LOCK = RLock()
NAMES = {
    "Elevation": "Rakım",
    "Slope": "Eğim",
    "Horizontal_Distance_To_Hydrology": "Suya yatay uzaklık",
    "Vertical_Distance_To_Hydrology": "Suya dikey uzaklık",
    "Horizontal_Distance_To_Roadways": "Yola uzaklık",
    "Horizontal_Distance_To_Fire_Points": "Yangın noktasına uzaklık",
    "Hillshade_9am": "Gölge 09.00",
    "Hillshade_Noon": "Gölge 12.00",
    "Hillshade_3pm": "Gölge 15.00",
    "Euclidean_Distance_To_Hydrology": "Suya Öklid mesafesi",
    "Hydrology_Elevation": "Su kaynağı rakımı",
    "Mean_Hillshade": "Ortalama gölge indeksi",
    "Sin_Aspect": "Bakı sinüsü",
    "Cos_Aspect": "Bakı kosinüsü",
}


def label(key):
    return NAMES.get(
        key, key.replace("Soil_Type", "Toprak türü ").replace("Wilderness_Area", "Yaban hayatı alanı ")
    )


def cache_path(key):
    return CACHE / f"global_shap_{key}.joblib"


def valid_sample(key, bundle, sample):
    # Eski ya da başka bir modele ait sonuçları kullanma.
    path = cache_path(key)
    if not path.is_file():
        return None
    try:
        record = joblib.load(path)
        sv = record["shap_values"]
        if (
            record["X_sample"].equals(sample)
            and sv.shape == (SAMPLE_SIZE, len(sample.columns), 7)
            and list(sv.feature_names) == list(sample.columns)
            and np.allclose(
                sv.base_values + sv.values.sum(axis=1),
                bundle["model"].predict_proba(sample),
                atol=1e-7,
            )
        ):
            return sv
    except (
        ValueError,
        KeyError,
        TypeError,
        EOFError,
        OSError,
        AttributeError,
        pickle.UnpicklingError,
        IndexError,
    ):
        return None
    return None


def calculate(model, scaled):
    import shap

    return shap.TreeExplainer(model)(scaled)


def save_sample(key):
    bundle = load_bundle(key)
    sample = scaled_sample(bundle, dataset()[1])
    sv = calculate(bundle["model"], sample)
    CACHE.mkdir(exist_ok=True)
    target = cache_path(key)
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    joblib.dump({"X_sample": sample, "shap_values": sv}, tmp, compress=3)
    tmp.replace(target)


def prepare_plotter():
    """Çizim sürecinde ilk grafik istenmeden ekransız arka ucu yükle."""
    import matplotlib

    matplotlib.use("Agg")
    import shap  # noqa: F401


def drawing(kind, sv, scaled, index, frame=None):
    # Matplotlib ve SHAP'ın etkin figür durumunu eşzamanlı oturumlar arasında koru.
    import matplotlib.pyplot as plt
    import shap

    names = [label(k) for k in scaled.columns]
    with (
        PLOT_LOCK,
        plt.rc_context(
            {
                "font.family": "DejaVu Sans",
                "figure.facecolor": "#e4f2f6",
                "axes.facecolor": "#e4f2f6",
                "axes.edgecolor": "#435066",
            }
        ),
    ):
        fig = plt.figure()
        try:
            if kind == "local":
                # ColumnTransformer sayısal sütunları öne taşır.
                if frame is None:
                    raise ValueError("Ham değerler gerekiyor.")
                raw = frame.loc[:, list(scaled.columns)].iloc[0].to_numpy(dtype=float)
                exp = shap.Explanation(
                    values=sv.values[0, :, index].copy(),
                    base_values=float(sv.base_values[0, index]),
                    data=raw,
                    feature_names=names,
                )
                shap.plots.waterfall(exp, max_display=10, show=False)
                for axis in fig.axes[1:]:
                    axis.xaxis.set_visible(False)
                ax = fig.axes[0]
                ax.set_xlabel("Sınıf olasılığı", fontsize=12)
            elif kind == "bar":
                # Her sınıfın ortalama mutlak SHAP katkısını aynı çubukta topla.
                values = np.abs(sv.values).mean(axis=0)
                ids = np.argsort(values.sum(axis=1))[-10:]
                ax = fig.subplots()
                fig.set_size_inches(9, 6)
                left = np.zeros(len(ids))
                palette = ["#326ec4", "#7447b7", "#ca47a3", "#f03e73", "#ed8526", "#60962a", "#099998"]
                for i, color in enumerate(palette):
                    delta = values[ids, i]
                    ax.barh(
                        range(len(ids)),
                        delta,
                        left=left,
                        color=color,
                        height=0.7,
                        label=class_name(i + 1),
                    )
                    left += delta
                ax.set_yticks(range(len(ids)), [names[j] for j in ids], fontsize=12)
                ax.set_xlabel("Ortalama mutlak SHAP katkısı", fontsize=12)
                ax.spines[["top", "right", "left"]].set_visible(False)
                ax.tick_params(axis="y", length=0, pad=8)
                ax.legend(
                    loc="upper center", bbox_to_anchor=(0.40, -0.14), ncol=3, frameon=False, fontsize=10
                )
            else:
                exp = shap.Explanation(
                    values=sv.values[:, :, index].copy(),
                    base_values=sv.base_values[:, index].copy(),
                    data=scaled.to_numpy(copy=True),
                    feature_names=names,
                )
                ax = shap.plots.beeswarm(
                    exp, max_display=10, plot_size=(9, 6), show=False, color_bar_label="Özellik değeri"
                )
                ax.set_xlabel("SHAP değeri (sınıf olasılığına etki)")
                if len(fig.axes) > 1:
                    colorbar = fig.axes[-1]
                    colorbar.set_yticks([0, 1], ["Düşük", "Yüksek"])
            if kind != "bar":
                # SHAP'ın grupladığı küçük katkıların etiketini yerelleştir.
                ticks = ax.get_yticklabels()
                if any("other features" in t.get_text() for t in ticks):
                    ax.set_yticks(
                        ax.get_yticks(),
                        [
                            f"Diğer {len(names) - 9} özellik"
                            if "other features" in t.get_text()
                            else t.get_text()
                            for t in ticks
                        ],
                    )
            image = io.BytesIO()
            fig.savefig(image, dpi=125, format="png", bbox_inches="tight", pad_inches=0.25)
            return image.getvalue()
        finally:
            plt.close(fig)


if __name__ == "__main__":
    save_sample(sys.argv[1])
