"""Ortak girdi düzeni ve eğitilmiş modellerin salt okunur kullanımı."""

from hashlib import file_digest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "Ekip_1_Veri_Ön_İşleme" / "covertype.csv"
MODELS = ROOT.parent / "Ekip_2_Model_Eğitimi" / "yeni"
ALGORITHMS = {"RF": "Random Forest", "DT": "Decision Tree", "KNN": "KNN"}
INPUT_DECIMALS = 10
# Ekip 2, model_egitimi_ablasyon_v3 (1).ipynb, bölüm 3–4.
# Dört ondalık basamağa yuvarlanmış doğruluk ve makro F1. verify.py ile sınanır.
VALIDATION = {
    "A_RF": (0.8602, 0.8575), "B_RF": (0.7368, 0.7307),
    "A_DT": (0.7809, 0.7807), "B_DT": (0.6839, 0.6827),
    "A_KNN": (0.8183, 0.8157), "B_KNN": (0.6799, 0.6684),
}
FINAL_TEST = (0.8545, 0.8516)
# Ekip 2'nin raporundaki sonuçları doğruladığımız veri ve paket sürümleri.
SCORE_SOURCES = {
    "csv": "45d9949029e81059332efa1dcb22af082f7ad344859984b5dc761d1f328d88f5",
    "A_RF": "1ad7eb2bb98d0be531d3e140e75c880e30b97a5124d4ae892a82bf53ef2360d3",
    "B_RF": "cbce162428de0d79c6122205ee4a5afe90ee5e14d10eb11f0646a0f3176023ca",
    "A_DT": "ade11a13e50617c2afaea80ba3979c80ac9396aadac9b5371623476f22a41438",
    "B_DT": "267af9641d3eaa182bbcedf853a5d0d6dc94c8ad363240e7fb3b6ec772734ca6",
    "A_KNN": "01fbbb3c32182e6bbc8c8e33497820d29afa98962c8a182998d0a0c065cdcc13",
    "B_KNN": "0010614b2f7cf7e5dfe63eec0147b5120dadc100c6062c0c7df2fa26a30e4a00",
}
CLASSES = {
    1: ("Ladin / Göknar", "Spruce/Fir"),
    2: ("Kıvrık Çam", "Lodgepole Pine"),
    3: ("Sarı Çam", "Ponderosa Pine"),
    4: ("Kavak / Söğüt", "Cottonwood/Willow"),
    5: ("Titrek Kavak", "Aspen"),
    6: ("Duglas Göknarı", "Douglas-fir"),
    7: ("Bodur Dağ Örtüsü", "Krummholz"),
}
RAW = {
    "Elevation": "Rakım (metre)",
    "Aspect": "Bakı (derece)",
    "Slope": "Eğim (derece)",
    "Horizontal_Distance_To_Hydrology": "En Yakın Su Kaynağına Yatay Uzaklık (metre)",
    "Vertical_Distance_To_Hydrology": "En Yakın Su Kaynağına Dikey Uzaklık (metre)",
    "Horizontal_Distance_To_Roadways": "En Yakın Yola Yatay Uzaklık (metre)",
    "Horizontal_Distance_To_Fire_Points": "En Yakın Geçmiş Yangın Noktasına Yatay Uzaklık (metre)",
    **{
        f"Hillshade_{k}": f"Gölge Aydınlanma İndeksi – Saat {t}:00"
        for k, t in zip(("9am", "Noon", "3pm"), ("09", "12", "15"))
    },
}
DERIVED = {
    "Euclidean_Distance_To_Hydrology": "Su Kaynağına Öklid Mesafesi (metre)",
    "Hydrology_Elevation": "Su Kaynağı Rakımı (metre)",
    "Mean_Hillshade": "Ortalama Gölge İndeksi",
    "Sin_Aspect": "Dairesel Bakı – Sinüs",
    "Cos_Aspect": "Dairesel Bakı – Kosinüs",
}
AREAS = list(range(1, 5))
SOILS = [i for i in range(1, 41) if i not in (7, 15)]


def class_name(i):
    return f"{i} – {CLASSES[i][0]}"


def water_distance_range(water_elevation, bounds):
    """Ham giriş sınırlarıyla uyumlu en küçük ve en büyük Öklid mesafesi."""
    bottom, top = bounds["Elevation"]
    v_min, v_max = bounds["Vertical_Distance_To_Hydrology"]
    h_min, h_max = bounds["Horizontal_Distance_To_Hydrology"]
    # Su rakımı = arazi rakımı - dikey uzaklık. İki aralığın kesişimi gerekir.
    low = max(v_min, bottom - water_elevation)
    high = min(v_max, top - water_elevation)
    if low > high:
        raise ValueError("Su kaynağı rakımı ham ölçüm aralıklarının dışında.")
    return np.hypot(h_min, max(0, low, -high)), np.hypot(h_max, max(abs(low), abs(high)))


def derive(frame):
    h = frame["Horizontal_Distance_To_Hydrology"]
    v = frame["Vertical_Distance_To_Hydrology"]
    angle = np.radians(frame["Aspect"])
    return pd.DataFrame(
        {
            "Euclidean_Distance_To_Hydrology": np.sqrt(h**2 + v**2),
            "Hydrology_Elevation": frame["Elevation"] - v,
            "Mean_Hillshade": frame[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]].mean(axis=1),
            "Sin_Aspect": np.sin(angle),
            "Cos_Aspect": np.cos(angle),
        }
    )


def features(frame):
    return frame.drop(columns=["Aspect"]).join(derive(frame))


def dataset(*, include_ids=False, validation=False):
    df = pd.read_csv(DATA).drop(columns=["Soil_Type7", "Soil_Type15"])
    ids = df.pop("Id")
    y = df.pop("Cover_Type")
    x = features(df)
    _, temp, _, yt = train_test_split(x, y, test_size=0.30, random_state=42, stratify=y)
    val, test, val_labels, labels = train_test_split(temp, yt, test_size=0.50, random_state=42, stratify=yt)
    if validation:
        test, labels = val, val_labels
    if include_ids:
        return df, test, labels, ids.loc[test.index]
    return df, test, labels


def from_record(row):
    return {
        **{k: int(row[k]) for k in RAW},
        "area": next(i for i in AREAS if row[f"Wilderness_Area{i}"]),
        "soil": next(i for i in SOILS if row[f"Soil_Type{i}"]),
    }


def encode(inputs):
    return features(
        pd.DataFrame(
            [
                {
                    **{k: inputs[k] for k in RAW},
                    **{f"Wilderness_Area{i}": int(inputs["area"] == i) for i in AREAS},
                    **{f"Soil_Type{i}": int(inputs["soil"] == i) for i in SOILS},
                }
            ]
        )
    )


def model_path(key):
    mode, algo = key.split("_")
    name = ALGORITHMS[algo].replace(" ", "_")
    return MODELS / f"model_{mode}_{name}.joblib"


def matches_report(path, key):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest() == SCORE_SOURCES[key]


def load_bundle(key):
    package = joblib.load(model_path(key))
    if not isinstance(package, dict) or not {"model", "scaler", "sutunlar"} <= package.keys():
        raise ValueError("Model paketi eksik.")
    columns = list(package["sutunlar"])
    if (len(columns) != (56 if key.startswith("A_") else 5)
            or columns[-5:] != list(DERIVED)
            or columns != list(package["scaler"].feature_names_in_)):
        raise ValueError("Modelin girdi sütunları ölçekleyiciyle veya senaryoyla uyuşmuyor.")
    if list(package["model"].classes_) != list(CLASSES):
        raise ValueError("Sınıflar eşleşmiyor.")
    return package


def transform(bundle, frame):
    scaled = bundle["scaler"].transform(frame[bundle["sutunlar"]])
    if list(scaled.columns) != list(bundle["model"].feature_names_in_):
        raise ValueError("Özellik sırası modelle uyuşmuyor.")
    return scaled
