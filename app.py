"""Orman örtüsü tahmin ekranı."""

import logging
import random
import subprocess
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from html import escape
from importlib import import_module
from multiprocessing import get_context
from threading import Thread

import numpy as np
import pandas as pd
import sklearn
import streamlit as st

import art
import explain
from terrain import (
    ALGORITHMS,
    AREAS,
    CLASSES,
    DATA,
    DERIVED,
    FINAL_TEST,
    INPUT_DECIMALS,
    VALIDATION,
    RAW,
    ROOT,
    SOILS,
    class_name,
    dataset,
    encode,
    from_record,
    load_bundle,
    matches_report,
    model_path,
    transform,
    water_distance_range,
)

state = st.session_state


@st.cache_data(show_spinner=False)
def style(version):
    css = (ROOT / "style.css").read_text(encoding="utf-8")
    for name in ("forest", "nodes", "knn", "mount", "layers", "target", "data", "bars"):
        css = css.replace(f"@{name}@", art.uri(art.icon(name)))
    return "<style>" + css + "</style>"


@st.cache_resource(show_spinner=False)
def load_data():
    raw, test, truth, ids = dataset(include_ids=True)
    bounds: dict[str, tuple[int, int] | tuple[float, float]] = {
        k: (int(raw[k].min()), int(raw[k].max())) for k in RAW
    }
    for k in RAW:
        if k.startswith("Hillshade"):
            bounds[k] = (0, 255)
    defaults = {k: int(raw[k].median()) for k in RAW}
    defaults.update(
        area=int(raw.filter(regex="^Wilderness_Area").sum().idxmax().removeprefix("Wilderness_Area")),
        soil=int(raw.filter(regex="^Soil_Type").sum().idxmax().removeprefix("Soil_Type")),
    )
    h = bounds["Horizontal_Distance_To_Hydrology"][1]
    v_min, v_max = bounds["Vertical_Distance_To_Hydrology"]
    bottom, top = bounds["Elevation"]
    bounds.update({
        "Sin_Aspect": (-1., 1.), "Cos_Aspect": (-1., 1.), "Mean_Hillshade": (0., 255.),
        "Euclidean_Distance_To_Hydrology": (0., float(np.ceil(np.hypot(h, max(abs(v_min), abs(v_max)))))),
        "Hydrology_Elevation": (float(bottom-v_max), float(top-v_min)),
    })
    return raw, test, truth, ids, bounds, defaults


def read_model(key):
    bundle = load_bundle(key)
    if key.endswith("_RF"):
        # Tek satırda 300 ağacı iş parçacıklarına dağıtma maliyetini önle.
        bundle["model"].n_jobs = 1
    return bundle


@st.cache_resource(show_spinner=False)
def model_loader():
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-loader")


@st.cache_resource(show_spinner=False, max_entries=6)
def pending_model(key):
    # Yalnızca seçilen modeli önceden oku. İlk tıklama aynı yüklemeyi bekler.
    return model_loader().submit(read_model, key)


def bundle_for(key):
    try:
        return pending_model(key).result()
    except Exception:
        pending_model.clear(key)
        raise


@st.cache_resource(show_spinner=False, on_release=lambda pool: pool.shutdown(wait=False))
def plot_worker():
    # Streamlit her oturumun çalışması bittiğinde plt.close("all") çağırır.
    # Ortak çizim süreci bu çağrılardan etkilenmez. Tahminleri bekletmeden hazırla.
    pool = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
    pool.submit(explain.prepare_plotter)
    Thread(target=import_module, args=("shap",), daemon=True).start()
    return pool


def render_plot(*args):
    try:
        return plot_worker().submit(explain.drawing, *args).result()
    except BrokenProcessPool:
        plot_worker.clear()
        return plot_worker().submit(explain.drawing, *args).result()


def heading(title, symbol):
    st.html(f'<h2 class="heading ic-{symbol}">{title}</h2>')


def values_for(raw):
    return encode(raw)[list(DERIVED)].iloc[0].to_dict()


def hide_local():
    state.local_open = False
    state.pop("focus_class", None)


def invalidate():
    hide_local()
    state.submitted = False
    state.notify = False
    state.test_pos = None


def refresh_after_edit():
    # Bir alan odağı kaybederken düğme de tıklanmış olabilir.
    if not any(state.get(k) for k in ("predict", "test", "prev", "next")):
        state.pop("pick_error", None)
        if state.submitted:
            state.edited = True
        invalidate()
    st.rerun(["inputs", "output"])


def update_raw():
    old = state.raw_values
    state.raw_values = {k: state["f_" + k] for k in old}
    if any(old[k] != state.raw_values[k] for k in RAW):
        state.new_values = values_for(state.raw_values)
    refresh_after_edit()


def update_new():
    state.new_values = {k: state["d_" + k] for k in DERIVED}
    refresh_after_edit()


def switch_model():
    hide_local()
    state.global_open = False
    state.pop("bee_class", None)
    state.pop("point_feature", None)


def sync_fields():
    if state.only_five:
        for k, v in state.new_values.items():
            state["d_" + k] = v
    else:
        for k, v in state.raw_values.items():
            state["f_" + k] = v


def switch_mode():
    switch_model()
    state.pop("pick_error", None)
    if state.test_pos is None:
        state.edited = state.submitted or state.get("edited", False)
        state.submitted = False
    sync_fields()


def submit():
    state.edited = False
    state.notify = True
    hide_local()
    state.test_pos = None
    state.submitted = True
    state.pop("pick_error", None)
    st.rerun("output")


def eligible_positions():
    label = state.get("filter_class", 0) if state.get("pick", "Rastgele") == "Rastgele" else 0
    if label:
        return np.flatnonzero(truth.to_numpy() == label)
    return np.arange(len(test))


def neighbor(positions, step):
    if state.cursor is None:
        return None
    # Son kayıt yeni filtrede olmasa bile test sırasındaki en yakın eşleşmeyi bul.
    if step < 0:
        i = positions.searchsorted(state.cursor, side="left") - 1
    else:
        i = positions.searchsorted(state.cursor, side="right")
    return int(positions[i]) if 0 <= i < len(positions) else None


def pick_position(step):
    if step:
        pos = neighbor(eligible_positions(), step)
        if pos is None:
            raise ValueError("Bu yönde başka kayıt yok.")
        return pos
    if state.pick == "Rastgele":
        choices = eligible_positions()
        if not len(choices):
            raise ValueError("Bu sınıfa ait test kaydı yok.")
        if len(choices) > 1 and state.cursor is not None:
            choices = choices[choices != state.cursor]
        return int(random.choice(choices))
    number = state.get("seq", "").strip()
    if not number.isdecimal() or not 0 <= int(number) < len(test):
        raise ValueError(f"0 ile {len(test)-1} arasında bir sıra numarası girin.")
    return int(number)


def choose_test(step=0):
    state.edited = False
    try:
        pos = pick_position(step)
    except ValueError as exc:
        state.pick_error = str(exc)
        invalidate()
        return
    state.pop("pick_error", None)
    state.notify = True
    state.cursor = state.test_pos = pos
    if state.pick == "Sıra No":
        state.seq = str(pos)
    state.raw_values = from_record(raw.loc[test.index[pos]])
    state.new_values = test.iloc[pos][list(DERIVED)].to_dict()
    state.submitted = True
    hide_local()
    sync_fields()


def clear_pick_error():
    state.pop("pick_error", None)


def toggle_local():
    state.local_open = not state.local_open


def toggle_global():
    state.global_open = not state.global_open


def fmt(value, precision=3):
    return f"{value:.{precision}f}".rstrip("0").rstrip(".").replace(".", ",")


def percentage(value):
    return f"%{value * 100:.1f}".replace(".", ",")


TIPS = {
    "Elevation": "Arazinin deniz seviyesine göre yüksekliği.",
    "Aspect": "Yamacın baktığı yön. 0° ve 360° kuzeyi gösterir.",
    "Slope": "Yüzeyin yatay düzleme göre eğimi.",
    "Horizontal_Distance_To_Hydrology": "Su kaynağına yatay düzlemde ölçülen uzaklık.",
    "Vertical_Distance_To_Hydrology": "Arazi ile su kaynağı arasındaki yükseklik farkı. Negatif olabilir.",
    "Horizontal_Distance_To_Roadways": "En yakın yola yatay düzlemde ölçülen mesafe.",
    "Horizontal_Distance_To_Fire_Points": "Geçmişte yangın görülen en yakın noktaya yatay mesafe.",
    "Euclidean_Distance_To_Hydrology": "Yatay ve dikey su mesafelerinin kareleri toplamının karekökü.",
    "Hydrology_Elevation": "Arazi rakımından dikey su mesafesi çıkarılarak bulunur.",
    "Mean_Hillshade": "Üç saat için verilen gölge indekslerinin aritmetik ortalaması.",
    "Sin_Aspect": "Bakı açısının sinüsü. Kosinüs ile birlikte aynı açıyı temsil eder.",
    "Cos_Aspect": "Bakı açısının kosinüsü. Sinüs ile kareleri toplamı 1 olmalıdır.",
}


def tip(k):
    text = TIPS.get(k, "İlgili saatteki gölge aydınlanma indeksi. Birimi yoktur.")
    low, high = bounds[k]
    return f"{text} Giriş aralığı {low:g} ile {high:g}."


@st.fragment(key="inputs")
def input_panel():
    heading("Arazi Özellikleri", "mount")
    if state.only_five:
        for keys in (list(DERIVED)[:3], list(DERIVED)[3:]):
            grid = st.grid(len(keys), min_column_width=222, vertical_alignment="bottom", gap="small")
            for k in keys:
                lo, hi = bounds[k]
                key = "d_" + k
                state.setdefault(key, state.new_values[k])
                grid.number_input(
                    DERIVED[k],
                    min_value=lo,
                    max_value=hi,
                    format=f"%.{INPUT_DECIMALS}f",
                    step=0.01,
                    key=key,
                    help=tip(k),
                    on_change=update_new,
                )
        return
    for row in (list(RAW)[:3], list(RAW)[3:7], list(RAW)[7:]):
        for cell, k in zip(st.columns(len(row), vertical_alignment="bottom"), row):
            key = "f_" + k
            state.setdefault(key, state.raw_values[k])
            cell.number_input(RAW[k], *bounds[k], step=1, key=key, help=tip(k), on_change=update_raw)
    area, soil = st.columns(2)
    state.setdefault("f_area", state.raw_values["area"])
    state.setdefault("f_soil", state.raw_values["soil"])
    area.selectbox(
        "Yaban Hayatı Alanı",
        AREAS,
        format_func=lambda i: f"Yaban Hayatı Alanı {i}",
        key="f_area",
        help="Araziye ait dört yaban hayatı alanından birini seçin.",
        on_change=update_raw,
    )
    soil.selectbox(
        "Toprak Türü",
        SOILS,
        format_func=lambda i: f"Toprak Türü {i}",
        key="f_soil",
        help="Tek bir tür seçin. Veride örneği olmayan 7 ve 15 listede bulunmaz.",
        on_change=update_raw,
    )
    with st.expander("Otomatik Hesaplanan Özellikler", key="derived", icon=":material/functions:"):
        vals = (test.iloc[state.test_pos] if state.test_pos is not None
                else values_for(state.raw_values))
        st.html(
            '<div class="derived-list">'
            + "".join(f"<div>{name}<b>{fmt(vals[k], INPUT_DECIMALS)}</b></div>" for k, name in DERIVED.items())
            + "</div>"
        )


def search_key(text):
    folded = unicodedata.normalize("NFKD", text.casefold().replace("ı", "i"))
    return "".join(c for c in folded if c.isalnum())


@st.cache_resource(show_spinner=False)
def test_catalog():
    # Tablonun dizini özgün test sırasıdır. CSV satır dizinini burada kullanma.
    return pd.DataFrame({
        "İşlem": "Seç",
        "Sıra No": np.arange(len(test)),
        "Gerçek sınıf": truth.map(class_name).to_numpy(),
        "Rakım (m)": test["Elevation"].to_numpy(),
        "Eğim (°)": test["Slope"].to_numpy(),
        "Yaban alanı": test[[f"Wilderness_Area{i}" for i in AREAS]].to_numpy() @ np.array(AREAS),
        "Toprak türü": test[[f"Soil_Type{i}" for i in SOILS]].to_numpy() @ np.array(SOILS),
    })


def clear_catalog():
    state.list_search = ""
    state.list_class = state.list_area = 0
    state.list_height = catalog_range("Elevation")
    state.list_slope = catalog_range("Slope")


def catalog_range(column):
    return int(test[column].min()), int(test[column].max())


def select_catalog_row(positions):
    # Satır olayı, başlıktan sıralama yapılsa bile gönderilen tablodaki konumu verir.
    state.pick = "Sıra No"
    state.seq = str(positions[state.list_select.row])
    choose_test()
    st.rerun()


@st.dialog("Test kayıtları", width=1040, icon=":material/list_alt:")
def show_catalog():
    records = test_catalog()
    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        query = st.text_input(
            "Sıra no veya sınıf adı", type="search", placeholder="Örn. 188 veya Sarı Çam",
            key="list_search", live="200ms", max_chars=60, persist_state="session",
        ).strip()
        label = st.selectbox(
            "Gerçek sınıf", [0, *CLASSES], key="list_class", persist_state="session",
            format_func=lambda i: class_name(i) if i else "Tüm sınıflar",
        )
        area = st.selectbox(
            "Yaban hayatı alanı", [0, *AREAS], key="list_area", persist_state="session",
            format_func=lambda i: f"Alan {i}" if i else "Tüm alanlar",
        )
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        elevation = catalog_range("Elevation")
        slope = catalog_range("Slope")
        heights = st.slider("Rakım (m)", *elevation, value=elevation, key="list_height",
                            persist_state="session")
        slopes = st.slider("Eğim (°)", *slope, value=slope, key="list_slope",
                           persist_state="session")
        st.button("Filtreleri temizle", icon=":material/filter_alt_off:",
                  key="list_reset", on_click=clear_catalog)

    mask = records["Rakım (m)"].between(*heights) & records["Eğim (°)"].between(*slopes)
    if label:
        mask &= records["Gerçek sınıf"] == class_name(label)
    if area:
        mask &= records["Yaban alanı"] == area
    if query.isdecimal():
        mask &= records["Sıra No"] == int(query)
    elif query:
        term = search_key(query)
        names = [class_name(i) for i, aliases in CLASSES.items()
                 if term and any(term in search_key(name) for name in aliases)]
        mask &= records["Gerçek sınıf"].isin(names)

    matches = records.loc[mask]
    if matches.empty:
        st.info("Eşleşen kayıt yok. Aramayı değiştirin veya filtreleri temizleyin.")
        return
    count = f"{len(matches):,} / {len(records):,}".replace(",", ".")
    st.caption(f"{count} kayıt · Sıralamak için sütun başlığına, tahmin için Seç düğmesine basın.")
    st.dataframe(
        matches, hide_index=True, height=40 + 35 * min(8, len(matches)), key="list_table",
        alt="Test sırasına, gerçek sınıfa ve arazi ölçümlerine göre seçilebilen test kayıtları.",
        column_config={
            "İşlem": st.column_config.ButtonColumn(
                "İşlem", key="list_select", on_click=select_catalog_row,
                args=(matches.index,), pinned=True, width=75,
            ),
            "Sıra No": st.column_config.NumberColumn(format="%d", width=85),
            "Gerçek sınıf": st.column_config.TextColumn(width=192),
        },
    )


def sample_picker(positions):
    count = f"{len(test):,}".replace(",", ".")
    if len(positions) != len(test):
        count = f"{len(positions)} / {count}"
    heading(f"Test kümesinden örnek seç · {count} kayıt", "data")
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        method = st.segmented_control(
            "Test seçim yöntemi", ["Rastgele", "Sıra No"], default="Rastgele",
            key="pick", required=True, label_visibility="collapsed", on_change=clear_pick_error,
        )
        if st.button("Liste", icon=":material/list_alt:", key="open_list",
                     help="Test kayıtlarını ara, filtrele ve seç"):
            show_catalog()
        if method == "Rastgele":
            st.selectbox(
                "Rastgele seçim ve gezinme için gerçek orman sınıfı", [0, *CLASSES],
                format_func=lambda i: class_name(i) if i else "Tüm sınıflar",
                key="filter_class", label_visibility="collapsed", on_change=clear_pick_error,
                help="Sınıf filtresi rastgele seçime, Önceki ve Sonraki düğmelerine uygulanır.",
            )
        else:
            if "seq" not in state and state.cursor is not None:
                state.seq = str(state.cursor)
            st.text_input(
                f"Test sıra numarası (0–{len(test)-1})", placeholder=f"Sıra no · 0–{len(test)-1}",
                key="seq", label_visibility="collapsed", max_chars=12, on_change="ignore",
                help=f"0 ile {len(test)-1} arasında bir sıra numarası girin.",
            )


def sample_buttons(positions):
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        scope = "Bu sınıfta" if len(positions) < len(test) else "Test sırasında"
        st.button("Önceki", icon=":material/chevron_left:", key="prev",
                  disabled=neighbor(positions, -1) is None, on_click=choose_test, args=(-1,),
                  help=f"{scope} bir önceki kaydı yükle")
        st.button("Sonraki", icon=":material/chevron_right:", icon_position="right", key="next",
                  disabled=neighbor(positions, 1) is None, on_click=choose_test, args=(1,),
                  help=f"{scope} bir sonraki kaydı yükle")
        st.button("Test Verisinden Seç", icon=":material/dataset:", width="stretch",
                  key="test", on_click=choose_test)


def pct2(value):
    return f"%{100 * value:.2f}".replace(".", ",")


@st.cache_data(show_spinner=False, max_entries=7)
def report_check(path, key, modified_ns, size):
    # Yalnızca dosya değiştiğinde tekrar oku.
    return matches_report(path, key)


def report_matches(path, key):
    try:
        info = path.stat()
        return report_check(path, key, info.st_mtime_ns, info.st_size)
    except OSError:
        return False


def model_report(key):
    with st.popover("Model başarısı", icon=":material/leaderboard:", width="stretch", key="scores"):
        st.markdown("**Ekip 2 · Doğrulama sonuçları**")
        st.caption("A senaryosunda 56, B senaryosunda yalnızca 5 türetilmiş özellik kullanılır.")
        rows = ["| Model | Doğruluk | Makro F1 |", "|:--|--:|--:|"]
        for scenario in ("A", "B"):
            for code, name in ALGORITHMS.items():
                row_key = f"{scenario}_{code}"
                accuracy, f1 = VALIDATION[row_key]
                title = f"{scenario} · {name}"
                if row_key == key:
                    title = f"**{title}**"
                if row_key in verified_models:
                    rows.append(f"| {title} | {pct2(accuracy)} | {fmt(f1, 4)} |")
                else:
                    rows.append(f"| {title} | — | — |")
        st.markdown("\n".join(rows))
        if len(verified_models) < len(VALIDATION):
            st.warning(
                "Bazı dosyalar Ekip 2 sonuçlarının doğrulandığı sürümle eşleşmiyor. "
                "İlgili puanlar gizlendi. Dosyaları kontrol edip uygulamayı yeniden başlatın."
            )
        st.caption(
            "Kalın satır seçtiğiniz modeli gösterir. Ekip 2, her sınıfa eşit ağırlık veren "
            "makro F1 puanı en yüksek modeli seçti."
        )
        if "A_RF" in verified_models:
            st.markdown("**Final test sonucu · A · Random Forest**")
            st.write(f"2.268 kayıtta doğruluk **{pct2(FINAL_TEST[0])}**, makro F1 **{fmt(FINAL_TEST[1], 4)}**.")
        st.caption(
            "Doğruluk, kümedeki doğru tahminlerin oranıdır. Tahmin kartındaki olasılık "
            "yalnızca o arazi için modelin verdiği sınıf olasılığıdır."
        )


def actions():
    a, b = st.columns([0.78, 1.22], gap="small")
    with a.container(key="manual", height="stretch", vertical_alignment="center", gap="small"):
        heading("Girdiğiniz değerlerle tahmin", "target")
        score = (f"Doğrulama doğruluğu {pct2(VALIDATION[model_key][0])}"
                 if model_key in verified_models else "Başarı puanı doğrulanamadı")
        st.caption(f"{ALGORITHMS[algo]} · {5 if simple else 56} girdi · {score}")
        st.button(
            "Orman Örtüsünü Tahmin Et", icon=":material/forest:",
            key="predict", type="primary", width="stretch", on_click=submit,
        )
    with b.container(key="sample", height="stretch", vertical_alignment="center", gap="small"):
        positions = eligible_positions()
        sample_picker(positions)
        sample_buttons(positions)


def species(i, title, active=False, detail=''):
    return (
        f'<div class="species {"pred" if active else ""}"><small>{title}</small>'
        f"<strong>{class_name(i)}</strong><span>{CLASSES[i][1]}</span>"
        f'<span class="detail">{detail}</span></div>'
    )


def results(prob):
    pred = list(CLASSES)[int(prob.argmax())]
    expected = None if state.test_pos is None else int(truth.iloc[state.test_pos])
    ok = pred == expected
    status = ("right" if ok else "wrong") if expected else "neutral"
    with st.container(key="out_" + status, gap="xsmall"):
        heading("Tahmin Sonucu", "bars")
        detail = ALGORITHMS[algo]
        if expected:
            detail += f" · Olasılık {percentage(prob.max())}"
        cards = species(pred, "Model Tahmini", True, detail)
        if expected:
            verdict = "✅ Doğru Tahmin" if ok else "❌ Yanlış Tahmin"
            record = f"Test sıra no {state.test_pos} · CSV Id {int(ids.iloc[state.test_pos])}"
            cards += species(expected, "Gerçek Değer", detail=record) + f'<div class="verdict">{verdict}</div>'
        else:
            cards += f'<div class="verdict">{percentage(prob.max())}</div>'
        rows = []
        for i, v in zip(CLASSES, prob):
            w = 100 * v
            rows.append(
                f'<div class="barrow {"chosen" if i == pred else ""}" tabindex="0" '
                f'title="{class_name(i)} · %{fmt(w, 4)}"><div>{class_name(i)}'
                f'<small>{CLASSES[i][1]}</small></div><div class="track">'
                f'<i style="width:{w:.6f}%"></i><b style="left:{w:.6f}%">{percentage(v)}</b></div></div>'
            )
        axis = "".join(f"<span>{j}%</span>" for j in range(0, 101, 25))
        st.html(
            f'<div class="resultgrid"><div class="species-box">{cards}</div>'
            f'<div class="plot"><h3>7 Sınıfın Tahmin Olasılıkları</h3>{"".join(rows)}'
            f'<div class="axis">{axis}</div></div></div>'
        )
        if model_key == "A_KNN" and model_key in verified_models:
            st.caption("KNN tek komşuya dayandığı için olasılıklar %0 veya %100 olur.")
    if state.pop("notify", False):
        label = f"{class_name(pred)} · {percentage(prob.max())}"
        if expected:
            label = f"Kayıt {state.test_pos} · {label}"
        st.toast(label, icon=":material/forest:", duration=2)
    if algo != "KNN":
        try:
            _ = plot_worker()
        except (OSError, RuntimeError):
            logging.exception("Grafik süreci önceden başlatılamadı")
    return pred


@st.cache_data(show_spinner=False, max_entries=30)
def local_graph(key, focus, scaled, frame):
    bundle = bundle_for(key)
    idx = list(bundle["model"].classes_).index(focus)
    sv = explain.calculate(bundle["model"], scaled)
    vals = sv.values[0, :, idx]
    order = np.argsort(-np.abs(vals))[:10]
    row = frame.loc[:, list(scaled.columns)].iloc[0]
    table = "".join(
        f"<tr><td>{escape(explain.label(scaled.columns[j]))}</td>"
        f"<td>{fmt(row.iloc[j], INPUT_DECIMALS)}</td><td>{format(vals[j], '+.5f').replace('.', ',')}</td></tr>"
        for j in order
    )
    start = float(sv.base_values[0, idx])
    return render_plot("local", sv, scaled, idx, frame), table, start, start + float(vals.sum())


def local_panel(pred, scaled, frame):
    st.subheader("🔍 Seçili Örneğe Özel Tahmin Açıklaması (SHAP)", anchor=False)
    if algo == "KNN":
        st.write(TREE_NOTE)
        return
    st.button(
        "🔍 Bu Tahmini Açıkla (SHAP)" if not state.local_open else "Açıklamayı Gizle",
        icon=":material/visibility_off:" if state.local_open else None,
        disabled=not state.submitted,
        key="explain",
        on_click=toggle_local,
    )
    if not state.submitted:
        st.write(
            "Arazi değerlerini girip tahmin yapın veya bir test kaydı seçin. Ardından tek bir sınıf için özelliklerin katkılarını inceleyin."
        )
    elif state.local_open:
        focus = st.selectbox(
            "İncelenecek sınıf",
            list(CLASSES),
            index=pred - 1,
            format_func=class_name,
            key="focus_class",
            width=340,
        )
        with st.spinner("Özelliklerin katkıları hesaplanıyor…"):
            png, rows, start, end = local_graph(model_key, focus, scaled, frame)
        st.write(
            f"**{class_name(focus)}** için başlangıç olasılığı **{pct2(start)}**. "
            f"Bu tek arazinin özellikleri hesaba katıldığında olasılık **{pct2(np.clip(end, 0, 1))}** oluyor."
        )
        graph, details = st.columns([1.25, 1])
        with graph:
            st.image(
                png,
                width="stretch",
                alt=f"{class_name(focus)} olasılığına katkılar yanındaki tabloda listeleniyor.",
            )
            st.write(
                "Waterfall grafiğinde kırmızı çubuklar olasılığı artırır, mavi çubuklar azaltır. +0,05 katkı, 5 yüzde puanlık artış demektir."
            )
        with details:
            st.html(
                '<h3>En Etkili Özellikler (Ham Değerler)</h3><table class="impact">'
                "<thead><tr><th>Özellik</th><th>Ham değer</th><th>Katkı</th></tr></thead>"
                f"<tbody>{rows}</tbody></table>"
            )


@st.cache_resource(show_spinner=False)
def global_values(key, stamp):
    b = bundle_for(key)
    sample = explain.scaled_sample(b, test)
    sv = explain.valid_sample(key, b, sample)
    if sv is None and key.endswith("DT"):
        sv = explain.calculate(b["model"], sample)
    return sample, sv


@st.cache_resource(show_spinner=False)
def prepare_cache(key, stamp):
    return subprocess.Popen(
        [sys.executable, "-B", str(ROOT / "explain.py"), key],
        cwd=ROOT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


@st.fragment(run_every=2)
def waiting(key, stamp):
    status = prepare_cache(key, stamp).poll()
    if status is None:
        st.info("300 örneğin açıklamaları arka planda hazırlanıyor. Bu sırada tahmin yapabilirsiniz.")
    elif status == 0:
        st.rerun()
    else:
        st.error("Genel açıklamalar hazırlanamadı. Önbellek klasörünün yazma iznini kontrol edin.")


@st.cache_data(show_spinner=False, max_entries=32)
def global_image(key, stamp, kind, idx):
    sample, sv = global_values(key, stamp)
    return render_plot(kind, sv, sample, idx)


def sample_summary(sample):
    size = len(sample)
    total = len(test)
    items = [
        ("Test kümesi", f"{total:,}".replace(",", ".")),
        ("SHAP örneği", str(size)),
        ("Testteki payı", pct2(size / total)),
        ("Sınıf sayısı", str(len(CLASSES))),
    ]
    st.html(
        '<div class="shap-stats">'
        + "".join(f"<div>{name}<strong>{value}</strong></div>" for name, value in items)
        + "</div>"
    )
    counts = truth.loc[sample.index].value_counts()
    with st.expander("Örneklem nasıl seçildi? · Gerçek sınıf dağılımı", key="sample_info"):
        st.write(
            f"Ekip 3, hesaplama süresini sınırlamak için test kümesinden rastgele {size} kayıt seçti. "
            f"Aynı başlangıç değeri (random_state={explain.SAMPLE_SEED}) her seferinde aynı kayıtları getirir. "
            "Sınıf başına eşit sayıda kayıt seçilmediği için nadir özelliklerin etkisi tam test kümesinden farklı olabilir."
        )
        st.html(
            '<div class="shap-counts">'
            + "".join(f"<div>{class_name(c)}<strong>{int(counts.get(c, 0))}</strong></div>" for c in CLASSES)
            + "</div>"
        )
        if model_key == "A_RF" and model_key in verified_models:
            st.caption(
                f"Ekip 3’ün yerel örneğini görmek için test sıra no {test.index.get_loc(sample.index[0])} "
                f"(CSV Id {int(ids.loc[sample.index[0]])}) ile tahmin yapın. "
                "Yerel açıklamada 2 – Kıvrık Çam sınıfını seçin."
            )
    return counts


def point_details(sample, sv, target):
    # Grafikten nokta konumu tahmin etmek yerine aynı SHAP dizisinin satırlarını eşleştir.
    panel = st.expander("300 kaydı özellik bazında incele", key="point_details",
                        icon=":material/scatter_plot:", on_change="rerun")
    if not panel.open:
        return
    with panel:
        values = sv.values[:, :, target - 1]
        order = np.argsort(-np.abs(values).mean(axis=0))
        feature = st.selectbox("Arazi özelliği", list(sample.columns[order]),
                               format_func=explain.label, key="point_feature")
        label = explain.label(feature)
        st.write(
            f"**{class_name(target)}** olasılığına katkı yatay eksende, **{label}** özelliğinin "
            "ham değeri dikey eksende. Sıra numarasını ve CSV kimliğini görmek için bir noktanın üzerine gelin."
        )
        data = pd.DataFrame({
            "SHAP katkısı": values[:, sample.columns.get_loc(feature)],
            "Ham değer": test.loc[sample.index, feature].to_numpy(),
            "Test sıra no": test.index.get_indexer(sample.index).astype(str),
            "CSV Id": ids.loc[sample.index].astype(str).to_numpy(),
            "Gerçek sınıf": truth.loc[sample.index].map(class_name).to_numpy(),
        })
        st.echarts_chart(
            {
                "animation": False,
                "dataset": {"source": data},
                "tooltip": {"trigger": "item", "confine": True},
                "grid": {"top": 16, "left": 12, "right": 18, "bottom": 46, "containLabel": True},
                "xAxis": {"type": "value", "name": "SHAP katkısı", "nameLocation": "middle",
                          "nameGap": 30, "axisLine": {"onZero": False}},
                "yAxis": {"type": "value", "scale": True, "axisLine": {"onZero": False}},
                "series": [{
                    "type": "scatter", "symbolSize": 9,
                    "itemStyle": {"color": "#62efd0", "opacity": 0.74},
                    "encode": {"x": 0, "y": 1, "tooltip": [2, 3, 4, 1, 0]},
                    "markLine": {"silent": True, "symbol": "none", "label": {"show": False},
                                 "data": [{"xAxis": 0}]},
                }],
            },
            key="feature_plot", height=320,
            alt=f"{len(sample)} kayıtta {label} ile {class_name(target)} olasılığına SHAP katkısı.",
        )
        st.caption("Üst üste gelen noktaları ayrı satırlar halinde görmek için grafiğin veri görünümünü açın.")


def global_panel():
    st.subheader("📊 Model Geneli SHAP Analizi", anchor=False)
    if algo == "KNN":
        st.write(TREE_NOTE)
        return
    st.write(
        "Bu analiz test kümesinden seçilen sabit 300 kaydı kullanır. Yukarıdaki araziyi veya "
        "rastgele seçim filtresini değiştirmek bu kayıtları etkilemez."
    )
    st.button(
        "Grafikleri gizle" if state.global_open else "Genel SHAP grafiklerini göster",
        key="open_global",
        icon=":material/visibility_off:" if state.global_open else ":material/bar_chart:",
        on_click=toggle_global,
    )
    if not state.global_open:
        return
    path = explain.cache_path(model_key)
    stamp = path.stat().st_mtime_ns if path.exists() else 0
    with st.spinner("Genel açıklamalar yükleniyor…"):
        sample, sv = global_values(model_key, stamp)
    if sv is None:
        waiting(model_key, stamp)
        return
    counts = sample_summary(sample)
    left, right = st.columns(2)
    with left:
        st.html("<h3>SHAP Genel Özellik Önemi</h3>")
        st.caption("300 kayıt · 7 sınıfın tamamı")
        top = np.abs(sv.values).mean(axis=0).sum(axis=1).argmax()
        st.image(
            global_image(model_key, stamp, "bar", 0),
            width="stretch",
            alt=f"En yüksek toplam ortalama mutlak katkı {explain.label(sample.columns[top])} özelliğinde.",
        )
        st.write(
            "Her renk bir sınıfın ortalama mutlak katkısını gösterir. Uzun çubuklar "
            "daha güçlü etkiye işaret eder. Katkının yönünü sağdaki dağılımda inceleyebilirsiniz."
        )
    with right:
        st.html("<h3>Sınıf Bazında Dağılım (Beeswarm)</h3>")
        target = st.selectbox(
            "Dağılımı incelenecek sınıf",
            list(CLASSES),
            index=1,
            format_func=class_name,
            key="bee_class",
            label_visibility="collapsed",
        )
        top = np.abs(sv.values[:, :, target - 1]).mean(axis=0).argmax()
        st.image(
            global_image(model_key, stamp, "bee", target - 1),
            width="stretch",
            alt=f"{class_name(target)} için en yüksek ortalama mutlak katkı {explain.label(sample.columns[top])} özelliğinde.",
        )
        st.write(
            f"Gerçek sınıfı **{class_name(target)}** olan **{int(counts.get(target, 0))}** kayıt var. "
            f"Grafik, bu sınıfın olasılığını **{len(sample)} kaydın tamamında** inceler."
        )
        st.caption(
            "Her nokta bir kaydı gösterir. Sıfırın sağı olasılığı artırır, solu azaltır. "
            "Kırmızı yüksek, mavi düşük özellik değerini gösterir."
        )
    point_details(sample, sv, target)


def predict_current():
    # Son satırı oturumda tut. SHAP panelini açmak tahmini tekrarlamasın.
    values = state.new_values if simple else state.raw_values
    signature = (model_key, state.test_pos, tuple(values.items()))
    cached = state.get("last_prediction")
    if cached is not None and cached[0] == signature:
        return cached[1]
    bundle = bundle_for(model_key)
    if state.test_pos is not None:
        frame = test.iloc[[state.test_pos]]
    else:
        frame = pd.DataFrame([values]) if simple else encode(values)
    scaled = transform(bundle, frame)
    result = (frame, scaled, bundle["model"].predict_proba(scaled)[0])
    state.last_prediction = (signature, result)
    return result


def check_water_inputs():
    distance = state.new_values["Euclidean_Distance_To_Hydrology"]
    height = state.new_values["Hydrology_Elevation"]
    low, high = water_distance_range(height, bounds)
    if not low - 1e-9 <= distance <= high + 1e-9:
        st.warning(
            f"Su kaynağı rakımı {fmt(height)} m iken ham ölçüm aralıklarına göre Öklid mesafesi "
            f"{fmt(low)} ile {fmt(high)} m arasında olmalı. Tahmin girdiğiniz değerlerle yapıldı. "
            "Bu aralık dışındaki sonuçları dikkatli yorumlayın."
        )


@st.fragment(key="output")
def output_panel():
    frame = scaled = pred = None
    if state.get("pick_error"):
        st.warning(state.pick_error)
    elif state.get("edited", False):
        st.info("Girdiler değişti. Yeni sonucu görmek için Orman Örtüsünü Tahmin Et düğmesine basın.")
    if state.submitted:
        if simple and abs(state.new_values["Sin_Aspect"]**2 + state.new_values["Cos_Aspect"]**2 - 1) > .0002:
            invalidate()
            st.warning("Sinüs ve kosinüs aynı açıyı göstermiyor. Karelerinin toplamı 1 olmalı. Örneğin 0 ve 1 girebilirsiniz.")
        else:
            try:
                with st.spinner("Tahmin hesaplanıyor…"):
                    frame, scaled, prob = predict_current()
                if simple and state.test_pos is None:
                    check_water_inputs()
                pred = results(prob)
            except FileNotFoundError:
                invalidate()
                st.error("Seçilen modelin dosyası bulunamadı. Model klasörünü kontrol edin veya başka bir model seçin.")
            except Exception:
                logging.exception("Tahmin hatası")
                invalidate()
                st.error("Tahmin oluşturulamadı. Model paketini, ölçekleyiciyi ve girdi değerlerini kontrol edin.")
    with st.container(key="local", gap="small"):
        try:
            local_panel(pred, scaled, frame)
        except Exception:
            logging.exception("Açıklama hazırlanamadı")
            st.error("Açıklama yüklenemedi. Model dosyasını ve SHAP kurulumunu kontrol edin.")


@st.fragment
def global_section():
    with st.container(key="global", gap="small"):
        try:
            global_panel()
        except Exception:
            logging.exception("Genel açıklama hazırlanamadı")
            st.error("Genel açıklama yüklenemedi. Model dosyasını ve SHAP kurulumunu kontrol edin.")


TREE_NOTE = "TreeExplainer yalnızca ağaç tabanlı modellerde çalışır. Açıklamalar için Random Forest veya Decision Tree seçin."

# Windows çizim süreci modülü yeniden yüklerken arayüzü çalıştırmasın.
if __name__ == "__main__":
    st.set_page_config(page_title="Orman Örtüsü Türü Tahmini", page_icon="🌲", layout="wide")
    st.html(style((ROOT / "style.css").stat().st_mtime_ns))
    if sys.version_info[:2] != (3, 13) or sklearn.__version__ != "1.6.1":
        st.error("Python 3.13 ve scikit-learn 1.6.1 gerekiyor. Uygulamayı kendi başlatıcısıyla açın.")
        st.stop()
    try:
        if "algo" not in state:
            _ = pending_model("A_RF")
        raw, test, truth, ids, bounds, defaults = load_data()
    except (OSError, KeyError, ValueError):
        logging.exception("Veri okunamadı")
        st.error("Arazi verileri yüklenemedi. CSV dosyasının konumunu ve sütunlarını kontrol edin.")
        st.stop()
    state.setdefault("raw_values", defaults.copy())
    if "new_values" not in state:
        state.new_values = values_for(state.raw_values)
    for k in ("submitted", "local_open", "global_open"):
        state.setdefault(k, False)
    state.setdefault("test_pos", None)
    state.setdefault("cursor", None)
    verified_models = (
        {key for key in VALIDATION if report_matches(model_path(key), key)}
        if report_matches(DATA, "csv") else set()
    )

    with st.container(key="shell", gap="small"):
        st.html(
            '<div class="panorama"><h1>Orman Örtüsü Türü Tahmini</h1>'
            "<p>Arazi özelliklerini girin, seçtiğiniz model orman örtüsü türünü tahmin etsin.</p></div>"
        )
        left, right = st.columns([1, 3.55], gap="small")
        with left.container(key="model", height="stretch", gap="small"):
            heading("Model Seçimi", "layers")
            algo = st.radio(
                "Model seçimi",
                list(ALGORITHMS),
                format_func=ALGORITHMS.get,
                key="algo",
                label_visibility="collapsed",
                on_change=switch_model,
                width="stretch",
            )
            simple = st.toggle(
                "Sadece 5 yeni özellik ile tahmin et", key="only_five", on_change=switch_mode
            )
            model_key = ("B_" if simple else "A_") + algo
            model_report(model_key)
        _ = pending_model(model_key)
        with right.container(key="terrain", gap="xsmall", height="stretch"):
            input_panel()
        actions()
        output_panel()
        global_section()
