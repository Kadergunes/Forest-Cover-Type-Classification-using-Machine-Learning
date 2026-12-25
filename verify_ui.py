"""8765'teki ayrı Streamlit test sunucusunda kullanıcı oturumlarını sınar."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from terrain import ALGORITHMS, DERIVED, INPUT_DECIMALS, class_name, dataset, from_record


def new_session():
    url = "http://127.0.0.1:8765/_stcore/agent/interact"
    session = None

    def interact(button=None, **values):
        nonlocal session
        body = {}
        if session:
            body["session_id"] = session
        if values:
            body["widget_state"] = values
        if button:
            body["trigger"] = {"key": button}
        request = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urlopen(request, timeout=30) as response:
            data = json.load(response)
        assert data["status"] == "ready", data["status"]
        session = data["session_id"]
        page = json.dumps(data["tree"], ensure_ascii=False)
        assert '"type": "error"' not in page, (button, values)
        return page

    return interact


def verify_ui():
    interact = new_session()

    def bars(page):
        widths = re.findall(r"width:([0-9.]+)%", page)
        assert len(widths) == 7, "Yedi olasılık bekleniyor."
        return widths

    def widget(page, key):
        def walk(nodes):
            for item in nodes:
                yield item
                yield from walk(item.get("children", []))

        tree = json.loads(page)
        return next(w for w in walk(tree if isinstance(tree, list) else [tree]) if w.get("key") == key)

    raw, test, truth, ids = dataset(include_ids=True)
    first = interact()
    assert "86,02" in first and "85,45" in first and "0,8516" in first
    bars(interact("predict"))
    interact(pick="Sıra No")
    for simple in (False, True):
        interact(only_five=simple)
        for algorithm in ALGORITHMS.values():
            interact(algo=algorithm)
            for pos in (0, 1, 711, len(test) - 1):
                result = interact("test", seq=str(pos))
                assert f"Test sıra no {pos} · CSV Id {ids.iloc[pos]}" in result
                manual = interact("predict")
                assert "Gerçek Değer" not in manual
                assert bars(result) == bars(manual), (algorithm, simple, pos)
            if simple:
                for pos in (138, 307, 711, 869, 1030, 1457, 1531, 2056):
                    result = interact("test", seq=str(pos))
                    fields = {}
                    for feature in DERIVED:
                        key = "d_" + feature
                        field = widget(result, key)
                        fmt = field["props"]["format"]
                        assert fmt == f"%.{INPUT_DECIMALS}f"
                        fields[key] = float(fmt % field["value"])
                    manual = interact("predict", **fields)
                    assert bars(result) == bars(manual), (algorithm, pos)
            print(algorithm, "5" if simple else "56", "girdi OK")

    invalid = interact("test", seq=str(len(test)))
    assert '"type": "warning"' in invalid and "species-box" not in invalid
    assert '"type": "warning"' not in interact(d_Hydrology_Elevation=1600.0)
    water = interact("predict", d_Euclidean_Distance_To_Hydrology=0.0, d_Sin_Aspect=0., d_Cos_Aspect=1.)
    assert "ham ölçüm aralıklarına göre" in water and "263 ile" in water
    bars(water)
    normal = interact("predict", d_Hydrology_Elevation=2700.0)
    assert "ham ölçüm aralıklarına göre" not in normal
    bars(normal)
    invalid_angle = interact("predict", d_Cos_Aspect=0.)
    assert "Sinüs ve kosinüs aynı" in invalid_angle and "species-box" not in invalid_angle
    assert "CSV Id" not in widget(first, "pick")["props"]["options"]
    listing = interact("open_list")
    data = widget(listing, "list_table")["data"]
    assert data["row_count"] == len(test)
    assert all(row[1] == i for i, row in enumerate(data["preview"]["rows"]))
    for label in range(1, 8):
        filtered = interact(list_class=class_name(label))
        data = widget(filtered, "list_table")["data"]
        assert data["row_count"] == 324
        assert all(row[2] == class_name(label) for row in data["preview"]["rows"])
    interact("list_reset")
    assert widget(interact(list_search="sari cam"), "list_table")["data"]["row_count"] == 324
    single = interact(list_search="188", list_area="Alan 4", list_class=class_name(3),
                      list_height=[2100, 2200], list_slope=[20, 30])
    data = widget(single, "list_table")["data"]
    assert data["row_count"] == 1 and data["preview"]["rows"][0][1:5] == [188, class_name(3), 2116, 25]
    assert "Eşleşen kayıt yok" in interact(list_area="Alan 1")
    assert widget(interact("list_reset"), "list_table")["data"]["row_count"] == len(test)
    for pos in (0, 711, len(test) - 1):
        data = widget(interact(list_search=str(pos)), "list_table")["data"]
        assert data["row_count"] == 1 and data["preview"]["rows"][0][1] == pos
    print("Liste sırası, arama, yedi sınıf, birleşik filtreler ve temizleme OK")
    interact()
    interact(only_five=False)
    assert '"type": "warning"' in interact("test", seq="999999")
    assert '"type": "warning"' not in interact(f_Elevation=1901)
    assert "Test sıra no 0 ·" in interact("test", seq="0")
    assert "Test sıra no 1 ·" in interact("next")
    assert "Test sıra no 0 ·" in interact("prev")
    interact(pick="Rastgele")
    for label in range(1, 8):
        positions = [i for i, c in enumerate(truth) if c == label]
        interact(pick="Sıra No")
        interact("test", seq=str(positions[0]))
        interact(pick="Rastgele")
        filtered = interact(filter_class=class_name(label))
        assert "324 / 2.268 kayıt" in filtered
        assert widget(filtered, "prev")["props"]["disabled"]
        assert f"Test sıra no {positions[1]} ·" in interact("next")
        assert f"Test sıra no {positions[0]} ·" in interact("prev")
        interact(pick="Sıra No")
        interact("test", seq=str(positions[-1]))
        interact(pick="Rastgele")
        assert widget(interact(filter_class=class_name(label)), "next")["props"]["disabled"]
        assert f"Test sıra no {positions[-2]} ·" in interact("prev")
    last = None
    for _ in range(5):
        result = interact("test", filter_class="7 – Bodur Dağ Örtüsü")
        assert "Gerçek Değer</small><strong>7" in result
        match = re.search(r"Test sıra no (\d+)", result)
        assert match and match[1] != last
        last = match[1]
    elevation = from_record(raw.loc[test.index[int(last)]])["Elevation"]
    assert "species-box" not in interact(f_Elevation=2700 if elevation != 2700 else 2701)
    bars(interact("predict"))
    print("Geçersiz giriş, kayıt arama, gezinme, sınıf filtresi ve manuel düzenleme OK")

    interact(algo="Random Forest")
    interact(pick="Sıra No")
    assert "CSV Id 2379" in interact("test", seq="188")

    def other_predictions():
        other = new_session()
        other()
        for _ in range(12):
            bars(other("test"))
            bars(other("predict"))

    # Başka bir oturumda tahmin yapılırken yerel grafikler de üretilebilmeli.
    with ThreadPoolExecutor(max_workers=1) as worker:
        second = worker.submit(other_predictions)
        assert "başlangıç olasılığı" in interact("explain")
        local = interact(focus_class="2 – Kıvrık Çam")
        second.result()
    assert "%14,28" in local and "%0,00" in local
    edited = interact(f_Elevation=2700)
    assert "Girdiler değişti" in edited and "species-box" not in edited
    assert "Girdiler değişti" not in interact("predict")
    summary = interact("open_global")
    assert "%13,23" in summary and "**49** kayıt" in summary and "300 kaydın tamamında" in summary
    interact(pick="Rastgele")
    filtered = interact(filter_class=class_name(7))
    assert "**49** kayıt" in filtered and "300 kaydın tamamında" in filtered
    points = interact(point_details=True)
    assert '"row_count": 300' in points and '"188", "2379"' in points
    changed = interact(bee_class="3 – Sarı Çam")
    assert "**46** kayıt" in changed and '"row_count": 300' in changed
    water = interact(point_feature="Su kaynağı rakımı")
    assert "300 kayıtta Su kaynağı rakımı" in water
    assert "TreeExplainer" in interact(algo="KNN")
    print("Ekip 3 örneği, düzenleme uyarısı, genel SHAP ve etkileşimli grafik OK")


if __name__ == "__main__":
    verify_ui()
