# Orman Örtüsü Türü Tahmini

Bu klasörde PowerShell açıp `./Baslat.ps1` çalıştırın. Tarayıcıda [uygulamayı açın](http://127.0.0.1:8501). Durdurmak için terminalde Ctrl+C kullanın.

Başlatıcı yalnızca bu klasördeki Python 3.13 sanal ortamını kullanır. Betik çalıştırma kısıtlıysa bu dizinde doğrudan şu komutu kullanabilirsiniz.

```powershell
& "./.venv/Scripts/python.exe" -B -m streamlit run app.py --server.port 8501
```

## Yeni bilgisayarda kurulum

Uygulama kendi sanal ortamını kullanır. Proje kökünde Ekip 1’in CSV dosyasının ve Ekip 2’nin `yeni` klasöründeki altı paketin göreli yollarını koruyun. Yeni bilgisayarda `.venv` klasörünü kopyalamadan Python 3.13 ile `Ekip_4_Arayüz` içinde oluşturun.

```powershell
py -3.13 -m venv .venv
& "./.venv/Scripts/python.exe" -m pip install -r requirements.txt
& "./.venv/Scripts/python.exe" -B verify.py
```

## Düğmeleri kontrol etme

1. Tam özelliklerle Random Forest seçiliyken “Orman Örtüsünü Tahmin Et” düğmesine basın. Sonuç bölümünde model adı ve yedi sınıfın olasılıkları görünür.
2. “Test Verisinden Seç” düğmesine basın. Yeni kaydın test sırası ve CSV kimliği gerçek değerin altında görünür.
3. “Sıra No” ile 0 ve 1 kayıtlarını deneyin. İlkinde kırmızı, ikincisinde yeşil karşılaştırma görünür.
4. “Liste” düğmesiyle test sırasına göre dizilmiş 2.268 kaydı açın. Sıra numarası tam eşleşir. Sınıf adının bir bölümüyle, Türkçe karakter kullanmadan da arayabilirsiniz. Örneğin “sari cam” 324 kaydı bulur. Gerçek sınıf, yaban hayatı alanı, rakım ve eğim filtrelerini birlikte kullanabilirsiniz. Başlığa tıklayarak sıralamayı değiştirin. “Filtreleri temizle” tüm kayıtları geri getirir.
   - 188’i arayıp satırdaki “Seç” düğmesine basın. Liste kapanır ve kayıt seçili modelle tahmin edilir. Sonuçta test sırası 188 ve CSV Id 2379 görünür. CSV Id yalnızca bilgi amaçlıdır.
   - Seçim “Sıra No” moduna geçer. “Önceki” ve “Sonraki” düğmeleri tüm test kümesinde test sırasına göre çalışır. Listeyi yeniden açtığınızda son aramanız ve filtreleriniz aynı oturumda korunur.
5. “Rastgele” modunda bir gerçek sınıf seçin. Başlıkta uygun kayıt sayısı görünür. “Test Verisinden Seç”, “Önceki” ve “Sonraki” artık bu sınıftaki kayıtları kullanır. Gezinme test sırasına göre yapılır. Rastgele seçimde arka arkaya aynı kayıt çekilmez. “Tüm sınıflar” veya “Sıra No” ile tüm test kümesine dönebilirsiniz. Filtreyi değiştirmek kendi başına yeni tahmin üretmez.
6. Beş özellik modunda sinüs ve kosinüsün kareleri toplamı 1 olmalıdır. Bu kontrol tahmin istendiğinde uygulanır. Su kaynağı rakımı ile Öklid mesafesi ham giriş sınırlarıyla bağdaşmıyorsa uyarı gösterilir. Değerler değiştirilmeden model çalışır.
7. “Sıra No” ile 711’i seçin. Beş özellikli Random Forest tahmininde 6 – Duglas Göknarı görülür. Değerler 10 ondalık basamakla gösterilir. Kayıt yüklenince hesaplamada tam hassasiyet korunur.

## Arayüz doğrulaması

İsteğe bağlı `verify_ui.py` testi için `Ekip_4_Arayüz` klasöründe ayrı bir yerel test sunucusu açın. Normal çalıştırmada test API'si kapalıdır.

```powershell
& "./.venv/Scripts/python.exe" -B -m streamlit run app.py --server.address 127.0.0.1 --server.port 8765 --server.enableAgentApi true
```

İkinci terminalde aynı klasörde `& "./.venv/Scripts/python.exe" -B -X utf8 verify_ui.py` çalıştırın. Betik altı model ve özellik kombinasyonunda test ile manuel tahmin olasılıklarını karşılaştırır. Kayıt arama, hatalı giriş, yedi sınıfta gezinme ve bir oturumda SHAP grafiği açılırken başka bir oturumda tahmin yapılmasını da sınar. Tarayıcıdaki çizim ve tıklama sürelerini ölçmez. İşiniz bitince test sunucusunu Ctrl+C ile kapatın.

## İşleyiş

- Seçilen model arka planda yüklenir. İlk yükleme tamamlanmadan tahmin istenirse işlem modelin hazır olmasını bekler. Random Forest tek kayıt için bellekte tek iş parçacığıyla çalışır. Model dosyalarına yazılmaz.
- SHAP grafiklerini tek bir ayrı Python süreci çizer. Böylece bir oturum yenilendiğinde diğerinin grafiği kapanmaz. İlk grafikte süreç hazırlanırken kısa bir bekleme olabilir.
- Başlık ve topoğrafya görselleri `art.py` çizimlerinin önceden oluşturulmuş WebP çıktılarıdır. `static` ve `.streamlit` klasörleri uygulamayla birlikte taşınmalıdır.
- CSV ve altı hazır model kardeş proje klasörlerindeki konumlarından okunur. scikit-learn 1.6.1 gerekir. Eğitim yapılmaz.
- Ekip 2’nin `yeni` paketleri `model`, `scaler` ve `sutunlar` içerir. Ekip 3’ün `yeni/Final_model.py` dosyası ayrıca `X_test` içeren bir paket üretir. Uygulama bu eğitim betiğini çalıştırmaz. Ekip 1’in CSV dosyasından aynı özellikleri üretir ve sınıf oranlarını koruyarak, iki adımda da `random_state=42` ile %70 eğitim, %15 doğrulama ve %15 test ayrımını yeniden oluşturur. Böylece aynı 2.268 test kaydı Ekip 2’nin hazır ölçekleyicisiyle kullanılabilir.
- On ölçüm ve iki seçimin dönüşümü 56 sütun üretir. Anahtar açıldığında beş türetilmiş özellik kullanılır. Manuel düzenlenen beş değer mod değişiminde korunur. Ham ölçümleri değiştirince veya bir test satırı seçince yeniden hesaplanır. Beş değerden özgün on ölçümü tekil olarak geri çıkarmak mümkün olmadığından ham girişler ayrıca saklanır.
- Test sırası 0 ile 2267 arasındadır. İlk model ve tam özelliklerle 0 numaralı kayıt yanlış, 1 numaralı kayıt doğru tahmin örneğidir. Girdiler değiştiğinde sonuç temizlenir.
- SHAP tablosu ölçekleyici çıkış sırasına göre ham değerleri eşler. Ağaç tabanlı modellerde genel analiz aynı 300 test örneğine dayanır. İki Random Forest önbelleği de Uygulama içinde bulunur. Uygulama kayıtları, sütun sırasını ve SHAP toplamlarını modele göre doğrular. Dosya eksikse arka plan süreci `Ekip_4_Arayüz/cache` içinde üretir. KNN için ağaç açıklaması yoktur.
- `verify.py` Ekip 2’nin altı doğrulama sonucunu, final test sonucunu, veri dönüşümünü, olasılıkları, sınıf sırasını ve SHAP toplamlarını kontrol eder. Beş özellikli üç modelde 2.268 kaydın ekrandaki hassasiyetle yeniden girilmesini de sınar.

## Sunum için kontrol noktaları

- **Model başarısı** bölümünde Ekip 2’nin `model_egitimi_ablasyon_v3 (1).ipynb` dosyasının 3. ve 4. bölümlerinde yayımlanan doğruluk ve makro F1 değerleri bulunur. Model seçimi doğrulama kümesine dayanır. Test sonucu yalnızca final modeline aittir. Puanlar dört ondalık hassasiyetle `terrain.py` içinde tutulur. Uygulama dosyaların SHA-256 özetlerini doğrulanmış sürümlerle karşılaştırır. CSV eşleşmezse tüm puanları, bir model eşleşmezse o modelin puanlarını gizler. Dosya değişiminden sonra bellekteki verilerin yenilenmesi için uygulamayı yeniden başlatın. Yeni sürüme ait puanlar Ekip 2’nin raporuyla kontrol edilmeden yayımlanmamalıdır.
- **Yerel SHAP** için Ekip 3’ün raporundaki örneği görmek üzere 56 girdili Random Forest, test sıra no 188 (CSV Id 2379) ve incelenecek sınıf 2 seçilir. Başlangıç %14,28, nihai olasılık %0,00 olur. Tabloda ölçekleme öncesindeki değerler gösterilir.
- **Genel SHAP** için Ekip 3’ün `SHAP_Analizi.py` kodundaki gibi test kümesi ölçeklenir, ardından 300 kayıt `random_state=42` ile seçilir. Bar grafiği tüm sınıfları özetler. Beeswarm, seçilen sınıfın çıktısını gerçek etikete göre eleme yapmadan 300 kayıtta gösterir. Ek nokta grafiği aynı SHAP değerlerini test sırası ve CSV kimliğiyle eşleştirir. Ekip 3’ün raporu 56 özellikli Random Forest içindir. Uygulama aynı yöntemi diğer ağaç modellerinde de incelemeye imkân verir.
