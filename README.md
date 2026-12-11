# Enkaz Link

Enkaz altındaki bir sensörle arama robotu arasındaki temassız (indüktif) enerji ve veri bağlantısının, afet koşullarında hangi noktaya kadar güvenilir kaldığını inceleyen simülasyon. TÜBİTAK 2204-A fizik projesi.

## Kurulum

    pip install -r requirements.txt
    streamlit run app.py

GIF, MP4 ve PNG dışa aktarma için ayrıca `pip install -r requirements-ekstra.txt`. Testler: `python -m pytest -q`.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `fizik.py` | Neumann integraliyle M ve k, Q'ya bağlı verim, SNR ve BER, senaryolar, enkaz yüzeyi, rota, Biot-Savart alanı |
| `hipotez.py` | H1-H5 hipotezlerinin simülasyonla sınanması |
| `sahne.py` | Plotly ile 3B sahne, paletli robot, animasyon, karşılaştırma |
| `alan_gorsel.py` | Alan kesiti ve güvenilirlik hacmi |
| `gorsel.py` | Hipotez grafikleri |
| `threejs.py` | Three.js sinematik sahne |
| `disa_aktar.py` | HTML, PNG, GIF, MP4 çıktısı |
| `app.py` | Streamlit arayüzü |
| `test_fizik.py` | Testler |

## Arayüz

- Kenar çubuğundaki "Enkaz haritası ve metal" menüsünden alan boyutu, metal kirlilik seviyesi, ana yığın yüksekliği ve genişliği, çevre tepeleri, çukurlar, pürüz, parça yoğunluğu ve enkaz tohumu değiştirilir. Sahne, rota ve bağlantı hesabı buna göre yeniden kurulur.
- Görsel kalite Hızlı, Dengeli ve Maksimum olarak seçilir. Kamera: genel, takip, üstten, yandan, sinematik uçuş.
- Senaryo efektleri: deprem tozu ve sarsıntısı, sel suyu, yangın kıvılcım ve dumanı.
- Sekmeler: saha animasyonu, karşılaştırmalı animasyon, sinematik 3B, manyetik alan, zaman serisi, güvenilirlik haritaları, senaryo karşılaştırması, hipotez testleri, teori.
- Sinematik 3B sekmesi Three.js'i CDN'den yükler, internet gerekir.

## Model

- Bobin çifti Neumann integraliyle çözülür; mesafe, yanal kayma ve eğim aynı hesapta yer alır.
- Verim: `η = k²Q₁Q₂ / (1 + √(1 + k²Q₁Q₂))²`
- Güvenilirlik SNR'dan BER'e bağlanır. BER ≤ 1e-4 ve alınan güç sensörün ihtiyacını karşılıyorsa güvenli, BER > 1e-2 ise kopuk sayılır.
- Afet etkileri: metal ve donatı, ortam iletkenliği, sıcaklık, konum ve eğim titreşimi, artçı sarsıntı, elektromanyetik gürültü.

## Sınırlar

Metal ve donatı katsayıları (`1/(1+3m)`, `1-0,35m`) deneysel ölçümle ayarlanmalıdır. Toz kHz bandında manyetik alanı etkilemediği için modele alınmadı. Çamurun iletkenliği 100 kHz'de küçük etki yapar, frekans arttıkça belirginleşir.
