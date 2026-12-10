# Enkaz Link

Enkaz altındaki bir sensör ile arama robotu arasındaki temassız (indüktif) enerji ve veri bağlantısının,
afet koşullarında hangi noktaya kadar güvenilir kaldığını inceleyen fizik simülasyonu. TÜBİTAK 2204-A fizik projesi.

## Çalıştırma

    pip install -r requirements.txt
    pip install -r requirements-ekstra.txt   # isteğe bağlı: PNG, GIF, MP4 dışa aktarma
    streamlit run app.py

Testler: `python -m pytest -q`

## Dosyalar

| Dosya | Görev |
|---|---|
| `fizik.py` | Neumann integrali ile M ve k, Q'ya bağlı verim, SNR/BER, afet senaryoları, rota ve zaman serisi, haritalar, Monte Carlo |
| `sahne.py` | 3B enkaz sahnesi (üç görsel kalite), robot ve bobin ağları, alan çizgileri, metal kirişler, kapsama haritası, takip kamerası, kare kare animasyon |
| `alan_gorsel.py` | Biot–Savart manyetik alan kesiti ve 3B güvenilirlik hacmi (güvenli ve kopma kabukları) |
| `threejs.py` | Three.js sinematik sahne: gölge, bloom, PBR malzeme, kamera modları, PNG ve WebM kaydı |
| `disa_aktar.py` | Bağımsız HTML, PNG kare, GIF ve MP4 dışa aktarma |
| `gorsel.py` | Hipotez göstergeleri ve her hipotez için çok panelli grafikler |
| `hipotez.py` | H1–H5 hipotezlerinin simülasyonla otomatik sınanması ve rapor metni |
| `app.py` | Streamlit arayüzü (9 sekme) |
| `test_fizik.py` | Dipol limiti, simetri, monotonluk ve senaryo sıralaması testleri |

## Arayüz özellikleri

- Enkaz alanı 3 × 3 m ile 8 × 8 m arası ayarlanır; `Rastgele` düğmesi yeni bir enkaz düzeni (tepeler, pürüz, parça dağılımı) üretir, aynı tohum aynı düzeni verir.
- Metal kirlilik seviyesi (Yok, Düşük, Orta, Yüksek, Çok yüksek) hem Q ve kuplaj kaybını hem sahnedeki donatı ve kiriş sayısını belirler.
- Görsel kalite: Hızlı, Dengeli, Maksimum. Maksimum; yüksek çözünürlüklü zemin, ayrıntılı bobinler, yoğun alan çizgileri ve sensör dalga halkalarını açar.
- Güvenilirlik haritası katmanı, robot yüzeyin her noktasında olsaydı bağlantı durumunun ne olacağını zemine boyar.

- Kamera: Genel, Robotu takip et, Üstten, Yandan, Sinematik uçuş.
- Senaryo efektleri: deprem tozu ve kamera sarsıntısı, sel suyu (dalgalı yüzey), yangın kıvılcım ve dumanı.
- Karşılaştırmalı animasyon: iki senaryo aynı enkaz ve rotada yan yana, eş zamanlı oynar.
- Manyetik alan sekmesi: seçilen anda düşey kesitte |B| haritası ve alan çizgileri, 3B güvenilirlik hacmi.
- Sinematik 3B sekmesi Three.js'i CDN'den yükler (internet gerekir).

## Model özeti

- Bobin çifti: mesafe, yanal kayma ve eğim tek Neumann integralinde birlikte hesaplanır.
- Verim: `η = k²Q₁Q₂ / (1 + √(1 + k²Q₁Q₂))²`
- Güvenilirlik: SNR'dan BER; BER ≤ 1e-4 ve alınan güç ≥ sensör gereksinimi ise güvenli, BER > 1e-2 ise kopuk.
- Afet etkileri: metal/donatı, ortam iletkenliği, sıcaklık, konum/eğim titreşimi, artçı sarsıntı, EMI.

## Dürüst sınırlar

Metal/donatı katsayıları (`1/(1+3m)`, `1−0,35m`) ampiriktir ve prototip ölçümüyle kalibre edilmelidir.
Toz kHz bandında manyetik alanı ölçülebilir ölçüde etkilemediği için modele alınmamıştır.
Çamur iletkenliği 100 kHz'de küçük etki yapar; frekans artırıldığında etki belirginleşir.
