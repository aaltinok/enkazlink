"""Hipotezlerin simülasyonla sınanması."""
from dataclasses import dataclass, field, replace

import numpy as np

import fizik as fz


@dataclass
class Sonuc:
    kod: str
    baslik: str
    hipotez: str
    olcut: str
    olculen: str
    destek: bool
    veri: dict = field(default_factory=dict)
    metrik: tuple = None


def _ilk_asan(d, ber, esik):
    i = np.flatnonzero(ber > esik)
    return d[i[0]] if len(i) else None


def h1_kirilma(sis, sen):
    d = np.linspace(0.08, 1.6, 400)
    r = fz.eksenel_tarama(sis, sen, d)
    d1, d2 = _ilk_asan(d, r["ber"], fz.BER_GUVENLI), _ilk_asan(d, r["ber"], fz.BER_RISKLI)
    a = sis.robot.yaricap
    uzak = (d >= 4 * a) & (d <= 8 * a)
    m = r["k"] * np.sqrt(sis.robot.induktans * sis.sensor.induktans)
    egim = np.polyfit(np.log(d[uzak]), np.log(m[uzak]), 1)[0]
    if d1 is None or d2 is None:
        return Sonuc("H1", "Eşik davranışı", "Güvenilirlik kademeli değil, dar bir uzaklık aralığında kaybolur.",
                     "Güvenli ile kopuk arasındaki geçiş, menzilin %25'inden dar", "Geçiş taranan aralıkta bulunamadı", False)
    genislik = (d2 - d1) / d1
    return Sonuc("H1", "Eşik davranışı",
                 "Güvenilirlik kademeli değil, dar bir uzaklık aralığında kaybolur (M ∝ 1/d³).",
                 "Güvenli (BER ≤ 10⁻⁴) ile kopuk (BER > 10⁻²) arası, güvenli menzilin %25'inden dar",
                 f"Veri bağlantısı güvenli menzili {100 * d1:.0f} cm, kopma {100 * d2:.0f} cm. Geçiş bandı menzilin %{100 * genislik:.0f}'i. "
                 f"Uzak alanda M ∝ d^{egim:.2f}.",
                 genislik < 0.25, dict(d=d, ber=r["ber"], m=m, d1=d1, d2=d2, egim=egim),
                 metrik=(100 * genislik, 25.0, "az", "%"))


def h2_geometri(sis, sen):
    egimler = np.arange(0, 76, 15)
    kaymalar = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    me = np.array([fz.menzil(sis, sen, egim=e) for e in egimler])
    mk = np.array([fz.menzil(sis, sen, kayma=k) for k in kaymalar])
    azalan = lambda m: bool(np.all(np.diff(m) <= 1e-9))
    hizlanan = (me[-2] - me[-1] + me[-3] - me[-2]) > (me[0] - me[1] + me[1] - me[2])
    izgara = np.array([[fz.menzil(sis, sen, egim=e, kayma=k) for k in kaymalar] for e in egimler])
    hizlanma = (me[-3] - me[-1]) / max(me[0] - me[2], 1e-9)
    kayip_e, kayip_k = 100 * (1 - me[-1] / me[0]), 100 * (1 - mk[-1] / mk[0])
    return Sonuc("H2", "Geometri",
                 "Eğim ve yanal kayma menzili tek başına daraltır; eğimde kayıp hızlanarak büyür.",
                 "Menzil her iki eksende azalan; eğimde son iki adım kaybı ilk iki adımınkinden büyük",
                 f"{egimler[-1]}° eğimde menzil %{kayip_e:.0f}, {100 * kaymalar[-1]:.0f} cm kaymada %{kayip_k:.0f} azalıyor.",
                 azalan(me) and azalan(mk) and bool(hizlanan),
                 dict(egim=egimler, menzil_e=me, kayma=kaymalar, menzil_k=mk, izgara=izgara),
                 metrik=(hizlanma, 1.0, "cok", "×"))


def h3_siralama(sis):
    beklenen = ["Referans", "Sel", "Yangın", "Deprem"]
    m = {ad: fz.menzil(sis, s) for ad, s in fz.SENARYOLAR.items()}
    gercek = sorted(m, key=m.get, reverse=True)
    d = np.linspace(0.08, 1.2, 120)
    egriler = {ad: fz.eksenel_tarama(sis, s, d)["ber"] for ad, s in fz.SENARYOLAR.items()}
    cift = [(a, b) for i, a in enumerate(beklenen) for b in beklenen[i + 1:]]
    dogru = 100 * np.mean([m[a] > m[b] for a, b in cift])
    return Sonuc("H3", "Afet sıralaması",
                 "Aynı donanım ve rotada menzil sıralaması Referans > Sel > Yangın > Deprem olur.",
                 "Sıralama beklenenle aynı",
                 "Sonuç: " + " > ".join(f"{a} ({100 * m[a]:.0f} cm)" for a in gercek),
                 gercek == beklenen, dict(menzil=m, d=d, egriler=egriler),
                 metrik=(dogru, 100.0, "cok", "%"))


def h4_frekans(sis, sen_taban):
    f = np.logspace(np.log10(10e3), np.log10(1e7), 60)
    sigmalar = [0.2, 0.8, 3.2]
    optimum, egriler = [], {}
    for s in sigmalar:
        sen = replace(sen_taban, iletkenlik=s)
        snr = np.array([fz.eksenel_tarama(replace(sis, frekans=x), sen, np.array([0.5]))["snr_db"][0] for x in f])
        egriler[s] = snr
        optimum.append(f[np.argmax(snr)])
    azalan = all(optimum[i] > optimum[i + 1] for i in range(len(optimum) - 1))
    sg = np.logspace(np.log10(0.05), np.log10(5), 14)
    izgara = np.array([[fz.eksenel_tarama(replace(sis, frekans=x), replace(sen_taban, iletkenlik=g_), np.array([0.5]))["snr_db"][0]
                        for x in f] for g_ in sg])
    return Sonuc("H4", "Frekans",
                 "Optimum frekans ortamın iletkenliğiyle kayar: iletkenlik arttıkça düşer.",
                 "Üç iletkenlik değerinde (0,2 / 0,8 / 3,2 S/m) en iyi frekans kesin azalan",
                 "En iyi frekans: " + ", ".join(f"σ={s}: {x / 1e3:.0f} kHz" for s, x in zip(sigmalar, optimum))
                 + ". Sınır: 0,5 m uzaklık, model kuazi-statik.",
                 azalan, dict(f=f, egriler=egriler, optimum=optimum, sg=sg, izgara=izgara),
                 metrik=(optimum[0] / optimum[-1], 1.0, "cok", "×"))


def h5_adaptif(sis, sen, n_kosu=10, sure=60.0, egim=20.0, alan=2.0, enkaz=None):
    temel, adapt, yol = [], [], []
    ornek = None
    for tohum in range(n_kosu):
        yor = fz.yorunge(sen, sure, 0.25, tohum, egim, alan, enkaz=enkaz)
        ad_yor = fz.adaptif_yorunge(sis, sen, yor)
        t0, t1 = fz.zaman_serisi(sis, sen, yor), fz.zaman_serisi(sis, sen, ad_yor)
        temel.append(fz.ozet(t0, sis)["guvenilir_yuzde"])
        adapt.append(fz.ozet(t1, sis)["guvenilir_yuzde"])
        uz = lambda y: np.linalg.norm(np.diff(y["konum"][:, :2], axis=0), axis=1).sum()
        yol.append(100 * (1 - uz(ad_yor) / uz(yor)))
        if tohum == 0:
            ornek = dict(t=yor["t"], xy0=yor["konum"][:, :2], d0=t0["durum"], xy1=ad_yor["konum"][:, :2], d1=t1["durum"])
    temel, adapt = np.array(temel), np.array(adapt)
    fark = adapt - temel
    iyi = 100 * float(np.mean(fark > 0))
    return Sonuc("H5", "Kilitlenen rota",
                 "Sinyal gücü düşmeye başlayınca en iyi konuma kilitlenen robot, güvenilir bağlantı süresini artırır.",
                 f"{n_kosu} koşunun en az %80'inde iyileşme ve ortalama fark > 0",
                 f"Güvenilir süre %{temel.mean():.1f} değerinden %{adapt.mean():.1f} değerine çıktı (ortalama +{fark.mean():.1f} puan); "
                 f"koşuların %{iyi:.0f}'inde iyileşme. Bedeli: robot kilitlendikten sonra taramayı bırakıyor, kat edilen yol ortalama "
                 f"%{np.mean(yol):.0f} kısalıyor.",
                 bool(fark.mean() > 0 and iyi >= 80), dict(temel=temel, adapt=adapt, ornek=ornek),
                 metrik=(iyi, 80.0, "cok", "%"))


def tumunu_sina(sis, sen, n_kosu=10, sure=60.0, egim=20.0, alan=2.0, enkaz=None):
    return [h1_kirilma(sis, sen), h2_geometri(sis, sen), h3_siralama(sis), h4_frekans(sis, sen),
            h5_adaptif(sis, sen, n_kosu, sure, egim, alan, enkaz)]


def rapor_metni(sonuclar, sen_ad):
    satir = [f"# Hipotez testi sonuçları ({sen_ad} senaryosu)", ""]
    for s in sonuclar:
        satir += [f"## {s.kod} – {s.baslik}: {'DESTEKLENDİ' if s.destek else 'REDDEDİLDİ'}",
                  f"- Hipotez: {s.hipotez}", f"- Ölçüt: {s.olcut}", f"- Ölçülen: {s.olculen}", ""]
    return "\n".join(satir)
