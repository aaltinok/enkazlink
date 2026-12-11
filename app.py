import random
from dataclasses import replace

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import fizik as fz
import disa_aktar
import hipotez as hp
import threejs
from alan_gorsel import hacim_figuru, kesit_figuru
from gorsel import gostergeler, hipotez_grafikleri
from sahne import KALITE, KAMERALAR, RENK, karsilastirma_figuru, sahne_figuru

st.set_page_config(page_title="Enkaz Link", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500&family=Barlow+Condensed:wght@600;700&display=swap');
html, body, [class*="css"] { font-family: 'Barlow', sans-serif; }
h1, h2, h3 { font-family: 'Barlow Condensed', sans-serif; letter-spacing: .01em; }
h1 { font-size: 2.6rem !important; margin-bottom: 0; }
.alt { color: #a39887; margin: 0 0 1.2rem 0; max-width: 60rem; }
[data-testid="stMetricValue"] { font-family: 'Barlow Condensed', sans-serif; font-size: 2rem; }
.hk { background:#1d2125; border-left:6px solid; border-radius:6px; padding:14px 18px; margin:18px 0 6px 0; }
.hk p { margin:.35rem 0 0 0; }
.hk .alt2 { color:#a39887; font-size:.92rem; }
.hk .olc { color:#f2efe8; }
.rozet { padding:2px 10px; border-radius:999px; font-size:.85rem; font-weight:500; margin-right:8px; }
.ozet { background:#1d2125; border-radius:8px; padding:16px 20px; margin:14px 0 4px 0; }
.ozet .buyuk { font-family:'Barlow Condensed',sans-serif; font-size:3rem; font-weight:700; margin-right:12px; }
[data-testid="stMetric"] { background:#1d2125; border-radius:8px; padding:10px 14px; border-left:4px solid #c47a3d; }
.cipler span { display:inline-block; background:#1d2125; border:1px solid #2f343a; border-radius:999px; padding:3px 12px; margin:0 8px 10px 0; font-size:.9rem; color:#c9c2b4; }
.chip { display:inline-block; padding:4px 14px; margin:10px 8px 0 0; border-radius:6px; font-weight:600; }
</style>""", unsafe_allow_html=True)

GRAF = dict(paper_bgcolor="#14171a", plot_bgcolor="#1a1d21", font=dict(color="#c9c2b4"),
            margin=dict(l=50, r=20, t=30, b=40))
DURUM_RENK = [[0, RENK[0]], [0.33, RENK[0]], [0.34, RENK[1]], [0.66, RENK[1]], [0.67, RENK[2]], [1, RENK[2]]]


def enkaz_kur(k, alan):
    return fz.enkaz_uret(k[0], alan, *k[1:])


def sistem_kur(ra, rn, sa, sn, f_khz, akim):
    return fz.Sistem(fz.Bobin(ra / 100, rn), fz.Bobin(sa / 100, sn), f_khz * 1e3, akim)


@st.cache_data(show_spinner="Simülasyon hesaplanıyor…")
def calistir(sen, sis_arg, tohum, sure, egim, alan, enkaz_k):
    sis = sistem_kur(*sis_arg)
    yor = fz.yorunge(sen, sure, 0.1, tohum, egim, alan, enkaz=enkaz_kur(enkaz_k, alan))
    ts = fz.zaman_serisi(sis, sen, yor)
    return yor, ts, fz.ozet(ts, sis)


@st.cache_data(show_spinner="Güvenilirlik hacmi hesaplanıyor…")
def hacim_hesapla(sen, sis_arg, egim, robot_egimi):
    return fz.hacim_snr(sistem_kur(*sis_arg), sen, fz.eksen_normali(egim, 30.0), robot_egimi=robot_egimi)


@st.cache_data(show_spinner="Sahne hazırlanıyor…")
def sahne_ciz(sen, sis_arg, tohum, sure, egim, alan, enkaz_k, kalite, kapsama_ac, kamera, kabuk_ac, efekt_ac):
    sis = sistem_kur(*sis_arg)
    yor, ts, _ = calistir(sen, sis_arg, tohum, sure, egim, alan, enkaz_k)
    n = KALITE[kalite]["kapsama"]
    kap = fz.guvenilirlik_haritasi(sis, sen, yor["normal_sensor"], alan, n, enkaz=yor["enkaz"]) if kapsama_ac and n else None
    kabuk = hacim_hesapla(sen, sis_arg, egim, 0.0)[:2] if kabuk_ac else None
    return sahne_figuru(sis, sen, yor, ts, kalite, alan, kap, kamera=kamera, kabuk=kabuk, efekt=efekt_ac)


@st.cache_data(show_spinner="Karşılaştırmalı animasyon hazırlanıyor…")
def karsilastirma_ciz(sen_a, sen_b, sis_arg, tohum, sure, egim, alan, enkaz_k, kamera):
    sis = sistem_kur(*sis_arg)
    e = enkaz_kur(enkaz_k, alan)
    yor_a, yor_b = (fz.yorunge(x, sure, 0.1, tohum, egim, alan, enkaz=e) for x in (sen_a, sen_b))
    return karsilastirma_figuru(sis, sen_a, yor_a, fz.zaman_serisi(sis, sen_a, yor_a),
                                sen_b, yor_b, fz.zaman_serisi(sis, sen_b, yor_b), alan, kamera=kamera)


@st.cache_data(show_spinner="Sinematik sahne hazırlanıyor…")
def sinematik_html(sen, sis_arg, tohum, sure, egim, alan, enkaz_k, kapsama_ac):
    sis = sistem_kur(*sis_arg)
    yor, ts, _ = calistir(sen, sis_arg, tohum, sure, egim, alan, enkaz_k)
    kap = fz.guvenilirlik_haritasi(sis, sen, yor["normal_sensor"], alan, 41, enkaz=yor["enkaz"]) if kapsama_ac else None
    return threejs.html_uret(sis, sen, yor, ts, alan, kap)


@st.cache_data(show_spinner="Alan kesiti hesaplanıyor…")
def kesit_hesapla(sen, sis_arg, tohum, sure, egim, alan, enkaz_k, i):
    sis = sistem_kur(*sis_arg)
    yor, ts, _ = calistir(sen, sis_arg, tohum, sure, egim, alan, enkaz_k)
    return fz.alan_kesiti(sis, yor["konum"][i], yor["normal"][i])


@st.cache_data(show_spinner="Senaryolar karşılaştırılıyor…")
def karsilastir(sis_arg, tohum, sure, egim, alan, enkaz_k):
    sis = sistem_kur(*sis_arg)
    e = enkaz_kur(enkaz_k, alan)
    return fz.senaryo_karsilastir(sis, lambda s: fz.yorunge(s, sure, 0.1, tohum, egim, alan, enkaz=e))


@st.cache_data(show_spinner="Monte Carlo koşuluyor…")
def mc(sen, sis_arg, n, sure, egim, alan, enkaz_k):
    return fz.monte_carlo(sistem_kur(*sis_arg), sen, n, sure, egim, alan, enkaz_kur(enkaz_k, alan))


@st.cache_data(show_spinner="Harita hesaplanıyor…")
def harita(sen, sis_arg, eksen):
    return fz.harita(sistem_kur(*sis_arg), sen, eksen)


@st.cache_data(show_spinner="Hipotezler sınanıyor…")
def hipotezler(sen, sis_arg, n, sure, egim, alan, enkaz_k):
    return hp.tumunu_sina(sistem_kur(*sis_arg), sen, n, sure, egim, alan, enkaz_kur(enkaz_k, alan))


def kesinti_bantlari(fig, t, durum):
    degisim = np.flatnonzero(np.diff(durum)) + 1
    sinirlar = np.r_[0, degisim, len(t) - 1]
    for a, b in zip(sinirlar[:-1], sinirlar[1:]):
        fig.add_vrect(x0=t[a], x1=t[b], fillcolor=RENK[int(durum[a])], opacity=0.10, line_width=0, row="all", col=1)
st.title("Enkaz Link")
st.markdown("<p class='alt'>Enkaz altındaki bir sensörle arama robotu arasındaki temassız bağlantının, "
            "afet koşullarında hangi noktaya kadar güvenilir kaldığının fizik tabanlı simülasyonu.</p>",
            unsafe_allow_html=True)

VARSAYILAN_ENKAZ = (0, 0.30, 0.38, 7, 1.0, 0, 0.12, 1.0, 1.0)
SEVIYE = {"Yok": 0.0, "Düşük": 0.2, "Orta": 0.4, "Yüksek": 0.7, "Çok yüksek": 1.0}
st.session_state.setdefault("enkaz_tohum", 0)

with st.sidebar:
    st.header("Afet senaryosu")
    ad = st.selectbox("Senaryo", list(fz.SENARYOLAR), index=1)
    taban = fz.SENARYOLAR[ad]
    st.caption(taban.aciklama)
    with st.expander("Enkaz haritası ve metal", expanded=False):
        alan = st.slider("Alan yarı genişliği (m)", 1.5, 4.0, 2.0, 0.5, key="e_alan")
        seviye = st.select_slider("Metal kirlilik seviyesi", list(SEVIYE), key=f"ms{ad}",
                                  value=min(SEVIYE, key=lambda k: abs(SEVIYE[k] - taban.metal)))
        metal = SEVIYE[seviye]
        st.caption(f"Q × {1 / (1 + 3 * metal):.2f}, kuplaj × {1 - 0.35 * metal:.2f}. Donatı ve kiriş sayısı da buna göre artar.")
        e_tepe = st.slider("Ana yığın yüksekliği (m)", 0.05, 0.60, 0.30, 0.01, key="e_tepe")
        e_yayilim = st.slider("Ana yığın genişliği (m)", 0.20, 0.80, 0.38, 0.02, key="e_yayilim")
        e_tsayi = st.slider("Çevre tepesi sayısı", 0, 14, 7, key="e_tsayi")
        e_tolcek = st.slider("Çevre tepesi yüksekliği (×)", 0.3, 2.0, 1.0, 0.1, key="e_tolcek")
        e_csayi = st.slider("Çukur sayısı", 0, 10, 0, key="e_csayi")
        e_cderin = st.slider("Çukur derinliği (m)", 0.03, 0.30, 0.12, 0.01, key="e_cderin")
        e_puruz = st.slider("Yüzey pürüzü (×)", 0.0, 3.0, 1.0, 0.1, key="e_puruz")
        e_yogun = st.slider("Parça yoğunluğu (×)", 0.2, 2.5, 1.0, 0.1, key="e_yogun")
        k1, k2 = st.columns([3, 2])
        k1.number_input("Enkaz düzeni (tohum)", 0, 99999, key="enkaz_tohum", help="0 varsayılan düzendir.")
        k2.button("Rastgele", use_container_width=True, help="Yeni bir enkaz düzeni üretir.",
                  on_click=lambda: st.session_state.update(enkaz_tohum=random.randint(1, 99999)))
        st.button("Varsayılana dön", use_container_width=True, on_click=lambda: st.session_state.update(
            enkaz_tohum=0, e_alan=2.0, e_tepe=0.30, e_yayilim=0.38, e_tsayi=7, e_tolcek=1.0, e_csayi=0,
            e_cderin=0.12, e_puruz=1.0, e_yogun=1.0))
    with st.expander("Diğer bozulma faktörleri", expanded=False):
        sigma = st.slider("Ortam iletkenliği (S/m)", 0.0, 2.0, taban.iletkenlik, 0.01, key=f"s{ad}")
        sic = st.slider("Sıcaklık (°C)", -10, 250, int(taban.sicaklik), key=f"t{ad}")
        kons = st.slider("Konum titreşimi (cm)", 0.0, 4.0, taban.konum_sapma * 100, 0.1, key=f"k{ad}")
        acis = st.slider("Eğim titreşimi (°)", 0.0, 15.0, taban.aci_sapma, 0.5, key=f"a{ad}")
        emi = st.slider("Elektromanyetik gürültü (mV)", 0.0, 10.0, taban.emi * 1e3, 0.1, key=f"e{ad}")
        artci = st.slider("Artçı sarsıntı sayısı", 0, 5, taban.artci, key=f"r{ad}")
    sen = replace(taban, metal=metal, iletkenlik=sigma, sicaklik=float(sic), konum_sapma=kons / 100,
                  aci_sapma=acis, emi=emi / 1e3, artci=artci)

    st.header("Görünüm")
    kalite = st.select_slider("Görsel kalite", list(KALITE), value="Dengeli")
    kapsama_ac = st.checkbox("Güvenilirlik haritası katmanı", True)
    kamera = st.selectbox("Kamera", list(KAMERALAR))
    kabuk_ac = st.checkbox("Güvenilirlik kabuğu (3B)", False, help="Sensör çevresinde güvenli ve kopuk sınırlarını kabuk olarak çizer.")
    efekt_ac = st.checkbox("Senaryo efektleri", True, help="Deprem tozu ve sarsıntısı, sel suyu, yangın kıvılcım ve dumanı.")

    st.header("Donanım")
    with st.expander("Bobinler ve sürücü", expanded=False):
        ra = st.slider("Robot bobin yarıçapı (cm)", 4.0, 15.0, 8.0, 0.5)
        rn = st.slider("Robot bobin sarım sayısı", 5, 60, 20)
        sa = st.slider("Sensör bobin yarıçapı (cm)", 1.0, 6.0, 3.0, 0.5)
        sn = st.slider("Sensör bobin sarım sayısı", 5, 80, 30)
        f_khz = st.slider("Frekans (kHz)", 10, 500, 100, 10)
        akim = st.slider("Verici akımı (A, rms)", 0.1, 2.0, 0.5, 0.1)
    st.header("Görev")
    sure = st.slider("Süre (s)", 30, 180, 90, 10)
    egim = st.slider("Sensörün eğimi (°)", 0, 80, 20, 5)
    tohum = st.number_input("Titreşim tohumu", 0, 999, 0)

sis_arg = (ra, rn, sa, sn, f_khz, akim)
sis = sistem_kur(*sis_arg)
enkaz_k = (int(st.session_state.enkaz_tohum), e_tepe, e_yayilim, e_tsayi, e_tolcek, e_csayi, e_cderin, e_puruz, e_yogun)
AYAR = (int(tohum), float(sure), float(egim), float(alan), enkaz_k)
yor, ts, o = calistir(sen, sis_arg, *AYAR)
st.markdown(
    "<div class='cipler'>" + "".join(f"<span>{m}</span>" for m in (
        f"Senaryo: {ad}", f"Metal: {seviye}", f"Alan: {2 * alan:.0f} × {2 * alan:.0f} m",
        "Enkaz: varsayılan" if enkaz_k == VARSAYILAN_ENKAZ else f"Enkaz: #{enkaz_k[0]}" if enkaz_k[0] else "Enkaz: özel", f"Kalite: {kalite}")) + "</div>",
    unsafe_allow_html=True)

c = st.columns(5)
c[0].metric("Güvenilir süre", f"%{o['guvenilir_yuzde']:.0f}")
c[1].metric("İlk bağlantı", "yok" if o["ilk_baglanti_s"] is None else f"{o['ilk_baglanti_s']:.1f} s")
c[2].metric("Bağlantıdan sonra ilk kesinti", "yok" if o["ilk_kesinti_s"] is None else f"{o['ilk_kesinti_s']:.1f} s")
c[3].metric("En uzun kesinti", f"{o['en_uzun_kesinti_s']:.1f} s")
c[4].metric("Sensöre aktarılan enerji", f"{o['enerji_mj']:.0f} mJ")

t1, tk, tj, tm, t2, t3, t4, t6, t5 = st.tabs([
    "Saha animasyonu", "Karşılaştırmalı animasyon", "Sinematik 3B", "Manyetik alan", "Zaman serisi",
    "Güvenilirlik haritaları", "Senaryo karşılaştırması", "Hipotez testleri", "Teori ve doğrulama"])
with t1:
    fig_sahne = sahne_ciz(sen, sis_arg, *AYAR, kalite, kapsama_ac, kamera, kabuk_ac, efekt_ac)
    st.plotly_chart(fig_sahne, use_container_width=True)
    st.caption("Zemin yarı saydamdır; gömülü sensör bobini görünür. Manyetik alan çizgileri ve bağlantı "
               "çizgisi güvenli (yeşil), riskli (sarı) ve kopuk (kırmızı) durumuna göre renklenir. "
               "Kareleri Oynat düğmesiyle akıtın ya da kaydırıcıyla gezin.")
    with st.expander("Dışa aktar (sunum için)"):
        st.caption("HTML dosyası her yerde açılır ve animasyonu oynatır. PNG, GIF ve MP4 için `pip install -r requirements-ekstra.txt` gerekir.")
        d1, d2, d3 = st.columns(3)
        if d1.button("Animasyonlu HTML hazırla"):
            st.session_state["html_bayt"] = disa_aktar.html_bayt(fig_sahne)
        if "html_bayt" in st.session_state:
            d1.download_button("HTML'i indir", st.session_state["html_bayt"], "enkaz_link_animasyon.html", "text/html")
        kare_i = d2.slider("PNG karesi", 0, len(fig_sahne.frames) - 1, 0)
        if d2.button("PNG hazırla"):
            try:
                st.session_state["png_bayt"] = disa_aktar.kare_png(fig_sahne, kare_i)
            except Exception as hata:
                d2.error(f"PNG üretilemedi (kaleido kurulu mu?): {hata}")
        if "png_bayt" in st.session_state:
            d2.download_button("PNG'yi indir", st.session_state["png_bayt"], "enkaz_link_kare.png", "image/png")
        bicim = d3.radio("Video biçimi", ["gif", "mp4"], horizontal=True)
        if d3.button("Videoyu üret"):
            cubuk = d3.progress(0.0)
            try:
                st.session_state["video_bayt"] = (bicim, disa_aktar.animasyon_yaz(fig_sahne, bicim, ilerleme=cubuk.progress))
            except Exception as hata:
                d3.error(f"Video üretilemedi (kaleido, imageio ve imageio-ffmpeg kurulu mu?): {hata}")
        if "video_bayt" in st.session_state:
            vb, vv = st.session_state["video_bayt"]
            d3.download_button(f"{vb.upper()} indir", vv, f"enkaz_link.{vb}", "image/gif" if vb == "gif" else "video/mp4")
with tk:
    st.markdown("Aynı enkaz, aynı rota, aynı anda: iki senaryo yan yana. Üstte iki sahne, altta SNR eğrileri.")
    sec = ["Özel (kenar çubuğu)"] + list(fz.SENARYOLAR)
    kc1, kc2 = st.columns(2)
    sol = kc1.selectbox("Sol senaryo", sec, index=sec.index("Referans"))
    sag = kc2.selectbox("Sağ senaryo", sec, index=0)
    al = lambda ad_: sen if ad_ == sec[0] else fz.SENARYOLAR[ad_]
    kam_k = kamera if kamera in ("Genel görünüm", "Üstten", "Yandan") else "Genel görünüm"
    st.plotly_chart(karsilastirma_ciz(al(sol), al(sag), sis_arg, *AYAR, kam_k), use_container_width=True)
    st.caption("Senaryolar farklı titreşim ve gürültüye sahip olduğu için robot izleri küçük farklarla ayrışır. "
               "Efektler (toz, su, kıvılcım) bu görünümde de çalışır.")
with tj:
    st.markdown("Three.js ile gölgeli, parlamalı ve fizik tabanlı malzemeli sinematik görünüm. Tarayıcıda gerçek zamanlı çalışır; "
                "kamera modları, efektler, PNG ve WebM kaydı kendi düğmeleriyle gelir.")
    html3 = sinematik_html(sen, sis_arg, *AYAR, kapsama_ac)
    st.components.v1.html(html3, height=780, scrolling=False)
    st.download_button("Sinematik sahneyi HTML olarak indir", html3, "enkaz_link_sinematik.html", "text/html")
    st.caption("Three.js kütüphanesi CDN'den yüklenir, bu yüzden internet bağlantısı gerekir. İndirilen dosya da aynı şekilde çalışır.")
with tm:
    st.markdown("Robot bobininin manyetik alanı Biot–Savart yasasıyla sayısal olarak hesaplanır; "
                "sensör ve robotu içeren düşey kesitte gösterilir.")
    en_iyi = int(np.argmax(ts["snr_db"]))
    dt_ = float(ts["t"][1] - ts["t"][0])
    t_k = st.slider("Zaman (s)", 0.0, float(ts["t"][-1]), float(ts["t"][en_iyi]), dt_)
    i_k = int(round(t_k / dt_))
    kes = kesit_hesapla(sen, sis_arg, *AYAR, i_k)
    b0 = np.linalg.norm(fz.biot_savart(sis, yor["konum"][i_k], yor["normal"][i_k], np.zeros((1, 3)))[0]) * 1e6
    mc_ = st.columns(4)
    mc_[0].metric("Zaman", f"{ts['t'][i_k]:.1f} s")
    mc_[1].metric("Sensör merkezinde |B|", f"{b0:.2f} µT")
    mc_[2].metric("SNR", f"{ts['snr_db'][i_k]:.1f} dB")
    mc_[3].metric("Durum", fz.DURUM_ADI[int(ts["durum"][i_k])])
    st.plotly_chart(kesit_figuru(kes, sis, yor["konum"][i_k], yor["normal"][i_k], yor["normal_sensor"], yor["enkaz"],
                                 ts["durum"][i_k]), use_container_width=True)
    st.caption("Isı haritası log₁₀|B| (µT) değerini gösterir; beyaz eğriler alan çizgileridir. Sensör bobini "
               "bu çizgilerden ne kadar çok akı yakalarsa bağlantı o kadar güçlüdür.")
    st.markdown("#### Güvenilirlik hacmi")
    hk1, hk2 = st.columns([1, 3])
    rob_egim = hk1.slider("Robot eğimi (°)", 0, 80, 0, 5)
    konum_h, snr_h, durum_h = hacim_hesapla(sen, sis_arg, float(egim), float(rob_egim))
    hk1.metric("Güvenli hücre oranı", f"%{100 * np.mean(durum_h == fz.GUVENLI):.1f}")
    hk1.caption("Yeşil kabuk güvenli, kırmızı kabuk kopma sınırıdır. Kabukların arası riskli bölgedir. Robot kabuğun içine girmeden güvenilir bağlantı kurulamaz.")
    hk2.plotly_chart(hacim_figuru(konum_h, snr_h, sis, sen, yor, yor["enkaz"]), use_container_width=True)
with t2:
    t = ts["t"]
    f = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                      subplot_titles=("Sensöre uzaklık ve yanal sapma (cm)", "Bobin ekseni arası açı (°)",
                                      "Güç aktarım verimi (%)", "Bit hata oranı"))
    f.add_trace(go.Scatter(x=t, y=100 * ts["d"], name="Uzaklık", line=dict(color="#c9c2b4")), 1, 1)
    f.add_trace(go.Scatter(x=t, y=100 * ts["yanal"], name="Yanal", line=dict(color="#7d8b99", dash="dot")), 1, 1)
    f.add_trace(go.Scatter(x=t, y=ts["aci"], name="Açı", line=dict(color="#c47a3d")), 2, 1)
    f.add_trace(go.Scatter(x=t, y=100 * ts["verim"], name="Verim", line=dict(color="#3fb59b")), 3, 1)
    f.add_trace(go.Scatter(x=t, y=np.maximum(ts["ber"], 1e-12), name="BER", line=dict(color="#d6453d")), 4, 1)
    f.add_hline(y=fz.BER_GUVENLI, line=dict(color=RENK[0], dash="dash"), row=4, col=1)
    f.add_hline(y=fz.BER_RISKLI, line=dict(color=RENK[2], dash="dash"), row=4, col=1)
    f.update_yaxes(type="log", row=3, col=1)
    f.update_yaxes(type="log", row=4, col=1, range=[-12, 0])
    kesinti_bantlari(f, t, ts["durum"])
    f.update_xaxes(title_text="Zaman (s)", row=4, col=1)
    f.update_layout(height=760, showlegend=False, **GRAF)
    st.plotly_chart(f, use_container_width=True)
    st.caption("Arka plan şeridi anlık durumu gösterir. Güvenli: BER ≤ 10⁻⁴ ve alınan güç sensörün "
               "gereksinimini karşılıyor. Kopuk: BER > 10⁻². Kablo hiç kopmadığı halde bağlantı kırmızıya dönebilir.")
with t3:
    sol, sag = st.columns(2)
    for kol, eksen, baslik, etiket in ((sol, "aci", "Mesafe – eğim", "Robot eğimi (°)"),
                                       (sag, "kayma", "Mesafe – yanal kayma", "Yanal kayma (m)")):
        d, y, s = harita(sen, sis_arg, eksen)
        h = go.Figure(go.Heatmap(x=100 * d, y=y, z=s["durum"], zmin=0, zmax=2, colorscale=DURUM_RENK,
                                 showscale=False, hovertemplate="d=%{x:.0f} cm<br>%{y:.2f}<extra></extra>"))
        h.add_trace(go.Contour(x=100 * d, y=y, z=100 * s["verim"], showscale=False, contours=dict(
            coloring="none", showlabels=True, start=1, end=1, size=1), line=dict(color="#f2efe8", width=1),
            hoverinfo="skip"))
        h.update_layout(title=baslik, xaxis_title="Uzaklık (cm)", yaxis_title=etiket, height=430, **GRAF)
        kol.plotly_chart(h, use_container_width=True)
    kol_, = st.columns(1)
    b = go.Figure()
    mes = np.linspace(0.05, 1.2, 80)
    for e in (0, 30, 60, 80):
        r = fz.eksenel_tarama(sis, sen, mes, egim=e)
        b.add_trace(go.Scatter(x=100 * mes, y=np.maximum(r["ber"], 1e-12), name=f"{e}° eğim"))
    b.add_hline(y=fz.BER_GUVENLI, line=dict(color=RENK[0], dash="dash"))
    b.add_hline(y=fz.BER_RISKLI, line=dict(color=RENK[2], dash="dash"))
    b.update_yaxes(type="log", range=[-12, 0], title="Bit hata oranı")
    b.update_layout(title="Eğime göre BER – uzaklık eğrileri", xaxis_title="Uzaklık (cm)", height=380, **GRAF)
    kol_.plotly_chart(b, use_container_width=True)
    st.caption("Beyaz çizgi verimin %1 seviyesidir. Haritalar sensör eksenindeki robotu varsayar; "
               "eğim ve kayma bağlantı alanını daraltır.")
with t4:
    tablo = karsilastir(sis_arg, *AYAR)
    st.dataframe(tablo, use_container_width=True, hide_index=True)
    bar = go.Figure(go.Bar(x=[r["Senaryo"] for r in tablo], y=[r["Maks. menzil (cm)"] for r in tablo],
                           marker_color=["#7d8b99", "#c47a3d", "#3f7fb5", "#d6453d"]))
    bar.update_layout(title="Eksen üstü maksimum güvenilir menzil (cm)", height=340, **GRAF)
    st.plotly_chart(bar, use_container_width=True)

    n_kosu = st.slider("Monte Carlo koşu sayısı", 5, 60, 20, 5)
    yuzde, enerji = mc(sen, sis_arg, n_kosu, *AYAR[1:])
    hist = go.Figure(go.Histogram(x=yuzde, nbinsx=12, marker_color=RENK[0]))
    hist.update_layout(title=f"{ad}: güvenilir süre dağılımı (ortalama %{yuzde.mean():.1f} ± {yuzde.std():.1f})",
                       xaxis_title="Güvenilir süre (%)", yaxis_title="Koşu", height=340, **GRAF)
    st.plotly_chart(hist, use_container_width=True)
    st.caption("Her koşuda titreşim ve artçı sarsıntı zamanları rastgele değişir; rota ve sensör aynı kalır.")
with t6:
    st.markdown(
        "<div class='hk' style='border-color:#c47a3d'><b>Araştırma sorusu</b><br>"
        "Kablo hiç kopmadan, enkaz altındaki sensörle robot arasındaki temassız bağlantı hangi uzaklık, eğim ve "
        "kayma değerlerine kadar güvenilir kalır, afet bozulmaları bu sınırı nasıl değiştirir?</div>",
        unsafe_allow_html=True)
    n_h = st.slider("H5 için Monte Carlo koşu sayısı", 5, 30, 10, 5)
    sonuclar = hipotezler(sen, sis_arg, n_h, *AYAR[1:])
    desteklenen = sum(r.destek for r in sonuclar)
    chip = "".join(f"<span class='chip' style='background:{RENK[0] if r.destek else RENK[2]};"
                   f"color:{'#10201c' if r.destek else '#fff'}'>{r.kod}</span>" for r in sonuclar)
    st.markdown(f"<div class='ozet'><span class='buyuk'>{desteklenen} / {len(sonuclar)}</span>"
                f"<span> hipotez simülasyonla desteklendi</span><div>{chip}</div></div>", unsafe_allow_html=True)
    st.caption(f"Sınama senaryosu: {ad}. Sonuçlar sol çubuktaki parametrelerle yeniden hesaplanır.")
    st.plotly_chart(gostergeler(sonuclar), use_container_width=True)
    st.caption("Göstergelerde beyaz çizgi hipotezin kabul eşiğidir; ibre yeşil bölgedeyse hipotez desteklenir.")
    for r in sonuclar:
        renk = RENK[0] if r.destek else RENK[2]
        etiket = "Destekleniyor" if r.destek else "Reddedildi"
        st.markdown(
            f"<div class='hk' style='border-color:{renk}'><span class='rozet' style='background:{renk};"
            f"color:{'#10201c' if r.destek else '#fff'}'>{etiket}</span> <b>{r.kod} · {r.baslik}</b>"
            f"<p>{r.hipotez}</p><p class='alt2'>Ölçüt: {r.olcut}</p><p class='olc'>{r.olculen}</p></div>",
            unsafe_allow_html=True)
        for sekil in hipotez_grafikleri(r):
            st.plotly_chart(sekil, use_container_width=True)
    if desteklenen < len(sonuclar):
        st.info("Reddedilen hipotez başarısızlık değildir: modelin hangi koşulda beklenen davranışı vermediğini "
                "gösterir ve raporun Tartışma bölümünde yorumlanmalıdır.")
    st.download_button("Hipotez raporunu indir (.md)", hp.rapor_metni(sonuclar, ad), f"hipotez_raporu_{ad}.md")
with t5:
    st.markdown("#### Model")
    st.markdown("Bobin çifti, **Neumann integrali** ile sayısal olarak çözülür. Mesafe, yanal kayma ve eğim "
                "ayrı formüllerle değil, tek geometrik hesapla birlikte gelir.")
    st.latex(r"M=\frac{\mu_0 N_1 N_2}{4\pi}\oint\!\oint\frac{d\mathbf{l}_1\cdot d\mathbf{l}_2}{|\mathbf{r}_1-\mathbf{r}_2|}"
             r"\qquad k=\frac{M}{\sqrt{L_1L_2}}")
    st.latex(r"\eta=\frac{k^2Q_1Q_2}{\left(1+\sqrt{1+k^2Q_1Q_2}\right)^2}")
    st.latex(r"\mathrm{SNR}=\frac{(\omega M I_{tx})^2}{4k_BTR_2B+V_{emi}^2},\qquad "
             r"\mathrm{BER}=\tfrac12\,\mathrm{erfc}\!\left(\sqrt{\mathrm{SNR}/2}\right)")
    st.markdown("#### Afet etkilerinin modele girişi")
    st.markdown(
        "- **Metal ve donatı:** Q çarpanı `1/(1+3m)` ve kuplaj çarpanı `1−0,35m`. Katsayılar ampirik varsayımdır; "
        "prototip ölçümüyle kalibre edilmelidir.\n"
        "- **Islak ortam:** alan `exp(−d/δ)` ile sönümlenir, `δ=√(2/ωμ₀σ)`. 100 kHz'de çamurda δ metre mertebesindedir, "
        "bu yüzden etki küçüktür; frekans arttıkça büyür.\n"
        "- **Sıcaklık:** bakır direnci `ρ(T)=ρ₂₀(1+0,00393(T−20))` ile artar, Q düşer; termal gürültü de artar.\n"
        "- **Titreşim ve artçı sarsıntı:** konum ve eğim, Ornstein–Uhlenbeck süreci olarak gezer; artçı anlarında genlik 4 kata çıkar.\n"
        "- **Elektromanyetik gürültü:** alıcı gürültü tabanına eklenir.\n"
        "- **Toz:** manyetik alanı kHz bandında ölçülebilir ölçüde etkilemediği için modele alınmadı.")
    st.markdown("#### Doğrulama")
    dd = np.linspace(0.12, 1.2, 40)
    sifir = fz.SENARYOLAR["Referans"]
    r = fz.eksenel_tarama(sis, sifir, dd)
    m_say = r["k"] * np.sqrt(sis.robot.induktans * sis.sensor.induktans)
    a, b2 = sis.robot.yaricap, sis.sensor.yaricap
    m_dip = fz.MU0 * np.pi * a**2 * b2**2 / (2 * dd**3) * sis.robot.tur * sis.sensor.tur
    v = go.Figure()
    v.add_trace(go.Scatter(x=100 * dd, y=m_say * 1e9, name="Neumann (sayısal)"))
    v.add_trace(go.Scatter(x=100 * dd, y=m_dip * 1e9, name="Dipol yaklaşımı", line=dict(dash="dash")))
    v.update_yaxes(type="log", title="M (nH)")
    v.update_layout(xaxis_title="Uzaklık (cm)", height=360, **GRAF)
    st.plotly_chart(v, use_container_width=True)
    st.caption("Uzak alanda iki eğri üst üste biner ve M ∝ 1/d³ davranışı görülür. Yakın alanda dipol yaklaşımı "
               "sapar, sayısal çözüm doğru değeri verir.")
    st.markdown("#### Sınırlamalar")
    st.markdown("Model tek halkalı filaman bobin, kayıpsız ortam geometrisi ve ideal alıcı varsayar. "
                "Gerçek enkazın karmaşık metal dağılımı simüle edilmemiştir; metal ve gürültü katsayıları "
                "deneysel olarak ayarlanmalıdır.")
