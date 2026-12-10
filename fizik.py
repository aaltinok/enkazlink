"""Enkaz altı kablosuz enerji ve veri bağlantısının fizik modeli.

Robot bobini (Tx) enkaz yüzeyinde gezer, gömülü sensör bobini (Rx) sabittir.
Tüm uzunluklar metre, açılar derece, frekans Hz, gerilim volt cinsindendir.
"""
from dataclasses import dataclass, replace
from math import erfc, pi

import numpy as np

MU0 = 4e-7 * pi
RHO_CU = 1.68e-8
ALFA_CU = 0.00393
K_B = 1.380649e-23

GUVENLI, RISKLI, KOPUK = 0, 1, 2
DURUM_ADI = ("GÜVENLİ", "RİSKLİ", "KOPUK")
BER_GUVENLI = 1e-4
BER_RISKLI = 1e-2

_erfc = np.vectorize(erfc, otypes=[float])


@dataclass(frozen=True)
class Bobin:
    yaricap: float
    tur: int
    tel_r: float = 0.5e-3

    @property
    def induktans(self):
        a, w = self.yaricap, self.tel_r
        return MU0 * self.tur**2 * a * (np.log(8 * a / w) - 2)

    def direnc(self, f, sicaklik=20.0):
        rho = RHO_CU * (1 + ALFA_CU * (sicaklik - 20.0))
        boy = 2 * pi * self.yaricap * self.tur
        r_dc = rho * boy / (pi * self.tel_r**2)
        delta = np.sqrt(rho / (pi * f * MU0))
        return r_dc * max(1.0, self.tel_r / (2 * delta))


@dataclass(frozen=True)
class Sistem:
    robot: Bobin = Bobin(0.08, 20)
    sensor: Bobin = Bobin(0.03, 30)
    frekans: float = 100e3
    tx_akim: float = 0.5
    tx_guc: float = 2.0
    p_gerekli: float = 2e-3
    bant: float = 5e3
    ns: int = 40


@dataclass(frozen=True)
class Senaryo:
    ad: str
    metal: float
    iletkenlik: float
    sicaklik: float
    konum_sapma: float
    aci_sapma: float
    emi: float
    artci: int
    aciklama: str


SENARYOLAR = {
    "Referans": Senaryo("Referans", 0.0, 0.0, 20.0, 0.0, 0.0, 20e-6, 0,
                        "Bozulmasız laboratuvar koşulu."),
    "Deprem": Senaryo("Deprem", 0.6, 0.01, 25.0, 0.012, 6.0, 1.5e-3, 2,
                      "Betonarme enkaz: donatı ve metal parçalar, artçı sarsıntılar."),
    "Sel": Senaryo("Sel", 0.2, 0.8, 12.0, 0.008, 4.0, 0.8e-3, 0,
                   "Çamur ve su altında kalmış gövde: yüksek iletkenlik."),
    "Yangın": Senaryo("Yangın", 0.3, 0.02, 140.0, 0.010, 5.0, 2.5e-3, 1,
                      "Isınan bakır teller, ark ve elektrik şebekesi gürültüsü."),
}


# ---------------------------------------------------------------- bobin çifti
def _baz(n):
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    yardim = np.where(np.abs(n[..., :1]) > 0.9, [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    e1 = np.cross(n, yardim)
    e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)
    return e1, np.cross(n, e1), n


def _halka(merkez, normal, yaricap, ns):
    t = (np.arange(ns) + 0.5) * 2 * pi / ns
    e1, e2, _ = _baz(normal)
    c, s = np.cos(t)[:, None], np.sin(t)[:, None]
    nokta = merkez[..., None, :] + yaricap * (c * e1[..., None, :] + s * e2[..., None, :])
    yon = yaricap * (2 * pi / ns) * (-s * e1[..., None, :] + c * e2[..., None, :])
    return nokta, yon


def karsilikli_induktans(sistem, konum, normal_robot, normal_sensor, parca=64):
    """Neumann integrali ile |M| (H). konum: (P,3), normal_robot: (P,3)."""
    konum = np.atleast_2d(konum)
    normal_robot = np.atleast_2d(normal_robot)
    ns = sistem.ns
    p1, d1 = _halka(np.zeros(3), np.asarray(normal_sensor, float), sistem.sensor.yaricap, ns)
    cikti = np.empty(len(konum))
    for i in range(0, len(konum), parca):
        p2, d2 = _halka(konum[i:i + parca], normal_robot[i:i + parca], sistem.robot.yaricap, ns)
        nokta = np.einsum("ik,pjk->pij", d1, d2)
        uzak = np.linalg.norm(p1[None, :, None, :] - p2[:, None, :, :], axis=-1)
        cikti[i:i + parca] = (nokta / uzak).sum(axis=(1, 2))
    return np.abs(MU0 * sistem.robot.tur * sistem.sensor.tur / (4 * pi) * cikti)


# ---------------------------------------------------------------- bağlantı
def baglanti(sistem, sen, konum, normal_robot, normal_sensor):
    """Konum ve yönelim dizileri için k, verim, SNR, BER ve durum hesaplar."""
    konum = np.atleast_2d(konum)
    f, w = sistem.frekans, 2 * pi * sistem.frekans
    M = karsilikli_induktans(sistem, konum, normal_robot, normal_sensor)
    L1, L2 = sistem.robot.induktans, sistem.sensor.induktans

    d = np.linalg.norm(konum, axis=1)
    if sen.iletkenlik > 0:
        delta_m = np.sqrt(2 / (w * MU0 * sen.iletkenlik))
        zayif = np.exp(-d / delta_m)
    else:
        zayif = 1.0
    k = M / np.sqrt(L1 * L2) * (1 - 0.35 * sen.metal) * zayif

    sonum = 1 + 3 * sen.metal
    Q1 = w * L1 / sistem.robot.direnc(f, sen.sicaklik) / sonum
    Q2 = w * L2 / sistem.sensor.direnc(f, sen.sicaklik) / sonum
    x = k**2 * Q1 * Q2
    verim = x / (1 + np.sqrt(1 + x)) ** 2
    p_alinan = verim * sistem.tx_guc

    v_isaret = w * k * np.sqrt(L1 * L2) * sistem.tx_akim
    r2 = sistem.sensor.direnc(f, sen.sicaklik)
    v_gurultu = np.sqrt(4 * K_B * (273.15 + sen.sicaklik) * r2 * sistem.bant + sen.emi**2)
    snr = (v_isaret / v_gurultu) ** 2
    ber = 0.5 * _erfc(np.sqrt(snr / 2))

    durum = np.where(ber <= BER_GUVENLI, GUVENLI, np.where(ber <= BER_RISKLI, RISKLI, KOPUK))
    durum = np.where((p_alinan < sistem.p_gerekli) & (durum == GUVENLI), RISKLI, durum)
    return dict(d=d, k=k, verim=verim, p=p_alinan, snr_db=10 * np.log10(np.maximum(snr, 1e-12)),
                ber=ber, durum=durum.astype(int))


def snr_esigi_db(ber):
    """Verilen BER'e karşılık gelen SNR (dB), ikili bölmeyle."""
    alt, ust = 0.0, 1e4
    for _ in range(80):
        orta = (alt + ust) / 2
        if 0.5 * erfc(np.sqrt(orta / 2)) > ber:
            alt = orta
        else:
            ust = orta
    return 10 * np.log10(ust)


def eksen_normali(egim, yon=0.0):
    e, y = np.radians(egim), np.radians(yon)
    return np.array([np.sin(e) * np.cos(y), np.sin(e) * np.sin(y), np.cos(e)])


# ---------------------------------------------------------------- saha ve rota
_TEPELER = ((-1.2, 0.9, 0.22, 0.35), (1.1, -0.8, 0.26, 0.40), (0.4, 1.5, 0.18, 0.30), (-1.5, -1.1, 0.20, 0.40),
            (1.7, 1.2, 0.15, 0.30), (-0.3, -1.7, 0.17, 0.35), (1.6, -1.7, 0.20, 0.40))


@dataclass(frozen=True)
class Enkaz:
    """Enkaz yüzeyinin tanımı: sensörü örten ana yığın, çevre tepeleri ve pürüz fazı."""
    tohum: int = 0
    tepe: float = 0.30
    yayilim: float = 0.38
    tepeler: tuple = _TEPELER
    faz: tuple = (1.3, 0.0)


VARSAYILAN = Enkaz()


def enkaz_uret(tohum, alan=2.0):
    """Tohum 0 varsayılan düzeni verir; diğer tohumlar rastgele ama tekrarlanabilir bir düzen üretir."""
    if tohum == 0:
        return VARSAYILAN
    rng = np.random.default_rng(1000 + int(tohum))
    tepeler = []
    while len(tepeler) < int(4 + 2.5 * alan):
        c = rng.uniform(-0.95 * alan, 0.95 * alan, 2)
        if np.linalg.norm(c) > 0.9:
            tepeler.append((float(c[0]), float(c[1]), float(rng.uniform(0.12, 0.30)), float(rng.uniform(0.25, 0.45))))
    return Enkaz(int(tohum), float(rng.uniform(0.26, 0.34)), float(rng.uniform(0.34, 0.44)), tuple(tepeler),
                 (float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))))


def yuzey(x, y, e=VARSAYILAN):
    """Enkaz yüzey yüksekliği (m)."""
    kaba = 0.025 * np.sin(9 * x + e.faz[0]) * np.cos(7 * y + e.faz[1]) + 0.015 * np.sin(17 * (x + y) + e.faz[0])
    z = e.tepe * np.exp(-(x**2 + y**2) / (2 * e.yayilim**2)) + kaba * np.exp(-(x**2 + y**2) / 6.0)
    for cx, cy, h, sg in e.tepeler:
        z = z + h * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sg**2))
    return z


def yuzey_normali(x, y, e=VARSAYILAN, h=1e-3):
    gx = (yuzey(x + h, y, e) - yuzey(x - h, y, e)) / (2 * h)
    gy = (yuzey(x, y + h, e) - yuzey(x, y - h, e)) / (2 * h)
    return np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)


def _ou(n, dt, tau, sigma, rng, carpan):
    z = np.zeros(n)
    for i in range(1, n):
        z[i] = z[i - 1] * (1 - dt / tau) + sigma * np.sqrt(2 * dt / tau) * rng.standard_normal() * carpan[i]
    return z


def yorunge(sen, sure=60.0, dt=0.1, tohum=0, sensor_egimi=20.0, alan=2.0, aralik=0.07, enkaz=None):
    """Robotun enkaz yüzeyindeki rotası, yönelimi ve titreşimi."""
    e = enkaz or VARSAYILAN
    rng = np.random.default_rng(tohum)
    n = int(sure / dt) + 1
    t = np.arange(n) * dt
    a = max(alan, 1.5)
    nokta = np.array([[-0.9 * a, -0.55 * a], [-0.55 * a, -0.05 * a], [-0.75, -0.45], [-0.4, -0.2], [-0.12, 0.08],
                      [0.0, 0.0], [0.15, -0.1], [0.4, 0.2], [0.75, 0.45], [0.55 * a, 0.25 * a], [0.9 * a, 0.6 * a]])
    ark = np.r_[0, np.cumsum(np.linalg.norm(np.diff(nokta, axis=0), axis=1))]
    s = (t / sure) ** 1.0
    s = 0.5 - 0.5 * np.cos(pi * s)
    xy = np.stack([np.interp(s * ark[-1], ark, nokta[:, i]) for i in range(2)], axis=1)
    cekirdek = np.ones(15) / 15
    xy = np.stack([np.convolve(np.pad(xy[:, i], 7, mode="edge"), cekirdek, "valid") for i in range(2)], axis=1)

    carpan = np.ones(n)
    for _ in range(sen.artci):
        tb = rng.uniform(0.2, 0.8) * sure
        carpan += 3.0 * np.exp(-((t - tb) ** 2) / (2 * 1.0**2))

    jx, jy, jz = (_ou(n, dt, 0.5, sen.konum_sapma, rng, carpan) for _ in range(3))
    yuz_n = yuzey_normali(xy[:, 0], xy[:, 1], e)
    yuz_n += np.stack([np.radians(_ou(n, dt, 0.5, sen.aci_sapma, rng, carpan)) for _ in range(2)] + [np.zeros(n)], axis=1)
    normal = yuz_n / np.linalg.norm(yuz_n, axis=1, keepdims=True)

    konum = np.stack([xy[:, 0] + jx, xy[:, 1] + jy, yuzey(xy[:, 0], xy[:, 1], e) + aralik + jz], axis=1)
    konum[:, 2] = np.maximum(konum[:, 2], yuzey(xy[:, 0], xy[:, 1], e) + 0.03)
    yon = np.gradient(xy, axis=0)
    yon = np.c_[yon, np.zeros(n)]
    yon /= np.maximum(np.linalg.norm(yon, axis=1, keepdims=True), 1e-9)
    return dict(t=t, konum=konum, normal=normal, yon=yon, normal_sensor=eksen_normali(sensor_egimi, 30.0), enkaz=e,
                sarsinti=carpan)


def zaman_serisi(sistem, sen, yor):
    sonuc = baglanti(sistem, sen, yor["konum"], yor["normal"], yor["normal_sensor"])
    c = np.clip(np.einsum("ij,j->i", yor["normal"], yor["normal_sensor"]), -1, 1)
    sonuc["aci"] = np.degrees(np.arccos(np.abs(c)))
    sonuc["yanal"] = np.linalg.norm(yor["konum"][:, :2], axis=1)
    sonuc["t"] = yor["t"]
    return sonuc


def ozet(ts, sistem):
    t, durum = ts["t"], ts["durum"]
    dt = t[1] - t[0]
    guvenli = durum == GUVENLI
    kopuk = durum != GUVENLI
    baglandi = np.flatnonzero(guvenli)
    ilk = None
    if len(baglandi):
        sonra = np.flatnonzero(kopuk[baglandi[0]:])
        ilk = t[baglandi[0] + sonra[0]] if len(sonra) else None
    en_uzun = max((len(g) for g in np.split(kopuk, np.flatnonzero(np.diff(kopuk)) + 1) if g.all()), default=0)
    return dict(
        guvenilir_yuzde=100 * guvenli.mean(),
        ilk_baglanti_s=t[baglandi[0]] if len(baglandi) else None,
        ilk_kesinti_s=ilk,
        en_uzun_kesinti_s=en_uzun * dt,
        enerji_mj=float(np.sum(ts["p"]) * dt * 1e3),
        min_snr_db=float(ts["snr_db"].min()),
    )


# ---------------------------------------------------------------- taramalar
def eksenel_tarama(sistem, sen, mesafe, egim=0.0, kayma=0.0, normal_sensor=None):
    """Sensörün ekseni boyunca uzaklaşma; egim sensöre göre robot eğimi, kayma yanal ofset."""
    mesafe = np.asarray(mesafe, float)
    ns_ = eksen_normali(0.0) if normal_sensor is None else normal_sensor
    konum = np.stack([kayma + 0 * mesafe, 0 * mesafe, mesafe], axis=1)
    nr = np.tile(eksen_normali(egim), (len(mesafe), 1))
    return baglanti(sistem, sen, konum, nr, ns_)


def menzil(sistem, sen, egim=0.0, kayma=0.0, d_max=1.2, adim=150):
    """Güvenli durumun görüldüğü en büyük eksen uzaklığı (m); hiç yoksa 0."""
    d = np.linspace(0.03, d_max, adim)
    s = eksenel_tarama(sistem, sen, d, egim, kayma)
    iyi = np.flatnonzero(s["durum"] == GUVENLI)
    return float(d[iyi[-1]]) if len(iyi) else 0.0


def harita(sistem, sen, eksen, n=32, d_max=1.0):
    """Mesafe–açı veya mesafe–kayma düzleminde durum, BER ve verim matrisi."""
    d = np.linspace(0.04, d_max, n)
    y = np.linspace(0, 90, n) if eksen == "aci" else np.linspace(0, 0.5, n)
    D, Y = np.meshgrid(d, y)
    egim = Y.ravel() if eksen == "aci" else np.zeros(D.size)
    kayma = Y.ravel() if eksen == "kayma" else np.zeros(D.size)
    konum = np.stack([kayma, np.zeros(D.size), D.ravel()], axis=1)
    nr = np.stack([np.sin(np.radians(egim)), 0 * egim, np.cos(np.radians(egim))], axis=1)
    s = baglanti(sistem, sen, konum, nr, eksen_normali(0.0))
    sek = D.shape
    return d, y, {k: v.reshape(sek) for k, v in s.items()}


def senaryo_karsilastir(sistem, yor_fn, sensor_egimi=20.0):
    satirlar = []
    for ad, sen in SENARYOLAR.items():
        ts = zaman_serisi(sistem, sen, yor_fn(sen))
        o = ozet(ts, sistem)
        satirlar.append({
            "Senaryo": ad,
            "Güvenilir süre (%)": round(o["guvenilir_yuzde"], 1),
            "Maks. menzil (cm)": round(100 * menzil(sistem, sen), 1),
            "Alınan enerji (mJ)": round(o["enerji_mj"], 2),
            "Min. SNR (dB)": round(o["min_snr_db"], 1),
        })
    return satirlar


def monte_carlo(sistem, sen, n_kosu=20, sure=60.0, sensor_egimi=20.0, alan=2.0, enkaz=None):
    yuzde, enerji = [], []
    for tohum in range(n_kosu):
        ts = zaman_serisi(sistem, sen, yorunge(sen, sure, 0.25, tohum, sensor_egimi, alan, enkaz=enkaz))
        o = ozet(ts, sistem)
        yuzde.append(o["guvenilir_yuzde"])
        enerji.append(o["enerji_mj"])
    return np.array(yuzde), np.array(enerji)


# ---------------------------------------------------------------- sinyale duyarlı rota
def adaptif_yorunge(sistem, sen, yor, kazanc=0.9, dusus_db=1.0, bekleme=3):
    """Tara, bağlantıyı bul, SNR düşmeye başlayınca en iyi noktaya kilitlen ve orada kal."""
    konum = yor["konum"].copy()
    normal = yor["normal"].copy()
    e = yor.get("enkaz", VARSAYILAN)
    xy0 = konum[:, :2].copy()
    birim = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    sapma = normal - birim(yuzey_normali(xy0[:, 0], xy0[:, 1], e))
    z_ofset = konum[:, 2] - yuzey(xy0[:, 0], xy0[:, 1], e)
    ofset = np.zeros(2)
    en_iyi_snr, en_iyi_xy, kotu, kilit, bulundu = -np.inf, None, 0, False, False
    for i in range(len(konum)):
        x, y = xy0[i] + ofset
        konum[i] = (x, y, yuzey(x, y, e) + z_ofset[i])
        normal[i] = birim(birim(yuzey_normali(x, y, e)) + sapma[i])
        b = baglanti(sistem, sen, konum[i:i + 1], normal[i:i + 1], yor["normal_sensor"])
        snr = b["snr_db"][0]
        bulundu = bulundu or b["durum"][0] == GUVENLI
        if snr > en_iyi_snr:
            en_iyi_snr, en_iyi_xy, kotu = snr, np.array([x, y]), 0
        elif bulundu and snr < en_iyi_snr - dusus_db:
            kotu += 1
            kilit = kilit or kotu >= bekleme
        if kilit:
            ofset = ofset + kazanc * (en_iyi_xy - np.array([x, y]))
    yeni = dict(yor)
    yeni["konum"], yeni["normal"] = konum, normal
    return yeni


def guvenilirlik_haritasi(sistem, sen, normal_sensor, alan=2.0, n=41, aralik=0.07, enkaz=None):
    """Robot enkaz yüzeyinde her noktaya konsa bağlantı durumu ne olur."""
    g = np.linspace(-alan, alan, n)
    X, Y = np.meshgrid(g, g)
    e = enkaz or VARSAYILAN
    Z = yuzey(X, Y, e)
    nr = yuzey_normali(X, Y, e).reshape(-1, 3)
    konum = np.stack([X.ravel(), Y.ravel(), (Z + aralik).ravel()], axis=1)
    return X, Y, Z, baglanti(sistem, sen, konum, nr, normal_sensor)["durum"].reshape(X.shape)


# ---------------------------------------------------------------- manyetik alan
def biot_savart(sistem, merkez, normal, noktalar, ns=96):
    """Robot bobininin (N·I akımlı halka) noktalardaki manyetik akı yoğunluğu (T), (P,3)."""
    nokta, dl = _halka(np.asarray(merkez, float), np.asarray(normal, float), sistem.robot.yaricap, ns)
    cikti = np.empty((len(noktalar), 3))
    for i in range(0, len(noktalar), 256):
        fark = noktalar[i:i + 256, None, :] - nokta[None]
        uzak = np.maximum(np.linalg.norm(fark, axis=-1, keepdims=True), 1e-4)
        cikti[i:i + 256] = np.sum(np.cross(dl[None], fark) / uzak**3, axis=1)
    return MU0 * sistem.robot.tur * sistem.tx_akim / (4 * pi) * cikti


def alan_kesiti(sistem, konum, normal, nx=96, nz=72, yaricap=0.55):
    """Sensör ve robotu içeren düşey düzlemde |B| haritası ve alan çizgileri."""
    konum = np.asarray(konum, float)
    yatay = konum[:2] if np.linalg.norm(konum[:2]) > 1e-6 else np.array([1.0, 0.0])
    u = np.array([*(yatay / np.linalg.norm(yatay)), 0.0])
    ps = float(np.dot(konum, u))
    s = np.linspace(min(0.0, ps) - yaricap, max(0.0, ps) + yaricap, nx)
    z = np.linspace(-0.15, konum[2] + yaricap, nz)
    S, Z = np.meshgrid(s, z)
    nok = S.ravel()[:, None] * u + Z.ravel()[:, None] * np.array([0.0, 0.0, 1.0])
    B = biot_savart(sistem, konum, normal, nok)
    Bs, Bz = (B @ u).reshape(S.shape), B[:, 2].reshape(S.shape)
    cizgiler = []
    a = sistem.robot.yaricap
    for faz in np.linspace(0, 2 * pi, 16, endpoint=False):
        for r in (0.35, 0.7):
            bas = konum + r * a * (np.cos(faz) * u + np.sin(faz) * np.array([0.0, 0.0, 1.0]))
            for isaret in (1, -1):
                p, yol = bas.copy(), [bas.copy()]
                for _ in range(260):
                    b = biot_savart(sistem, konum, normal, p[None], ns=48)[0]
                    if np.linalg.norm(b) < 1e-12:
                        break
                    p = p + isaret * 0.012 * b / np.linalg.norm(b)
                    ps2 = float(np.dot(p, u))
                    if not (s[0] <= ps2 <= s[-1] and z[0] <= p[2] <= z[-1]):
                        break
                    yol.append(p.copy())
                if len(yol) > 3:
                    cizgiler.append(np.array([[float(np.dot(q, u)), q[2]] for q in yol]))
    return dict(s=s, z=z, B=np.linalg.norm(np.stack([Bs, Bz], -1), axis=-1), u=u, cizgiler=cizgiler)


def hacim_snr(sistem, sen, normal_sensor, yaricap=0.8, zmax=0.95, n=(25, 25, 22), robot_egimi=0.0):
    """Sensör çevresindeki 3B uzayda robot bobini orada olsa SNR (dB) ve durum."""
    gx = np.linspace(-yaricap, yaricap, n[0])
    gy = np.linspace(-yaricap, yaricap, n[1])
    gz = np.linspace(0.04, zmax, n[2])
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    konum = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    nr = np.tile(eksen_normali(robot_egimi), (len(konum), 1))
    b = baglanti(sistem, sen, konum, nr, normal_sensor)
    return konum, b["snr_db"], b["durum"]
