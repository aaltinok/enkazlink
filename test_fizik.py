"""Fizik çekirdeği testleri."""
import numpy as np

import fizik as fz

REF = fz.SENARYOLAR["Referans"]


def _m(sis, d, egim=0.0):
    r = fz.eksenel_tarama(sis, REF, np.array([d]), egim=egim)
    return r["k"][0] * np.sqrt(sis.robot.induktans * sis.sensor.induktans)


def test_uzak_alan_dipol_limiti():
    s = fz.Sistem(ns=64)
    d = 15 * s.robot.yaricap
    dip = fz.MU0 * np.pi * s.robot.yaricap**2 * s.sensor.yaricap**2 / (2 * d**3) * s.robot.tur * s.sensor.tur
    assert abs(_m(s, d) / dip - 1) < 0.02


def test_karsilikli_induktans_simetrik():
    a, b = fz.Bobin(0.08, 20), fz.Bobin(0.03, 30)
    m1 = _m(fz.Sistem(robot=a, sensor=b), 0.2)
    m2 = _m(fz.Sistem(robot=b, sensor=a), 0.2)
    assert abs(m1 / m2 - 1) < 1e-3


def test_k_uzaklikla_azalir_egimle_azalir():
    s = fz.Sistem()
    k = [_m(s, d) for d in (0.1, 0.2, 0.4, 0.8)]
    assert all(x > y for x, y in zip(k, k[1:]))
    assert _m(s, 0.3, 0) > _m(s, 0.3, 45) > _m(s, 0.3, 80)


def test_sicaklik_verimi_dusurur():
    s = fz.Sistem()
    soguk = fz.eksenel_tarama(s, fz.Senaryo("a", 0, 0, 20, 0, 0, 0, 0, ""), np.array([0.2]))
    sicak = fz.eksenel_tarama(s, fz.Senaryo("b", 0, 0, 150, 0, 0, 0, 0, ""), np.array([0.2]))
    assert sicak["verim"][0] < soguk["verim"][0]


def test_afet_menzili_referanstan_kisa():
    s = fz.Sistem()
    ref = fz.menzil(s, REF)
    assert all(fz.menzil(s, fz.SENARYOLAR[a]) < ref for a in ("Deprem", "Sel", "Yangın"))


def test_yorunge_tohumla_tekrarlanir():
    sen = fz.SENARYOLAR["Deprem"]
    a, b = fz.yorunge(sen, 20, 0.1, 3), fz.yorunge(sen, 20, 0.1, 3)
    assert np.array_equal(a["konum"], b["konum"])


def test_durum_ber_esiklerine_uyar():
    s = fz.Sistem()
    r = fz.eksenel_tarama(s, REF, np.linspace(0.05, 1.5, 40))
    assert r["durum"][0] == fz.GUVENLI and r["durum"][-1] != fz.GUVENLI
    assert np.all(np.diff(r["durum"]) >= 0)


def test_hipotezler_cikti_verir():
    import hipotez as hp
    s = fz.Sistem()
    sonuc = hp.tumunu_sina(s, fz.SENARYOLAR["Deprem"], n_kosu=4)
    assert [r.kod for r in sonuc] == ["H1", "H2", "H3", "H4", "H5"]
    assert sonuc[0].destek and sonuc[2].destek


def test_rastgele_enkaz_tekrarlanir_ve_sensoru_orter():
    a, b = fz.enkaz_uret(17), fz.enkaz_uret(17)
    assert a == b and a != fz.enkaz_uret(18) and fz.enkaz_uret(0) == fz.VARSAYILAN
    assert fz.yuzey(0.0, 0.0, a) > 0.2


def test_adaptif_rota_guvenilir_sureyi_artirir():
    s, sen = fz.Sistem(), fz.SENARYOLAR["Deprem"]
    yor = fz.yorunge(sen, 90, 0.25, 0, 20, 2.0, enkaz=fz.enkaz_uret(5))
    temel = fz.ozet(fz.zaman_serisi(s, sen, yor), s)["guvenilir_yuzde"]
    kilit = fz.ozet(fz.zaman_serisi(s, sen, fz.adaptif_yorunge(s, sen, yor)), s)["guvenilir_yuzde"]
    assert kilit > temel


def test_biot_savart_eksen_ustu_analitik():
    s = fz.Sistem()
    a, z = s.robot.yaricap, 0.2
    b = fz.biot_savart(s, np.zeros(3), np.array([0, 0, 1.0]), np.array([[0, 0, z]]))[0]
    ref = fz.MU0 * s.robot.tur * s.tx_akim * a**2 / (2 * (a * a + z * z) ** 1.5)
    assert abs(b[2] / ref - 1) < 1e-3


def test_alan_kesiti_ve_hacim():
    s, sen = fz.Sistem(), fz.SENARYOLAR["Referans"]
    k = fz.alan_kesiti(s, np.array([0.3, 0.1, 0.45]), np.array([0.0, 0.0, 1.0]), nx=40, nz=30)
    assert k["B"].shape == (30, 40) and len(k["cizgiler"]) > 10
    kon, snr, durum = fz.hacim_snr(s, sen, fz.eksen_normali(0), n=(9, 9, 8))
    en_yakin = np.argmin(np.linalg.norm(kon[:, :2], axis=1) + kon[:, 2])
    assert snr[en_yakin] == snr.max()


def test_sinematik_html_veri_icerir():
    import threejs
    s, sen = fz.Sistem(), fz.SENARYOLAR["Sel"]
    yor = fz.yorunge(sen, 30, 0.1, 0, 20, 2.0)
    html = threejs.html_uret(s, sen, yor, fz.zaman_serisi(s, sen, yor), 2.0, kare=50)
    assert "three.min.js" in html and '"senaryo":"Sel"' in html and "__VERI__" not in html


def test_enkaz_ayarlari_yuzeyi_degistirir():
    taban = fz.enkaz_uret(0)
    alcak = fz.enkaz_uret(0, 2.0, tepe=0.1)
    cukurlu = fz.enkaz_uret(0, 2.0, cukur_sayisi=3, cukur_derinlik=0.2)
    assert fz.yuzey(0.0, 0.0, alcak) < fz.yuzey(0.0, 0.0, taban)
    cx, cy = cukurlu.cukurlar[0][:2]
    assert fz.yuzey(cx, cy, cukurlu) < fz.yuzey(cx, cy, taban)
    assert len(fz.enkaz_uret(0, 2.0, tepe_sayisi=10).tepeler) == 10


def test_robot_paleti_mesh_tutarli():
    import sahne
    v = sahne._robot_govde(np.zeros(3), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]))
    assert len(v) == len(sahne._GOVDE_RENK) and sahne._GOVDE_YUZ.max() < len(v)
