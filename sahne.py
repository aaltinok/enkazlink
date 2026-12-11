"""Plotly ile 3B enkaz sahnesi ve animasyonları."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import fizik as fz

RENK = {fz.GUVENLI: "#3fb59b", fz.RISKLI: "#e0a526", fz.KOPUK: "#d6453d"}
YAZI = {fz.GUVENLI: "#10201c", fz.RISKLI: "#241b05", fz.KOPUK: "#ffffff"}
DURUM_SKALA = [[0, RENK[0]], [0.33, RENK[0]], [0.34, RENK[1]], [0.66, RENK[1]], [0.67, RENK[2]], [1, RENK[2]]]
BAKIR = "#c47a3d"
IS_ISIGI = dict(ambient=0.42, diffuse=0.9, specular=0.55, roughness=0.35, fresnel=0.25)
ISIK = dict(x=1.5, y=-1.0, z=2.5)


def _torus(merkez, normal, R, r, nu=44, nv=10):
    e1, e2, n = fz._baz(np.asarray(normal, float))
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, nu, endpoint=False),
                       np.linspace(0, 2 * np.pi, nv, endpoint=False), indexing="ij")
    rad = R + r * np.cos(v)
    p = (merkez + rad[..., None] * (np.cos(u)[..., None] * e1 + np.sin(u)[..., None] * e2)
         + (r * np.sin(v))[..., None] * n)
    return p.reshape(-1, 3)


def _torus_yuzler(nu=44, nv=10):
    a, b, c, d = [], [], [], []
    for i in range(nu):
        for j in range(nv):
            p00 = i * nv + j
            p10 = ((i + 1) % nu) * nv + j
            p01 = i * nv + (j + 1) % nv
            p11 = ((i + 1) % nu) * nv + (j + 1) % nv
            a += [p00, p10]; b += [p10, p11]; c += [p01, p01]
    return a, b, c


_KUTU_YUZ = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1],
                      [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])


def _kutu(merkez, e1, e2, n, boyut):
    sx, sy, sz = np.asarray(boyut) / 2
    k = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
    return merkez + k[:, :1] * sx * e1 + k[:, 1:2] * sy * e2 + k[:, 2:] * sz * n


def _prizma(profil, y0, y1, c, e1, e2, n):
    k = len(profil)
    alt = [c + px * e1 + py * n + y0 * e2 for px, py in profil]
    ust = [c + px * e1 + py * n + y1 * e2 for px, py in profil]
    yuz = []
    for i in range(k):
        j = (i + 1) % k
        yuz += [[i, j, k + j], [i, k + j, k + i]]
    for i in range(1, k - 1):
        yuz += [[0, i + 1, i], [k, k + i, k + i + 1]]
    return alt + ust, yuz


def _stadyum(boy, r, k=12):
    on = [(boy / 2 - r + r * np.cos(t), r * np.sin(t)) for t in np.linspace(-np.pi / 2, np.pi / 2, k)]
    arka = [(-boy / 2 + r + r * np.cos(t), r * np.sin(t)) for t in np.linspace(np.pi / 2, 3 * np.pi / 2, k)]
    return on + arka


def _daire(r, k=16):
    return [(r * np.cos(t), r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, k, endpoint=False)]


PALET_BOY, PALET_R, PALET_Y = 0.30, 0.034, 0.036
SARI, KOYU, GRI, SIYAH = [230, 180, 34], [44, 49, 54], [154, 164, 173], [28, 31, 35]


def _robot_yapi(p, e1, e2, n):
    v, f, c = [], [], []

    def ekle(vv, ff, renk):
        f.extend((np.asarray(ff) + len(v)).tolist())
        v.extend(vv)
        c.extend([renk] * len(vv))

    def kutu(merkez, boyut, renk):
        ekle(_kutu(merkez, e1, e2, n, boyut), _KUTU_YUZ, renk)

    kutu(p + n * 0.10, (0.26, 0.15, 0.06), SARI)
    kutu(p + n * 0.158, (0.10, 0.08, 0.05), GRI)
    for taraf in (-1, 1):
        y = taraf * 0.105
        ekle(*_prizma(_stadyum(PALET_BOY, PALET_R), y - 0.025, y + 0.025, p + n * PALET_Y, e1, e2, n), KOYU)
        dis = (y - 0.029, y + 0.029)
        for x, r in ((-0.09, 0.8), (-0.03, 0.8), (0.03, 0.8), (0.09, 0.8),
                     (-PALET_BOY / 2 + PALET_R, 0.95), (PALET_BOY / 2 - PALET_R, 0.95)):
            ekle(*_prizma(_daire(PALET_R * r), dis[0], dis[1], p + n * PALET_Y + x * e1, e1, e2, n), GRI)
        for x in np.linspace(-0.08, 0.08, 9):
            for yon in (-1, 1):
                kutu(p + n * (PALET_Y + yon * (PALET_R + 0.003)) + x * e1 + y * e2, (0.012, 0.052, 0.008), SIYAH)
    return np.array(v), np.array(f), np.array(c)


def _robot_govde(p, n, yon):
    h = yon - np.dot(yon, n) * n
    if np.linalg.norm(h) < 1e-6:
        h = np.array([1.0, 0.0, 0.0]) - n[0] * n
    e1 = h / np.linalg.norm(h)
    return _robot_yapi(p, e1, np.cross(n, e1), n)[0]


_, _GOVDE_YUZ, _GOVDE_RENK = _robot_yapi(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))


def _alan_cizgileri(p, n, a, aci=6, ls=(0.55, 1.0, 1.6)):
    e1, e2, n = fz._baz(np.asarray(n, float))
    th = np.linspace(0.18, np.pi - 0.18, 28)
    xs, ys, zs = [], [], []
    for l in ls:
        for ph in np.linspace(0, 2 * np.pi, aci, endpoint=False):
            r = l * 2.2 * a * np.sin(th) ** 2
            q = (r * np.sin(th) * np.cos(ph))[:, None] * e1 + (r * np.sin(th) * np.sin(ph))[:, None] * e2 \
                + (r * np.cos(th))[:, None] * n + p
            xs += [*q[:, 0], np.nan]; ys += [*q[:, 1], np.nan]; zs += [*q[:, 2], np.nan]
    return xs, ys, zs


KALITE = {
    "Hızlı": dict(kare=60, zemin=50, tor=(32, 6), aci=4, ls=(1.0,), enkaz=0.6, kapsama=0, halka=False, kontur=False),
    "Dengeli": dict(kare=100, zemin=80, tor=(44, 10), aci=6, ls=(0.55, 1.0, 1.6), enkaz=1.0, kapsama=41, halka=True, kontur=True),
    "Maksimum": dict(kare=140, zemin=120, tor=(64, 14), aci=10, ls=(0.45, 0.8, 1.2, 1.7), enkaz=1.7, kapsama=61, halka=True, kontur=True),
}
BETON = [[142, 138, 132], [120, 116, 110], [160, 150, 138], [150, 104, 86], [105, 100, 96]]
METAL_ISIK = dict(ambient=0.35, diffuse=0.7, specular=1.2, roughness=0.15, fresnel=0.6)


def _kutular_mesh(parcalar, renkler, isik, ad):
    x, y, z, i, j, k, rgb, off = [], [], [], [], [], [], [], 0
    for v, c in zip(parcalar, renkler):
        x += [*v[:, 0]]; y += [*v[:, 1]]; z += [*v[:, 2]]
        i += list(_KUTU_YUZ[:, 0] + off); j += list(_KUTU_YUZ[:, 1] + off); k += list(_KUTU_YUZ[:, 2] + off)
        rgb += [c] * 8
        off += 8
    return go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, vertexcolor=np.array(rgb), flatshading=True,
                     lighting=isik, lightposition=ISIK, hoverinfo="skip", name=ad)


def _enkaz_parcalari(rng, adet, alan, e):
    parcalar, renkler = [], []
    while len(parcalar) < adet:
        c2 = rng.uniform(-0.92 * alan, 0.92 * alan, 2)
        if np.linalg.norm(c2) < 0.2:
            continue
        e1, e2, n = fz._baz(np.array([rng.normal(0, .35), rng.normal(0, .35), 1.0]))
        boyut = rng.uniform(0.05, 0.16, 3) * [1.5, 1, 0.35]
        parcalar.append(_kutu(np.array([*c2, fz.yuzey(*c2, e) + 0.012]), e1, e2, n, boyut))
        renkler.append(BETON[rng.integers(len(BETON))])
    return _kutular_mesh(parcalar, renkler, IS_ISIGI, "Enkaz")


def _metal_kirisler(rng, adet, alan, e):
    parcalar = []
    for _ in range(adet):
        c2 = rng.uniform(-0.9 * alan, 0.9 * alan, 2)
        if np.linalg.norm(c2) < 0.2:
            continue
        yon = rng.uniform(0, 2 * np.pi)
        e1, e2, n = fz._baz(np.array([0.25 * rng.normal(), 0.25 * rng.normal(), 1.0]))
        e1 = np.cos(yon) * e1 + np.sin(yon) * e2
        e2 = np.cross(n, e1)
        parcalar.append(_kutu(np.array([*c2, fz.yuzey(*c2, e) + 0.03]), e1, e2, n, (rng.uniform(0.3, 0.8), 0.035, 0.035)))
    if not parcalar:
        return None
    return _kutular_mesh(parcalar, [[174, 184, 194]] * len(parcalar), METAL_ISIK, "Metal kiriş")


def _donatilar(rng, adet, alan, e):
    xs, ys, zs = [], [], []
    for _ in range(adet):
        c2 = rng.uniform(-0.9 * alan, 0.9 * alan, 2)
        d = rng.normal(size=2); d /= np.linalg.norm(d)
        for s in np.linspace(-0.14, 0.14, 4):
            q = c2 + d * s
            xs.append(q[0]); ys.append(q[1]); zs.append(fz.yuzey(*q, e) + 0.04 + 0.06 * abs(s))
        xs.append(np.nan); ys.append(np.nan); zs.append(np.nan)
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="#a0623a", width=5),
                        hoverinfo="skip", name="Donatı")


def _halkalar(faz, e, merkez_z=0.012, r_max=0.38, ad=3):
    xs, ys, zs = [], [], []
    t = np.linspace(0, 2 * np.pi, 60)
    for k in range(ad):
        r = 0.04 + r_max * ((faz + k / ad) % 1.0)
        x, y = r * np.cos(t), r * np.sin(t)
        xs += [*x, np.nan]; ys += [*y, np.nan]; zs += [*(fz.yuzey(x, y, e) + merkez_z), np.nan]
    return xs, ys, zs


def _oynatici(t, idx):
    return dict(
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=0.0, yanchor="top", pad=dict(t=12),
                          bgcolor="#2c3136", font=dict(color="#f2efe8"),
                          buttons=[dict(label="Oynat", method="animate",
                                        args=[None, dict(frame=dict(duration=70, redraw=True), fromcurrent=True,
                                                         transition=dict(duration=0))]),
                                   dict(label="Durdur", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                           mode="immediate", transition=dict(duration=0))])])],
        sliders=[dict(x=0.16, y=0.0, yanchor="top", len=0.8, pad=dict(t=12), currentvalue=dict(visible=False),
                      font=dict(color="#c9c2b4"), tickcolor="#6b6258",
                      steps=[dict(method="animate", label=f"{t[i]:.0f}",
                                  args=[[str(j)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                       transition=dict(duration=0))])
                             for j, i in enumerate(idx)])])


def _hud(ts, t, i, dur, x=0.005):
    ber = ts["ber"][i]
    ber_s = "< 1e-12" if ber < 1e-12 else f"{ber:.0e}"
    return dict(
        xref="paper", yref="paper", x=x, y=0.985, xanchor="left", yanchor="top", showarrow=False,
        align="left", bgcolor=RENK[dur], bordercolor="#14171a", borderpad=9,
        font=dict(family="Barlow, sans-serif", size=15, color=YAZI[dur]),
        text=(f"<b>{fz.DURUM_ADI[dur]}</b><br>"
              f"t = {t[i]:.1f} s | uzaklık = {100 * ts['d'][i]:.1f} cm | açı = {ts['aci'][i]:.0f}°<br>"
              f"verim = %{100 * ts['verim'][i]:.2f} | SNR = {ts['snr_db'][i]:.1f} dB | BER = {ber_s}"))


def _kamera(p, alan, zr=(-0.25, 0.75), az=0.35):
    c = dict(x=p[0] / (2 * alan), y=p[1] / (2 * alan), z=(p[2] - (zr[0] + zr[1]) / 2) * az / (zr[1] - zr[0]))
    return dict(center=c, eye=dict(x=c["x"] + 0.26, y=c["y"] - 0.31, z=c["z"] + 0.19))


KAMERALAR = ("Genel görünüm", "Robotu takip et", "Üstten", "Yandan", "Sinematik uçuş")
_SABIT_KAMERA = {"Genel görünüm": dict(eye=dict(x=1.15, y=-1.3, z=0.8)),
                 "Üstten": dict(eye=dict(x=0.001, y=-0.001, z=2.0)),
                 "Yandan": dict(eye=dict(x=0.0, y=-2.0, z=0.25))}


def _kamera_ayar(kamera, n_, kare, merkez, alan, zr, az, gurultu=0.0, rng=None):
    if kamera == "Robotu takip et":
        c = _kamera(merkez, alan, zr, az)
    elif kamera == "Sinematik uçuş":
        ang = 2 * np.pi * (0.1 + 0.8 * n_ / max(kare - 1, 1))
        mc = _kamera(merkez, alan, zr, az)["center"]
        c = dict(center=dict(x=0.5 * mc["x"], y=0.5 * mc["y"], z=0.5 * mc["z"]),
                 eye=dict(x=1.5 * np.cos(ang), y=1.5 * np.sin(ang), z=0.65 + 0.25 * np.sin(2 * ang)))
    else:
        c = dict(eye=dict(_SABIT_KAMERA[kamera]["eye"]))
    if gurultu:
        c["eye"] = {k: v + gurultu * rng.normal() for k, v in c["eye"].items()}
    return c


def _efekt(sen, alan, e, seed=3):
    rng = np.random.default_rng(seed)
    if sen.ad == "Sel":
        gx = np.linspace(-alan, alan, 36)
        X, Y = np.meshgrid(gx, gx)
        z_fn = lambda n_: 0.115 + 0.010 * np.sin(7 * X + 0.45 * n_) * np.cos(5 * Y - 0.35 * n_)
        return lambda n_, p, sr: go.Surface(
            x=X, y=Y, z=z_fn(n_), opacity=0.38, showscale=False, hoverinfo="skip",
            colorscale=[[0, "#2f6f9f"], [1, "#8cc4ea"]],
            lighting=dict(ambient=0.6, diffuse=0.5, specular=0.9, roughness=0.1), lightposition=ISIK)
    if sen.ad == "Yangın":
        n = 150
        xy0 = rng.uniform(-0.9 * alan, 0.9 * alan, (n, 2))
        z0, hiz, boy = rng.uniform(0, 0.9, n), rng.uniform(0.01, 0.03, n), rng.uniform(3, 7, n)
        zt = fz.yuzey(xy0[:, 0], xy0[:, 1], e)

        def yangin(n_, p, sr):
            h = (z0 + hiz * n_) % 0.9
            u = h / 0.9
            renk = [f"rgba({int(255 * (1 - a) + 90 * a)},{int(120 * (1 - a) + 90 * a)},{int(30 * (1 - a) + 90 * a)},"
                    f"{0.9 * (1 - a) + 0.25 * a:.2f})" for a in u]
            return go.Scatter3d(x=xy0[:, 0] + 0.03 * np.sin(0.2 * n_ + 9 * z0), y=xy0[:, 1] + 0.03 * np.cos(0.17 * n_ + 7 * z0),
                                z=zt + 0.02 + h, mode="markers", hoverinfo="skip",
                                marker=dict(size=boy * (0.5 + u), color=renk))
        return yangin
    if sen.ad == "Deprem":
        n = 100
        off, z0, hiz = rng.normal(0, 0.22, (n, 2)), rng.uniform(0, 0.55, n), rng.uniform(0.012, 0.035, n)

        def toz(n_, p, sr):
            h = 0.55 - ((z0 + hiz * n_) % 0.55)
            return go.Scatter3d(x=p[0] + off[:, 0], y=p[1] + off[:, 1], z=p[2] + 0.02 + h, mode="markers",
                                hoverinfo="skip", marker=dict(size=1.5 + 2.2 * float(np.clip(sr - 1, 0, 3)),
                                                               color="rgba(150,138,122,0.7)"))
        return toz
    return None


def _kabuk_izleri(kabuk, esik_g, esik_r):
    kon, sn = kabuk
    return [go.Isosurface(x=kon[:, 0], y=kon[:, 1], z=kon[:, 2], value=sn, isomin=e - 0.01, isomax=e + 0.01,
                          surface_count=1, caps=dict(x_show=False, y_show=False, z_show=False),
                          colorscale=[[0, renk], [1, renk]], showscale=False, opacity=op, hoverinfo="skip")
            for e, renk, op in ((esik_g, RENK[0], 0.30), (esik_r, RENK[2], 0.16))]


def sahne_figuru(sistem, sen, yor, ts, kalite="Dengeli", alan=2.0, kapsama=None, takip=False,
                 kamera=None, kabuk=None, efekt=True):
    if kamera is None:
        kamera = "Robotu takip et" if takip else "Genel görünüm"
    k = KALITE[kalite]
    e = yor.get("enkaz", fz.VARSAYILAN)
    rng = np.random.default_rng(7 + e.tohum)
    g = np.linspace(-alan, alan, k["zemin"])
    X, Y = np.meshgrid(g, g)
    Z = fz.yuzey(X, Y, e)
    nS = yor["normal_sensor"]
    a, b = sistem.robot.yaricap, sistem.sensor.yaricap
    t, konum = yor["t"], yor["konum"]
    idx = np.linspace(0, len(t) - 1, k["kare"]).astype(int)
    snr = np.clip(ts["snr_db"], -30, None)
    yer = ts["d"] * 100
    alan_k = alan**2 / 1.5

    fig = make_subplots(
        rows=2, cols=2, column_widths=[0.68, 0.32], horizontal_spacing=0.05, vertical_spacing=0.16,
        specs=[[{"type": "scene", "rowspan": 2}, {"type": "xy"}], [None, {"type": "xy"}]],
        subplot_titles=("", "Sinyal/gürültü oranı (dB)", "Sensöre uzaklık (cm)"))
    ind, say = {}, [0]

    def ekle(izi, ad, row=1, col=1):
        fig.add_trace(izi, row=row, col=col)
        ind[ad] = say[0]
        say[0] += 1

    zemin = dict(x=X, y=Y, z=Z, opacity=0.62, showscale=False, hoverinfo="skip",
                 colorscale=[[0, "#3b362f"], [0.5, "#6b6258"], [1, "#a39887"]],
                 lighting=dict(ambient=0.5, diffuse=0.8, specular=0.15, roughness=0.9), lightposition=ISIK)
    if k["kontur"]:
        zemin["contours"] = dict(z=dict(show=True, usecolormap=False, color="#2e2a25", width=1,
                                        start=0.03, end=round(float(Z.max()), 2), size=0.03))
    ekle(go.Surface(**zemin), "zemin")
    if kapsama is not None:
        Xc, Yc, Zc, Dc = kapsama
        ekle(go.Surface(x=Xc, y=Yc, z=Zc + 0.008, surfacecolor=Dc, colorscale=DURUM_SKALA, cmin=0, cmax=2,
                        showscale=False, opacity=0.42, hoverinfo="skip",
                        lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0)), "kapsama")
    esik_g, esik_r = fz.snr_esigi_db(fz.BER_GUVENLI), fz.snr_esigi_db(fz.BER_RISKLI)
    if kabuk is not None:
        for j, iz in enumerate(_kabuk_izleri(kabuk, esik_g, esik_r)):
            ekle(iz, f"kabuk{j}")
    ekle(_enkaz_parcalari(rng, int(14 * alan_k * k["enkaz"] * e.yogunluk), alan, e), "enkaz")
    if sen.metal > 0:
        kiris = _metal_kirisler(rng, int(16 * sen.metal * alan_k * k["enkaz"] * e.yogunluk), alan, e)
        if kiris is not None:
            ekle(kiris, "kiris_metal")
        ekle(_donatilar(rng, int(60 * sen.metal * alan_k), alan, e), "donati")

    nu, nv = k["tor"]
    ya, yb, yc = _torus_yuzler(nu, nv)
    sp = _torus(np.zeros(3), nS, b, 0.006, nu, nv)
    ekle(go.Mesh3d(x=sp[:, 0], y=sp[:, 1], z=sp[:, 2], i=ya, j=yb, k=yc, color=BAKIR,
                   lighting=IS_ISIGI, lightposition=ISIK, hoverinfo="skip"), "sensor")
    i0 = idx[0]
    d0 = int(ts["durum"][i0])
    kenar = dict(color="#f2efe8", width=2)
    ekle(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers", hoverinfo="skip",
                      marker=dict(size=9, color=RENK[d0], line=kenar)), "led")
    rp = _torus(konum[i0], yor["normal"][i0], a, 0.008, nu, nv)
    ekle(go.Mesh3d(x=rp[:, 0], y=rp[:, 1], z=rp[:, 2], i=ya, j=yb, k=yc, color=BAKIR,
                   lighting=IS_ISIGI, lightposition=ISIK, hoverinfo="skip"), "bobin")
    gv = _robot_govde(konum[i0], yor["normal"][i0], yor["yon"][i0])
    ekle(go.Mesh3d(x=gv[:, 0], y=gv[:, 1], z=gv[:, 2], i=_GOVDE_YUZ[:, 0], j=_GOVDE_YUZ[:, 1],
                   k=_GOVDE_YUZ[:, 2], vertexcolor=_GOVDE_RENK, flatshading=True,
                   lighting=IS_ISIGI, lightposition=ISIK, hoverinfo="skip"), "govde")
    cizgi = lambda p, n: _alan_cizgileri(p, n, a, k["aci"], k["ls"])
    ekle(go.Scatter3d(x=cizgi(konum[i0], yor["normal"][i0])[0], y=cizgi(konum[i0], yor["normal"][i0])[1],
                      z=cizgi(konum[i0], yor["normal"][i0])[2], mode="lines",
                      line=dict(color=RENK[d0], width=2), opacity=0.5, hoverinfo="skip"), "alan")
    ekle(go.Scatter3d(x=[konum[i0][0], 0], y=[konum[i0][1], 0], z=[konum[i0][2], 0], mode="lines",
                      line=dict(color=RENK[d0], width=5, dash="dot"), hoverinfo="skip"), "kiris")
    ekle(go.Scatter3d(x=konum[:, 0], y=konum[:, 1], z=konum[:, 2], mode="lines", hoverinfo="skip",
                      line=dict(color=ts["durum"], colorscale=DURUM_SKALA, cmin=0, cmax=2, width=6)), "rota")
    dinamik = ["led", "bobin", "govde", "alan", "kiris"]
    if k["halka"]:
        hx, hy, hz = _halkalar(0.0, e)
        ekle(go.Scatter3d(x=hx, y=hy, z=hz, mode="lines", line=dict(color=RENK[d0], width=3), opacity=0.55,
                          hoverinfo="skip"), "halka")
        dinamik.append("halka")

    ekle(go.Scatter(x=t, y=snr, mode="lines", line=dict(color="#c9c2b4", width=2), hoverinfo="skip"), "snr", 1, 2)
    ekle(go.Scatter(x=[t[i0]], y=[snr[i0]], mode="markers", hoverinfo="skip",
                    marker=dict(size=12, color=RENK[d0], line=kenar)), "snr_imlec", 1, 2)
    ekle(go.Scatter(x=t, y=yer, mode="lines", line=dict(color="#c9c2b4", width=2), hoverinfo="skip"), "yer", 2, 2)
    ekle(go.Scatter(x=[t[i0]], y=[yer[i0]], mode="markers", hoverinfo="skip",
                    marker=dict(size=12, color=RENK[d0], line=kenar)), "yer_imlec", 2, 2)
    for esik, renk, ad in ((esik_g, RENK[0], "e1"), (esik_r, RENK[2], "e2")):
        ekle(go.Scatter(x=[0, t[-1]], y=[esik, esik], mode="lines", hoverinfo="skip",
                        line=dict(color=renk, dash="dash", width=1)), ad, 1, 2)
    sars = yor.get("sarsinti", np.ones(len(t)))
    efekt_fn = _efekt(sen, alan, e) if efekt else None
    if efekt_fn is not None:
        ekle(efekt_fn(0, konum[i0], sars[i0]), "efekt")
        dinamik.append("efekt")
    dinamik += ["snr_imlec", "yer_imlec"]
    ids = [ind[d] for d in dinamik]

    lejant = dict(xref="paper", yref="paper", x=0.005, y=0.045, xanchor="left", yanchor="bottom", showarrow=False,
                  align="left", bgcolor="rgba(20,23,26,.7)", borderpad=6, font=dict(size=12, color="#c9c2b4"),
                  text=(f"<span style='color:{RENK[0]}'>●</span> Güvenli  <span style='color:{RENK[1]}'>●</span> Riskli  "
                        f"<span style='color:{RENK[2]}'>●</span> Kopuk  | Zemin renkleri: robot orada olsaydı bağlantı durumu"
                        if kapsama is not None else
                        f"<span style='color:{RENK[0]}'>●</span> Güvenli  <span style='color:{RENK[1]}'>●</span> Riskli  "
                        f"<span style='color:{RENK[2]}'>●</span> Kopuk"))
    temel = list(fig.layout.annotations) + [lejant]
    zr = (-0.25, max(0.75, float(Z.max()) + 0.45))
    az = 0.35 * (zr[1] - zr[0])
    merkezler = np.stack([np.convolve(np.pad(konum[idx, c], 3, mode="edge"), np.ones(7) / 7, "valid") for c in range(3)], axis=1)

    rng_kam = np.random.default_rng(11)
    sarsinti_gurultusu = 0.02 if (efekt and sen.ad == "Deprem") else 0.0
    kamera_hareketli = kamera in ("Robotu takip et", "Sinematik uçuş") or sarsinti_gurultusu > 0
    kareler = []
    for n_, i in enumerate(idx):
        p, n, yon, dur = konum[i], yor["normal"][i], yor["yon"][i], int(ts["durum"][i])
        c = RENK[dur]
        rp = _torus(p, n, a, 0.008, nu, nv)
        gv = _robot_govde(p, n, yon)
        fx, fy, fz_ = cizgi(p, n)
        imlec = dict(size=12, color=c, line=kenar)
        veri = [go.Scatter3d(marker=dict(size=9, color=c, line=kenar)),
                go.Mesh3d(x=rp[:, 0], y=rp[:, 1], z=rp[:, 2]),
                go.Mesh3d(x=gv[:, 0], y=gv[:, 1], z=gv[:, 2]),
                go.Scatter3d(x=fx, y=fy, z=fz_, line=dict(color=c, width=2)),
                go.Scatter3d(x=[p[0], 0], y=[p[1], 0], z=[p[2], 0], line=dict(color=c, width=5, dash="dot"))]
        if k["halka"]:
            hx, hy, hz = _halkalar((n_ * 0.04) % 1.0, e)
            veri.append(go.Scatter3d(x=hx, y=hy, z=hz, line=dict(color=c, width=3)))
        if efekt_fn is not None:
            veri.append(efekt_fn(n_, p, sars[i]))
        veri += [go.Scatter(x=[t[i]], y=[snr[i]], marker=imlec), go.Scatter(x=[t[i]], y=[yer[i]], marker=imlec)]
        yerlesim = dict(annotations=temel + [_hud(ts, t, i, dur)])
        if kamera_hareketli:
            yerlesim["scene"] = dict(camera=_kamera_ayar(kamera, n_, len(idx), merkezler[n_], alan, zr, az,
                                                         sarsinti_gurultusu * (sars[i] - 1), rng_kam))
        kareler.append(go.Frame(name=str(n_), traces=ids, layout=yerlesim, data=veri))
    fig.frames = kareler

    eksen = dict(visible=False, range=[-alan, alan])
    kam0 = _kamera_ayar(kamera, 0, len(idx), merkezler[0], alan, zr, az)
    etiket = lambda x, y, z, m, ax, ay: dict(x=x, y=y, z=z, text=m, showarrow=True, arrowcolor="#c9c2b4", arrowwidth=1,
                                            ax=ax, ay=ay, font=dict(color="#f2efe8", size=13), bgcolor="rgba(20,23,26,.75)")
    fig.update_layout(
        height=760, margin=dict(l=0, r=10, t=10, b=70), paper_bgcolor="#14171a", showlegend=False,
        font=dict(color="#c9c2b4", family="Barlow, sans-serif"),
        annotations=temel + [_hud(ts, t, i0, d0)],
        scene=dict(xaxis=eksen, yaxis=eksen, zaxis=dict(visible=False, range=list(zr)),
                   aspectmode="manual", aspectratio=dict(x=1, y=1, z=az), bgcolor="#14171a", camera=kam0,
                   annotations=[etiket(0, 0, 0, "Gömülü sensör", -60, 55),
                                etiket(0.05, 0.05, float(fz.yuzey(0.05, 0.05, e)) + 0.04, "Enkaz yığını", 55, -45)]),
        **_oynatici(t, idx))
    fig.update_xaxes(gridcolor="#2a2e33", zeroline=False, title_text="Zaman (s)", row=2, col=2)
    fig.update_xaxes(gridcolor="#2a2e33", zeroline=False, row=1, col=2)
    fig.update_yaxes(gridcolor="#2a2e33", zeroline=False)
    fig.update_xaxes(range=[0, t[-1]])
    return fig


def karsilastirma_figuru(sistem, sen_a, yor_a, ts_a, sen_b, yor_b, ts_b, alan=2.0, kare=90, kamera="Genel görünüm"):
    e = yor_a.get("enkaz", fz.VARSAYILAN)
    t = yor_a["t"]
    idx = np.linspace(0, len(t) - 1, kare).astype(int)
    a, b = sistem.robot.yaricap, sistem.sensor.yaricap
    esik_g, esik_r = fz.snr_esigi_db(fz.BER_GUVENLI), fz.snr_esigi_db(fz.BER_RISKLI)
    g = np.linspace(-alan, alan, 60)
    X, Y = np.meshgrid(g, g)
    Z = fz.yuzey(X, Y, e)
    nu, nv = KALITE["Hızlı"]["tor"]
    ya, yb, yc = _torus_yuzler(nu, nv)
    kenar = dict(color="#f2efe8", width=2)
    snr = [np.clip(x["snr_db"], -30, None) for x in (ts_a, ts_b)]
    zr = (-0.25, max(0.75, float(Z.max()) + 0.45))
    az = 0.35 * (zr[1] - zr[0])

    fig = make_subplots(
        rows=2, cols=2, row_heights=[0.74, 0.26], horizontal_spacing=0.02, vertical_spacing=0.1,
        specs=[[{"type": "scene"}, {"type": "scene"}], [{"type": "xy", "colspan": 2}, None]],
        subplot_titles=(sen_a.ad, sen_b.ad, "SNR karşılaştırması (dB)"))
    say, taraf = [0], []

    def ekle(izi, row, col):
        fig.add_trace(izi, row=row, col=col)
        say[0] += 1
        return say[0] - 1

    for j, (sen, yor, ts) in enumerate(((sen_a, yor_a, ts_a), (sen_b, yor_b, ts_b))):
        kol, rng, konum = j + 1, np.random.default_rng(7 + e.tohum), yor["konum"]
        ekle(go.Surface(x=X, y=Y, z=Z, opacity=0.62, showscale=False, hoverinfo="skip",
                        colorscale=[[0, "#3b362f"], [0.5, "#6b6258"], [1, "#a39887"]],
                        lighting=dict(ambient=0.5, diffuse=0.8, specular=0.15, roughness=0.9), lightposition=ISIK), 1, kol)
        ekle(_enkaz_parcalari(rng, int(14 * alan**2 / 1.5 * 0.8 * e.yogunluk), alan, e), 1, kol)
        if sen.metal > 0:
            kir = _metal_kirisler(rng, int(16 * sen.metal * alan**2 / 1.5), alan, e)
            if kir is not None:
                ekle(kir, 1, kol)
            ekle(_donatilar(rng, int(60 * sen.metal * alan**2 / 1.5), alan, e), 1, kol)
        sp = _torus(np.zeros(3), yor["normal_sensor"], b, 0.006, nu, nv)
        ekle(go.Mesh3d(x=sp[:, 0], y=sp[:, 1], z=sp[:, 2], i=ya, j=yb, k=yc, color=BAKIR, lighting=IS_ISIGI,
                       lightposition=ISIK, hoverinfo="skip"), 1, kol)
        ekle(go.Scatter3d(x=konum[:, 0], y=konum[:, 1], z=konum[:, 2], mode="lines", hoverinfo="skip",
                          line=dict(color=ts["durum"], colorscale=DURUM_SKALA, cmin=0, cmax=2, width=6)), 1, kol)
        i0 = idx[0]
        d0 = int(ts["durum"][i0])
        ids = {}
        ids["led"] = ekle(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers", hoverinfo="skip",
                                       marker=dict(size=9, color=RENK[d0], line=kenar)), 1, kol)
        rp = _torus(konum[i0], yor["normal"][i0], a, 0.008, nu, nv)
        ids["bobin"] = ekle(go.Mesh3d(x=rp[:, 0], y=rp[:, 1], z=rp[:, 2], i=ya, j=yb, k=yc, color=BAKIR,
                                      lighting=IS_ISIGI, lightposition=ISIK, hoverinfo="skip"), 1, kol)
        gv = _robot_govde(konum[i0], yor["normal"][i0], yor["yon"][i0])
        ids["govde"] = ekle(go.Mesh3d(x=gv[:, 0], y=gv[:, 1], z=gv[:, 2], i=_GOVDE_YUZ[:, 0], j=_GOVDE_YUZ[:, 1],
                                      k=_GOVDE_YUZ[:, 2], vertexcolor=_GOVDE_RENK, flatshading=True,
                                      lighting=IS_ISIGI, lightposition=ISIK, hoverinfo="skip"), 1, kol)
        ids["kiris"] = ekle(go.Scatter3d(x=[konum[i0][0], 0], y=[konum[i0][1], 0], z=[konum[i0][2], 0], mode="lines",
                                         line=dict(color=RENK[d0], width=5, dash="dot"), hoverinfo="skip"), 1, kol)
        fn = _efekt(sen, alan, e)
        sars = yor.get("sarsinti", np.ones(len(t)))
        if fn is not None:
            ids["efekt"] = ekle(fn(0, konum[i0], sars[i0]), 1, kol)
        taraf.append((ids, fn, sars))

    renkler = ("#c9c2b4", "#c47a3d")
    for j, ad in enumerate((sen_a.ad, sen_b.ad)):
        ekle(go.Scatter(x=t, y=snr[j], mode="lines", name=ad, line=dict(color=renkler[j], width=2)), 2, 1)
    imlec = [ekle(go.Scatter(x=[t[idx[0]]], y=[snr[j][idx[0]]], mode="markers", hoverinfo="skip",
                             marker=dict(size=12, color=renkler[j], line=kenar)), 2, 1) for j in range(2)]
    for esik, renk in ((esik_g, RENK[0]), (esik_r, RENK[2])):
        ekle(go.Scatter(x=[0, t[-1]], y=[esik, esik], mode="lines", hoverinfo="skip",
                        line=dict(color=renk, dash="dash", width=1)), 2, 1)

    temel = list(fig.layout.annotations)
    yerlesim0 = [_hud(ts_a, t, idx[0], int(ts_a["durum"][idx[0]]), 0.005),
                 _hud(ts_b, t, idx[0], int(ts_b["durum"][idx[0]]), 0.505)]
    merk = np.stack([np.convolve(np.pad(yor_a["konum"][idx, c], 3, mode="edge"), np.ones(7) / 7, "valid") for c in range(3)], axis=1)
    kareler = []
    for n_, i in enumerate(idx):
        ids_, veri, huds = [], [], []
        for j, (sen, yor, ts) in enumerate(((sen_a, yor_a, ts_a), (sen_b, yor_b, ts_b))):
            ids, fn, sars = taraf[j]
            p, n, yon, dur = yor["konum"][i], yor["normal"][i], yor["yon"][i], int(ts["durum"][i])
            c = RENK[dur]
            rp, gv = _torus(p, n, a, 0.008, nu, nv), _robot_govde(p, n, yon)
            ids_ += [ids["led"], ids["bobin"], ids["govde"], ids["kiris"]]
            veri += [go.Scatter3d(marker=dict(size=9, color=c, line=kenar)),
                     go.Mesh3d(x=rp[:, 0], y=rp[:, 1], z=rp[:, 2]),
                     go.Mesh3d(x=gv[:, 0], y=gv[:, 1], z=gv[:, 2]),
                     go.Scatter3d(x=[p[0], 0], y=[p[1], 0], z=[p[2], 0], line=dict(color=c, width=5, dash="dot"))]
            if fn is not None:
                ids_.append(ids["efekt"])
                veri.append(fn(n_, p, sars[i]))
            huds.append(_hud(ts, t, i, dur, 0.005 + 0.5 * j))
        for j, ts in enumerate((ts_a, ts_b)):
            ids_.append(imlec[j])
            veri.append(go.Scatter(x=[t[i]], y=[snr[j][i]], marker=dict(size=12, color=renkler[j], line=kenar)))
        kareler.append(go.Frame(name=str(n_), traces=ids_, data=veri, layout=dict(annotations=temel + huds)))
    fig.frames = kareler

    eksen = dict(visible=False, range=[-alan, alan])
    sahne_d = dict(xaxis=eksen, yaxis=eksen, zaxis=dict(visible=False, range=list(zr)), aspectmode="manual",
                   aspectratio=dict(x=1, y=1, z=az), bgcolor="#14171a",
                   camera=_kamera_ayar(kamera if kamera in _SABIT_KAMERA else "Genel görünüm", 0, kare, merk[0], alan, zr, az))
    fig.update_layout(height=760, margin=dict(l=0, r=10, t=30, b=70), paper_bgcolor="#14171a", showlegend=True,
                      legend=dict(x=0.01, y=0.24, bgcolor="rgba(0,0,0,0)"),
                      font=dict(color="#c9c2b4", family="Barlow, sans-serif"),
                      annotations=temel + yerlesim0, scene=sahne_d, scene2=dict(sahne_d), **_oynatici(t, idx))
    fig.update_xaxes(gridcolor="#2a2e33", zeroline=False, title_text="Zaman (s)", range=[0, t[-1]], row=2, col=1)
    fig.update_yaxes(gridcolor="#2a2e33", zeroline=False, row=2, col=1)
    return fig
