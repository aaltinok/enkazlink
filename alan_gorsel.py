"""Manyetik alan kesiti ve 3B güvenilirlik hacmi grafikleri."""
import numpy as np
import plotly.graph_objects as go

import fizik as fz
from sahne import BAKIR, IS_ISIGI, ISIK, RENK, _torus, _torus_yuzler

GRAF = dict(paper_bgcolor="#14171a", plot_bgcolor="#1a1d21", font=dict(color="#c9c2b4"),
            margin=dict(l=55, r=25, t=45, b=45))
ALAN_SKALA = [[0, "#10141a"], [0.3, "#2a3a6b"], [0.55, "#a14d7a"], [0.8, "#e0802f"], [1, "#fff2cc"]]


def _halka_izdusum(sistem_bobin, merkez, normal, u, ns=72):
    nokta, _ = fz._halka(np.asarray(merkez, float), np.asarray(normal, float), sistem_bobin.yaricap, ns)
    nokta = np.vstack([nokta, nokta[:1]])
    return nokta @ u, nokta[:, 2]


def kesit_figuru(k, sistem, konum, normal, normal_sensor, enkaz, durum=None):
    """Düşey kesitte |B| (µT, log), alan çizgileri, bobin izdüşümleri ve enkaz profili."""
    u = k["u"]
    logb = np.log10(np.maximum(k["B"] * 1e6, 1e-6))
    f = go.Figure()
    f.add_trace(go.Heatmap(x=k["s"], y=k["z"], z=np.clip(logb, -2, 3), colorscale=ALAN_SKALA, zsmooth="best",
                           colorbar=dict(title="log₁₀|B| (µT)", thickness=12),
                           hovertemplate="s=%{x:.2f} m, z=%{y:.2f} m<br>log₁₀|B|=%{z:.2f}<extra></extra>"))
    f.add_trace(go.Contour(x=k["s"], y=k["z"], z=np.clip(logb, -2, 3), showscale=False, hoverinfo="skip",
                           contours=dict(coloring="none", start=-2, end=3, size=0.5),
                           line=dict(color="rgba(242,239,232,.28)", width=1)))
    xs, ys = [], []
    for c in k["cizgiler"]:
        xs += [*c[:, 0], np.nan]
        ys += [*c[:, 1], np.nan]
    f.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(242,239,232,.6)", width=1.3),
                           hoverinfo="skip", name="Alan çizgileri"))
    zemin = fz.yuzey(k["s"] * u[0], k["s"] * u[1], enkaz)
    f.add_trace(go.Scatter(x=k["s"], y=np.full_like(k["s"], k["z"][0]), mode="lines", line=dict(width=0),
                           hoverinfo="skip", showlegend=False))
    f.add_trace(go.Scatter(x=k["s"], y=zemin, mode="lines", fill="tonexty", fillcolor="rgba(107,98,88,.65)",
                           line=dict(color="#a39887", width=2), name="Enkaz yüzeyi", hoverinfo="skip"))
    rx, ry = _halka_izdusum(sistem.robot, konum, normal, u)
    f.add_trace(go.Scatter(x=rx, y=ry, mode="lines", line=dict(color=BAKIR, width=5), name="Robot bobini"))
    sx, sy = _halka_izdusum(sistem.sensor, np.zeros(3), normal_sensor, u)
    f.add_trace(go.Scatter(x=sx, y=sy, mode="lines", line=dict(color="#f2efe8", width=4), name="Sensör bobini"))
    renk = RENK[0] if durum is None else RENK[int(durum)]
    f.add_trace(go.Scatter(x=[0], y=[0], mode="markers", showlegend=False, hoverinfo="skip",
                           marker=dict(size=12, color=renk, line=dict(color="#f2efe8", width=2))))
    f.update_layout(height=520, **GRAF, showlegend=True, legend=dict(x=0.01, y=0.99, bgcolor="rgba(20,23,26,.6)"))
    f.update_xaxes(title_text="Kesit düzleminde yatay uzaklık (m)", gridcolor="#2a2e33", zeroline=False)
    f.update_yaxes(title_text="Yükseklik (m)", gridcolor="#2a2e33", zeroline=False, scaleanchor="x", scaleratio=1)
    return f


def hacim_figuru(konum, snr, sistem, sen, yor, enkaz, yaricap=0.8):
    """Sensör çevresinde güvenli ve kopuk SNR eşiklerinin 3B kabukları ve rota."""
    esik_g, esik_r = fz.snr_esigi_db(fz.BER_GUVENLI), fz.snr_esigi_db(fz.BER_RISKLI)
    f = go.Figure()
    for e, renk, op, ad in ((esik_g, RENK[0], 0.32, "Güvenli sınırı"), (esik_r, RENK[2], 0.16, "Kopma sınırı")):
        f.add_trace(go.Isosurface(x=konum[:, 0], y=konum[:, 1], z=konum[:, 2], value=snr, isomin=e - 0.01,
                                  isomax=e + 0.01, surface_count=1, caps=dict(x_show=False, y_show=False, z_show=False),
                                  colorscale=[[0, renk], [1, renk]], showscale=False, opacity=op, name=ad,
                                  showlegend=True, hoverinfo="skip"))
    g = np.linspace(-yaricap, yaricap, 50)
    X, Y = np.meshgrid(g, g)
    f.add_trace(go.Surface(x=X, y=Y, z=fz.yuzey(X, Y, enkaz), opacity=0.55, showscale=False, hoverinfo="skip",
                           colorscale=[[0, "#3b362f"], [1, "#a39887"]], lighting=dict(ambient=0.5, diffuse=0.8),
                           lightposition=ISIK))
    b = sistem.sensor.yaricap
    sp = _torus(np.zeros(3), yor["normal_sensor"], b * 1.5, 0.008, 40, 8)
    ya, yb, yc = _torus_yuzler(40, 8)
    f.add_trace(go.Mesh3d(x=sp[:, 0], y=sp[:, 1], z=sp[:, 2], i=ya, j=yb, k=yc, color=BAKIR,
                          lighting=IS_ISIGI, lightposition=ISIK, hoverinfo="skip", name="Sensör"))
    p = yor["konum"]
    ic = (np.abs(p[:, 0]) <= yaricap) & (np.abs(p[:, 1]) <= yaricap) & (p[:, 2] <= konum[:, 2].max())
    if ic.any():
        f.add_trace(go.Scatter3d(x=p[ic, 0], y=p[ic, 1], z=p[ic, 2], mode="lines", name="Robot rotası",
                                 line=dict(color="#f2efe8", width=5), hoverinfo="skip"))
    f.update_layout(height=620, paper_bgcolor="#14171a", font=dict(color="#c9c2b4"), margin=dict(l=0, r=0, t=10, b=0),
                    showlegend=True, legend=dict(x=0.01, y=0.99, bgcolor="rgba(20,23,26,.6)"),
                    scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False),
                               zaxis=dict(visible=False, range=[-0.05, konum[:, 2].max()]), aspectmode="data",
                               bgcolor="#14171a", camera=dict(eye=dict(x=1.5, y=-1.6, z=0.9))))
    return f
