"""Hipotez testi grafikleri."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import fizik as fz
from sahne import RENK

GRAF = dict(paper_bgcolor="#14171a", plot_bgcolor="#1a1d21", font=dict(color="#c9c2b4"),
            margin=dict(l=55, r=25, t=45, b=45))
IZGARA = "#2a2e33"
SENARYO_RENK = {"Referans": "#7d8b99", "Sel": "#3f7fb5", "Yangın": "#d6453d", "Deprem": "#c47a3d"}
DURUM_SKALA = [[0, RENK[0]], [0.33, RENK[0]], [0.34, RENK[1]], [0.66, RENK[1]], [0.67, RENK[2]], [1, RENK[2]]]
SICAK = [[0, "#d6453d"], [0.5, "#e0a526"], [1, "#3fb59b"]]
SOGUK = [[0, "#1a1d21"], [0.5, "#2f6f8f"], [1, "#3fb59b"]]


def _duzen(f, yukseklik=380):
    f.update_layout(height=yukseklik, **GRAF)
    f.update_xaxes(gridcolor=IZGARA, zeroline=False)
    f.update_yaxes(gridcolor=IZGARA, zeroline=False)
    return f


def gostergeler(sonuclar):
    f = go.Figure()
    n = len(sonuclar)
    for i, r in enumerate(sonuclar):
        deger, esik, yon, birim = r.metrik
        ust = max(2 * esik, deger * 1.25)
        iyi, kotu = ([0, esik], [esik, ust]) if yon == "az" else ([esik, ust], [0, esik])
        f.add_trace(go.Indicator(
            mode="gauge+number", value=float(deger),
            number=dict(suffix=birim, valueformat=".0f" if esik > 5 else ".1f", font=dict(size=28, color="#f2efe8")),
            title=dict(text=f"{r.kod} · {r.baslik}", font=dict(size=13)),
            domain=dict(x=[i / n + 0.015, (i + 1) / n - 0.015], y=[0, 0.8]),
            gauge=dict(axis=dict(range=[0, ust], tickcolor="#6b6258"), bar=dict(color="#f2efe8", thickness=0.28),
                       bgcolor="#1a1d21", borderwidth=0,
                       steps=[dict(range=iyi, color="rgba(63,181,155,.55)"), dict(range=kotu, color="rgba(214,69,61,.55)")],
                       threshold=dict(line=dict(color="#f2efe8", width=3), thickness=0.85, value=float(esik)))))
    f.update_layout(height=250, paper_bgcolor="#14171a", font=dict(color="#c9c2b4"), margin=dict(l=10, r=10, t=40, b=0))
    return f


def _h1(r):
    v = r.veri
    f = make_subplots(rows=1, cols=2, subplot_titles=("Bit hata oranı ve geçiş bandı", "M – uzaklık (log-log)"),
                      horizontal_spacing=0.09)
    f.add_trace(go.Scatter(x=100 * v["d"], y=np.maximum(v["ber"], 1e-12), line=dict(color="#c9c2b4", width=3),
                           hovertemplate="%{x:.0f} cm<br>BER %{y:.1e}<extra></extra>"), 1, 1)
    f.add_vrect(x0=100 * v["d1"], x1=100 * v["d2"], fillcolor=RENK[1], opacity=0.3, line_width=0, row=1, col=1)
    f.add_vrect(x0=0, x1=100 * v["d1"], fillcolor=RENK[0], opacity=0.08, line_width=0, row=1, col=1)
    f.add_vrect(x0=100 * v["d2"], x1=160, fillcolor=RENK[2], opacity=0.08, line_width=0, row=1, col=1)
    f.add_hline(y=fz.BER_GUVENLI, line=dict(color=RENK[0], dash="dash"), row=1, col=1)
    f.add_hline(y=fz.BER_RISKLI, line=dict(color=RENK[2], dash="dash"), row=1, col=1)
    f.add_trace(go.Scatter(x=[50 * (v["d1"] + v["d2"])], y=[3e-8], mode="text", showlegend=False,
                           text=[f"geçiş bandı<br>{100 * (v['d2'] - v['d1']):.0f} cm"],
                           textfont=dict(color="#f2efe8", size=12)), 1, 1)
    f.update_yaxes(type="log", range=[-12, 0], title_text="BER", row=1, col=1)
    f.update_xaxes(title_text="Uzaklık (cm)", range=[0, 160], row=1, col=1)

    d, m = v["d"], v["m"] * 1e9
    ref = m[np.argmin(abs(d - 0.6))] * (0.6 / d) ** 3
    f.add_trace(go.Scatter(x=100 * d, y=m, name="Neumann", line=dict(color="#c47a3d", width=3)), 1, 2)
    f.add_trace(go.Scatter(x=100 * d, y=ref, name="1/d³ referansı", line=dict(color="#c9c2b4", dash="dash")), 1, 2)
    f.add_trace(go.Scatter(x=[100 * d[len(d) // 2]], y=[m[len(d) // 2]], mode="text", showlegend=False,
                           text=[f"eğim = {v['egim']:.2f}"], textposition="top right",
                           textfont=dict(color="#f2efe8", size=13)), 1, 2)
    f.update_xaxes(type="log", title_text="Uzaklık (cm)", row=1, col=2)
    f.update_yaxes(type="log", title_text="M (nH)", row=1, col=2)
    f.update_layout(showlegend=True, legend=dict(x=0.62, y=0.98, bgcolor="rgba(0,0,0,0)"))
    return [_duzen(f)]


def _h2(r):
    v = r.veri
    f = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.1,
                      subplot_titles=("Menzil haritası (cm): eğim × yanal kayma", "Eğimle menzil kaybının hızlanması"))
    f.add_trace(go.Heatmap(x=100 * v["kayma"], y=v["egim"], z=100 * v["izgara"], colorscale=SICAK, showscale=False,
                           texttemplate="%{z:.0f}", textfont=dict(color="#10201c", size=13),
                           hovertemplate="kayma %{x:.0f} cm, eğim %{y}°<br>menzil %{z:.0f} cm<extra></extra>"), 1, 1)
    f.update_xaxes(title_text="Yanal kayma (cm)", row=1, col=1)
    f.update_yaxes(title_text="Robot eğimi (°)", row=1, col=1)
    e, m = v["egim"], 100 * v["menzil_e"]
    f.add_trace(go.Scatter(x=e, y=m, mode="lines+markers", name="Model", line=dict(color="#c47a3d", width=3),
                           marker=dict(size=9)), 1, 2)
    f.add_trace(go.Scatter(x=[e[0], e[-1]], y=[m[0], m[-1]], mode="lines", name="Doğrusal kayıp",
                           line=dict(color="#c9c2b4", dash="dash")), 1, 2)
    f.add_trace(go.Scatter(x=np.r_[e, e[::-1]], y=np.r_[m, np.interp(e, [e[0], e[-1]], [m[0], m[-1]])[::-1]],
                           fill="toself", fillcolor="rgba(214,69,61,.18)", line=dict(width=0), hoverinfo="skip",
                           showlegend=False), 1, 2)
    f.update_xaxes(title_text="Eğim (°)", row=1, col=2)
    f.update_yaxes(title_text="Menzil (cm)", row=1, col=2)
    f.update_layout(showlegend=True, legend=dict(x=0.62, y=0.98, bgcolor="rgba(0,0,0,0)"))
    return [_duzen(f, 400)]


def _h3(r):
    v = r.veri
    f = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4], horizontal_spacing=0.1,
                      subplot_titles=("Senaryolara göre BER – uzaklık", "Maksimum güvenilir menzil (cm)"))
    for ad, ber in v["egriler"].items():
        f.add_trace(go.Scatter(x=100 * v["d"], y=np.maximum(ber, 1e-12), name=ad,
                               line=dict(color=SENARYO_RENK[ad], width=3)), 1, 1)
    f.add_hline(y=fz.BER_GUVENLI, line=dict(color=RENK[0], dash="dash"), row=1, col=1)
    f.update_yaxes(type="log", range=[-12, 0], title_text="BER", row=1, col=1)
    f.update_xaxes(title_text="Uzaklık (cm)", row=1, col=1)
    sira = sorted(v["menzil"], key=v["menzil"].get)
    f.add_trace(go.Bar(y=sira, x=[100 * v["menzil"][a] for a in sira], orientation="h", showlegend=False,
                       marker_color=[SENARYO_RENK[a] for a in sira],
                       text=[f"{100 * v['menzil'][a]:.0f}" for a in sira], textposition="outside"), 1, 2)
    f.update_xaxes(rangemode="tozero", row=1, col=2)
    f.update_layout(showlegend=True, legend=dict(x=0.3, y=0.1, bgcolor="rgba(0,0,0,0)"))
    return [_duzen(f)]


def _h4(r):
    v = r.veri
    f = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                      subplot_titles=("0,5 m'de SNR – frekans", "SNR haritası: iletkenlik × frekans"))
    for (sg, snr), renk in zip(v["egriler"].items(), ("#3f7fb5", "#3fb59b", "#d6453d")):
        f.add_trace(go.Scatter(x=v["f"] / 1e3, y=snr, name=f"σ = {sg} S/m", line=dict(color=renk, width=3)), 1, 1)
        i = int(np.argmax(snr))
        f.add_trace(go.Scatter(x=[v["f"][i] / 1e3], y=[snr[i]], mode="markers", showlegend=False,
                               marker=dict(size=13, color=renk, line=dict(color="#f2efe8", width=2))), 1, 1)
    f.update_xaxes(type="log", title_text="Frekans (kHz)", row=1, col=1)
    f.update_yaxes(title_text="SNR (dB)", row=1, col=1)
    f.add_trace(go.Heatmap(x=v["f"] / 1e3, y=v["sg"], z=np.clip(v["izgara"], -20, None), colorscale=SOGUK,
                           colorbar=dict(title="dB", thickness=10, len=0.8),
                           hovertemplate="%{x:.0f} kHz, σ=%{y:.2f}<br>%{z:.1f} dB<extra></extra>"), 1, 2)
    opt = v["f"][np.argmax(v["izgara"], axis=1)] / 1e3
    f.add_trace(go.Scatter(x=opt, y=v["sg"], mode="lines+markers", name="Optimum", line=dict(color="#f2efe8", width=3),
                           marker=dict(size=7)), 1, 2)
    f.update_xaxes(type="log", title_text="Frekans (kHz)", row=1, col=2)
    f.update_yaxes(type="log", title_text="İletkenlik (S/m)", row=1, col=2)
    f.update_layout(showlegend=True, legend=dict(x=0.02, y=0.12, bgcolor="rgba(0,0,0,0)"))
    return [_duzen(f, 410)]


def _h5(r):
    v, o = r.veri, r.veri["ornek"]
    harita = make_subplots(rows=1, cols=2, horizontal_spacing=0.06,
                           subplot_titles=("Sabit rota (üstten görünüm)", "Kilitlenen rota (üstten görünüm)"))
    for kol, xy, durum in ((1, o["xy0"], o["d0"]), (2, o["xy1"], o["d1"])):
        harita.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="lines", line=dict(color="#4a4f55", width=1),
                                    hoverinfo="skip", showlegend=False), 1, kol)
        harita.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", showlegend=False, hoverinfo="skip",
                                    marker=dict(size=6, color=durum, colorscale=DURUM_SKALA, cmin=0, cmax=2)), 1, kol)
        harita.add_trace(go.Scatter(x=[0], y=[0], mode="markers+text", text=["sensör"], textposition="top center",
                                    showlegend=False, textfont=dict(color="#f2efe8"),
                                    marker=dict(symbol="star", size=16, color="#f2efe8")), 1, kol)
    harita.update_xaxes(title_text="x (m)")
    harita.update_yaxes(title_text="y (m)", col=1)
    harita.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)
    harita.update_yaxes(scaleanchor="x2", scaleratio=1, row=1, col=2)

    serit = go.Figure(go.Heatmap(z=[o["d0"], o["d1"]], x=o["t"], y=["Sabit", "Kilitlenen"], zmin=0, zmax=2,
                                 colorscale=DURUM_SKALA, showscale=False, xgap=0, ygap=3,
                                 hovertemplate="t=%{x:.0f} s<extra></extra>"))
    serit.update_xaxes(title_text="Zaman (s): yeşil güvenli, sarı riskli, kırmızı kopuk")
    serit.update_layout(title="Aynı koşunun durum şeridi")

    k = np.arange(len(v["temel"]))
    dumbbell = go.Figure()
    dumbbell.add_trace(go.Scatter(x=np.repeat(k, 3), y=np.ravel(np.c_[v["temel"], v["adapt"], np.full(len(k), np.nan)]),
                                  mode="lines", line=dict(color="#6b6258", width=2), hoverinfo="skip", showlegend=False))
    dumbbell.add_trace(go.Scatter(x=k, y=v["temel"], mode="markers", name="Sabit rota", marker=dict(size=12, color=RENK[2])))
    dumbbell.add_trace(go.Scatter(x=k, y=v["adapt"], mode="markers", name="Kilitlenen rota", marker=dict(size=12, color=RENK[0])))
    dumbbell.update_xaxes(title_text="Monte Carlo koşusu", dtick=1)
    dumbbell.update_yaxes(title_text="Güvenilir süre (%)", rangemode="tozero")
    dumbbell.update_layout(title="Her koşuda güvenilir süre", showlegend=True, legend=dict(x=0.01, y=0.98, bgcolor="rgba(0,0,0,0)"))
    return [_duzen(harita, 420), _duzen(serit, 230), _duzen(dumbbell, 340)]


def hipotez_grafikleri(r):
    return {"H1": _h1, "H2": _h2, "H3": _h3, "H4": _h4, "H5": _h5}[r.kod](r)
