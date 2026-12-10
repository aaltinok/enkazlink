"""Animasyonları sunum için dışa aktarma: bağımsız HTML, PNG kare, GIF ve MP4."""
import io
import os
import tempfile

import plotly.graph_objects as go


def html_bayt(fig):
    """Animasyonlu, tek dosyalık HTML (Plotly CDN'den yüklenir)."""
    return fig.to_html(include_plotlyjs="cdn", full_html=True, auto_play=False,
                       config=dict(displaylogo=False)).encode("utf-8")


def kare_figuru(fig, i, genislik=1280, yukseklik=720):
    """Animasyonun i. karesini sabit bir şekil olarak kurar."""
    f = go.Figure(fig)
    kare = fig.frames[i]
    for ind, iz in zip(kare.traces, kare.data):
        veri = iz.to_plotly_json()
        veri.pop("type", None)
        f.data[ind].update(veri)
    if kare.layout:
        f.update_layout(kare.layout.to_plotly_json())
    f.update_layout(updatemenus=[], sliders=[], width=genislik, height=yukseklik)
    return f


def kare_png(fig, i, genislik=1280, yukseklik=720):
    return kare_figuru(fig, i, genislik, yukseklik).to_image(format="png", width=genislik, height=yukseklik)


def animasyon_yaz(fig, bicim="gif", adim=3, fps=12, genislik=1280, yukseklik=720, ilerleme=None):
    """Kareleri kaleido ile çizip GIF veya MP4 baytı döndürür (kaleido, imageio, imageio-ffmpeg gerekir)."""
    import imageio.v2 as imageio
    kareler = []
    secilen = list(range(0, len(fig.frames), max(1, adim)))
    for n, i in enumerate(secilen):
        kareler.append(imageio.imread(io.BytesIO(kare_png(fig, i, genislik, yukseklik))))
        if ilerleme:
            ilerleme((n + 1) / len(secilen))
    if bicim == "gif":
        tampon = io.BytesIO()
        imageio.mimsave(tampon, kareler, format="GIF", fps=fps)
        return tampon.getvalue()
    with tempfile.TemporaryDirectory() as d:
        yol = os.path.join(d, "animasyon.mp4")
        imageio.mimsave(yol, kareler, fps=fps, codec="libx264")
        with open(yol, "rb") as f:
            return f.read()
