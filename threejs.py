"""Three.js ile sinematik sahne üreticisi."""
import json

import numpy as np

import fizik as fz
from sahne import BETON, RENK

CDN = "https://cdn.jsdelivr.net/npm/three@0.128.0"
BETAKLAR = ["#%02x%02x%02x" % tuple(c) for c in BETON]


def _l(a, n=4):
    return np.round(np.asarray(a, float), n).tolist()


def _parcalar(rng, adet, alan, e):
    cikti = []
    while len(cikti) < adet:
        c2 = rng.uniform(-0.92 * alan, 0.92 * alan, 2)
        if np.linalg.norm(c2) < 0.2:
            continue
        e1, e2, n = fz._baz(np.array([rng.normal(0, .35), rng.normal(0, .35), 1.0]))
        boyut = rng.uniform(0.05, 0.16, 3) * [1.5, 1, 0.35]
        z = float(fz.yuzey(*c2, e)) + 0.6 * boyut[2] / 2
        cikti.append([_l([*c2, z]), _l(e1), _l(e2), _l(n), _l(boyut), int(rng.integers(len(BETON)))])
    return cikti


def _kirisler(rng, adet, alan, e):
    cikti = []
    for _ in range(adet):
        c2 = rng.uniform(-0.9 * alan, 0.9 * alan, 2)
        if np.linalg.norm(c2) < 0.2:
            continue
        yon = rng.uniform(0, 2 * np.pi)
        e1, e2, n = fz._baz(np.array([0.25 * rng.normal(), 0.25 * rng.normal(), 1.0]))
        e1 = np.cos(yon) * e1 + np.sin(yon) * e2
        e2 = np.cross(n, e1)
        cikti.append([_l([*c2, float(fz.yuzey(*c2, e)) + 0.03]), _l(e1), _l(e2), _l(n),
                      _l([rng.uniform(0.3, 0.8), 0.035, 0.035])])
    return cikti


def _donatilar(rng, adet, alan, e):
    cikti = []
    for _ in range(adet):
        c2 = rng.uniform(-0.9 * alan, 0.9 * alan, 2)
        d = rng.normal(size=2)
        d /= np.linalg.norm(d)
        yol = []
        for s in np.linspace(-0.14, 0.14, 4):
            q = c2 + d * s
            yol.append([*q, float(fz.yuzey(*q, e)) + 0.04 + 0.06 * abs(s)])
        cikti.append(_l(yol))
    return cikti


def veri_hazirla(sistem, sen, yor, ts, alan, kapsama=None, kare=240, yogunluk=1.6):
    e = yor.get("enkaz", fz.VARSAYILAN)
    rng = np.random.default_rng(7 + e.tohum)
    n_yer = 90
    g = np.linspace(-alan, alan, n_yer)
    X, Y = np.meshgrid(g, g)
    idx = np.linspace(0, len(yor["t"]) - 1, min(kare, len(yor["t"]))).astype(int)
    alan_k = alan**2 / 1.5
    veri = dict(
        alan=float(alan), N=n_yer, H=_l(fz.yuzey(X, Y, e).ravel()),
        parcalar=_parcalar(rng, int(14 * alan_k * yogunluk * e.yogunluk), alan, e), betonlar=BETAKLAR,
        kirisler=_kirisler(rng, int(16 * sen.metal * alan_k * yogunluk * e.yogunluk), alan, e) if sen.metal > 0 else [],
        donatilar=_donatilar(rng, int(60 * sen.metal * alan_k), alan, e) if sen.metal > 0 else [],
        a=sistem.robot.yaricap, b=sistem.sensor.yaricap, nS=_l(yor["normal_sensor"]),
        senaryo=sen.ad, metal=sen.metal, renk=[RENK[0], RENK[1], RENK[2]], durum_adi=list(fz.DURUM_ADI),
        esik=[fz.snr_esigi_db(fz.BER_GUVENLI), fz.snr_esigi_db(fz.BER_RISKLI)],
        t=_l(yor["t"][idx], 2), konum=_l(yor["konum"][idx]), normal=_l(yor["normal"][idx]), yon=_l(yor["yon"][idx]),
        durum=ts["durum"][idx].tolist(), snr=_l(np.clip(ts["snr_db"][idx], -30, None), 1),
        d=_l(100 * ts["d"][idx], 1), verim=_l(100 * ts["verim"][idx], 3), ber=[float(f"{x:.2e}") for x in ts["ber"][idx]],
        aci=_l(ts["aci"][idx], 1), sars=_l(yor.get("sarsinti", np.ones(len(yor["t"])))[idx], 2))
    if kapsama is not None:
        _, _, _, D = kapsama
        veri["kap"] = dict(n=int(D.shape[0]), durum=D.ravel().astype(int).tolist())
    return veri


def html_uret(sistem, sen, yor, ts, alan, kapsama=None, kare=240, yogunluk=1.6):
    veri = veri_hazirla(sistem, sen, yor, ts, alan, kapsama, kare, yogunluk)
    return (SABLON.replace("__CDN__", CDN).replace("__VERI__", json.dumps(veri, separators=(",", ":"))))


SABLON = r"""<!doctype html><html lang="tr"><head><meta charset="utf-8">
<style>
html,body{margin:0;height:100%;background:#0e1216;color:#c9c2b4;font-family:'Barlow',system-ui,sans-serif;overflow:hidden}
#wrap{position:absolute;inset:0}
#hud{position:absolute;left:12px;top:12px;padding:10px 14px;border-radius:6px;font-size:14px;line-height:1.5;white-space:pre;
 box-shadow:0 4px 18px rgba(0,0,0,.5)}
#hud b{font-size:18px}
#grafik{position:absolute;right:12px;top:12px;background:rgba(20,23,26,.78);border-radius:6px}
#bar{position:absolute;left:0;right:0;bottom:0;display:flex;gap:10px;align-items:center;flex-wrap:wrap;
 padding:10px 14px;background:linear-gradient(transparent,rgba(14,18,22,.92))}
#bar button,#bar select{background:#2c3136;color:#f2efe8;border:1px solid #3a4046;border-radius:5px;padding:5px 12px;font-size:13px;cursor:pointer}
#bar input[type=range]{flex:1;min-width:160px;accent-color:#c47a3d}
#bar label{font-size:12px;display:flex;align-items:center;gap:4px}
#uyari{position:absolute;inset:0;display:none;align-items:center;justify-content:center;text-align:center;padding:30px;font-size:16px}
</style></head><body><div id="wrap"></div><div id="hud"></div><canvas id="grafik" width="300" height="130"></canvas>
<div id="uyari">Three.js yüklenemedi. Bu sekme CDN üzerinden three.js indirir; internet bağlantınızı kontrol edin.</div>
<div id="bar">
 <button id="oynat">Durdur</button><input id="kay" type="range" min="0" max="1000" value="0">
 <select id="hiz"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select>
 <select id="kam"><option value="orbit">Serbest</option><option value="takip">Robotu takip et</option><option value="ust">Üstten</option><option value="yan">Yandan</option><option value="sine">Sinematik uçuş</option></select>
 <label><input type="checkbox" id="efekt" checked>Efektler</label><label><input type="checkbox" id="kap" checked>Güvenilirlik haritası</label>
 <label><input type="checkbox" id="alan" checked>Alan çizgileri</label><label><input type="checkbox" id="xray" checked>Sensör röntgeni</label>
 <button id="png">PNG</button><button id="kayit">Kaydet (WebM)</button>
</div>
<script src="__CDN__/build/three.min.js"></script>
<script src="__CDN__/examples/js/controls/OrbitControls.js"></script>
<script src="__CDN__/examples/js/shaders/CopyShader.js"></script>
<script src="__CDN__/examples/js/shaders/LuminosityHighPassShader.js"></script>
<script src="__CDN__/examples/js/postprocessing/EffectComposer.js"></script>
<script src="__CDN__/examples/js/postprocessing/RenderPass.js"></script>
<script src="__CDN__/examples/js/postprocessing/ShaderPass.js"></script>
<script src="__CDN__/examples/js/postprocessing/UnrealBloomPass.js"></script>
<script>
(function(){
if (typeof THREE === 'undefined') { document.getElementById('uyari').style.display = 'flex'; return; }
const D = __VERI__;
const $ = id => document.getElementById(id);
const M = (x, y, z) => new THREE.Vector3(x, z, -y);
const V = a => M(a[0], a[1], a[2]);
const renk = D.renk.map(c => new THREE.Color(c));
const A = D.alan, K = D.t.length;

const wrap = $('wrap');
let W = wrap.clientWidth, Hh = wrap.clientHeight;
const renderer = new THREE.WebGLRenderer({antialias: true, preserveDrawingBuffer: true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(W, Hh);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.outputEncoding = THREE.sRGBEncoding;
wrap.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0e1216);
scene.fog = new THREE.FogExp2(0x0e1216, 0.16 / A);
const camera = new THREE.PerspectiveCamera(48, W / Hh, 0.02, 80);
camera.position.set(0.9 * A, 0.8 * A, 1.1 * A);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.maxPolarAngle = Math.PI * 0.495; controls.target.set(0, 0.1, 0);
scene.add(new THREE.HemisphereLight(0x9fb6d0, 0x3a3228, 0.6));
const sun = new THREE.DirectionalLight(0xfff1dd, 1.7);
sun.position.set(1.2 * A, 2.2 * A, 0.8 * A); sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0004;
Object.assign(sun.shadow.camera, {left: -1.3 * A, right: 1.3 * A, top: 1.3 * A, bottom: -1.3 * A, near: 0.1, far: 12 * A});
scene.add(sun);
const sensLight = new THREE.PointLight(0x3fb59b, 1.6, 1.4 * Math.max(A, 1));
sensLight.position.set(0, 0.08, 0); scene.add(sensLight);

const N = D.N;
function hAt(x, y) {
  let s = (x + A) / (2 * A) * (N - 1), t = (y + A) / (2 * A) * (N - 1);
  s = Math.min(Math.max(s, 0), N - 1.001); t = Math.min(Math.max(t, 0), N - 1.001);
  const j = Math.floor(s), i = Math.floor(t), fx = s - j, fy = t - i;
  const h = (ii, jj) => D.H[ii * N + jj];
  return h(i, j) * (1 - fx) * (1 - fy) + h(i, j + 1) * fx * (1 - fy) + h(i + 1, j) * (1 - fx) * fy + h(i + 1, j + 1) * fx * fy;
}
function izgara(n, yukseklik, renkFn, ofset) {
  const pos = new Float32Array(n * n * 3), col = new Float32Array(n * n * 3), idx = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const x = -A + 2 * A * j / (n - 1), y = -A + 2 * A * i / (n - 1), h = yukseklik(x, y, i, j) + ofset, k = (i * n + j) * 3;
    pos[k] = x; pos[k + 1] = h; pos[k + 2] = -y;
    const c = renkFn(x, y, h, i, j); col[k] = c.r; col[k + 1] = c.g; col[k + 2] = c.b;
  }
  for (let i = 0; i < n - 1; i++) for (let j = 0; j < n - 1; j++) {
    const a = i * n + j, b = a + 1, c = a + n, d = c + 1; idx.push(a, b, c, b, d, c);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  g.setIndex(idx); g.computeVertexNormals(); return g;
}
const topraklar = [new THREE.Color(0x3b332b), new THREE.Color(0x6b6258), new THREE.Color(0xa39887)];
const zemin = new THREE.Mesh(izgara(N, (x, y, i, j) => D.H[i * N + j], (x, y, h) => {
  const u = Math.min(h / 0.45, 1), c = u < 0.5 ? topraklar[0].clone().lerp(topraklar[1], u * 2) : topraklar[1].clone().lerp(topraklar[2], (u - 0.5) * 2);
  const g = 0.92 + 0.08 * Math.sin(x * 37 + y * 29) * Math.cos(x * 23 - y * 41); return c.multiplyScalar(g);
}, 0), new THREE.MeshStandardMaterial({vertexColors: true, roughness: 0.97, metalness: 0}));
zemin.receiveShadow = true; scene.add(zemin);
let kapMesh = null;
if (D.kap) {
  const n = D.kap.n;
  kapMesh = new THREE.Mesh(izgara(n, (x, y) => hAt(x, y), (x, y, h, i, j) => renk[D.kap.durum[i * n + j]], 0.01),
    new THREE.MeshBasicMaterial({vertexColors: true, transparent: true, opacity: 0.42, depthWrite: false, toneMapped: false}));
  scene.add(kapMesh);
}

function yonlendir(mesh, c, e1, e2, n) {
  mesh.matrixAutoUpdate = false;
  mesh.matrix.makeBasis(V(e1), V(e2), V(n)).setPosition(V(c));
}
const betonMat = D.betonlar.map(c => new THREE.MeshStandardMaterial({color: c, roughness: 0.92, flatShading: true}));
D.parcalar.forEach(p => {
  const m = new THREE.Mesh(new THREE.BoxGeometry(p[4][0], p[4][1], p[4][2]), betonMat[p[5]]);
  yonlendir(m, p[0], p[1], p[2], p[3]); m.castShadow = m.receiveShadow = true; scene.add(m);
});
const metalMat = new THREE.MeshStandardMaterial({color: 0xaeb8c2, metalness: 1, roughness: 0.28});
D.kirisler.forEach(p => {
  const m = new THREE.Mesh(new THREE.BoxGeometry(p[4][0], p[4][1], p[4][2]), metalMat);
  yonlendir(m, p[0], p[1], p[2], p[3]); m.castShadow = true; scene.add(m);
});
const donatiGeo = new THREE.CylinderGeometry(0.004, 0.004, 1, 6), donatiMat = new THREE.MeshStandardMaterial({color: 0xa0623a, metalness: 0.7, roughness: 0.5});
D.donatilar.forEach(yol => {
  for (let i = 0; i < yol.length - 1; i++) {
    const p0 = V(yol[i]), p1 = V(yol[i + 1]), dir = p1.clone().sub(p0), L = dir.length();
    const m = new THREE.Mesh(donatiGeo, donatiMat);
    m.position.copy(p0.clone().add(p1).multiplyScalar(0.5)); m.scale.y = L;
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize()); m.castShadow = true; scene.add(m);
  }
});

function etiketSprite(metin) {
  const c = document.createElement('canvas'); c.width = 256; c.height = 64; const g = c.getContext('2d');
  g.fillStyle = 'rgba(20,23,26,.8)'; g.fillRect(0, 0, 256, 64); g.fillStyle = '#f2efe8'; g.font = '28px sans-serif'; g.textAlign = 'center';
  g.fillText(metin, 128, 42);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({map: new THREE.CanvasTexture(c), depthTest: false, transparent: true}));
  s.scale.set(0.36, 0.09, 1); s.renderOrder = 20; return s;
}
const sensorMat = new THREE.MeshStandardMaterial({color: 0xc47a3d, metalness: 0.9, roughness: 0.3, emissive: 0x201004});
const sensor = new THREE.Mesh(new THREE.TorusGeometry(D.b, 0.006, 12, 48), sensorMat);
sensor.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), V(D.nS).normalize()); scene.add(sensor);
const led = new THREE.Mesh(new THREE.SphereGeometry(0.018, 20, 14), new THREE.MeshStandardMaterial({emissive: renk[0], emissiveIntensity: 2.2, color: 0x111111}));
scene.add(led);
const etiket = etiketSprite('Gömülü sensör'); etiket.position.set(0, 0.07, 0); scene.add(etiket);
function xray(a) { [sensorMat, led.material].forEach(m => { m.depthTest = !a; m.needsUpdate = true; }); sensor.renderOrder = led.renderOrder = a ? 15 : 0; }

const robot = new THREE.Group(); robot.matrixAutoUpdate = false;
const sari = new THREE.MeshStandardMaterial({color: 0xe6b422, roughness: 0.45, metalness: 0.2}), koyu = new THREE.MeshStandardMaterial({color: 0x2c3136, roughness: 0.8});
const parca = (g, m, x, y, z) => { const o = new THREE.Mesh(g, m); o.position.set(x, y, z); o.castShadow = true; robot.add(o); return o; };
const gri = new THREE.MeshStandardMaterial({color: 0x9aa4ad, metalness: 0.8, roughness: 0.35}), siyah = new THREE.MeshStandardMaterial({color: 0x1c1f23, roughness: 0.9});
parca(new THREE.BoxGeometry(0.26, 0.06, 0.15), sari, 0, 0.10, 0);
parca(new THREE.BoxGeometry(0.10, 0.05, 0.08), gri, -0.03, 0.158, 0);
function palet(z) {
  const L = 0.30, r = 0.034, sh = new THREE.Shape();
  sh.absarc(L / 2 - r, 0, r, -Math.PI / 2, Math.PI / 2, false);
  sh.absarc(-L / 2 + r, 0, r, Math.PI / 2, Math.PI * 1.5, false);
  sh.closePath();
  const g = new THREE.ExtrudeGeometry(sh, {depth: 0.05, bevelEnabled: false});
  g.translate(0, 0.036, z - 0.025);
  parca(g, koyu, 0, 0, 0);
  const teker = rr => { const c = new THREE.CylinderGeometry(rr, rr, 0.058, 20); c.rotateX(Math.PI / 2); return c; };
  [-0.09, -0.03, 0.03, 0.09].forEach(x => parca(teker(r * 0.8), gri, x, 0.036, z));
  [-L / 2 + r, L / 2 - r].forEach(x => parca(teker(r * 0.95), gri, x, 0.036, z));
  for (let i = 0; i < 9; i++) [-1, 1].forEach(t => parca(new THREE.BoxGeometry(0.012, 0.008, 0.052), siyah, -0.08 + 0.02 * i, 0.036 + t * (r + 0.003), z));
}
palet(0.105); palet(-0.105);
const isikCubuk = parca(new THREE.SphereGeometry(0.014, 14, 10), new THREE.MeshStandardMaterial({emissive: renk[0], emissiveIntensity: 2.5, color: 0x111111}), 0.07, 0.195, 0);
const bobin = new THREE.Mesh(new THREE.TorusGeometry(D.a, 0.008, 12, 72), new THREE.MeshStandardMaterial({color: 0xc47a3d, metalness: 0.9, roughness: 0.3}));
bobin.rotation.x = Math.PI / 2; bobin.castShadow = true; robot.add(bobin);
scene.add(robot);

const rotaPos = new Float32Array(K * 3), rotaCol = new Float32Array(K * 3);
for (let i = 0; i < K; i++) { const p = V(D.konum[i]); rotaPos.set([p.x, p.y + 0.012, p.z], i * 3); const c = renk[D.durum[i]]; rotaCol.set([c.r, c.g, c.b], i * 3); }
const rg = new THREE.BufferGeometry(); rg.setAttribute('position', new THREE.BufferAttribute(rotaPos, 3)); rg.setAttribute('color', new THREE.BufferAttribute(rotaCol, 3));
scene.add(new THREE.Points(rg, new THREE.PointsMaterial({size: 5, sizeAttenuation: false, vertexColors: true, toneMapped: false})));
const rotaCizgi = new THREE.Line(rg, new THREE.LineBasicMaterial({vertexColors: true, transparent: true, opacity: 0.45, toneMapped: false})); scene.add(rotaCizgi);
const cizgiGrup = new THREE.Group(); scene.add(cizgiGrup);
const AZ = 6, LS = [0.55, 1.0, 1.6], NP = 28, cizgiler = [];
for (let l = 0; l < LS.length; l++) for (let f = 0; f < AZ; f++) {
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(NP * 3), 3));
  const ln = new THREE.Line(g, new THREE.LineBasicMaterial({color: renk[0], transparent: true, opacity: 0.55, toneMapped: false}));
  ln.frustumCulled = false; cizgiGrup.add(ln); cizgiler.push({ln, l: LS[l], ph: 2 * Math.PI * f / AZ});
}
const kirisGeo = new THREE.BufferGeometry(); kirisGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
const kiris = new THREE.Line(kirisGeo, new THREE.LineDashedMaterial({color: renk[0], dashSize: 0.03, gapSize: 0.02, toneMapped: false})); kiris.frustumCulled = false; scene.add(kiris);
const halkalar = [0, 1, 2].map(() => {
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(64 * 3), 3));
  const l = new THREE.LineLoop(g, new THREE.LineBasicMaterial({color: renk[0], transparent: true, toneMapped: false})); l.frustumCulled = false; scene.add(l); return l;
});

const efektGrup = new THREE.Group(); scene.add(efektGrup);
let efektFn = null, su = null;
function rnd(i) { const s = Math.sin(i * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); }
if (D.senaryo === 'Sel') {
  su = new THREE.Mesh(new THREE.PlaneGeometry(2 * A, 2 * A, 48, 48), new THREE.MeshPhysicalMaterial({color: 0x2f6f9f, roughness: 0.08, metalness: 0.1, transparent: true, opacity: 0.5, clearcoat: 1}));
  su.rotation.x = -Math.PI / 2; efektGrup.add(su);
  efektFn = (f) => { const p = su.geometry.attributes.position; for (let i = 0; i < p.count; i++) { const x = p.getX(i), y = p.getY(i); p.setZ(i, 0.115 + 0.010 * Math.sin(7 * x + 0.45 * f) * Math.cos(5 * y - 0.35 * f)); } p.needsUpdate = true; };
} else if (D.senaryo === 'Yangın') {
  const n = 220, pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
  const xy = [], z0 = [], hz = [];
  for (let i = 0; i < n; i++) { xy.push([(rnd(i) * 2 - 1) * 0.9 * A, (rnd(i + 500) * 2 - 1) * 0.9 * A]); z0.push(rnd(i + 900) * 0.9); hz.push(0.01 + rnd(i + 1300) * 0.02); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const pts = new THREE.Points(g, new THREE.PointsMaterial({size: 0.035, vertexColors: true, transparent: true, opacity: 0.8, depthWrite: false, toneMapped: false})); efektGrup.add(pts);
  efektFn = (f) => { for (let i = 0; i < n; i++) { const h = (z0[i] + hz[i] * f) % 0.9, u = h / 0.9;
    pos[i * 3] = xy[i][0] + 0.03 * Math.sin(0.2 * f + 9 * z0[i]); pos[i * 3 + 1] = hAt(xy[i][0], xy[i][1]) + 0.02 + h; pos[i * 3 + 2] = -(xy[i][1] + 0.03 * Math.cos(0.17 * f + 7 * z0[i]));
    col[i * 3] = 2.2 * (1 - u) + 0.35 * u; col[i * 3 + 1] = 0.7 * (1 - u) + 0.35 * u; col[i * 3 + 2] = 0.12 * (1 - u) + 0.35 * u; }
    g.attributes.position.needsUpdate = true; g.attributes.color.needsUpdate = true; };
} else if (D.senaryo === 'Deprem') {
  const n = 140, pos = new Float32Array(n * 3), off = [], z0 = [], hz = [];
  for (let i = 0; i < n; i++) { off.push([(rnd(i) + rnd(i + 7) - 1) * 0.3, (rnd(i + 50) + rnd(i + 57) - 1) * 0.3]); z0.push(rnd(i + 99) * 0.55); hz.push(0.012 + rnd(i + 200) * 0.023); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const mat = new THREE.PointsMaterial({color: 0x968a7a, size: 0.02, transparent: true, opacity: 0.75, depthWrite: false}); efektGrup.add(new THREE.Points(g, mat));
  efektFn = (f, p, sr) => { mat.size = 0.012 + 0.012 * Math.min(Math.max(sr - 1, 0), 3);
    for (let i = 0; i < n; i++) { const h = 0.55 - ((z0[i] + hz[i] * f) % 0.55); pos[i * 3] = p.x + off[i][0]; pos[i * 3 + 1] = p.y + 0.02 + h; pos[i * 3 + 2] = p.z - off[i][1]; }
    g.attributes.position.needsUpdate = true; };
}

let f = 0, oynuyor = true, son = performance.now(), faz = 0;
const ghud = $('hud'), cv = $('grafik'), cx = cv.getContext('2d');
function enterp(arr, f) { const i = Math.floor(f), j = Math.min(i + 1, K - 1), t = f - i; return [arr[i], arr[j], t]; }
function vec(arr, f) { const [a, b, t] = enterp(arr, f); return V(a).lerp(V(b), t); }
function ciz(f, hiz) {
  const i = Math.round(f), dur = D.durum[i], c = renk[dur];
  const p = vec(D.konum, f), n = vec(D.normal, f).normalize(), yon = vec(D.yon, f);
  const X = yon.clone().sub(n.clone().multiplyScalar(yon.dot(n))); if (X.length() < 1e-5) X.set(1, 0, 0); X.normalize();
  const Z = new THREE.Vector3().crossVectors(X, n);
  robot.matrix.makeBasis(X, n, Z).setPosition(p); robot.matrixWorldNeedsUpdate = true;
  cizgiGrup.visible = $('alan').checked;
  cizgiler.forEach(o => { const a = o.ln.geometry.attributes.position;
    for (let k = 0; k < NP; k++) { const th = 0.18 + (Math.PI - 0.36) * k / (NP - 1), r = o.l * 2.2 * D.a * Math.pow(Math.sin(th), 2);
      const q = p.clone().addScaledVector(X, r * Math.sin(th) * Math.cos(o.ph)).addScaledVector(Z, r * Math.sin(th) * Math.sin(o.ph)).addScaledVector(n, r * Math.cos(th));
      a.setXYZ(k, q.x, q.y, q.z); } a.needsUpdate = true; o.ln.material.color.copy(c); });
  const kp = kiris.geometry.attributes.position; kp.setXYZ(0, p.x, p.y, p.z); kp.setXYZ(1, 0, 0, 0); kp.needsUpdate = true; kiris.computeLineDistances(); kiris.material.color.copy(c);
  led.material.emissive.copy(c); isikCubuk.material.emissive.copy(c); sensLight.color.copy(c); sensLight.intensity = dur === 0 ? 2.2 : dur === 1 ? 1.4 : 0.8;
  faz = (faz + 0.012 * hiz) % 1;
  halkalar.forEach((h, k) => { const ph = (faz + k / 3) % 1, r = 0.04 + 0.38 * ph, a = h.geometry.attributes.position;
    for (let m = 0; m < 64; m++) { const t = 2 * Math.PI * m / 64, x = r * Math.cos(t), y = r * Math.sin(t); a.setXYZ(m, x, hAt(x, y) + 0.014, -y); }
    a.needsUpdate = true; h.material.color.copy(c); h.material.opacity = 0.7 * (1 - ph); });
  efektGrup.visible = $('efekt').checked; if (kapMesh) kapMesh.visible = $('kap').checked;
  if (efektFn && efektGrup.visible) efektFn(f, p, D.sars[i]);
  const ber = D.ber[i] < 1e-12 ? '< 1e-12' : D.ber[i].toExponential(0);
  ghud.style.background = D.renk[dur]; ghud.style.color = dur === 2 ? '#fff' : '#10201c';
  ghud.innerHTML = '<b>' + D.durum_adi[dur] + '</b>\nt = ' + D.t[i].toFixed(1) + ' s | uzaklık = ' + D.d[i].toFixed(1) + ' cm | açı = ' + D.aci[i].toFixed(0) +
    '°\nverim = %' + D.verim[i].toFixed(2) + ' | SNR = ' + D.snr[i].toFixed(1) + ' dB | BER = ' + ber;
  grafik(i); return p;
}
function grafik(i) {
  const w = cv.width, h = cv.height; cx.clearRect(0, 0, w, h);
  const lo = -30, hi = Math.max(...D.snr) + 5, X = k => 10 + (w - 20) * k / (K - 1), Y = v => h - 18 - (h - 34) * (v - lo) / (hi - lo);
  cx.strokeStyle = '#c9c2b4'; cx.lineWidth = 1.6; cx.beginPath(); D.snr.forEach((v, k) => k ? cx.lineTo(X(k), Y(v)) : cx.moveTo(X(k), Y(v))); cx.stroke();
  [[D.esik[0], D.renk[0]], [D.esik[1], D.renk[2]]].forEach(([v, c]) => { cx.strokeStyle = c; cx.setLineDash([4, 4]); cx.beginPath(); cx.moveTo(10, Y(v)); cx.lineTo(w - 10, Y(v)); cx.stroke(); });
  cx.setLineDash([]); cx.fillStyle = D.renk[D.durum[i]]; cx.beginPath(); cx.arc(X(i), Y(D.snr[i]), 5, 0, 7); cx.fill();
  cx.fillStyle = '#c9c2b4'; cx.font = '11px sans-serif'; cx.fillText('SNR (dB)', 10, 12);
}

const kamSel = $('kam');
kamSel.onchange = () => {
  const m = kamSel.value;
  if (m === 'ust') { camera.position.set(0, 2.4 * A, 0.001); controls.target.set(0, 0, 0); }
  if (m === 'yan') { camera.position.set(0, 0.35 + 0.15 * A, 1.9 * A); controls.target.set(0, 0.15, 0); }
  if (m === 'orbit') { camera.position.set(0.9 * A, 0.8 * A, 1.1 * A); controls.target.set(0, 0.1, 0); }
};
function kameraGuncelle(p, f) {
  const m = kamSel.value;
  if (m === 'takip') { controls.target.lerp(p, 0.1); const hedef = p.clone().add(new THREE.Vector3(0.45, 0.35, 0.55)); camera.position.lerp(hedef, 0.06); }
  if (m === 'sine') { const ang = 2 * Math.PI * (0.1 + 0.8 * f / (K - 1)); controls.target.lerp(p.clone().multiplyScalar(0.5), 0.05);
    camera.position.lerp(new THREE.Vector3(1.2 * A * Math.cos(ang), 0.45 * A + 0.15 * A * Math.sin(2 * ang), 1.2 * A * Math.sin(ang)), 0.05); }
}

let composer = null;
try {
  composer = new THREE.EffectComposer(renderer); composer.addPass(new THREE.RenderPass(scene, camera));
  composer.addPass(new THREE.UnrealBloomPass(new THREE.Vector2(W, Hh), 0.5, 0.6, 0.85));
} catch (e) { composer = null; }

$('oynat').onclick = () => { oynuyor = !oynuyor; $('oynat').textContent = oynuyor ? 'Durdur' : 'Oynat'; };
$('kay').oninput = e => { f = e.target.value / 1000 * (K - 1); };
$('xray').onchange = e => xray(e.target.checked); xray(true);
$('png').onclick = () => { const a = document.createElement('a'); a.href = renderer.domElement.toDataURL('image/png'); a.download = 'enkaz_link.png'; a.click(); };
let kayit = null, parcalar = [];
$('kayit').onclick = () => {
  try {
    if (kayit) { kayit.stop(); return; }
    const st = renderer.domElement.captureStream(30); kayit = new MediaRecorder(st, {mimeType: 'video/webm'}); parcalar = [];
    kayit.ondataavailable = e => parcalar.push(e.data);
    kayit.onstop = () => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob(parcalar, {type: 'video/webm'})); a.download = 'enkaz_link.webm'; a.click(); kayit = null; $('kayit').textContent = 'Kaydet (WebM)'; };
    kayit.start(); $('kayit').textContent = 'Kaydı bitir'; f = 0; oynuyor = true; $('oynat').textContent = 'Durdur';
  } catch (e) { alert('Bu tarayıcı kaydı desteklemiyor.'); kayit = null; }
};
window.addEventListener('resize', () => { W = wrap.clientWidth; Hh = wrap.clientHeight; renderer.setSize(W, Hh); camera.aspect = W / Hh; camera.updateProjectionMatrix(); if (composer) composer.setSize(W, Hh); });

function dongu(now) {
  requestAnimationFrame(dongu);
  const dt = Math.max(0, Math.min((now - son) / 1000, 0.1)); son = now; const hiz = parseFloat($('hiz').value);
  if (oynuyor) { f += dt * 14 * hiz; if (f >= K - 1) { f = 0; } $('kay').value = f / (K - 1) * 1000; }
  const p = ciz(f, hiz); kameraGuncelle(p, f); controls.update();
  const sr = D.sars[Math.round(f)], salla = D.senaryo === 'Deprem' && $('efekt').checked ? 0.02 * (sr - 1) : 0, sk = new THREE.Vector3((Math.random() - 0.5) * salla, (Math.random() - 0.5) * salla, (Math.random() - 0.5) * salla);
  camera.position.add(sk); if (composer) composer.render(); else renderer.render(scene, camera); camera.position.sub(sk);
}
requestAnimationFrame(dongu);
})();
</script></body></html>
"""
