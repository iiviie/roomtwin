/*
 roomtwin viewer — fly a virtual recording camera around a metric point cloud.

 Inputs (URL params, paths relative to the repo root, i.e. the directory above viewer/):
   ?ply=outputs/room1/<method>/metric.ply   point cloud in METRES, Y-up, floor at y=0
   &cams=outputs/room1/<method>/cams.json   optional; if omitted, a cams.json next to the ply is tried
 No params -> the synthetic test room (viewer/test/, made by scripts/make_test_room.py).

 cams.json: [ { name, image_url, K: 3x3, width, height, R: 3x3, t: [3] }, ... ]
   R,t are world->camera (x_cam = R x_world + t), OpenCV axes (x right, y down, z forward), same metric
   Y-up frame as the ply. K is for the full (EXIF-oriented) image of size width x height.
   image_url is resolved relative to the cams.json URL (falls back to the repo root).

 Conventions shown to the user:
   position X/Z in cm from the cloud origin, height = Y in cm above the floor;
   yaw 0° = facing −Z, positive = turned left (counter-clockwise seen from above); pitch + = up.
   Lens = 35 mm-equivalent focal of the iPhone 4:3 sensor; 16:9 / 9:16 crop the 4:3 frame on its short side.
*/
import * as THREE from 'three';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PointerLockControls } from 'three/addons/controls/PointerLockControls.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

const $ = (id) => document.getElementById(id);
const DEG = Math.PI / 180;
const DIAG35 = Math.hypot(36, 24);                    // 43.27 mm
const SENSOR_L = DIAG35 * 0.8, SENSOR_S = DIAG35 * 0.6; // 4:3 frame with full-frame diagonal
const ASPECTS = {
  '16:9': [SENSOR_L, SENSOR_L * 9 / 16],
  '9:16': [SENSOR_L * 9 / 16, SENSOR_L],
  '4:3': [SENSOR_L, SENSOR_S],
  '1:1': [SENSOR_S, SENSOR_S],
};
const LENS_NAMES = { 13: '0.5×', 26: '1×', 52: '2×' };
const NEAR = 0.02, FAR = 300;

// ------------------------------------------------------------------ URL / paths
const params = new URLSearchParams(location.search);
const ROOT = new URL('../', location.href);
const resolveUrl = (p, base = ROOT) => new URL(p, base).href;
const plyParam = params.get('ply') || 'viewer/test/room.ply';
const camsParam = params.get('cams');
const sceneKey = (plyParam.match(/outputs\/([^/]+)\//) || [null, plyParam])[1];

// ------------------------------------------------------------------ state
const S = {
  mode: 'orbit',
  lensMm: 26,
  aspect: '16:9',
  photo: null,            // active source-photo camera (snap view)
  pointSizeMm: 10,
  clipY: Infinity,
  tool: null,             // 'measure' | 'ref' | null
  measures: [],
  pending: null,
  ref: null,
  orbitDist: 2,
  frame: { x: 0, y: 0, w: 1, h: 1 },
  fx: 1, fy: 1,
  bounds: null,
  cams: [],
  bms: [],
  overlays: true,
};

// ------------------------------------------------------------------ three setup
const stage = $('stage');
const canvas = $('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.localClippingEnabled = true;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0c0e);
const camera = new THREE.PerspectiveCamera(60, 1, NEAR, FAR);
camera.rotation.order = 'YXZ';
camera.position.set(0, 1.4, 2);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = false;
controls.screenSpacePanning = true;
controls.rotateSpeed = 0.6;
controls.zoomSpeed = 0.8;
controls.addEventListener('change', () => { S.orbitDist = camera.position.distanceTo(controls.target); viewChanged(); });

const plc = new PointerLockControls(camera, canvas);
plc.pointerSpeed = 0.7;
plc.addEventListener('change', viewChanged);
plc.addEventListener('lock', () => { $('btnLock').classList.add('active'); toast('Mouse-look on — Esc to release'); });
plc.addEventListener('unlock', () => $('btnLock').classList.remove('active'));

const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 1e6);
const roundU = { value: 1 };
const ptMat = new THREE.PointsMaterial({ size: 0.01, vertexColors: true, sizeAttenuation: true, clippingPlanes: [clipPlane] });
ptMat.onBeforeCompile = (sh) => {
  sh.uniforms.uRound = roundU;
  sh.fragmentShader = 'uniform float uRound;\n' + sh.fragmentShader.replace('void main() {',
    'void main() {\n  if (uRound > 0.5) { vec2 pc_ = gl_PointCoord - 0.5; if (dot(pc_, pc_) > 0.25) discard; }');
};

let cloud = null, positions = null, colorsAttr = null, nPts = 0;

const grid = new THREE.GridHelper(20, 40, 0x3a4250, 0x262c35);
grid.position.y = 0.004;
grid.material.transparent = true; grid.material.opacity = 0.55; grid.material.depthWrite = false;
scene.add(grid);
const axes = new THREE.Group();
{
  const mk = (to, c) => new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0.006, 0), to]),
    new THREE.LineBasicMaterial({ color: c }));
  axes.add(mk(new THREE.Vector3(0.5, 0.006, 0), 0xff5a5a), mk(new THREE.Vector3(0, 0.006, -0.5), 0x5a8cff), mk(new THREE.Vector3(0, 0.5, 0), 0x5fd38d));
}
scene.add(axes);

const frustaGroup = new THREE.Group(); scene.add(frustaGroup);
const measGroup = new THREE.Group(); scene.add(measGroup);
const overlayMat = (c) => new THREE.MeshBasicMaterial({ color: c, depthTest: false, transparent: true });
const markerGeo = new THREE.SphereGeometry(0.012, 12, 8);
const fatMats = [];
function fatLine(a, b, color, width = 2.5) {
  const g = new LineGeometry(); g.setPositions([a.x, a.y, a.z, b.x, b.y, b.z]);
  const m = new LineMaterial({ color, linewidth: width, depthTest: false, transparent: true });
  m.resolution.set(S.W || 1, S.H || 1);
  fatMats.push(m);
  const l = new Line2(g, m); l.computeLineDistances(); l.renderOrder = 10;
  return l;
}

// ------------------------------------------------------------------ helpers
function toast(msg, err = false, ms = 2600) {
  const t = $('toast');
  t.textContent = msg; t.classList.toggle('err', err); t.classList.add('show');
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.remove('show'), ms);
}
const fmt = (v, d = 1) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('-', '−');
const fmtS = (v, d = 1) => (v > 0 ? '+' : '') + fmt(v, d);
function lensName(mm) { return LENS_NAMES[Math.round(mm)] && Math.abs(mm - Math.round(mm)) < 1e-6 ? `${LENS_NAMES[Math.round(mm)]} ${mm} mm` : `${+mm.toFixed(1)} mm`; }
function euler() { return new THREE.Euler().setFromQuaternion(camera.quaternion, 'YXZ'); }
function forward() { return new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion); }
function poseNow() {
  const e = euler();
  return { x: camera.position.x, y: camera.position.y, z: camera.position.z, yaw: e.y / DEG, pitch: e.x / DEG, roll: e.z / DEG };
}
function setPose(p, yawDeg, pitchDeg, rollDeg = 0) {
  camera.position.set(p.x, p.y, p.z);
  camera.rotation.set(THREE.MathUtils.clamp(pitchDeg, -89.5, 89.5) * DEG, yawDeg * DEG, rollDeg * DEG, 'YXZ');
  camera.updateMatrixWorld();
  syncOrbitTarget();
  viewChanged();
}
function syncOrbitTarget() {
  controls.target.copy(camera.position).addScaledVector(forward(), THREE.MathUtils.clamp(S.orbitDist, 0.2, 50));
}

// ------------------------------------------------------------------ projection / frame layout
function setProjection(fx, fy, cx, cy, W, H) {
  const n = NEAR, f = FAR;
  camera.projectionMatrix.set(
    2 * fx / W, 0, 1 - 2 * cx / W, 0,
    0, 2 * fy / H, 2 * cy / H - 1, 0,
    0, 0, -(f + n) / (f - n), -2 * f * n / (f - n),
    0, 0, -1, 0);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  camera.fov = 2 * Math.atan(H / 2 / fy) / DEG;  // used by OrbitControls panning speed
  camera.aspect = W / H;
}

function frameMm() {
  return ASPECTS[S.aspect];
}

function layout() {
  const W = stage.clientWidth, H = stage.clientHeight;
  if (!W || !H) return;
  renderer.setSize(W, H, false);
  const a = S.photo ? S.photo.width / S.photo.height : frameMm()[0] / frameMm()[1];
  const pad = { l: 16, r: 16, t: 50, b: 16 };
  const aw = W - pad.l - pad.r, ah = H - pad.t - pad.b;
  let fw, fh;
  if (aw / ah > a) { fh = ah; fw = fh * a; } else { fw = aw; fh = fw / a; }
  const fr = { x: pad.l + (aw - fw) / 2, y: pad.t + (ah - fh) / 2, w: fw, h: fh };
  let fx, fy, cx, cy;
  if (S.photo) {
    const s = fw / S.photo.width, K = S.photo.K;
    fx = K[0][0] * s; fy = K[1][1] * s; cx = fr.x + K[0][2] * s; cy = fr.y + K[1][2] * s;
  } else {
    fx = fy = S.lensMm * fw / frameMm()[0];
    cx = fr.x + fw / 2; cy = fr.y + fh / 2;
  }
  setProjection(fx, fy, cx, cy, W, H);
  S.frame = fr; S.fx = fx; S.fy = fy; S.W = W; S.H = H;
  for (const m of fatMats) m.resolution.set(W, H);
  const fe = $('frame');
  Object.assign(fe.style, { left: fr.x + 'px', top: fr.y + 'px', width: fr.w + 'px', height: fr.h + 'px' });
  const po = $('photoOverlay');
  Object.assign(po.style, { left: fr.x + 'px', top: fr.y + 'px', width: fr.w + 'px', height: fr.h + 'px' });
  updatePointSize();
  updateFovStat();
  viewChanged();
}

function updatePointSize() {
  ptMat.size = (S.pointSizeMm / 1000) * S.fy / ((S.H || 1) / 2);
}

function fovNow() {
  const fr = S.frame;
  return { h: 2 * Math.atan(fr.w / 2 / S.fx) / DEG, v: 2 * Math.atan(fr.h / 2 / S.fy) / DEG };
}
function lensNow() {
  if (S.photo) {
    const K = S.photo.K;
    return K[0][0] * DIAG35 / Math.hypot(S.photo.width, S.photo.height);
  }
  return S.lensMm;
}
function lensLabel() {
  return S.photo ? `${lensNow().toFixed(1)} mm eq (photo)` : lensName(S.lensMm);
}
function aspectLabel() {
  return S.photo ? `${S.photo.width}×${S.photo.height}` : S.aspect;
}
function updateFovStat() {
  const f = fovNow();
  $('fovStat').textContent = `${lensLabel()} · ${aspectLabel()} · HFOV ${f.h.toFixed(1)}° · VFOV ${f.v.toFixed(1)}°`;
  $('frameTag').textContent = `${lensLabel()} · ${aspectLabel()}`;
}

// ------------------------------------------------------------------ rendering
let needsRender = true, uiDirty = true;
function viewChanged() { needsRender = true; uiDirty = true; }
const _v = new THREE.Vector3();
let labelItems = [];   // {el, pos: Vector3}

function render() {
  camera.updateMatrixWorld();
  renderer.render(scene, camera);
  for (const it of labelItems) {
    _v.copy(it.pos).applyMatrix4(camera.matrixWorldInverse);
    if (_v.z > -NEAR || (it.show && !it.show())) { it.el.style.display = 'none'; continue; }
    _v.applyMatrix4(camera.projectionMatrix);
    const x = (_v.x * 0.5 + 0.5) * S.W, y = (-_v.y * 0.5 + 0.5) * S.H;
    if (x < -50 || y < -50 || x > S.W + 50 || y > S.H + 50) { it.el.style.display = 'none'; continue; }
    it.el.style.display = ''; it.el.style.left = x + 'px'; it.el.style.top = y + 'px';
  }
}

// ------------------------------------------------------------------ movement
const keys = new Set();
const held = new Set();
let lastT = performance.now();
const PAD_KEYS = { fwd: 'KeyW', back: 'KeyS', left: 'KeyA', right: 'KeyD', up: 'KeyE', down: 'KeyQ', turnL: 'ArrowLeft', turnR: 'ArrowRight', lookU: 'ArrowUp', lookD: 'ArrowDown' };
/** Advance movement by dt seconds; `force` = extra key code applied once (so a quick tap still nudges). */
function tick(dt, force = null) {
  const k = (c) => keys.has(c) || c === force;
  let f = 0, r = 0, u = 0, turn = 0, look = 0;
  if (k('KeyW') || held.has('fwd')) f += 1;
  if (k('KeyS') || held.has('back')) f -= 1;
  if (k('KeyD') || held.has('right')) r += 1;
  if (k('KeyA') || held.has('left')) r -= 1;
  if (k('KeyE') || held.has('up')) u += 1;
  if (k('KeyQ') || held.has('down')) u -= 1;
  if (k('ArrowLeft') || held.has('turnL')) turn += 1;
  if (k('ArrowRight') || held.has('turnR')) turn -= 1;
  if (k('ArrowUp') || held.has('lookU')) look += 1;
  if (k('ArrowDown') || held.has('lookD')) look -= 1;
  if (!(f || r || u || turn || look)) return;
  const mult = (k('ShiftLeft') || k('ShiftRight') ? 2.5 : 1) * (k('AltLeft') || k('AltRight') ? 0.25 : 1);
  const e = euler();
  let yaw = e.y, pitch = e.x, roll = e.z;
  const fovScale = Math.min(1, fovNow().h / 60);
  if (turn || look) { yaw += turn * 50 * DEG * dt * mult * fovScale; pitch += look * 35 * DEG * dt * mult * fovScale; roll = 0; }
  const sp = 0.9 * mult * dt;
  const fwd = new THREE.Vector3(-Math.sin(yaw), 0, -Math.cos(yaw));
  const rgt = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw));
  const p = camera.position.clone().addScaledVector(fwd, f * sp).addScaledVector(rgt, r * sp);
  p.y = Math.max(0.02, p.y + u * 0.5 * mult * dt);
  setPose(p, yaw / DEG, pitch / DEG, roll / DEG);
}

function loop(t) {
  requestAnimationFrame(loop);
  const dt = Math.min(0.05, (t - lastT) / 1000); lastT = t;
  tick(dt);
  if (uiDirty) { updateHud(); drawMinimap(); syncHeightUI(); scheduleHash(); uiDirty = false; }
  if (needsRender) { needsRender = false; render(); }
}

// ------------------------------------------------------------------ HUD
function updateHud() {
  const p = poseNow();
  const chips = [
    ['X', `${fmt(p.x * 100)} cm`], ['Z', `${fmt(p.z * 100)} cm`], ['Height', `${fmt(p.y * 100)} cm`],
    ['Yaw', `${fmtS(p.yaw)}°`], ['Pitch', `${fmtS(p.pitch)}°`],
  ];
  if (Math.abs(p.roll) > 0.3) chips.push(['Roll', `${fmtS(p.roll)}°`]);
  chips.push(['Lens', lensLabel()], ['Frame', aspectLabel()]);
  let html = chips.map(([k, v]) => `<span class="chip"><b>${k}</b>${v}</span>`).join('');
  if (S.ref) {
    const dx = (p.x - S.ref.x) * 100, dz = (p.z - S.ref.z) * 100;
    html += `<span class="chip ref"><b>From landmark</b>Δx ${fmtS(dx, 0)} · Δz ${fmtS(dz, 0)} cm · ${fmt(Math.hypot(dx, dz), 0)} cm</span>`;
  }
  if (S.photo) html += `<span class="chip photo"><b>Photo</b>${escapeHtml(S.photo.name)}</span>`;
  $('hud').innerHTML = html;
}
function escapeHtml(s) { return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }

function syncHeightUI() {
  const cm = Math.round(camera.position.y * 100);
  if (document.activeElement !== $('camHNum')) $('camHNum').value = cm;
  if (document.activeElement !== $('camH')) $('camH').value = cm;
}

// ------------------------------------------------------------------ point picking
const raycaster = new THREE.Raycaster();
function rayAt(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const ndc = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
  camera.updateMatrixWorld();
  raycaster.setFromCamera(ndc, camera);
  return raycaster.ray;
}
/** Nearest cloud point under the cursor (within ~radiusPx), honouring the ceiling cut. */
function pickPoint(clientX, clientY, radiusPx = 6) {
  if (!positions) return null;
  const ray = rayAt(clientX, clientY);
  const ox = ray.origin.x, oy = ray.origin.y, oz = ray.origin.z;
  const dx = ray.direction.x, dy = ray.direction.y, dz = ray.direction.z;
  const tan = radiusPx / S.fy, tan2 = tan * tan;
  const clip = S.clipY;
  let tmin = Infinity;
  const cand = [];
  const P = positions;
  for (let i = 0, n = nPts * 3; i < n; i += 3) {
    const y = P[i + 1];
    if (y > clip) continue;
    const ax = P[i] - ox, ay = y - oy, az = P[i + 2] - oz;
    const t = ax * dx + ay * dy + az * dz;
    if (t < NEAR) continue;
    const perp2 = ax * ax + ay * ay + az * az - t * t;
    if (perp2 > t * t * tan2) continue;
    cand.push(i, t, perp2 / (t * t));
    if (t < tmin) tmin = t;
  }
  if (!cand.length) return null;
  // front-most surface: among points within 3 cm of the nearest, take the one closest to the cursor ray
  const slab = Math.max(0.03, tmin * 0.01);
  let best = -1, bestA = Infinity;
  for (let j = 0; j < cand.length; j += 3) {
    if (cand[j + 1] <= tmin + slab && cand[j + 2] < bestA) { bestA = cand[j + 2]; best = cand[j]; }
  }
  return new THREE.Vector3(P[best], P[best + 1], P[best + 2]);
}

// ------------------------------------------------------------------ measure + landmark
function setTool(tool) {
  S.tool = S.tool === tool ? null : tool;
  if (S.tool !== 'measure') clearPending();
  $('btnMeasure').classList.toggle('active', S.tool === 'measure');
  $('btnRef').classList.toggle('active', S.tool === 'ref');
  stage.classList.toggle('picking', !!S.tool);
  updateToolTip();
}
function updateToolTip() {
  const tt = $('toolTip');
  if (!S.tool) { tt.hidden = true; return; }
  tt.hidden = false;
  tt.innerHTML = S.tool === 'measure'
    ? (S.pending ? 'Measure: click the <b>second</b> point' : 'Measure: click the <b>first</b> point') + ' · drag still navigates · <kbd>Esc</kbd> done'
    : 'Landmark: click the object you will measure the tripod from (e.g. the purifier) · <kbd>Esc</kbd> cancel';
}
let pendingMesh = null;
function clearPending() {
  S.pending = null;
  if (pendingMesh) { measGroup.remove(pendingMesh); pendingMesh = null; }
}
function addMeasure(a, b) {
  const id = (S.measures.at(-1)?.id || 0) + 1;
  const g = new THREE.Group();
  g.add(fatLine(a, b, 0xffb84f));
  for (const p of [a, b]) { const m = new THREE.Mesh(markerGeo, overlayMat(0xffb84f)); m.position.copy(p); m.renderOrder = 11; g.add(m); }
  measGroup.add(g);
  const el = document.createElement('div'); el.className = 'mlabel';
  const d = a.distanceTo(b) * 100;
  el.textContent = `${d.toFixed(1)} cm`;
  $('labels').appendChild(el);
  const m = { id, a: a.clone(), b: b.clone(), d, g, el };
  S.measures.push(m);
  labelItems.push({ el, pos: a.clone().lerp(b, 0.5), owner: m });
  renderMeasList();
  viewChanged();
  return m;
}
function removeMeasure(m) {
  measGroup.remove(m.g); m.el.remove();
  labelItems = labelItems.filter((it) => it.owner !== m);
  S.measures = S.measures.filter((x) => x !== m);
  renderMeasList(); viewChanged();
}
function renderMeasList() {
  const ul = $('measList');
  ul.innerHTML = '';
  if (S.ref) {
    const li = document.createElement('li');
    li.innerHTML = `<span class="swatch" style="background:#5fd38d"></span><span class="grow">Landmark<span class="meta">x ${fmt(S.ref.x * 100, 0)} · y ${fmt(S.ref.y * 100, 0)} · z ${fmt(S.ref.z * 100, 0)} cm</span></span>`;
    const x = document.createElement('button'); x.textContent = '×'; x.title = 'Remove landmark';
    x.onclick = () => setRef(null);
    li.appendChild(x); ul.appendChild(li);
  }
  for (const m of S.measures) {
    const li = document.createElement('li');
    const dd = m.b.clone().sub(m.a).multiplyScalar(100);
    li.innerHTML = `<span class="swatch" style="background:#ffb84f"></span><span class="grow"><b>${m.d.toFixed(1)} cm</b>
      <span class="meta">Δx ${fmt(Math.abs(dd.x))} · Δy ${fmt(Math.abs(dd.y))} · Δz ${fmt(Math.abs(dd.z))} · horiz ${fmt(Math.hypot(dd.x, dd.z))}</span></span>`;
    const x = document.createElement('button'); x.textContent = '×'; x.title = 'Delete measurement';
    x.onclick = () => removeMeasure(m);
    li.appendChild(x); ul.appendChild(li);
  }
  if (!S.ref && !S.measures.length) ul.innerHTML = '<li class="empty">Click “Measure”, then two points. Compare with a tape measure.</li>';
}
let refObj = null;
function setRef(p) {
  if (refObj) { scene.remove(refObj.g); refObj.el.remove(); labelItems = labelItems.filter((it) => it.owner !== refObj); refObj = null; }
  S.ref = p ? p.clone() : null;
  if (p) {
    const g = new THREE.Group();
    const m = new THREE.Mesh(markerGeo, overlayMat(0x5fd38d)); m.position.copy(p); m.renderOrder = 11; g.add(m);
    g.add(fatLine(new THREE.Vector3(p.x, 0, p.z), p, 0x5fd38d, 2));
    scene.add(g);
    const el = document.createElement('div'); el.className = 'rlabel'; el.textContent = 'landmark';
    $('labels').appendChild(el);
    refObj = { g, el };
    labelItems.push({ el, pos: p.clone(), owner: refObj });
  }
  try { if (p) localStorage.setItem(refKey(), JSON.stringify([p.x, p.y, p.z])); else localStorage.removeItem(refKey()); } catch { /* storage unavailable */ }
  renderMeasList(); viewChanged();
}
const refKey = () => 'roomtwin.landmark.' + sceneKey;

// ------------------------------------------------------------------ clicks on the canvas
let down = null;
canvas.addEventListener('pointerdown', (e) => {
  down = { x: e.clientX, y: e.clientY, t: performance.now(), b: e.button };
  if (S.mode === 'walk' && e.button === 0 && !plc.isLocked) {
    lookDrag = { x: e.clientX, y: e.clientY };
    canvas.setPointerCapture(e.pointerId);
  }
});
let lookDrag = null;
canvas.addEventListener('pointermove', (e) => {
  if (!lookDrag) return;
  const dx = e.clientX - lookDrag.x, dy = e.clientY - lookDrag.y;
  lookDrag = { x: e.clientX, y: e.clientY };
  if (!dx && !dy) return;
  const k = 2 * Math.atan(S.H / 2 / S.fy) / S.H; // radians per pixel ~ matches the lens
  const e0 = euler();
  setPose(camera.position, (e0.y + dx * k) / DEG, (e0.x + dy * k) / DEG, 0);
});
const endLook = () => { lookDrag = null; };
canvas.addEventListener('pointerup', (e) => {
  endLook();
  if (!down) return;
  const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
  const dt = performance.now() - down.t;
  const b = down.b; down = null;
  if (b !== 0 || moved > 5 || dt > 700) return;
  handleClick(e.clientX, e.clientY);
});
canvas.addEventListener('pointercancel', endLook);
canvas.addEventListener('dblclick', (e) => {
  if (S.tool || S.mode !== 'orbit') return;
  const p = pickPoint(e.clientX, e.clientY, 8);
  if (p) { controls.target.copy(p); S.orbitDist = camera.position.distanceTo(p); controls.update(); toast('Orbit centre set'); }
});
canvas.addEventListener('wheel', (e) => {
  if (S.mode !== 'walk') return;
  e.preventDefault();
  const p = camera.position.clone().addScaledVector(new THREE.Vector3(...horizFwd()), -e.deltaY * 0.002);
  const p0 = poseNow();
  setPose(p, p0.yaw, p0.pitch, p0.roll);
}, { passive: false });
function horizFwd() { const y = euler().y; return [-Math.sin(y), 0, -Math.cos(y)]; }

function handleClick(cx, cy) {
  if (S.tool === 'measure') {
    const p = pickPoint(cx, cy);
    if (!p) { toast('No point under the cursor — click on the cloud'); return; }
    if (!S.pending) {
      S.pending = p;
      pendingMesh = new THREE.Mesh(markerGeo, overlayMat(0xffb84f)); pendingMesh.position.copy(p); pendingMesh.renderOrder = 11;
      measGroup.add(pendingMesh);
    } else {
      const m = addMeasure(S.pending, p);
      clearPending();
      toast(`Distance: ${m.d.toFixed(1)} cm`);
    }
    updateToolTip(); viewChanged();
    return;
  }
  if (S.tool === 'ref') {
    const p = pickPoint(cx, cy);
    if (!p) { toast('No point under the cursor'); return; }
    setRef(p); setTool('ref');
    toast('Landmark set — the HUD now shows the camera offset from it');
    return;
  }
  // otherwise: click on a photo frustum snaps to it
  if (frustaGroup.visible && S.cams.length) {
    const rect = canvas.getBoundingClientRect();
    raycaster.setFromCamera(new THREE.Vector2(((cx - rect.left) / rect.width) * 2 - 1, -((cy - rect.top) / rect.height) * 2 + 1), camera);
    const hits = raycaster.intersectObjects(S.cams.filter((c) => c.group.visible).map((c) => c.quad), false);
    if (hits.length) snapToPhoto(hits[0].object.userData.cam);
  }
}

// ------------------------------------------------------------------ source-photo cameras
function mat3(a) {
  if (a.length === 9 && !Array.isArray(a[0])) return [a.slice(0, 3), a.slice(3, 6), a.slice(6, 9)];
  return a;
}
function setCams(list, baseUrl) {
  for (const c of S.cams) { frustaGroup.remove(c.group); c.label?.remove(); }
  labelItems = labelItems.filter((it) => !it.cam);
  S.cams = [];
  if (Array.isArray(list?.cameras)) list = list.cameras;
  if (!Array.isArray(list)) list = [];
  for (const raw of list) {
    try {
      const K = mat3(raw.K), R = mat3(raw.R), t = raw.t.flat ? raw.t.flat() : raw.t;
      const Rm = new THREE.Matrix3().set(...R[0], ...R[1], ...R[2]);
      const C = new THREE.Vector3(...t).applyMatrix3(Rm.clone().transpose()).multiplyScalar(-1);
      const xAx = new THREE.Vector3(...R[0]), yAx = new THREE.Vector3(...R[1]).negate(), zAx = new THREE.Vector3(...R[2]).negate();
      const q = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(xAx, yAx, zAx));
      const cam = { name: raw.name || `cam${S.cams.length + 1}`, K, R, t, width: raw.width, height: raw.height, C, q, raw };
      cam.urls = raw.image_url ? [resolveUrl(raw.image_url, baseUrl), resolveUrl(raw.image_url, ROOT)] : [];
      buildFrustum(cam);
      S.cams.push(cam);
    } catch (err) { console.warn('bad camera entry', raw, err); }
  }
  renderCamList();
  viewChanged();
}
function buildFrustum(cam) {
  const d = 0.22, { K, width: w, height: h } = cam;
  const toWorld = (u, v) => new THREE.Vector3((u - K[0][2]) / K[0][0] * d, -(v - K[1][2]) / K[1][1] * d, -d)
    .applyQuaternion(cam.q).add(cam.C);
  const c = [toWorld(0, 0), toWorld(w, 0), toWorld(w, h), toWorld(0, h)];
  const pts = [];
  for (let i = 0; i < 4; i++) pts.push(cam.C, c[i], c[i], c[(i + 1) % 4]);
  const g = new THREE.Group();
  const lines = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x4fb3ff }));
  g.add(lines);
  const qg = new THREE.BufferGeometry();
  qg.setAttribute('position', new THREE.Float32BufferAttribute([...c[0].toArray(), ...c[1].toArray(), ...c[2].toArray(), ...c[3].toArray()], 3));
  qg.setAttribute('uv', new THREE.Float32BufferAttribute([0, 1, 1, 1, 1, 0, 0, 0], 2));
  qg.setIndex([0, 3, 1, 1, 3, 2]);
  const qm = new THREE.MeshBasicMaterial({ color: 0x1d3a52, side: THREE.DoubleSide, transparent: true, opacity: 0.85 });
  const quad = new THREE.Mesh(qg, qm);
  quad.userData.cam = cam;
  g.add(quad);
  frustaGroup.add(g);
  cam.group = g; cam.quad = quad;
  const el = document.createElement('div'); el.className = 'clabel'; el.textContent = cam.name;
  $('labels').appendChild(el);
  cam.label = el;
  labelItems.push({ el, pos: cam.C.clone(), cam, show: () => frustaGroup.visible && cam.group.visible });
  loadCamImage(cam, 0);
}
function loadCamImage(cam, i) {
  if (i >= cam.urls.length) { cam.imgFailed = true; renderCamList(); return; }
  const img = new Image();
  img.onload = () => {
    cam.imgUrl = cam.urls[i];
    const s = Math.min(1, 384 / Math.max(img.naturalWidth, img.naturalHeight));
    const cv = document.createElement('canvas');
    cv.width = Math.round(img.naturalWidth * s); cv.height = Math.round(img.naturalHeight * s);
    cv.getContext('2d').drawImage(img, 0, 0, cv.width, cv.height);
    const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace;
    cam.quad.material.map = tex; cam.quad.material.color.set(0xffffff); cam.quad.material.needsUpdate = true;
    if ((img.naturalWidth > img.naturalHeight) !== (cam.width > cam.height)) console.warn(`${cam.name}: image orientation differs from width/height in cams.json`);
    viewChanged();
  };
  img.onerror = () => loadCamImage(cam, i + 1);
  img.src = cam.urls[i];
}
function renderCamList() {
  const ul = $('camList');
  ul.innerHTML = '';
  if (!S.cams.length) { ul.innerHTML = '<li class="empty">No cameras loaded</li>'; return; }
  for (const cam of S.cams) {
    const li = document.createElement('li');
    li.className = 'click' + (S.photo === cam ? ' sel' : '');
    const feq = cam.K[0][0] * DIAG35 / Math.hypot(cam.width, cam.height);
    li.innerHTML = `<span class="swatch" style="background:#4fb3ff"></span><span class="grow">${escapeHtml(cam.name)}
      <span class="meta">${feq.toFixed(0)} mm eq · ${cam.width}×${cam.height} · h ${fmt(cam.C.y * 100, 0)} cm${cam.imgFailed ? ' · image missing' : ''}</span></span>`;
    li.onclick = () => snapToPhoto(cam);
    ul.appendChild(li);
  }
}
function snapToPhoto(cam) {
  S.photo = cam;
  camera.position.copy(cam.C);
  camera.quaternion.copy(cam.q);
  camera.updateMatrixWorld();
  S.orbitDist = 1.5; syncOrbitTarget();
  for (const c of S.cams) c.group.visible = c !== cam;
  const po = $('photoOverlay');
  po.hidden = !cam.imgUrl && !cam.urls.length;
  if (cam.imgUrl || cam.urls[0]) po.src = cam.imgUrl || cam.urls[0];
  po.style.opacity = $('photoOpacity').value / 100;
  $('btnExitPhoto').disabled = false;
  setSegOn('lensSeg', null); setSegOn('aspectSeg', null);
  renderCamList();
  layout();
  toast(`Photo view: ${cam.name} — slide “Photo overlay” to compare`);
}
function exitPhoto() {
  if (!S.photo) return;
  S.photo = null;
  for (const c of S.cams) c.group.visible = true;
  $('photoOverlay').hidden = true;
  $('btnExitPhoto').disabled = true;
  setSegOn('lensSeg', String(S.lensMm)); setSegOn('aspectSeg', S.aspect);
  renderCamList();
  layout();
}

// ------------------------------------------------------------------ minimap
const mm = { cv: $('minimap'), base: null, scale: 1, x0: 0, z0: 0, w: 1, h: 1 };
function buildMinimap() {
  if (!positions || !S.bounds) return;
  const b = S.bounds, m = 0.3;
  const x0 = b.min.x - m, x1 = b.max.x + m, z0 = b.min.z - m, z1 = b.max.z + m;
  const maxPx = 220;
  const scale = maxPx / Math.max(x1 - x0, z1 - z0);
  const w = Math.max(40, Math.round((x1 - x0) * scale)), h = Math.max(40, Math.round((z1 - z0) * scale));
  Object.assign(mm, { scale, x0, z0, w, h });
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  mm.cv.width = w * dpr; mm.cv.height = h * dpr; mm.cv.style.width = w + 'px'; mm.cv.style.height = h + 'px';
  const top = new Float32Array(w * h).fill(-Infinity), col = new Uint8ClampedArray(w * h * 3), tall = new Uint32Array(w * h);
  const cut = Math.min(S.clipY, b.ceil > 1.8 ? b.ceil - 0.25 : Infinity);
  const P = positions, Cc = colorsAttr;
  for (let i = 0; i < nPts; i++) {
    const x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2];
    if (y > cut) continue;
    const px = ((x - x0) * scale) | 0, pz = ((z - z0) * scale) | 0;
    if (px < 0 || pz < 0 || px >= w || pz >= h) continue;
    const c = pz * w + px;
    if (y > 0.3 && y < 2.0) tall[c]++;
    if (y > top[c]) {
      top[c] = y;
      if (Cc) { for (let k = 0; k < 3; k++) col[3 * c + k] = 255 * Math.pow(Math.min(1, Cc[3 * i + k]), 1 / 2.2); }
      else { col[3 * c] = col[3 * c + 1] = col[3 * c + 2] = 160; }
    }
  }
  const nz = Array.from(tall).filter((v) => v > 0).sort((a, b2) => a - b2);
  const thr = Math.max(3, 0.2 * (nz[Math.floor(nz.length * 0.95)] || 0));
  const wall = new Uint8Array(w * h);
  for (let zz = 0; zz < h; zz++) for (let xx = 0; xx < w; xx++) {
    if (tall[zz * w + xx] < thr) continue;
    for (let oz = -1; oz <= 1; oz++) for (let ox = -1; ox <= 1; ox++) {
      const X = xx + ox, Z = zz + oz;
      if (X >= 0 && Z >= 0 && X < w && Z < h) wall[Z * w + X] = 1;
    }
  }
  const base = document.createElement('canvas'); base.width = w; base.height = h;
  const ctx = base.getContext('2d'), id = ctx.createImageData(w, h);
  for (let c = 0; c < w * h; c++) {
    const o = 4 * c;
    if (wall[c]) { id.data[o] = 225; id.data[o + 1] = 230; id.data[o + 2] = 238; id.data[o + 3] = 255; }
    else if (top[c] > -Infinity) { id.data[o] = col[3 * c] * 0.55; id.data[o + 1] = col[3 * c + 1] * 0.55; id.data[o + 2] = col[3 * c + 2] * 0.55; id.data[o + 3] = 255; }
  }
  ctx.putImageData(id, 0, 0);
  mm.base = base;
  drawMinimap();
}
const toMap = (x, z) => [(x - mm.x0) * mm.scale, (z - mm.z0) * mm.scale];
const fromMap = (px, pz) => [px / mm.scale + mm.x0, pz / mm.scale + mm.z0];
function drawMinimap() {
  if (!mm.base || !S.overlays) return;
  const dpr = mm.cv.width / mm.w;
  const ctx = mm.cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, mm.w, mm.h);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(mm.base, 0, 0);
  // origin
  const [ox, oz] = toMap(0, 0);
  ctx.strokeStyle = 'rgba(255,255,255,.35)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(ox - 5, oz); ctx.lineTo(ox + 5, oz); ctx.moveTo(ox, oz - 5); ctx.lineTo(ox, oz + 5); ctx.stroke();
  // scale bar 1 m
  ctx.fillStyle = 'rgba(255,255,255,.7)'; ctx.fillRect(6, mm.h - 8, mm.scale, 2);
  ctx.font = '10px -apple-system, sans-serif'; ctx.fillText('1 m', 8, mm.h - 12);
  ctx.fillText('−Z ↑', mm.w - 30, 11);
  // photo cams
  for (const c of S.cams) {
    const [x, z] = toMap(c.C.x, c.C.z);
    const f = new THREE.Vector3(0, 0, -1).applyQuaternion(c.q);
    ctx.strokeStyle = S.photo === c ? '#fff' : '#4fb3ff'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(x, z, 2.5, 0, 2 * Math.PI); ctx.moveTo(x, z); ctx.lineTo(x + f.x * 10, z + f.z * 10); ctx.stroke();
  }
  // measures
  ctx.strokeStyle = '#ffb84f'; ctx.lineWidth = 1.5;
  for (const m of S.measures) { const a = toMap(m.a.x, m.a.z), b = toMap(m.b.x, m.b.z); ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke(); }
  if (S.ref) { const [x, z] = toMap(S.ref.x, S.ref.z); ctx.fillStyle = '#5fd38d'; ctx.beginPath(); ctx.arc(x, z, 4, 0, 2 * Math.PI); ctx.fill(); }
  // view cone
  const p = camera.position, yaw = euler().y, hf = fovNow().h * DEG / 2;
  const [cx, cz] = toMap(p.x, p.z);
  const L = 1.6 * mm.scale;
  const dir = (a) => [cx - Math.sin(a) * L, cz - Math.cos(a) * L];
  ctx.fillStyle = 'rgba(79,179,255,.22)'; ctx.strokeStyle = 'rgba(79,179,255,.9)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(cx, cz); ctx.lineTo(...dir(yaw + hf)); ctx.lineTo(...dir(yaw - hf)); ctx.closePath(); ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(cx, cz, 3.5, 0, 2 * Math.PI); ctx.fill();
}
{
  let drag = null;
  const pos = (e) => { const r = mm.cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  mm.cv.addEventListener('pointerdown', (e) => {
    if (!mm.base) return;
    mm.cv.setPointerCapture(e.pointerId);
    const [px, pz] = pos(e), [x, z] = fromMap(px, pz);
    const p0 = poseNow();
    drag = { px, pz };
    setPose(new THREE.Vector3(x, p0.y, z), p0.yaw, p0.pitch, 0);
  });
  mm.cv.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const [px, pz] = pos(e);
    if (Math.hypot(px - drag.px, pz - drag.pz) < 6) return;
    const p0 = poseNow();
    setPose(camera.position, Math.atan2(-(px - drag.px), -(pz - drag.pz)) / DEG, p0.pitch, 0);
  });
  const end = () => { drag = null; };
  mm.cv.addEventListener('pointerup', end); mm.cv.addEventListener('pointercancel', end);
}

// ------------------------------------------------------------------ loading the cloud
function computeBounds() {
  const step = Math.max(1, Math.floor(nPts / 200000));
  const xs = [], ys = [], zs = [];
  for (let i = 0; i < nPts; i += step) { xs.push(positions[3 * i]); ys.push(positions[3 * i + 1]); zs.push(positions[3 * i + 2]); }
  const q = (a, f) => a[Math.min(a.length - 1, Math.max(0, Math.floor(f * a.length)))];
  for (const a of [xs, ys, zs]) a.sort((u, v) => u - v);
  S.bounds = {
    min: new THREE.Vector3(q(xs, 0.005), q(ys, 0.005), q(zs, 0.005)),
    max: new THREE.Vector3(q(xs, 0.995), q(ys, 0.995), q(zs, 0.995)),
    ceil: q(ys, 0.995),
  };
  S.bounds.center = S.bounds.min.clone().lerp(S.bounds.max, 0.5);
  S.bounds.size = S.bounds.max.clone().sub(S.bounds.min);
}
function setCloud(geom, label) {
  if (cloud) { scene.remove(cloud); cloud.geometry.dispose(); }
  if (!geom.getAttribute('color')) {
    const n = geom.getAttribute('position').count;
    geom.setAttribute('color', new THREE.Float32BufferAttribute(new Float32Array(n * 3).fill(0.75), 3));
  }
  cloud = new THREE.Points(geom, ptMat);
  cloud.frustumCulled = false;
  scene.add(cloud);
  positions = geom.getAttribute('position').array;
  colorsAttr = geom.getAttribute('color').array;
  nPts = geom.getAttribute('position').count;
  computeBounds();
  const b = S.bounds;
  // default point size from a rough density estimate (room-box surface area / point count)
  const sx = b.size.x, sy = Math.max(b.size.y, 0.5), sz = b.size.z;
  const spacing = Math.sqrt(1.3 * 2 * (sx * sz + sx * sy + sz * sy) / Math.max(1, nPts));
  S.pointSizeMm = THREE.MathUtils.clamp(Math.round(spacing * 1000 * 1.6), 2, 40);
  $('ptSize').value = S.pointSizeMm; $('ptSizeVal').textContent = `${S.pointSizeMm} mm`; updatePointSize();
  const clipMax = Math.max(300, Math.ceil((b.max.y * 100 + 30) / 10) * 10);
  $('clipY').max = clipMax; $('clipY').value = clipMax; setClip(Infinity);
  $('sceneStat').textContent = `${nPts.toLocaleString()} points · ${b.size.x.toFixed(2)} × ${b.size.z.toFixed(2)} m footprint · top ${b.max.y.toFixed(2)} m`;
  $('sceneName').textContent = label;
  $('sceneName').title = label;
  buildMinimap();
  if (!applyHashPose()) insideView();
  viewChanged();
}
function loadPlyUrl(url) {
  const loading = $('loading');
  loading.classList.remove('hide');
  $('loadingText').textContent = 'Loading point cloud…';
  new PLYLoader().load(url, (geom) => {
    loading.classList.add('hide');
    setCloud(geom, plyParam);
  }, (xhr) => {
    if (xhr.total) $('loadingText').textContent = `Loading point cloud… ${Math.round(100 * xhr.loaded / xhr.total)}%`;
    else $('loadingText').textContent = `Loading point cloud… ${(xhr.loaded / 1e6).toFixed(1)} MB`;
  }, (err) => {
    $('loadingText').innerHTML = `Could not load <code>${escapeHtml(url)}</code><br><small>${escapeHtml(err?.message || err)}</small><br><small>Serve the repo root with <code>python3 -m http.server</code> and pass <code>?ply=outputs/&lt;scene&gt;/&lt;method&gt;/metric.ply</code></small>`;
    $('loading').querySelector('.spinner').style.display = 'none';
    console.error(err);
  });
}
async function loadCamsUrl(url, quiet) {
  try {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    setCams(await r.json(), url);
  } catch (err) {
    if (!quiet) toast(`Could not load cameras: ${err.message}`, true);
  }
}

// ------------------------------------------------------------------ views
function insideView() {
  const b = S.bounds;
  const y0 = camera.position.y;
  const h = y0 > 0.5 && y0 < 2.2 ? y0 : 1.4;
  S.orbitDist = Math.max(1, b.size.z * 0.6);
  setPose(new THREE.Vector3(b.center.x, h, b.center.z + b.size.z * 0.4), 0, -4);
}
function overviewView() {
  const b = S.bounds;
  if (b.ceil > 1.8) { setClip(b.ceil - 0.2); $('clipY').value = Math.round((b.ceil - 0.2) * 100); }
  setMode('orbit');
  // fit the room's footprint in the frame, looking down at ~60°
  const f = fovNow();
  const half = Math.max(b.size.x / 2 / Math.tan(f.h * DEG / 2), b.size.z / 2 / Math.tan(f.v * DEG / 2));
  const dist = Math.max(1.5, half * 1.25 + Math.max(b.size.x, b.size.z) * 0.3);
  const target = new THREE.Vector3(b.center.x, 0.4, b.center.z);
  const el = 60 * DEG;
  camera.position.set(target.x, target.y + dist * Math.sin(el), target.z + dist * Math.cos(el));
  camera.lookAt(target);
  controls.target.copy(target);
  S.orbitDist = camera.position.distanceTo(target);
  viewChanged();
}
function setClip(y) {
  S.clipY = y;
  clipPlane.constant = Number.isFinite(y) ? y : 1e6;
  $('clipYVal').textContent = Number.isFinite(y) ? `${Math.round(y * 100)} cm` : 'off';
  buildMinimap();
  viewChanged();
}

// ------------------------------------------------------------------ modes / lens / aspect
function setSegOn(id, val) {
  for (const b of $(id).querySelectorAll('button')) b.classList.toggle('on', val != null && (b.dataset.mode ?? b.dataset.mm ?? b.dataset.aspect) === val);
}
function setMode(mode) {
  if (S.mode === mode) return;
  S.mode = mode;
  setSegOn('modeSeg', mode);
  if (mode === 'walk') {
    controls.enabled = false;
  } else {
    if (plc.isLocked) plc.unlock();
    // orbit around what is in the middle of the frame
    const fr = S.frame, rect = canvas.getBoundingClientRect();
    const p = pickPoint(rect.left + fr.x + fr.w / 2, rect.top + fr.y + fr.h / 2, 12);
    S.orbitDist = p ? THREE.MathUtils.clamp(camera.position.distanceTo(p), 0.3, 8) : 2;
    syncOrbitTarget();
    controls.enabled = true;
  }
  updateNavHint();
  viewChanged();
}
function updateNavHint() {
  $('navHint').innerHTML = S.mode === 'orbit'
    ? 'Drag to orbit · right-drag / two-finger-drag+⇧ to pan · scroll to zoom · double-click sets the orbit centre · <kbd>W A S D</kbd> move · <kbd>Q</kbd>/<kbd>E</kbd> height · <kbd>V</kbd> walk'
    : 'Drag to look · scroll to step forward/back · <kbd>W A S D</kbd> move · <kbd>←</kbd><kbd>→</kbd> turn · <kbd>↑</kbd><kbd>↓</kbd> tilt · <kbd>Q</kbd>/<kbd>E</kbd> height · <kbd>⇧</kbd> fast, <kbd>⌥</kbd> slow · <kbd>V</kbd> orbit';
  $('navHint').innerHTML += ' · <kbd>H</kbd> hide overlays';
}
function setLens(mm) {
  mm = THREE.MathUtils.clamp(+mm || 26, 5, 400);
  S.lensMm = mm;
  $('lensMm').value = +mm.toFixed(1);
  if (S.photo) exitPhoto();
  setSegOn('lensSeg', String(mm));
  layout();
}
function setAspect(a) {
  S.aspect = a;
  if (S.photo) exitPhoto();
  setSegOn('aspectSeg', a);
  layout();
}

// ------------------------------------------------------------------ bookmarks
const bmKey = () => 'roomtwin.shots.' + sceneKey;
function loadBms() {
  try { const v = JSON.parse(localStorage.getItem(bmKey()) || '[]'); return Array.isArray(v) ? v : []; } catch { return []; }
}
function storeBms() {
  try { localStorage.setItem(bmKey(), JSON.stringify(S.bms)); return true; } catch { toast('Browser storage unavailable — use Export to keep shots', true); return false; }
}
function currentShot(name) {
  const p = poseNow();
  const r = (v, d) => +v.toFixed(d);
  return {
    name, x: r(p.x, 4), y: r(p.y, 4), z: r(p.z, 4), yaw: r(p.yaw, 2), pitch: r(p.pitch, 2), roll: r(p.roll, 2),
    lensMm: S.photo ? r(lensNow(), 2) : S.lensMm, aspect: S.photo ? null : S.aspect, photo: S.photo?.name || null,
    hfov: r(fovNow().h, 2), savedAt: new Date().toISOString(),
  };
}
function applyShot(s) {
  const cam = s.photo && S.cams.find((c) => c.name === s.photo);
  if (cam) snapToPhoto(cam);
  else {
    if (S.photo) exitPhoto();
    if (s.aspect && ASPECTS[s.aspect]) { S.aspect = s.aspect; setSegOn('aspectSeg', s.aspect); }
    if (s.lensMm) setLens(s.lensMm);
  }
  setPose(new THREE.Vector3(s.x, s.y, s.z), s.yaw || 0, s.pitch || 0, s.roll || 0);
}
function renderBms() {
  const ul = $('bmList');
  ul.innerHTML = '';
  if (!S.bms.length) { ul.innerHTML = '<li class="empty">No saved shots yet.</li>'; return; }
  S.bms.forEach((s, i) => {
    const li = document.createElement('li'); li.className = 'click';
    li.innerHTML = `<span class="grow">${escapeHtml(s.name)}<span class="meta">x ${fmt(s.x * 100, 0)} z ${fmt(s.z * 100, 0)} · h ${fmt(s.y * 100, 0)} cm · yaw ${fmtS(s.yaw, 0)}° · ${s.photo ? 'photo' : lensName(s.lensMm)} ${s.aspect || ''}</span></span>`;
    li.onclick = () => { applyShot(s); toast(`Shot “${s.name}”`); };
    const x = document.createElement('button'); x.textContent = '×'; x.title = 'Delete shot';
    x.onclick = (e) => { e.stopPropagation(); S.bms.splice(i, 1); storeBms(); renderBms(); };
    li.appendChild(x); ul.appendChild(li);
  });
}
function shotDescription(s) {
  const lines = [
    `Shot “${s.name}”:`,
    `• Camera (lens centre) at X ${fmt(s.x * 100, 0)} cm, Z ${fmt(s.z * 100, 0)} cm from the room origin, ${fmt(s.y * 100, 0)} cm above the floor (tripod height).`,
    `• Pointing yaw ${fmtS(s.yaw, 0)}° (0° = facing the −Z wall, + = turned left), tilt ${fmtS(s.pitch, 0)}°${Math.abs(s.roll) > 0.5 ? `, roll ${fmtS(s.roll, 1)}°` : ''}.`,
    `• Lens ${s.photo ? `as photo ${s.photo} (${s.lensMm} mm eq)` : lensName(s.lensMm)}, ${s.aspect ? (s.aspect === '9:16' ? '9:16 portrait' : s.aspect === '16:9' ? '16:9 landscape' : s.aspect) : 'photo frame'}, horizontal FOV ${s.hfov?.toFixed?.(0) ?? '?'}°.`,
  ];
  if (S.ref) {
    const dx = (s.x - S.ref.x) * 100, dz = (s.z - S.ref.z) * 100;
    lines.push(`• From the landmark: ${fmt(Math.abs(dx), 0)} cm toward ${dx >= 0 ? '+X' : '−X'}, ${fmt(Math.abs(dz), 0)} cm toward ${dz >= 0 ? '+Z' : '−Z'} (${fmt(Math.hypot(dx, dz), 0)} cm straight-line on the floor).`);
  }
  return lines.join('\n');
}
function download(name, text) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  a.download = name; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
}

// ------------------------------------------------------------------ URL hash pose (survives reloads / method switches)
let hashTimer = 0, hashReady = false;
function scheduleHash() {
  if (!hashReady) return;
  clearTimeout(hashTimer);
  hashTimer = setTimeout(() => {
    const p = poseNow();
    const v = [p.x.toFixed(3), p.y.toFixed(3), p.z.toFixed(3), p.yaw.toFixed(1), p.pitch.toFixed(1), S.lensMm, S.aspect].join(',');
    history.replaceState(null, '', `#cam=${v}`);
  }, 400);
}
function applyHashPose() {
  hashReady = true;
  const m = location.hash.match(/cam=([^&]+)/);
  if (!m) return false;
  const [x, y, z, yaw, pitch, lens, aspect] = decodeURIComponent(m[1]).split(',');
  if ([x, y, z].some((v) => !Number.isFinite(+v))) return false;
  if (ASPECTS[aspect]) { S.aspect = aspect; setSegOn('aspectSeg', aspect); }
  if (+lens) setLens(+lens);
  setPose(new THREE.Vector3(+x, +y, +z), +yaw || 0, +pitch || 0, 0);
  return true;
}

// ------------------------------------------------------------------ reconstruction-method switcher
async function discoverMethods() {
  const m = plyParam.match(/^(.*outputs\/[^/]+\/)([^/]+)\/([^/]+\.ply)$/);
  if (!m) return;
  const [, sceneDir, current, file] = m;
  try {
    const html = await (await fetch(resolveUrl(sceneDir))).text();
    const dirs = [...html.matchAll(/href="([^"?#/][^"]*)\/"/g)].map((x) => decodeURIComponent(x[1]));
    const ok = [];
    await Promise.all(dirs.map(async (d) => {
      try { const r = await fetch(resolveUrl(`${sceneDir}${d}/${file}`), { method: 'HEAD' }); if (r.ok) ok.push(d); } catch { /* skip */ }
    }));
    if (ok.length < 2) return;
    ok.sort();
    const sel = $('methodSel');
    sel.innerHTML = ok.map((d) => `<option ${d === current ? 'selected' : ''}>${escapeHtml(d)}</option>`).join('');
    $('methodRow').hidden = false;
    sel.onchange = () => {
      const p = new URLSearchParams(location.search);
      p.set('ply', `${sceneDir}${sel.value}/${file}`);
      const cp = p.get('cams');
      if (cp && cp.startsWith(`${sceneDir}${current}/`)) p.set('cams', cp.replace(`${sceneDir}${current}/`, `${sceneDir}${sel.value}/`));
      location.search = p.toString(); // hash (pose) is kept
    };
  } catch { /* directory listing unavailable */ }
}

// ------------------------------------------------------------------ UI wiring
function wire() {
  $('ptSize').oninput = (e) => { S.pointSizeMm = +e.target.value; $('ptSizeVal').textContent = `${S.pointSizeMm} mm`; updatePointSize(); viewChanged(); };
  $('clipY').oninput = (e) => { const v = +e.target.value; setClip(v >= +e.target.max ? Infinity : v / 100); };
  $('chkGrid').onchange = (e) => { grid.visible = axes.visible = e.target.checked; viewChanged(); };
  $('chkFrusta').onchange = (e) => { frustaGroup.visible = e.target.checked; viewChanged(); };
  $('chkRound').onchange = (e) => { roundU.value = e.target.checked ? 1 : 0; viewChanged(); };
  $('chkThirds').onchange = (e) => { $('thirds').hidden = !e.target.checked; };
  $('letterbox').oninput = (e) => { $('frame').style.setProperty('--lb', e.target.value / 100); $('letterboxVal').textContent = `${e.target.value}%`; };
  $('btnOverview').onclick = overviewView;
  $('btnInside').onclick = () => { setClip(Infinity); $('clipY').value = $('clipY').max; insideView(); };
  for (const b of $('modeSeg').querySelectorAll('button')) b.onclick = () => setMode(b.dataset.mode);
  for (const b of $('lensSeg').querySelectorAll('button')) b.onclick = () => setLens(+b.dataset.mm);
  for (const b of $('aspectSeg').querySelectorAll('button')) b.onclick = () => setAspect(b.dataset.aspect);
  $('lensMm').onchange = (e) => setLens(+e.target.value);
  const setH = (cm) => {
    const y = THREE.MathUtils.clamp(cm / 100, 0.02, 10);
    const d = y - camera.position.y;
    camera.position.y = y; controls.target.y += d; viewChanged();
  };
  $('camH').oninput = (e) => { setH(+e.target.value); $('camHNum').value = e.target.value; };
  $('camHNum').onchange = (e) => setH(+e.target.value);
  $('btnLevel').onclick = () => { const p = poseNow(); setPose(camera.position, p.yaw, 0, 0); };
  $('btnLock').onclick = () => { setMode('walk'); try { plc.lock(); } catch { toast('Pointer lock not available here — drag to look instead', true); } };
  $('btnMeasure').onclick = () => setTool('measure');
  $('btnRef').onclick = () => setTool('ref');
  $('btnClearMeas').onclick = () => { for (const m of [...S.measures]) removeMeasure(m); clearPending(); updateToolTip(); viewChanged(); };
  $('photoOpacity').oninput = (e) => { $('photoOverlay').style.opacity = e.target.value / 100; $('photoOpacityVal').textContent = `${e.target.value}%`; };
  $('btnExitPhoto').onclick = exitPhoto;

  // bookmarks
  const save = () => {
    const name = $('bmName').value.trim() || `Shot ${S.bms.length + 1}`;
    const s = currentShot(name);
    const i = S.bms.findIndex((b) => b.name === name);
    if (i >= 0) S.bms[i] = s; else S.bms.push(s);
    storeBms(); renderBms();
    $('bmName').value = '';
    toast(`Saved “${name}”`);
  };
  $('btnBmSave').onclick = save;
  $('bmName').onkeydown = (e) => { if (e.key === 'Enter') save(); };
  $('btnBmExport').onclick = () => download(`roomtwin-shots-${sceneKey.replace(/[^\w.-]+/g, '_')}.json`,
    JSON.stringify({ version: 1, scene: sceneKey, ply: plyParam, landmark: S.ref ? S.ref.toArray() : null, shots: S.bms }, null, 2));
  $('bmImport').onchange = async (e) => {
    const f = e.target.files[0]; e.target.value = '';
    if (!f) return;
    try {
      const j = JSON.parse(await f.text());
      const list = Array.isArray(j) ? j : j.shots;
      if (!Array.isArray(list)) throw new Error('no "shots" array');
      let n = 0;
      for (const s of list) {
        if (!s || typeof s.name !== 'string' || ![s.x, s.y, s.z].every(Number.isFinite)) continue;
        const i = S.bms.findIndex((b) => b.name === s.name);
        if (i >= 0) S.bms[i] = s; else S.bms.push(s);
        n++;
      }
      if (Array.isArray(j.landmark) && j.landmark.length === 3 && !S.ref) setRef(new THREE.Vector3(...j.landmark));
      storeBms(); renderBms(); toast(`Imported ${n} shot${n === 1 ? '' : 's'}`);
    } catch (err) { toast(`Import failed: ${err.message}`, true); }
  };
  $('btnCopyShot').onclick = async () => {
    const text = shotDescription(currentShot($('bmName').value.trim() || 'current view'));
    const ta = $('shotDesc');
    ta.hidden = false; ta.value = text; ta.style.height = 'auto'; ta.style.height = ta.scrollHeight + 2 + 'px';
    ta.focus(); ta.select();
    try {
      await Promise.race([navigator.clipboard.writeText(text), new Promise((_, rej) => setTimeout(() => rej(new Error('timeout')), 1500))]);
      toast('Shot description copied to the clipboard');
    } catch { toast('Description shown below — press ⌘C to copy'); }
  };

  // on-screen pad: hold to move
  for (const b of $('pad').querySelectorAll('button')) {
    const act = b.dataset.act;
    const on = (e) => { e.preventDefault(); b.setPointerCapture?.(e.pointerId); held.add(act); b.classList.add('held'); tick(0.1, PAD_KEYS[act]); };
    const off = () => { held.delete(act); b.classList.remove('held'); };
    b.addEventListener('pointerdown', on);
    b.addEventListener('pointerup', off); b.addEventListener('pointercancel', off); b.addEventListener('lostpointercapture', off);
  }

  // keyboard
  const typing = (el) => el && ((el.tagName === 'INPUT' && !['range', 'checkbox', 'button', 'file'].includes(el.type)) || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT');
  window.addEventListener('keydown', (e) => {
    if (typing(e.target) || e.metaKey || e.ctrlKey) return;
    if (e.code.startsWith('Arrow') || ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE'].includes(e.code)) {
      e.preventDefault();
      if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur();
    }
    if (!e.repeat && Object.values(PAD_KEYS).includes(e.code) && !keys.has(e.code)) tick(0.08, e.code);
    keys.add(e.code);
    if (e.repeat) return;
    switch (e.code) {
      case 'KeyM': setTool('measure'); break;
      case 'KeyR': setTool('ref'); break;
      case 'KeyV': setMode(S.mode === 'orbit' ? 'walk' : 'orbit'); break;
      case 'KeyL': $('btnLevel').click(); break;
      case 'Digit1': setLens(13); break;
      case 'Digit2': setLens(26); break;
      case 'Digit3': setLens(52); break;
      case 'KeyH': toggleOverlays(); break;
      case 'Escape': if (S.tool) setTool(S.tool); else if (S.photo) exitPhoto(); break;
      default: break;
    }
  });
  window.addEventListener('keyup', (e) => keys.delete(e.code));
  window.addEventListener('blur', () => { keys.clear(); held.clear(); });

  // drag & drop / open files
  const openFiles = async (files) => {
    for (const f of files) {
      if (/\.ply$/i.test(f.name)) {
        try { setCloud(new PLYLoader().parse(await f.arrayBuffer()), f.name); toast(`Loaded ${f.name}`); }
        catch (err) { toast(`Could not parse ${f.name}: ${err.message}`, true); }
      } else if (/\.json$/i.test(f.name)) {
        try { setCams(JSON.parse(await f.text()), ROOT); toast(`Loaded cameras from ${f.name}`); }
        catch (err) { toast(`Could not parse ${f.name}: ${err.message}`, true); }
      }
    }
  };
  $('fileOpen').onchange = (e) => { openFiles([...e.target.files]); e.target.value = ''; };
  stage.addEventListener('dragover', (e) => { e.preventDefault(); stage.classList.add('drop'); });
  stage.addEventListener('dragleave', () => stage.classList.remove('drop'));
  stage.addEventListener('drop', (e) => { e.preventDefault(); stage.classList.remove('drop'); openFiles([...e.dataTransfer.files]); });

  new ResizeObserver(layout).observe(stage);
}
function toggleOverlays() {
  S.overlays = !S.overlays;
  for (const id of ['hud', 'minimapWrap', 'pad', 'labels', 'frameTag']) $(id).style.visibility = S.overlays ? '' : 'hidden';
  // clean preview: also hide the 3D helpers
  frustaGroup.visible = S.overlays && $('chkFrusta').checked;
  grid.visible = axes.visible = S.overlays && $('chkGrid').checked;
  measGroup.visible = S.overlays;
  if (refObj) refObj.g.visible = S.overlays;
  toast(S.overlays ? 'Overlays shown' : 'Clean preview — H to show overlays');
  if (S.overlays) drawMinimap();
  viewChanged();
}

// ------------------------------------------------------------------ boot
wire();
updateNavHint();
S.bms = loadBms(); renderBms();
renderMeasList();
layout();
loadPlyUrl(resolveUrl(plyParam));
if (camsParam) loadCamsUrl(resolveUrl(camsParam));
else if (!params.get('ply')) loadCamsUrl(resolveUrl('viewer/test/cams.json'));
else loadCamsUrl(resolveUrl('cams.json', resolveUrl(plyParam)), true);
try { const r = JSON.parse(localStorage.getItem(refKey()) || 'null'); if (Array.isArray(r)) setRef(new THREE.Vector3(...r)); } catch { /* ignore */ }
discoverMethods();
requestAnimationFrame(loop);

// small debug/automation handle
window.roomtwin = { S, camera, controls, setPose, pickPoint, addMeasure, snapToPhoto, exitPhoto, setLens, setAspect, setMode, layout, poseNow, fovNow };
