/* The room in the browser: geometry and baked light from prepare.py, drawn with three.js.

   Everything that belongs to the room carries its light with it (baked by Blender, see bake.py), so walls, furniture and shadows cost almost nothing and look like
   the finished render. Only three things are computed live: the person (who can stand anywhere), the mirror, and shine on smooth surfaces.
   Units are Blender's: brightness 1 = 22.2 cd/m2, so its exposure numbers and its film look can be used as they are. Metres, y up, yaw 0 looks along +z. */
import * as THREE from './vendor/three.module.js';

const NIT = 1 / (2 ** 5 / (100 * 0.18 / 12.5)), RAD = Math.PI / 180, V3 = (...a) => new THREE.Vector3(...a);
const LONG43 = Math.hypot(36, 24) * .8, ASPECT = { '16:9': 16 / 9, '9:16': 9 / 16 };
export const small = matchMedia('(pointer: coarse)').matches;

/* ---- shaders ------------------------------------------------------------------------------------------------------------------- */
const HEAD = `precision highp float; precision highp int; precision highp sampler3D;\n`;
const ROOM_VS = HEAD + `
in vec4 position; in vec3 normal; in vec4 tint; in vec2 uv; in vec2 uv2;
uniform mat4 modelMatrix, viewMatrix, projectionMatrix; uniform float uTurn; uniform sampler2D uCornerA, uCornerB; uniform int uTexel, uCornerW; uniform vec4 uTile;
out vec3 vW, vN, vA, vB; out vec2 vUv, vUv2; out vec4 vTint;
void main() {
  vec4 w = modelMatrix * vec4(position.xyz, 1.); vW = w.xyz; float c = cos(uTurn), s = sin(uTurn); vN = vec3(c * normal.x + s * normal.z, normal.y, -s * normal.x + c * normal.z);
  vTint = vec4(tint.rgb * tint.rgb, tint.a);
#ifdef TEXTURED
  vUv = uv / uTile.xy + uTile.zw; vUv.y = 1. - vUv.y;
#endif
#ifdef ATLAS
  vUv2 = uv2;
#else
  int i = uTexel + gl_VertexID; ivec2 t = ivec2(i % uCornerW, i / uCornerW); vA = texelFetch(uCornerA, t, 0).rgb; vB = texelFetch(uCornerB, t, 0).rgb;
#endif
  gl_Position = projectionMatrix * viewMatrix * w;
}`;
const ROOM_FS = HEAD + `
in vec3 vW, vN, vA, vB; in vec2 vUv, vUv2; in vec4 vTint; out vec4 frag;
uniform sampler2D uAtlasA, uAtlasB, uMap, uRoughMap, uPicture; uniform samplerCube uEnv; uniform vec3 cameraPosition, uColor, uGlow, uBoxLo, uBoxHi, uGlassN, uRight, uIn; uniform vec4 uClip; uniform mat4 uMirror;
uniform float uMix, uRough, uMetal, uSpec, uShine, uMean, uOpacity, uBoxTurn;
vec3 spin(vec3 v, float a) { float c = cos(a), s = sin(a); return vec3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z); }
void main() {
  if (dot(uClip.xyz, vW) + uClip.w < 0.) discard;
#ifdef OUTSIDE
  vec3 d = normalize(vW - cameraPosition); vec2 q = vec2(.5 + atan(dot(d, uRight), -dot(d, uIn)) / 2.792527, .5 - asin(d.y) / 2.094395); frag = vec4(texture(uPicture, q).rgb * uGlow, 1.); return;
#endif
#ifdef MIRROR
  vec4 m = uMirror * vec4(vW, 1.); frag = vec4(texture(uPicture, m.xy / m.w).rgb * uColor, 1.); return;
#endif
#ifdef ATLAS
  vec3 E = mix(texture(uAtlasA, vUv2).rgb, texture(uAtlasB, vUv2).rgb, uMix);
#else
  vec3 E = mix(vA, vB, uMix);
#endif
  vec3 c = uColor; float rough = uRough;
#ifdef TINTED
  c = vTint.rgb; rough = vTint.a;
#endif
#ifdef MAPPED
  c = texture(uMap, vUv).rgb;
#endif
#ifdef ROUGHMAP
  rough = texture(uRoughMap, vUv).r;
#endif
  vec3 V = normalize(cameraPosition - vW), N = normalize(gl_FrontFacing ? vN : -vN), bend = fwidth(N); rough = clamp(sqrt(sqrt(pow(rough, 4.) + min(dot(bend, bend), .5))), 0., 1.);      // a highlight smaller than a pixel spreads instead of sparkling
  float nv = clamp(dot(N, V), .02, 1.);
#ifdef GLOWING
  vec3 glow = uGlow;
  #ifdef MAPPED
  glow *= c; c = vec3(.006);
  #endif
#else
  vec3 glow = vec3(0.);
#endif
  vec3 col = c * E * (1. - uMetal) + glow, f0 = mix(vec3(.08 * uSpec), c, uMetal); float alpha = uOpacity;
  if (uShine > 0.) {
    // the picture of the room from its middle, shifted as if painted on the walls (box projection)
    vec3 R = reflect(-V, N), p = spin(vW, uBoxTurn), r = spin(R, uBoxTurn), t = max((uBoxLo - p) / r, (uBoxHi - p) / r); float k = min(t.x, min(t.y, t.z)); vec3 dir = spin(p + r * max(k, 0.) - .5 * (uBoxLo + uBoxHi), -uBoxTurn);
    float lod = rough * (1.7 - .7 * rough) * 6.; vec3 L = min(textureLod(uEnv, dir, lod).rgb, vec3(uMean * mix(400., 4., clamp(rough * 3., 0., 1.))));      // a lamp in the room is not where this picture has it: on rough things only a soft glow of it
     vec4 q = rough * vec4(-1., -.0275, -.572, .022) + vec4(1., .0425, 1.04, -.04); float a = min(q.x * q.x, exp2(-9.28 * nv)) * q.x + q.y; vec2 ab = vec2(-1.04, 1.04) * a + q.zw;
    float hidden = clamp(dot(E, vec3(.33)) / max(uMean, 1e-6) * 1.3, 0., 1.);      // dark corners do not mirror the bright room
    vec3 s = f0 * ab.x + ab.y * min(1., 12. * f0.g);
#ifdef GLASS
    float f = .04 + .96 * pow(1. - nv, 5.); frag = vec4(L, f * uShine); return;
#endif
    // the rougher, the wider the part of the room it mirrors: from the picture of the room towards the light that arrives at this very spot
    col += s * mix(L * mix(1., hidden, .8), E, clamp(1.5 * rough - .1, 0., 1.)) * uShine;
  }
#ifdef GLASS
  discard;
#endif
  frag = vec4(col, alpha);
}`;
const QUAD_VS = HEAD + `in vec3 position; out vec2 q; void main() { q = position.xy * .5 + .5; gl_Position = vec4(position.xy, 0., 1.); }`;
/* one baked layer -> brightness, added to what is there. 8 bits per colour on a logarithmic scale; neighbours of the same surface are averaged, which hides the steps */
const LAYER_FS = HEAD + `in vec2 q; out vec4 frag; uniform sampler2D uImg; uniform vec3 uWeight; uniform float uStops; uniform bool uSoft;
void main() {
  ivec2 n = textureSize(uImg, 0), p = ivec2(gl_FragCoord.xy); if (uSoft) p.y = n.y - 1 - p.y; vec3 a = texelFetch(uImg, p, 0).rgb, v = a;
  if (uSoft) { vec3 s = a * 4.; vec3 w = vec3(4.); for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { if (x == 0 && y == 0) continue; vec3 b = texelFetch(uImg, clamp(p + ivec2(x, y), ivec2(0), n - 1), 0).rgb, k = vec3(lessThan(abs(b - a), vec3(.03))) * float(3 - abs(x) - abs(y)); s += b * k; w += k; } v = s / w; }
  frag = vec4(uWeight * exp2((v - 1.) * uStops) * vec3(greaterThan(a, vec3(.002))), 1.);
}`;
const FILM_FS = HEAD + `in vec2 q; out vec4 frag; uniform sampler2D uImg; uniform sampler3D uLut; uniform mat3 uWb; uniform float uGain, uN, uLo, uHi;
void main() {
  vec3 c = max(uWb * texture(uImg, q).rgb * uGain, 1e-7), x = clamp((log2(c) - uLo) / (uHi - uLo), 0., 1.); vec3 o = texture(uLut, x * (uN - 1.) / uN + .5 / uN).rgb;
  float n = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715)))) - .5; frag = vec4(o + n / 255., 1.);
}`;

/* ---- files --------------------------------------------------------------------------------------------------------------------- */
async function get(url, kind = 'json') { const r = await fetch(url); if (!r.ok) throw new Error(`${url.split('/').pop()}: ${r.status}`); return r[kind](); }
const bitmap = async (url) => createImageBitmap(await get(url, 'blob'), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });

export class Room {
  constructor(canvas) {
    const r = this.r = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, powerPreference: 'high-performance', preserveDrawingBuffer: true }); r.autoClear = false; r.outputColorSpace = THREE.LinearSRGBColorSpace; r.toneMapping = THREE.NoToneMapping; r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap; r.shadowMap.autoUpdate = false; r.info.autoReset = false; r.setPixelRatio(1);
    this.scene = new THREE.Scene(); this.cam = new THREE.PerspectiveCamera(); this.cam.matrixAutoUpdate = true; this.view = { pos: [0, 1.4, 0], yaw: 0, pitch: 0, tu: .6, tv: .34 }; this.exposure = 0; this.frame = { x: 0, y: 0, w: 1, h: 1 };
    this.half = { type: THREE.HalfFloatType, format: THREE.RGBAFormat, depthBuffer: true, colorSpace: THREE.NoColorSpace }; this.main = new THREE.WebGLRenderTarget(4, 4, { ...this.half, samples: 4 }); this.meterT = new THREE.WebGLRenderTarget(96, 96, this.half);
    this.quad = new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3))); this.quad.frustumCulled = false; this.qs = new THREE.Scene(); this.qs.add(this.quad); this.qc = new THREE.Camera();
    this.U = { uAtlasA: { value: null }, uAtlasB: { value: null }, uCornerA: { value: null }, uCornerB: { value: null }, uMix: { value: 0 }, uCornerW: { value: 1024 }, uEnv: { value: null }, uShine: { value: 1 }, uMean: { value: 1 }, uClip: { value: new THREE.Vector4(0, 0, 0, 1) }, uBoxLo: { value: V3() }, uBoxHi: { value: V3() }, uBoxTurn: { value: 0 } };
    this.kept = new Map(); this.personOn = true; this.dirty = true;
  }

  raw(fs, uniforms, defines = {}, more = {}) { return new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: fs === ROOM_FS ? ROOM_VS : QUAD_VS, fragmentShader: fs, uniforms, defines, ...more }); }
  pass(mat, target) { this.quad.material = mat; this.r.setRenderTarget(target); this.r.render(this.qs, this.qc); }

  async load(base, progress = () => {}) {
    this.base = base; const [D, film, gz] = await Promise.all([get(base + 'scene.json'), get(base + 'film.bin', 'arrayBuffer'), fetch(base + 'room.bin.gz')]); this.D = D; progress(.15);
    let seen = 0; const total = +gz.headers.get('content-length') || 1e7, count = new TransformStream({ transform(c, k) { seen += c.length; progress(.15 + .6 * Math.min(1, seen / total)); k.enqueue(c); } });
    const buf = await new Response(gz.body.pipeThrough(count).pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(); this.build(buf);
    const f = new Uint8Array(film), n = D.film.n, a = new Uint8Array(n ** 3 * 4); for (let i = 0; i < n ** 3; i++) { a[4 * i] = f[3 * i]; a[4 * i + 1] = f[3 * i + 1]; a[4 * i + 2] = f[3 * i + 2]; a[4 * i + 3] = 255; }
    const lut = new THREE.Data3DTexture(a, n, n, n); lut.format = THREE.RGBAFormat; lut.minFilter = lut.magFilter = THREE.LinearFilter; lut.unpackAlignment = 1; lut.needsUpdate = true;
    this.film = this.raw(FILM_FS, { uImg: { value: this.main.texture }, uLut: { value: lut }, uWb: { value: new THREE.Matrix3() }, uGain: { value: 1 }, uN: { value: n }, uLo: { value: D.film.lo }, uHi: { value: D.film.hi } }, {}, { depthTest: false, depthWrite: false });
    this.layer = this.raw(LAYER_FS, { uImg: { value: null }, uWeight: { value: V3() }, uStops: { value: D.stops }, uSoft: { value: true } }, {}, { depthTest: false, depthWrite: false, transparent: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendEquation: THREE.AddEquation });
    this.envT = new THREE.WebGLCubeRenderTarget(128, { ...this.half, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter }); this.envC = new THREE.CubeCamera(.03, 30, this.envT); this.U.uEnv.value = this.envT.texture; this.meT = new THREE.WebGLCubeRenderTarget(64, { ...this.half, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter }); this.meC = new THREE.CubeCamera(.12, 30, this.meT); this.pmrem = new THREE.PMREMGenerator(this.r);
    const P = D.room.polygon, a0 = -D.room.main_yaw * RAD, S = P.map(([x, z]) => [Math.cos(a0) * x + Math.sin(a0) * z, -Math.sin(a0) * x + Math.cos(a0) * z]), lo = [0, 1].map(i => Math.min(...S.map(p => p[i]))), hi = [0, 1].map(i => Math.max(...S.map(p => p[i]))); this.U.uBoxLo.value.set(lo[0], 0, lo[1]); this.U.uBoxHi.value.set(hi[0], D.room.height, hi[1]); this.U.uBoxTurn.value = a0; const m = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]; this.middle = [Math.cos(-a0) * m[0] + Math.sin(-a0) * m[1], D.room.height / 2, -Math.sin(-a0) * m[0] + Math.cos(-a0) * m[1]]; this.envC.position.set(...this.middle);
    await this.textures(); progress(.85); return this;
  }

  /* ---- geometry */
  build(buf) {
    const D = this.D; this.things = new Map(); this.bodies = {}; this.people = {}; this.mirrors = []; this.glow = []; this.maps = []; this.U.uCornerW.value = D.corner_w;
    for (const t of D.things) {
      if (t.role === 'person') {      // the head comes after its body and hangs on it
        const g = this.buildPerson(t, buf), b = this.people[t.name]; if (t.part === 'head' && b) { g.position.set(...t.neck); g.rotation.order = 'YXZ'; g.visible = true; b.add(g); b.userData.top = g; } else { this.scene.add(g); this.people[t.name] = g; } continue;
      }
      const g = new THREE.Group(); g.matrixAutoUpdate = false; g.userData = t; const at = V3(...t.at), ext = V3(...t.ext), pos = new THREE.BufferAttribute(new Uint16Array(buf, t.p, t.n * 4), 4, true), nor = new THREE.BufferAttribute(new Int8Array(buf, t.nor, t.n * 4), 4, true), tint = new THREE.BufferAttribute(new Uint8Array(buf, t.tint, t.n * 4), 4, true);
      t.turn = { value: 0 }; t.group = g;
      for (const d of t.draw) {
        const q = d.mat < 0 ? { k: 'plain', color: [0, 0, 0], rough: .5, spec: d.spec } : D.mats[d.mat], geo = new THREE.BufferGeometry(); geo.setAttribute('position', pos); geo.setAttribute('normal', nor); geo.setAttribute('tint', tint);
        if (t.uv !== undefined) geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(buf, t.uv, t.n * 2), 2)); if (t.uv2 !== undefined) geo.setAttribute('uv2', new THREE.BufferAttribute(new Uint16Array(buf, t.uv2, t.n * 2), 2, true));
        geo.setIndex(new THREE.BufferAttribute(d.wide ? new Uint32Array(buf, d.i, d.count) : new Uint16Array(buf, d.i, d.count), 1)); geo.boundingSphere = new THREE.Sphere(V3(.5, .5, .5), .8661); geo.boundingBox = new THREE.Box3(V3(), V3(1, 1, 1));
        const def = {}, u = { ...this.U, uTurn: t.turn, uTexel: { value: t.texel }, uColor: { value: V3(...q.color) }, uRough: { value: q.rough }, uMetal: { value: q.metal ? 1 : 0 }, uSpec: { value: q.spec ?? .5 }, uOpacity: { value: 1 }, uGlow: { value: V3() }, uTile: { value: new THREE.Vector4(...(q.tile || [1, 1]), q.centred ? .5 : 0, q.centred ? .5 : 0) }, uMap: { value: null }, uRoughMap: { value: null } }; let more = { side: d.sheet || ['wall', 'ceiling', 'floor', 'outside'].includes(t.what) ? THREE.FrontSide : THREE.DoubleSide };
        if (t.atlas) def.ATLAS = 1; if (d.mat < 0) def.TINTED = 1; if (q.map) { def.MAPPED = def.TEXTURED = 1; this.maps.push([u.uMap, q.map, true, q.centred]); } if (q.rmap) { def.ROUGHMAP = def.TEXTURED = 1; this.maps.push([u.uRoughMap, q.rmap, false]); }
        if (q.k === 'glass') { def.GLASS = 1; more = { side: THREE.DoubleSide, transparent: true, depthWrite: false }; u.uRough.value = .03; }
        if (q.k === 'sheer') { u.uOpacity.value = q.opacity; more = { side: d.sheet ? THREE.FrontSide : THREE.DoubleSide, transparent: true }; }
        if (q.k === 'emitter' || q.k === 'screen') { def.GLOWING = 1; this.glow.push({ thing: t, u: u.uGlow, screen: q.k === 'screen', dim: q.dim ?? 1, mapped: !!q.map, mat: q }); }
        const mesh = new THREE.Mesh(geo, this.raw(ROOM_FS, u, def, more)); mesh.castShadow = !more.transparent && t.role !== 'lamp'; mesh.matrixAutoUpdate = false; mesh.matrix.makeScale(ext.x, ext.y, ext.z).setPosition(at); if (more.transparent) mesh.renderOrder = q.k === 'glass' ? 3 : 2; g.add(mesh);
        if (q.k === 'mirror') this.mirror(mesh, t, buf, d, u);
      }
      this.scene.add(g); if (t.role === 'lamp') (this.bodies[t.body] = t); else this.things.set(t.id, t);
    }
    // the painted views behind the windows
    this.views = D.views.map(v => {
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(v.quad.flatMap(p => [...p, 1])), 4)); g.setIndex([0, 1, 2, 0, 2, 3]); for (const [k, n] of [['normal', 3], ['tint', 4], ['uv', 2], ['uv2', 2]]) g.setAttribute(k, new THREE.BufferAttribute(new Float32Array(4 * n), n)); g.boundingSphere = new THREE.Sphere(V3(...v.quad[0]), 6);
      const u = { ...this.U, uTurn: { value: 0 }, uPicture: { value: null }, uGlow: { value: V3() }, uRight: { value: V3(...v.right) }, uIn: { value: V3(...v.in) } }, m = new THREE.Mesh(g, this.raw(ROOM_FS, u, { OUTSIDE: 1, ATLAS: 1 }, { side: THREE.DoubleSide })); m.renderOrder = -1; this.scene.add(m); return { ...v, u, m };
    });
    // a soft shadow under the person, who is not in the baked light
    const c = document.createElement('canvas'); c.width = c.height = 128; const x = c.getContext('2d'), gr = x.createRadialGradient(64, 64, 4, 64, 64, 62); gr.addColorStop(0, 'rgba(0,0,0,.62)'); gr.addColorStop(.45, 'rgba(0,0,0,.34)'); gr.addColorStop(1, 'rgba(0,0,0,0)'); x.fillStyle = gr; x.fillRect(0, 0, 128, 128); this.blob = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 })); this.blob.renderOrder = 1; this.scene.add(this.blob);
    this.spots = Array.from({ length: small ? 5 : 8 }, () => { const l = new THREE.SpotLight(0xffffff, 0, 0, .5, .15, 2); l.castShadow = true; l.shadow.mapSize.set(small ? 512 : 1024, small ? 512 : 1024); l.shadow.bias = -.0012; l.shadow.normalBias = .012; l.shadow.radius = 5; l.shadow.camera.near = .05; l.shadow.autoUpdate = false; this.scene.add(l, l.target); return l; });
  }

  buildPerson(t, buf) {
    const P = new Uint16Array(buf, t.p, t.n * 4), N = new Int8Array(buf, t.nor, t.n * 4), p = new Float32Array(t.n * 3), n = new Float32Array(t.n * 3); for (let i = 0; i < t.n; i++) for (let k = 0; k < 3; k++) { p[3 * i + k] = t.at[k] + P[4 * i + k] / 65535 * t.ext[k]; n[3 * i + k] = N[4 * i + k] / 127; }
    const g = new THREE.Group(), pa = new THREE.BufferAttribute(p, 3), na = new THREE.BufferAttribute(n, 3), T = new Uint8Array(buf, t.tint, t.n * 4), C = new Float32Array(t.n * 3); for (let i = 0; i < t.n; i++) for (let k = 0; k < 3; k++) C[3 * i + k] = (T[4 * i + k] / 255) ** 2; const ca = new THREE.BufferAttribute(C, 3);
    for (const d of t.draw) {
      const q = d.mat < 0 ? null : this.D.mats[d.mat], geo = new THREE.BufferGeometry(); geo.setAttribute('position', pa); geo.setAttribute('normal', na); geo.setAttribute('color', ca); geo.setIndex(new THREE.BufferAttribute(d.wide ? new Uint32Array(buf, d.i, d.count) : new Uint16Array(buf, d.i, d.count), 1));
      const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: q ? Math.max(.35, q.rough) : .7, metalness: 0, envMapIntensity: 1 })); m.castShadow = m.receiveShadow = true; g.add(m);
    }
    g.visible = false; g.userData = t; return g;
  }

  mirror(mesh, t, buf, d, u) {
    // the plane of the glass: the largest flat part of it
    const I = mesh.geometry.index.array, P = new Uint16Array(buf, t.p, t.n * 4), at = (i) => V3(...[0, 1, 2].map(k => t.at[k] + P[4 * i + k] / 65535 * t.ext[k])), sums = [];
    for (let i = 0; i < I.length; i += 3) { const [a, b, c] = [at(I[i]), at(I[i + 1]), at(I[i + 2])], n = b.clone().sub(a).cross(c.clone().sub(a)), A = n.length() / 2; if (A < 1e-7) continue; n.normalize(); let s = sums.find(s => s.n.dot(n) > .99); if (!s) sums.push(s = { n, A: 0, mid: V3(), box: new THREE.Box3() }); s.A += A; s.mid.addScaledVector(a.clone().add(b).add(c), A / 3); [a, b, c].forEach(p => s.box.expandByPoint(p)); }
    sums.sort((a, b) => b.A - a.A); if (!sums.length || sums[0].A < .03) return; let s = sums[0]; const o = this.U.uBoxLo; if (sums[1] && sums[1].A > .9 * s.A) { const c = V3(...this.D.room.polygon.reduce((q, p) => [q[0] + p[0], 0, q[2] + p[1]], [0, 0, 0]).map(v => v / this.D.room.polygon.length)); s = [s, sums[1]].sort((a, b) => c.clone().sub(b.mid.clone().divideScalar(b.A)).dot(b.n) - c.clone().sub(a.mid.clone().divideScalar(a.A)).dot(a.n))[0]; }
    s.mid.divideScalar(s.A); const px = small ? 512 : 1024, rt = new THREE.WebGLRenderTarget(px, px, { ...this.half, samples: small ? 0 : 4 }), m = { mesh, thing: t, n: s.n, at: s.mid, box: s.box, rt, M: { value: new THREE.Matrix4() }, cam: new THREE.PerspectiveCamera() };
    mesh.material = this.raw(ROOM_FS, { ...u, uPicture: { value: rt.texture }, uMirror: m.M }, { MIRROR: 1, ATLAS: 1 }, { side: THREE.DoubleSide }); if (t.uv2 === undefined) mesh.geometry.setAttribute('uv2', new THREE.BufferAttribute(new Float32Array(t.n * 2), 2)); this.mirrors.push(m);
  }

  async textures() {
    const T = {}, aniso = this.r.capabilities.getMaxAnisotropy(), make = (im, srgb, clamp) => { const t = new THREE.Texture(im); t.flipY = false; t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.wrapS = t.wrapT = clamp ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping; t.anisotropy = Math.min(8, aniso); t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.needsUpdate = true; return t; };
    await Promise.all(this.maps.map(async ([u, f, srgb, clamp]) => { T[f] ??= bitmap(this.base + 'tex/' + f).then(im => make(im, srgb, clamp)); u.value = await T[f]; }));
    await Promise.all(this.views.map(async v => { [v.duskT, v.dayT] = await Promise.all([v.dusk, v.day].map(f => bitmap(this.base + 'tex/' + f).then(im => make(im, true, true)))); v.u.uPicture.value = v.duskT; }));
  }

  /* ---- light set-ups */
  cct(k) { const T = this.D.cct, a = Math.min(11750, Math.max(1000, Math.floor(k / 250) * 250)), f = (k - a) / 250; return T[a].map((v, i) => v + (T[a + 250][i] - v) * f); }

  /* The light of one state as two pictures (atlas, corners). The last few are kept, so that before / after is instant. */
  async lightOf(state) {
    if (this.kept.has(state)) { const L = this.kept.get(state); this.kept.delete(state); this.kept.set(state, L); return L; }
    const D = this.D, S = D.states[state], opt = { type: THREE.HalfFloatType, format: THREE.RGBAFormat, depthBuffer: false, colorSpace: THREE.NoColorSpace, generateMipmaps: false }, img = await Promise.all(S.layers.flatMap(l => [bitmap(`${this.base}light/${l.layer}.webp`), bitmap(`${this.base}light/${l.layer}_c.webp`)]));
    if (this.kept.has(state)) return this.kept.get(state);
    const L = { atlas: new THREE.WebGLRenderTarget(D.atlas, D.atlas, { ...opt, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter }), corner: new THREE.WebGLRenderTarget(D.corner_w, D.corner_h, { ...opt, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter }), mean: 1e-5 };
    for (const t of [L.atlas, L.corner]) { this.r.setRenderTarget(t); this.r.setClearColor(0, 1); this.r.clear(); }
    S.layers.forEach((l, i) => {
      const w = l.cct ? this.cct(l.cct).map(v => v * l.lm) : [l.lm, l.lm, l.lm], q = D.layers[l.layer]; L.mean += q.mean * (w[0] + w[1] + w[2]) / 3;
      [[L.atlas, q.top, true], [L.corner, q.top_c, false]].forEach(([t, top, soft], k) => { const tex = new THREE.Texture(img[2 * i + k]); tex.flipY = false; tex.generateMipmaps = false; tex.minFilter = tex.magFilter = THREE.NearestFilter; tex.needsUpdate = true; const u = this.layer.uniforms; u.uImg.value = tex; u.uWeight.value.set(...w).multiplyScalar(top); u.uSoft.value = soft; this.pass(this.layer, t); tex.dispose(); img[2 * i + k].close?.(); });
    });
    this.r.setRenderTarget(null); this.kept.set(state, L); const max = small ? 3 : 5; for (const [k, v] of this.kept) { if (this.kept.size <= max) break; if (k === state || v === this.A || v === this.B) continue; v.atlas.dispose(); v.corner.dispose(); this.kept.delete(k); }
    return L;
  }

  /* Show a state. `moves` null = as the state says; before / after keeps the furniture of the shot and changes only the lamps. */
  async setState(state, { fade = 260, moves = null } = {}) {
    const token = this.token = {}, L = await this.lightOf(state); if (token !== this.token) return false; this.finishFade(); const from = fade && this.B && this.B !== L ? this.B : null; this.show(state, L, moves);
    if (from && [...this.kept.values()].includes(from)) { this.A = from; this.U.uAtlasA.value = from.atlas.texture; this.U.uCornerA.value = from.corner.texture; this.fade = { t0: performance.now(), ms: fade }; this.U.uMix.value = 0; } return true;
  }

  show(state, L, moves) {
    const U = this.U, S = this.D.states[state]; this.A = this.B = L; U.uAtlasA.value = U.uAtlasB.value = L.atlas.texture; U.uCornerA.value = U.uCornerB.value = L.corner.texture; U.uMix.value = 1; this.fade = null; this.state = state;
    U.uMean.value = L.mean; const wb = S.wb && this.D.wb[S.wb]; wb ? this.film.uniforms.uWb.value.set(...wb) : this.film.uniforms.uWb.value.identity(); const M = moves ?? S.moves ?? {}; for (const t of this.things.values()) if (t.role === 'object') this.place(t, M[t.id]); this.moved = M;
    for (const t of Object.values(this.bodies)) t.group.visible = false; for (const l of S.lamps) { const t = this.bodies[l.body]; if (t) this.place(t, l.kind === 'fairy' ? null : l, !l.stowed); }
    this.setGlow(S); this.lamps = S.lamps.filter(l => l.on); this.envDirty = this.personDirty = this.dirty = true;
  }

  /* Do something (draw a small picture) as if another state and person were set, then put everything back before the next frame is drawn. */
  async elsewhere(state, person, eye, fn) {
    const L = await this.lightOf(state), keep = { state: this.state, person: this.person, moves: this.moved, gazeAt: this.gazeAt, on: this.personOn, open: this.open }; if (keep.state) await this.lightOf(keep.state); this.kept.has(state) || this.kept.set(state, L); const cur = this.B; this.finishFade();
    this.lid(false); this.show(state, L, null); this.personOn = true; this.setPerson(person, eye); const out = fn(); if (keep.state) { this.show(keep.state, cur, keep.moves); this.personOn = keep.on; this.setPerson(keep.person, keep.gazeAt); this.lid(keep.open); } return out;
  }
  moveThings(M) { this.moved = M; for (const t of this.things.values()) if (t.role === 'object') this.place(t, M[t.id]); this.envDirty = this.personDirty = this.dirty = true; }

  /* The phone itself on its tripod with what it sees, for the look from outside. null = hide it */
  setPhone(v) {
    if (!this.phone) { const g = this.phone = new THREE.Group(), y = this.yellow = new THREE.LineBasicMaterial({ color: 0xffd60a }), d = this.darkM = new THREE.MeshBasicMaterial({ color: 0x15171a }); this.body = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), d); this.eye = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial({ color: 0xffd60a })); this.rays = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(48), 3)), y); this.legs = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(18), 3)), new THREE.LineBasicMaterial({ color: 0x15171a })); [this.rays, this.legs].forEach(o => o.frustumCulled = false); g.add(this.body, this.eye, this.rays, this.legs); this.scene.add(g); }
    this.phone.visible = !!v; this.dirty = true; if (!v) return; const cp = Math.cos(v.pitch), f = V3(Math.sin(v.yaw) * cp, Math.sin(v.pitch), Math.cos(v.yaw) * cp), r = V3(-Math.cos(v.yaw), 0, Math.sin(v.yaw)), u = r.clone().cross(f), o = V3(...v.pos), B = new THREE.Matrix4().makeBasis(r, u, f.clone().negate()), wide = v.tu > v.tv;
    this.body.scale.set(wide ? .15 : .075, wide ? .075 : .15, .012); this.body.position.copy(o); this.body.quaternion.setFromRotationMatrix(B); this.eye.scale.set(.02, .02, .016); this.eye.position.copy(o); this.eye.quaternion.copy(this.body.quaternion);
    const L = 1.1, c = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => o.clone().addScaledVector(f, L).addScaledVector(r, x * v.tu * L).addScaledVector(u, y * v.tv * L)), P = []; c.forEach((p, i) => P.push(o, p, p, c[(i + 1) % 4])); this.rays.geometry.attributes.position.array.set(P.flatMap(p => [p.x, p.y, p.z])); this.rays.geometry.attributes.position.needsUpdate = true;
    this.legs.visible = !!v.tripod; const top = o.clone().add(V3(0, -.06, 0)), q = Math.min(.35, .24 * o.y); this.legs.geometry.attributes.position.array.set([0, 1, 2].flatMap(i => [top.x, top.y, top.z, o.x + q * Math.sin(i * 2.094 + v.yaw), .01, o.z + q * Math.cos(i * 2.094 + v.yaw)])); this.legs.geometry.attributes.position.needsUpdate = true;
  }

  finishFade() { if (this.fade) { this.fade = null; this.A = this.B; this.U.uMix.value = 1; } }

  setGlow(S, lampsToo = true) {
    for (const g of this.glow) {
      if (g.screen) { const n = (S.screens[g.thing.id] || 0) * NIT; g.u.value.setScalar(n * (g.mapped ? 1 : .35)); continue; }
      const l = g.thing.role === 'lamp' && S.lamps.find(l => l.body === g.thing.body), n = l && l.on && lampsToo ? Math.max(l.lumens / (Math.PI * g.thing.glow), .3) * NIT * g.dim : 0; g.u.value.set(...(n ? this.cct(l.cct) : [0, 0, 0])).multiplyScalar(n);
    }
    for (const v of this.views) { const c = v.quad.reduce((a, p) => a.map((x, i) => x + p[i] / 4), [0, 0, 0]), l = S.lamps.find(l => l.kind === 'window' && l.on && Math.hypot(...l.pos.map((x, i) => x - c[i])) < .6), n = l ? l.lumens / Math.PI / v.area : 0, day = n > 3 * v.nits; v.u.uPicture.value = day ? v.dayT : v.duskT; v.u.uGlow.value.setScalar(2 * NIT * (day ? (lampsToo ? n : 0) : v.nits)); }
  }

  /* For the look from outside: take off the beams on the near side and the hall behind the door, they would hide the room. */
  lid(off) { off = !!off; if (!!this.open === off) return; this.open = off; this.near(); }
  near() {
    const v = this.view.pos, c = this.middle; for (const t of this.things.values()) {
      const lid = !!this.open && (t.what === 'outside' || t.role === 'object' && t.at[1] > .82 * this.D.room.height && (t.at[0] + t.ext[0] / 2 - c[0]) * (v[0] - c[0]) + (t.at[2] + t.ext[2] / 2 - c[2]) * (v[2] - c[2]) > 1.1 * Math.hypot(v[0] - c[0], v[2] - c[2])); if (lid !== !!t.lid) { t.lid = lid; this.place(t, this.moved?.[t.id]); this.dirty = true; }
    }
  }

  place(t, m, visible = true) {
    t.group.visible = visible && !(m && m.absent) && !t.lid; if (!t.pos) return; const a = m && m.pos ? (m.yaw_deg - t.yaw_deg) * RAD : 0; t.turn.value = a; const M = t.group.matrix;
    if (m && m.pos) M.makeTranslation(...m.pos).multiply(new THREE.Matrix4().makeRotationY(a)).multiply(new THREE.Matrix4().makeTranslation(-t.pos[0], -t.pos[1], -t.pos[2])); else M.identity(); t.group.matrixWorldNeedsUpdate = true;
  }

  /* ---- the person */
  personKey(p) { const pose = p.pose || 'standing', want = (k) => { const [q, s, h] = k.split('_'); return (q === pose ? 0 : 10) + Math.abs(+s - (pose === 'standing' ? 0 : p.seat_h ?? .47)) * 5 + Math.abs(+h - (p.height ?? 1.75)); }; return Object.keys(this.people).sort((a, b) => want(a) - want(b))[0]; }
  /* eye: where the phone stands. The head turns there, as in Blender: most people cannot turn it further than about 70 degrees, and nobody looks behind themselves. */
  gaze(eye) {
    this.gazeAt = eye; const h = this.me && this.me.userData.top, t = this.me && this.me.userData; if (!h) return; let yaw = 0, up = 0;
    if (eye && this.person.look !== 'away') { const d = this.me.worldToLocal(V3(...eye)).sub(V3(...t.eyes)); yaw = Math.atan2(d.x, d.z); up = Math.atan2(d.y, Math.hypot(d.x, d.z)); if (Math.abs(yaw) > 92 * RAD) yaw = up = 0; }
    const y = Math.max(-70 * RAD, Math.min(70 * RAD, yaw)), x = -Math.max(-30 * RAD, Math.min(26 * RAD, up * .85)); if (Math.abs(h.rotation.y - y) + Math.abs(h.rotation.x - x) > .01) { h.rotation.set(x, y, 0); this.personDirty = this.dirty = true; }
    h.updateMatrixWorld(true); const at = (q) => V3(...q).sub(V3(...t.neck)).applyMatrix4(h.matrixWorld); this.head = at(t.head); this.eyes = at(t.eyes);
  }
  setPerson(p, eye = this.gazeAt) {
    this.person = p; const k = p && this.personKey(p); for (const [n, g] of Object.entries(this.people)) g.visible = n === k && this.personOn; this.me = k ? this.people[k] : null; this.blob.visible = !!(this.me && this.personOn);
    if (this.me) { const t = this.me.userData, s = p.pose && p.pose !== 'standing', a = (p.yaw_deg || 0) * RAD; this.me.position.set(p.pos[0], p.pos[1] || 0, p.pos[2]); this.me.rotation.y = a; this.me.updateMatrixWorld(true); const f = s ? .32 : 0; this.blob.position.set(p.pos[0] + Math.sin(a) * f, .006, p.pos[2] + Math.cos(a) * f); this.blob.rotation.y = a; this.blob.scale.set(s ? .62 : .72, 1, s ? .72 : .62); this.head = V3(...t.head).applyMatrix4(this.me.matrixWorld); this.eyes = V3(...t.eyes).applyMatrix4(this.me.matrixWorld); this.headR = Math.hypot(...t.head_top.map((v, i) => v - t.head[i])); this.gaze(eye); }
    this.personDirty = this.dirty = true;
  }

  /* Where a lamp's light comes from, as a few points with their strength towards the person: [position, brightness]. The same lamps as in Blender. */
  sources(l, to) {
    const a = l.yaw_deg * RAD, b = l.tilt_deg * RAD, f = V3(Math.sin(a) * Math.cos(b), -Math.sin(b), Math.cos(a) * Math.cos(b)), side = V3(Math.cos(a), 0, -Math.sin(a)), up = f.clone().cross(side).normalize(), o = V3(...l.pos), I = l.lumens / Math.PI * NIT, [w, h] = l.size, D = this.D;
    const lambert = (p, n, s) => { const d = to.clone().sub(p).normalize(); return [p, s * Math.max(0, d.dot(n))]; };
    if (l.kind === 'ring') { const c = o.clone().add(V3(0, h, 0)), r = w * .38; return [90, 210, 330].map(q => lambert(c.clone().addScaledVector(side, r * Math.cos(q * RAD)).addScaledVector(up, r * Math.sin(q * RAD)).addScaledVector(f, .04), f, I / 3)); }
    if (l.kind === 'tube') { const k = l.to_wall, tilt = (g) => V3(Math.sin(a) * Math.cos(g), Math.sin(g), Math.cos(a) * Math.cos(g)); return [-.36, 0, .36].map(q => { const p = o.clone().addScaledVector(side, q * l.length).addScaledVector(tilt(0), .05), s = [[1 - 2 * k, 0], [k, 72 * RAD], [k, -72 * RAD]].reduce((v, [m, g]) => v + lambert(p, tilt(g), I * m / 3)[1], 0); return [p, s]; }); }
    if (l.kind === 'window' || l.kind === 'panel') return [[-.27, -.27], [.27, -.27], [-.27, .27], [.27, .27]].map(([x, y]) => lambert(o.clone().addScaledVector(side, x * w).addScaledVector(up, y * h).addScaledVector(f, .1), f, I / 4));
    if (l.kind === 'lamp') { const p = o.clone().add(V3(Math.sin(a), 0, Math.cos(a)).multiplyScalar(.32 * l.size[2])).add(V3(0, h - .04, 0)); return l.style === 'shade' ? [[p, I / 4]] : [lambert(p, V3(0, -1, 0), I)]; }
    if (l.kind === 'pendant') return [[o.clone().add(V3(0, -h + w / 2, 0)), I / 4]];
    const t = this.bodies[l.body], c = t ? V3((t.lo[0] + t.hi[0]) / 2, (t.lo[1] + t.hi[1]) / 2, (t.lo[2] + t.hi[2]) / 2) : o; return [[c, I / 4]];
  }

  lightPerson() {
    if (!this.me || !this.personOn) return; const mid = this.me.localToWorld(V3(0, (this.me.userData.hi[1] + this.me.userData.lo[1]) / 2 + .1, 0)), tall = this.me.userData.hi[1], S = this.D.states[this.state]; let L = this.lamps.flatMap(l => this.sources(l, mid).map(([p, s]) => ({ p, s, c: this.cct(l.cct), e: s / Math.max(.05, p.distanceToSquared(mid)) }))).filter(q => q.e > 1e-5).sort((a, b) => b.e - a.e);
    const over = L.slice(this.spots.length), all = L.reduce((a, q) => a + q.e, 0), kept = L.slice(0, this.spots.length).reduce((a, q) => a + q.e, 0), k = over.length ? all / kept : 1;
    this.spots.forEach((l, i) => { const q = L[i]; if (!q) { l.intensity = 0; return; } l.position.copy(q.p); l.target.position.copy(mid); l.target.updateMatrixWorld(); l.color.setRGB(...q.c); l.intensity = q.s * k; l.angle = Math.min(1.25, Math.atan((tall * .5 + .35) / Math.max(.2, q.p.distanceTo(mid)))); l.shadow.needsUpdate = true; });
    // everything else that reaches them: the room as seen from their chest
    const vis = [this.me.visible, this.blob.visible]; this.me.visible = this.blob.visible = false; this.setGlow(S, false); this.meC.position.copy(this.head).lerp(mid, .35); this.U.uShine.value = 0; const m = this.mirrors.map(q => q.mesh.visible); this.mirrors.forEach(q => q.mesh.visible = false); this.r.shadowMap.needsUpdate = true; this.look(this.meC); this.mirrors.forEach((q, i) => q.mesh.visible = m[i]); this.U.uShine.value = 1; this.setGlow(S); [this.me.visible, this.blob.visible] = vis;
    this.meEnv?.dispose(); this.meEnv = this.pmrem.fromCubemap(this.meT.texture); this.scene.environment = this.meEnv.texture; this.r.shadowMap.needsUpdate = true;
  }

  /* ---- camera and picture */
  tans(lens, aspect) { const P = this.D.phone || {}, mm = (P.lenses || { '0.5x': 14, '1x': 26, '2x': 52 })[lens] ?? +lens, a = ASPECT[aspect] ?? 16 / 9, t = LONG43 / (P.video_crop ?? 1.1) / 2 / mm; return a >= 1 ? [t, t / a] : [t * a, t]; }
  setView(v) { Object.assign(this.view, v); this.dirty = true; if (this.open) this.near(); }
  resize(w, h, dpr) { this.W = w; this.H = h; this.dpr = dpr; this.r.setPixelRatio(dpr); this.r.setSize(w, h, false); this.dirty = true; }

  aimCam(c, v, frame, W, H) {
    const cp = Math.cos(v.pitch); c.position.set(...v.pos); c.up.set(0, 1, 0); c.lookAt(v.pos[0] + Math.sin(v.yaw) * cp, v.pos[1] + Math.sin(v.pitch), v.pos[2] + Math.cos(v.yaw) * cp); c.updateMatrixWorld(true);
    const n = v.near ?? .03, k = v.tv / (frame.h / 2) * n, cx = frame.x + frame.w / 2, cy = frame.y + frame.h / 2; c.projectionMatrix.makePerspective(-cx * k, (W - cx) * k, cy * k, -(H - cy) * k, n, 40); c.projectionMatrixInverse.copy(c.projectionMatrix).invert();
  }

  drawMirrors(cam) {
    const fr = new THREE.Frustum().setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse)), eye = V3().setFromMatrixPosition(cam.matrixWorld);
    for (const m of this.mirrors) {
      const G = m.thing.group; if (!G.visible) continue; const n = m.n.clone().applyAxisAngle(V3(0, 1, 0), m.thing.turn.value), p = m.at.clone().applyMatrix4(G.matrix), box = m.box.clone().applyMatrix4(G.matrix); if (eye.clone().sub(p).dot(n) <= .01 || !fr.intersectsBox(box)) continue;
      const refl = (q) => q.clone().sub(p).reflect(n).add(p), d = V3(0, 0, -1).transformDirection(cam.matrixWorld), v = m.cam; v.position.copy(refl(eye)); v.up.set(0, 1, 0).transformDirection(cam.matrixWorld).reflect(n); v.lookAt(refl(eye.clone().add(d))); v.updateMatrixWorld(true); v.projectionMatrix.copy(cam.projectionMatrix); v.projectionMatrixInverse.copy(cam.projectionMatrixInverse);
      m.M.value.set(.5, 0, 0, .5, 0, .5, 0, .5, 0, 0, .5, .5, 0, 0, 0, 1).multiply(v.projectionMatrix).multiply(v.matrixWorldInverse);
      m.mesh.visible = false; this.U.uClip.value.set(n.x, n.y, n.z, -n.dot(p) - .003); this.clear(m.rt); this.r.render(this.scene, v); this.U.uClip.value.set(0, 0, 0, 1); m.mesh.visible = true;
    }
  }

  /* the room seen in all directions from one place. Without clearing, the nearest thing ever drawn there would stay for good */
  look(cube) { this.r.setClearColor(0, 1); this.r.autoClear = true; cube.update(this.r, this.scene); this.r.autoClear = false; }

  clear(t, c = 0x000000) { this.r.setRenderTarget(t); this.r.setClearColor(c, 1); this.r.clear(); }

  prepareLight() {
    if (this.fade && !this.envDirty && !this.personDirty) return; const m = this.U.uMix.value; if (this.fade) this.U.uMix.value = 1;      // light on the person and shine jump to the new set-up while the walls fade
    if (this.envDirty) { const v = this.me && this.me.visible; if (v) this.me.visible = false; const b = this.blob.visible; this.blob.visible = false; this.mirrors.forEach(q => q.mesh.visible = false); this.U.uShine.value = 0; this.U.uEnv.value = this.meT.texture; this.look(this.envC); this.U.uEnv.value = this.envT.texture; this.U.uShine.value = 1; this.mirrors.forEach(q => q.mesh.visible = true); if (v) this.me.visible = true; this.blob.visible = b; this.envDirty = false; }
    if (this.personDirty) { this.lightPerson(); this.personDirty = false; } this.U.uMix.value = m;
  }

  /* Draw now if anything changed. -> true when another frame is needed (a light change is still fading). */
  draw(force = false) {
    if (this.fade) { const t = (performance.now() - this.fade.t0) / this.fade.ms; if (t >= 1) this.finishFade(); else this.U.uMix.value = t * t * (3 - 2 * t); this.dirty = true; }
    if (!this.dirty && !force || !this.state || !this.W) return !!this.fade; this.dirty = false; this.r.info.reset(); this.prepareLight(); const w = Math.round(this.W * this.dpr), h = Math.round(this.H * this.dpr); if (this.main.width !== w || this.main.height !== h) this.main.setSize(w, h);
    if (this.phone?.visible) { const g = 2 ** -this.exposure; this.yellow.color.setRGB(1.1 * g, .7 * g, .01 * g); this.eye.material.color.copy(this.yellow.color); this.darkM.color.setScalar(.02 * g); this.legs.material.color.setScalar(.03 * g); }
    this.aimCam(this.cam, this.view, this.frame, this.W, this.H); this.drawMirrors(this.cam); this.clear(this.main, 0x050505); this.r.render(this.scene, this.cam); this.film.uniforms.uImg.value = this.main.texture; this.film.uniforms.uGain.value = 2 ** this.exposure; this.r.setRenderTarget(null); this.pass(this.film, null); return !!this.fade;
  }

  /* What a phone would set: half the weight on the face, half on the whole picture, highlights held. The same rule as roomtwin/blend/rendering.meter. -> exposure in stops */
  meter(view = this.view) {
    this.prepareLight(); const a = view.tu / view.tv, W = a >= 1 ? 96 : Math.round(96 * a), H = a >= 1 ? Math.round(96 / a) : 96, c = this.mc ??= new THREE.PerspectiveCamera(); if (this.meterT.width !== W || this.meterT.height !== H) this.meterT.setSize(W, H); this.aimCam(c, view, { x: 0, y: 0, w: W, h: H }, W, H); const mix = this.U.uMix.value; this.U.uMix.value = 1; this.clear(this.meterT); this.r.render(this.scene, c); this.U.uMix.value = mix;
    const px = this.mpx?.length === W * H * 4 ? this.mpx : (this.mpx = new Uint16Array(W * H * 4)); this.r.readRenderTargetPixels(this.meterT, 0, 0, W, H, px); this.r.setRenderTarget(null); const Y = new Float32Array(W * H), F = THREE.DataUtils.fromHalfFloat; let s = 0; for (let i = 0; i < Y.length; i++) { Y[i] = .2126 * F(px[4 * i]) + .7152 * F(px[4 * i + 1]) + .0722 * F(px[4 * i + 2]); s += Math.log(Math.max(Math.min(Y[i], 50), 1e-4)); }
    const auto = (m, t) => Math.log2(t / Math.max(m, 1e-9)); let e = auto(Math.exp(s / Y.length), .27);
    if (this.me && this.me.visible) { const p = this.head.clone().project(c), q = this.head.clone().add(V3(0, this.headR, 0)).project(c), R = Math.max(1, Math.abs(q.y - p.y) / 2 * H * .8), x = (p.x + 1) / 2 * W, y = (p.y + 1) / 2 * H; if (p.z < 1 && x > 0 && x < W && y > 0 && y < H) { const v = []; for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) if ((i - x) ** 2 + (j - y) ** 2 <= R * R) v.push(Y[j * W + i]); if (v.length) { v.sort((a, b) => a - b); e = .5 * e + .5 * auto(v[v.length >> 1], .26); } } }
    Y.sort(); for (const [q, top] of [[.98, 4], [.9, 1.2]]) { const v = Y[Math.floor(q * Y.length)]; if (v > 0) e = Math.min(e, auto(v, top)); } return Math.max(-6, Math.min(9, e));
  }

  /* A finished picture of a view, without touching what is on screen. -> canvas */
  picture(view, w, h, exposure) {
    const keep = [this.view, this.frame, this.exposure, this.W, this.H, this.dpr]; const c = document.createElement('canvas'); c.width = w; c.height = h; const e = exposure ?? this.meter(view), rt = this.picT ??= new THREE.WebGLRenderTarget(4, 4, { ...this.half, samples: 4 }), out = this.picO ??= new THREE.WebGLRenderTarget(4, 4, { depthBuffer: false }); rt.setSize(w, h); out.setSize(w, h);
    this.prepareLight(); this.aimCam(this.cam, view, { x: 0, y: 0, w, h }, w, h); this.drawMirrors(this.cam); this.clear(rt); this.r.render(this.scene, this.cam); this.film.uniforms.uImg.value = rt.texture; this.film.uniforms.uGain.value = 2 ** e; this.pass(this.film, out); const px = new Uint8Array(w * h * 4); this.r.readRenderTargetPixels(out, 0, 0, w, h, px); this.r.setRenderTarget(null); const im = new ImageData(w, h); for (let y = 0; y < h; y++) im.data.set(px.subarray((h - 1 - y) * w * 4, (h - y) * w * 4), y * w * 4); c.getContext('2d').putImageData(im, 0, 0);
    [this.view, this.frame, this.exposure, this.W, this.H, this.dpr] = keep; this.dirty = true; return c;
  }
}
