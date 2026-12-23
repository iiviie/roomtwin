/* The page around the room: shots, camera, floor plan, live score. The room itself is drawn by gl.js; scores come from serve.py. */
import { Room, small } from './gl.js';

const $ = (id) => document.getElementById(id), RAD = Math.PI / 180, clamp = (v, a, b) => Math.min(b, Math.max(a, v)), lerp = (a, b, t) => a + (b - a) * t, esc = (s) => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const el = (tag, at = {}, html = '') => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in at) e.setAttribute(k, at[k]); if (html) e.textContent = html; return e; };
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches, narrow = matchMedia('(max-width: 860px)'), store = { get: (k, d) => { try { return JSON.parse(localStorage.getItem('roomtwin:' + k)) ?? d; } catch { return d; } }, set: (k, v) => { try { localStorage.setItem('roomtwin:' + k, JSON.stringify(v)); } catch { } } };
const GROUPS = { talk: 'Talking to the camera', desk: 'At the desk', wide: 'You in the room', detail: 'Details, nobody in them', view: 'Views of the room', own: 'Your own' }, KIND = { CU: 'Close-up', MCU: 'Chest up', MS: 'Waist up', WS: 'Whole body', BROLL: 'A thing, nobody in it' }, LENS = { '0.5x': '0.5x lens', '1x': '1x lens', '2x': '2x lens' };
const R = new Room($('view')), S = { sel: -1, free: false, lens: '1x', aspect: '16:9', thirds: false, idea: false, me: true, before: false, out: false, cam: null, person: null, moves: null, state: null, orbit: { az: .7, el: .75, d: 1 } };
let D, shots = [], score = null, exposure = 0, fly = null, name;

/* ---- small helpers ---------------------------------------------------------------------------------------------------------------- */
const dirOf = (a, b) => { const d = b.map((v, i) => v - a[i]); return { yaw: Math.atan2(d[0], d[2]), pitch: Math.atan2(d[1], Math.hypot(d[0], d[2])) }; }, turn = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const camOf = (s) => ({ pos: [...s.pos], ...(s.look_at ? dirOf(s.pos, s.look_at) : { yaw: s.yaw_deg * RAD, pitch: s.pitch_deg * RAD }) });
const rate = (v) => v >= 80 ? 'good' : v >= 50 ? 'fair' : 'poor', round = (v) => Math.round(v);
function say(t, ms = 3200) { const n = $('note'); n.textContent = t; n.classList.add('on'); clearTimeout(say.t); say.t = setTimeout(hush, ms); }
function hush() { $('note').classList.remove('on'); }
/* where a point lands in the picture, 0..1 from the top left; null when it is behind the phone */
function project(p, c = S.cam) { const [tu, tv] = R.tans(S.lens, S.aspect), d = p.map((v, i) => v - c.pos[i]), cy = Math.cos(c.yaw), sy = Math.sin(c.yaw), cp = Math.cos(c.pitch), sp = Math.sin(c.pitch), z = d[0] * sy * cp + d[1] * sp + d[2] * cy * cp; return z < .05 ? null : [.5 + .5 * (-cy * d[0] + sy * d[2]) / z / tu, .5 - .5 * (-sy * sp * d[0] + cp * d[1] - cy * sp * d[2]) / z / tv]; }
function room(x, z, m = .06) { let hit = false, near = 9; const W = D.room.walls; for (const { a, b } of W) { if ((a[1] > z) !== (b[1] > z) && x < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0]) hit = !hit; const L = Math.hypot(b[0] - a[0], b[1] - a[1]), t = clamp(((x - a[0]) * (b[0] - a[0]) + (z - a[1]) * (b[1] - a[1])) / L / L, 0, 1); near = Math.min(near, Math.hypot(x - a[0] - t * (b[0] - a[0]), z - a[1] - t * (b[1] - a[1]))); } return hit && near >= m; }
const seated = (p) => p && p.pose && p.pose !== 'standing', chair = () => D.objects.find(o => o.seat);
const eyes = () => R.eyes ? [R.eyes.x, R.eyes.y, R.eyes.z] : null, person = () => S.me ? S.person : null;

/* ---- layout: where the frame sits on the stage -------------------------------------------------------------------------------------- */
function layout() {
  const a = S.aspect === '9:16' ? 9 / 16 : 16 / 9, st = $('stage');
  if (narrow.matches) { const w = innerWidth, h = a > 1 ? Math.round(Math.min(w * 9 / 16 + 44, innerHeight * .5)) : Math.round(innerHeight * .5); document.documentElement.style.setProperty('--stage', h + 'px'); } const W = st.clientWidth, H = st.clientHeight, pad = narrow.matches ? 12 : 22; if (!W || !H) return;
  const plan = narrow.matches ? null : $('plan').getBoundingClientRect(), fit = (x, y, w, h) => { const fw = Math.min(w, h * a), fh = fw / a; return { x: x + (w - fw) / 2, y: y + (h - fh) / 2, w: fw, h: fh }; }; let f = fit(pad, pad, W - 2 * pad, H - 2 * pad);
  if (plan) { const g = a > 1 ? fit(pad, pad, W - 2 * pad, H - 2 * pad - plan.height - 4) : fit(pad + plan.width + 8, pad, W - 2 * pad - plan.width - 8, H - 2 * pad); if (g.w > f.w * .82) f = g; }
  S.rect = f; R.resize(W, H, Math.min(devicePixelRatio || 1, small ? 2 : 1.75)); if (!fly) R.frame = S.out ? { x: 0, y: 0, w: W, h: H } : f; place(f);
}
function place(f) { const s = $('frame').style; s.left = f.x + 'px'; s.top = f.y + 'px'; s.width = f.w + 'px'; s.height = f.h + 'px'; const [l, t, r, b] = [f.x, f.y, f.x + f.w, f.y + f.h].map(v => v.toFixed(1) + 'px'); $('shade').style.clipPath = `polygon(evenodd, 0 0, 100% 0, 100% 100%, 0 100%, 0 0, ${l} ${t}, ${r} ${t}, ${r} ${b}, ${l} ${b}, ${l} ${t})`; }

/* ---- camera moves ------------------------------------------------------------------------------------------------------------------- */
function outsideView() { const o = S.orbit, m = R.middle, k = Math.max(...[0, 1].map(i => { const v = D.room.polygon.map(p => p[i]); return Math.max(...v) - Math.min(...v); })) * 1.55 * o.d / Math.min(1, R.W / R.H), pos = [m[0] + Math.sin(o.az) * Math.cos(o.el) * k, .8 + Math.sin(o.el) * k, m[2] + Math.cos(o.az) * Math.cos(o.el) * k]; const t = Math.tan(24 * RAD); return { pos, ...dirOf(pos, [m[0], .8, m[2]]), tu: t * R.W / R.H, tv: t, near: .1 }; }
function viewNow() { if (S.out) return outsideView(); const [tu, tv] = R.tans(S.lens, S.aspect); return { ...S.cam, tu, tv, near: .03 }; }
function go(ms = 650) {
  const to = viewNow(), rect = S.out ? { x: 0, y: 0, w: R.W, h: R.H } : S.rect; if (calm || ms <= 0 || !R.view.set) { R.setView({ ...to, set: 1 }); R.frame = { ...rect }; place(S.rect); fly = null; settle(); return; }
  fly = { t0: performance.now(), ms, a: { ...R.view, pos: [...R.view.pos] }, b: to, f: { ...R.frame }, g: rect, e: exposure };
}
function step(now) {
  if (!fly) return; const t = clamp((now - fly.t0) / fly.ms, 0, 1), k = t * t * t * (t * (6 * t - 15) + 10), { a, b, f, g } = fly;
  R.setView({ pos: a.pos.map((v, i) => lerp(v, b.pos[i], k)), yaw: a.yaw + turn(b.yaw - a.yaw) * k, pitch: lerp(a.pitch, b.pitch, k), tu: a.tu * (b.tu / a.tu) ** k, tv: a.tv * (b.tv / a.tv) ** k, near: b.near }); R.frame = { x: lerp(f.x, g.x, k), y: lerp(f.y, g.y, k), w: lerp(f.w, g.w, k), h: lerp(f.h, g.h, k) }; place(S.out ? S.rect : R.frame); if (t >= 1) { fly = null; settle(); }
}
/* the phone's own exposure: the planned number for a planned shot, else measured like a phone does */
function wanted() { const s = shots[S.sel]; if (!S.free && !S.out && !S.before && s && s.exposure !== undefined) return s.exposure; return R.meter(S.out ? outsideView() : viewNow()); }
function settle() { S.meter = true; marks(); }

/* ---- shots -------------------------------------------------------------------------------------------------------------------------- */
async function pick(i, ms) {
  const s = shots[i]; if (!s) return; hush(); S.sel = i; S.free = false; S.out = false; S.before = false; score = null; S.lens = s.lens || '1x'; S.aspect = s.aspect === '9:16' ? '9:16' : '16:9'; S.cam = camOf(s); S.person = s.subject ? { ...s.subject } : null; S.state = s.state; S.moves = null; R.setPerson(person()); if (!narrow.matches || ms !== 0) history.replaceState(null, '', '#' + (i + 1)); buttons(); info(); plan(); marks();
  document.querySelectorAll('.shot').forEach((b, k) => { const on = +b.dataset.i === i; b.setAttribute('aria-current', on); if (on && ms !== 0) b.scrollIntoView({ block: 'nearest', inline: 'center', behavior: calm ? 'auto' : 'smooth' }); });
  layout(); if (await R.setState(s.state)) { R.setPerson(person()); setPhone(); go(ms); }
}
/* the view is now the user's own: same place, but live */
function own() { if (S.free) return; hush(); S.free = true; S.before = false; S.moves = { ...(D.states[S.state].moves || {}) }; document.querySelectorAll('.shot').forEach(b => b.setAttribute('aria-current', 'false')); buttons(); info(); marks(); }
function changed() { own(); if (!S.out && !fly) R.setView(viewNow()); setPhone(); planLive(); marks(); S.meter = true; ask(); }
function setPhone() { R.lid(S.out); const s = shots[S.sel], [tu, tv] = R.tans(S.lens, S.aspect); R.setPhone(S.out ? { ...S.cam, tu, tv, tripod: S.free || !s?.phone || s.phone.support === 'tripod' } : null); }

function list() {
  const own_ = store.get(name + ':own', []); shots = [...D.shots, ...own_.filter(s => D.states[s.state])]; const by = {}; shots.forEach((s, i) => { s.group ||= i >= D.shots.length ? 'own' : s.hero ? 'detail' : { MS: s.subject && seated(s.subject) ? 'desk' : 'talk', WS: 'wide', CU: 'talk', MCU: 'talk', BROLL: 'detail' }[s.shot] || (s.subject ? 'talk' : 'view'); (by[s.group] ||= []).push(i); });
  $('shots').innerHTML = shots.length ? Object.keys(GROUPS).filter(g => by[g]).map(g => `<h2>${GROUPS[g]}</h2>` + by[g].map(i => { const s = shots[i], q = s.scores || {}; return `<button class="shot" data-i="${i}" aria-current="false"><span class="pic"></span><b>${esc(s.name)}</b><small>${q.frame !== undefined ? `<span>Frame <b class="${rate(q.frame)}">${round(q.frame)}</b></span>` : ''}${q.light !== undefined && q.light !== null ? `<span>Light <b class="${rate(q.light)}">${round(q.light)}</b></span>` : ''}</small></button>`; }).join('')).join('') : '<p class="soft">No shots planned yet.</p>';
  $('shots').onclick = (e) => { const b = e.target.closest('.shot'); if (b) pick(+b.dataset.i); };
}
/* small pictures, made here one by one after the room is on screen */
async function pictures() {
  for (const [i, s] of shots.entries()) {
    const at = document.querySelector(`.shot[data-i="${i}"] .pic`); if (!at || at.firstChild) continue; await new Promise(r => (window.requestIdleCallback || setTimeout)(r, { timeout: 400 })); while (fly || drag.size) await new Promise(r => setTimeout(r, 80));
    const [tu, tv] = R.tans(s.lens || '1x', s.aspect || '16:9'), tall = s.aspect === '9:16', c = await R.elsewhere(s.state, s.subject || null, () => R.picture({ ...camOf(s), tu, tv, near: .03 }, tall ? 135 : 320, tall ? 240 : 180, s.exposure)); if (c) at.append(c);
  }
}

/* ---- what is drawn over the picture ------------------------------------------------------------------------------------------------- */
function ideaOf(s) {
  if (s?.idea?.guides?.length) return s.idea; const e = person() && eyes(), p = e && project(e); if (!p) return s?.idea || null; const near = (v, L) => L.reduce((a, b) => Math.abs(b - v) < Math.abs(a - v) ? b : a), x = near(p[0], [1 / 3, .5, 2 / 3]), y = near(p[1], [1 / 3, .5]), ok = Math.abs(p[0] - x) < .07 && Math.abs(p[1] - y) < .08; if (!ok) return { name: 'No clear order', why: 'Your eyes are on none of the lines that make a frame look settled.', guides: [{ kind: 'point', xy: [p], label: 'your eyes' }] };
  const side = x < .4 ? 'left' : x > .6 ? 'right' : ''; return { name: side ? 'One third' : 'In the middle', why: side ? `You are a third from the ${side}, your eyes a third from the top. The empty two thirds show the room.` : 'You are in the middle, your eyes a third from the top. Calm and direct.', guides: [{ kind: 'line', xy: [[x, 0], [x, 1]] }, { kind: 'line', xy: [[0, y], [1, y]], label: 'eye line' }, { kind: 'point', xy: [p] }], ...(s?.idea || {}) };
}
function marks() {
  const m = $('marks'), L = $('labels'); m.innerHTML = ''; L.innerHTML = ''; m.setAttribute('viewBox', '0 0 1 1'); if (S.out) return; const line = (a, b, c) => m.append(el('line', { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: c }));
  if (S.thirds) for (const t of [1 / 3, 2 / 3]) { line([t, 0], [t, 1], 'third'); line([0, t], [1, t], 'third'); }
  if (S.idea) { const q = ideaOf(S.free ? null : shots[S.sel]); for (const g of q?.guides || []) { const P = g.xy; if (g.kind === 'line') P.slice(1).forEach((p, i) => line(P[i], p, 'guide')); if (g.kind === 'rect') { const [a, b] = [P[0], P[P.length > 2 ? 2 : 1]]; m.append(el('rect', { x: Math.min(a[0], b[0]), y: Math.min(a[1], b[1]), width: Math.abs(a[0] - b[0]), height: Math.abs(a[1] - b[1]), class: 'guide' })); } if (g.kind === 'point') P.forEach(p => { const i = document.createElement('i'); i.style.left = p[0] * 100 + '%'; i.style.top = p[1] * 100 + '%'; L.append(i); }); if (g.label) { const s = document.createElement('span'), c = g.kind === 'line' ? [lerp(P[0][0], P.at(-1)[0], .14), lerp(P[0][1], P.at(-1)[1], .14)] : g.kind === 'rect' ? [(P[0][0] + P.at(-1)[0]) / 2, Math.min(...P.map(p => p[1]))] : [P[0][0], P[0][1] + .07]; s.textContent = g.label; s.style.left = clamp(c[0], .1, .9) * 100 + '%'; s.style.top = clamp(c[1], .04, .96) * 100 + '%'; L.append(s); } } }
}

/* ---- words on the right -------------------------------------------------------------------------------------------------------------- */
const meters = (f, l, none = 'no score') => `<div class="meters">${[['Frame', f], ['Light', l]].map(([n, v]) => v === undefined || v === null ? `<div class="meter none"><b>${n}</b><span>${none}</span><i style="--v:0"></i></div>` : `<div class="meter ${rate(v)}"><b>${round(v)}</b><span>${n}</span><i style="--v:${clamp(v, 0, 100)}"></i></div>`).join('')}</div>`;
const items = (L, c = '') => L.length ? `<ul class="${c}">${L.map(t => `<li>${esc(t[0].toUpperCase() + t.slice(1))}</li>`).join('')}</ul>` : '';
function where() { const c = S.cam, e = person() && eyes(), t = Math.round(c.pitch / RAD); return `Lens ${Math.round(c.pos[1] * 100)} cm above the floor${e ? `, ${Math.hypot(...c.pos.map((v, i) => v - e[i])).toFixed(1)} m from your eyes` : ''}, ${t ? `tilted ${Math.abs(t)}° ${t > 0 ? 'up' : 'down'}` : 'level'}.`; }
function stepsOf(s) { const L = s.steps || s.how; if (L?.length) return L; if (!s.subject) return []; const e = Math.hypot(...s.pos.map((v, i) => v - (eyes()?.[i] ?? v))); return [`Put the phone so that its lens is ${Math.round(s.pos[1] * 100)} cm above the floor, ${e.toFixed(1)} m from your eyes.`, `Use the ${LENS[s.lens || '1x']}, phone ${s.aspect === '9:16' ? 'upright' : 'sideways'}.`, `Lights: ${s.preset || 'as they are'}.`]; }
/* "Before" is the room as it is today: everything back in its place, only the chair is where the person sits, with what lies on it. */
function asItIs(s) { const by = Object.fromEntries(D.objects.map(o => [o.id, o])), rides = (i) => !!by[i] && (by[i].seat || rides(by[i].on)); return Object.fromEntries(Object.entries(D.states[s.state].moves || {}).filter(([i, m]) => !m.absent && rides(i))); }
function info() {
  const s = shots[S.sel], I = $('info'); if (S.free) return infoFree(); if (!s) { I.innerHTML = '<h2>Look around</h2><p class="soft">Drag in the picture to look, and walk with W A S D.</p>'; return; }
  const why = (s.why || []).filter(t => !/^but /i.test(t)), but = s.but || (s.why || []).find(t => /^but /i.test(t)) || '', key = `${name}:done:${s.name}`, done = new Set(store.get(key, [])), st = stepsOf(s), q = s.scores || {}, id = s.idea, lw = S.before ? S.was?.light?.why : s.light_why;
  I.innerHTML = `<h2>${esc(s.name)}</h2><p class="soft">${[KIND[s.shot], LENS[s.lens || '1x'], s.aspect === '9:16' ? 'phone upright' : 'phone sideways'].filter(Boolean).join(', ')}</p>${meters(S.before ? S.was?.frame.total : q.frame, S.before ? S.was?.light?.total : q.light, S.before && !S.was && s.subject ? 'one moment' : undefined)}
    ${id ? `<h3>The idea: ${esc(id.name)}</h3><p>${esc(id.why || '')}</p>` : ''}${st.length ? `<h3>Set it up</h3><ol class="steps">${st.map((t, i) => `<li><label><input type="checkbox" data-n="${i}" ${done.has(i) ? 'checked' : ''}><span>${esc(t)}</span></label></li>`).join('')}</ol><button class="more" id="again" ${done.size ? '' : 'hidden'}>Start the list again</button>` : ''}
    ${lw?.length ? `<h3>${S.before ? `The light now: ${esc(D.start)}` : 'The light'}</h3>${items(lw.slice(0, 3), 'plain')}` : ''}${why.length ? `<h3>Why it works</h3>${items(why)}` : ''}${but ? `<p class="but">${esc(but[0].toUpperCase() + but.slice(1))}${/[.!?]$/.test(but) ? '' : '.'}</p>` : ''}${s.fix?.length ? `<h3>What would help</h3>${items(s.fix, 'fix')}` : ''}${s.note ? `<p class="soft" style="margin-top:14px">${esc(s.note)}</p>` : ''}`;
  I.onchange = (e) => { if (e.target.dataset.n === undefined) return; const n = +e.target.dataset.n; e.target.checked ? done.add(n) : done.delete(n); store.set(key, [...done]); $('again').hidden = !done.size; }; I.onclick = (e) => { if (e.target.id === 'again') { store.set(key, []); info(); } };
}
function infoFree() {
  const I = $('info'), s = shots[S.sel], now = D.states[S.state].preset, P = Object.keys(D.presets).filter(p => p === now || D.states['preset:' + p]), pose = !S.me || !S.person ? 'none' : seated(S.person) ? 'sit' : 'stand';
  I.innerHTML = `<h2>Your own view</h2><p class="soft" id="where"></p><div id="live"></div><div class="row"><button class="btn main" id="better">Improve this frame</button><button class="btn" id="keep">Keep it</button>${s ? '<button class="btn" id="back">Back to the shot</button>' : ''}</div>
    <div class="row"><label>Light<select id="light">${P.map(p => `<option ${p === now ? 'selected' : ''}>${esc(p)}</option>`).join('')}</select></label><label>Person<select id="pose"><option value="stand" ${pose === 'stand' ? 'selected' : ''}>Standing</option><option value="sit" ${pose === 'sit' ? 'selected' : ''}>Sitting</option><option value="none" ${pose === 'none' ? 'selected' : ''}>Nobody</option></select></label></div>`;
  I.onchange = async (e) => { if (e.target.id === 'light') setLight(D.states[shots[S.sel]?.state]?.preset === e.target.value ? shots[S.sel].state : 'preset:' + e.target.value); if (e.target.id === 'pose') setPose(e.target.value); };
  I.onclick = (e) => { if (e.target.id === 'back') pick(S.sel); if (e.target.id === 'better') better(e.target); if (e.target.id === 'keep') keep(); }; live(); ask();
}
function live() {
  const L = $('live'), tag = (v, n) => v === undefined || v === null ? '' : `<span>${n} <b>${Math.round(v)}</b></span>`; $('badge').innerHTML = !S.free || !person() || score?.off ? '' : score ? tag(score.frame.total, 'Frame') + tag(score.light?.total, 'Light') : '<span>One moment</span>';      // on a phone the full list is further down
  if (!L) return; $('where').textContent = where(); if (score?.off) { L.innerHTML = '<p class="soft" style="margin-top:12px">Live scores need the small server: start the page with viewer/serve.py.</p>'; return; } if (!person()) { L.innerHTML = `${meters()}<p class="soft" style="margin-top:12px">The score is about a person in the picture. Turn the person on to get one.</p>`; return; } if (!score) { L.innerHTML = meters(null, null, 'one moment'); return; }
  const f = score.frame, l = score.light; L.innerHTML = meters(f.total, l?.total) + (f.rejected ? `<p class="but">${esc(f.rejected[0].toUpperCase() + f.rejected.slice(1))}.</p>` : '') + (f.fix.length > (f.rejected ? 1 : 0) || l?.fix.length ? `<h3>What would help</h3>${items([...f.fix.slice(f.rejected ? 1 : 0), ...(l?.fix || []).slice(0, 2)], 'fix')}` : '') + (f.why.length ? `<h3>What works</h3>${items(f.why.filter(t => !/^but /.test(t)))}` : '') + (l?.why.length ? `<h3>The light</h3>${items(l.why.slice(0, 3), 'plain')}` : '');
}
async function setLight(st) { S.state = st; const w = await R.setState(st, { moves: S.moves }); if (w) { R.setPerson(person()); S.meter = true; ask(); } }
function setPose(v) {
  S.me = v !== 'none'; if (v !== 'none') { const c = chair(), base = S.person || D.subject || { pos: [...R.middle.slice(0, 1), 0, R.middle[2]], yaw_deg: 0 }; S.person = { ...base, pose: v === 'sit' ? 'talking' : 'standing', height: base.height ?? 1.75, seat_h: base.seat_h ?? D.subject?.seat_h ?? .47 }; const was = seated(S.person); if (was && c) bringChair(); }
  R.personOn = S.me; R.setPerson(person()); buttons(); plan(); changed(); live();
}
function bringChair() { const c = chair(), p = S.person; if (!c || !seated(p) || (p.seat_h ?? .47) <= .36) return; S.moves = { ...S.moves, [c.id]: { pos: [p.pos[0], c.pos[1], p.pos[2]], yaw_deg: p.yaw_deg || 0 } }; for (const o of D.objects) if (o.on === c.id) S.moves[o.id] = { pos: [p.pos[0], o.pos[1], p.pos[2]], yaw_deg: (p.yaw_deg || 0) + (o.yaw_deg || 0) - (c.yaw_deg || 0) }; R.moveThings(S.moves); }
function keep() { const n = prompt('Name of this view', 'My view'); if (!n) return; const v = viewJson(), s = { ...v, name: n, state: S.state, scores: score && !score.off ? { frame: score.frame.total, light: score.light?.total ?? null } : undefined, why: score?.frame?.why || [], fix: score?.frame?.fix || [], group: 'own' }; store.set(name + ':own', [...store.get(name + ':own', []), s]); const old = [...document.querySelectorAll('.shot .pic')].map(p => p.firstChild); list(); document.querySelectorAll('.shot .pic').forEach((p, i) => old[i] && p.append(old[i])); pictures(); say('Kept on this device, at the end of the list'); }

/* ---- live score --------------------------------------------------------------------------------------------------------------------- */
function viewJson() { const c = S.cam; return { pos: c.pos.map(v => +v.toFixed(3)), yaw_deg: +(c.yaw / RAD).toFixed(2), pitch_deg: +(c.pitch / RAD).toFixed(2), lens: S.lens, aspect: S.aspect, subject: person(), preset: D.states[S.state].preset, moves: S.moves || {} }; }
const api = async (what, view, fast) => { const r = await fetch('/api/' + what, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ room: name, view, fast }) }); if (!r.ok) throw Object.assign(new Error((await r.json().catch(() => ({}))).error || r.status), { status: r.status }); return r.json(); };
/* One question at a time; when the view moved on meanwhile, ask again with the newest. Quick answers while things move, the exact one as soon as they rest. */
async function ask(exact) {
  clearTimeout(ask.t);   if (!S.free || !person()) { live(); return; } if (ask.busy) { ask.again = true; return; } ask.busy = true; const t = performance.now();
  try { const q = await api('score', viewJson(), !exact); if (q.later) q.light = score?.light || null; score = q; ask.ms = performance.now() - t; } catch (e) { score = e.status && e.status !== 404 && e.status !== 501 ? { frame: { total: 0, why: [], fix: [], rejected: e.message }, light: null } : { off: true }; }
  ask.busy = false; if (S.free) live(); if (ask.again) { ask.again = false; ask(); } else if (!exact && S.free) ask.t = setTimeout(ask, 250, true);
}
async function better(b) {
  b.disabled = true; b.textContent = 'Looking for a better one'; const before = score?.frame?.total;
  try { const q = await api('improve', viewJson()), v = q.view || q; Object.assign(S.cam, camOf(v)); if (v.lens) S.lens = v.lens; if (v.subject) S.person = v.subject; score = null; buttons(); R.setPerson(person()); layout(); go(); plan(); await ask(); say(q.after !== undefined ? (q.after > q.before + 1 ? `Frame ${round(q.before)} before, ${round(q.after)} now` : 'Nothing better within half a metre') : `Frame ${round(before ?? 0)} before, ${round(score?.frame?.total ?? 0)} now`); } catch (e) { say('That did not work: ' + e.message); }
  b.disabled = false; b.textContent = 'Improve this frame';
}

/* ---- floor plan ---------------------------------------------------------------------------------------------------------------------- */
function plan() {
  const m = $('map'), P = D.room.polygon, lo = [0, 1].map(i => Math.min(...P.map(p => p[i]))), hi = [0, 1].map(i => Math.max(...P.map(p => p[i]))), pad = .18, w = hi[0] - lo[0] + 2 * pad, h = hi[1] - lo[1] + 2 * pad, W = narrow.matches ? Math.min(innerWidth - 32, 420) : Math.min(230, 165 * w / h); m.setAttribute('viewBox', `${lo[0] - pad} ${lo[1] - pad} ${w} ${h}`); m.setAttribute('width', W); document.body.style.setProperty('--plan', `${Math.round(W) + 32}px`); m.setAttribute('height', W * h / w); m.innerHTML = '';
  m.append(el('path', { d: 'M' + P.map(p => p.join(' ')).join('L') + 'Z', class: 'floor' })); const M = S.free ? S.moves || {} : D.states[S.state]?.moves || {};
  for (const o of D.objects) { if (o.on || o.kind === 'rug' || o.kind === 'beam' || o.kind === 'fan' || o.pos[1] > 1.6 || Math.max(o.size[0], o.size[2]) < .16 || M[o.id]?.absent) continue; const q = M[o.id]?.pos ? M[o.id] : o, g = el('g', { transform: `translate(${q.pos[0]} ${q.pos[2]}) rotate(${-(q.yaw_deg || 0)})` }); g.append(el('rect', { x: -o.size[0] / 2, y: -o.size[2] / 2, width: o.size[0], height: o.size[2], rx: .03, class: 'thing' })); g.append(el('title', {}, o.name)); m.append(g); }
  for (const o of D.room.openings) { const { a, b } = D.room.walls[o.wall], L = Math.hypot(b[0] - a[0], b[1] - a[1]), at = (s) => [0, 1].map(i => a[i] + (b[i] - a[i]) * s / L), [p, q] = [at(o.s0), at(o.s1)]; m.append(el('line', { x1: p[0], y1: p[1], x2: q[0], y2: q[1], class: 'gap' })); }
  const g = el('g', { id: 'who' }); m.append(g); planLive();
}
function planLive() {
  const g = $('who'); if (!g || !S.cam) return; g.innerHTML = ''; const c = S.cam, [x, , z] = c.pos, [tu] = R.tans(S.lens, S.aspect), a = Math.atan(tu), L = 1.5, at = (t, r) => [x + Math.sin(t) * r, z + Math.cos(t) * r], k = narrow.matches ? .75 : 1.25, p = person();
  g.append(el('path', { d: `M${x} ${z}L${at(c.yaw + a, L / Math.cos(a)).join(' ')}L${at(c.yaw - a, L / Math.cos(a)).join(' ')}Z`, class: 'cone' }));
  if (p) { const r = p.yaw_deg * RAD, q = (t, d) => `${p.pos[0] + Math.sin(r + t) * d} ${p.pos[2] + Math.cos(r + t) * d}`; g.append(el('path', { d: `M${q(0, .24 * k)}L${q(1.1, .15 * k)}A${.15 * k} ${.15 * k} 0 1 0 ${q(-1.1, .15 * k)}Z`, class: 'me' })); const t = [p.pos[0] + Math.sin(r) * .42 * k, p.pos[2] + Math.cos(r) * .42 * k]; g.append(el('circle', { cx: t[0], cy: t[1], r: .055 * k, class: 'me' })); g.append(el('circle', { cx: t[0], cy: t[1], r: .17 * k, class: 'hit grab', 'data-do': 'turn' })); g.append(el('circle', { cx: p.pos[0], cy: p.pos[2], r: .25 * k, class: 'hit grab', 'data-do': 'me' })); }
  const t = at(c.yaw, .62 * k); g.append(el('line', { x1: x, y1: z, x2: t[0], y2: t[1], class: 'cone' })); g.append(el('circle', { cx: t[0], cy: t[1], r: .055 * k, class: 'phone' })); g.append(el('circle', { cx: x, cy: z, r: .11 * k, class: 'phone' })); g.append(el('circle', { cx: t[0], cy: t[1], r: .17 * k, class: 'hit grab', 'data-do': 'aim' })); g.append(el('circle', { cx: x, cy: z, r: .25 * k, class: 'hit grab', 'data-do': 'phone' }));
}
function planDrag() {
  const m = $('map'); let what = null, off = [0, 0], rel = null; const pt = (e) => { const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.getScreenCTM().inverse()); return [p.x, p.y]; };
  m.onpointerdown = (e) => { const d = e.target.dataset?.do; if (!d) return; e.preventDefault(); m.setPointerCapture(e.pointerId); what = d; const p = pt(e), c = S.cam, q = S.person; own(); off = d === 'phone' ? [c.pos[0] - p[0], c.pos[2] - p[1]] : d === 'me' ? [q.pos[0] - p[0], q.pos[2] - p[1]] : [0, 0]; const E = person() && eyes(); rel = E ? (() => { const v = dirOf(c.pos, E); return Math.abs(turn(c.yaw - v.yaw)) < 1 ? { yaw: turn(c.yaw - v.yaw), pitch: c.pitch - v.pitch } : null; })() : null; };
  m.onpointermove = (e) => {
    if (!what) return; const p = pt(e), c = S.cam, x = p[0] + off[0], z = p[1] + off[1];
    if (what === 'phone' && room(x, z)) { c.pos[0] = x; c.pos[2] = z; if (rel) { const v = dirOf(c.pos, eyes()); c.yaw = v.yaw + rel.yaw; c.pitch = clamp(v.pitch + rel.pitch, -1.2, 1.2); } }      // the phone keeps you at the same spot of the picture while it is moved
    if (what === 'aim') c.yaw = Math.atan2(p[0] - c.pos[0], p[1] - c.pos[2]);
    if (what === 'me' && room(x, z, .16)) S.person = { ...S.person, pos: [x, S.person.pos[1] || 0, z] }; if (what === 'turn') S.person = { ...S.person, yaw_deg: Math.atan2(p[0] - S.person.pos[0], p[1] - S.person.pos[2]) / RAD };
    if (what === 'me' || what === 'turn') { bringChair(); R.setPerson(person()); } changed();
  }; m.onpointerup = m.onpointercancel = () => { if (what) { const w = what; what = null; if (w !== 'aim' && w !== 'phone') plan(); } };
}

/* ---- hands on the picture ------------------------------------------------------------------------------------------------------------ */
const drag = new Map(), keys = new Set(), stick = [0, 0, 0];
function hands() {
  const v = $('view'), look = (dx, dy) => { if (S.out) { S.orbit.az -= dx * .006; S.orbit.el = clamp(S.orbit.el + dy * .006, .05, 1.5); R.setView(outsideView()); S.meter = true; return; } const k = 2 * R.tans(S.lens, S.aspect)[1] / S.rect.h; S.cam.yaw = turn(S.cam.yaw + dx * k); S.cam.pitch = clamp(S.cam.pitch + dy * k, -1.35, 1.35); changed(); };
  v.onpointerdown = (e) => { v.setPointerCapture(e.pointerId); drag.set(e.pointerId, [e.clientX, e.clientY]); if (fly) { fly = null; } v.focus({ preventScroll: true }); };
  v.onpointermove = (e) => {
    const p = drag.get(e.pointerId); if (!p || !S.cam) return; const q = [e.clientX, e.clientY]; if (drag.size === 1) { if (Math.hypot(q[0] - p[0], q[1] - p[1]) < (S.free || S.out ? 0 : 4)) return; look(q[0] - p[0], q[1] - p[1]); drag.set(e.pointerId, q); return; }
    const o = [...drag.entries()].find(([i]) => i !== e.pointerId)[1], d0 = Math.hypot(p[0] - o[0], p[1] - o[1]), d1 = Math.hypot(q[0] - o[0], q[1] - o[1]); drag.set(e.pointerId, q); if (S.out) { S.orbit.d = clamp(S.orbit.d * d0 / d1, .4, 2); R.setView(outsideView()); return; } move((q[0] - p[0]) * -.002, (q[1] - p[1]) * .002, (d1 - d0) * .006);
  }; v.onpointerup = v.onpointercancel = (e) => drag.delete(e.pointerId);
  v.addEventListener('wheel', (e) => { e.preventDefault(); const d = clamp(e.deltaY, -60, 60); if (S.out) { S.orbit.d = clamp(S.orbit.d * Math.exp(d * .003), .4, 2); R.setView(outsideView()); return; } if (S.cam) move(0, 0, -d * .004); }, { passive: false });
  addEventListener('keydown', (e) => { if (e.target.closest('input, select, textarea') || e.metaKey || e.ctrlKey || e.altKey) return; const k = e.key.toLowerCase(); if ('wasdqe'.includes(k) && k.length === 1) { keys.add(k); e.preventDefault(); } const n = { arrowright: 1, arrowdown: 1, arrowleft: -1, arrowup: -1 }[k]; if (n && shots.length) { e.preventDefault(); pick((S.sel + n + shots.length) % shots.length); } const t = { t: 'tThirds', i: 'tIdea', p: 'tMe', b: 'tBefore', o: 'tOut' }[k]; if (t && !e.repeat) $(t).click(); });
  addEventListener('keyup', (e) => keys.delete(e.key.toLowerCase())); addEventListener('blur', () => keys.clear());
  const st = $('stick'), kn = st.firstElementChild; st.onpointerdown = (e) => { st.setPointerCapture(e.pointerId); st.onpointermove(e); }; st.onpointermove = (e) => { if (!st.hasPointerCapture(e.pointerId)) return; const r = st.getBoundingClientRect(), x = clamp((e.clientX - r.x - r.width / 2) / 32, -1, 1), y = clamp((e.clientY - r.y - r.height / 2) / 32, -1, 1); stick[0] = x; stick[2] = -y; kn.style.transform = `translate(${x * 24}px, ${y * 24}px)`; }; st.onpointerup = st.onpointercancel = () => { stick[0] = stick[2] = 0; kn.style.transform = ''; };
  document.querySelectorAll('[data-up]').forEach(b => { b.onpointerdown = (e) => { b.setPointerCapture(e.pointerId); stick[1] = +b.dataset.up; }; b.onpointerup = b.onpointercancel = () => { stick[1] = 0; }; });
}
/* metres to the right, up, ahead */
function move(r, u, f) { const c = S.cam, s = Math.sin(c.yaw), k = Math.cos(c.yaw), x = c.pos[0] + f * s - r * k, z = c.pos[2] + f * k + r * s; if (S.out) return; if (room(x, z)) { c.pos[0] = x; c.pos[2] = z; } else if (room(x, c.pos[2])) c.pos[0] = x; else if (room(c.pos[0], z)) c.pos[2] = z; c.pos[1] = clamp(c.pos[1] + u, .08, D.room.height - .1); fly = null; changed(); }

/* ---- buttons ------------------------------------------------------------------------------------------------------------------------- */
function buttons() {
  document.querySelectorAll('[data-lens]').forEach(b => b.setAttribute('aria-pressed', b.dataset.lens === S.lens)); document.querySelectorAll('[data-aspect]').forEach(b => b.setAttribute('aria-pressed', b.dataset.aspect === S.aspect));
  const P = { tThirds: S.thirds, tIdea: S.idea, tMe: S.me && !!S.person, tBefore: S.before, tOut: S.out }; for (const k in P) $(k).setAttribute('aria-pressed', P[k]); const same = S.state && D.states[S.state].preset === D.start; $('tBefore').disabled = S.free || same || S.sel < 0; $('tBefore').title = same ? 'This shot uses the light as it already is' : `Show the same picture with the room and its light as it is now: ${D.start}`; $('tMe').disabled = !S.person && !S.free; document.body.classList.toggle('outside', S.out); document.body.classList.toggle('free', S.free); $('walk').hidden = !(small && S.free && !S.out);
}
function wire() {
  document.querySelectorAll('[data-lens]').forEach(b => b.onclick = () => { if (S.lens === b.dataset.lens) return; S.lens = b.dataset.lens; own(); buttons(); go(320); plan(); live(); ask(); }); document.querySelectorAll('[data-aspect]').forEach(b => b.onclick = () => { if (S.aspect === b.dataset.aspect) return; S.aspect = b.dataset.aspect; own(); buttons(); layout(); go(320); plan(); live(); ask(); });
  $('tThirds').onclick = () => { S.thirds = !S.thirds; store.set('thirds', S.thirds); buttons(); marks(); }; $('tIdea').onclick = () => { S.idea = !S.idea; hush(); buttons(); marks(); if (S.idea) { const q = ideaOf(S.free ? null : shots[S.sel]); if (q) say(`${q.name}: ${q.why}`, 5000); } };
  $('tMe').onclick = () => { if (S.free) return setPose(S.me && S.person ? 'none' : 'stand'); S.me = !S.me; R.personOn = S.me; R.setPerson(person()); buttons(); planLive(); marks(); S.meter = true; };
  $('tBefore').onclick = async () => { S.before = !S.before; buttons(); const s = shots[S.sel]; const M = S.before ? asItIs(s) : null; if (await R.setState(S.before ? 'preset:' + D.start : s.state, { moves: M })) { R.setPerson(person()); S.meter = true; say(S.before ? `Before: ${D.start}` : s.preset === s.name ? 'After: as planned' : `After: ${s.preset}`); } S.was = null; info(); if (S.before && s.subject) try { S.was = (await api('score', { ...s, yaw_deg: undefined, look_at: s.look_at, preset: D.start, moves: M })); if (S.before && shots[S.sel] === s) info(); } catch { } };
  $('tOut').onclick = () => { S.out = !S.out; buttons(); setPhone(); go(700); }; addEventListener('resize', () => { layout(); plan(); go(0); }); narrow.addEventListener('change', () => { plan(); layout(); });
}

/* ---- every frame --------------------------------------------------------------------------------------------------------------------- */
let last = 0, metered = 0;
function frame(now) {
  requestAnimationFrame(frame); const dt = Math.min(.05, (now - last) / 1000); last = now; if (!S.cam || !R.state) return; step(now);
  if ((keys.size || stick.some(Boolean)) && !S.out) { const k = 1.15 * dt, h = (a, b) => (keys.has(a) ? 1 : 0) - (keys.has(b) ? 1 : 0); move((h('d', 'a') + stick[0]) * k, (h('e', 'q') + stick[1]) * k * .6, (h('w', 's') + stick[2]) * k); }
  if (S.meter && now - metered > 110 || fly && now - metered > 160) { metered = now; S.meter = false; S.target = wanted(); if (S.first) { R.exposure = exposure = S.target; R.dirty = true; S.first = false; } }
  if (S.target !== undefined && Math.abs(S.target - exposure) > .004) { exposure += (S.target - exposure) * (1 - Math.exp(-dt * 9)); R.exposure = exposure; R.dirty = true; } R.draw();
}

async function main() {
  const q = new URLSearchParams(location.search); let L = []; try { L = (await (await fetch('/api/rooms')).json()).rooms; } catch { } name = q.get('room') || store.get('room', null); if (!name || L.length && !L.includes(name)) name = L[0] || name || 'demo'; if (L.length > 1) { const s = $('rooms'); s.hidden = false; s.innerHTML = L.map(r => `<option ${r === name ? 'selected' : ''}>${esc(r)}</option>`).join(''); s.onchange = () => { store.set('room', s.value); location.href = '?room=' + encodeURIComponent(s.value); }; }
  try { await R.load(`scenes/${encodeURIComponent(name)}/`, v => $('loadBar').value = v); } catch (e) { console.error(e); $('loadBar').hidden = true; $('loadText').textContent = L.length || q.get('room') ? `The room "${name}" could not be opened: ${e.message}` : 'No room is ready yet. Run viewer/prepare.py first.'; return; }
  D = R.D; S.thirds = store.get('thirds', false); $('roomName').textContent = { demo: 'Demo room' }[name] || (name[0].toUpperCase() + name.slice(1)).replace(/(\D)(\d)/, '$1 $2'); document.title = $('roomName').textContent + ' in Roomtwin'; list(); wire(); hands(); planDrag();
  if (!shots.length) { const m = R.middle; S.cam = { pos: [m[0], 1.4, m[2]], yaw: 0, pitch: 0 }; S.state = Object.keys(D.states).find(k => k === 'preset:' + D.start) || Object.keys(D.states)[0]; S.person = D.subject && !D.subject.hidden ? D.subject : null; await R.setState(S.state, { fade: 0 }); R.setPerson(person()); plan(); layout(); S.first = S.meter = true; go(0); own(); } else { S.first = true; S.state = shots[0].state; plan(); layout(); await pick(clamp((+location.hash.slice(1) || 1) - 1, 0, shots.length - 1), 0); }
  requestAnimationFrame(frame); $('loadBar').value = 1; setTimeout(() => $('loading').classList.add('gone'), 60); window.roomtwin = { R, S, shots: () => shots, ask, ready: true }; setTimeout(pictures, 500);
}
main();
