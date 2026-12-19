import { isLive, Live, loadIndex, PLANNERS, Recorded, Run } from './data.js';
import { RUN_COLORS, Stage, T } from './scene.js';

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const svg = (tag, attrs, text) => {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  return e;
};
const name = (method) => (method === 'you' ? 'You' : PLANNERS[method].name);
const SCENARIOS = {
  baseline: 'Calm day', dense_forest: 'Dense forest', herds: 'Herds', walking: 'Walking animals',
  weak_detector: 'Weak detector', noisy_sensors: 'Noisy sensors', short_battery: 'Short battery', everything: 'Everything at once',
};
const STILL = matchMedia('(prefers-reduced-motion: reduce)').matches;

const state = { runs: [], t: 0, playing: false, world: null, manual: null, live: false };
let index, source, stage, chartCursor, loading = 0, onScreen = true;

// ---- loading
const say = (text) => { $('status').textContent = text; };
async function loadWorld() {
  const ticket = ++loading, scenario = $('scenario').value, seed = Number(state.live ? $('seed').value : $('forest').value);
  say('Loading the forest…'); pause(); stopStreams();
  try {
    const world = await source.world(scenario, seed);
    if (ticket !== loading) return;
    state.world = world; state.runs = []; stage.setWorld(world);
    await loadRuns();
  } catch (e) { if (ticket === loading) say(e.message); }
}
async function loadRuns() {
  const ticket = ++loading, { world } = state, methods = [$('planner-a').value, $('planner-b').value].filter(Boolean);
  pause(); stopStreams(); say(state.live ? 'The drone is taking its first photos…' : 'Loading the flight…');
  try {
    const runs = await Promise.all(methods.map((m) => source.run(world, m)));
    if (ticket !== loading) { runs.forEach((r) => r.stop?.()); return; }
    runs.forEach((r) => { r.onGrow = () => { if (state.runs.includes(r)) { drawStrips(); drawChart(); } }; });
    state.runs = runs; state.t = 0; say('');
    stage.setRuns(runs); drawAll();
    if (!STILL) play();
  } catch (e) { if (ticket === loading) say(e.message); }
}
const stopStreams = () => state.runs.forEach((r) => { r.onGrow = () => {}; r.stop?.(); });

// ---- time: whole numbers are photos, fractions are the flight between them
const longest = () => Math.max(0, ...state.runs.map((r) => r.steps.length - 1));
const finished = () => state.t >= longest() && state.runs.every((r) => r.done);
const setPlaying = (on) => { state.playing = on; $('play').textContent = $('play').ariaLabel = on ? 'Pause' : 'Play'; };
function play() { if (finished()) state.t = 0; setPlaying(true); }
function pause() { setPlaying(false); }
function seek(t) { state.t = Math.max(0, Math.min(longest(), t)); drawMoment(); }
let before = performance.now(), drawn = -1;
function frame(now) {
  const dt = Math.min(0.1, (now - before) / 1000); before = now;
  if (state.playing) {
    state.t = Math.min(longest(), state.t + dt * Number($('speed').value));
    if (finished()) pause();
  }
  if (Math.floor(state.t) !== drawn) drawMoment();
  if (state.world && onScreen) stage.render(state.t);
  requestAnimationFrame(frame);
}

// ---- panels
function drawAll() { drawScores(); drawStrips(); drawChart(); drawMoment(); }
function drawScores() {
  $('scores').classList.toggle('two', state.runs.length > 1);
  $('scores').replaceChildren(...state.runs.map((run) => {
    const photo = el('div', { className: 'photo' }), found = el('strong'), far = el('span');
    const e = el('div', { className: 'score' }, el('div', { className: 'shot' }, photo,
      el('p', {}, el('strong', { textContent: name(run.method) })), el('p', {}, found, far)));
    e.update = (t) => {
      const i = Math.min(t, run.steps.length - 1), s = run.steps[i];
      Object.assign(photo.style, run.photoStyle(i));
      photo.replaceChildren(...s.boxes.map(([x0, y0, x1, y1]) => {
        const b = el('b');
        Object.assign(b.style, { left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%` });
        return b;
      }));
      found.textContent = `${s.tp} of ${state.world.animals.length} found`;
      far.textContent = `${Math.round(s.distance)} m`;
    };
    return e;
  }));
}
function drawStrips() {
  const n = state.world.observations;
  $('strips').replaceChildren(...state.runs.map((run) => {
    const frames = el('div', { className: 'frames' });
    frames.style.setProperty('--n', n);
    for (let i = 0; i < n; i++) {
      const s = run.steps[i], b = el('button', { type: 'button', disabled: !s });
      b.ariaLabel = s ? `${name(run.method)}, photo ${i + 1}, ${s.tp} found` : `Photo ${i + 1}, not taken`;
      if (s) {
        Object.assign(b.style, run.photoStyle(i));
        b.onclick = () => { pause(); seek(i); };
        const gained = s.tp - (run.steps[i - 1]?.tp ?? 0);
        if (gained > 0) b.append(el('i', { textContent: `+${gained}` }));
      }
      frames.append(b);
    }
    return el('div', { className: 'strip' }, el('span', { textContent: name(run.method) }), frames);
  }));
  drawn = -1;
}
function drawChart() {
  const W = 260, H = 150, L = 22, R = 96, B = 22, n = state.world.observations, total = state.world.animals.length;
  const x = (i) => L + (i / (n - 1)) * (W - L - R), y = (v) => 6 + (1 - v / total) * (H - B - 6);
  const path = (list) => list.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('');
  const s = svg('svg', { viewBox: `0 0 ${W} ${H + 4}`, role: 'img',
    'aria-label': state.runs.map((r) => `${name(r.method)}: ${r.steps.at(-1)?.tp ?? 0} of ${total} found`).join(', ') });
  for (const v of [0, total / 2, total]) {
    s.append(svg('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: '#c9d1c4' }), svg('text', { x: L - 5, y: y(v) + 4, 'text-anchor': 'end' }, v));
  }
  s.append(svg('text', { x: L, y: H }, 'Photo 1'), svg('text', { x: W - R, y: H, 'text-anchor': 'end' }, n));
  const shown = new Set(state.runs.map((r) => r.method)), others = Object.entries(state.world.found ?? {}).filter(([m]) => !shown.has(m));
  for (const [, list] of others) s.append(svg('path', { d: path(list), fill: 'none', stroke: '#b4beb1', 'stroke-width': 1.3 }));
  const labels = state.runs.map((r, k) => {
    const list = r.steps.map((q) => q.tp), end = list.at(-1) ?? 0;
    s.append(svg('path', { d: path(list), fill: 'none', stroke: RUN_COLORS[k], 'stroke-width': 2.6, 'stroke-linejoin': 'round' }));
    return { k, y: y(end), text: `${name(r.method)} ${end}` };
  }).sort((a, b) => a.y - b.y);
  if (labels.length > 1 && labels[1].y - labels[0].y < 14) {
    const mid = (labels[0].y + labels[1].y) / 2;
    labels[0].y = mid - 7; labels[1].y = mid + 7;
  }
  for (const l of labels) {
    const t = svg('text', { x: W - R + 6, y: l.y + 4, class: 'name' }, l.text);
    t.style.fill = RUN_COLORS[l.k]; s.append(t);
  }
  chartCursor = svg('line', { y1: 4, y2: H - B, stroke: '#1b2b25', 'stroke-dasharray': '2 3' });
  chartCursor.place = (i) => { chartCursor.setAttribute('x1', x(i)); chartCursor.setAttribute('x2', x(i)); };
  chartCursor.place(Math.floor(state.t)); s.append(chartCursor);
  $('chart').replaceChildren(s, ...(others.length ? [el('p', { className: 'legend', textContent: 'Grey: other planners in this forest' })] : []));
}
function drawMoment() {
  if (!state.runs[0]?.steps.length) return;
  const i = (drawn = Math.floor(state.t));
  [...$('scores').children].forEach((e) => e.update(i));
  $('clock').value = `Photo ${Math.min(i, longest()) + 1} of ${state.world.observations}`;
  document.querySelectorAll('.frames').forEach((f, k) => {
    const at = Math.min(i, state.runs[k].steps.length - 1);
    [...f.children].forEach((b, j) => { b.classList.toggle('past', j <= at); b.classList.toggle('now', j === at); });
  });
  chartCursor?.place(i);
}

// ---- try it yourself
const AIMS = [['Down', 0, -90], ['N', 90, -55], ['E', 0, -55], ['S', 270, -55], ['W', 180, -55]];
const segment = (box, items, pick) => box.replaceChildren(...items.map(([label, value], i) => {
  const b = el('button', { type: 'button', textContent: label, ariaPressed: String(i === 0) });
  b.onclick = () => { [...box.children].forEach((c) => { c.ariaPressed = String(c === b); }); pick(value); };
  return b;
}));
const manualStatus = (text) => { $('manual-status').textContent = text; };
const photosLeft = () => state.world.observations - state.runs[0].steps.length;
function startManual() {
  pause(); stopStreams(); loading++; say('');
  const { world } = state, rivals = [...new Set([$('planner-a').value, $('planner-b').value].filter(Boolean))];
  state.manual = { height: world.altitudes[0], aim: AIMS[0], spot: null, found: new Map(), rivals };
  const run = new Run('you', world.observations);
  run.done = true; state.runs = [run]; state.t = 0;
  $('setup').hidden = true; $('manual').hidden = false; $('sim').classList.add('picking');
  segment($('heights'), world.altitudes.map((h) => [`${h} m`, h]), (h) => { state.manual.height = h; preview(); });
  segment($('aims'), AIMS.map((a) => [a[0], a]), (a) => { state.manual.aim = a; preview(); });
  stage.setRuns([run]); stage.views[0].manual = true;
  stage.show.animals = false; document.querySelector('[data-layer=animals]').checked = false;
  setMode('orbit');
  addPhoto({ at: new T.Vector3(...world.start), yaw: 0, pitch: -Math.PI / 2 });
  manualStatus('That was the starting photo. Click where to go next.');
}
function manualPose() {
  const { spot, height, aim } = state.manual;
  return spot && { at: new T.Vector3(spot.x, spot.y, height), yaw: (aim[1] * Math.PI) / 180, pitch: (aim[2] * Math.PI) / 180 };
}
function preview() {
  const pose = manualPose();
  if (!pose || !photosLeft()) return;
  const ok = stage.clearOfTrees(pose.at);
  $('shoot').disabled = !ok;
  manualStatus(ok ? `${Math.round(pose.at.distanceTo(new T.Vector3(...state.runs[0].steps.at(-1).at)))} m away.` : 'Too close to a tree. Fly higher or pick another spot.');
  stage.views[0].ghost(ok ? pose : null);
}
function addPhoto(pose) {
  const { manual, runs: [run] } = state, shot = stage.photograph(pose), last = run.steps.at(-1);
  shot.ids.forEach((id) => manual.found.set(id, state.world.animals.find((a) => a.id === id)));
  run.steps.push({
    at: pose.at.toArray(), yaw: pose.yaw, pitch: pose.pitch, boxes: shot.boxes, photo: shot.photo,
    found: [...manual.found.keys()], tracks: [...manual.found.values()].map((a) => a.at), tp: manual.found.size,
    distance: (last?.distance ?? 0) + (last ? pose.at.distanceTo(new T.Vector3(...last.at)) : 0),
  });
  manual.spot = null; $('shoot').disabled = true; stage.views[0].ghost(null);
  state.t = STILL ? run.steps.length - 1 : Math.max(0, run.steps.length - 2);
  drawAll(); stage.refresh(); setPlaying(!STILL);
}
function shoot() {
  const pose = manualPose();
  if (!pose) return;
  const had = state.manual.found.size;
  addPhoto(pose);
  const now = state.manual.found.size, gained = now - had, n = state.runs[0].steps.length, left = photosLeft();
  const rivals = state.manual.rivals.filter((m) => state.world.found?.[m])
    .map((m) => { const f = state.world.found[m]; return `${name(m)} had ${f[Math.min(n, f.length) - 1]}`; }).join(', ');
  manualStatus([
    gained ? `${gained} new ${gained === 1 ? 'animal' : 'animals'}.` : 'Nothing new.',
    left ? `${left} ${left === 1 ? 'photo' : 'photos'} left.` : `Finished: you found ${now} of ${state.world.animals.length}.`,
    rivals && `After ${n} photos, ${rivals}.`,
  ].filter(Boolean).join(' '));
}
function endManual() {
  state.manual = null; $('setup').hidden = false; $('manual').hidden = true; $('sim').classList.remove('picking');
  loadRuns();
}

// ---- results table
function drawResults() {
  const methods = ['random', 'lawnmower', 'grid', 'proposed_nbv', 'proposed_nbv_suppress', 'visibility_nbv', 'geometry_nbv'];
  const rows = Object.entries(index.results).map(([s, r]) => {
    const best = Math.max(...methods.map((m) => r[m]?.recall ?? 0));
    return el('tr', {}, el('th', { scope: 'row' }, SCENARIOS[s], el('small', { textContent: index.scenarios[s] })), ...methods.map((m) => {
      const v = r[m]?.recall;
      if (v === undefined) return el('td', { textContent: 'not run' });
      const td = el('td', { textContent: `${Math.round(v * 100)}%`, className: Math.abs(v - best) < 1e-9 ? 'best' : '' });
      td.style.background = `color-mix(in oklab, #24503f ${Math.round(v * 58)}%, #edf1e6)`;
      return td;
    }));
  });
  $('results').replaceChildren(
    el('thead', {}, el('tr', {}, el('th', { scope: 'col', textContent: 'Conditions' }), ...methods.map((m) => el('th', { scope: 'col', textContent: name(m) })))),
    el('tbody', {}, ...rows));
}

// ---- wiring
function setMode(mode) {
  document.querySelectorAll('#modes button').forEach((b) => { b.ariaPressed = String(b.dataset.mode === mode); });
  stage.setMode(mode);
}
function forestOptions() {
  const keep = $('forest').value;
  $('forest').replaceChildren(...index.worlds.filter((w) => w.scenario === $('scenario').value)
    .map((w) => el('option', { value: w.seed, textContent: `No. ${w.seed}`, selected: String(w.seed) === keep })));
}
const describe = () => { $('note').textContent = PLANNERS[$('planner-a').value].note; };
function wire() {
  $('planner-a').onchange = () => { describe(); loadRuns(); };
  $('planner-b').onchange = loadRuns;
  $('scenario').onchange = () => { forestOptions(); loadWorld(); };
  $('forest').onchange = loadWorld;
  $('seed').onchange = () => { if ($('seed').reportValidity()) loadWorld(); };
  $('setup').onsubmit = (e) => e.preventDefault();
  $('play').onclick = () => (state.playing ? pause() : play());
  $('prev').onclick = () => { pause(); seek(Math.ceil(state.t) - 1); };
  $('next').onclick = () => { pause(); seek(Math.floor(state.t) + 1); };
  $('modes').onclick = (e) => { if (e.target.dataset.mode) setMode(e.target.dataset.mode); };
  $('trees').onchange = () => { stage.show.trees = $('trees').value; stage.applyTrees(); };
  document.querySelectorAll('[data-layer]').forEach((c) => { c.onchange = () => { stage.show[c.dataset.layer] = c.checked; stage.refresh(); }; });
  $('try').onclick = startManual; $('quit').onclick = endManual; $('shoot').onclick = shoot;
  let down;
  $('view').addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; $('layers').open = false; });
  $('view').addEventListener('pointerup', (e) => {
    if (!state.manual || !down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5 || !photosLeft()) return;
    if (stage.camera.mode === 'eye') { manualStatus('Switch to Overview to pick a spot.'); return; }
    const p = stage.groundAt(e.clientX, e.clientY), { width, depth } = state.world;
    if (!p || Math.abs(p.x) > width / 2 || Math.abs(p.y) > depth / 2) { manualStatus('That is outside the forest.'); return; }
    state.manual.spot = p; preview();
  });
  addEventListener('keydown', (e) => {
    if (!onScreen || e.target.closest?.('input, select, button, summary')) return;
    if (e.key === ' ') { e.preventDefault(); $('play').click(); }
    if (e.key === 'ArrowRight') $('next').click();
    if (e.key === 'ArrowLeft') $('prev').click();
  });
  new IntersectionObserver(([e]) => { onScreen = e.isIntersecting; }).observe($('view'));
  new ResizeObserver(([e]) => $('sim').style.setProperty('--reel', `${e.target.offsetHeight}px`)).observe(document.querySelector('.reel'));
}
async function start() {
  try { stage = new Stage($('view')); } catch { say('This page needs WebGL 2, which this browser or device does not offer.'); return; }
  window.viewer = { stage, state, seek, pause };
  [index, state.live] = await Promise.all([loadIndex(), isLive()]);
  source = state.live ? new Live() : new Recorded();
  const planners = Object.keys(PLANNERS);
  const option = (m, selected) => el('option', { value: m, textContent: name(m), selected });
  $('planner-a').replaceChildren(...planners.map((m) => option(m, false)));
  $('planner-b').replaceChildren(el('option', { value: '', textContent: 'Nothing' }), ...planners.map((m) => option(m, m === 'lawnmower')));
  $('scenario').replaceChildren(...Object.keys(index.scenarios).map((s) => el('option', { value: s, textContent: SCENARIOS[s] })));
  $('forest').hidden = state.live; $('seed').hidden = !state.live;
  forestOptions(); describe(); drawResults(); wire(); pause();
  await loadWorld();
  requestAnimationFrame(frame);
}
start().catch((e) => say(e.message));
