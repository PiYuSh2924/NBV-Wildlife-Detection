// Loads recorded runs (website) or streams live ones (experiments/live_viewer.py).
export const PLANNERS = {
  proposed_nbv: { name: 'Belief-driven', note: 'Goes where a photo should teach it the most about where animals are.' },
  geometry_nbv: { name: 'Coverage', note: 'Goes where it can see the most new ground.' },
  visibility_nbv: { name: 'Visibility', note: 'Goes where it has had the poorest view so far.' },
  grid: { name: 'Fixed grid', note: 'Photographs 30 evenly spaced spots, straight down.' },
  lawnmower: { name: 'Lawnmower', note: 'Flies back and forth in strips, straight down. The usual survey.' },
  random: { name: 'Random', note: 'Picks any safe view.' },
  proposed_nbv_suppress: { name: 'Belief, ignoring found', note: 'Belief-driven, but skips spots where it already found something.' },
};
const COLUMNS = 6, PHOTO = [240, 180], CELLS = 80;

const get = async (url) => {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Could not load ${url} (${r.status})`);
  return r;
};
const bytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
const image = (src) => new Promise((ok, fail) => {
  const im = new Image(); im.onload = () => ok(im); im.onerror = () => fail(new Error(`Could not load ${src}`)); im.src = src;
});

/** One flight. `steps` grows while a live run streams in; `onGrow` is told each time. */
export class Run {
  constructor(method, expected) { this.method = method; this.expected = expected; this.steps = []; this.done = false; this.onGrow = () => {}; }
  photoStyle(i) {
    if (this.steps[i]?.photo) return { backgroundImage: `url(${this.steps[i].photo})`, backgroundSize: '100% 100%', backgroundPosition: '0 0' };
    const rows = Math.ceil(this.steps.length / COLUMNS), row = Math.floor(i / COLUMNS), col = i % COLUMNS;
    return { backgroundImage: `url(${this.sheet})`, backgroundSize: `${COLUMNS * 100}% ${rows * 100}%`, backgroundPosition: `${col * 20}% ${rows > 1 ? (row / (rows - 1)) * 100 : 0}%` };
  }
  belief(i) {
    const s = this.steps[i];
    if (!s) return null;
    if (s.beliefBytes) return s.beliefBytes;
    if (s.belief) return (s.beliefBytes = bytes(s.belief));
    if (!this.beliefs) return null;
    const px = this.beliefs.getImageData((i % COLUMNS) * CELLS, Math.floor(i / COLUMNS) * CELLS, CELLS, CELLS).data;
    return (s.beliefBytes = Uint8Array.from({ length: CELLS * CELLS }, (_, k) => px[k * 4]));
  }
  voxels(i) { const s = this.steps[i]; return (s.voxelBytes ??= bytes(s.voxels ?? '')); }
}

export const loadIndex = async () => (await get('data/index.json')).json();
export const isLive = async () => {
  if (!['localhost', '127.0.0.1'].includes(location.hostname)) return false;
  return fetch('api/ping').then((r) => r.ok && r.json()).then((j) => !!j?.live).catch(() => false);
};

export class Recorded {
  constructor(index) { this.index = index; }
  has(scenario, seed) { return this.index.worlds.some((w) => w.scenario === scenario && w.seed === seed); }
  async world(scenario, seed) { return (await get(`data/${scenario}-${seed}/world.json`)).json(); }
  async run(world, method) {
    const base = `data/${world.scenario}-${world.seed}/${method}`, run = new Run(method, world.observations);
    const [steps, belief] = await Promise.all([get(`${base}.json`).then((r) => r.json()), image(`${base}-belief.webp`), image(`${base}-photos.webp`)]);
    const c = document.createElement('canvas'); c.width = belief.width; c.height = belief.height;
    run.beliefs = c.getContext('2d', { willReadFrequently: true }); run.beliefs.drawImage(belief, 0, 0);
    run.steps = steps; run.sheet = `${base}-photos.webp`; run.done = true;
    return run;
  }
}

export class Live {
  async world(scenario, seed) { return (await get(`api/world?scenario=${scenario}&seed=${seed}`)).json(); }
  async run(world, method) {
    const run = new Run(method, world.observations);
    const source = new EventSource(`api/run?scenario=${world.scenario}&seed=${world.seed}&method=${method}`);
    run.stop = () => source.close();
    await new Promise((ok, fail) => {
      source.addEventListener('step', (e) => { run.steps.push(JSON.parse(e.data)); run.onGrow(); ok(); });
      source.addEventListener('end', () => { run.done = true; source.close(); run.onGrow(); });
      source.onerror = () => { source.close(); run.done = true; run.onGrow(); fail(new Error('The simulation stopped. Is live_viewer.py still running?')); };
    });
    return run;
  }
}
export { PHOTO, CELLS };
