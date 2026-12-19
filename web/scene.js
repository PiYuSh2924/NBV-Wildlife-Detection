// The 3D view. Trees, shrubs and animals are rebuilt from the same numbers the simulation used.
import * as T from './vendor/three.js';
import { CELLS } from './data.js';

const FOG = new T.Color('#d3dcd2');
const rgb = (hex) => new T.Color(hex);
const UNSEEN = rgb('#5d6b4c'), CLEAR = rgb('#dfe3c6'), LIKELY = rgb('#ff9d00'), FLOOR = rgb('#6f7355');
export const ANIMAL = '#eb0ac7';
export const RUN_COLORS = ['#1f5fae', '#c2481a'];
const MAX_STEPS = 64, MAX_TRACKS = 64;

/** Joins shapes into one geometry. Each part is [geometry, matrix]. */
function join(parts) {
  const pos = [], nor = [];
  for (const [g, m] of parts) {
    const flat = (g.index ? g.toNonIndexed() : g.clone()).applyMatrix4(m);
    pos.push(...flat.attributes.position.array); nor.push(...flat.attributes.normal.array);
  }
  const out = new T.BufferGeometry();
  out.setAttribute('position', new T.BufferAttribute(new Float32Array(pos), 3));
  out.setAttribute('normal', new T.BufferAttribute(new Float32Array(nor), 3));
  return out;
}
const at = (x, y, z, sx = 1, sy = 1, sz = 1, rotate) => {
  const q = new T.Quaternion(); if (rotate) q.setFromAxisAngle(new T.Vector3(...rotate[0]), rotate[1]);
  return new T.Matrix4().compose(new T.Vector3(x, y, z), q, new T.Vector3(sx, sy, sz));
};
const ball = (w = 14, h = 10) => new T.SphereGeometry(1, w, h);
const upright = (g) => g.rotateX(Math.PI / 2); // three's cylinders stand along y, ours along z

function quadruped() { // unit length, width and height, centred like the simulation's model
  const leg = upright(new T.CylinderGeometry(0.055, 0.055, 0.48, 7));
  return join([
    [ball(), at(0, 0, 0.07, 0.43, 0.34, 0.27)],
    [ball(), at(0.39, 0, 0.27, 0.16, 0.17, 0.18)],
    [upright(new T.CylinderGeometry(0.085, 0.085, 0.3, 8)), at(0.3, 0, 0.14, 1, 1, 1, [[0, 1, 0], Math.PI / 5])],
    [ball(8, 6), at(-0.46, 0, 0.1, 0.1, 0.07, 0.07)],
    ...[-0.27, 0.25].flatMap((x) => [-0.21, 0.21].map((y) => [leg, at(x, y, -0.26)])),
  ]);
}
function quadcopter() {
  const rod = (r, h, n = 12) => upright(new T.CylinderGeometry(r, r, h, n));
  return join([
    [new T.BoxGeometry(0.72, 0.48, 0.16), at(0, 0, 0)], [new T.BoxGeometry(1.35, 0.08, 0.07), at(0, 0, 0, 1, 1, 1, [[0, 0, 1], 0.67])],
    [new T.BoxGeometry(1.35, 0.08, 0.07), at(0, 0, 0, 1, 1, 1, [[0, 0, 1], -0.67])],
    ...[-0.53, 0.53].flatMap((x) => [-0.42, 0.42].flatMap((y) => [[rod(0.09, 0.12), at(x, y, 0.04)], [rod(0.27, 0.02, 20), at(x, y, 0.12)]])),
    [ball(10, 8), at(0.25, 0, -0.13, 0.12, 0.12, 0.12)],
  ]);
}

/** Leaf-scale light and dark patches, so crowns do not look like plastic. */
function mottled(material, scale, strength) {
  material.onBeforeCompile = (s) => {
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vSpot;')
      .replace('#include <project_vertex>', '#include <project_vertex>\nvSpot = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>
      varying vec3 vSpot;
      float hash(vec3 p) { p = fract(p * 0.3183099 + .1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
      float noise(vec3 x) { vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
        return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
                   mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z); }`)
      .replace('#include <color_fragment>', `#include <color_fragment>
      diffuseColor.rgb *= ${(1 - strength / 2).toFixed(2)} + ${strength.toFixed(2)} * (0.6 * noise(vSpot * ${scale.toFixed(1)}) + 0.4 * noise(vSpot * ${(scale * 2.7).toFixed(1)}));`);
  };
  return material;
}

export function basis(yaw, pitch) {
  const f = new T.Vector3(Math.cos(pitch) * Math.cos(yaw), Math.cos(pitch) * Math.sin(yaw), Math.sin(pitch)).normalize();
  const right = new T.Vector3(Math.sin(yaw), -Math.cos(yaw), 0);
  return { f, right, up: new T.Vector3().crossVectors(right, f) };
}
function instanced(geometry, material, count, layer = 0) {
  const m = new T.InstancedMesh(geometry, material, count);
  m.frustumCulled = false; m.layers.set(layer); m.count = 0;
  return m;
}

/** Everything that belongs to one flight: drone, path, finds, belief, LiDAR map. */
class RunView {
  constructor(stage, slot) {
    this.stage = stage; this.layer = slot + 1; this.root = new T.Group(); stage.scene.add(this.root);
    const color = new T.Color(RUN_COLORS[slot]), put = (o) => { o.layers.set(this.layer); this.root.add(o); return o; };
    this.pixels = new Uint8Array(CELLS * CELLS * 4).fill(255);
    this.texture = new T.DataTexture(this.pixels, CELLS, CELLS, T.RGBAFormat, T.UnsignedByteType);
    this.texture.magFilter = T.LinearFilter; this.texture.colorSpace = T.SRGBColorSpace;
    this.ground = put(new T.Mesh(new T.PlaneGeometry(1, 1), new T.MeshLambertMaterial({ map: this.texture })));
    this.ground.receiveShadow = true;
    this.drone = put(new T.Mesh(quadcopter(), new T.MeshLambertMaterial({ color })));
    this.drone.scale.setScalar(2.4);
    this.path = put(instanced(upright(new T.CylinderGeometry(1, 1, 1, 6)), new T.MeshBasicMaterial({ color }), MAX_STEPS, this.layer));
    this.stops = put(instanced(ball(10, 8), new T.MeshBasicMaterial({ color }), MAX_STEPS, this.layer));
    this.pins = put(instanced(join([[upright(new T.CylinderGeometry(0.1, 0.1, 18, 6)), at(0, 0, 9)], [ball(14, 10), at(0, 0, 18.6, 0.9, 0.9, 0.9)]]),
      new T.MeshBasicMaterial({ color: ANIMAL }), MAX_TRACKS, this.layer));
    this.animals = put(instanced(stage.animalShape, new T.MeshLambertMaterial({ emissive: rgb('#4a0340') }), 64, this.layer));
    this.ideas = put(instanced(ball(10, 8), new T.MeshBasicMaterial({ color: '#fff', transparent: true, opacity: 0.75 }), 16, this.layer));
    const cone = new T.BufferGeometry(); cone.setAttribute('position', new T.BufferAttribute(new Float32Array(15), 3));
    cone.setIndex([0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1]);
    this.view = put(new T.Mesh(cone, new T.MeshBasicMaterial({ color, transparent: true, opacity: 0.16, side: T.DoubleSide, depthWrite: false })));
    this.view.frustumCulled = false;
    const points = new T.BufferGeometry(); points.setAttribute('position', new T.BufferAttribute(new Float32Array(0), 3));
    this.cloud = put(new T.Points(points, new T.PointsMaterial({ size: 0.34, vertexColors: true }))); this.cloud.frustumCulled = false;
    this.reset(null);
  }
  reset(run) {
    this.run = run; this.shown = -1; this.cloudSteps = 0; this.cloudEnd = []; this.cloudData = [];
    this.root.visible = !!run; this.manual = false; this.plan = null;
    const w = this.stage.world; if (w) this.ground.scale.set(w.width, w.depth, 1);
    this.paintBelief(null);
  }
  paintBelief(belief) {
    const c = new T.Color(), w = this.stage.world, prior = w?.prior ?? 0.03, show = this.stage.show.belief;
    for (let i = 0; i < CELLS * CELLS; i++) {
      const p = belief ? (belief[i] / 255) ** 3 : prior;
      if (!show || !belief) c.copy(show ? UNSEEN : FLOOR);
      else if (p < prior * 0.97) c.copy(UNSEEN).lerp(CLEAR, Math.min(1, Math.log(prior / Math.max(p, 1e-5)) / Math.log(prior / 0.0022)));
      else c.copy(UNSEEN).lerp(LIKELY, Math.min(1, Math.max(0, p - prior * 1.2) * 2) ** 0.5);
      c.convertLinearToSRGB();
      this.pixels[i * 4] = c.r * 255; this.pixels[i * 4 + 1] = c.g * 255; this.pixels[i * 4 + 2] = c.b * 255;
    }
    this.texture.needsUpdate = true;
  }
  growCloud() { // LiDAR voxels arrive step by step; each step only lists the new ones
    const { steps } = this.run; if (this.cloudSteps >= steps.length) return;
    const { voxel, voxel_origin: o } = this.stage.world;
    for (; this.cloudSteps < steps.length; this.cloudSteps++) {
      const v = this.run.voxels(this.cloudSteps);
      for (let i = 0; i < v.length; i += 3) this.cloudData.push(o[0] + (v[i] + 0.5) * voxel, o[1] + (v[i + 1] + 0.5) * voxel, (v[i + 2] + 0.5) * voxel);
      this.cloudEnd.push(this.cloudData.length / 3);
    }
    const colors = new Float32Array(this.cloudData.length), low = rgb('#2f4a63'), high = rgb('#f3fbff'), c = new T.Color();
    for (let i = 0; i < colors.length; i += 3) c.copy(low).lerp(high, Math.min(1, this.cloudData[i + 2] / 15)).toArray(colors, i);
    this.cloud.geometry.dispose();
    this.cloud.geometry.setAttribute('position', new T.BufferAttribute(new Float32Array(this.cloudData), 3));
    this.cloud.geometry.setAttribute('color', new T.BufferAttribute(colors, 3));
  }
  /** Draw the flight at time t, where whole numbers are photos. */
  update(t, force) {
    const { run, stage } = this; if (!run?.steps.length) return;
    const last = run.steps.length - 1, i = Math.min(last, Math.floor(t)), a = run.steps[i], b = run.steps[Math.min(last, i + 1)];
    const f = i < last ? Math.max(0, (t - i - 0.3) / 0.7) : 0, u = f * f * (3 - 2 * f);
    const A = new T.Vector3(...a.at), B = new T.Vector3(...b.at), p = A.clone().lerp(B, u);
    let turn = b.yaw - a.yaw; turn = Math.atan2(Math.sin(turn), Math.cos(turn));
    this.pose = { at: p, yaw: a.yaw + turn * u, pitch: a.pitch + (b.pitch - a.pitch) * u };
    this.drone.position.copy(p); this.drone.rotation.z = this.pose.yaw;
    for (const o of [this.drone, this.path, this.stops, this.pins, this.ideas]) o.visible = stage.camera.mode !== 'eye';
    this.cone(this.plan ?? this.pose);
    this.segment(i, A, p); this.path.count = i + 1; this.path.instanceMatrix.needsUpdate = true;
    if (i === this.shown && !force) return;
    this.shown = i;
    for (let k = 0; k < i; k++) this.segment(k, new T.Vector3(...run.steps[k].at), new T.Vector3(...run.steps[k + 1].at));
    for (let k = 0; k <= i; k++) this.stops.setMatrixAt(k, at(...run.steps[k].at, 0.42, 0.42, 0.42));
    this.stops.count = i + 1; this.stops.instanceMatrix.needsUpdate = true;
    a.tracks.forEach(([x, y], k) => this.pins.setMatrixAt(k, at(x, y, 0)));
    this.pins.count = Math.min(MAX_TRACKS, a.tracks.length); this.pins.instanceMatrix.needsUpdate = true;
    const ideas = stage.show.ideas ? a.candidates ?? [] : [];
    ideas.forEach((c, k) => this.ideas.setMatrixAt(k, at(c[0], c[1], c[2], 0.75 - k * 0.06, 0.75 - k * 0.06, 0.75 - k * 0.06)));
    this.ideas.count = ideas.length; this.ideas.instanceMatrix.needsUpdate = true;
    const found = new Set(a.found); let n = 0;
    stage.world.animals.forEach((an, k) => {
      if (!found.has(an.id) && !stage.show.animals) return;
      const [x, y, yaw] = a.animals ? a.animals[k] : [an.at[0], an.at[1], an.yaw];
      this.animals.setMatrixAt(n, at(x, y, an.at[2], ...an.size, [[0, 0, 1], yaw]));
      this.animals.setColorAt(n++, new T.Color(found.has(an.id) ? ANIMAL : '#f7c3ec'));
    });
    this.animals.count = n; this.animals.instanceMatrix.needsUpdate = true; if (this.animals.instanceColor) this.animals.instanceColor.needsUpdate = true;
    this.paintBelief(run.belief(i));
    this.cloud.visible = stage.show.lidar && !this.manual;
    if (this.cloud.visible) { this.growCloud(); this.cloud.geometry.setDrawRange(0, this.cloudEnd[i] ?? 0); }
  }
  /** While choosing a view by hand, show what it would cover. */
  ghost(pose) { this.plan = pose; if (pose) this.cone(pose); else if (this.pose) this.cone(); }
  segment(k, A, B) {
    const d = B.clone().sub(A), len = Math.max(d.length(), 1e-3);
    const q = new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 0, 1), d.divideScalar(len));
    this.path.setMatrixAt(k, new T.Matrix4().compose(A.clone().add(B).multiplyScalar(0.5), q, new T.Vector3(0.16, 0.16, len)));
  }
  cone(pose = this.pose) {
    const w = this.stage.world, { f, right, up } = basis(pose.yaw, pose.pitch), th = Math.tan((w.hfov * Math.PI) / 360), tv = th / w.aspect;
    const v = [pose.at.x, pose.at.y, pose.at.z];
    for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      const d = f.clone().addScaledVector(right, sx * th).addScaledVector(up, sy * tv);
      const reach = Math.min(60, d.z < 0 ? -pose.at.z / d.z : 60);
      v.push(pose.at.x + d.x * reach, pose.at.y + d.y * reach, pose.at.z + d.z * reach + 0.15);
    }
    this.view.geometry.attributes.position.array.set(v); this.view.geometry.attributes.position.needsUpdate = true;
    this.view.visible = this.stage.camera.mode !== 'eye';
  }
}

const STACKED = matchMedia('(max-width: 700px)'); // style.css stacks the two labels at the same width
export class Stage {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.toneMapping = T.ACESFilmicToneMapping; this.renderer.toneMappingExposure = 1.25;
    this.renderer.shadowMap.enabled = true; this.renderer.shadowMap.type = T.PCFShadowMap; this.renderer.shadowMap.autoUpdate = false;
    this.scene = new T.Scene(); this.scene.background = FOG; this.scene.fog = new T.Fog(FOG, 110, 260);
    this.scene.add(new T.HemisphereLight('#f2f7ff', '#5c5c40', 2.1));
    const sun = new T.DirectionalLight('#fff0d2', 2.8); sun.position.set(45, -32, 90); sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -62, right: 62, top: 62, bottom: -62, far: 220 });
    sun.shadow.bias = -0.0015; sun.shadow.normalBias = 0.12; this.scene.add(sun);
    const apron = new T.Mesh(new T.PlaneGeometry(1400, 1400), new T.MeshLambertMaterial({ color: '#87937c' })); apron.position.z = -0.12; this.scene.add(apron);
    this.animalShape = quadruped();
    this.show = { trees: 'see', belief: true, lidar: false, animals: false, ideas: false };
    this.camera = new T.PerspectiveCamera(42, 1, 0.5, 700); this.camera.up.set(0, 0, 1); this.camera.mode = 'orbit';
    this.eye = new T.PerspectiveCamera(46, 4 / 3, 0.2, 400);
    this.controls = new T.OrbitControls(this.camera, canvas);
    Object.assign(this.controls, { enableDamping: true, maxPolarAngle: 1.5, minDistance: 8, maxDistance: 190 });
    this.views = [new RunView(this, 0), new RunView(this, 1)];
    this.forest = new T.Group(); this.scene.add(this.forest);
    this.home();
  }
  home() { // far enough back to fit the whole forest in one viewport, however narrow
    const [, , w, h] = this.viewports()[0], back = 112 * Math.max(1, Math.min(1.5, 1.35 / Math.max(w / Math.max(h, 1), 0.5)));
    this.controls.target.set(0, 0, 2);
    this.camera.position.set(-0.47, -0.64, 0.61).multiplyScalar(back).add(this.controls.target);
  }
  setMode(mode) { if (this.camera.mode !== 'orbit' && mode === 'orbit') this.home(); this.camera.mode = mode; this.controls.enabled = mode !== 'eye'; this.followed = null; this.refresh(); }
  setWorld(world) {
    this.world = world;
    for (const o of this.forest.children) { if (o.geometry) o.geometry.dispose(); o.material?.dispose(); }
    this.forest.clear();
    const crowns = [], trunks = [], tint = [];
    for (const [x, y, th, ch, tr, cr, r, g, b] of world.trees) {
      trunks.push(at(x, y, 0, tr * 1.25, tr * 1.25, th));
      const z = th + ch * 0.42;
      crowns.push(at(x, y, z, cr, cr * 0.82, ch * 0.55));
      for (const [dx, dy] of [[0.48, 0.05], [-0.45, 0.1], [0.05, 0.43], [-0.05, -0.42]]) crowns.push(at(x + dx * cr, y + dy * cr, z + ch * 0.06, 0.62 * cr, 0.58 * cr, 0.37 * ch));
      for (let k = 0; k < 5; k++) tint.push(new T.Color().setRGB(r * 1.3 + 0.03, g * 1.08, b * 1.15 + 0.03, T.SRGBColorSpace));
    }
    const shrubs = world.shrubs.map(([x, y, z, rx, ry, rz]) => at(x, y, z, rx, ry, rz));
    const add = (geometry, material, list, colors) => {
      const m = instanced(geometry, material, Math.max(1, list.length)); m.count = list.length;
      list.forEach((mat, i) => { m.setMatrixAt(i, mat); if (colors) m.setColorAt(i, colors[i]); });
      m.castShadow = true; this.forest.add(m); return m;
    };
    this.trunkShape = upright(new T.ConeGeometry(1, 1, 9)).translate(0, 0, 0.5); this.crownShape = ball(18, 12);
    this.leafy ??= mottled(new T.MeshLambertMaterial({ color: '#fff' }), 2.2, 0.75);
    this.glassy ??= new T.MeshLambertMaterial({ color: '#d8d8d8', transparent: true, opacity: 0.2, depthWrite: false });
    this.crowns = add(this.crownShape, this.leafy, crowns, tint);
    add(this.trunkShape, new T.MeshLambertMaterial({ color: '#6a4c36' }), trunks);
    this.shrubs = add(ball(10, 7), mottled(new T.MeshLambertMaterial({ color: '#72813f' }), 5, 0.8), shrubs);
    this.ellipsoids = world.trees.flatMap(([x, y, th, ch, , cr]) => [[x, y, th + ch * 0.42, cr, cr, ch * 0.55]]);
    this.applyTrees(); this.renderer.shadowMap.needsUpdate = true;
    this.buildIdScene(trunks, crowns, shrubs);
  }
  applyTrees() {
    if (!this.crowns) return;
    // the leaf pattern is not worth its cost on ten layers of see-through crown
    this.crowns.material = this.show.trees === 'solid' ? this.leafy : this.glassy;
    this.crowns.visible = this.show.trees !== 'off';
  }
  setRuns(runs) {
    this.views.forEach((v, i) => v.reset(runs[i] ?? null));
    if (this.active !== runs.length) { this.active = runs.length; if (this.camera.mode === 'orbit') this.home(); }
  }
  refresh() { this.views.forEach((v) => v.update(this.t ?? 0, true)); }

  // -- taking photos by hand: the simulation's own rule, 12 pixels of an animal in a 480 x 360 picture
  buildIdScene(trunks, crowns, shrubs) {
    this.ids = new T.Scene(); this.ids.background = new T.Color(0, 0, 0);
    const black = new T.MeshBasicMaterial({ color: 0x000000 });
    for (const [g, list] of [[this.trunkShape, trunks], [this.crownShape, crowns], [ball(10, 7), shrubs]]) {
      const m = instanced(g, black, Math.max(1, list.length)); m.count = list.length; list.forEach((x, i) => m.setMatrixAt(i, x)); this.ids.add(m);
    }
    const herd = instanced(this.animalShape, new T.MeshBasicMaterial({ color: '#fff' }), this.world.animals.length); herd.count = this.world.animals.length;
    this.world.animals.forEach((a, i) => { herd.setMatrixAt(i, at(...a.at, ...a.size, [[0, 0, 1], a.yaw])); herd.setColorAt(i, new T.Color().setRGB((a.id + 1) / 255, 0, 0)); });
    this.ids.add(herd);
    this.target ??= new T.WebGLRenderTarget(480, 360);
  }
  aim(camera, pose, fovScale = 1) {
    const { f, up } = basis(pose.yaw, pose.pitch), w = this.world;
    camera.fov = (2 * Math.atan(Math.tan((w.hfov * Math.PI) / 360) / w.aspect) * 180 * fovScale) / Math.PI;
    camera.position.copy(pose.at); camera.up.copy(up); camera.lookAt(pose.at.clone().add(f)); camera.updateProjectionMatrix();
  }
  /** Returns the animals in view and the picture itself. */
  photograph(pose) {
    const cam = this.shutter ??= new T.PerspectiveCamera(46, 4 / 3, 0.2, 400), r = this.renderer;
    cam.aspect = 4 / 3; this.aim(cam, pose);
    r.setRenderTarget(this.target); r.render(this.ids, cam);
    const px = new Uint8Array(480 * 360 * 4); r.readRenderTargetPixels(this.target, 0, 0, 480, 360, px);
    const seen = new Map();
    for (let i = 0; i < 480 * 360; i++) if (px[i * 4]) {
      const b = seen.get(px[i * 4]) ?? { n: 0, x0: 480, y0: 360, x1: 0, y1: 0 }, x = i % 480, y = 359 - Math.floor(i / 480);
      b.n++; b.x0 = Math.min(b.x0, x); b.x1 = Math.max(b.x1, x + 1); b.y0 = Math.min(b.y0, y); b.y1 = Math.max(b.y1, y + 1); seen.set(px[i * 4], b);
    }
    const hits = [...seen].filter(([, b]) => b.n >= this.world.min_blob_area_px);
    // the picture: trees solid, animals in place, nothing that is not in the forest
    const hidden = this.views.map((v) => v.root.visible), trees = this.show.trees;
    this.views.forEach((v) => (v.root.visible = false)); this.show.trees = 'solid'; this.applyTrees();
    const herd = new T.InstancedMesh(this.animalShape, new T.MeshBasicMaterial({ color: ANIMAL }), this.world.animals.length);
    this.world.animals.forEach((a, i) => herd.setMatrixAt(i, at(...a.at, ...a.size, [[0, 0, 1], a.yaw])));
    this.scene.add(herd);
    r.setRenderTarget(null); const ratio = r.getPixelRatio(), size = r.getSize(new T.Vector2());
    r.setPixelRatio(1); r.setSize(480, 360, false); r.setScissorTest(false); r.setViewport(0, 0, 480, 360); r.render(this.scene, cam);
    const photo = this.canvas.toDataURL('image/webp', 0.8);
    this.scene.remove(herd); herd.dispose(); this.views.forEach((v, i) => (v.root.visible = hidden[i])); this.show.trees = trees; this.applyTrees();
    r.setPixelRatio(ratio); r.setSize(size.x, size.y, false);
    return { ids: hits.map(([id]) => id - 1), boxes: hits.map(([, b]) => [b.x0 / 480, b.y0 / 360, b.x1 / 480, b.y1 / 360]), photo };
  }
  clearOfTrees(p, margin = 1.5) {
    return this.ellipsoids.every(([x, y, z, rx, ry, rz]) => ((p.x - x) / (rx + margin)) ** 2 + ((p.y - y) / (ry + margin)) ** 2 + ((p.z - z) / (rz + margin)) ** 2 > 1);
  }
  groundAt(clientX, clientY) {
    const r = this.canvas.getBoundingClientRect(), ray = this.ray ??= new T.Raycaster(), hit = new T.Vector3();
    ray.setFromCamera(new T.Vector2(((clientX - r.left) / r.width) * 2 - 1, 1 - ((clientY - r.top) / r.height) * 2), this.camera);
    return ray.ray.intersectPlane(new T.Plane(new T.Vector3(0, 0, 1), 0), hit) ? hit : null;
  }

  // -- drawing
  viewports() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (this.active < 2) return [[0, 0, w, h]];
    return !STACKED.matches ? [[0, 0, w / 2, h], [w / 2, 0, w / 2, h]] : [[0, h / 2, w, h / 2], [0, 0, w, h / 2]]; // origin is bottom left
  }
  render(t) {
    this.t = t;
    const r = this.renderer, { clientWidth: w, clientHeight: h } = this.canvas; if (!w || !h) return;
    const ratio = Math.min(devicePixelRatio, 1.75);
    if (this.w !== w || this.h !== h || this.ratio !== ratio) { Object.assign(this, { w, h, ratio }); r.setPixelRatio(ratio); r.setSize(w, h, false); }
    this.views.forEach((v) => v.update(t));
    const lead = this.views[0].pose;
    if (this.camera.mode === 'follow' && lead) {
      if (!this.followed) { this.camera.position.copy(lead.at).add(new T.Vector3(-20, -27, 17)); this.controls.target.copy(lead.at); } else {
        const d = lead.at.clone().sub(this.followed); this.camera.position.add(d); this.controls.target.add(d);
      }
      this.followed = lead.at.clone();
    }
    this.controls.update();
    r.setScissorTest(true);
    this.viewports().forEach(([x, y, vw, vh], i) => {
      const eye = this.camera.mode === 'eye' && this.views[i].pose, cam = eye ? this.eye : this.camera;
      if (eye) this.aim(cam, this.views[i].pose);
      // following: the second half looks at its own drone from the same side
      const other = i && this.camera.mode === 'follow' && lead && this.views[i].pose ? this.views[i].pose.at.clone().sub(lead.at) : null;
      if (other) { cam.position.add(other); cam.updateMatrixWorld(); }
      cam.aspect = vw / vh; cam.updateProjectionMatrix(); cam.layers.set(0); cam.layers.enable(i + 1);
      r.setViewport(x, y, vw, vh); r.setScissor(x, y, vw, vh); r.render(this.scene, cam);
      if (other) { cam.position.sub(other); cam.updateMatrixWorld(); }
    });
  }
}
export { T };
