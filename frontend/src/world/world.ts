import {
  BackSide, BufferGeometry, ColorManagement, CylinderGeometry, DataTexture, DynamicDrawUsage,
  InstancedBufferAttribute, InstancedBufferGeometry, InstancedMesh, LinearFilter, LinearSRGBColorSpace, Matrix4, Mesh,
  PerspectiveCamera, Plane, PlaneGeometry, Quaternion, RedFormat, Raycaster, Scene, ShaderMaterial, UnsignedByteType,
  Vector2, Vector3, Vector4, WebGLRenderer,
} from 'three';
import { Cells, cellAt, hexX, hexZ, landHeight, peakHeight, type MapData } from './data';
import { FIRE, beacon, bird, boat, mountain, pin, props, smoothNormals } from './geometry';
import * as G from './glsl';
import { INK, LAND, rgb } from './inks';

/** What the map should show. The world works out how to get there. */
export interface View {
  lit: number[];                                                    // burning beacons, by item_idx
  out?: number[];                                                   // beacons that are there but put out
  places: Array<{ item: number; support: Array<{ item_idx: number; weight: number }> }>;
  focus?: number | null;                                            // a place or beacon to pick out
}

export interface Label { key: string; kind: 'region' | 'giant' | 'beacon' | 'place'; text: string; item: number }

export interface Options {
  onHover(item: number | null, x: number, y: number): void;
  onPick(item: number): void;
  labels: HTMLElement;
  onTurn?(yaw: number): void;
  still: boolean;                                                   // reduced motion
}

const MAX_BEACONS = 50, MAX_PLACES = 24, MAX_BEAMS = 160, PUFFS = 6, BIRDS = 9, BOATS = 3;
const CLEAR = 6.5;                                                  // how wide a beam parts the fog

ColorManagement.enabled = false;                                    // inks are used exactly as specified

const vec = (hex: string) => new Vector3(...rgb(hex));
const ease = (t: number) => 1 - Math.pow(1 - t, 3);

/** Critically damped follow: smooth from any starting speed, never overshoots. */
class Glide {
  v = 0;
  constructor(public x: number, public to = x, public time = 0.45) {}
  step(dt: number): boolean {
    const w = 2 / this.time, k = Math.exp(-w * dt), d = this.x - this.to, t = (this.v + w * d) * dt;
    this.x = this.to + (d + t) * k;
    this.v = (this.v - w * t) * k;
    if (Math.abs(this.x - this.to) < 1e-3 && Math.abs(this.v) < 1e-3) { this.x = this.to; this.v = 0; return false; }
    return true;
  }
}

/** A value that runs from 0 to 1 and back at a steady rate, reversible at any moment. */
interface Fade { now: number; to: number; wait: number }

/** One per visit: browsers allow only a few WebGL contexts, and rebuilding the scene would break the flow. */
export class World {
  private renderer: WebGLRenderer;
  private scene = new Scene();
  private camera = new PerspectiveCamera(26, 1, 1, 400);
  private uniforms;
  private tiles!: InstancedMesh;
  private lift!: InstancedBufferAttribute;
  private stands!: InstancedMesh;
  private pins!: InstancedMesh[];
  private flames!: InstancedBufferAttribute;
  private fire!: Mesh;
  private puffs!: InstancedBufferAttribute;
  private puffLevel!: InstancedBufferAttribute;
  private smoke!: Mesh;
  private boats!: InstancedMesh[];
  private course: Array<[number, number]> = [];
  private beamFrom!: InstancedBufferAttribute;
  private beamTo!: InstancedBufferAttribute;
  private beamLook!: InstancedBufferAttribute;
  private beams!: Mesh;
  private vis: { data: Uint8Array; w: number; h: number; tex: DataTexture };
  private bounds = new Vector4();
  private at: Cells;
  private x: Float32Array; private z: Float32Array; private h: Float32Array;
  private giants: Set<number>;

  private beaconFade = new Map<number, Fade>();                     // the stand
  private fireFade = new Map<number, Fade>();                       // the flame on it
  private placeFade = new Map<number, Fade>();
  private beamFade = new Map<string, Fade & { from: number; to_: number; weight: number }>();
  private focus: number | null = null;

  private look = { x: new Glide(0), z: new Glide(0), dist: new Glide(150), yaw: new Glide(0), tilt: new Glide(0.86) };
  private flock = { x: new Glide(0, 0, 3.5), z: new Glide(0, 0, 3.5) };
  private lantern = { x: new Glide(0, 0, 0.14), z: new Glide(0, 0, 0.14), on: new Glide(0, 0, 0.3) };
  private haze = new Glide(1);
  private hovered: number | null = null;
  private raised = new Map<number, number>();                       // hover lift, by tile
  private ripples: Array<{ item: number; age: number }> = [];
  private lifted = new Set<number>();
  /** Settles once the shaders are built. Until then nothing is drawn and the page stays free. */
  readonly ready: Promise<void>;
  private built = false;
  private raf = 0; private last = 0; private clock = 0; private busyUntil = 0;
  private lean = new Quaternion(); private side = new Vector3(1, 0, 0);
  private visible = true; private ambient = true; private dirty = true;
  private labelEls = new Map<string, { el: HTMLElement; label: Label; w: number; h: number }>();
  private W = 1; private H = 1;
  /** The part of the canvas nothing covers, as shares of its size. */
  private free = { x: 0, y: 0, w: 1, h: 1 };

  constructor(private canvas: HTMLCanvasElement, private map: MapData, private opt: Options) {
    const n = map.ids.length;
    this.at = new Cells(map);
    this.x = new Float32Array(n); this.z = new Float32Array(n); this.h = new Float32Array(n);
    this.giants = new Set(map.giants);
    for (let i = 0; i < n; i++) {
      this.x[i] = hexX(map.q[i], map.r[i]); this.z[i] = hexZ(map.r[i]);
      this.h[i] = this.giants.has(i) ? 1.6 : landHeight(map.likes[i]);
    }
    const pad = 16;
    const x0 = Math.min(...this.x) - pad, z0 = Math.min(...this.z) - pad;
    this.bounds.set(x0, z0, Math.max(...this.x) + pad - x0, Math.max(...this.z) + pad - z0);

    this.renderer = new WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.outputColorSpace = LinearSRGBColorSpace;
    this.renderer.setClearColor(INK.mist);

    const w = 192, hgt = 144;
    const data = new Uint8Array(w * hgt);
    const tex = new DataTexture(data, w, hgt, RedFormat, UnsignedByteType);
    tex.magFilter = tex.minFilter = LinearFilter;
    this.vis = { data, w, h: hgt, tex };

    this.uniforms = {
      uVis: { value: tex }, uMap: { value: this.bounds }, uTime: { value: 0 }, uDot: { value: 6 }, uFog: { value: 1 },
      uSnow: { value: vec(INK.snow) }, uInk: { value: vec(INK.ink) }, uMist: { value: vec(INK.mist) },
      uSun: { value: vec(INK.sun) }, uSignal: { value: vec(INK.signal) },
      uFlock: { value: new Vector3() },
      uShore: { value: this.shore() }, uView: { value: new Vector2(1, 1) },
    };
    this.buildSea();
    this.buildLand();
    this.buildMountains();
    this.buildProps();
    this.buildActors();
    this.buildLife();
    this.buildLabels();
    this.listen();
    this.resize();
    this.frameAll(true);
    this.aim();
    this.ready = this.renderer.compileAsync(this.scene, this.camera).catch(() => {}).then(() => { this.built = true; this.wake(); });
    void document.fonts?.ready.then(() => { this.labelEls.forEach(l => { l.w = 0; }); this.wake(); });
    this.wake();
  }

  /* ------------------------------------------------------------- building */

  private material(vertexShader: string, fragmentShader: string, extra: object = {}) {
    return new ShaderMaterial({ vertexShader, fragmentShader, uniforms: this.uniforms, ...extra });
  }

  /** A solid and its ink outline: the same shape again, slightly larger, inside out. */
  private solid(g: BufferGeometry, count: number, outline: number, defines: Record<string, string> = {}): InstancedMesh[] {
    const make = (o: number) => new InstancedMesh(g, new ShaderMaterial({
      vertexShader: G.SOLID_VERT, fragmentShader: G.SOLID_FRAG, defines,
      uniforms: { ...this.uniforms, uOutline: { value: o } }, ...(o ? { side: BackSide } : {}),
    }), count);
    const meshes = outline ? [make(0), make(outline)] : [make(0)];
    meshes.forEach(m => { m.frustumCulled = false; this.scene.add(m); });
    return meshes;
  }

  /** Distance to the coast on a coarse grid, for the engraved shore lines. */
  private shore(): DataTexture {
    const w = 330, h = 255, far = new Float32Array(w * h).fill(1e3);
    const { x: x0, y: z0, z: W, w: H } = this.bounds;
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const [q, r] = cellAt(x0 + (i + 0.5) / w * W, z0 + (j + 0.5) / h * H);
      if (this.at.get(q, r) !== undefined) far[j * w + i] = 0;
    }
    const sx = W / w, sz = H / h, sd = Math.hypot(sx, sz);
    const relax = (i: number, j: number, di: number, dj: number, c: number) => {
      const a = i + di, b = j + dj;
      if (a >= 0 && b >= 0 && a < w && b < h) far[j * w + i] = Math.min(far[j * w + i], far[b * w + a] + c);
    };
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      relax(i, j, -1, 0, sx); relax(i, j, 0, -1, sz); relax(i, j, -1, -1, sd); relax(i, j, 1, -1, sd);
    }
    for (let j = h - 1; j >= 0; j--) for (let i = w - 1; i >= 0; i--) {
      relax(i, j, 1, 0, sx); relax(i, j, 0, 1, sz); relax(i, j, 1, 1, sd); relax(i, j, -1, 1, sd);
    }
    // The land is made of hexagons but a drawn shore is not: soften the steps.
    this.course = this.sail(far, w, h);
    let soft = far;
    for (let pass = 0; pass < 4; pass++) {
      const next = new Float32Array(soft);
      for (let j = 1; j < h - 1; j++) for (let i = 1; i < w - 1; i++) {
        const k = j * w + i;
        next[k] = (soft[k] * 4 + (soft[k - 1] + soft[k + 1] + soft[k - w] + soft[k + w]) * 2
          + soft[k - w - 1] + soft[k - w + 1] + soft[k + w - 1] + soft[k + w + 1]) / 16;
      }
      soft = next;
    }
    const bytes = new Uint8Array(w * h);
    soft.forEach((d, i) => { bytes[i] = Math.min(255, d / 16 * 255); });
    const tex = new DataTexture(bytes, w, h, RedFormat, UnsignedByteType);
    tex.magFilter = tex.minFilter = LinearFilter;
    tex.needsUpdate = true;
    return tex;
  }

  /** A closed course for the boats, a steady distance off the coast. */
  private sail(far: Float32Array, w: number, h: number): Array<[number, number]> {
    const { x: x0, y: z0, z: W, w: H } = this.bounds;
    const cx = x0 + W / 2, cz = z0 + H / 2, n = 96;
    const reach = Array.from({ length: n }, (_, i) => {
      const a = i / n * Math.PI * 2;
      for (let r = Math.max(W, H); r > 10; r -= 0.5) {
        const px = Math.floor((cx + Math.cos(a) * r - x0) / W * w), pz = Math.floor((cz + Math.sin(a) * r - z0) / H * h);
        if (px >= 0 && pz >= 0 && px < w && pz < h && far[pz * w + px] < 5.5) return r + 1.5;
      }
      return 60;
    });
    // Round off bays a boat would not turn into.
    const smooth = reach.map((_, i) => Math.max(...[-3, -2, -1, 0, 1, 2, 3].map(k => reach[(i + k + n) % n])));
    return smooth.map((_, i) => {
      const r = [-4, -3, -2, -1, 0, 1, 2, 3, 4].reduce((s, k) => s + smooth[(i + k + n) % n], 0) / 9, a = i / n * Math.PI * 2;
      return [cx + Math.cos(a) * r, cz + Math.sin(a) * r];
    });
  }

  private buildSea() {
    const sea = new Mesh(new PlaneGeometry(900, 900).rotateX(-Math.PI / 2), this.material(G.SEA_VERT, G.SEA_FRAG));
    sea.position.y = -1.1;
    this.scene.add(sea);
  }

  private buildLand() {
    const n = this.map.ids.length;
    const g = new CylinderGeometry(1, 1, 1, 6, 1).toNonIndexed();
    const ink = new Float32Array(n * 3), region = new Float32Array(n);
    this.lift = new InstancedBufferAttribute(new Float32Array(n), 1).setUsage(DynamicDrawUsage);
    this.tiles = new InstancedMesh(g, this.material(G.TILE_VERT, G.TILE_FRAG), n);
    const m = new Matrix4();
    for (let i = 0; i < n; i++) {
      ink.set(rgb(LAND[this.map.region[i]]), i * 3);
      region[i] = this.map.region[i];
      this.tiles.setMatrixAt(i, m.makeTranslation(this.x[i], 0, this.z[i]));
    }
    g.setAttribute('aInk', new InstancedBufferAttribute(ink, 3));
    g.setAttribute('aRegion', new InstancedBufferAttribute(region, 1));
    g.setAttribute('aHeight', new InstancedBufferAttribute(this.h, 1));
    g.setAttribute('aLift', this.lift);
    this.tiles.frustumCulled = false;
    this.scene.add(this.tiles);
  }

  private buildMountains() {
    const groups: number[][] = [[], [], []];
    this.map.giants.forEach((item, i) => groups[i % 3].push(item));
    const m = new Matrix4(), turn = new Quaternion(), up = new Vector3(0, 1, 0);
    groups.forEach((items, v) => {
      const meshes = this.solid(mountain(v), items.length, 0.14, { MOUNTAIN: '' });
      items.forEach((item, i) => {
        const h = peakHeight(this.map.likes[item]);
        turn.setFromAxisAngle(up, item * 2.4);
        m.compose(new Vector3(this.x[item], 0.6, this.z[item]), turn, new Vector3(1.5 + h * 0.2, h, 1.5 + h * 0.2));
        meshes.forEach(mesh => mesh.setMatrixAt(i, m));
      });
    });
  }

  private buildProps() {
    const by: number[][] = this.map.regions.map(() => []);
    const near = new Set<number>();
    for (const g of this.map.giants) for (let i = 0; i < this.x.length; i++)
      if (Math.hypot(this.x[i] - this.x[g], this.z[i] - this.z[g]) < 3.6) near.add(i);
    for (let i = 0; i < this.x.length; i++) {
      const pick = (i * 2654435761 >>> 0) % 100;
      if (pick < 26 && !near.has(i)) by[this.map.region[i]].push(i);
    }
    const m = new Matrix4(), turn = new Quaternion(), up = new Vector3(0, 1, 0);
    props().forEach((g, region) => {
      if (!by[region].length) return;
      const [mesh] = this.solid(g, by[region].length, 0, { LIVE: '' });
      by[region].forEach((item, i) => {
        const r = ((item * 7919) % 97) / 97;
        turn.setFromAxisAngle(up, (r - 0.5) * 1.3);
        m.compose(new Vector3(this.x[item], this.h[item], this.z[item]), turn, new Vector3().setScalar(0.78 + r * 0.4));
        mesh.setMatrixAt(i, m);
      });
    });
  }

  private buildActors() {
    const stand = beacon();
    const show = new InstancedBufferAttribute(new Float32Array(MAX_BEACONS), 1).setUsage(DynamicDrawUsage);
    stand.setAttribute('aShow', show);
    [this.stands] = this.solid(stand, MAX_BEACONS, 0, { SHOW: '' });

    const mark = pin();
    smoothNormals(mark);
    mark.setAttribute('aShow', new InstancedBufferAttribute(new Float32Array(MAX_PLACES), 1).setUsage(DynamicDrawUsage));
    this.pins = this.solid(mark, MAX_PLACES, 0.1, { SHOW: '', FLAT: '' });

    const flame = new InstancedBufferGeometry();
    const quad = new PlaneGeometry(1, 1);
    flame.index = quad.index; flame.setAttribute('position', quad.attributes.position); flame.setAttribute('uv', quad.attributes.uv);
    this.flames = new InstancedBufferAttribute(new Float32Array(MAX_BEACONS * 4), 4).setUsage(DynamicDrawUsage);
    flame.setAttribute('aFlame', this.flames);
    this.fire = new Mesh(flame, this.material(G.FLAME_VERT, G.FLAME_FRAG));
    this.fire.frustumCulled = false; this.fire.renderOrder = 3;
    this.scene.add(this.fire);

    const puff = new InstancedBufferGeometry();
    puff.index = quad.index; puff.setAttribute('position', quad.attributes.position); puff.setAttribute('uv', quad.attributes.uv);
    this.puffs = new InstancedBufferAttribute(new Float32Array(MAX_BEACONS * PUFFS * 4), 4).setUsage(DynamicDrawUsage);
    this.puffLevel = new InstancedBufferAttribute(new Float32Array(MAX_BEACONS * PUFFS), 1).setUsage(DynamicDrawUsage);
    puff.setAttribute('aPuff', this.puffs); puff.setAttribute('aLevel', this.puffLevel);
    this.smoke = new Mesh(puff, this.material(G.SMOKE_VERT, G.SMOKE_FRAG));
    this.smoke.frustumCulled = false; this.smoke.renderOrder = 4;
    this.scene.add(this.smoke);

    const ribbon = new InstancedBufferGeometry();
    const strip = new PlaneGeometry(1, 1, 40, 1);
    ribbon.index = strip.index; ribbon.setAttribute('position', strip.attributes.position); ribbon.setAttribute('uv', strip.attributes.uv);
    const attr = (size: number) => new InstancedBufferAttribute(new Float32Array(MAX_BEAMS * size), size).setUsage(DynamicDrawUsage);
    this.beamFrom = attr(3); this.beamTo = attr(3); this.beamLook = attr(2);
    ribbon.setAttribute('aFrom', this.beamFrom); ribbon.setAttribute('aTo', this.beamTo); ribbon.setAttribute('aBeam', this.beamLook);
    // DoubleSide by number: the strip can face either way once it is turned on screen.
    this.beams = new Mesh(ribbon, this.material(G.BEAM_VERT, G.BEAM_FRAG, { side: 2 }));
    this.beams.frustumCulled = false; this.beams.renderOrder = 2;
    this.scene.add(this.beams);
  }

  /** Birds and boats. They carry no data; the birds drift to wherever the map last changed. */
  private buildLife() {
    const g = new InstancedBufferGeometry();
    g.setAttribute('position', bird().attributes.position);
    const flight = new Float32Array(BIRDS * 4);
    for (let i = 0; i < BIRDS; i++) flight.set([i * 0.42 + (i % 3) * 0.13, 7 + (i % 4) * 1.7, 15 + (i % 3) * 1.4, 0.2 + (i % 2) * 0.025], i * 4);
    g.setAttribute('aBird', new InstancedBufferAttribute(flight, 4));
    g.instanceCount = BIRDS;
    const birds = new Mesh(g, this.material(G.BIRD_VERT, G.BIRD_FRAG, { side: 2 }));
    birds.frustumCulled = false; birds.renderOrder = 5;
    this.scene.add(birds);

    const hull = boat();
    smoothNormals(hull);
    this.boats = this.solid(hull, BOATS, 0.07, { CLEAR: '' });
  }

  private sailBoats() {
    const m = new Matrix4(), turn = new Quaternion(), p = new Vector3(), size = new Vector3().setScalar(1.25), up = new Vector3(0, 1, 0);
    const n = this.course.length;
    for (let i = 0; i < BOATS; i++) {
      const t = (this.clock * 0.22 + i * n / BOATS + i * 7) % n, a = Math.floor(t), f = t - a;
      const [x0, z0] = this.course[a], [x1, z1] = this.course[(a + 1) % n], [x2, z2] = this.course[(a + 2) % n];
      const dx = x1 - x0 + (x2 - x1 - (x1 - x0)) * f, dz = z1 - z0 + (z2 - z1 - (z1 - z0)) * f;
      turn.setFromAxisAngle(up, -Math.atan2(dz, dx));
      m.compose(p.set(x0 + (x1 - x0) * f, -1.05 + Math.sin(this.clock * 1.3 + i * 2) * 0.06, z0 + (z1 - z0) * f), turn, size);
      this.boats.forEach(b => b.setMatrixAt(i, m));
    }
    this.boats.forEach(b => { b.instanceMatrix.needsUpdate = true; });
  }

  /* --------------------------------------------------------------- labels */

  private buildLabels() {
    this.map.regions.forEach((name, i) => {
      const items = this.map.region.flatMap((r, k) => (r === i ? [k] : []));
      if (!items.length || name === 'Other') return;
      const mid = (a: Float32Array) => items.map(k => a[k]).sort((p, q) => p - q)[items.length >> 1];
      const [q, r] = cellAt(mid(this.x), mid(this.z));
      this.addLabel({ key: `region-${i}`, kind: 'region', text: name, item: this.at.get(q, r) ?? items[0] });
    });
    this.map.giants.forEach(g => this.addLabel({ key: `giant-${g}`, kind: 'giant', text: this.map.names[g], item: g }));
  }

  private addLabel(label: Label) {
    if (this.labelEls.has(label.key)) return;
    const el = document.createElement('span');
    el.className = `map-label map-label--${label.kind}`;
    el.textContent = label.text;
    this.opt.labels.appendChild(el);
    this.labelEls.set(label.key, { el, label, w: 0, h: 0 });
  }

  private dropLabel(key: string) {
    this.labelEls.get(key)?.el.remove();
    this.labelEls.delete(key);
  }

  /** Place labels, most important first, hiding any that would collide. */
  private layLabels() {
    const taken: number[][] = [];
    const rank = { place: 0, beacon: 1, region: 2, giant: 3 };
    const v = new Vector3();
    const busy = this.placeFade.size > 0;
    const all = [...this.labelEls.values()].sort((a, b) => rank[a.label.kind] - rank[b.label.kind]
      || this.map.likes[b.label.item] - this.map.likes[a.label.item]);
    // Measure new labels together, before anything is moved, so the page is laid out once.
    for (const l of all) if (!l.w) { l.w = l.el.offsetWidth; l.h = l.el.offsetHeight; }
    for (const { el, label, w, h } of all) {
      const i = label.item;
      const top = label.kind === 'giant' ? peakHeight(this.map.likes[i]) + 1.6
        : label.kind === 'beacon' ? -0.4 : label.kind === 'place' ? 8.6 : 2.5;
      v.set(this.x[i], (label.kind === 'giant' ? 0 : this.h[i]) + top, this.z[i]).project(this.camera);
      const py = (0.5 - v.y * 0.5) * this.H;
      let px = (v.x * 0.5 + 0.5) * this.W;
      // What the reader asked about stays readable at the edge; scenery does not need to.
      const own = label.kind === 'place' || label.kind === 'beacon', left = this.free.x * this.W;
      if (own && px > left - 60 && px < this.W + 20) px = Math.min(this.W - w / 2 - 6, Math.max(left + w / 2 + 6, px));
      const y = label.kind === 'beacon' ? py + 4 : py - h;
      const box = [px - w / 2 - 3, y - 2, px + w / 2 + 3, y + h + 2];
      const fade = label.kind === 'place' ? this.placeFade.get(i)?.now ?? 0 : label.kind === 'beacon' ? this.beaconFade.get(i)?.now ?? 0 : 1;
      const off = px - w / 2 < left - (own ? 1 : 0) || px > this.W || py < 20 || py > this.H || fade < 0.6
        || (label.kind === 'giant' && busy && this.map.likes[i] < 420)
        || taken.some(t => box[0] < t[2] && box[2] > t[0] && box[1] < t[3] && box[3] > t[1]);
      el.style.opacity = off ? '0' : '1';
      el.style.transform = `translate(${(px - w / 2).toFixed(1)}px, ${y.toFixed(1)}px)`;
      if (!off) taken.push(box);
      if (label.kind !== 'region') el.toggleAttribute('data-focus', this.focus === i);
    }
  }

  /* ---------------------------------------------------------------- state */

  show(view: View) {
    const lit = new Set(view.lit), stands = new Set([...view.lit, ...(view.out ?? [])]);
    const places = new Map(view.places.map(p => [p.item, p]));
    const point = (m: Map<number, Fade>, keep: { has(k: number): boolean }, wait: number) => {
      for (const [k, f] of m) if (!keep.has(k)) { f.to = 0; f.wait = 0; }
      let i = 0;
      return (k: number) => {
        const f = m.get(k);
        if (f) { f.to = 1; return; }
        m.set(k, { now: this.opt.still ? 1 : 0, to: 1, wait: wait + i++ * 0.07 });
      };
    };
    const addFire = point(this.fireFade, lit, 0.2), addBeacon = point(this.beaconFade, stands, 0);
    lit.forEach(addFire);
    stands.forEach(k => { addBeacon(k); this.addLabel({ key: `beacon-${k}`, kind: 'beacon', text: this.map.names[k], item: k }); });
    const addPlace = point(this.placeFade, places, 0.75);
    places.forEach((_, k) => { addPlace(k); this.addLabel({ key: `place-${k}`, kind: 'place', text: this.map.names[k], item: k }); });

    const wanted = new Map<string, { from: number; to_: number; weight: number }>();
    const strongest = Math.max(1e-6, ...view.places.flatMap(p => p.support.map(s => s.weight)));
    for (const p of view.places) for (const s of p.support)
      if (lit.has(s.item_idx)) wanted.set(`${s.item_idx}-${p.item}`, { from: s.item_idx, to_: p.item, weight: s.weight / strongest });
    for (const [k, f] of this.beamFade) if (!wanted.has(k)) { f.to = 0; f.wait = 0; }
    let i = 0;
    for (const [k, b] of wanted) {
      const f = this.beamFade.get(k);
      if (f) { f.to = 1; f.weight = b.weight; }
      else this.beamFade.set(k, { ...b, now: this.opt.still ? 1 : 0, to: 1, wait: 0.3 + i++ * 0.025 });
    }
    this.focus = view.focus ?? null;
    if (this.opt.still) this.settle();
    this.wake();
  }

  setFocus(item: number | null) { if (this.focus !== item) { this.focus = item; this.wake(0.1); } }

  /** Finish every fade at once, for reduced motion. */
  private settle() {
    for (const m of [this.beaconFade, this.fireFade, this.placeFade, this.beamFade] as Array<Map<unknown, Fade>>)
      for (const f of m.values()) f.now = f.to;
  }

  setAmbient(on: boolean) { this.ambient = on; this.wake(); }

  /* --------------------------------------------------------------- camera */

  /** Keep the subject inside this part of the canvas, given in CSS pixels. */
  setFree(left: number, top: number, right: number, bottom: number) {
    this.free = { x: left / this.W, y: top / this.H, w: Math.max(0.2, (right - left) / this.W), h: Math.max(0.2, (bottom - top) / this.H) };
    this.resize();
    this.wake();
  }

  private moveTo(x: number, z: number, dist: number, now = false) {
    const l = this.look;
    l.x.to = x; l.z.to = z; l.dist.to = dist;
    if (now || this.opt.still) for (const g of [l.x, l.z, l.dist, l.yaw, l.tilt]) { g.x = g.to; g.v = 0; }
    this.wake();
  }

  /** Come down out of the fog onto the map. Any input simply takes over from here. */
  arrive() {
    this.frameAll(true);
    if (this.opt.still) return;
    const l = this.look;
    l.dist.x = l.dist.to * 1.45; l.tilt.x = 1.3; l.yaw.x = -0.5; this.haze.x = 1.9;
    for (const g of [l.dist, l.tilt, l.yaw, this.haze]) { g.v = 0; g.time = 1.5; }
    setTimeout(() => { for (const g of [l.dist, l.tilt, l.yaw, this.haze]) g.time = 0.45; }, 3200);
    this.wake();
  }

  /** Fly down to one place, steep enough to look over any mountain in front of it. */
  visit(item: number) {
    this.look.tilt.to = 1.02;
    this.moveTo(this.x[item], this.z[item] - 3.5, this.fit(30, 27));
    this.setFocus(item);
  }

  /** Camera angle for a step of the story. */
  angle(yaw: number, tilt: number) { this.look.yaw.to = yaw; this.look.tilt.to = tilt; this.wake(); }

  /** The whole map. */
  frameAll(now = false) {
    this.look.yaw.to = 0; this.look.tilt.to = 0.86;
    this.moveTo(this.bounds.x + this.bounds.z / 2, this.bounds.y + this.bounds.w / 2, this.fit(this.bounds.z - 26, this.bounds.w - 26), now);
  }

  /** Everything the current answer touches. */
  frameItems(items: number[]) {
    if (!items.length) return this.frameAll();
    const xs = items.map(i => this.x[i]), zs = items.map(i => this.z[i]);
    const [x0, x1, z0, z1] = [Math.min(...xs), Math.max(...xs), Math.min(...zs), Math.max(...zs)];
    this.moveTo((x0 + x1) / 2, (z0 + z1) / 2, this.fit(Math.max(x1 - x0, 42) + 18, Math.max(z1 - z0, 28) + 24));
  }

  private fit(w: number, d: number): number {
    const t = Math.tan(this.camera.fov * Math.PI / 360);
    return Math.min(260, Math.max(w / (2 * t * this.camera.aspect * this.free.w), d * 0.8 / (2 * t * this.free.h)));
  }

  zoom(by: number) { this.look.dist.to = Math.min(235, Math.max(38, this.look.dist.to * by)); this.wake(); }
  turn(by: number) { this.look.yaw.to += by; this.wake(); }

  private aim() {
    const { x, z, dist, yaw, tilt } = this.look;
    const up = Math.sin(tilt.x) * dist.x, out = Math.cos(tilt.x) * dist.x;
    this.camera.position.set(x.x + Math.sin(yaw.x) * out, up, z.x + Math.cos(yaw.x) * out);
    this.camera.lookAt(x.x, 0, z.x);
    this.camera.updateMatrixWorld();
  }

  /* ---------------------------------------------------------------- input */

  private listen() {
    const c = this.canvas;
    const on = <K extends keyof HTMLElementEventMap>(t: EventTarget, k: K | string, f: (e: never) => void, o?: AddEventListenerOptions) => {
      t.addEventListener(k, f as EventListener, o);
    };
    let drag: { x: number; y: number; moved: number; id: number } | null = null;
    on(c, 'pointerdown', (e: PointerEvent) => { drag = { x: e.clientX, y: e.clientY, moved: 0, id: e.pointerId }; });
    on(c, 'pointermove', (e: PointerEvent) => {
      if (drag && e.buttons) {
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        drag.moved += Math.abs(dx) + Math.abs(dy); drag.x = e.clientX; drag.y = e.clientY;
        if (drag.moved > 5) {
          if (!c.hasPointerCapture(drag.id)) c.setPointerCapture(drag.id);
          this.look.yaw.to -= dx * 0.0045;
          if (e.pointerType === 'mouse') this.look.tilt.to = Math.min(1.25, Math.max(0.45, this.look.tilt.to + dy * 0.003));
          this.opt.onHover(null, 0, 0);
          this.wake();
        }
        return;
      }
      if (e.pointerType !== 'mouse') return;
      const i = this.pick(e);
      c.style.cursor = i === null ? 'grab' : 'pointer';
      this.carry(e);
      if (i !== this.hovered) { this.hovered = i; this.wake(); }
      this.opt.onHover(i, e.clientX, e.clientY);
    });
    on(c, 'pointerup', (e: PointerEvent) => {
      if (drag && drag.moved <= 5) { const i = this.pick(e); if (i !== null) this.opt.onPick(i); }
      drag = null;
    });
    on(c, 'pointercancel', () => { drag = null; });
    on(c, 'pointerleave', () => {
      this.hovered = null; this.lantern.on.to = 0; this.wake();
      this.opt.onHover(null, 0, 0);
    });
    // Plain scrolling always scrolls the page. Pinch, or Ctrl with the wheel, zooms the map.
    on(c, 'wheel', (e: WheelEvent) => { if (e.ctrlKey) { e.preventDefault(); this.zoom(Math.exp(e.deltaY * 0.004)); } }, { passive: false });
    const size = new ResizeObserver(() => { this.resize(); this.wake(); });
    size.observe(c);
    const seen = new IntersectionObserver(es => { this.visible = es[es.length - 1].isIntersecting; if (this.visible) this.wake(); });
    seen.observe(c);
    on(c, 'webglcontextrestored', () => this.wake());
    on(document, 'visibilitychange', () => { if (!document.hidden) this.wake(); });
  }

  /** The pointer carries a lantern: fog thins where you look, so the land can be explored by hand. */
  private carry(e: PointerEvent) {
    const box = this.canvas.getBoundingClientRect(), ray = new Raycaster(), hit = new Vector3();
    ray.setFromCamera(new Vector2((e.clientX - box.left) / box.width * 2 - 1, 1 - (e.clientY - box.top) / box.height * 2), this.camera);
    const { x, z, on } = this.lantern;
    if (!ray.ray.intersectPlane(new Plane(new Vector3(0, 1, 0), -1), hit)) { on.to = 0; return; }
    if (on.x < 0.05) { x.x = hit.x; z.x = hit.z; }
    x.to = hit.x; z.to = hit.z; on.to = 1;
    this.wake();
  }

  /** The game under the pointer: a mountain if one is in the way, else the tile. */
  private pick(e: PointerEvent): number | null {
    const box = this.canvas.getBoundingClientRect();
    const p = new Vector2((e.clientX - box.left) / box.width * 2 - 1, 1 - (e.clientY - box.top) / box.height * 2);
    const ray = new Raycaster();
    ray.setFromCamera(p, this.camera);
    let best: number | null = null, depth = Infinity;
    const hit = new Vector3(), foot = new Vector3();
    for (const g of this.map.giants) {
      const h = peakHeight(this.map.likes[g]);
      for (const f of [0.2, 0.45, 0.7]) {
        foot.set(this.x[g], h * f, this.z[g]);
        ray.ray.closestPointToPoint(foot, hit);
        const d = hit.distanceTo(this.camera.position);
        if (hit.distanceTo(foot) < (1.5 + h * 0.2) * (1 - f) + 0.4 && d < depth) { depth = d; best = g; }
      }
    }
    if (best !== null) return best;
    if (!ray.ray.intersectPlane(new Plane(new Vector3(0, 1, 0), -1.2), hit)) return null;
    const [q, r] = cellAt(hit.x, hit.z);
    return this.at.get(q, r) ?? null;
  }

  /* --------------------------------------------------------------- frames */

  private resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    this.W = w; this.H = h;
    this.labelEls.forEach(l => { l.w = 0; });                       // type sizes follow the screen
    const dpr = Math.min(devicePixelRatio || 1, w < 700 ? 1.75 : 2);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h, false);
    this.uniforms.uDot.value = 5.5 * dpr;
    this.uniforms.uView.value.set(w, h);
    this.camera.aspect = w / h;
    const { free: f } = this;
    this.camera.setViewOffset(w, h, (0.5 - f.x - f.w / 2) * w, (0.5 - f.y - f.h / 2) * h, w, h);
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  private wake(seconds = 0.3) {
    this.dirty = true;
    this.busyUntil = Math.max(this.busyUntil, performance.now() + seconds * 1000);
    if (this.built && !this.raf && this.visible && !document.hidden) { this.last = performance.now(); this.raf = requestAnimationFrame(this.frame); }
  }

  private frame = (now: number) => {
    this.raf = 0;
    const gap = (now - this.last) / 1000;
    const moving = this.dirty || now < this.busyUntil;
    // Drifting fog alone needs only 30 frames a second.
    if (!moving && gap < 0.03) { this.raf = requestAnimationFrame(this.frame); return; }
    // A frame can be stamped just before the call that asked for it.
    const dt = Math.min(Math.max(gap, 0), 0.05);
    this.last = now;
    this.dirty = false;
    const drift = this.ambient && !this.opt.still;
    if (drift) this.clock += dt;

    let busy = false;
    for (const g of [...Object.values(this.look), ...Object.values(this.lantern), this.haze]) busy = g.step(dt) || busy;
    if (drift || busy) { this.flock.x.step(dt); this.flock.z.step(dt); }
    busy = this.advance(dt) || busy;
    this.aim();
    this.opt.onTurn?.(this.look.yaw.x);
    this.writeActors();
    if (busy || this.clock === 0) this.writeFog();
    if (drift || this.clock === 0) this.sailBoats();
    this.uniforms.uFlock.value.set(this.flock.x.x, 0, this.flock.z.x);
    this.uniforms.uFog.value = this.haze.x;
    this.uniforms.uTime.value = this.clock;
    this.renderer.render(this.scene, this.camera);
    this.layLabels();
    if (busy) this.dirty = true;
    if ((busy || drift || now < this.busyUntil) && this.visible && !document.hidden) this.raf = requestAnimationFrame(this.frame);
  };

  private advance(dt: number): boolean {
    let busy = false;
    const run = <K>(m: Map<K, Fade>, seconds: number, gone?: (k: K) => void) => {
      for (const [k, f] of m) {
        if (f.wait > 0) { f.wait -= dt; busy = true; continue; }
        if (f.now !== f.to) { f.now = f.to > f.now ? Math.min(1, f.now + dt / seconds) : Math.max(0, f.now - dt / seconds); busy = true; }
        if (f.now === 0 && f.to === 0) { m.delete(k); gone?.(k); }
      }
    };
    run(this.fireFade, 0.45);
    run(this.beaconFade, 0.45, k => this.dropLabel(`beacon-${k}`));
    run(this.beamFade, 0.6);
    for (const [k, f] of this.placeFade) if (f.to === 1 && f.now === 0 && f.wait <= dt && !this.opt.still) {
      this.ripples.push({ item: k, age: -0.25 });
      this.flock.x.to = this.x[k]; this.flock.z.to = this.z[k];
    }
    run(this.placeFade, 0.7, k => this.dropLabel(`place-${k}`));
    for (const r of this.ripples) r.age += dt;
    this.ripples = this.ripples.filter(r => r.age < 1.3);
    if (this.ripples.length) busy = true;
    // The tile under the pointer steps up; the one it left settles back.
    if (this.hovered !== null && !this.raised.has(this.hovered)) this.raised.set(this.hovered, 0);
    for (const [k, v] of this.raised) {
      const to = k === this.hovered ? 1 : 0, next = to > v ? Math.min(1, v + dt / 0.12) : Math.max(0, v - dt / 0.3);
      if (next !== v) busy = true;
      if (next === 0 && to === 0) this.raised.delete(k); else this.raised.set(k, next);
    }
    return busy;
  }

  /** Every reason a tile can stand higher than its data says: a place risen, a ripple, the pointer. */
  private writeLift() {
    for (const k of this.lifted) this.lift.setX(k, 0);
    this.lifted.clear();
    const add = (k: number, v: number) => { this.lift.setX(k, this.lift.getX(k) + v); this.lifted.add(k); };
    for (const [k, f] of this.placeFade) if (!this.giants.has(k)) add(k, ease(f.now) * 3.4);
    for (const [k, v] of this.raised) if (!this.giants.has(k)) add(k, ease(v) * 0.9);
    const R = 8;
    for (const { item, age } of this.ripples) {
      if (age < 0) continue;
      const q0 = this.map.q[item], r0 = this.map.r[item];
      for (let dq = -R; dq <= R; dq++) for (let dr = Math.max(-R, -dq - R); dr <= Math.min(R, -dq + R); dr++) {
        const k = this.at.get(q0 + dq, r0 + dr), d = (Math.abs(dq) + Math.abs(dr) + Math.abs(dq + dr)) / 2;
        const phase = (age * 10 - d) / 2.4;
        if (k !== undefined && d > 0 && phase > 0 && phase < 1) add(k, Math.sin(phase * Math.PI) * 0.85 * (1 - d / (R + 1)));
      }
    }
    this.lift.needsUpdate = true;
  }

  private writeActors() {
    const m = new Matrix4(), turn = new Quaternion(), up = new Vector3(0, 1, 0), one = new Vector3(1, 1, 1), p = new Vector3();
    const show = this.stands.geometry.attributes.aShow as InstancedBufferAttribute;
    const top = new Map<number, number>();
    let n = 0;
    for (const [k, f] of this.beaconFade) {
      if (n === MAX_BEACONS) break;
      const base = this.giants.has(k) ? peakHeight(this.map.likes[k]) * 0.97 : this.h[k];
      top.set(k, base + FIRE + 0.7);
      this.stands.setMatrixAt(n, m.compose(p.set(this.x[k], base, this.z[k]), turn.identity(), one));
      show.setX(n, ease(f.now));
      const burn = this.fireFade.get(k)?.now ?? 0;
      this.flames.setXYZW(n, this.x[k], base + FIRE - 0.35, this.z[k], ease(burn) * (this.focus === k ? 1.3 : 1));
      for (let j = 0; j < PUFFS; j++) {
        this.puffs.setXYZW(n * PUFFS + j, this.x[k], base + FIRE, this.z[k], j / PUFFS);
        this.puffLevel.setX(n * PUFFS + j, f.now < 0.6 || this.opt.still ? 0 : burn > 0.5 ? 1 : 2);
      }
      n++;
    }
    this.stands.count = n;
    (this.fire.geometry as InstancedBufferGeometry).instanceCount = n;
    (this.smoke.geometry as InstancedBufferGeometry).instanceCount = n * PUFFS;
    this.puffs.needsUpdate = this.puffLevel.needsUpdate = true;
    this.stands.instanceMatrix.needsUpdate = show.needsUpdate = this.flames.needsUpdate = true;

    const shown = this.pins[0].geometry.attributes.aShow as InstancedBufferAttribute;
    n = 0;
    for (const [k, f] of this.placeFade) {
      const giant = this.giants.has(k), rise = ease(f.now);
      if (n === MAX_PLACES) continue;
      const base = giant ? peakHeight(this.map.likes[k]) + 1 : this.h[k] + rise * 3.4 + 0.9;
      const bob = this.opt.still ? 0 : Math.sin(this.clock * 1.6 + k) * 0.16;
      // Pins face the reader, leaning back with the camera so the mark stays readable.
      turn.setFromAxisAngle(up, this.look.yaw.x).multiply(this.lean.setFromAxisAngle(this.side, -this.look.tilt.x * 0.8));
      m.compose(p.set(this.x[k], base + bob, this.z[k]), turn, one.setScalar(this.focus === k ? 2.1 : 1.6));
      this.pins.forEach(mesh => mesh.setMatrixAt(n, m));
      shown.setX(n, rise);
      n++;
    }
    one.setScalar(1);
    this.pins.forEach(mesh => { mesh.count = n; mesh.instanceMatrix.needsUpdate = true; });
    shown.needsUpdate = true;
    this.writeLift();

    n = 0;
    for (const f of this.beamFade.values()) {
      if (n === MAX_BEAMS) break;
      const on = this.focus === null || this.focus === f.from || this.focus === f.to_;
      const y0 = top.get(f.from) ?? this.h[f.from] + FIRE;
      const y1 = this.giants.has(f.to_) ? peakHeight(this.map.likes[f.to_]) * 0.9 : this.h[f.to_] + 3.6;
      this.beamFrom.setXYZ(n, this.x[f.from], y0, this.z[f.from]);
      this.beamTo.setXYZ(n, this.x[f.to_], y1, this.z[f.to_]);
      this.beamLook.setXY(n, on ? 2.2 + 5.2 * Math.sqrt(f.weight) : 0.9, ease(f.now));
      n++;
    }
    (this.beams.geometry as InstancedBufferGeometry).instanceCount = n;
    this.beamFrom.needsUpdate = this.beamTo.needsUpdate = this.beamLook.needsUpdate = true;
  }

  /** Clear the fog around lit beacons and revealed places. */
  private writeFog() {
    const { data, w, h, tex } = this.vis;
    const { x: x0, y: z0, z: W, w: H } = this.bounds;
    data.fill(0);
    const clear = (x: number, z: number, r: number, strength: number) => {
      const cx = (x - x0) / W * w, cz = (z - z0) / H * h, rx = r / W * w, rz = r / H * h;
      for (let j = Math.max(0, Math.floor(cz - rz)); j <= Math.min(h - 1, cz + rz); j++)
        for (let i = Math.max(0, Math.floor(cx - rx)); i <= Math.min(w - 1, cx + rx); i++) {
          const d = Math.hypot((i + 0.5 - cx) / rx, (j + 0.5 - cz) / rz);
          if (d < 1) { const v = Math.min(1, (1 - d) * 2.1) * strength * 255; if (v > data[j * w + i]) data[j * w + i] = v; }
        }
    };
    const part = (k: number, r: number, strength: number) => clear(this.x[k], this.z[k], r, strength);
    if (this.lantern.on.x > 0.02) clear(this.lantern.x.x, this.lantern.z.x, 8, this.lantern.on.x * 0.8);
    for (const [k, f] of this.fireFade) part(k, CLEAR, ease(f.now));
    for (const [k, f] of this.placeFade) if (!this.giants.has(k)) part(k, CLEAR, ease(f.now));
    tex.needsUpdate = true;
  }

  /** Hand the map to another page. It keeps its scene and its place. */
  bind(opt: Options) { this.opt = opt; this.ambient = true; this.wake(); }

  /** Clear the table when a page lets go of it. */
  rest() {
    this.hovered = null; this.lantern.on.to = 0;
    this.show({ lit: [], places: [] });
  }

  /** For tests and the speed check. */
  stats() { return { ...this.renderer.info.render, geometries: this.renderer.info.memory.geometries }; }
}
