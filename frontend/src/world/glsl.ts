/**
 * Shader pieces shared by everything in the scene.
 *
 * Nothing here simulates light. Surfaces take one of three flat tones, shade is
 * hatched, and fog is a screen of snow-coloured dots printed over the top. A dot
 * grows with fog density until neighbours merge, the way a halftone does.
 */
export const FOG = /* glsl */ `
  uniform sampler2D uVis;
  uniform vec4 uMap;        // min x, min z, width, depth
  uniform float uTime, uDot, uFog;
  uniform vec3 uSnow, uInk;

  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
  }

  float fogAt(vec3 w) {
    float clear = texture2D(uVis, (w.xz - uMap.xy) / uMap.zw).r;
    float drift = noise(w.xz * 0.07 + vec2(uTime * 0.05, uTime * 0.02)) * 0.65
                + noise(w.xz * 0.19 - vec2(uTime * 0.04, 0.0)) * 0.35;
    // Banks and gaps: thick enough to hide places, open enough to show the land.
    float bank = smoothstep(0.22, 0.72, drift);
    float top = 3.4 + drift * 4.4;
    float d = smoothstep(top, top - 5.0, w.y) * mix(0.3, 0.92, bank);
    return clamp(d * uFog, 0.0, 1.0) * (1.0 - clear);
  }

  float dots(float amount) {
    vec2 p = mat2(0.927, 0.375, -0.375, 0.927) * gl_FragCoord.xy / uDot;
    float r = length(fract(p) - 0.5);
    float size = sqrt(amount) * 0.76;
    float aa = 0.9 / uDot;
    return amount < 0.012 ? 0.0 : 1.0 - smoothstep(size - aa, size + aa, r);
  }

  vec3 printFog(vec3 col, vec3 w) { return mix(col, uSnow, dots(fogAt(w))); }

  float hatch(float spacing) {
    float v = fract((gl_FragCoord.x + gl_FragCoord.y) / (uDot * spacing));
    return 1.0 - smoothstep(0.26, 0.34, abs(v - 0.5) * 2.0);
  }
`;

/* ------------------------------------------------------------------ land */

export const TILE_VERT = /* glsl */ `
  attribute vec3 aInk;
  attribute float aRegion, aHeight, aLift;
  varying vec3 vWorld, vInk, vNormal2;
  varying vec2 vLocal;
  varying float vRegion, vLift;
  void main() {
    vec3 p = position;
    float h = aHeight + aLift;
    p.y = (p.y + 0.5) * (h + 1.2) - 1.2;
    vec4 w = instanceMatrix * vec4(p, 1.0);
    vWorld = w.xyz; vInk = aInk; vLocal = position.xz; vRegion = aRegion; vLift = aLift;
    vNormal2 = normal;
    gl_Position = projectionMatrix * viewMatrix * w;
  }
`;

export const TILE_FRAG = /* glsl */ `
  ${FOG}
  varying vec3 vWorld, vInk, vNormal2;
  varying vec2 vLocal;
  varying float vRegion, vLift;

  // A different mark for each region, so colour is never the only cue.
  float mark(float region, vec2 p) {
    float k = mod(region, 5.0);
    if (k < 0.5) return step(0.86, fract((p.x + p.y) * 1.1));
    if (k < 1.5) return step(length(fract(p * 1.25) - 0.5), 0.13);
    if (k < 2.5) return step(0.88, fract(p.y * 1.3 + 0.16 * sin(p.x * 3.0)));
    if (k < 3.5) return step(0.9, fract((p.x - p.y) * 1.0));
    vec2 c = abs(fract(p * 0.9) - 0.5);
    return step(min(c.x, c.y), 0.05) * step(max(c.x, c.y), 0.2);
  }

  void main() {
    vec3 col = vInk;
    if (vNormal2.y > 0.5) {
      col = mix(col, uInk, mark(vRegion, vWorld.xz) * 0.16);
      vec2 a = abs(vLocal);
      float edge = 0.866 - max(dot(a, vec2(0.866, 0.5)), a.x);
      float px = fwidth(edge);
      col = mix(col, uInk, (1.0 - smoothstep(px * 0.5, px * 1.6, edge)) * 0.34);
      col = mix(col, uSnow, min(vLift, 1.0) * 0.2);
    } else {
      float side = dot(normalize(vNormal2), normalize(vec3(-0.7, 0.0, 0.7)));
      col = mix(col, uInk, side > 0.2 ? 0.2 : 0.42);
    }
    gl_FragColor = vec4(printFog(col, vWorld), 1.0);
  }
`;

/* ------------------------------------------- mountains, props, beacons */

export const SOLID_VERT = /* glsl */ `
  attribute vec3 color;
  attribute float aShow;
  uniform float uOutline;
  varying vec3 vWorld, vInk;
  varying float vUp;
  void main() {
    float show = 1.0;
    #ifdef SHOW
      show = aShow;
    #endif
    vec4 w = modelMatrix * instanceMatrix * vec4(position * vec3(show), 1.0);
    vec3 n = normalize(mat3(modelMatrix * instanceMatrix) * normal);
    w.xyz += n * uOutline * step(0.02, show);
    vWorld = w.xyz; vInk = color; vUp = position.y;
    gl_Position = projectionMatrix * viewMatrix * w;
  }
`;

export const SOLID_FRAG = /* glsl */ `
  ${FOG}
  uniform float uOutline;
  varying vec3 vWorld, vInk;
  varying float vUp;
  void main() {
    if (uOutline > 0.0) { gl_FragColor = vec4(printFog(uInk, vWorld), 1.0); return; }
    vec3 n = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
    float light = dot(n, normalize(vec3(-0.55, 0.75, 0.45)));
    vec3 col = vInk;
    #ifdef MOUNTAIN
      float jag = noise(vWorld.xz * 2.3) * 0.16 + noise(vWorld.xz * 5.1) * 0.06;
      col = vUp + jag > 0.66 ? uSnow : col;
    #endif
    #ifdef FLAT
      gl_FragColor = vec4(abs(n.y) > 0.75 || abs(light) < 0.12 ? mix(col, uInk, 0.35) : col, 1.0); return;
    #endif
    if (light < 0.42) col = mix(col, uInk, 0.14);
    if (light < 0.12) col = mix(col, uInk, 0.2 + 0.42 * hatch(1.0));
    gl_FragColor = vec4(printFog(col, vWorld), 1.0);
  }
`;

/* ------------------------------------------------------------------ sea */

export const SEA_VERT = /* glsl */ `
  varying vec3 vWorld;
  void main() {
    vec4 w = modelMatrix * vec4(position, 1.0);
    vWorld = w.xyz;
    gl_Position = projectionMatrix * viewMatrix * w;
  }
`;

export const SEA_FRAG = /* glsl */ `
  ${FOG}
  uniform sampler2D uShore;
  uniform vec3 uMist;
  varying vec3 vWorld;
  void main() {
    vec2 uv = (vWorld.xz - uMap.xy) / uMap.zw;
    vec2 inside = step(vec2(0.0), uv) * step(uv, vec2(1.0));
    float far = texture2D(uShore, clamp(uv, 0.0, 1.0)).r * 16.0;
    // Shore lines, spaced wider with distance, as engraved charts draw them.
    float v = pow(max(far, 0.0), 0.72) * 1.5 - uTime * 0.045;
    float w = fwidth(v);
    float line = 1.0 - smoothstep(w * 0.6, w * 1.7, abs(fract(v) - 0.5));
    float fade = (1.0 - smoothstep(1.0, 11.0, far)) * inside.x * inside.y;
    vec3 col = mix(uMist, uInk, line * fade * 0.42);
    gl_FragColor = vec4(col, 1.0);
  }
`;

/* ---------------------------------------------------------------- beams */

export const BEAM_VERT = /* glsl */ `
  attribute vec3 aFrom, aTo;
  attribute vec2 aBeam;     // width, progress
  varying vec2 vUv;
  varying float vLen, vProgress;
  uniform vec2 uView;
  vec3 along(float t) {
    vec3 p = mix(aFrom, aTo, t);
    p.y += sin(t * 3.14159) * length(aTo - aFrom) * 0.1;
    return p;
  }
  void main() {
    float t = uv.x;
    vec4 a = projectionMatrix * viewMatrix * vec4(along(t), 1.0);
    vec4 b = projectionMatrix * viewMatrix * vec4(along(min(t + 0.02, 1.0) - (t > 0.98 ? 0.02 : 0.0)), 1.0);
    vec4 c = t > 0.98 ? a : b;
    vec4 d = t > 0.98 ? b : a;
    vec2 dir = normalize((c.xy / c.w - d.xy / d.w) * uView + 1e-6);
    float px = aBeam.x * (1.0 + 0.0 * t);
    a.xy += vec2(-dir.y, dir.x) * (uv.y - 0.5) * px * 2.0 / uView * a.w;
    vUv = uv; vProgress = aBeam.y; vLen = length(aTo - aFrom);
    gl_Position = a;
  }
`;

export const BEAM_FRAG = /* glsl */ `
  uniform vec3 uSun, uSignal, uInk;
  uniform float uTime;
  varying vec2 vUv;
  varying float vLen, vProgress;
  void main() {
    if (vUv.x > vProgress || vProgress < 0.01) discard;
    float across = abs(vUv.y - 0.5) * 2.0;
    float aa = fwidth(across);
    vec3 col = mix(uSun, uInk, smoothstep(0.78 - aa, 0.78 + aa, across));
    // Signal dashes run from the beacon to the place, so the direction reads.
    float dash = fract(vUv.x * vLen * 0.32 - uTime * 0.9);
    float core = (1.0 - smoothstep(0.3 - aa, 0.3 + aa, across)) * step(dash, 0.62);
    gl_FragColor = vec4(mix(col, uSignal, core), 1.0);
  }
`;

/* --------------------------------------------------------------- flames */

export const FLAME_VERT = /* glsl */ `
  attribute vec4 aFlame;    // x, y, z, strength
  uniform float uTime;
  varying vec2 vUv;
  varying float vSeed;
  void main() {
    vUv = uv; vSeed = fract(aFlame.x * 0.37 + aFlame.z * 0.71);
    vec4 m = viewMatrix * vec4(aFlame.xyz, 1.0);
    m.xy += (position.xy + vec2(0.0, 0.5)) * vec2(2.3, 3.6) * aFlame.w;
    gl_Position = projectionMatrix * m;
  }
`;

export const FLAME_FRAG = /* glsl */ `
  uniform float uTime;
  uniform vec3 uSun, uSignal, uInk;
  varying vec2 vUv;
  varying float vSeed;
  float shape(vec2 p, float t) {
    p.x += sin(p.y * 7.0 - t * 5.0 + vSeed * 20.0) * 0.09 * p.y;
    float w = 0.34 * pow(max(1.0 - p.y, 0.0), 0.75) * (0.55 + 1.5 * smoothstep(0.0, 0.35, p.y));
    return abs(p.x) - w;
  }
  void main() {
    vec2 p = vec2(vUv.x - 0.5, vUv.y);
    float d = shape(p, uTime), aa = fwidth(d);
    if (d > 0.045) discard;
    vec3 col = d > 0.0 ? uInk : uSignal;
    float inner = shape(vec2(p.x * 1.7, p.y * 1.55 + 0.02), uTime + 0.7);
    col = mix(uSun, col, smoothstep(-aa, aa, inner));
    gl_FragColor = vec4(col, 1.0);
  }
`;
