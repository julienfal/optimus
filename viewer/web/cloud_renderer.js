'use strict';
// Colours shared by the WebGL renderer, the software fallback, the live views and the minimap.
// Classes: 0 undetermined, 1 ground, 2 static, 3 dynamic.
// Bright red only means "moving now": the dynamic labels kept in the map (the
// trace of something that has passed) are drawn in a dim red.
const CLASS_RGB = [[74, 82, 92], [34, 82, 74], [190, 199, 210], [255, 77, 94]];
const TRACE_RGB = [86, 38, 46];
const HEIGHT_RGB = [[30, 44, 88], [36, 118, 150], [118, 198, 168], [244, 240, 212]];
const ACCENT = '#ff4d5e';
// Traversability classes of the exploration map: 1 free, 2 too close to an
// obstacle, 3 obstacle, 4 too steep, 5 frontier (free, next to the unknown), 6 free
// under something higher than the robot, 7 free over something it rolls over.
const TRAVERSE_RGB = [[0, 0, 0], [30, 70, 80], [56, 60, 72], [198, 205, 214], [216, 148, 66],
                      [140, 228, 240], [104, 88, 178], [96, 128, 62]];

// Heat of the ground in the exploration view (app.js: warmMesh). A free cell that carries
// one is drawn as class HEAT_BASE + level, a cell too close to an obstacle as
// HEAT_BASE + HEAT_LEVELS + level: level 0 for ground a robot is looking at, the last
// one for ground nobody has looked at for long. From the blue of what has just been seen
// to a dark wine red: dark enough for the obstacles and the frontiers to stay on top.
const HEAT_BASE = 8, HEAT_LEVELS = 32;
const HEAT_RGB = [[40, 112, 188], [66, 84, 168], [112, 60, 132], [132, 46, 64]];
function heatRGB(t) {
  const x = Math.max(0, Math.min(1, t)) * 3, i = Math.min(2, Math.floor(x)), w = x - i;
  return HEAT_RGB[i].map((v, k) => v * (1 - w) + HEAT_RGB[i + 1][k] * w);
}
// The colour of a class of the exploration map, heat included.
function traverseRGB(kind) {
  if (kind < HEAT_BASE) return TRAVERSE_RGB[kind] || TRAVERSE_RGB[1];
  const close = kind >= HEAT_BASE + HEAT_LEVELS, level = kind - HEAT_BASE - (close ? HEAT_LEVELS : 0);
  const warm = heatRGB(level / (HEAT_LEVELS - 1));
  return close ? warm.map((v, k) => (v + TRAVERSE_RGB[2][k]) / 2) : warm;
}

function hexRGB(hex) { return hex.match(/[a-f\d]{2}/gi).map(v => parseInt(v, 16)); }

function heightColor(t) {
  const x = Math.max(0, Math.min(1, t)) * 3, i = Math.min(2, Math.floor(x)), w = x - i;
  return HEIGHT_RGB[i].map((v, k) => v * (1 - w) + HEIGHT_RGB[i + 1][k] * w);
}

// A camera colour packed in one float: red × 65536 + green × 256 + blue.
function unpackRGB(value) { return [value >> 16 & 255, value >> 8 & 255, value & 255]; }
const DIM_RGB = [54, 59, 68];   // the map under the camera colours

// mode: 0 classes, 1 elevation, 2 robot, 3 dimmed (under the camera colours).
// trace: map layer (dynamic = past motion).
function cloudColor(label, z, robot, options, trace = false) {
  if (options.mode === 3) return DIM_RGB;
  if (options.mode === 1) return heightColor((z - options.low) / Math.max(.01, options.high - options.low));
  if (options.mode === 2) return label === 1 ? robot.map(v => v * .4) : robot;
  if (label === 3 && trace) return TRACE_RGB;
  return CLASS_RGB[label] || CLASS_RGB[0];
}

// Hillshaded terrain mesh from elevation rows [ix, iy, ground, top]: two triangles
// per known cell, corner heights averaged over the neighbouring cells.
// Output: x, y, z, shade per vertex (6 vertices per cell). With `classes`, the
// fourth value of a row is a traversability class, packed with the shade as
// class + 0.01 + 0.98 × shade (constant over each triangle).
function terrainMesh(rows, cell, classes = false) {
  const key = (x, y) => (x + 32768) * 65536 + (y + 32768);
  const ground = new Map(), kind = new Map();
  for (let i = 0; i < rows.length; i += 4) if (rows[i + 2] === rows[i + 2]) {
    ground.set(key(rows[i], rows[i + 1]), rows[i + 2]);
    if (classes) kind.set(key(rows[i], rows[i + 1]), rows[i + 3]);
  }
  const corner = (x, y) => {
    let sum = 0, n = 0;
    for (const k of [key(x - 1, y - 1), key(x, y - 1), key(x - 1, y), key(x, y)]) {
      const z = ground.get(k);
      if (z !== undefined) { sum += z; n++; }
    }
    return sum / n;
  };
  const mesh = new Float32Array(ground.size * 24);
  // Light from the north-west, 45° high; relief exaggerated ×2 for the shading only.
  const L = [-.5, .5, .7071];
  let o = 0;
  const shade = (a, b, c) => {
    const u = [b[0] - a[0], b[1] - a[1], (b[2] - a[2]) * 2], v = [c[0] - a[0], c[1] - a[1], (c[2] - a[2]) * 2];
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const length = Math.hypot(...n) || 1;
    return Math.max(0, (n[0] * L[0] + n[1] * L[1] + n[2] * L[2]) / length * Math.sign(n[2] || 1));
  };
  const put = (p, s) => { mesh[o++] = p[0]; mesh[o++] = p[1]; mesh[o++] = p[2]; mesh[o++] = s; };
  for (const k of ground.keys()) {
    const x = Math.floor(k / 65536) - 32768, y = k % 65536 - 32768;
    const a = [x * cell, y * cell, corner(x, y)], b = [(x + 1) * cell, y * cell, corner(x + 1, y)];
    const c = [(x + 1) * cell, (y + 1) * cell, corner(x + 1, y + 1)], d = [x * cell, (y + 1) * cell, corner(x, y + 1)];
    let s1 = shade(a, b, c), s2 = shade(a, c, d);
    if (classes) { const base = kind.get(k) + .01; s1 = base + .98 * Math.min(1, s1); s2 = base + .98 * Math.min(1, s2); }
    put(a, s1); put(b, s1); put(c, s1); put(a, s2); put(c, s2); put(d, s2);
  }
  return mesh;
}

class CloudRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext('webgl', {alpha: true, antialias: true, premultipliedAlpha: false});
    this.buffers = new Map();
    if (!this.gl) return;
    const gl = this.gl;
    this.derivatives = Boolean(gl.getExtension('OES_standard_derivatives'));
    const camera = `
      uniform vec3 uCenter, uRight, uUp, uDepth;
      uniform vec2 uScale;
      uniform float uFar;
      vec4 place(vec3 world, out float fog) {
        vec3 p = world - uCenter;
        // Depth cue: what lies far from the viewer fades into the background.
        fog = clamp(.5 - dot(p, uDepth) / uFar, 0., 1.);
        return vec4(dot(p, uRight) * uScale.x, dot(p, uUp) * uScale.y, -dot(p, uDepth) / 10000., 1.);
      }
      vec3 ramp(float z, vec2 range, vec3 stops[4]) {
        float t = clamp((z - range.x) / max(.01, range.y - range.x), 0., 1.) * 3.;
        return t < 1. ? mix(stops[0], stops[1], t) : t < 2. ? mix(stops[1], stops[2], t - 1.) : mix(stops[2], stops[3], t - 2.);
      }`;
    const vertex = `
      attribute vec4 aPoint;
      uniform vec3 uRobot, uClass[4], uRamp[4], uTraceColor;
      uniform vec2 uHeight;
      uniform vec4 uHide;
      uniform float uSize, uMode, uLive, uTrace, uNoTrace, uPacked;
      varying vec3 vColor;
      ${camera}
      void main() {
        float fog;
        gl_Position = place(aPoint.xyz, fog);
        if (uPacked > .5) {
          // A point painted by the camera: its colour travels in the fourth value.
          float r = floor(aPoint.w / 65536.), g = floor((aPoint.w - r * 65536.) / 256.);
          vColor = vec3(r, g, aPoint.w - r * 65536. - g * 256.) / 255. * (1. - .3 * fog);
          gl_PointSize = uSize;
          return;
        }
        int label = int(aPoint.w + .5);
        bool moving = label == 3 && uTrace < .5;
        gl_PointSize = uSize * (moving && uMode < .5 ? 1.7 : 1.);
        float hidden = label == 0 ? uHide.x : label == 1 ? uHide.y : label == 2 ? uHide.z : uHide.w;
        if (hidden > .5 || (label == 3 && uTrace > .5 && uNoTrace > .5)) gl_Position = vec4(2., 2., 2., 1.);
        if (uMode > 2.5) {
          vColor = vec3(${DIM_RGB.map(v => (v / 255).toFixed(3)).join(', ')});
        } else if (uMode < .5) {
          vColor = label == 1 ? uClass[1] : label == 2 ? uClass[2] : label == 3 ? (moving ? uClass[3] : uTraceColor) : uClass[0];
        } else if (uMode > 1.5) {
          vColor = label == 1 ? uRobot * .4 : uRobot;
        } else {
          vColor = ramp(aPoint.z, uHeight, uRamp);
        }
        if (!moving) vColor = mix(vColor, vec3(1.), uLive) * (1. - .6 * fog);
      }`;
    const fragment = `precision mediump float;
      varying vec3 vColor; uniform float uAlpha, uRound;
      void main() {
        vec2 d = gl_PointCoord - .5;
        if (uRound > .5 && dot(d, d) > .25) discard;
        gl_FragColor = vec4(vColor, uAlpha);
      }`;
    const terrainVertex = `
      attribute vec4 aVertex;
      varying float vZ, vShade, vFog;
      ${camera}
      void main() {
        gl_Position = place(aVertex.xyz, vFog);
        gl_Position.z += .0004;   // just behind the points lying on it
        vZ = aVertex.z; vShade = aVertex.w;
      }`;
    // highp where the device has it: a class up to 71 and the shade share one number.
    const terrainFragment = `${this.derivatives ? '#extension GL_OES_standard_derivatives : enable\n' : ''}
      #ifdef GL_FRAGMENT_PRECISION_HIGH
      precision highp float;
      #else
      precision mediump float;
      #endif
      varying float vZ, vShade, vFog;
      uniform vec3 uRamp[4], uTraverse[8], uHeat[4];
      uniform vec2 uHeight;
      uniform float uContour, uKind;
      vec3 ramp(float z, vec2 range) {
        float t = clamp((z - range.x) / max(.01, range.y - range.x), 0., 1.) * 3.;
        return t < 1. ? mix(uRamp[0], uRamp[1], t) : t < 2. ? mix(uRamp[1], uRamp[2], t - 1.) : mix(uRamp[2], uRamp[3], t - 2.);
      }
      void main() {
        if (uKind > .5) {
          // Exploration map: one colour per traversability class, lit by the relief.
          float cls = floor(vShade + .001), shade = clamp((vShade - cls - .01) / .98, 0., 1.);
          vec3 c;
          if (cls > ${HEAT_BASE - .5}) {
            // Free ground with its heat: the floor itself takes the colour, nothing is laid over the map.
            float close = step(${HEAT_BASE + HEAT_LEVELS - .5}, cls);
            float t = (cls - ${HEAT_BASE}. - ${HEAT_LEVELS}. * close) / ${HEAT_LEVELS - 1}. * 3.;
            c = t < 1. ? mix(uHeat[0], uHeat[1], t) : t < 2. ? mix(uHeat[1], uHeat[2], t - 1.) : mix(uHeat[2], uHeat[3], t - 2.);
            c = mix(c, uTraverse[2], .5 * close);
            cls = 1.;
          } else {
            c = cls < 1.5 ? uTraverse[1] : cls < 2.5 ? uTraverse[2] : cls < 3.5 ? uTraverse[3] : cls < 4.5 ? uTraverse[4]
              : cls < 5.5 ? uTraverse[5] : cls < 6.5 ? uTraverse[6] : uTraverse[7];
          }
          bool frontier = cls > 4.5 && cls < 5.5;
          float light = frontier ? 1. : .55 + .6 * shade;
          gl_FragColor = vec4(c * light * (1. - (frontier ? .25 : .6) * vFog), 1.);
          return;
        }
        vec3 color = ramp(vZ, uHeight) * (.38 + .78 * vShade);
        ${this.derivatives ? `
        // Contour lines every uContour metres, a stronger one every five.
        float level = vZ / uContour, width = fwidth(level);
        float line = 1. - smoothstep(0., 1.2 * width, abs(fract(level + .5) - .5));
        float major = 1. - smoothstep(0., 1.2 * width, abs(fract(level / 5. + .5) - .5) * 5.);
        color = mix(color, vec3(1.), .16 * line + .22 * major);` : ''}
        gl_FragColor = vec4(color * (1. - .6 * vFog), 1.);
      }`;
    const compile = (type, source) => {
      const shader = gl.createShader(type); gl.shaderSource(shader, source); gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      return shader;
    };
    const link = (vs, fs, names) => {
      const program = gl.createProgram();
      gl.attachShader(program, compile(gl.VERTEX_SHADER, vs));
      gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
      const uniforms = {};
      for (const name of names) uniforms[name] = gl.getUniformLocation(program, 'u' + name);
      return {program, uniforms};
    };
    const common = ['Center', 'Right', 'Up', 'Depth', 'Scale', 'Far', 'Height', 'Ramp'];
    this.points = link(vertex, fragment, [...common, 'Robot', 'Class', 'TraceColor', 'Hide', 'Size', 'Mode',
      'Live', 'Trace', 'NoTrace', 'Packed', 'Alpha', 'Round']);
    this.points.attribute = gl.getAttribLocation(this.points.program, 'aPoint');
    this.terrain = link(terrainVertex, terrainFragment, [...common, 'Contour', 'Kind', 'Traverse', 'Heat']);
    this.terrain.attribute = gl.getAttribLocation(this.terrain.program, 'aVertex');
  }

  camera(u, options) {
    const gl = this.gl, flat = list => new Float32Array(list.flat().map(v => v / 255));
    gl.uniform3fv(u.Center, options.center); gl.uniform3fv(u.Right, options.right);
    gl.uniform3fv(u.Up, options.up); gl.uniform3fv(u.Depth, options.depth);
    gl.uniform2f(u.Scale, options.zoom * 2 / options.width, options.zoom * 2 / options.height);
    gl.uniform1f(u.Far, options.far);
    gl.uniform2f(u.Height, options.low, options.high);
    gl.uniform3fv(u.Ramp, flat(HEIGHT_RGB));
  }

  // Drop every buffer: the robots they belonged to are gone (change of scene).
  forget() {
    if (!this.gl) return;
    for (const buffer of this.buffers.values()) this.gl.deleteBuffer(buffer.handle);
    this.buffers.clear();
  }

  bind(key, data, attribute) {
    const gl = this.gl;
    let buffer = this.buffers.get(key);
    if (!buffer) { buffer = {handle: gl.createBuffer(), data: null}; this.buffers.set(key, buffer); }
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer.handle);
    if (buffer.data !== data) { gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW); buffer.data = data; }
    gl.enableVertexAttribArray(attribute); gl.vertexAttribPointer(attribute, 4, gl.FLOAT, false, 16, 0);
  }

  // layers: [{key, data, robot (rgb 0-255), live, alpha, packed}]; terrains: [{key, mesh, classes}]
  draw(layers, options, terrains = []) {
    const gl = this.gl;
    if (!gl) return false;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const w = Math.round(options.width * ratio), h = Math.round(options.height * ratio);
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    if (terrains.length) {
      const t = this.terrain;
      gl.useProgram(t.program); this.camera(t.uniforms, options);
      gl.uniform1f(t.uniforms.Contour, options.contour);
      gl.uniform3fv(t.uniforms.Traverse, new Float32Array(TRAVERSE_RGB.flat().map(v => v / 255)));
      gl.uniform3fv(t.uniforms.Heat, new Float32Array(HEAT_RGB.flat().map(v => v / 255)));
      for (const terrain of terrains) {
        if (!terrain.mesh?.length) continue;
        gl.uniform1f(t.uniforms.Kind, terrain.classes ? 1 : 0);
        this.bind(terrain.key, terrain.mesh, t.attribute);
        gl.drawArrays(gl.TRIANGLES, 0, terrain.mesh.length / 4);
      }
    }
    const p = this.points, u = p.uniforms;
    gl.useProgram(p.program); this.camera(u, options);
    const flat = list => new Float32Array(list.flat().map(v => v / 255));
    gl.uniform3fv(u.Class, flat(CLASS_RGB)); gl.uniform3fv(u.TraceColor, flat([TRACE_RGB]));
    gl.uniform4fv(u.Hide, options.hide.map(Number)); gl.uniform1f(u.Mode, options.mode);
    gl.uniform1f(u.NoTrace, options.noTrace ? 1 : 0);
    for (const layer of layers) {
      if (!layer.data?.length) continue;
      this.bind(layer.key, layer.data, p.attribute);
      const size = (layer.packed ? 2.3 : layer.live ? 2.4 : 1.7) * ratio;
      gl.uniform1f(u.Packed, layer.packed ? 1 : 0);
      gl.uniform3fv(u.Robot, layer.robot.map(v => v / 255));
      gl.uniform1f(u.Live, layer.live ? .18 : 0); gl.uniform1f(u.Trace, layer.live ? 0 : 1);
      gl.uniform1f(u.Alpha, layer.alpha);
      gl.uniform1f(u.Size, size); gl.uniform1f(u.Round, size >= 3 ? 1 : 0);
      gl.drawArrays(gl.POINTS, 0, layer.data.length / 4);
    }
    return true;
  }
}
