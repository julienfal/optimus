'use strict';
const $ = id => document.getElementById(id);
const canvas = $('map'), ctx = canvas.getContext('2d');
let renderer;
try { renderer = new CloudRenderer($('cloud')); } catch (error) { console.error(error); renderer = null; }

const store = new Map();            // robot id -> state kept between polls
const muted = new Set();            // robots left out of the common map
const hidden = new Set();           // classes not drawn
let robots = [], focus = null;      // focus: the robot being followed, or null for the common map
let selected = null;                // the robot picked to be sent somewhere: the next click on the map is its order
let mode = 'classes', connected = false, framed = false;
let follow = true, aim = null;      // camera: follows the map until the user moves it
let assistantOn = true;             // the voice assistant is served (OPTIMUS_ASSISTANT)
let spectator = false;              // viewing from another machine that is not an operator: nothing to command
let remote = false;                 // viewing from another machine, operator or not: lighter data, asked less often
let scene = null, switching = false; // what the server shows: the 'live' robots or one of the local demos
let sceneList = [];                 // the scenes the server offers: [{id, label, title}]
let mission = null;                 // exploration: tasks, zones, state (from /api/state)
let watch = null;                   // surveillance of a post: perimeter and contacts, when the scene has one
let heat = null, heatLoading = false; // importance of the ground still to identify, when the scene has sectors
let missionRows = null, missionMesh = null, missionVersion = 0, missionLoading = false;
let missionFor = null;              // the robot whose body the exploration map is drawn for
let minimap = null;                 // the raster shown top right, with its screen-to-world mapping
const rasters = {};                 // minimap rasters, rebuilt only when their data changes
let heat = null, heatRequest = null, nextHeatPoll = 0;
let listed = false;                 // robot list shown (click on the title)
try { listed = localStorage.getItem('optimus-robots') === '1'; } catch (error) { /* private browsing */ }
let zoom = 12, center = [0, 0, 0], azimuth = Math.PI / 4, elevation = .7;
let width = 0, height = 0, dragging = null, pending = false;
const LIVE_RADIUS = 15;             // metres shown around a robot in its live view

const fresh = robot => connected && robot.age !== null && robot.age < 3 && !robot.error;
const hasData = robot => Boolean(robot.mapData?.length || robot.scanData?.length);
const shown = () => robots.filter(r => hasData(r) && (focus ? r.id === focus : !muted.has(r.id) && r.aligned));
const number = value => Math.round(value).toLocaleString('fr-FR');

function requestDraw() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => { pending = false; draw(); });
}

// --- Camera ---------------------------------------------------------------
function basis() {
  const c = Math.cos(azimuth), s = Math.sin(azimuth), ce = Math.cos(elevation), se = Math.sin(elevation);
  return {right: [c, -s, 0], up: [s * se, c * se, ce], depth: [-s * ce, -c * ce, se]};
}
function project(point, axes = basis()) {
  const x = point[0] - center[0], y = point[1] - center[1], z = point[2] - center[2];
  return [width / 2 + (x * axes.right[0] + y * axes.right[1] + z * axes.right[2]) * zoom,
          height / 2 - (x * axes.up[0] + y * axes.up[1] + z * axes.up[2]) * zoom];
}
// Where the camera should be to show everything: centre and zoom.
function framing() {
  const sets = shown().map(r => r.mapData?.length ? r.mapData : r.scanData).filter(Boolean);
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  for (const data of sets) for (let i = 0; i < data.length; i += 16) for (let k = 0; k < 3; k++) {
    if (data[i + k] < low[k]) low[k] = data[i + k];
    if (data[i + k] > high[k]) high[k] = data[i + k];
  }
  const corners = sectorCorners();
  for (const point of corners) for (let k = 0; k < 3; k++) { low[k] = Math.min(low[k], point[k]); high[k] = Math.max(high[k], point[k]); }
  if (!Number.isFinite(low[0])) return null;
  const middle = low.map((v, k) => (v + high[k]) / 2), axes = basis();
  let extentX = 4, extentY = 4;
  for (const point of corners) {
    const x = point[0] - middle[0], y = point[1] - middle[1], z = point[2] - middle[2];
    extentX = Math.max(extentX, Math.abs(x * axes.right[0] + y * axes.right[1] + z * axes.right[2]));
    extentY = Math.max(extentY, Math.abs(x * axes.up[0] + y * axes.up[1] + z * axes.up[2]));
  }
  for (const data of sets) for (let i = 0; i < data.length; i += 40) {
    const x = data[i] - middle[0], y = data[i + 1] - middle[1], z = data[i + 2] - middle[2];
    extentX = Math.max(extentX, Math.abs(x * axes.right[0] + y * axes.right[1] + z * axes.right[2]));
    extentY = Math.max(extentY, Math.abs(x * axes.up[0] + y * axes.up[1] + z * axes.up[2]));
  }
  // Room for the robot list on the left and the minimap on the right.
  return {center: middle, zoom: Math.max(.2, Math.min(80, (width - 420) / (extentX * 2.1), (height - 190) / (extentY * 2.1)))};
}
function fit() {
  follow = true; aim = framing();
  if (aim) { center = aim.center.slice(); zoom = aim.zoom; }
  requestDraw();
}
// While nobody has moved the camera, it eases towards the framing of the growing map.
function ease() {
  if (!follow || !aim || focus) return false;
  let far = Math.abs(Math.log(aim.zoom / zoom)) > .004;
  zoom *= Math.pow(aim.zoom / zoom, .1);
  for (let k = 0; k < 3; k++) {
    if (Math.abs(aim.center[k] - center[k]) * zoom > .5) far = true;
    center[k] += (aim.center[k] - center[k]) * .1;
  }
  return far;
}
function heightRange() {
  // The colour scale follows the terrain: objects above it saturate to the light end.
  let low = Infinity, high = -Infinity;
  for (const robot of shown()) {
    const range = robot.terrainRange || robot.zRange;
    if (range) { low = Math.min(low, range[0]); high = Math.max(high, range[1]); }
  }
  if (!Number.isFinite(low)) return [-1, 3];
  return [low, Math.max(high + .8, low + 2)];
}
function contourStep(low, high) {
  const span = high - low;
  return span > 40 ? 5 : span > 12 ? 1 : span > 4 ? .5 : .25;
}

// --- Drawing --------------------------------------------------------------
function options() {
  const [low, high] = heightRange(), surface = mode === 'elevation' || mode === 'explore';
  return {...basis(), width, height, zoom, center, low, high, contour: contourStep(low, high),
          far: Math.max(20, Math.hypot(width, height) / zoom),
          mode: {classes: 0, elevation: 1, robot: 2, explore: 0, rgb: 3, semantic: 3, heatmap: 3}[mode],
          noTrace: mode === 'explore' || mode === 'heatmap',
          // The terrain surface replaces the ground points in the elevation and exploration views.
          hide: [0, 1, 2, 3].map(k => hidden.has(k) || (surface && k === 1 && terrains(shown()).length > 0))};
}
function terrains(visible) {
  if (mode === 'explore') return missionMesh?.length ? [{key: 'mission', mesh: missionMesh, classes: true, cell: mission?.cell || .25}] : [];
  if (mode !== 'elevation') return [];
  return visible.filter(r => r.terrain?.length).map(r => ({key: r.id + 'terrain', mesh: r.terrain, cell: r.elevation_cell || .25}));
}
function layers(visible) {
  const list = [];
  for (const robot of visible) {
    const rgb = hexRGB(robot.color), live = fresh(robot);
    if (robot.mapData?.length) list.push({key: robot.id + 'map', data: robot.mapData, robot: rgb, live: false, alpha: live ? 1 : .45});
    if (mode === 'semantic') {
      if (robot.semanticData?.length) list.push({key: robot.id + 'semantic', data: robot.semanticData, robot: rgb, live: false, alpha: 1, packed: true});
    } else if (mode === 'rgb') {
      // The map stays as a dim background; what a camera has seen comes on top in its colours.
      if (robot.rgbData?.length) list.push({key: robot.id + 'rgb', data: robot.rgbData, robot: rgb, live: false, alpha: 1, packed: true});
    } else if (live && robot.scanData?.length) list.push({key: robot.id + 'scan', data: robot.scanData, robot: rgb, live: true, alpha: 1});
  }
  return list;
}
// Depth-buffered point rasteriser used when WebGL is unavailable.
function software(list, view, grounds) {
  const w = Math.ceil(width), h = Math.ceil(height);
  const image = ctx.createImageData(w, h), pixels = image.data, depth = new Float32Array(w * h).fill(-Infinity);
  const {right, up, depth: forward} = view;
  const fogOf = distance => 1 - .6 * Math.max(0, Math.min(1, .5 - distance / view.far));
  for (const terrain of grounds) {
    // One square per triangle pair of the mesh, at the cell centre.
    const mesh = terrain.mesh, reach = Math.max(1, Math.ceil(terrain.cell * zoom));
    for (let i = 0; i < mesh.length; i += 24) {
      const x = (mesh[i] + mesh[i + 8]) / 2 - center[0], y = (mesh[i + 1] + mesh[i + 9]) / 2 - center[1];
      const z = (mesh[i + 2] + mesh[i + 10]) / 2 - center[2];
      const px = Math.floor(w / 2 + (x * right[0] + y * right[1] + z * right[2]) * zoom - reach / 2);
      const py = Math.floor(h / 2 - (x * up[0] + y * up[1] + z * up[2]) * zoom - reach / 2);
      if (px < -reach || px >= w || py < -reach || py >= h) continue;
      const distance = x * forward[0] + y * forward[1] + z * forward[2] - .05;
      let color;
      if (terrain.classes) {
        const kind = Math.floor(mesh[i + 3] + .001), lit = (mesh[i + 3] - kind - .01) / .98;
        const light = kind === 5 ? 1 - .25 * (1 - fogOf(distance)) / .6 : (.55 + .6 * lit) * fogOf(distance);
        color = TRAVERSE_RGB[kind].map(v => Math.min(255, v * light));
      } else {
        const shade = (.38 + .78 * (mesh[i + 3] + mesh[i + 15]) / 2) * fogOf(distance);
        color = heightColor((z + center[2] - view.low) / Math.max(.01, view.high - view.low)).map(v => Math.min(255, v * shade));
      }
      for (let dy = 0; dy < reach; dy++) for (let dx = 0; dx < reach; dx++) {
        const X = px + dx, Y = py + dy;
        if (X < 0 || X >= w || Y < 0 || Y >= h) continue;
        const index = Y * w + X;
        if (distance < depth[index]) continue;
        depth[index] = distance;
        pixels[index * 4] = color[0]; pixels[index * 4 + 1] = color[1]; pixels[index * 4 + 2] = color[2]; pixels[index * 4 + 3] = 255;
      }
    }
  }
  for (const layer of list) {
    const data = layer.data, alpha = Math.round(layer.alpha * 255);
    for (let i = 0; i < data.length; i += 4) {
      const label = layer.packed ? 2 : data[i + 3];
      if (!layer.packed && (view.hide[label] || (label === 3 && !layer.live && view.noTrace))) continue;
      const x = data[i] - center[0], y = data[i + 1] - center[1], z = data[i + 2] - center[2];
      const px = Math.floor(w / 2 + (x * right[0] + y * right[1] + z * right[2]) * zoom);
      const py = Math.floor(h / 2 - (x * up[0] + y * up[1] + z * up[2]) * zoom);
      if (px < 0 || px >= w - 2 || py < 0 || py >= h - 2) continue;
      const distance = x * forward[0] + y * forward[1] + z * forward[2];
      const moving = layer.live && label === 3 && view.mode === 0;
      let color = layer.packed ? unpackRGB(data[i + 3]) : cloudColor(label, data[i + 2], layer.robot, view, !layer.live);
      if (!moving) {
        const fog = fogOf(distance);
        color = color.map(v => (layer.live ? v + (255 - v) * .18 : v) * fog);
      }
      const reach = moving ? 3 : layer.live || layer.packed ? 2 : 1;
      for (let dy = 0; dy <= reach; dy++) for (let dx = 0; dx <= reach; dx++) {
        const index = (py + dy) * w + px + dx;
        if (distance < depth[index]) continue;
        depth[index] = distance;
        pixels[index * 4] = color[0]; pixels[index * 4 + 1] = color[1]; pixels[index * 4 + 2] = color[2];
        pixels[index * 4 + 3] = alpha;
      }
    }
  }
  const buffer = software.buffer || (software.buffer = document.createElement('canvas'));
  if (buffer.width !== w || buffer.height !== h) { buffer.width = w; buffer.height = h; }
  buffer.getContext('2d').putImageData(image, 0, 0);
  ctx.drawImage(buffer, 0, 0, w, h);
}
// Heat map: what needs a look (viewer/heatmap.py). A place a lidar has just seen is blue
// (safe); it warms up as time passes, through violet, to red; a place never seen is red.
// Blue and red at the operator's request (3 Dec 2026); the way between them goes through
// violet and pink, each stop set by hand: a straight mix of the two is a dull brown-mauve.
const HEAT_STOPS = [[0, [22, 64, 176]], [.22, [38, 112, 236]], [.45, [122, 86, 222]], [.65, [206, 62, 150]],
                    [.84, [246, 52, 70]], [1, [255, 40, 28]]];
const HEAT_BANDS = 32;                           // the 255 levels are painted in this many colours
const HEAT_FIELD = 'rgba(255, 232, 196, .75)';   // the dashed circles around each lidar
let heatMerged = null;                           // {key, picture}: the robots shown, as one picture
function heatColor(share) {
  let k = 1;
  while (k < HEAT_STOPS.length - 1 && HEAT_STOPS[k][0] < share) k++;
  const [from, low] = HEAT_STOPS[k - 1], [to, high] = HEAT_STOPS[k];
  const mix = Math.min(1, Math.max(0, (share - from) / (to - from)));
  const channels = low.map((value, index) => Math.round(value + (high[index] - value) * mix));
  return `rgba(${channels.join(', ')}, ${(.62 + .38 * Math.min(1, share / .4)).toFixed(2)})`;
}
const HEAT_COLORS = Array.from({length: HEAT_BANDS}, (_, band) => heatColor((band + .5) / HEAT_BANDS));
let heatLayer = null;                            // the heat alone, to lay it twice: as a halo, then sharp
function bytes(text) {
  const binary = atob(text), data = new Uint8Array(binary.length);
  for (let k = 0; k < binary.length; k++) data[k] = binary.charCodeAt(k);
  return data;
}
async function loadHeat() {
  if (heatRequest || performance.now() < nextHeatPoll || document.hidden) return;
  const request = heatRequest = {};
  nextHeatPoll = performance.now() + 2000;
  try {
    const response = await fetch('/api/heatmap', {signal: AbortSignal.timeout(3500)});
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (heatRequest !== request || data.scene !== scene) return;
    for (const robot of Object.values(data.robots)) {
      if (!robot.heat) continue;
      robot.heat.levels = bytes(robot.heat.levels);
      robot.heat.heights = bytes(robot.heat.heights);
    }
    heat = data; heatMerged = null;
    const times = Object.values(data.robots).filter(robot => robot.heat).map(robot => robot.heat.time_s);
    $('heat-note').textContent = times.length
      ? `Une zone laissée de côté est à 63 % de chaleur après ${duration(Math.min(...times))}` : 'En attente du LiDAR';
  } catch {
    if (heatRequest === request) $('heat-note').textContent = 'Données indisponibles';
  } finally {
    if (heatRequest === request) heatRequest = null;
    requestDraw();
  }
}

function duration(seconds) {
  return seconds < 90 ? `${Math.round(seconds)} s` : `${Math.round(seconds / 6) / 10} min`.replace('.', ',');
}

// One picture for all the robots shown. Where several looked, the coldest counts: a place
// one of them has just seen needs no look, however long ago the others saw it.
function coldest(pictures) {
  if (pictures.length === 1) return pictures[0];
  const i0 = Math.min(...pictures.map(p => p.i0)), j0 = Math.min(...pictures.map(p => p.j0));
  const columns = Math.max(...pictures.map(p => p.i0 + p.width)) - i0;
  const rows = Math.max(...pictures.map(p => p.j0 + p.height)) - j0;
  const z0 = Math.min(...pictures.map(p => p.z0)), step = pictures[0].z_step_m;
  const levels = new Uint8Array(columns * rows), heights = new Uint8Array(columns * rows);
  for (const p of pictures) {
    const lift = Math.round((p.z0 - z0) / step);
    for (let b = 0; b < p.height; b++) for (let a = 0; a < p.width; a++) {
      const level = p.levels[b * p.width + a];
      if (!level) continue;
      const k = (b + p.j0 - j0) * columns + a + p.i0 - i0;
      if (levels[k] && levels[k] <= level) continue;
      levels[k] = level;
      heights[k] = Math.min(255, p.heights[b * p.width + a] + lift);
    }
  }
  return {i0, j0, width: columns, height: rows, z0, z_step_m: step, levels, heights};
}

// A dashed circle on the ground, `radius` metres around (x, y) at height z.
function groundCircle(x, y, z, radius, axes) {
  ctx.beginPath();
  for (let step = 0; step <= 96; step++) {
    const angle = step * Math.PI / 48;
    const point = project([x + radius * Math.cos(angle), y + radius * Math.sin(angle), z], axes);
    if (step) ctx.lineTo(...point); else ctx.moveTo(...point);
  }
  ctx.stroke();
}

// The cells of one robot's heat, as one outline per colour band. The view has no
// perspective: a cell is the same parallelogram everywhere, moved by its indices and height.
function heatOutlines(picture, size, axes, outlines) {
  const [x0, y0] = project([0, 0, 0], axes);
  const [ix, iy] = project([size, 0, 0], axes), [jx, jy] = project([0, size, 0], axes);
  const [zx, zy] = project([0, 0, 1], axes);
  const ax = ix - x0, ay = iy - y0, bx = jx - x0, by = jy - y0, cx = zx - x0, cy = zy - y0;
  const {i0, j0, width: columns, height: rows, z0, z_step_m: step, levels, heights} = picture;
  for (let b = 0; b < rows; b++) for (let a = 0; a < columns; a++) {
    const level = levels[b * columns + a];
    if (!level) continue;
    const z = z0 + heights[b * columns + a] * step;
    const x = x0 + (i0 + a) * ax + (j0 + b) * bx + z * cx, y = y0 + (i0 + a) * ay + (j0 + b) * by + z * cy;
    if (x < -40 || y < -40 || x > width + 40 || y > height + 40) continue;
    const outline = outlines[Math.min(HEAT_BANDS - 1, Math.floor((level - 1) * HEAT_BANDS / 255))];
    outline.moveTo(x, y); outline.lineTo(x + ax, y + ay);
    outline.lineTo(x + ax + bx, y + ay + by); outline.lineTo(x + bx, y + by);
    outline.closePath();
  }
}

function drawHeat(visible) {
  if (!heat) return;
  const included = visible.filter(robot => heat.robots[robot.id]?.epoch === robot.epoch);
  const axes = basis();
  if (!heatLayer) heatLayer = document.createElement('canvas');
  if (heatLayer.width !== canvas.width || heatLayer.height !== canvas.height) {
    heatLayer.width = canvas.width; heatLayer.height = canvas.height;
  }
  const layer = heatLayer.getContext('2d');
  layer.clearRect(0, 0, heatLayer.width, heatLayer.height);
  const outlines = Array.from({length: HEAT_BANDS}, () => new Path2D());
  const pictures = included.map(robot => heat.robots[robot.id].heat).filter(Boolean);
  const key = included.map(robot => `${robot.id}:${robot.epoch}`).join(' ');
  if (pictures.length && heatMerged?.key !== key) heatMerged = {key, picture: coldest(pictures)};
  if (pictures.length) heatOutlines(heatMerged.picture, heat.cell_m, axes, outlines);
  outlines.forEach((outline, band) => { layer.fillStyle = HEAT_COLORS[band]; layer.fill(outline); });
  ctx.save();
  if ('filter' in ctx) {                         // the halo; a browser without it shows the heat sharp only
    ctx.globalCompositeOperation = 'lighter';
    ctx.filter = `blur(${Math.max(3, Math.min(14, zoom * heat.cell_m * .8)).toFixed(1)}px)`;
    ctx.globalAlpha = .55;
    ctx.drawImage(heatLayer, 0, 0, width, height);
    ctx.filter = 'none';
  }
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = 1;
  ctx.drawImage(heatLayer, 0, 0, width, height);
  // Around each lidar: how far a look counts, and (inner circle) where its lowest ring
  // reaches the floor: closer, it sees what stands on the floor, not the floor.
  ctx.lineWidth = 1.5; ctx.setLineDash([7, 6]);
  ctx.strokeStyle = HEAT_FIELD;
  for (const robot of included) {
    const field = heat.robots[robot.id].field;
    if (!field) continue;
    if (field.inner_m) groundCircle(field.x, field.y, field.z, field.inner_m, axes);
    if (field.outer_m) groundCircle(field.x, field.y, field.z, field.outer_m, axes);
  }
  ctx.restore();
}

function path(robot) {
  const trail = robot.trail;
  if (!trail || trail.length < 2) return;
  ctx.save(); ctx.strokeStyle = robot.color; ctx.lineWidth = 1.5; ctx.globalAlpha = .7; ctx.lineJoin = 'round';
  ctx.beginPath();
  trail.forEach((point, index) => { const p = project(point); index ? ctx.lineTo(...p) : ctx.moveTo(...p); });
  if (robot.pose) ctx.lineTo(...project(robot.pose));
  ctx.stroke(); ctx.restore();
}
function marker(robot, labelled) {
  if (!robot.pose) return;
  const [x, y, z, yaw] = robot.pose, p = project([x, y, z]);
  const ahead = project([x + Math.cos(yaw), y + Math.sin(yaw), z]);
  ctx.save(); ctx.translate(...p); ctx.globalAlpha = fresh(robot) ? 1 : .4;
  if (robot.id === selected) {      // picked: waiting to be told where to go
    ctx.strokeStyle = robot.color; ctx.lineWidth = 1.5; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.arc(0, 0, 20, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.fillStyle = robot.color;
  ctx.globalAlpha *= .16; ctx.beginPath(); ctx.arc(0, 0, 16, 0, Math.PI * 2); ctx.fill();
  ctx.globalAlpha /= .16; ctx.rotate(Math.atan2(ahead[1] - p[1], ahead[0] - p[0]));
  ctx.beginPath(); ctx.moveTo(10, 0); ctx.lineTo(-6, -6); ctx.lineTo(-3, 0); ctx.lineTo(-6, 6); ctx.closePath();
  ctx.fill(); ctx.restore();
  if (labelled) {
    ctx.font = '500 12px Inter, system-ui, sans-serif'; ctx.fillStyle = 'rgba(232,234,237,.85)';
    ctx.fillText(robot.name, p[0] + 16, p[1] - 12);
  }
}
// Something that moves: box, path, velocity over the next second and a tag. In
// `color`: red for what a robot tracks and for strangers, the only strong colour
// of the page; green for the people of the post.
function figure(item, color, text, ink, now) {
  const [sx, sy, sz] = item.size.map(v => Math.max(v, .3)), {x, y, z} = item;
  const base = [[x - sx / 2, y - sy / 2], [x + sx / 2, y - sy / 2], [x + sx / 2, y + sy / 2], [x - sx / 2, y + sy / 2]];
  const low = base.map(([a, b]) => project([a, b, z])), top = base.map(([a, b]) => project([a, b, z + sz]));
  ctx.save();
  ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  // Path: fades towards its start.
  const path = item.path || [];
  for (let i = 1; i < path.length; i++) {
    ctx.strokeStyle = color; ctx.globalAlpha = .55 * i / path.length; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(...project(path[i - 1])); ctx.lineTo(...project(path[i])); ctx.stroke();
  }
  // Pulse on the ground, then the box.
  const pulse = (now / 1400 + item.id * .37) % 1, centre = project([x, y, z]);
  const ring = Math.max(8, Math.hypot(sx, sy) * zoom * .7);
  ctx.globalAlpha = .45 * (1 - pulse); ctx.strokeStyle = color; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.ellipse(centre[0], centre[1], ring * (1 + pulse), ring * (1 + pulse) * Math.sin(elevation), 0, 0, Math.PI * 2); ctx.stroke();
  ctx.globalAlpha = .14; ctx.fillStyle = color;
  ctx.beginPath(); low.forEach((p, i) => i ? ctx.lineTo(...p) : ctx.moveTo(...p)); ctx.closePath(); ctx.fill();
  ctx.globalAlpha = .95; ctx.lineWidth = 1.4; ctx.beginPath();
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    ctx.moveTo(...low[i]); ctx.lineTo(...low[j]);
    ctx.moveTo(...top[i]); ctx.lineTo(...top[j]); ctx.moveTo(...low[i]); ctx.lineTo(...top[i]);
  }
  ctx.stroke();
  // Where it will be in one second.
  if (item.speed > .3) {
    const head = project([x + item.vx, y + item.vy, z]), angle = Math.atan2(head[1] - centre[1], head[0] - centre[0]);
    ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(...centre); ctx.lineTo(...head); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(...head);
    ctx.lineTo(head[0] - 8 * Math.cos(angle - .45), head[1] - 8 * Math.sin(angle - .45));
    ctx.lineTo(head[0] - 8 * Math.cos(angle + .45), head[1] - 8 * Math.sin(angle + .45));
    ctx.closePath(); ctx.fillStyle = color; ctx.globalAlpha = .95; ctx.fill();
  }
  // Tag above the box.
  const anchor = top.reduce((best, p) => p[1] < best[1] ? p : best, top[0]);
  ctx.globalAlpha = 1;
  tag(text, anchor[0], anchor[1] - 26, color, ink);
  ctx.restore();
}
function tag(text, x, y, color, ink) {
  ctx.font = '600 11px Inter, system-ui, sans-serif';
  const tw = ctx.measureText(text).width, tx = x - tw / 2 - 7;
  ctx.fillStyle = color;
  ctx.beginPath(); ctx.roundRect ? ctx.roundRect(tx, y, tw + 14, 18, 9) : ctx.rect(tx, y, tw + 14, 18); ctx.fill();
  ctx.fillStyle = ink; ctx.fillText(text, tx + 7, y + 13);
}
const kmh = speed => `${(speed * 3.6).toLocaleString('fr-FR', {maximumFractionDigits: 1, minimumFractionDigits: 1})} km/h`;
function objects(robot, now) {
  if (!fresh(robot)) return;
  for (const item of movers(robot)) figure(item, ACCENT, kmh(item.speed), '#fff', now);
}

// --- Watch: the post, its perimeter, and who walks around it ---------------
const KINDS = {ennemi: {label: 'Ennemi', color: ACCENT, ink: '#fff'}, ami: {label: 'Allié', color: '#3ddc97', ink: '#08090b'},
               inconnu: {label: 'Inconnu', color: '#d89442', ink: '#08090b'}};
function perimeter(now) {
  if (!watch) return;
  ctx.save(); ctx.lineJoin = 'round';
  const circle = points => { ctx.beginPath(); (points || []).forEach((point, i) => { const p = project(point); i ? ctx.lineTo(...p) : ctx.moveTo(...p); }); ctx.stroke(); };
  // The alert circle wakes up while a stranger is inside it.
  ctx.strokeStyle = ACCENT; ctx.lineWidth = 1.2; ctx.setLineDash([2, 7]);
  ctx.globalAlpha = watch.alert ? .5 + .35 * Math.sin(now / 220) : .3; circle(watch.rings?.alert);
  ctx.strokeStyle = '#e8eaed'; ctx.globalAlpha = .38; ctx.lineWidth = 1.2; ctx.setLineDash([9, 7]); circle(watch.rings?.watch);
  ctx.setLineDash([]);
  // The post: a small tent, where the supervisor stands.
  const p = project(watch.post);
  ctx.globalAlpha = .16; ctx.fillStyle = '#e8eaed'; ctx.beginPath(); ctx.arc(p[0], p[1], 15, 0, Math.PI * 2); ctx.fill();
  ctx.globalAlpha = 1; ctx.strokeStyle = '#e8eaed'; ctx.lineWidth = 1.6; ctx.beginPath();
  ctx.moveTo(p[0] - 8, p[1] + 5); ctx.lineTo(p[0], p[1] - 7); ctx.lineTo(p[0] + 8, p[1] + 5); ctx.closePath();
  ctx.moveTo(p[0], p[1] - 7); ctx.lineTo(p[0], p[1] + 5); ctx.stroke();
  ctx.font = '500 12px Inter, system-ui, sans-serif'; ctx.fillStyle = 'rgba(232,234,237,.85)'; ctx.fillText('Poste', p[0] + 16, p[1] + 4);
  const edge = watch.rings?.watch?.[18];      // north of the circle
  if (edge) { ctx.fillStyle = 'rgba(232,234,237,.5)'; const q = project(edge); ctx.fillText(`${watch.radius_m} m`, q[0] + 8, q[1] - 6); }
  ctx.restore();
}
function contactText(item) {
  const kind = KINDS[item.kind];
  if (item.kind === 'ami') return item.name || kind.label;
  return item.kind === 'ennemi' ? `${kind.label} · ${kmh(item.speed)}` : 'Identification…';
}
function contacts(now) {
  for (const item of watch.contacts) {
    const kind = KINDS[item.kind];
    if (!item.lost_s) { figure(item, kind.color, contactText(item), kind.ink, now); continue; }
    // Out of sight: a fading mark where it was last seen.
    const p = project([item.x, item.y, item.z]);
    ctx.save(); ctx.globalAlpha = Math.max(.15, .7 - item.lost_s / 30); ctx.strokeStyle = kind.color; ctx.lineWidth = 1.5;
    ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.arc(p[0], p[1], 11, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
    ctx.font = '600 12px Inter, system-ui, sans-serif'; ctx.fillStyle = kind.color; ctx.fillText('?', p[0] - 3, p[1] + 4);
    ctx.font = '500 11px Inter, system-ui, sans-serif';
    ctx.fillText(`${item.name || kind.label} · perdu de vue ${Math.round(item.lost_s)} s`, p[0] + 16, p[1] + 4);
    ctx.restore();
  }
}
// The list under the minimap, strangers first, and the alert at the top of the page.
function roster() {
  const panel = $('contacts'), banner = $('alert');
  panel.hidden = !watch;
  const alarm = watch?.contacts.find(c => c.alert);
  banner.hidden = !alarm;
  if (alarm) banner.textContent = `Ennemi à ${Math.round(alarm.range_m)} m du poste · ${alarm.bearing}`;
  if (!watch) { panel.dataset.key = ''; return; }
  const short = id => (store.get(id)?.name || id).split('·').pop().trim();
  const rows = watch.contacts.map(item => {
    const who = item.kind === 'ami' && item.name ? item.name : KINDS[item.kind].label;
    const where = `${Math.round(item.range_m)} m ${item.bearing}`;
    const seen = item.lost_s ? `perdu ${Math.round(item.lost_s)} s` : item.seen_by.map(short).join(', ');
    return {item, who, text: `${where} · ${seen}`};
  });
  const count = (n, one, many) => n ? `${n} ${n > 1 ? many : one}` : '';
  const total = [count(watch.counts.ennemi, 'ennemi', 'ennemis'), count(watch.counts.ami, 'allié', 'alliés'),
                 count(watch.counts.inconnu, 'inconnu', 'inconnus')].filter(Boolean).join(' · ') || 'Aucun contact';
  const key = total + rows.map(r => `${r.item.id}${r.item.kind}${r.who}${r.text}${r.item.alert}`).join('|');
  if (panel.dataset.key === key) return;
  panel.dataset.key = key;
  const head = document.createElement('div'); head.className = 'head';
  const title = document.createElement('span'); title.textContent = 'Autour du poste';
  const sum = document.createElement('span'); sum.textContent = total;
  head.append(title, sum);
  panel.replaceChildren(head, ...rows.map(({item, who, text}) => {
    const row = document.createElement('button'); row.className = 'contact'; row.dataset.kind = item.kind;
    row.classList.toggle('alert', item.alert); row.classList.toggle('lost', Boolean(item.lost_s));
    const name = document.createElement('b'); name.textContent = who;
    const detail = document.createElement('span'); detail.textContent = text;
    row.append(document.createElement('i'), name, detail);
    row.title = `${KINDS[item.kind].label}${item.name ? ` (${item.name})` : ''} — suivi depuis ${Math.round(item.followed_s)} s. Cliquer pour y centrer la vue.`;
    row.onclick = () => { focus = null; follow = false; center = [item.x, item.y, item.z]; zoom = Math.max(zoom, 14); refresh(); };
    return row;
  }));
}

// --- Sectors: what is known, what is to identify, what matters most ---------
// The scene says which ground the team knows and which is still to identify, and how
// much each part of it matters (server: exploration/sectors.py). The same numbers the
// robots decide on are drawn here: the hotter the ground, the sooner a robot goes there.
const sectorsOf = () => mission?.sectors || null;
const ALLY = '#3ddc97';
const LEVELS = [[3, 'critique'], [2, 'haute'], [0, 'normale']];
const levelName = priority => LEVELS.find(([least]) => priority >= least)[1];
// From amber for what matters little to the red of the page for what matters most.
function heatColor(t) {
  const stops = [[0, [214, 150, 70, 0]], [.34, [224, 150, 62, .2]], [.67, [250, 116, 66, .4]], [1, [255, 77, 94, .62]]];
  for (let k = 1; k < stops.length; k++) if (t <= stops[k][0]) {
    const [t0, a] = stops[k - 1], [t1, b] = stops[k], f = (t - t0) / (t1 - t0);
    return a.map((v, i) => v + (b[i] - v) * f);
  }
  return stops[stops.length - 1][1];
}
const heatInk = (priority, alpha = 1) => {
  const [r, g, b] = heatColor(Math.min(1, priority / (sectorsOf()?.most || 3)));
  return `rgba(${Math.round(r)},${Math.round(g)},${Math.round(b)},${alpha})`;
};
function outline(area, level) {
  if (area.rect) {
    const [x0, y0, x1, y1] = area.rect;
    return [[x0, y0, level], [x1, y0, level], [x1, y1, level], [x0, y1, level]];
  }
  const [x, y, radius] = area.circle, points = [];
  for (let k = 0; k < 48; k++) points.push([x + radius * Math.cos(k * Math.PI / 24), y + radius * Math.sin(k * Math.PI / 24), level]);
  return points;
}
const areaCentre = area => area.rect ? [(area.rect[0] + area.rect[2]) / 2, (area.rect[1] + area.rect[3]) / 2] : area.circle.slice(0, 2);
function sectorCorners() {
  const sectors = sectorsOf();
  if (!sectors) return [];
  const [x0, y0] = sectors.origin, [rows, columns] = sectors.shape, x1 = x0 + columns * sectors.cell, y1 = y0 + rows * sectors.cell;
  return [[x0, y0, sectors.level], [x1, y0, sectors.level], [x1, y1, sectors.level], [x0, y1, sectors.level]];
}
async function loadImportance() {
  const sectors = sectorsOf();
  if (!sectors) { heat = null; return; }
  if (heatLoading || heat?.version === sectors.version) return;
  heatLoading = true;
  try {
    const response = await fetch('/api/explore/importance', {signal: AbortSignal.timeout(6000)});
    const version = Number(response.headers.get('X-Version')), bytes = new Uint8Array(await response.arrayBuffer());
    const [rows, columns] = sectors.shape;
    if (response.ok && bytes.length === rows * columns) {
      const raster = document.createElement('canvas'); raster.width = columns; raster.height = rows;
      const image = raster.getContext('2d').createImageData(columns, rows), px = image.data;
      for (let i = 0; i < bytes.length; i++) {
        if (!bytes[i]) continue;
        const [r, g, b, a] = heatColor(bytes[i] / 255);
        px[i * 4] = r; px[i * 4 + 1] = g; px[i * 4 + 2] = b; px[i * 4 + 3] = a * 255;
      }
      raster.getContext('2d').putImageData(image, 0, 0);
      heat = {version, canvas: raster, origin: sectors.origin, cell: sectors.cell, rows, columns};
      requestDraw();
    }
  } catch (error) { console.error(error); } finally { heatLoading = false; }
}
// The ground is flat enough, and the view has no perspective: a raster of the ground
// is one image under a linear map.
function drawHeat(level) {
  if (!heat) return;
  const [x0, y0] = heat.origin, o = project([x0, y0, level]), px = project([x0 + heat.cell, y0, level]), py = project([x0, y0 + heat.cell, level]);
  ctx.save();
  ctx.transform(px[0] - o[0], px[1] - o[1], py[0] - o[0], py[1] - o[1], o[0], o[1]);
  ctx.imageSmoothingEnabled = true; ctx.drawImage(heat.canvas, 0, 0);
  ctx.restore();
}
function areaLabel(area) {
  if (area.kind === 'known') return `${area.name} · connue`;
  const share = `${Math.round(area.identified * 100)} %`;
  if (area.kind === 'unknown') return `${area.name} · ${share} identifiés`;
  return area.done ? `✓ ${area.name} · identifié` : `${area.name} · ${levelName(area.priority)} · ${share}`;
}
function sectorLayer(now) {
  const sectors = sectorsOf();
  if (!sectors) return;
  const level = sectors.level;
  const trace = points => { ctx.beginPath(); points.forEach((point, i) => { const p = project(point); i ? ctx.lineTo(...p) : ctx.moveTo(...p); }); };
  ctx.save(); ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  drawHeat(level);
  // The areas: the known one in the green of our own, the one to identify in red.
  for (const area of sectors.areas) {
    const points = outline(area, level);
    if (area.kind === 'known') {
      trace(points); ctx.closePath();
      ctx.globalAlpha = .07; ctx.fillStyle = ALLY; ctx.fill();
      ctx.globalAlpha = .4; ctx.strokeStyle = ALLY; ctx.lineWidth = 1.2; ctx.setLineDash([]); ctx.stroke();
    } else if (area.kind === 'unknown') {
      trace(points); ctx.closePath();
      ctx.globalAlpha = .4; ctx.strokeStyle = ACCENT; ctx.lineWidth = 1.2; ctx.setLineDash([3, 6]); ctx.stroke(); ctx.setLineDash([]);
    }
  }
  // The line between the two.
  if (sectors.front?.length > 1) {
    const line = sectors.front.map(([x, y]) => [x, y, level]);
    ctx.strokeStyle = '#e8eaed';
    ctx.globalAlpha = .12; ctx.lineWidth = 9; trace(line); ctx.stroke();
    ctx.globalAlpha = .9; ctx.lineWidth = 2; ctx.setLineDash([10, 7]); ctx.lineDashOffset = -now / 60; trace(line); ctx.stroke();
    ctx.setLineDash([]);
  }
  // The key areas: a ring that beats while nobody has looked, quiet and green once identified.
  for (const area of sectors.areas) {
    if (area.kind !== 'key') continue;
    const points = outline(area, level), color = area.done ? ALLY : heatInk(area.priority);
    trace(points); ctx.closePath();
    if (!area.done) {
      const beat = .5 + .5 * Math.sin(now / 320 + area.priority);
      ctx.globalAlpha = .1 + .08 * beat; ctx.fillStyle = color; ctx.fill();
      ctx.globalAlpha = .28 * beat; ctx.strokeStyle = color; ctx.lineWidth = 7; ctx.stroke();
    }
    ctx.globalAlpha = area.done ? .55 : .95; ctx.strokeStyle = color; ctx.lineWidth = area.done ? 1.2 : 1.8;
    ctx.setLineDash(area.done ? [] : [6, 5]); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.restore();
}
// The names go over everything else: drawn last.
function sectorLabels() {
  const sectors = sectorsOf();
  if (!sectors) return;
  const level = sectors.level;
  ctx.save();
  for (const area of sectors.areas) {
    const points = outline(area, level).map(point => project(point));
    if (area.kind === 'key') {
      const top = Math.min(...points.map(p => p[1])), middle = points.reduce((sum, p) => sum + p[0], 0) / points.length;
      tag(areaLabel(area), middle, top - 24, area.done ? ALLY : heatInk(area.priority), '#08090b');
      continue;
    }
    // The two halves of the ground: their name in small capitals, over the middle of
    // their highest edge on the screen (their corners belong to the line between them).
    const edges = points.map((p, i) => { const q = points[(i + 1) % points.length]; return [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2]; });
    const [middle, top] = edges.reduce((best, edge) => edge[1] < best[1] ? edge : best);
    const color = area.kind === 'known' ? ALLY : ACCENT, text = areaLabel(area).toUpperCase();
    ctx.font = '600 11px Inter, system-ui, sans-serif'; ctx.letterSpacing = '1.2px';
    const tw = ctx.measureText(text).width;
    ctx.globalAlpha = .9; ctx.fillStyle = 'rgba(8,9,11,.6)';
    ctx.beginPath(); ctx.roundRect ? ctx.roundRect(middle - tw / 2 - 9, top - 30, tw + 18, 20, 10) : ctx.rect(middle - tw / 2 - 9, top - 30, tw + 18, 20); ctx.fill();
    ctx.fillStyle = color; ctx.fillText(text, middle - tw / 2, top - 16);
    ctx.letterSpacing = '0px';
  }
  if (sectors.front?.length > 1) {
    // At its lower end on the screen: the upper one is where the names of the two halves meet.
    const [x, y] = sectors.front.reduce((best, point) => project([...point, level])[1] > project([...best, level])[1] ? point : best);
    const p = project([x, y, level]);
    tag('Ligne de front', p[0], p[1] + 10, '#e8eaed', '#08090b');
  }
  ctx.restore();
}
// The list under the minimap: the key areas, what matters most first, and who is on the way.
function priorities() {
  const panel = $('sectors'), sectors = sectorsOf();
  panel.hidden = !sectors || Boolean(watch);
  $('legend-importance').hidden = !sectors;
  if (!sectors) { panel.dataset.key = ''; return; }
  const heading = area => robots.filter(r => taskOf(r)?.toward === area.name);
  const keys = sectors.areas.filter(area => area.kind === 'key')
    .sort((a, b) => a.done - b.done || b.priority - a.priority);
  const key = sectors.identified + keys.map(a => `${a.id}${a.done}${Math.round(a.identified * 100)}${heading(a).map(r => r.id).join()}`).join('|');
  if (panel.dataset.key === key) return;
  panel.dataset.key = key;
  const head = document.createElement('div'); head.className = 'head';
  const title = document.createElement('span'); title.textContent = 'À identifier';
  const sum = document.createElement('span'); sum.textContent = `${Math.round(sectors.identified * 100)} % du terrain`;
  head.append(title, sum);
  const whole = document.createElement('div'); whole.className = 'bar'; whole.style.setProperty('--share', sectors.identified);
  panel.replaceChildren(head, whole, ...keys.map(area => {
    const row = document.createElement('button'); row.className = 'sector'; row.classList.toggle('done', area.done);
    row.style.setProperty('--heat', heatInk(area.priority)); row.style.setProperty('--share', area.identified);
    const name = document.createElement('b'); name.textContent = area.name;
    const detail = document.createElement('span');
    detail.textContent = area.done ? 'identifié' : `${levelName(area.priority)} · ${Math.round(area.identified * 100)} %`;
    const who = document.createElement('em');
    for (const robot of area.done ? [] : heading(area)) { const dot = document.createElement('u'); dot.style.background = robot.color; dot.title = robot.name; who.append(dot); }
    row.append(document.createElement('i'), name, who, detail);
    row.title = `${area.why || area.name} — priorité ${area.priority.toLocaleString('fr-FR')}. Cliquer pour y centrer la vue.`;
    row.onclick = () => { const [x, y] = areaCentre(area); focus = null; follow = false; center = [x, y, sectors.level]; zoom = Math.max(zoom, 12); refresh(); };
    return row;
  }));
}

// --- Exploration: what each robot is doing --------------------------------
const taskOf = robot => mission?.robots?.[robot.id];
// A tracked object that is in fact another robot of the fleet.
const isRobot = (item, self) => robots.some(r => r !== self && r.pose && Math.hypot(item.x - r.pose[0], item.y - r.pose[1]) < 1.5);
const movers = robot => (robot.objects || []).filter(item => item.moving && !isRobot(item, robot));
function tasks(now) {
  if (!mission?.available) return;
  const byId = new Map(robots.map(r => [r.id, r]));
  ctx.save(); ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  // Zones still to explore: taken ones in their robot's colour, the others faint.
  for (const zone of mission.zones || []) {
    const owner = zone.robot && byId.get(zone.robot);
    const matters = !owner && zone.priority > 0;
    ctx.fillStyle = owner ? owner.color : matters ? heatInk(zone.priority) : '#dfe7ee';
    ctx.globalAlpha = owner ? .95 : matters ? .85 : .28;
    const size = owner ? 3 : matters ? 2 + zone.priority / (mission.sectors?.most || 3) : 2;
    for (const point of zone.points) { const p = project(point); ctx.fillRect(p[0] - size / 2, p[1] - size / 2, size, size); }
  }
  for (const spot of mission.given_up || []) {
    const p = project([spot[0], spot[1], center[2]]);
    ctx.globalAlpha = .5; ctx.strokeStyle = '#7c838d'; ctx.lineWidth = 1.5; ctx.beginPath();
    ctx.moveTo(p[0] - 4, p[1] - 4); ctx.lineTo(p[0] + 4, p[1] + 4); ctx.moveTo(p[0] + 4, p[1] - 4); ctx.lineTo(p[0] - 4, p[1] + 4); ctx.stroke();
  }
  // Each robot's route to its zone, dashes flowing towards the goal.
  for (const robot of robots) {
    const task = taskOf(robot);
    if (!task || (focus && focus !== robot.id)) continue;
    if (mission.local_radius_m > 0 && robot.pose) {
      // Its own view: inside this circle the map is what its last scans see, nothing older.
      ctx.globalAlpha = .28; ctx.strokeStyle = robot.color; ctx.lineWidth = 1; ctx.setLineDash([2, 5]);
      ctx.beginPath();
      for (let k = 0; k <= 48; k++) {
        const a = k * Math.PI / 24, p = project([robot.pose[0] + mission.local_radius_m * Math.cos(a), robot.pose[1] + mission.local_radius_m * Math.sin(a), robot.pose[2]]);
        k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]);
      }
      ctx.stroke(); ctx.setLineDash([]);
    }
    if (task.manual) {
      // Where it was sent by hand: a diamond, which stays once the robot is there.
      const q = project(task.manual);
      ctx.globalAlpha = 1; ctx.strokeStyle = robot.color; ctx.fillStyle = '#08090b'; ctx.lineWidth = 2; ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(q[0], q[1] - 7); ctx.lineTo(q[0] + 7, q[1]); ctx.lineTo(q[0], q[1] + 7); ctx.lineTo(q[0] - 7, q[1]);
      ctx.closePath(); ctx.fill(); ctx.stroke();
    }
    if (!task.goal || !task.path?.length) continue;
    const route = task.path.slice(); if (robot.pose) route[0] = robot.pose.slice(0, 3);
    const line = () => { ctx.beginPath(); route.forEach((point, i) => { const p = project(point); i ? ctx.lineTo(...p) : ctx.moveTo(...p); }); ctx.stroke(); };
    ctx.strokeStyle = robot.color;
    ctx.globalAlpha = .18; ctx.lineWidth = 7; ctx.setLineDash([]); line();
    ctx.globalAlpha = .95; ctx.lineWidth = 2; ctx.setLineDash([7, 6]); ctx.lineDashOffset = -now / 45; line();
    ctx.setLineDash([]);
    const goal = project(task.goal), pulse = (now / 1600) % 1;
    ctx.globalAlpha = .5 * (1 - pulse); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(...goal, 9 + 12 * pulse, 0, Math.PI * 2); ctx.stroke();
    ctx.globalAlpha = 1; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(...goal, 8, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = robot.color; ctx.beginPath(); ctx.arc(...goal, 3, 0, Math.PI * 2); ctx.fill();
    const text = `${robot.name.split('·').pop().trim()} · ${Math.round(task.remaining)} m`;
    ctx.font = '600 11px Inter, system-ui, sans-serif';
    const tw = ctx.measureText(text).width, tx = goal[0] - tw / 2 - 7, ty = goal[1] - 34;
    ctx.beginPath(); ctx.roundRect ? ctx.roundRect(tx, ty, tw + 14, 18, 9) : ctx.rect(tx, ty, tw + 14, 18); ctx.fill();
    ctx.fillStyle = '#08090b'; ctx.fillText(text, tx + 7, ty + 13);
  }
  ctx.restore();
}
async function loadMission() {
  // The map of the robot picked on the page: each robot sees the ground as its body can
  // drive it (a quadruped passes under a table that stops the Patrol).
  const robot = selected;
  const fresh = mission?.map_version === missionVersion && robot === missionFor;
  if (missionLoading || !mission?.map_version || fresh) return;
  missionLoading = true;
  try {
    const query = robot ? `?robot=${encodeURIComponent(robot)}` : '';
    const response = await fetch(`/api/explore/map${query}`, {signal: AbortSignal.timeout(10000)});
    const version = Number(response.headers.get('X-Version')), buffer = await response.arrayBuffer();
    if (response.ok && buffer.byteLength % 16 === 0) {
      missionRows = new Float32Array(buffer); missionVersion = version; missionFor = robot;
      if (mode === 'explore') missionMesh = terrainMesh(missionRows, mission.cell || .25, true);
      else missionMesh = null;   // rebuilt when the exploration view is opened
      requestDraw();
    }
  } catch (error) { console.error(error); } finally { missionLoading = false; }
}
async function command(action, details = {}) {
  try {
    const response = await fetch('/api/explore', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                                  body: JSON.stringify({action, ...details}), signal: AbortSignal.timeout(6000)});
    if (response.ok) mission = (await response.json()).exploration;
  } catch (error) { console.error(error); }
  refresh();
}

// --- Orders by hand: pick a robot, then a point of the map ------------------
// A robot this page may drive, under a point of the screen.
function robotAt(sx, sy) {
  let found = null, reach = 20;
  if (!spectator) for (const robot of shown()) {
    if (!robot.pose || !taskOf(robot)) continue;
    const p = project(robot.pose), gap = Math.hypot(p[0] - sx, p[1] - sy);
    if (gap < reach) { found = robot; reach = gap; }
  }
  return found;
}
function select(id) { selected = id; refresh(); }
// Ground heights of the exploration map by cell, rebuilt when that map changes.
let relief = null;
const cellKey = (ix, iy) => (ix + 32768) * 65536 + iy + 32768;
function heights() {
  if (!missionRows?.length) return null;
  if (relief?.rows === missionRows) return relief;
  const rows = missionRows, cells = new Map();
  let low = Infinity, high = -Infinity;
  for (let i = 0; i < rows.length; i += 4) {
    cells.set(cellKey(rows[i], rows[i + 1]), rows[i + 2]);
    if (rows[i + 2] < low) low = rows[i + 2];
    if (rows[i + 2] > high) high = rows[i + 2];
  }
  return (relief = {rows, cells, smooth: new Map(), low, high, cell: mission?.cell || .25});
}
// The ground at a cell: the median height of the cells around it. Here and there a
// cell carries the height of what stands on it (a trunk, the roof of a car); a
// click must go through such a spike to the ground behind it.
function groundAt(ground, ix, iy) {
  const key = cellKey(ix, iy);
  let z = ground.smooth.get(key);
  if (z === undefined) {
    const around = [];
    for (let a = -2; a <= 2; a++) for (let b = -2; b <= 2; b++) {
      const other = ground.cells.get(cellKey(ix + a, iy + b));
      if (other !== undefined) around.push(other);
    }
    z = around.sort((p, q) => p - q)[around.length >> 1];
    ground.smooth.set(key, z);
  }
  return z;
}
// The ground under a point of the screen. The view has no perspective: that point
// is a straight line through the scene, walked from above until it passes under
// the known ground. Where no ground is known along it (a click in the dark), the
// point of the line at height `z`.
function pick(sx, sy, z) {
  const axes = basis(), a = (sx - width / 2) / zoom, b = (height / 2 - sy) / zoom, d = axes.depth;
  const start = center.map((v, k) => v + a * axes.right[k] + b * axes.up[k]);
  const at = level => start.map((v, k) => v + (level - start[2]) / d[2] * d[k]);
  const ground = heights();
  if (ground) {
    // Half a cell sideways at most, and a hand's width down, per step.
    const step = Math.min(.5 * ground.cell / Math.hypot(d[0], d[1]), .1 / d[2]) * d[2];
    for (let level = ground.high + .5; level >= ground.low - .5; level -= step) {
      const p = at(level), ix = Math.floor(p[0] / ground.cell), iy = Math.floor(p[1] / ground.cell);
      const known = ground.cells.get(cellKey(ix, iy));
      if (known === undefined || level > known) continue;      // over what is not mapped, or still above the ground
      const z = groundAt(ground, ix, iy);
      if (level <= z) return at(z);
    }
  }
  return at(z);
}
// A click on the map (not a drag): on a robot, it is picked or let go; anywhere
// else, the picked robot is sent there.
function clicked(sx, sy) {
  const robot = robotAt(sx, sy), chosen = selected && store.get(selected);
  if (robot) return select(robot.id === selected ? null : robot.id);
  if (!chosen || spectator) return;
  const [x, y] = pick(sx, sy, chosen.pose?.[2] ?? center[2]);
  command('goto', {robot: selected, x, y});
}
// Explored ground, in small print; its tooltip tells whether the robots' maps agree.
function explored() {
  const node = $('explored'), shown = Boolean(mission?.available && mission.explored_m2);
  node.textContent = shown ? `${number(mission.explored_m2)} m² explorés` : '';
  if (!shown) return;
  const lines = (mission.check || []).map(c => {
    const name = id => store.get(id)?.name || id;
    if (c.state === 'ok') return `${name(c.robot)} et ${name(c.reference)} : cartes cohérentes (${Math.round(c.match * 100)} % en commun)`;
    const tilt = c.tilt_deg ? `, sol penché de ${c.tilt_deg}°` : '';
    if (c.state === 'moved') return `${name(c.robot)} : carte recalée de ${c.shift_m} m, ${c.yaw_deg}°${tilt}`;
    if (c.state === 'offset') return `${name(c.robot)} : écart de ${c.shift_m} m, ${c.yaw_deg}°${tilt} en cours de confirmation`;
    return `${name(c.robot)} et ${name(c.reference)} : trop peu de terrain commun pour comparer`;
  });
  node.title = lines.join('\n') || 'Surface explorée par la flotte';
}

// --- Minimap: the whole ground from above, top right, without a frame -----
// Raster of one cell per pixel: the exploration map during a mission or in its
// view, the hillshaded elevation otherwise.
function bounds(tables, cell = .25) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const rows of tables) for (let i = 0; i < rows.length; i += 4) {
    x0 = Math.min(x0, rows[i]); x1 = Math.max(x1, rows[i]); y0 = Math.min(y0, rows[i + 1]); y1 = Math.max(y1, rows[i + 1]);
  }
  // With sectors, the whole ground of the mission, seen or not.
  for (const [x, y] of sectorCorners()) {
    x0 = Math.min(x0, Math.floor(x / cell)); x1 = Math.max(x1, Math.ceil(x / cell) - 1);
    y0 = Math.min(y0, Math.floor(y / cell)); y1 = Math.max(y1, Math.ceil(y / cell) - 1);
  }
  const step = Math.max(1, Math.ceil(Math.max(x1 - x0 + 1, y1 - y0 + 1) / 1200));
  return {x0, y0, x1, y1, step, w: Math.floor((x1 - x0) / step) + 1, h: Math.floor((y1 - y0) / step) + 1};
}
function missionRaster() {
  if (!missionRows?.length) return null;
  if (rasters.mission?.rows === missionRows) return rasters.mission;
  const rows = missionRows, {x0, y0, y1, step, w, h} = bounds([rows], mission?.cell || .25);
  const canvas = document.createElement('canvas'); canvas.width = w; canvas.height = h;
  const image = canvas.getContext('2d').createImageData(w, h), px = image.data;
  for (let i = 0; i < rows.length; i += 4) {
    const index = ((h - 1 - Math.floor((rows[i + 1] - y0) / step)) * w + Math.floor((rows[i] - x0) / step)) * 4;
    // Frontiers and obstacles win over free cells when several fall in one pixel.
    const passable = rows[i + 3] < 3 || rows[i + 3] >= 6;
    if (px[index + 3] && passable) continue;
    const color = TRAVERSE_RGB[rows[i + 3]] || TRAVERSE_RGB[1];
    px[index] = color[0]; px[index + 1] = color[1]; px[index + 2] = color[2]; px[index + 3] = 255;
  }
  canvas.getContext('2d').putImageData(image, 0, 0);
  return (rasters.mission = {rows, canvas, cell: mission?.cell || .25, step, x0, y1, w, h});
}
function elevationRaster(visible) {
  const sources = visible.filter(r => r.elevationRows?.length);
  if (!sources.length) return null;
  const key = sources.map(r => r.id + ':' + r.elevationVersion).join('|');
  if (rasters.elevation?.key === key) return rasters.elevation;
  const cell = sources[0].elevation_cell || .25, {x0, y0, y1, step, w, h} = bounds(sources.map(r => r.elevationRows));
  let low = Infinity, high = -Infinity;
  for (const r of sources) if (r.terrainRange) { low = Math.min(low, r.terrainRange[0]); high = Math.max(high, r.terrainRange[1]); }
  if (!Number.isFinite(low)) { low = 0; high = 1; }
  const ground = new Float32Array(w * h).fill(NaN), top = new Float32Array(w * h).fill(NaN);
  for (const r of sources) {
    const rows = r.elevationRows;
    for (let i = 0; i < rows.length; i += 4) {
      const index = (h - 1 - Math.floor((rows[i + 1] - y0) / step)) * w + Math.floor((rows[i] - x0) / step);
      if (rows[i + 2] === rows[i + 2]) ground[index] = rows[i + 2];
      if (rows[i + 3] === rows[i + 3]) top[index] = Math.max(top[index] || -Infinity, rows[i + 3]);
    }
  }
  const canvas = document.createElement('canvas'); canvas.width = w; canvas.height = h;
  const image = canvas.getContext('2d').createImageData(w, h), px = image.data, span = Math.max(.5, high - low);
  const z = (x, y) => (x < 0 || y < 0 || x >= w || y >= h) ? NaN : ground[y * w + x];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x, g = ground[i];
    let color;
    if (g === g) {
      // Hillshade from the north-west, relief exaggerated ×3.
      const east = z(x + 1, y), west = z(x - 1, y), north = z(x, y - 1), south = z(x, y + 1);
      const dx = ((east === east ? east : g) - (west === west ? west : g)) / (2 * cell * step) * 3;
      const dy = ((north === north ? north : g) - (south === south ? south : g)) / (2 * cell * step) * 3;
      const shade = Math.max(0, (dx * .5 - dy * .5 + .7071) / Math.hypot(dx, dy, 1));
      color = heightColor((g - low) / span).map(v => Math.min(255, v * (.35 + .8 * shade)));
      const rise = top[i] - g;
      if (rise > .4) color = color.map((v, k) => v + ([226, 231, 238][k] - v) * Math.min(.9, .35 + rise / 4));
    } else if (top[i] === top[i]) color = [190, 199, 210];
    else continue;
    px[i * 4] = color[0]; px[i * 4 + 1] = color[1]; px[i * 4 + 2] = color[2]; px[i * 4 + 3] = 255;
  }
  canvas.getContext('2d').putImageData(image, 0, 0);
  return (rasters.elevation = {key, canvas, cell, step, x0, y1, w, h});
}
function drawMinimap(visible) {
  const exploring = mission?.available && (mission.active || mode === 'explore');
  const map = (exploring && missionRaster()) || elevationRaster(visible), view = $('minimap');
  view.hidden = !map;
  minimap = map;
  if (!map) return;
  view.title = `${exploring ? 'Carte d’exploration' : 'Carte d’élévation'} — cliquer pour y centrer la vue`;
  const ratio = Math.min(devicePixelRatio || 1, 2), box = view.getBoundingClientRect();
  if (view.width !== Math.round(box.width * ratio)) { view.width = Math.round(box.width * ratio); view.height = Math.round(box.height * ratio); }
  const c = view.getContext('2d'), W = box.width, H = box.height;
  c.setTransform(ratio, 0, 0, ratio, 0, 0); c.clearRect(0, 0, W, H);
  // Anchored to the top right corner, so that the map hangs from the edge of the page.
  const scale = Math.min((W - 8) / map.w, (H - 8) / map.h), ox = W - 4 - map.w * scale, oy = 4;
  const metres = map.cell * map.step;
  const toMap = (x, y) => [ox + (x / metres - map.x0 / map.step) * scale, oy + (map.y1 / map.step + 1 - y / metres) * scale];
  const sectors = map === rasters.mission ? sectorsOf() : null;
  if (sectors && heat) {
    // What is still to identify, under the map: the rows of the raster go north.
    const [hx, hy] = heat.origin, a = toMap(hx, hy), b = toMap(hx + heat.columns * heat.cell, hy + heat.rows * heat.cell);
    c.save(); c.imageSmoothingEnabled = true; c.translate(a[0], a[1]); c.scale(1, -1);
    c.drawImage(heat.canvas, 0, 0, b[0] - a[0], a[1] - b[1]); c.restore();
  }
  c.imageSmoothingEnabled = scale < 2; c.globalAlpha = .92; c.drawImage(map.canvas, ox, oy, map.w * scale, map.h * scale);
  if (sectors) {
    c.lineJoin = 'round';
    for (const area of sectors.areas) {
      if (area.kind === 'unknown') continue;
      c.beginPath(); outline(area, 0).forEach((point, i) => i ? c.lineTo(...toMap(point[0], point[1])) : c.moveTo(...toMap(point[0], point[1]))); c.closePath();
      c.strokeStyle = area.kind === 'known' || area.done ? ALLY : heatInk(area.priority);
      c.globalAlpha = area.kind === 'known' ? .45 : .95; c.lineWidth = area.kind === 'known' ? 1 : 1.3; c.stroke();
    }
    if (sectors.front?.length > 1) {
      c.strokeStyle = '#e8eaed'; c.globalAlpha = .9; c.lineWidth = 1.3; c.setLineDash([4, 3]); c.beginPath();
      sectors.front.forEach(([x, y], i) => i ? c.lineTo(...toMap(x, y)) : c.moveTo(...toMap(x, y))); c.stroke(); c.setLineDash([]);
    }
  }
  map.toWorld = (u, v) => [((u - ox) / scale + map.x0 / map.step) * metres, (map.y1 / map.step + 1 - (v - oy) / scale) * metres];
  c.lineJoin = 'round'; c.lineCap = 'round';
  const dot = (p, color, alpha = 1) => {
    c.globalAlpha = .28 * alpha; c.fillStyle = color; c.beginPath(); c.arc(...p, 6, 0, Math.PI * 2); c.fill();
    c.globalAlpha = alpha; c.beginPath(); c.arc(...p, 2.5, 0, Math.PI * 2); c.fill();
  };
  for (const robot of visible) {
    const task = taskOf(robot);
    if (task?.manual) {
      const p = toMap(task.manual[0], task.manual[1]);
      c.strokeStyle = robot.color; c.globalAlpha = 1; c.lineWidth = 1.3; c.setLineDash([]); c.beginPath();
      c.moveTo(p[0], p[1] - 4.5); c.lineTo(p[0] + 4.5, p[1]); c.lineTo(p[0], p[1] + 4.5); c.lineTo(p[0] - 4.5, p[1]); c.closePath(); c.stroke();
    }
    if (task?.goal && task.path?.length) {
      c.strokeStyle = robot.color; c.globalAlpha = .95; c.lineWidth = 1.3; c.setLineDash([3, 3]); c.beginPath();
      task.path.forEach((p, i) => i ? c.lineTo(...toMap(p[0], p[1])) : c.moveTo(...toMap(p[0], p[1]))); c.stroke();
      c.setLineDash([]); c.beginPath(); c.arc(...toMap(task.goal[0], task.goal[1]), 3.5, 0, Math.PI * 2); c.stroke();
    }
    if (robot.pose) {
      const [x, y, , yaw] = robot.pose, p = toMap(x, y);
      c.globalAlpha = .25; c.fillStyle = robot.color; c.beginPath(); c.arc(...p, 8, 0, Math.PI * 2); c.fill();
      c.globalAlpha = 1; c.save(); c.translate(...p); c.rotate(-yaw);
      c.beginPath(); c.moveTo(6.5, 0); c.lineTo(-4, -4.2); c.lineTo(-2, 0); c.lineTo(-4, 4.2); c.closePath(); c.fill(); c.restore();
    }
    if (!fresh(robot) || watch) continue;
    for (const item of movers(robot)) dot(toMap(item.x, item.y), ACCENT);
  }
  if (watch) {
    c.strokeStyle = '#e8eaed'; c.lineWidth = 1; c.globalAlpha = .45;
    for (const [name, dash] of [['alert', [2, 4]], ['watch', [5, 4]]]) {
      c.setLineDash(dash); c.beginPath();
      (watch.rings?.[name] || []).forEach((point, i) => i ? c.lineTo(...toMap(point[0], point[1])) : c.moveTo(...toMap(point[0], point[1])));
      c.stroke();
    }
    c.setLineDash([]); c.globalAlpha = 1;
    const p = toMap(watch.post[0], watch.post[1]);
    c.beginPath(); c.moveTo(p[0] - 5, p[1] + 3.5); c.lineTo(p[0], p[1] - 4.5); c.lineTo(p[0] + 5, p[1] + 3.5); c.closePath(); c.stroke();
    for (const item of watch.contacts) dot(toMap(item.x, item.y), KINDS[item.kind].color, item.lost_s ? .35 : 1);
  }
  c.globalAlpha = 1;
}

function draw() {
  if (!width) return;
  const visible = shown(), followed = focus && store.get(focus);
  if (followed?.pose) center = followed.pose.slice(0, 3);
  const easing = ease();
  ctx.clearRect(0, 0, width, height);
  const view = options(), list = layers(visible), grounds = terrains(visible);
  if (!renderer?.draw(list, view, grounds)) software(list, view, grounds);
  const now = performance.now();
  if (mode === 'heatmap') drawHeat(visible);
  else {
    sectorLayer(now);
    for (const robot of visible) path(robot);
    perimeter(now);
    tasks(now);
    // With a watch, each person is drawn once, as the contact the fleet agreed on.
    if (watch) contacts(now); else for (const robot of visible) objects(robot, now);
  }
  for (const robot of visible) marker(robot, visible.length > 1);
  if (mode !== 'passages') sectorLabels();
  explored();
  drawMinimap(visible);
  let points = 0;
  for (const layer of list) if (!layer.live) points += layer.data.length / 4;
  $('count').textContent = points ? `${number(points)} points` : '';
  $('empty').hidden = visible.length > 0;
  $('legend').hidden = mode !== 'classes';
  $('semantic-legend').hidden = mode !== 'semantic';
  $('legend-explore').hidden = mode !== 'explore';
  $('legend-rgb').hidden = mode !== 'rgb';
  $('legend-heatmap').hidden = mode !== 'heatmap';
  if (mode === 'rgb') {
    const painted = visible.reduce((sum, r) => sum + (r.rgbData?.length || 0) / 4, 0);
    const watching = visible.some(r => r.camera?.live);
    $('legend-rgb').textContent = painted ? `${number(painted)} points vus par les caméras`
      : watching ? 'Les caméras colorent la carte…' : 'En attente des caméras…';
  }
  $('scale').hidden = mode !== 'elevation';
  if (mode === 'elevation') {
    const format = v => v.toLocaleString('fr-FR', {maximumFractionDigits: 1});
    $('scale-low').textContent = `${format(view.low)} m`; $('scale-high').textContent = `${format(view.high)} m`;
  }
  // Keep the pulse of moving objects alive between two polls.
  if (easing || watch?.contacts.length || sectorsOf()?.areas.some(a => a.kind === 'key' && !a.done) || visible.some(r => fresh(r) && movers(r).length)
      || robots.some(r => taskOf(r)?.path?.length)) requestDraw();
}

// --- Robots: one card and one live view each ------------------------------
// --- Cameras: what a robot sees, and the map painted with it ---------------
// The server only receives a camera while somebody asks for it: these loops are
// what keeps it on, for the open camera views and for the RGB tab.
async function cameraView(robot, card) {
  if (robot.cameraBusy) return;
  robot.cameraBusy = true;
  try {
    const response = await fetch(`/api/camera/${encodeURIComponent(robot.id)}`, {signal: AbortSignal.timeout(5000)});
    if (response.status === 200) {
      const w = Number(response.headers.get('X-Width')), h = Number(response.headers.get('X-Height'));
      const bytes = new Uint8Array(await response.arrayBuffer());
      if (bytes.length === w * h * 3 && robot.cameraOn) {
        const view = card.querySelector('canvas');
        if (view.width !== w || view.height !== h) { view.width = w; view.height = h; }
        const image = new ImageData(w, h), px = image.data;
        for (let i = 0, j = 0; i < bytes.length; i += 3, j += 4) { px[j] = bytes[i]; px[j + 1] = bytes[i + 1]; px[j + 2] = bytes[i + 2]; px[j + 3] = 255; }
        view.getContext('2d').putImageData(image, 0, 0);
        robot.cameraMisses = 0; card.drawn = 'camera';
      }
    } else if (++robot.cameraMisses > 14) {
      // Four seconds without a picture: this robot has no camera (or it is silent).
      robot.cameraOn = false; robot.cameraNote = performance.now();
      refresh();
    }
  } catch (error) { /* the next round asks again */ } finally { robot.cameraBusy = false; }
}
async function loadRgb(robot) {
  if (robot.rgbBusy || performance.now() - (robot.rgbAsked || 0) < 1500) return;
  robot.rgbBusy = true; robot.rgbAsked = performance.now();
  try {
    const response = await fetch(`/api/cloud/${encodeURIComponent(robot.id)}/rgb?since=${robot.rgbVersion || 0}`, {signal: AbortSignal.timeout(10000)});
    const version = Number(response.headers.get('X-Version')), epoch = Number(response.headers.get('X-Epoch'));
    const buffer = await response.arrayBuffer();
    if (response.ok && epoch === robot.epoch && buffer.byteLength && buffer.byteLength % 16 === 0) {
      robot.rgbData = new Float32Array(buffer); robot.rgbVersion = version;
      requestDraw();
    }
  } catch (error) { console.error(error); } finally { robot.rgbBusy = false; }
}
// Each request processes at most one frame. Leaving the view sends no further work.
// `camera.semantic`: the server offers this view for the robot, also to an operator on
// another machine, who gets no camera picture (`camera.supported`).
const semanticCameras = () => robots.filter(r => r.camera?.semantic &&
  (focus ? r.id === focus : !muted.has(r.id)));
// Pause between two requests for one robot. Each one runs the network on the processor of
// the server; from another machine the answer also crosses the robot's WiFi.
const SEMANTIC_PAUSE_MS = 700, SEMANTIC_PAUSE_REMOTE_MS = 2500;
let semanticPanelKey = null;

function updateSemanticPanel() {
  const panel = $('semantic-panel');
  panel.hidden = mode !== 'semantic';
  if (panel.hidden) return;
  const cameras = semanticCameras();
  const key = JSON.stringify([scene, ...cameras.map(r => [r.id, r.semantic?.stamp, r.semanticRevision, r.semanticNote])]);
  if (key === semanticPanelKey) return;
  semanticPanelKey = key;
  const figures = cameras.map(robot => {
    const figure = document.createElement('figure'), title = document.createElement('figcaption');
    title.textContent = robot.name;
    figure.append(title);
    if (robot.semantic?.mask) {
      const img = document.createElement('img');
      const names = robot.semantic.present.map(id => robot.semantic.legend[id].name).join(', ');
      img.alt = 'Masque sémantique de ' + robot.name + ' · ' + names;
      img.title = names;
      img.src = 'data:image/png;base64,' + robot.semantic.mask;
      img.style.aspectRatio = robot.semantic.width + ' / ' + robot.semantic.height;
      figure.append(img);
    }
    const note = document.createElement('small');
    note.textContent = robot.semanticNote || 'En attente des images de la caméra…';
    figure.append(note);
    return figure;
  });
  let fallback = 'Les démos n’ont pas de caméra. Choisissez la scène du robot.';
  if (scene === 'live') {
    fallback = 'Aucune caméra : « camera » manque au robot dans robots.json, '
      + 'sa calibration est introuvable, ou le pont Zenoh n’est pas en ligne.';
  }
  if (scene === 'live' && robots.some(r => r.camera?.semantic)) {
    fallback = 'Sélectionnez un robot équipé d’une caméra.';
  }
  $('semantic-masks').replaceChildren(...(figures.length ? figures : [fallback]));
  const legend = cameras.find(r => r.semantic)?.semantic.legend || [];
  $('semantic-legend').replaceChildren(...legend.map(({name, color}) => {
    const label = document.createElement('span'), swatch = document.createElement('i');
    swatch.style.backgroundColor = color;
    label.append(swatch, name);
    return label;
  }));
}

function cancelSemantic() {
  for (const robot of robots) robot.semanticRequest?.abort();
  semanticPanelKey = null;
}

async function loadSemantic(robot) {
  if (robot.semanticRequest || performance.now() < (robot.semanticNext || 0)) return;
  const controller = new AbortController(), epoch = robot.epoch;
  robot.semanticRequest = controller;
  const timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch('/api/semantic', {method: 'POST', signal: controller.signal,
      headers: {'Content-Type': 'application/json'}, body: JSON.stringify({robot: robot.id, since: robot.semanticRevision})});
    if (!response.ok) throw new Error('Caméra indisponible (HTTP ' + response.status + ')');
    const buffer = await response.arrayBuffer(), offset = Number(response.headers.get('X-Metadata-Bytes'));
    const info = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 0, offset)));
    if (controller.signal.aborted || mode !== 'semantic' || store.get(robot.id) !== robot || epoch !== robot.epoch || epoch !== info.epoch) return;
    if (info.reset) {
      robot.semantic = robot.semanticData = robot.semanticLabels = robot.semanticRevision = null;
    }
    if (info.mask) {
      robot.semantic = info;
      if (info.revision !== robot.semanticRevision) {
        // On another machine the cloud comes as 16-bit counts (server: viewer/light.py).
        const rows = buffer.slice(offset);
        let data;
        if (info.packed) data = unpackCloud(rows, info.packed.origin, info.packed.step);
        else data = new Float32Array(rows);
        const palette = info.legend.map(c => parseInt(c.color.slice(1), 16));
        const labels = new Uint8Array(data.length / 4);
        for (let i = 0; i < labels.length; i++) {
          const offset = i * 4 + 3;
          labels[i] = data[offset];
          data[offset] = palette[labels[i]];
        }
        robot.semanticLabels = labels;
        robot.semanticData = data;
        robot.semanticRevision = info.revision;
      }
    }
    robot.semanticNote = info.status || (info.count ? number(info.count) + ' points classés' : 'Masque reçu · en attente du LiDAR synchronisé');
  } catch (error) {
    if (!controller.signal.aborted) robot.semanticNote = error.message;
  } finally {
    clearTimeout(timeout);
    robot.semanticRequest = null;
    const pause = remote ? SEMANTIC_PAUSE_REMOTE_MS : SEMANTIC_PAUSE_MS;
    robot.semanticNext = performance.now() + pause;
    updateSemanticPanel();
    requestDraw();
  }
}

function pollSemantic() {
  updateSemanticPanel();
  if (mode === 'semantic' && !document.hidden && !spectator && !switching) {
    for (const robot of semanticCameras()) loadSemantic(robot);
  }
}
document.addEventListener('visibilitychange', () => document.hidden ? cancelSemantic() : pollSemantic());
setInterval(() => {
  for (const robot of robots) {
    if (robot.cameraOn && listed) { const card = $(`robot-${robot.id}`); if (card) cameraView(robot, card); }
    if (mode === 'rgb' && robot.camera?.supported) loadRgb(robot);
  }
  pollSemantic();
}, 280);

function liveView(robot, card) {
  // What this robot sees right now: its own scan, centred on it, heading up.
  if (robot.cameraOn) return;       // the card shows the camera instead
  const view0 = card.querySelector('canvas');
  if (view0.width !== 352) { view0.width = 352; view0.height = 234; card.drawn = null; }
  const state = `${robot.scanVersion}|${mode}|${[...hidden]}`;
  if (card.drawn === state || !robot.pose || !robot.scanData?.length) return;
  card.drawn = state;
  const view = card.querySelector('canvas'), context = view.getContext('2d');
  const w = view.width, h = view.height, scale = h / 2 / LIVE_RADIUS, data = robot.scanData;
  const image = context.createImageData(w, h), pixels = image.data;
  const [px, py, , yaw] = robot.pose, c = Math.cos(yaw), s = Math.sin(yaw);
  const view3 = options(), rgb = hexRGB(robot.color);
  for (let i = 0; i < data.length; i += 4) {
    const label = data[i + 3];
    if (hidden.has(label)) continue;
    const dx = data[i] - px, dy = data[i + 1] - py;
    const x = Math.round(w / 2 - (-dx * s + dy * c) * scale), y = Math.round(h / 2 - (dx * c + dy * s) * scale);
    if (x < 0 || x >= w - 1 || y < 0 || y >= h - 1) continue;
    const color = cloudColor(label, data[i + 2], rgb, view3);
    for (let k = 0; k < 4; k++) {
      const target = ((y + (k >> 1)) * w + x + (k & 1)) * 4;
      pixels[target] = color[0]; pixels[target + 1] = color[1]; pixels[target + 2] = color[2]; pixels[target + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
  context.fillStyle = robot.color; context.beginPath();
  context.moveTo(w / 2, h / 2 - 10); context.lineTo(w / 2 - 7, h / 2 + 8); context.lineTo(w / 2, h / 2 + 4);
  context.lineTo(w / 2 + 7, h / 2 + 8); context.closePath(); context.fill();
}
function cards() {
  $('robots').classList.toggle('open', listed);
  $('title').setAttribute('aria-expanded', String(listed));
  $('title-count').textContent = robots.length ? String(robots.length) : '';
  for (const robot of robots) {
    let card = $(`robot-${robot.id}`);
    if (!card) {
      card = document.createElement('div');
      card.id = `robot-${robot.id}`; card.className = 'robot'; card.tabIndex = 0; card.setAttribute('role', 'button');
      card.style.setProperty('--robot', robot.color);
      const view = document.createElement('canvas'); view.width = 352; view.height = 234;
      const name = document.createElement('div'); name.className = 'name';
      const label = document.createElement('span'); label.textContent = robot.name;
      name.append(document.createElement('i'), label);
      const eye = document.createElement('button'); eye.className = 'eye';
      eye.innerHTML = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M1.5 8S4 3.5 8 3.5 14.5 8 14.5 8 12 12.5 8 12.5 1.5 8 1.5 8Z"/><circle cx="8" cy="8" r="1.8"/></svg>';
      eye.onclick = event => {
        event.stopPropagation();
        muted.has(robot.id) ? muted.delete(robot.id) : muted.add(robot.id);
        refresh();
      };
      const cam = document.createElement('button'); cam.className = 'cam';
      cam.innerHTML = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2 5.5h2.2l1-1.5h5.6l1 1.5H14v7H2z"/><circle cx="8" cy="8.8" r="2.1"/></svg>';
      cam.onclick = event => {
        event.stopPropagation();
        robot.cameraOn = !robot.cameraOn; robot.cameraMisses = 0; robot.cameraNote = 0;
        refresh();
      };
      card.append(cam);
      const task = document.createElement('div'); task.className = 'task'; task.hidden = true;
      task.append(document.createElement('i'), document.createElement('span'));
      card.append(view, name, task, eye); $('robots').append(card);
      // A click follows the robot and, if it can be driven, picks it: the next click on the map sends it there.
      card.onclick = () => {
        focus = focus === robot.id ? null : robot.id;
        if (focus) selected = taskOf(robot) && !spectator ? robot.id : selected;
        else if (selected === robot.id) selected = null;
        refresh(); if (!focus) fit();
      };
      card.onkeydown = event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); card.click(); } };
    }
    const offline = !robot.pose, isMuted = muted.has(robot.id);
    card.classList.toggle('offline', offline);
    card.classList.toggle('stale', !offline && !fresh(robot));
    card.classList.toggle('focus', focus === robot.id);
    card.classList.toggle('picked', selected === robot.id);
    card.classList.toggle('muted', isMuted);
    card.setAttribute('aria-pressed', String(focus === robot.id));
    card.title = robot.error || (focus === robot.id ? 'Revenir à la carte commune'
      : taskOf(robot) && !spectator ? `Suivre ${robot.name} et le choisir pour l’envoyer à un point de la carte` : `Suivre ${robot.name}`);
    const eye = card.querySelector('.eye');
    eye.hidden = offline;
    eye.title = isMuted ? 'Afficher dans la carte commune' : 'Retirer de la carte commune';
    eye.setAttribute('aria-label', `${eye.title} : ${robot.name}`);
    // Camera: the button only exists for robots that may have one.
    const cam = card.querySelector('.cam'), noCamera = performance.now() - (robot.cameraNote || -1e9) < 5000;
    cam.hidden = offline || !robot.camera?.supported;
    card.classList.toggle('camera', Boolean(robot.cameraOn));
    cam.title = robot.cameraOn ? 'Revenir à la vue LiDAR' : 'Voir la caméra de ce robot';
    cam.setAttribute('aria-label', `${cam.title} : ${robot.name}`); cam.setAttribute('aria-pressed', String(Boolean(robot.cameraOn)));
    // What this robot is doing, in one line; a map correction takes it over for a moment.
    const task = taskOf(robot), line = card.querySelector('.task');
    line.hidden = !task && !robot.notice && !noCamera && !(robot.cameraOn && !robot.camera?.live);
    if (noCamera) {
      line.dataset.status = 'nolidar'; line.querySelector('span').textContent = 'Pas de caméra sur ce robot'; line.title = '';
    } else if (robot.cameraOn && !robot.camera?.live) {
      line.dataset.status = 'waiting'; line.querySelector('span').textContent = 'Recherche de la caméra…'; line.title = '';
    } else if (robot.notice) {
      line.dataset.status = 'notice';
      line.querySelector('span').textContent = robot.notice[0].toUpperCase() + robot.notice.slice(1);
      line.title = robot.notice;
    } else if (task) {
      line.dataset.status = task.status;
      line.querySelector('span').textContent = task.text;
      line.title = task.status === 'moving' ? `Commande : ${task.v.toLocaleString('fr-FR')} m/s, ${task.w.toLocaleString('fr-FR')} rad/s` : task.text;
    }
    if (!offline && listed) liveView(robot, card);
  }
}
function refresh() {
  for (const button of document.querySelectorAll('[data-mode]')) button.classList.toggle('on', button.dataset.mode === mode);
  document.querySelector('[data-mode=heatmap]').setAttribute('aria-pressed', String(mode === 'heatmap'));
  for (const button of document.querySelectorAll('[data-class]')) {
    const on = !hidden.has(Number(button.dataset.class));
    button.classList.toggle('on', on); button.setAttribute('aria-pressed', String(on));
  }
  // Scenes: the robots in direct, or one of the local demos. One button each.
  const scenes = $('scenes');
  scenes.hidden = spectator || scene === null || sceneList.length < 2;
  if (scenes.dataset.key !== sceneList.map(item => item.id).join()) {
    scenes.dataset.key = sceneList.map(item => item.id).join();
    scenes.replaceChildren(...sceneList.map(item => {
      const choice = document.createElement('button');
      choice.dataset.scene = item.id; choice.textContent = item.label; choice.title = item.title;
      choice.onclick = () => changeScene(item.id);
      return choice;
    }));
  }
  for (const choice of scenes.children) {
    choice.classList.toggle('on', choice.dataset.scene === scene); choice.disabled = switching;
    choice.setAttribute('aria-pressed', String(choice.dataset.scene === scene));
  }
  const button = $('explore');
  button.hidden = !mission?.available || spectator;
  $('reset').hidden = spectator;      // only the machine that runs the viewer commands
  // The assistant gives orders: not for a spectator (assistant.js), nor where it is off (OPTIMUS_ASSISTANT=0).
  $('talk').parentElement.hidden = spectator || !assistantOn;
  if (!assistantOn) $('assistant').hidden = true;
  if (spectator) $('assistant').hidden = true;
  button.parentElement.hidden = button.hidden;      // no empty group, no stray separator
  $('title').title = spectator ? 'Afficher ou masquer les robots — vous êtes spectateur, en lecture seule' : 'Afficher ou masquer les robots';
  if (mission?.available) {
    // "Stop" as long as something of ours may be moving: the fleet explores, or a robot is on its way to a point.
    const driving = Boolean(mission.driving);
    button.classList.toggle('live', driving);
    button.querySelector('span').textContent = driving ? 'Arrêter' : 'Explorer';
    button.title = driving ? 'Arrêter tous les robots (Échap)' : 'Lancer l’exploration : les robots se déplacent';
    button.setAttribute('aria-pressed', String(driving));
  }
  // The picked robot, and what the next click on the map will do.
  if (selected && (spectator || !mission?.robots?.[selected] || !store.get(selected))) selected = null;
  const chosen = selected && store.get(selected), order = $('order');
  order.hidden = !chosen;
  canvas.classList.toggle('aim', Boolean(chosen));
  if (chosen) {
    const text = `${chosen.name} — cliquer sur la carte pour l’y envoyer`, held = Boolean(taskOf(chosen)?.manual);
    order.style.setProperty('--robot', chosen.color);
    if ($('order-text').textContent !== text) $('order-text').textContent = text;
    $('order-release').hidden = !held;
    $('order-release').title = mission.active ? 'Ce robot reprend l’exploration avec les autres' : 'Ce robot s’arrête';
  }
  document.querySelector('[data-mode=explore]').hidden = !mission?.available;
  const semanticButton = document.querySelector('[data-mode=semantic]');
  semanticButton.hidden = spectator;
  semanticButton.setAttribute('aria-pressed', String(mode === 'semantic'));
  $('semantic-panel').hidden = mode !== 'semantic';
  document.querySelector('[data-mode=rgb]').hidden = !robots.some(r => r.camera?.supported);
  cards(); roster(); priorities(); requestDraw();
}

// --- Data -----------------------------------------------------------------
// A cloud packed for a viewer on the network (server: viewer/light.py): rows of four
// 16-bit numbers, x, y, z counted in steps around an origin, then the class.
// Returns the rows as floats (x, y, z in metres, class), as the full clouds are.
function unpackCloud(buffer, origin, step) {
  const packed = new Int16Array(buffer);
  const data = new Float32Array(packed.length);
  for (let i = 0; i < packed.length; i += 4) {
    data[i] = origin[0] + packed[i] * step;
    data[i + 1] = origin[1] + packed[i + 1] * step;
    data[i + 2] = origin[2] + packed[i + 2] * step;
    data[i + 3] = packed[i + 3];
  }
  return data;
}
async function loadCloud(robot, layer) {
  const response = await fetch(`/api/cloud/${encodeURIComponent(robot.id)}/${layer}`, {signal: AbortSignal.timeout(10000)});
  if (!response.ok) throw new Error('Nuage indisponible');
  const epoch = Number(response.headers.get('X-Epoch')), version = Number(response.headers.get('X-Version'));
  const buffer = await response.arrayBuffer();
  const packed = response.headers.get('X-Packed') === 'int16';
  const rowBytes = packed ? 8 : 16;
  if (epoch !== robot.epoch || version < (robot[layer + 'Version'] || 0) || buffer.byteLength % rowBytes) return;
  let data;
  if (packed) {
    const origin = response.headers.get('X-Origin').split(',').map(Number);
    const step = Number(response.headers.get('X-Step'));
    data = unpackCloud(buffer, origin, step);
  } else {
    data = new Float32Array(buffer);
  }
  robot[layer + 'Data'] = data; robot[layer + 'Version'] = version;
  if (layer === 'map' && data.length) {
    // Height scale from the bulk of the map, ignoring the few extreme points.
    const sample = [];
    for (let i = 2; i < data.length; i += 4 * Math.max(1, Math.floor(data.length / 8000))) sample.push(data[i]);
    sample.sort((a, b) => a - b);
    robot.zRange = [sample[Math.floor(sample.length * .02)], sample[Math.floor(sample.length * .98)]];
    if (!framed) { framed = true; fit(); } else if (follow) aim = framing();
  }
  requestDraw();
}
async function loadElevation(robot) {
  const response = await fetch(`/api/cloud/${encodeURIComponent(robot.id)}/elevation`, {signal: AbortSignal.timeout(10000)});
  if (!response.ok) return;
  const epoch = Number(response.headers.get('X-Epoch')), version = Number(response.headers.get('X-Version'));
  const buffer = await response.arrayBuffer();
  if (epoch !== robot.epoch || version < (robot.elevationVersion || 0) || buffer.byteLength % 16) return;
  const rows = new Float32Array(buffer);
  robot.elevationRows = rows; robot.elevationVersion = version;
  robot.terrain = terrainMesh(rows, robot.elevation_cell || .25);
  const sample = [];
  for (let i = 2; i < rows.length; i += 4 * Math.max(1, Math.floor(rows.length / 16000))) if (rows[i] === rows[i]) sample.push(rows[i]);
  sample.sort((a, b) => a - b);
  if (sample.length) robot.terrainRange = [sample[Math.floor(sample.length * .02)], sample[Math.floor(sample.length * .98)]];
  requestDraw();
}
async function loadMap(robot) {
  if (robot.mapLoading || robot.map_version === (robot.mapVersion || 0)) return;
  robot.mapLoading = true;
  try { await Promise.all([loadCloud(robot, 'map'), loadElevation(robot)]); }
  catch (error) { console.error(error); } finally { robot.mapLoading = false; }
}
// The server changed scene: nothing of the previous one may stay on the page.
function forget() {
  cancelSemantic();
  heat = heatRequest = null; nextHeatPoll = 0;
  store.clear(); muted.clear(); robots = []; focus = null; selected = null;
  $('robots').replaceChildren();
  mission = null; missionRows = null; missionMesh = null; missionVersion = 0; watch = null; heat = null;
  rasters.mission = rasters.elevation = null; minimap = null;
  framed = false; follow = true; aim = null;
  renderer?.forget();
}
async function poll() {
  try {
    const response = await fetch('/api/state', {signal: AbortSignal.timeout(6000)});
    if (!response.ok) throw new Error('Serveur indisponible');
    const state = await response.json();
    mission = state.exploration || null;
    spectator = state.viewer?.local === false;
    remote = state.viewer?.light === true;
    assistantOn = state.viewer?.assistant !== false;
    sceneList = state.scenes || [];
    if (scene !== null && state.scene !== scene) forget();     // other robots, another world: start clean
    if (state.scene !== scene) { scene = state.scene; mode = scene === 'demo' || state.exploration?.sectors ? 'explore' : 'classes'; }
    watch = state.watch || null;
    robots = state.robots.map(status => {
      let robot = store.get(status.id);
      if (!robot) { robot = {}; store.set(status.id, robot); }
      if (robot.epoch !== status.epoch) {
        robot.scanData = new Float32Array(); robot.mapData = new Float32Array();
        robot.scanVersion = 0; robot.mapVersion = 0;
        robot.elevationRows = null; robot.terrain = null; robot.elevationVersion = 0; robot.terrainRange = null;
        robot.rgbData = null; robot.rgbVersion = 0;
        robot.semanticRequest?.abort();
        robot.semantic = robot.semanticData = robot.semanticLabels = robot.semanticRevision = robot.semanticNote = null;
      }
      return Object.assign(robot, status);
    });
    connected = true;
    if (mode === 'heatmap') loadHeat();
    for (const robot of robots) loadMap(robot);
    loadMission(); loadImportance();
    await Promise.all(robots.filter(r => r.version !== r.scanVersion).map(r => loadCloud(r, 'scan')));
  } catch (error) {
    connected = false;
  } finally {
    const live = robots.filter(fresh).length;
    $('status').classList.toggle('live', live > 0);
    $('status').setAttribute('aria-label', connected ? `${live} robot${live > 1 ? 's' : ''} en direct` : 'Connexion interrompue');
    refresh();
    // Over the network the answers take 0.1 to 0.2 s each (WiFi of the Patrol): with this
    // pause the page asks about four times a second. 500 ms before the clouds were packed.
    setTimeout(poll, remote ? 100 : 60);
  }
}

// --- Controls -------------------------------------------------------------
$('fit').onclick = () => { focus = null; refresh(); fit(); };
function setMode(next) {
  if (mode === 'semantic' && next !== mode) cancelSemantic();
  mode = next;
  if (mode === 'heatmap') {
    if (!heat) $('heat-note').textContent = 'Chargement…';
    loadHeat();
  }
  else { heat = heatRequest = null; nextHeatPoll = 0; }
  pollSemantic();
  if (mode === 'explore' && missionRows && !missionMesh) missionMesh = terrainMesh(missionRows, mission?.cell || .25, true);
  refresh();
}
for (const button of document.querySelectorAll('[data-mode]')) button.onclick = () => setMode(button.dataset.mode);
$('title').onclick = () => {
  listed = !listed;
  try { localStorage.setItem('optimus-robots', listed ? '1' : '0'); } catch (error) { /* private browsing */ }
  refresh();
};
$('explore').onclick = () => {
  if (mission?.driving) return command('stop');
  setMode('explore');
  command('start');
};
$('order-release').onclick = () => { if (selected) command('release', {robot: selected}); };
// The picked robot alone: it explores, or stops where it stands. The others are not touched.
$('order-explore').onclick = () => { if (selected) { setMode('explore'); command('explore', {robot: selected}); } };
$('order-park').onclick = () => { if (selected) command('park', {robot: selected}); };
$('order-close').onclick = () => select(null);
// Reset: the first click arms the button for three seconds, the second wipes every
// map on the server. Nothing can be brought back, so one click is not enough.
let armed = null;
function disarm() {
  clearTimeout(armed); armed = null;
  $('reset').classList.remove('armed'); $('reset').querySelector('span').textContent = '';
}
$('reset').onclick = async () => {
  if (!armed) {
    $('reset').classList.add('armed'); $('reset').querySelector('span').textContent = 'Effacer la carte ?';
    armed = setTimeout(disarm, 3000);
    return;
  }
  disarm();
  await command('reset');
  // Start from an empty page too; the camera will frame the new map when it comes.
  missionRows = null; missionMesh = null; rasters.mission = rasters.elevation = null;
  framed = false; follow = true; aim = null; focus = null;
  refresh();
};
// Live robots or a local demo: chosen on the machine that runs the viewer.
async function changeScene(next) {
  if (switching || next === scene) return;
  switching = true; refresh();
  try {
    await fetch('/api/scene', {method: 'POST', headers: {'Content-Type': 'application/json'},
                               body: JSON.stringify({scene: next}), signal: AbortSignal.timeout(30000)});
  } catch (error) { console.error(error); }
  switching = false; refresh();
}
// Escape always stops the robots, wherever the focus is; the robot picked is let go.
addEventListener('keydown', event => {
  if (event.key !== 'Escape' || spectator) return;
  if (mission?.available) command('stop');     // even when this page believes nothing moves
  if (selected) select(null);
});
for (const button of document.querySelectorAll('[data-class]')) button.onclick = () => {
  const label = Number(button.dataset.class);
  hidden.has(label) ? hidden.delete(label) : hidden.add(label);
  refresh();
};
function changeZoom(factor) { follow = false; zoom = Math.max(.2, Math.min(300, zoom * factor)); requestDraw(); }
canvas.addEventListener('wheel', event => { event.preventDefault(); changeZoom(Math.exp(-event.deltaY * .001)); }, {passive: false});
canvas.oncontextmenu = event => event.preventDefault();
let press = null;                   // where the pointer went down, while it may still be a click and not a drag
canvas.onpointerdown = event => {
  canvas.focus();
  dragging = [event.clientX, event.clientY, event.button === 2 || event.shiftKey];
  press = event.button === 0 && !event.shiftKey ? [event.clientX, event.clientY] : null;
  canvas.setPointerCapture(event.pointerId);
};
function pan(dx, dy) {
  follow = false;
  if (focus) { focus = null; refresh(); }
  const axes = basis();
  for (let k = 0; k < 3; k++) center[k] += (-axes.right[k] * dx + axes.up[k] * dy) / zoom;
}
canvas.onpointermove = event => {
  const box = canvas.getBoundingClientRect();
  if (!dragging) { canvas.classList.toggle('over', Boolean(robotAt(event.clientX - box.left, event.clientY - box.top))); return; }
  // A few pixels of tremor do not make a drag: the view stays still, and it is a click.
  if (press && Math.hypot(event.clientX - press[0], event.clientY - press[1]) < 4) return;
  press = null;
  const dx = event.clientX - dragging[0], dy = event.clientY - dragging[1];
  follow = false;
  if (!dragging[2] && !event.shiftKey) {
    azimuth += dx * .006;
    elevation = Math.max(.05, Math.min(Math.PI / 2 - .02, elevation + dy * .006));
  } else pan(dx, dy);
  dragging = [event.clientX, event.clientY, dragging[2]];
  requestDraw();
};
canvas.onpointerup = event => {
  const box = canvas.getBoundingClientRect(), click = dragging && press;
  dragging = press = null;
  if (click) clicked(event.clientX - box.left, event.clientY - box.top);
};
canvas.onpointercancel = () => { dragging = press = null; };
canvas.onkeydown = event => {
  const key = event.key.toLowerCase(), step = event.shiftKey ? 60 : 20;
  const moves = {z: [0, step], w: [0, step], arrowup: [0, step], s: [0, -step], arrowdown: [0, -step],
                 q: [step, 0], arrowleft: [step, 0], d: [-step, 0], arrowright: [-step, 0]};
  if (key === 'f') { $('fit').click(); return; }
  if (key === '+' || key === '=') { changeZoom(1.25); return; }
  if (key === '-') { changeZoom(.8); return; }
  if (!moves[key]) return;
  event.preventDefault(); pan(...moves[key]); requestDraw();
};
$('export').onclick = () => {
  const lines = [], view = options();
  for (const robot of shown()) {
    if (mode === 'semantic') {
      const data = robot.semanticData || [];
      for (let i = 0; i < data.length; i += 4) {
        const packed = data[i + 3];
        lines.push(`${data[i]} ${data[i + 1]} ${data[i + 2]} ${unpackRGB(packed).join(' ')} 0 ${robot.semanticLabels[i / 4]}`);
      }
      continue;
    }
    if (mode === 'rgb') {       // the camera-coloured points, as they are shown
      const data = robot.rgbData || [];
      for (let i = 0; i < data.length; i += 4) lines.push(`${data[i]} ${data[i + 1]} ${data[i + 2]} ${unpackRGB(data[i + 3]).join(' ')} 0 0`);
      continue;
    }
    const data = robot.mapData?.length ? robot.mapData : robot.scanData, rgb = hexRGB(robot.color);
    for (let i = 0; i < data.length; i += 4) {
      const label = data[i + 3];
      if (hidden.has(label)) continue;
      const color = cloudColor(label, data[i + 2], rgb, view).map(Math.round);
      lines.push(`${data[i]} ${data[i + 1]} ${data[i + 2]} ${color.join(' ')} ${label === 1 ? 1 : 0} ${label}`);
    }
  }
  if (!lines.length) return;
  const header = `ply\nformat ascii 1.0\nelement vertex ${lines.length}\nproperty float x\nproperty float y\nproperty float z\n`
    + 'property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar ground\nproperty uchar classification\nend_header\n';
  const url = URL.createObjectURL(new Blob([header, lines.join('\n')], {type: 'text/plain'}));
  const link = document.createElement('a'); link.href = url; link.download = `optimus-${Date.now()}.ply`; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
$('minimap').onclick = event => {
  if (!minimap?.toWorld) return;
  const box = event.currentTarget.getBoundingClientRect(), [x, y] = minimap.toWorld(event.clientX - box.left, event.clientY - box.top);
  focus = null; follow = false; center = [x, y, center[2]]; refresh();
};
new ResizeObserver(() => {
  const box = canvas.getBoundingClientRect(), ratio = Math.min(devicePixelRatio || 1, 2);
  width = box.width; height = box.height;
  canvas.width = width * ratio; canvas.height = height * ratio;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  draw();
}).observe(canvas);
poll();
