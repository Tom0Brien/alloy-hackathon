// Replica web app: scan -> adjust -> robot -> task -> test (your layout + a harder version) -> results.
// Scene editing follows Nick's capture/overlay/editor.js; the USD comes from the shared capture/usd_export.js.
'use strict';
const $ = id => document.getElementById(id);
const view = new TaskView($('view'));
const MOBILE = {compact_franka: 35, ridgeback_franka: 65};  // footprint radius used by the spec checks, cm
const COLORS = {desk: [181, 150, 104], target: [226, 92, 52], clutter: [112, 132, 160], bin: [58, 156, 104],
  robot: [62, 68, 82], floor: [226, 228, 222], leg: [140, 112, 78]};
const ROBOTS = {
  franka_pedestal: {name: 'Arm on a stand', blurb: 'A fixed arm beside the work surface. Reaches about 85 cm.', icon: 'stand'},
  compact_franka: {name: 'Compact mobile robot', blurb: 'Drives up to the work surface. Fits tight spaces.', icon: 'compact'},
  ridgeback_franka: {name: 'Large mobile robot', blurb: 'A bigger base for open rooms and floor bins.', icon: 'large'},
};
const S = {step: 1, images: [], scene: null, meshes: null, groups: null, rootOf: new Map(), active: null, blocked: true,
  roles: new Map(), robot: 'franka_pedestal', robots: [], bin: null, binSurface: 'desk', robotPose: null, robotPlaced: false,
  mode: 'target', prepared: null, status: null, captureId: null, openai: false, hasHistory: false};
let controller, mediaUrl, captureVersion = 0, editVersion = 0, checkTimer, drag = null, poll = null, alloyPoll = null;

async function post(path, data, signal) {
  const response = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data), signal});
  const result = await response.json();
  if (!response.ok) throw Error(result.error || 'Something went wrong. Try again.');
  return result;
}
async function get(path) {
  const response = await fetch(path), result = await response.json();
  if (!response.ok) throw Error(result.error || 'Something went wrong. Try again.');
  return result;
}
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const fileUrl = (path, download) => '/files/' + path.split('/').map(encodeURIComponent).join('/') + (download ? '?download=1' : '');
const deskH = () => Math.max(30, Math.min(110, $('deskHeight').valueAsNumber || 74));
const mobile = () => S.robot in MOBILE;
const fmt = (v, d = 2) => Number(v).toFixed(d);
const pretty = name => { const s = String(name).replace(/[_-]+/g, ' ').trim(); return s.charAt(0).toUpperCase() + s.slice(1); };
const list = items => items.length < 3 ? items.join(' and ') : items.slice(0, -1).join(', ') + ' and ' + items.at(-1);

// ------------------------------------------------------------------ steps
function allowed(step) {
  if (step <= 1) return true;
  if (step <= 4) return !!S.scene;
  if (step === 5) return (!!S.scene && targets().length > 0) || !!S.prepared;
  return !!S.status || S.hasHistory;
}
function go(step) {
  if (!allowed(step)) return;
  S.step = step;
  document.body.className = 'step-' + step;
  document.querySelectorAll('.pane').forEach(p => p.hidden = +p.dataset.pane !== step);
  document.querySelectorAll('#steps button').forEach(b => {
    const n = +b.dataset.step;
    b.disabled = !allowed(n); b.classList.toggle('on', n === step); b.classList.toggle('done', n < step && allowed(n));
    b.setAttribute('aria-current', n === step ? 'step' : 'false');
  });
  const showScene = !!S.scene && step >= 2 && step <= 5;
  $('view').hidden = $('viewTools').hidden = !showScene;
  $('results').hidden = step !== 6;
  if (step !== 5 && S.preview) S.preview = null;
  if (step === 4) { view.top(); setMode(S.mode); }
  if (step === 6) renderResults();
  hint(); redraw();
}
document.querySelectorAll('#steps button').forEach(b => b.onclick = () => go(+b.dataset.step));
document.querySelectorAll('.next').forEach(b => b.onclick = () => go(+b.dataset.next));
function refreshSteps() { document.querySelectorAll('#steps button').forEach(b => b.disabled = !allowed(+b.dataset.step)); }

// ------------------------------------------------------------------ 1 scan
const drop = $('drop');
drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
drop.ondragleave = drop.ondrop = () => drop.classList.remove('over');
$('source').onchange = async () => {
  const version = ++captureVersion;
  controller?.abort(); controller = new AbortController();
  S.images = []; $('thumbs').replaceChildren(); $('generate').disabled = true;
  if (mediaUrl) URL.revokeObjectURL(mediaUrl);
  const file = $('source').files[0]; if (!file) return;
  mediaUrl = URL.createObjectURL(file);
  status('');
  try {
    let views;
    if (file.type.startsWith('video/') || /\.(mov|mp4|webm)$/i.test(file.name)) {
      status('Picking the clearest frames from your video…');
      const sample = await extractViews(mediaUrl, controller.signal);
      const last = sample.candidates.at(-1);
      views = [...sample.chosen.filter(v => v.time !== last.time), last];
    } else {
      const img = new Image(); img.src = mediaUrl; await img.decode();
      const thumb = document.createElement('canvas'), scale = Math.min(1, 1280 / Math.max(img.width, img.height));
      thumb.width = Math.round(img.width * scale); thumb.height = Math.round(img.height * scale);
      thumb.getContext('2d').drawImage(img, 0, 0, thumb.width, thumb.height);
      views = [{image: thumb.toDataURL('image/jpeg', .85)}];
    }
    if (version !== captureVersion) return;
    S.images = views.map(v => v.image).slice(0, 6);
    for (const v of views.slice(0, 6)) {
      const fig = document.createElement('figure'), img = document.createElement('img'), cap = document.createElement('figcaption');
      img.src = v.image; img.alt = ''; cap.textContent = v.time === undefined ? 'Photo' : v.time.toFixed(1) + ' s';
      fig.append(img, cap); $('thumbs').append(fig);
    }
    $('generate').disabled = false;
    status(S.openai ? `${S.images.length} frame(s) ready. Build your scene when you're ready.`
      : 'Building a scene from video needs an OpenAI key in the .env file. You can try the sample scene meanwhile.', !S.openai);
  } catch (e) { if (version === captureVersion) status(e.message, true); }
};
function status(text, bad) { $('status').textContent = text; $('status').classList.toggle('bad', !!bad); }
$('generate').onclick = async () => {
  const reference = {};
  for (const [id, key] of [['width', 'desk_width_cm'], ['depth', 'desk_depth_cm']]) {
    if (!$(id).reportValidity()) return; if ($(id).value !== '') reference[key] = $(id).valueAsNumber;
  }
  const version = captureVersion;
  $('generate').disabled = true; status('Building your scene. This takes 30–60 seconds…');
  try {
    const result = await post('/generate', {images: S.images, reference}, controller.signal);
    if (version !== captureVersion) return;
    loadScene(result, 'capture');
  } catch (e) { if (version === captureVersion) status(e.message, true); }
  finally { $('generate').disabled = false; }
};
$('example').onclick = async () => {
  try { loadScene(await post('/api/example', {}), 'example'); } catch (e) { status(e.message, true); }
};

function groupParts(scene) {
  const parents = new Map(scene.attachments.map(a => [a.child, a.parent])), grouped = new Map();
  for (const part of scene.objects) {
    let root = part.name; const seen = new Set();
    while (parents.has(root)) { if (seen.has(root)) throw Error('Cyclic attachment at ' + root); seen.add(root); root = parents.get(root); }
    if (!grouped.has(root)) grouped.set(root, []);
    grouped.get(root).push(part);
  }
  return grouped;
}
function loadScene(result, source) {
  S.scene = result.scene; S.meshes = result.meshes; S.groups = groupParts(S.scene);
  S.rootOf = new Map(); S.roles = new Map();
  for (const [root, parts] of S.groups) {
    parts.forEach(p => S.rootOf.set(p.name, root));
    const head = parts.find(p => p.name === root) || parts[0];
    S.roles.set(root, /\bcans?\b/i.test(head.category || '') || /_can\b|^can\b/i.test(root) ? 'target' : 'clutter');
  }
  S.captureId = (source === 'example' ? 'sample-' : 'scan-') + new Date().toISOString().replace(/[-:]/g, '').replace(/\..*/, '').replace('T', '-');
  $('sceneName').value = S.captureId;
  if (Number.isFinite($('refHeight').valueAsNumber)) $('deskHeight').value = $('refHeight').valueAsNumber;
  S.prepared = null; $('prepOut').replaceChildren(); $('runBox').hidden = true;
  $('selected').replaceChildren(...Array.from(S.groups.keys(), n => new Option(pretty(n), n)));
  view.bind(S.scene, S.meshes);
  setRobot(S.robot);
  for (const root of targets()) if (!reachable(root)) S.roles.set(root, 'clutter');
  choose(S.groups.keys().next().value);
  finishCheck(result);
  $('sceneSummary').textContent = `We found ${S.groups.size} object${S.groups.size === 1 ? '' : 's'} on a ${S.scene.desk_width_cm} × ${S.scene.desk_depth_cm} cm surface.`;
  status('');
  renderRoles();
  go(2);
}

// ------------------------------------------------------------------ drawing
view.colorOf = part => {
  if (part.color) return part.color;
  if (part.kind === 'desk') return COLORS.desk;
  return S.roles.get(S.rootOf.get(part.name)) === 'target' ? COLORS.target : COLORS.clutter;
};
function box(name, kind, x, y, z, width, depth, height, color, extra = {}) {
  return {name, kind, shape: 'box', x, y, z, width, depth, height, yaw: 0, tilt: 0, color, mesh: prism('box', width, depth, height), ...extra};
}
function cyl(name, kind, x, y, z, radius, height, color, extra = {}) {
  return {name, kind, shape: 'cylinder', x, y, z, width: 2 * radius, depth: 2 * radius, height, yaw: 0, tilt: 0, color,
    mesh: prism('cylinder', 2 * radius, 2 * radius, height), ...extra};
}
function updateExtras() {
  if (!S.scene) return;
  const W = S.scene.desk_width_cm, D = S.scene.desk_depth_cm, H = deskH(), extras = [];
  view.margin = mobile() ? 150 : 40;
  const size = Math.max(W, D) + 2 * view.margin;
  extras.push(box('floor', 'floor', W / 2, D / 2, -H - 1, size, size, 2, COLORS.floor, {under: true, frame: false, pickable: false}));
  for (const [x, y] of [[4, 4], [W - 4, 4], [4, D - 4], [W - 4, D - 4]])
    extras.push(box('leg', 'leg', x, y, -(H + 3) / 2, 5, 5, H - 3, COLORS.leg, {under: true, pickable: false}));
  if (S.bin) {
    const floor = S.binSurface === 'floor', inner = floor ? 30 : 22, wall = floor ? 30 : 12, t = 1, z0 = floor ? -H : 0;
    const [bx, by] = S.bin, o = inner / 2 + t / 2, tag = {draggable: 'bin', frame: false};
    extras.push(box('bin', 'bin', bx, by, z0 + .5, inner + 2 * t, inner + 2 * t, 1, COLORS.bin, {...tag, label: 'Bin'}));
    for (const [dx, dy, w, d] of [[-o, 0, t, inner + 2 * t], [o, 0, t, inner + 2 * t], [0, -o, inner, t], [0, o, inner, t]])
      extras.push(box('bin-wall', 'bin', bx + dx, by + dy, z0 + wall / 2, w, d, wall, [96, 178, 128], tag));
  }
  if (S.robotPose) {
    const [rx, ry, yaw] = S.robotPose, tag = {draggable: 'robot', frame: false}, label = 'Robot';
    if (mobile()) {
      const deg = yaw * 180 / Math.PI;
      if (S.robot === 'ridgeback_franka') extras.push({...box('base', 'robot', rx, ry, -H + 15, 96, 79, 30, COLORS.robot, tag), yaw: deg});
      else extras.push(cyl('base', 'robot', rx, ry, -H + 15, 28, 30, COLORS.robot, tag));
      extras.push(cyl('column', 'robot', rx, ry, -H + 30 + (H - 10) / 2, 8, H - 10, [92, 98, 112], tag));
      const nose = 20, c = Math.cos(yaw), s = Math.sin(yaw);
      extras.push({...box('heading', 'robot', rx + c * nose, ry + s * nose, -H + 31, 22, 6, 2, COLORS.target, tag), yaw: deg});
      extras.push(cyl('arm', 'robot', rx, ry, 12, 7, 24, [92, 98, 112], {...tag, label}));
    } else {
      extras.push(box('pedestal', 'robot', rx, ry, -H / 2, 25, 25, H, COLORS.robot, tag));
      extras.push(cyl('arm', 'robot', rx, ry, 17, 7, 34, [92, 98, 112], {...tag, label}));
    }
  }
  view.extras = extras;
}
function redraw() {
  if (!S.scene) return;
  const preview = S.step === 5 && S.preview;
  $('previewBar').hidden = !preview;
  if (preview) {
    view.scene = preview.scene; view.meshes = preview.meshes; view.extras = preview.extras; view.margin = preview.margin;
    view.draw();
    return;
  }
  view.scene = S.scene; view.meshes = S.meshes;
  updateExtras();
  view.draw(new Set((S.step === 2 ? S.groups?.get(S.active) || [] : []).map(o => o.name)));
}

// ------------------------------------------------------------------ 2 adjust (Nick's editor behaviour)
function choose(name) {
  S.active = name; $('selected').value = name || '';
  const parts = S.groups?.get(name);
  for (const id of ['x', 'y', 'angle']) $(id).disabled = !parts;
  if (parts) { const root = parts.find(p => p.name === name) || parts[0];
    $('x').value = fmt(root.x, 1); $('y').value = fmt(root.y, 1); $('angle').value = fmt(root.yaw, 0); }
  redraw();
}
function finishCheck({errors = [], warnings = []}) {
  $('issues').textContent = errors.length ? 'Some objects overlap or float: ' + errors.join('. ') + '. Drag them apart before continuing.'
    : warnings.length ? 'Everything sits properly. A few objects hang over the edge slightly, which is fine.' : 'Everything sits properly.';
  $('issues').classList.toggle('bad', errors.length > 0);
  S.blocked = errors.length > 0;
  refreshSteps(); taskChecks();
}
function validate() {
  const version = ++editVersion; clearTimeout(checkTimer); S.blocked = true;
  checkTimer = setTimeout(async () => {
    try { const result = await post('/check', S.scene); if (version === editVersion) finishCheck(result); }
    catch (e) { if (version === editVersion) $('issues').textContent = e.message; }
  }, 120);
}
function transform(dx, dy, degrees) {
  if (!S.scene || !S.active) return;
  const parts = S.groups.get(S.active), root = parts.find(p => p.name === S.active) || parts[0];
  const x = root.x, y = root.y, angle = degrees * Math.PI / 180, c = Math.cos(angle), s = Math.sin(angle);
  const move = (px, py) => [x + dx + (px - x) * c - (py - y) * s, y + dy + (px - x) * s + (py - y) * c];
  for (const part of parts) {
    [part.x, part.y] = move(part.x, part.y);
    if (part.hinge) [part.hinge[0], part.hinge[1]] = move(part.hinge[0], part.hinge[1]);
    part.yaw += degrees;
  }
  S.prepared = null;
  choose(S.active); validate();
}
$('selected').onchange = () => choose($('selected').value);
for (const [id, key] of [['x', 'x'], ['y', 'y'], ['angle', 'yaw']]) {
  $(id).onchange = () => {
    if (!Number.isFinite($(id).valueAsNumber)) { choose(S.active); return; }
    const parts = S.groups.get(S.active), root = parts.find(p => p.name === S.active) || parts[0];
    const delta = $(id).valueAsNumber - root[key];
    transform(key === 'x' ? delta : 0, key === 'y' ? delta : 0, key === 'yaw' ? delta : 0);
  };
}
$('deskHeight').onchange = () => { S.prepared = null; redraw(); taskChecks(); };
function clutterAssemblies() {
  return [...S.groups.entries()].filter(([root, parts]) => parts.length > 1 && S.roles.get(root) !== 'target')
    .map(([root, parts]) => ({root, parts, index: S.scene.objects.findIndex(o => o.name === root) + 1}));
}
// The adaptive designer moves an attached assembly (laptop base + screen) as one unit only when each member is
// its own protected clutter prim, so the assembly group itself carries no label in the test export.
function exportForTest() {
  let usd = exportUsd();
  for (const {index} of clutterAssemblies())
    usd = usd.replace(new RegExp(`(def Xform "Assembly_${index}" \\()\\s*customData = \\{[\\s\\S]*?\\n    \\}\\n    \\)`), '$1\n    )');
  return usd;
}
function memberPath(index, part) {
  const i = S.scene.objects.indexOf(part) + 1;
  return `/Workspace/Assembly_${index}/Object_${i}_${part.name.replace(/[^A-Za-z0-9_]/g, '_')}`;
}
function exportUsd() {
  return objectScene(S.scene.objects, S.scene.desk_width_cm, S.scene.desk_depth_cm, S.scene.desktop_shape, S.scene.attachments, {
    deskHeightCm: deskH(), captureId: S.captureId, time: new Date().toISOString(),
    tool: 'webapp/server.py (scan, adjust, task)', accepted: null, revisions: null});
}
function download(name, text, type = 'text/plain') {
  const url = URL.createObjectURL(new Blob([text], {type})), a = document.createElement('a');
  a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 5000);
}
$('downloadUsd').onclick = () => { if (S.scene) download(($('sceneName').value || 'scene') + '.usda', exportUsd()); };

// ------------------------------------------------------------------ canvas interaction
function pointer(e) { const r = $('view').getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
function planeZ(kind) {  // the horizontal plane a marker sits on, cm (desk top = 0)
  if (kind === 'bin') return S.binSurface === 'floor' ? -deskH() : 0;
  return mobile() ? -deskH() + 30 : 0;
}
function placeAt(kind, sx, sy) {
  const xy = view.groundAt(sx, sy, planeZ(kind)); if (!xy) return;
  if (kind === 'bin') S.bin = xy;
  else { S.robotPose = [xy[0], xy[1], S.robotPose?.[2] || 0]; S.robotPlaced = true; }
  S.prepared = null; redraw(); taskChecks();
}
function toggleTarget(root) {
  S.roles.set(root, S.roles.get(root) === 'target' ? 'clutter' : 'target');
  S.prepared = null; renderRoles(); taskChecks(); refreshSteps(); redraw();
}
$('view').onpointerdown = e => {
  if (!S.scene || drag) return;
  const [sx, sy] = pointer(e), part = view.hit(sx, sy);
  let kind = 'orbit';
  if (e.button === 2 || e.shiftKey) kind = 'orbit';
  else if (S.step === 4 && S.mode === 'bin') { placeAt('bin', sx, sy); kind = 'bin'; }
  else if (S.step === 4 && S.mode === 'robot') { placeAt('robot', sx, sy); kind = 'robot'; }
  else if (part?.draggable && S.step >= 3 && S.step <= 4) kind = part.draggable;
  else if (part?.kind === 'object' && S.step === 4) { toggleTarget(S.rootOf.get(part.name)); return; }
  else if (part?.kind === 'object' && S.step === 2) { choose(S.rootOf.get(part.name)); kind = 'object'; }
  if (kind === 'orbit' && (e.button === 2 || e.shiftKey)) kind = 'pan';
  drag = {id: e.pointerId, x: e.clientX, y: e.clientY, kind};
  $('view').setPointerCapture(e.pointerId);
};
$('view').onpointermove = e => {
  if (!drag || drag.id !== e.pointerId) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
  if (drag.kind === 'object') transform(...view.groundDelta(dx, dy), 0);
  else if (drag.kind === 'bin' || drag.kind === 'robot') placeAt(drag.kind, ...pointer(e));
  else if (drag.kind === 'pan') { const [gx, gy] = view.groundDelta(dx, dy); view.pan[0] -= gx; view.pan[1] -= gy; redraw(); }
  else { view.azimuth -= dx * .01; view.elevation = Math.max(.22, Math.min(Math.PI / 2, view.elevation + dy * .01)); redraw(); }
};
$('view').onpointerup = $('view').onpointercancel = e => { if (drag?.id === e.pointerId) drag = null; };
$('view').oncontextmenu = e => e.preventDefault();
$('view').addEventListener('wheel', e => {
  if (!S.scene) return; e.preventDefault();
  view.zoom = Math.max(.35, Math.min(5, view.zoom * Math.exp(-e.deltaY * .0015))); redraw();
}, {passive: false});
$('top').onclick = () => { view.top(); redraw(); };
$('orbit').onclick = () => { view.home(); redraw(); };
function hint() {
  const text = {2: 'Drag an object to move it', 3: 'Drag the robot to move it', 5: 'Drag to look around · right-drag to pan · scroll to zoom',
    4: {target: 'Click the objects the robot should move', bin: 'Click where the bin goes', robot: 'Click where the robot starts'}[S.mode]}[S.step] || '';
  $('hint').textContent = text;
  $('view').classList.toggle('placing', S.step === 4 && (S.mode === 'bin' || S.mode === 'robot'));
}

// ------------------------------------------------------------------ 3 robot
const ICONS = {
  stand: '<svg viewBox="0 0 64 64" aria-hidden="true"><rect x="10" y="40" width="44" height="4" rx="2" fill="#b5966a"/><rect x="4" y="30" width="12" height="30" rx="2" fill="#3e4452"/><path d="M10 30 L18 14 L34 20" stroke="#5c6270" stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"/><circle cx="36" cy="22" r="3.5" fill="#d8572f"/></svg>',
  compact: '<svg viewBox="0 0 64 64" aria-hidden="true"><rect x="30" y="34" width="30" height="4" rx="2" fill="#b5966a"/><ellipse cx="16" cy="54" rx="13" ry="5" fill="#3e4452"/><rect x="13" y="24" width="6" height="28" rx="2" fill="#5c6270"/><path d="M16 24 L26 14 L38 24" stroke="#5c6270" stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"/><circle cx="40" cy="26" r="3.5" fill="#d8572f"/></svg>',
  large: '<svg viewBox="0 0 64 64" aria-hidden="true"><rect x="34" y="34" width="28" height="4" rx="2" fill="#b5966a"/><rect x="2" y="46" width="30" height="12" rx="3" fill="#3e4452"/><rect x="14" y="24" width="6" height="22" rx="2" fill="#5c6270"/><path d="M17 24 L28 14 L40 24" stroke="#5c6270" stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"/><circle cx="42" cy="26" r="3.5" fill="#d8572f"/></svg>',
};
function setRobot(id) {
  S.robot = id;
  const D = S.scene?.desk_depth_cm || 60;
  S.binSurface = mobile() ? $('binSurface').value : 'desk';
  S.robotPose = mobile() ? [-90, -70, 0] : [-15, D / 2, 0];  // the pipeline's defaults, in the capture frame
  S.robotPlaced = false; S.bin = null; S.prepared = null;
  $('binSurfaceRow').hidden = !mobile(); $('yawRow').hidden = !mobile(); $('robotYaw').value = 0;
  document.querySelectorAll('.robot').forEach(c => { c.classList.toggle('on', c.dataset.id === id); c.querySelector('input').checked = c.dataset.id === id; });
  taskChecks(); redraw();
}
function renderRobots() {
  const order = Object.keys(ROBOTS);
  const robots = [...S.robots].sort((a, b) => (order.indexOf(a.id) + 1 || 99) - (order.indexOf(b.id) + 1 || 99));
  $('robots').replaceChildren(...robots.map(r => {
    const info = ROBOTS[r.id] || {name: pretty(r.id), blurb: r.label, icon: 'stand'};
    const card = document.createElement('label');
    card.className = 'robot'; card.dataset.id = r.id;
    card.innerHTML = `<input type="radio" name="robot" value="${esc(r.id)}">${ICONS[info.icon]}<div><b>${esc(info.name)}</b><small>${esc(info.blurb)}</small></div>`;
    card.querySelector('input').onchange = () => setRobot(r.id);
    return card;
  }));
  setRobot(S.robot);
}

// ------------------------------------------------------------------ 4 task
function setMode(mode) {
  S.mode = mode;
  document.querySelectorAll('.tasksteps li').forEach(li => li.classList.toggle('on', li.dataset.mode === mode));
  $('roles').hidden = mode !== 'target';
  $('modeHint').textContent = {target: 'Click objects in the picture, or pick them here.',
    bin: `Click on the ${S.binSurface === 'floor' && mobile() ? 'floor' : 'work surface'} where the bin should go. You can drag it afterwards.`,
    robot: mobile() ? 'Click on the floor where the robot starts. You can drag it afterwards.' : 'Click beside the edge of the work surface where the stand goes.'}[mode];
  hint();
}
document.querySelectorAll('.tasksteps li > button').forEach(b => b.onclick = () => setMode(b.parentElement.dataset.mode));
function reachable(root) {
  const W = S.scene.desk_width_cm / 100, D = S.scene.desk_depth_cm / 100;
  const p = S.groups.get(root).find(o => o.name === root) || S.groups.get(root)[0], x = p.x / 100 - W / 2, y = p.y / 100 - D / 2;
  if (mobile()) return Math.min(W / 2 - Math.abs(x), D / 2 - Math.abs(y)) <= .3;
  const r = Math.hypot(x - (S.robotPose[0] / 100 - W / 2), y - (S.robotPose[1] / 100 - D / 2));
  return r >= .25 && r <= .85;
}
function targets() { return S.groups ? [...S.groups.keys()].filter(r => S.roles.get(r) === 'target') : []; }
function renderRoles() {
  if (!S.groups) return;
  $('roles').replaceChildren(...[...S.groups.keys()].map(root => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = S.roles.get(root) === 'target' ? 'target' : '';
    b.setAttribute('aria-pressed', S.roles.get(root) === 'target');
    b.textContent = pretty(root); b.onclick = () => toggleTarget(root);
    return b;
  }));
}
$('binSurface').onchange = () => { S.binSurface = $('binSurface').value; S.bin = null; setMode(S.mode); redraw(); taskChecks(); };
$('robotYaw').onchange = () => { if (S.robotPose) { S.robotPose[2] = ($('robotYaw').valueAsNumber || 0) * Math.PI / 180; S.robotPlaced = true; redraw(); } };

// Quick feedback mirroring pipeline/spec.py; the pipeline's own checks run on the Test step.
function taskChecks() {
  if (!S.scene || !S.robotPose) return;
  const W = S.scene.desk_width_cm / 100, D = S.scene.desk_depth_cm / 100, hx = W / 2, hy = D / 2;
  const toScene = ([x, y]) => [x / 100 - hx, y / 100 - hy];
  const out = [], t = targets();
  const pts = t.map(r => { const p = S.groups.get(r).find(o => o.name === r) || S.groups.get(r)[0]; return [pretty(r), toScene([p.x, p.y])]; });
  $('targetInfo').textContent = t.length ? list(t.map(pretty)) : 'Nothing selected yet';
  $('binInfo').textContent = S.bin ? `Placed on the ${S.binSurface === 'floor' ? 'floor' : 'work surface'}` : 'Automatic: the nearest clear spot';
  $('robotInfo').textContent = S.robotPlaced ? 'Placed' : (mobile() ? 'Automatic: on the floor nearby' : 'Automatic: beside the work surface');
  if (!t.length) out.push('Pick at least one object for the robot to move.');
  if (S.blocked) out.push('Some objects overlap. Go back to Adjust and drag them apart.');
  const bin = S.bin && toScene(S.bin), pose = toScene(S.robotPose);
  if (!mobile()) {
    if (S.robotPlaced) {
      const gap = Math.max(Math.abs(pose[0]) - hx, Math.abs(pose[1]) - hy) - .125;
      if (gap < 0) out.push('The stand is on the work surface. Move it beside an edge.');
      else if (gap > .2) out.push(`The stand is ${Math.round(gap * 100)} cm from the edge. Keep it within 20 cm.`);
    }
    for (const [name, p] of pts) {
      const r = Math.hypot(p[0] - pose[0], p[1] - pose[1]);
      if (r > .85) out.push(`${name} is out of reach (${Math.round(r * 100)} cm away, the arm reaches 85 cm).`);
      else if (r < .25) out.push(`${name} is too close to the arm to pick up.`);
    }
    if (bin) {
      if (Math.abs(bin[0]) > hx - .131 || Math.abs(bin[1]) > hy - .131) out.push('The bin has to sit fully on the work surface.');
      if (Math.hypot(bin[0] - pose[0], bin[1] - pose[1]) > .85) out.push('The bin is out of the arm\'s reach.');
      for (const [root, parts] of S.groups) for (const o of parts) {
        const yaw = o.yaw * Math.PI / 180, ex = (Math.abs(Math.cos(yaw)) * o.width + Math.abs(Math.sin(yaw)) * o.depth) / 200,
          ey = (Math.abs(Math.sin(yaw)) * o.width + Math.abs(Math.cos(yaw)) * o.depth) / 200, [ox, oy] = toScene([o.x, o.y]);
        if (Math.abs(ox - bin[0]) < ex + .131 && Math.abs(oy - bin[1]) < ey + .131) { out.push(`The bin is on top of ${pretty(root).toLowerCase()}.`); break; }
      }
    }
  } else {
    const radius = MOBILE[S.robot] / 100;
    const gap = Math.hypot(Math.max(0, Math.abs(pose[0]) - hx), Math.max(0, Math.abs(pose[1]) - hy));
    if (S.robotPlaced && gap < radius) out.push(`The robot needs ${Math.round(radius * 100)} cm of space from the work surface to start.`);
    for (const [name, p] of pts) {
      const edge = Math.min(hx - Math.abs(p[0]), hy - Math.abs(p[1]));
      if (edge > .3) out.push(`${name} is ${Math.round(edge * 100)} cm in from the edge. The arm reaches 30 cm in from an edge.`);
    }
    if (bin && S.binSurface === 'floor') {
      const g = Math.hypot(Math.max(0, Math.abs(bin[0]) - hx - .16), Math.max(0, Math.abs(bin[1]) - hy - .16));
      if (g < .25) out.push('Put a floor bin at least 25 cm away from the work surface.');
    }
  }
  $('taskIssues').replaceChildren(...(out.length ? out : ['Ready to test.']).map(text => {
    const li = document.createElement('li'); li.className = out.length ? '' : 'ok'; li.textContent = text; return li;
  }));
  refreshSteps();
}

// The ingest sidecar (docs/scene-interface.md): roles by prim path, desk height, robot and goal (capture frame, metres).
function primPath(root) {
  const index = S.scene.objects.findIndex(o => o.name === root) + 1;
  return S.groups.get(root).length === 1 ? `/Workspace/Object_${index}_${root.replace(/[^A-Za-z0-9_]/g, '_')}` : `/Workspace/Assembly_${index}`;
}
function sidecar() {
  const roles = {};
  const assemblies = new Map(clutterAssemblies().map(a => [a.root, a]));
  for (const root of S.groups.keys()) {
    if (assemblies.has(root)) for (const part of assemblies.get(root).parts) roles[memberPath(assemblies.get(root).index, part)] = 'clutter';
    else roles[primPath(root)] = S.roles.get(root) === 'target' ? 'target' : 'clutter';
  }
  const side = {desk_height: deskH() / 100, roles, robot: {type: S.robot}};
  if ($('moveOthers').checked) {  // operating-domain grant: protected objects may start up to 5 cm away
    const grants = {};
    for (const root of S.groups.keys()) if (S.roles.get(root) !== 'target') grants[primPath(root)] = {x: [-.05, .05], y: [-.05, .05]};
    side.adaptive = {movable_clutter: grants};
  }
  const m = v => Math.round(v * 10) / 1000;
  if (S.robotPlaced) {
    if (mobile()) side.robot.start = [m(S.robotPose[0]), m(S.robotPose[1]), Math.round(S.robotPose[2] * 1000) / 1000];
    else side.robot.mount = [m(S.robotPose[0]), m(S.robotPose[1])];
  }
  if (S.bin) side.bin = S.binSurface === 'floor'
    ? {surface: 'floor', center: S.bin.map(m), inner_size: [.3, .3], wall_height: .3, wall_thickness: .01, flare_deg: 4}
    : {surface: 'desk', center: S.bin.map(m), inner_size: [.22, .22]};
  return side;
}

// ------------------------------------------------------------------ 5 test
// Plain-language versions of the pipeline's messages.
function targetName(i) { const t = targets(); return t[i] ? pretty(t[i]) : `Object ${i + 1}`; }
function plainProblem(text) {
  return String(text).replace(/^.*REJECTED:\s*/s, '').replace(/^derived task is not a fair test:\s*/, '')
    .replace(/\bcans? (\d+)/g, (_, i) => targetName(+i)).replace(/\bdesk top\b|\bdesk\b/g, 'work surface')
    .replace(/^\w/, c => c.toUpperCase());
}
const specCache = new Map();
async function loadSpec(path) {
  if (!path) return null;
  if (!specCache.has(path)) specCache.set(path, fetch(fileUrl(path)).then(r => r.ok ? r.json() : null).catch(() => null));
  return specCache.get(path);
}
function plainChange(env, base) {
  if (env.control) return 'Exactly as you set it up';
  const center = b => b && [(b.min[0] + b.max[0]) / 2, (b.min[1] + b.max[1]) / 2];
  const parts = env.changes.map(c => {
    if (c.field === 'add_obstacle') return 'An extra obstacle is added';
    const unit = (env.relocated || []).find(r => r.entity === c.entity) || (env.relocated || [])[0];
    if (/^assembly-/.test(c.entity) || (unit && !/^target-/.test(c.entity) && c.field === 'xy')) {
      const member = String(unit?.prim || unit?.path || unit?.name || '').split('/').pop().replace(/^Object_\d+_/, '');
      const axis = (env.factor || '').endsWith('.y') ? ['back', 'forward'] : ['right', 'left'];
      const p = Number(env.parameter);
      const who = member ? pretty(member) : 'An object';
      return Number.isFinite(p) && Math.abs(p) > .0005 ? `${who}${/^assembly-/.test(c.entity) ? ' (with its attached parts)' : ''} moved ${fmt(Math.abs(p) * 100, 1)} cm ${p > 0 ? axis[0] : axis[1]}` : `${who} moved`;
    }
    const [kind, idx] = String(c.entity).split('-'), i = +idx;
    const who = kind === 'target' ? targetName(i) : kind === 'clutter' ? pretty(base?.clutter?.[i]?.name || 'an object')
      : kind === 'obstacles' ? pretty(base?.obstacles?.[i]?.name || 'an obstacle') : /goal|bin/.test(kind) ? 'The bin' : /mount|robot/.test(kind) ? 'The robot' : pretty(c.entity);
    const label = who === 'Other' ? 'An object' : who;
    if (c.field === 'xy' && Array.isArray(c.value)) {
      const from = kind === 'target' ? base?.cans?.[i]?.position : kind === 'clutter' ? center(base?.clutter?.[i]) : kind === 'obstacles' ? center(base?.obstacles?.[i]) : null;
      if (!from) return `${label} moved`;
      const dx = (c.value[0] - from[0]) * 100, dy = (c.value[1] - from[1]) * 100, way = [];
      if (Math.abs(dx) >= .5) way.push(`${fmt(Math.abs(dx), 1)} cm ${dx > 0 ? 'right' : 'left'}`);
      if (Math.abs(dy) >= .5) way.push(`${fmt(Math.abs(dy), 1)} cm ${dy > 0 ? 'back' : 'forward'}`);
      return way.length ? `${label} moved ${way.join(' and ')}` : `${label} nudged slightly`;
    }
    if (/yaw|angle|rot/.test(c.field)) return `${label} turned ${fmt(c.value, 0)}°`;
    if (/mass/.test(c.field)) return `${label} weighs ${Math.round(c.value * 1000)} g`;
    if (/size|radius|height|diameter|scale/.test(c.field)) return `${label} is a different size`;
    return `${label} changed`;
  });
  return parts.join('; ') || 'A small change';
}
const tricky = x => x >= .8 ? 'Hardest' : x >= .45 ? 'Harder' : 'Slightly harder';
$('prepare').onclick = async () => {
  if (!S.scene) return;
  const box = $('prepOut');
  $('prepare').disabled = true; $('runBox').hidden = true; S.preview = null; redraw();
  box.innerHTML = '<p class="status">Checking your setup and making harder versions. This can take up to a minute…</p>';
  try {
    const result = await post('/api/prepare', {name: $('sceneName').value || S.captureId, robot: S.robot, usda: exportForTest(),
      sidecar: sidecar(), task: $('task').value, count: $('count').valueAsNumber || 6, designer: $('designer').value});
    S.prepared = result; $('sceneName').value = result.name;
    await renderPrepared();
  } catch (e) { box.innerHTML = `<div class="problem"><b>That didn't work</b>${esc(e.message)}</div>`; }
  finally { $('prepare').disabled = false; }
};
async function renderPrepared() {
  const r = S.prepared, box = $('prepOut');
  const tech = `<details class="tech"><summary>Technical details</summary><pre class="log">${esc(r.ingest_log)}\n\n${esc(r.designer_log || '')}</pre></details>`;
  if (!r.ingest_ok) {
    const line = (r.ingest_log.match(/REJECTED:.*$/m) || [r.ingest_log.trim().split('\n').at(-1)])[0];
    box.innerHTML = `<div class="problem"><b>This setup can't be tested yet</b>${esc(plainProblem(line))}. Change it in the Adjust or Task step, then try again.</div>${tech}`;
    return;
  }
  if (!r.designer_ok) { box.innerHTML = `<div class="problem"><b>Couldn't make harder versions</b>Try again, or switch "Ideas from" to built-in rules under Advanced settings.</div>${tech}`; return; }
  const control = r.environments.find(e => e.control), base = await loadSpec(control?.spec);
  for (const env of r.environments) env.plain = plainChange(env, base);
  const versions = r.environments.filter(e => !e.control).sort((a, b) => b.extremeness - a.extremeness);
  const broken = r.environments.filter(e => e.build_error);
  const row = (env, title, sub, checked) => `<label class="row${checked ? ' on' : ''}" data-env="${env.id}">
      <input type="checkbox" name="pick" value="${env.id}" ${checked ? 'checked' : ''} ${env.build_error ? 'disabled' : ''}>
      <span><b>${esc(title)}</b><small>${esc(env.build_error ? "Can't be built" : sub)}</small></span>
      <button type="button" class="view" ${env.build_error ? 'disabled' : ''}>View in 3D</button></label>`;
  box.innerHTML = `${broken.length ? `<div class="problem"><b>${broken.length} version(s) can't be built</b>They're left out. ${esc(broken[0].build_error)}</div>` : ''}
    <div class="pick">${control ? row(control, 'Your layout', 'Exactly as you set it up', !control.build_error) : ''}
      <h3>Harder versions, hardest first</h3>
      ${versions.map(env => row(env, env.plain, tricky(env.extremeness), env.id === r.suggested.adverse)).join('')}</div>${tech}`;
  box.querySelectorAll('input[name=pick]').forEach(i => i.onchange = () => { i.closest('.row').classList.toggle('on', i.checked); updateRunButton(); });
  box.insertAdjacentHTML('beforeend', reasoningHtml(r));
  box.querySelectorAll('.row .view').forEach(b => b.onclick = e => { e.preventDefault(); showPreview(b.closest('.row').dataset.env); });
  $('prepare').className = 'quiet'; $('prepare').textContent = 'Make new versions';
  $('runBox').hidden = false;
  updateRunButton();
}
// What the designer was trying to learn: purpose, per-change rationale, and its running hypothesis ledger.
function reasoningHtml(r) {
  const why = r.reasoning || {}, exp = why.experiment || {}, ledger = why.hypothesis_ledger?.hypotheses || {};
  const reasons = [...new Set((r.recipes || []).map(x => x.rationale).filter(Boolean))];
  const purpose = {explore: 'Exploring: trying different kinds of change to find a weakness',
    discriminate: 'Testing competing explanations: changing one thing while holding the other fixed',
    confirm: 'Confirming a suspected weakness with more trials'}[exp.purpose] || (exp.purpose ? pretty(exp.purpose) : '');
  const statuses = Object.entries(ledger).map(([factor, h]) => `<li><b>${esc(pretty(h.status || 'untested'))}</b> · ${esc(factor)}${h.rationale ? ` · ${esc(h.rationale)}` : ''}</li>`);
  const findings = why.experimental_findings ? JSON.stringify(why.experimental_findings, null, 1) : '';
  return `<details class="more" open><summary>How the AI chose these (round ${r.round || 1}, ${esc(r.designer?.source || '')}${r.designer?.model ? ', ' + esc(r.designer.model) : ''})</summary>
    ${purpose ? `<p class="hint"><b>${esc(purpose)}.</b> ${esc(exp.rationale || '')}</p>` : ''}
    ${reasons.length ? `<ul class="reasons">${reasons.slice(0, 8).map(t => `<li>${esc(t)}</li>`).join('')}</ul>` : ''}
    ${statuses.length ? `<p class="hint">What it believes so far:</p><ul class="reasons">${statuses.slice(0, 10).join('')}</ul>` : ''}
    ${findings && findings !== '{}' && findings !== '[]' ? `<details class="tech"><summary>Findings from earlier results</summary><pre class="log">${esc(findings)}</pre></details>` : ''}</details>`;
}
function chosen() {
  const picked = [...document.querySelectorAll('input[name=pick]:checked')].map(i => i.value);
  const control = S.prepared?.environments.find(e => e.control)?.id;
  return {initial: picked.includes(control) ? control : null, adverse: picked.filter(id => id !== control)};
}
function updateRunButton() {
  const {initial, adverse} = chosen(), n = (initial ? 1 : 0) + adverse.length;
  $('run').disabled = !n;
  $('run').textContent = !n ? 'Pick something to test' : n === 1 ? (initial ? 'Test my layout' : 'Run 1 test') : `Run ${n} tests`;
}
const envById = id => S.prepared?.environments.find(e => e.id === id);
// Show a scenario's scene spec in the 3D view: exactly the shapes the simulator will get.
async function showPreview(id) {
  const env = envById(id), spec = await loadSpec(env?.spec);
  if (!spec) return;
  const control = S.prepared.environments.find(e => e.control), base = env.control ? null : await loadSpec(control?.spec);
  S.preview = {...specScene(spec, base), title: env.control ? 'Your layout, as the simulator sees it' : 'Harder version: ' + env.plain, id};
  $('previewText').textContent = S.preview.title;
  document.querySelectorAll('.pick .row').forEach(r => r.classList.toggle('viewing', r.dataset.env === id));
  redraw();
}
$('previewBack').onclick = () => { S.preview = null; document.querySelectorAll('.pick .row').forEach(r => r.classList.remove('viewing')); redraw(); };
function specScene(spec, base) {
  const [sx, sy] = spec.desk.size, H = spec.desk.height * 100, W = sx * 100, D = sy * 100;
  const tx = x => (x + sx / 2) * 100, ty = y => (y + sy / 2) * 100, tz = z => z * 100 - H;
  const extras = [], mobileSpec = !!spec.robot?.start;
  extras.push(box('floor', 'floor', W / 2, D / 2, -H - 1, Math.max(W, D) + (mobileSpec ? 300 : 80), Math.max(W, D) + (mobileSpec ? 300 : 80), 2, COLORS.floor, {under: true, frame: false, pickable: false}));
  for (const [x, y] of [[4, 4], [W - 4, 4], [4, D - 4], [W - 4, D - 4]]) extras.push(box('leg', 'leg', x, y, -(H + 3) / 2, 5, 5, H - 3, COLORS.leg, {under: true}));
  // The simulator gets the captured shapes (webapp/run_scene.py publishes the designer's USD), so draw the
  // scene's own objects; only a spec with no matching scene falls back to its boxes.
  const captured = S.scene && Math.abs(S.scene.desk_width_cm - W) < 1 && Math.abs(S.scene.desk_depth_cm - D) < 1;
  if (captured) S.scene.objects.forEach((o, i) => {
    if (S.roles.get(S.rootOf.get(o.name)) !== 'target') extras.push({...o, kind: 'captured', mesh: S.meshes[i + 1], color: COLORS.clutter});
  });
  for (const b of [...(captured ? [] : spec.clutter || []), ...(spec.obstacles || [])]) {
    const [x0, y0, z0] = b.min, [x1, y1, z1] = b.max;
    extras.push(box(b.name, 'block', (tx(x0) + tx(x1)) / 2, (ty(y0) + ty(y1)) / 2, (tz(z0) + tz(z1)) / 2, (x1 - x0) * 100, (y1 - y0) * 100, (z1 - z0) * 100, COLORS.clutter));
  }
  const moved = (c, i) => base?.cans?.[i] && Math.hypot(c.position[0] - base.cans[i].position[0], c.position[1] - base.cans[i].position[1]) > .002;
  spec.cans.forEach((c, i) => {
    if (moved(c, i)) extras.push(cyl('was', 'ghost', tx(base.cans[i].position[0]), ty(base.cans[i].position[1]), .3, base.cans[i].radius * 100, .6, [240, 196, 176], {label: 'was here'}));
    extras.push(cyl('can', 'target', tx(c.position[0]), ty(c.position[1]), c.height * 50, c.radius * 100, c.height * 100, COLORS.target));
  });
  const bin = spec.bin, floorBin = bin.surface === 'floor', [iw, id] = bin.inner_size.map(v => v * 100), wall = (bin.wall_height || .12) * 100, t = 1;
  const bx = tx(bin.center[0]), by = ty(bin.center[1]), z0 = floorBin ? -H : 0;
  extras.push(box('bin', 'bin', bx, by, z0 + .5, iw + 2 * t, id + 2 * t, 1, COLORS.bin, {label: 'Bin'}));
  for (const [dx, dy, w, d] of [[-(iw + t) / 2, 0, t, id + 2 * t], [(iw + t) / 2, 0, t, id + 2 * t], [0, -(id + t) / 2, iw, t], [0, (id + t) / 2, iw, t]])
    extras.push(box('bin-wall', 'bin', bx + dx, by + dy, z0 + wall / 2, w, d, wall, [96, 178, 128]));
  if (spec.robot_mount) {
    const [mx, my] = spec.robot_mount.position;
    extras.push(box('pedestal', 'robot', tx(mx), ty(my), -H / 2, 25, 25, H, COLORS.robot));
    extras.push(cyl('arm', 'robot', tx(mx), ty(my), 17, 7, 34, [92, 98, 112], {label: 'Robot'}));
  } else if (spec.robot?.start) {
    const [rx, ry, yaw] = spec.robot.start, deg = yaw * 180 / Math.PI;
    const baseBox = spec.robot.type === 'ridgeback_franka' ? {...box('base', 'robot', tx(rx), ty(ry), -H + 15, 96, 79, 30, COLORS.robot), yaw: deg} : cyl('base', 'robot', tx(rx), ty(ry), -H + 15, 28, 30, COLORS.robot);
    extras.push(baseBox, cyl('column', 'robot', tx(rx), ty(ry), -H + 30 + (H - 10) / 2, 8, H - 10, [92, 98, 112], {label: 'Robot'}));
  }
  extras.forEach(p => { if (p.kind !== 'floor') p.frame = p.kind === 'robot' || p.kind === 'bin' ? true : p.frame; p.pickable = false; });
  return {scene: {desk_width_cm: W, desk_depth_cm: D, desktop_shape: 'box', objects: []}, meshes: [prism('box', W, D, 3)], extras, margin: 0};
}
// Top-down map of a scene spec (scene frame, metres): desk, other objects, targets, bin, robot.
async function miniMap(svg, specPath, basePath, height = 120) {
  if (!svg) return;
  const spec = await loadSpec(specPath), base = basePath && basePath !== specPath ? await loadSpec(basePath) : null;
  if (!spec) { svg.innerHTML = ''; return; }
  const [sx, sy] = spec.desk.size, pts = [[-sx / 2, -sy / 2], [sx / 2, sy / 2], spec.bin.center];
  if (spec.robot_mount) pts.push(spec.robot_mount.position);
  if (spec.robot?.start) pts.push(spec.robot.start);
  const pad = .25 + (spec.robot?.start ? (MOBILE[spec.robot.type] || 35) / 100 : 0), xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
  svg.setAttribute('viewBox', `${x0} ${-y1} ${x1 - x0} ${y1 - y0}`);
  svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', 'Top-down map of the layout');
  svg.style.width = '100%'; svg.style.height = height + 'px';
  const rect = (x, y, w, h, fill, extra = '') => `<rect x="${x}" y="${-(y + h)}" width="${w}" height="${h}" fill="${fill}" ${extra}/>`;
  let out = rect(-sx / 2, -sy / 2, sx, sy, 'rgb(225,205,170)', 'rx="0.01"');
  for (const b of [...(spec.clutter || []), ...(spec.obstacles || [])]) out += rect(b.min[0], b.min[1], b.max[0] - b.min[0], b.max[1] - b.min[1], 'rgb(112,132,160)');
  const bin = spec.bin, [iw, id] = bin.inner_size;
  out += rect(bin.center[0] - iw / 2, bin.center[1] - id / 2, iw, id, 'rgba(58,156,104,.15)', 'stroke="rgb(58,156,104)" stroke-width="0.015"');
  if (spec.robot_mount) { const p = spec.robot_mount.position; out += rect(p[0] - .125, p[1] - .125, .25, .25, 'rgb(62,68,82)'); }
  if (spec.robot?.start) out += `<circle cx="${spec.robot.start[0]}" cy="${-spec.robot.start[1]}" r="${(MOBILE[spec.robot.type] || 35) / 100}" fill="rgb(62,68,82)" opacity=".85"/>`;
  for (const c of base?.cans || []) out += `<circle cx="${c.position[0]}" cy="${-c.position[1]}" r="${c.radius}" fill="none" stroke="rgb(226,92,52)" stroke-width="0.006" stroke-dasharray="0.012"/>`;
  for (const c of spec.cans) out += `<circle cx="${c.position[0]}" cy="${-c.position[1]}" r="${c.radius}" fill="rgb(226,92,52)"/>`;
  svg.innerHTML = out;
}
$('run').onclick = async () => {
  const {initial, adverse} = chosen();
  if (!initial && !adverse.length) return;
  const runs = [...(initial ? [{env: initial, label: 'initial', title: 'Your layout'}] : []),
    ...adverse.map((env, i) => ({env, label: adverse.length > 1 ? 'adverse-' + (i + 1) : 'adverse', title: 'Harder version: ' + envById(env).plain}))];
  $('run').disabled = true;
  try {
    S.status = await post('/api/run', {name: S.prepared.name, batch_dir: S.prepared.batch_dir, runs, alloy: !!S.alloy && $('alloyOn').checked,
      seeds: $('seeds').valueAsNumber || 1, jitter: ($('jitter').valueAsNumber || 0) / 1000});
    renderRunStatus(); startPolling(S.prepared.name);
  } catch (e) { $('runStatus').innerHTML = `<div class="problem"><b>Couldn't start the test</b>${esc(e.message)}</div>`; updateRunButton(); }
};
function startPolling(name) {
  clearInterval(poll);
  poll = setInterval(async () => {
    try {
      S.status = await get('/api/status?name=' + encodeURIComponent(name));
      renderRunStatus();
      if (!S.status.running) { clearInterval(poll); updateRunButton(); refreshSteps(); loadHistory(); go(6); }
    } catch (e) { /* keep polling through a restart */ }
  }, 4000);
}
const clock = s => Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
// Progress from the pipeline log: build -> upload -> simulate -> save.
function phase(env) {
  const log = env.log_tail;
  if (env.state === 'queued') return ['Waiting for the first test to finish', 0];
  if (env.state === 'done') return ['Finished', 1];
  if (env.state === 'failed' || env.state === 'interrupted') return [failure(env), 1];
  if (env.phase === 'alloy') return ['Back from the simulator. Asking Alloy why any failures happened', .95];
  if (/^summary\s/m.test(log)) return ['Saving the video', .92];
  if (/^eval\s/m.test(log)) return ['The robot is working in simulation', .6];
  if (/^pushed\s/m.test(log)) return ['Starting the simulation', .4];
  if (/^Verified /m.test(log)) return ['Uploading the exact scene and checking it on Antioch', .3];
  if (/^built\s/m.test(log)) return ['Uploading your scene', .25];
  return ['Building your scene', .1];
}
function failure(env) {
  if (env.state === 'interrupted') return 'Stopped: the app was closed during this test.';
  const lines = env.log_tail.trim().split('\n').filter(Boolean), last = lines.at(-1) || '';
  if (/fixed policy requires/.test(env.log_tail)) return 'This batch belongs to a different version of the code (or sim/ or pipeline/ have local changes). Make new versions, then test again.';
  if (env.pilot?.status) return `Antioch's scene check rejected this layout (${env.pilot.status.replace(/_/g, ' ')}). The designer records it as an invalid environment.`;
  if (/antioch\.yaml/.test(last)) return 'Antioch isn\'t set up in this folder yet. Run the one-time setup, then test again.';
  if (/auth|login|token|401|403/i.test(last)) return 'Antioch needs you to sign in again (uv run antioch auth login).';
  const where = /^eval\s/m.test(env.log_tail) ? 'The simulation ran but its results couldn\'t be saved'
    : /^pushed\s/m.test(env.log_tail) ? 'The simulation didn\'t start' : /^built\s/m.test(env.log_tail) ? 'Uploading the scene failed' : 'Building the scene failed';
  return `${where}. ${last.replace(/^[\w.]+Error:\s*/, '')}`;
}
function renderRunStatus() {
  const st = S.status; if (!st) return;
  $('runStatus').innerHTML = st.envs.map(env => {
    const [text, share] = phase(env);
    return `<div class="progress ${env.state}"><div class="top"><b>${esc(envTitle(env))}</b><span>${env.started ? clock(env.elapsed_s) : ''}</span></div>
      <div class="phase">${esc(text)}</div><div class="bar"><i style="width:${Math.round(share * 100)}%"></i></div>
      <details class="tech"><summary>Technical details</summary><pre class="log">${esc(env.log_tail)}</pre></details></div>`;
  }).join('');
  refreshSteps();
}

// ------------------------------------------------------------------ 6 results
const envTitle = env => env.label === 'initial' ? 'Your layout' : 'Harder version' + (env.label.match(/-(\d+)$/) ? ' ' + env.label.split('-')[1] : '');
const passed = env => env?.state === 'done' && (env.runs || []).length > 0 && env.runs.every(r => String(r.outcome).endsWith('passed'));
function headline(st) {
  const initial = st.envs.find(e => e.label === 'initial'), harder = st.envs.filter(e => e.label !== 'initial');
  if (st.running) return ['Testing…', 'Each test takes a few minutes. This page updates by itself.'];
  if ([initial, ...harder].some(e => e && e.state !== 'done')) return ['A test didn\'t finish.', 'Open the test below to see what stopped it.'];
  if (!harder.length) return passed(initial) ? ['The robot finished the task on your layout.', 'Make harder versions on the Test step to see how robust it is.']
    : ['The robot couldn\'t finish the task on your layout yet.', 'Watch the run to see what went wrong, then try moving the bin closer or choosing a different robot.'];
  if (!initial) return harder.every(passed) ? ['The robot handled every harder version you tested.', 'Each one finished the task.']
    : [`${harder.filter(e => !passed(e)).length} of ${harder.length} harder versions tripped it up.`, 'Watch the failed runs to see where it goes wrong.'];
  const a = passed(initial), b = harder.every(passed);
  if (a && b) return ['The robot handled both layouts.', 'It finished the task on your layout and on the harder version.'];
  if (a) return ['It works on your layout, but not on the harder one.', 'Small changes like this can trip it up. Watch the harder run to see where it goes wrong.'];
  if (b) return ['It only managed the harder version.', 'Your own layout failed. Watch that run to see what went wrong.'];
  return ['The robot couldn\'t finish the task yet.', 'Try moving the bin closer, picking fewer objects, or choosing a different robot.'];
}
function facts(env) {
  const out = [];
  for (const r of env.runs || []) {
    const bumps = r.clutter_contacts ? Object.keys(r.clutter_contacts) : [];
    out.push(`${r.cans_cleared ?? 0} of ${r.cans_total ?? '?'} moved into the bin`);
    out.push(bumps.length ? `Bumped ${list(bumps.map(b => pretty(b).toLowerCase()))}` : 'Didn\'t touch anything else');
    if (r.error) out.push('The controller hit an error');
  }
  return [...new Set(out)];
}
function renderResults() {
  const box = $('results'), st = S.status;
  if (!st) { box.innerHTML = '<div class="empty-results">No test in this session yet. Choose one from Past tests at the top.</div>'; return; }
  const [title, sub] = headline(st);
  box.innerHTML = `<div class="summary"><div><h2>${esc(title)}</h2><p>${esc(sub)}</p></div>
    <div class="actions"><button id="playBoth" type="button">▶ Play side by side</button>
      <a class="button" href="/api/bundle?name=${encodeURIComponent(st.name)}">Download everything</a>
      <button id="nextRound" type="button" class="primary">Design the next round from these results</button>
      <button id="again" type="button" class="quiet">New test</button></div></div><p id="nextStatus" class="status"></p><div class="cards"></div>`;
  $('nextRound').onclick = async () => {
    $('nextRound').disabled = true; $('nextStatus').textContent = 'Sending these Antioch results to the designer. This can take a minute…';
    try {
      S.prepared = await post('/api/next', {name: st.name});
      if (!S.prepared.designer_ok) throw Error('The designer could not make the next round. See Technical details on the Test step.');
      S.preview = null; go(5); await renderPrepared(); $('runBox').hidden = false;
    } catch (e) { $('nextStatus').textContent = e.message; $('nextStatus').classList.add('bad'); $('nextRound').disabled = false; }
  };
  $('again').onclick = () => { location.href = '/'; };
  $('playBoth').onclick = () => {
    document.querySelectorAll('#results video').forEach(v => { v.currentTime = 0; v.play(); });
    document.querySelectorAll('#results .media').forEach(m => m.player?.play());
  };
  box.querySelector('.cards').replaceChildren(...st.envs.map(env => {
    const card = document.createElement('article'), runs = env.runs || [];
    card.className = 'result';
    const ok = passed(env), verdict = env.state !== 'done' ? (env.state === 'running' || env.state === 'queued' ? ['wait', 'Running'] : ['fail', 'Didn\'t run'])
      : ok ? ['pass', 'Passed'] : ['fail', 'Failed'];
    const isInitial = env.label === 'initial';
    card.innerHTML = `<div class="head"><div><h3>${esc(envTitle(env))}</h3>
        <p class="what">${esc(isInitial ? 'Exactly as you set it up' : env.title.replace(/^Harder version:\s*/, ''))}</p>
        <p><span class="verdict ${verdict[0]}">${verdict[1]}</span></p></div><svg class="minimap"></svg></div>
      <div class="media"></div><ul class="facts">${facts(env).map(f => `<li>${esc(f)}</li>`).join('')}</ul><div class="alloybox" data-label="${esc(env.label)}"></div><div class="actions dl"></div>
      <details class="tech"><summary>Technical details</summary><div class="files"></div><svg class="plot"></svg>
        <pre class="log">${esc(env.log_tail)}</pre></details>`;
    miniMap(card.querySelector('.minimap'), env.spec, isInitial ? null : st.envs.find(e => e.label === 'initial')?.spec, 80);
    const run = runs.find(r => r.video) || runs[0], media = card.querySelector('.media'), dl = card.querySelector('.dl');
    if (run?.video?.mp4) {
      const video = document.createElement('video');
      video.src = fileUrl(run.video.mp4); video.controls = true; video.muted = true; video.preload = 'metadata'; video.playsInline = true;
      media.append(video);
      dl.insertAdjacentHTML('beforeend', `<a class="button" href="${fileUrl(run.video.mp4, true)}">Download video</a>`);
    } else if (run?.video?.frames) {
      const player = framePlayer(run.video.frames, isInitial ? 'your-layout' : 'harder-version');
      media.append(player); media.player = player;
    } else media.innerHTML = `<div class="nomedia">${esc(env.state === 'done' ? 'No video was recorded for this test.' : env.state === 'running' || env.state === 'queued' ? 'The video appears here when the test finishes.' : failure(env))}</div>`;
    const telemetry = run?.artifacts?.find(f => f.kind === 'telemetry');
    if (telemetry) dl.insertAdjacentHTML('beforeend', `<a class="button" href="${fileUrl(telemetry.path, true)}" title="Open with: uv run rerun file.rrd">Download telemetry</a>`);
    const files = card.querySelector('.files');
    const order = {telemetry: 0, video: 1, frames: 2, data: 3, image: 4, log: 5, file: 6};
    for (const r of runs) for (const f of [...r.artifacts].sort((a, b) => order[a.kind] - order[b.kind] || a.name.localeCompare(b.name)))
      files.insertAdjacentHTML('beforeend', `<div><a href="${fileUrl(f.path, true)}">${esc(f.name)}</a> <small>${(f.bytes / 1e6).toFixed(f.bytes > 1e5 ? 1 : 3)} MB</small></div>`);
    files.insertAdjacentHTML('beforeend', `<div><a href="${fileUrl(env.log, true)}">pipeline log</a> · <a href="${fileUrl(env.spec, true)}">scene spec</a>${env.invocation_id ? ` <small>Antioch invocation ${esc(env.invocation_id)}</small>` : ''}</div>`);
    const traj = run?.artifacts?.find(f => f.name.endsWith('trajectory.json'));
    if (traj) plotTrajectory(card.querySelector('.plot'), traj.path); else card.querySelector('.plot').remove();
    card.querySelectorAll('pre.log').forEach(pre => requestAnimationFrame(() => { pre.scrollTop = pre.scrollHeight; }));
    return card;
  }));
  updateAlloy();
}
// Alloy's explanation of failed runs (Tom's pipeline/alloy_failures.py writes alloy-agent.json next to each run).
function alloyHtml(env) {
  const st = S.status, failed = (env.runs || []).filter(r => !String(r.outcome).endsWith('passed'));
  if (!failed.length) return '';
  const answers = failed.map(r => r.alloy?.answer).filter(Boolean), errors = failed.map(r => r.alloy?.error).filter(Boolean);
  const md = t => esc(t).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/^#+\s*(.*)$/gm, '<b>$1</b>');
  if (answers.length) return `<div class="alloy"><b>Why it failed, according to Alloy</b><div class="answer">${md(answers.join('\n\n'))}</div></div>`;
  if (st.alloy_running) return '<div class="alloy"><b>Alloy is looking at this run…</b><span>This usually takes a minute or two.</span></div>';
  if (!st.alloy_ready) return '<div class="alloy muted">Add ALLOY_API_KEY to the .env file to have Alloy explain failures.</div>';
  return `<div class="alloy"><b>${errors.length ? 'Alloy couldn\'t explain this run yet' : 'Want to know why it failed?'}</b>${errors.length ? `<span>${esc(errors[0])}</span>` : ''}<button type="button" class="askAlloy">Ask Alloy why</button></div>`;
}
function updateAlloy() {
  document.querySelectorAll('.alloybox').forEach(box => {
    const env = S.status?.envs.find(e => e.label === box.dataset.label);
    box.innerHTML = env ? alloyHtml(env) : '';
    box.querySelector('.askAlloy')?.addEventListener('click', askAlloy);
  });
}
async function askAlloy() {
  try { S.status = await post('/api/alloy', {name: S.status.name}); updateAlloy(); }
  catch (e) { document.querySelectorAll('.alloybox .alloy').forEach(b => b.insertAdjacentHTML('beforeend', `<span>${esc(e.message)}</span>`)); return; }
  clearInterval(alloyPoll);
  alloyPoll = setInterval(async () => {
    try { S.status = await get('/api/status?name=' + encodeURIComponent(S.status.name)); updateAlloy(); if (!S.status.alloy_running) clearInterval(alloyPoll); }
    catch (e) { /* keep trying */ }
  }, 5000);
}
// Height of the hand and of each target over time, from the scenario's trajectory.json (10 Hz).
async function plotTrajectory(svg, path) {
  try {
    const data = await (await fetch(fileUrl(path))).json(), samples = data.samples || [];
    if (!samples.length) return;
    const T = samples.at(-1).t || 1, zs = samples.flatMap(s => [s.hand[2], ...s.cans.map(c => c[2])]);
    const z0 = Math.min(...zs), z1 = Math.max(...zs), W = 600, H = 130, px = t => 30 + t / T * (W - 40), py = z => H - 16 - (z - z0) / (z1 - z0 || 1) * (H - 28);
    const line = (get, color, width = 1.5) => `<polyline fill="none" stroke="${color}" stroke-width="${width}" points="${samples.map(s => px(s.t) + ',' + py(get(s))).join(' ')}"/>`;
    let out = `<text x="30" y="11" font-size="11" fill="#646b78">Height over ${fmt(T, 1)} s: gripper (dark), objects (orange)</text>`;
    out += line(s => s.hand[2], '#1d2430');
    for (let i = 0; i < samples[0].cans.length; i++) out += line(s => s.cans[i][2], 'rgb(226,92,52)', 2);
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.innerHTML = out;
  } catch (e) { svg.remove(); }
}
// Plays video_frames.zip when no MP4 could be made (no ffmpeg), and records it to WebM for download.
function framePlayer(zip, label) {
  const wrap = document.createElement('div'), canvas = document.createElement('canvas');
  canvas.className = 'player'; canvas.width = 960; canvas.height = 540;
  wrap.innerHTML = '<div class="controls"><button class="play" aria-label="Play">▶</button><input type="range" min="0" value="0" aria-label="Position"><span class="t"></span><button class="rec">Download video</button></div>';
  wrap.prepend(canvas);
  const ctx = canvas.getContext('2d'), slider = wrap.querySelector('input'), frames = [];
  let fps = 30, i = 0, timer = null;
  const show = k => { const img = frames[k]; if (img?.complete) ctx.drawImage(img, 0, 0, canvas.width, canvas.height); slider.value = k; wrap.querySelector('.t').textContent = (k / fps).toFixed(1) + ' s'; };
  get('/api/frames?zip=' + encodeURIComponent(zip)).then(meta => {
    fps = meta.fps; slider.max = meta.count - 1;
    for (let k = 0; k < meta.count; k++) { const img = new Image(); img.src = `/api/frame?zip=${encodeURIComponent(zip)}&i=${k}`; frames.push(img); }
    if (frames[0].complete) show(0); else frames[0].onload = () => show(0);
  });
  const stop = () => { clearInterval(timer); timer = null; wrap.querySelector('.play').textContent = '▶'; };
  const play = () => { if (timer) return stop(); wrap.querySelector('.play').textContent = '❚❚';
    timer = setInterval(() => { show(i); i += 1; if (i >= frames.length) { i = 0; stop(); canvas.dispatchEvent(new Event('ended')); } }, 1000 / fps); };
  wrap.querySelector('.play').onclick = play;
  slider.oninput = () => { i = +slider.value; show(i); };
  wrap.querySelector('.rec').onclick = () => {
    const recorder = new MediaRecorder(canvas.captureStream(fps), {mimeType: 'video/webm'}), chunks = [];
    recorder.ondataavailable = e => chunks.push(e.data);
    recorder.onstop = () => { const url = URL.createObjectURL(new Blob(chunks, {type: 'video/webm'})), a = document.createElement('a');
      a.href = url; a.download = label + '.webm'; a.click(); setTimeout(() => URL.revokeObjectURL(url), 10000); };
    i = 0; stop(); recorder.start(); play();
    canvas.addEventListener('ended', () => recorder.stop(), {once: true});
  };
  wrap.play = () => { i = 0; stop(); play(); };
  return wrap;
}
async function loadHistory() {
  try {
    const {jobs} = await get('/api/jobs');
    S.hasHistory = jobs.length > 0; refreshSteps();
    $('history').hidden = !jobs.length;
    $('history').replaceChildren(new Option('Past tests', ''), ...jobs.map(j => new Option(
      `${pretty(j.name)} · ${new Date(j.created * 1000).toLocaleString([], {dateStyle: 'medium', timeStyle: 'short'})}`, j.name)));
  } catch (e) { /* none yet */ }
}
$('history').onchange = async () => {
  const name = $('history').value; if (!name) return;
  try { S.status = await get('/api/status?name=' + encodeURIComponent(name)); refreshSteps(); go(6); if (S.status.running) startPolling(name); }
  catch (e) { $('results').innerHTML = `<div class="empty-results">${esc(e.message)}</div>`; }
  $('history').value = '';
};

// ------------------------------------------------------------------ start
(async () => {
  try {
    const config = await get('/api/config');
    S.robots = config.robots; S.openai = config.openai; S.alloy = config.alloy; $('alloyRow').hidden = !config.alloy;
    $('task').value = config.task;
    if (!config.openai) $('designer').value = 'offline';
  } catch (e) { status('The app server isn\'t responding. Start it with: uv run python webapp/server.py', true); }
  renderRobots(); setMode('target'); loadHistory(); go(1);
})();
