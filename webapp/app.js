// Wizard: capture -> layout -> robot -> task -> initial + adverse scenarios on Antioch -> results.
// Scene editing follows Nick's capture/overlay/editor.js; the USD comes from the shared capture/usd_export.js.
'use strict';
const $ = id => document.getElementById(id);
const view = new TaskView($('view'));
const MOBILE = {compact_franka: 35, ridgeback_franka: 65};  // footprint radius used by the spec checks, cm
const COLORS = {desk: [181, 150, 104], target: [226, 92, 52], clutter: [112, 132, 160], bin: [58, 156, 104],
  robot: [62, 68, 82], floor: [226, 228, 222], leg: [140, 112, 78]};
const S = {step: 1, images: [], scene: null, meshes: null, groups: null, rootOf: new Map(), active: null, blocked: true,
  roles: new Map(), robot: 'franka_pedestal', robots: [], bin: null, binSurface: 'desk', robotPose: null, robotPlaced: false,
  mode: 'target', prepared: null, status: null, captureId: null, openai: false, defaultTask: ''};
let controller, mediaUrl, captureVersion = 0, editVersion = 0, checkTimer, drag = null, poll = null;

async function post(path, data, signal) {
  const response = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data), signal});
  const result = await response.json();
  if (!response.ok) throw Error(result.error || 'Request failed.');
  return result;
}
async function get(path) {
  const response = await fetch(path), result = await response.json();
  if (!response.ok) throw Error(result.error || 'Request failed.');
  return result;
}
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const fileUrl = (path, download) => '/files/' + path.split('/').map(encodeURIComponent).join('/') + (download ? '?download=1' : '');
const deskH = () => Math.max(30, Math.min(110, $('deskHeight').valueAsNumber || 74));
const mobile = () => S.robot in MOBILE;
const fmt = (v, d = 2) => Number(v).toFixed(d);

// ------------------------------------------------------------------ steps
function allowed(step) {
  if (step <= 1) return true;
  if (step <= 4) return !!S.scene;
  if (step === 5) return !!S.scene && targets().length > 0;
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
  });
  const showScene = !!S.scene && step >= 2 && step <= 5;
  $('view').hidden = $('viewTools').hidden = !showScene;
  $('empty').hidden = !!S.scene || step !== 1;
  $('results').hidden = step !== 6;
  if (step === 4) { view.top(); setMode(S.mode); }
  if (step === 6) renderResults();
  hint(); redraw();
}
document.querySelectorAll('#steps button').forEach(b => b.onclick = () => go(+b.dataset.step));
document.querySelectorAll('.next').forEach(b => b.onclick = () => go(+b.dataset.next));
function refreshSteps() { document.querySelectorAll('#steps button').forEach(b => b.disabled = !allowed(+b.dataset.step)); }

// ------------------------------------------------------------------ 1 capture
$('source').onchange = async () => {
  const version = ++captureVersion;
  controller?.abort(); controller = new AbortController();
  S.images = []; $('frames').replaceChildren(); $('generate').disabled = true;
  if (mediaUrl) URL.revokeObjectURL(mediaUrl);
  const file = $('source').files[0]; if (!file) return;
  mediaUrl = URL.createObjectURL(file);
  status('');
  try {
    let views;
    if (file.type.startsWith('video/') || /\.(mov|mp4|webm)$/i.test(file.name)) {
      status('Sampling the walkaround…');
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
      img.src = v.image; cap.textContent = v.time === undefined ? 'Photo' : v.time.toFixed(1) + ' s';
      fig.append(img, cap); $('frames').append(fig);
    }
    $('empty').hidden = true;
    $('generate').disabled = false;
    status(S.images.length + ' view(s) ready.' + (S.openai ? '' : ' Set OPENAI_API_KEY in .env to reconstruct.'));
  } catch (e) { if (version === captureVersion) status(e.message, true); }
};
function status(text, bad) { $('status').textContent = text; $('status').classList.toggle('bad', !!bad); }
$('generate').onclick = async () => {
  const reference = {};
  for (const [id, key] of [['width', 'desk_width_cm'], ['depth', 'desk_depth_cm']]) {
    if (!$(id).reportValidity()) return; if ($(id).value !== '') reference[key] = $(id).valueAsNumber;
  }
  const version = captureVersion;
  $('generate').disabled = true; status('Reconstructing the scene from ' + S.images.length + ' view(s)… (about 30–60 s)');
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
  S.captureId = (source === 'example' ? 'example-' : 'capture-') + new Date().toISOString().replace(/[-:]/g, '').replace(/\..*/, '').replace('T', '-');
  if (!$('sceneName').value) $('sceneName').value = S.captureId;
  if (Number.isFinite($('refHeight').valueAsNumber)) $('deskHeight').value = $('refHeight').valueAsNumber;
  S.prepared = null; $('prepOut').replaceChildren(); $('runBox').hidden = true;
  $('selected').replaceChildren(...Array.from(S.groups.keys(), n => new Option(n, n)));
  view.bind(S.scene, S.meshes);
  setRobot(S.robot);
  // Start with the cans the chosen robot can reach from its default spot; the user can change any of them.
  for (const root of targets()) if (!reachable(root)) S.roles.set(root, 'clutter');
  choose(S.groups.keys().next().value);
  finishCheck(result);
  status('Scene: ' + S.scene.desk_width_cm + ' × ' + S.scene.desk_depth_cm + ' cm desk, ' + S.groups.size + ' object(s).');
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
    const [bx, by] = S.bin, o = inner / 2 + t / 2;
    const tag = {draggable: 'bin', frame: false};
    extras.push(box('bin', 'bin', bx, by, z0 + .5, inner + 2 * t, inner + 2 * t, 1, COLORS.bin, {...tag, label: 'Goal'}));
    for (const [dx, dy, w, d] of [[-o, 0, t, inner + 2 * t], [o, 0, t, inner + 2 * t], [0, -o, inner, t], [0, o, inner, t]])
      extras.push(box('bin-wall', 'bin', bx + dx, by + dy, z0 + wall / 2, w, d, wall, [96, 178, 128], tag));
  }
  if (S.robotPose) {
    const [rx, ry, yaw] = S.robotPose, tag = {draggable: 'robot', frame: false}, label = S.robotPlaced ? 'Robot' : 'Robot (auto)';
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
  updateExtras();
  view.draw(new Set((S.step === 2 ? S.groups?.get(S.active) || [] : []).map(o => o.name)));
}

// ------------------------------------------------------------------ 2 layout (Nick's editor behaviour)
function choose(name) {
  S.active = name; $('selected').value = name || '';
  const parts = S.groups?.get(name);
  for (const id of ['x', 'y', 'angle']) $(id).disabled = !parts;
  if (parts) { const root = parts.find(p => p.name === name) || parts[0];
    $('x').value = fmt(root.x); $('y').value = fmt(root.y); $('angle').value = fmt(root.yaw); }
  redraw();
}
function finishCheck({errors = [], warnings = []}) {
  const messages = [];
  if (errors.length) messages.push('Blocked: ' + errors.join('. ') + '.');
  if (warnings.length) messages.push('Allowed overhang: ' + warnings.join('. ') + '.');
  $('issues').textContent = messages.join(' ') || 'Geometry checks passed.';
  $('issues').classList.toggle('bad', errors.length > 0);
  S.blocked = errors.length > 0;
  refreshSteps(); taskChecks();
}
function validate() {
  const version = ++editVersion; clearTimeout(checkTimer); S.blocked = true;
  $('issues').textContent = 'Checking placement…';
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
function exportUsd() {
  return objectScene(S.scene.objects, S.scene.desk_width_cm, S.scene.desk_depth_cm, S.scene.desktop_shape, S.scene.attachments, {
    deskHeightCm: deskH(), captureId: S.captureId, time: new Date().toISOString(),
    tool: 'webapp/server.py (wizard: capture, edit, task)', accepted: null, revisions: null});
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
$('view').onpointerdown = e => {
  if (!S.scene || drag) return;
  const [sx, sy] = pointer(e), part = view.hit(sx, sy);
  let kind = 'orbit';
  if (S.step === 4 && S.mode === 'bin') { placeAt('bin', sx, sy); kind = 'bin'; }
  else if (S.step === 4 && S.mode === 'robot') { placeAt('robot', sx, sy); kind = 'robot'; }
  else if (part?.draggable && S.step >= 3 && S.step <= 4) kind = part.draggable;
  else if (part?.kind === 'object' && S.step === 4 && S.mode === 'target') {
    const root = S.rootOf.get(part.name);
    S.roles.set(root, S.roles.get(root) === 'target' ? 'clutter' : 'target');
    S.prepared = null; renderRoles(); taskChecks(); refreshSteps(); redraw();
    return;
  } else if (part?.kind === 'object' && (S.step === 2 || (S.step === 4 && S.mode === 'move'))) {
    choose(S.rootOf.get(part.name)); kind = 'object';
  }
  drag = {id: e.pointerId, x: e.clientX, y: e.clientY, kind};
  $('view').setPointerCapture(e.pointerId);
};
$('view').onpointermove = e => {
  if (!drag || drag.id !== e.pointerId) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
  if (drag.kind === 'object') transform(...view.groundDelta(dx, dy), 0);
  else if (drag.kind === 'bin' || drag.kind === 'robot') placeAt(drag.kind, ...pointer(e));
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
  const text = {2: 'Drag objects to move them · drag empty space to orbit', 3: 'Drag the robot to move it',
    4: {target: 'Click objects to mark them as targets', bin: 'Click where the goal bin goes', robot: 'Click where the robot stands',
      move: 'Drag objects to move them'}[S.mode], 5: '', 6: ''}[S.step] || '';
  $('hint').textContent = text; $('hint').hidden = !text;
  $('view').classList.toggle('placing', S.step === 4 && (S.mode === 'bin' || S.mode === 'robot'));
}

// ------------------------------------------------------------------ 3 robot
function setRobot(id) {
  S.robot = id;
  const W = S.scene?.desk_width_cm || 100, D = S.scene?.desk_depth_cm || 60;
  S.binSurface = mobile() ? $('binSurface').value : 'desk';
  S.robotPose = mobile() ? [-90, -70, 0] : [-15, D / 2, 0];  // the pipeline's defaults, in the capture frame
  S.robotPlaced = false; S.bin = null; S.prepared = null;
  $('binSurfaceRow').hidden = !mobile(); $('yawRow').hidden = !mobile(); $('robotYaw').value = 0;
  document.querySelectorAll('.card').forEach(c => c.classList.toggle('on', c.dataset.id === id));
  if (W) taskChecks();
  redraw();
}
function renderRobots() {
  $('robots').replaceChildren(...S.robots.map(r => {
    const card = document.createElement('label');
    card.className = 'card'; card.dataset.id = r.id;
    card.innerHTML = `<input type="radio" name="robot" value="${esc(r.id)}"><div><b>${esc(r.id)}</b><span>${esc(r.label)}</span></div>`;
    card.querySelector('input').checked = r.id === S.robot;
    card.querySelector('input').onchange = () => setRobot(r.id);
    return card;
  }));
  setRobot(S.robot);
}

// ------------------------------------------------------------------ 4 task
function setMode(mode) {
  S.mode = mode;
  document.querySelectorAll('#modes button').forEach(b => b.classList.toggle('on', b.dataset.mode === mode));
  $('modeHint').textContent = {target: 'Click an object in the view (or the list) to toggle it as a target. Everything else is protected clutter.',
    bin: mobile() && S.binSurface === 'floor' ? 'Click on the floor where the goal bin should stand.' : 'Click on the desk where the goal bin should sit.',
    robot: mobile() ? 'Click on the floor where the mobile base starts.' : 'Click beside the desk edge where the pedestal stands.',
    move: 'Drag objects to fine-tune the layout.'}[mode];
  hint();
}
document.querySelectorAll('#modes button').forEach(b => b.onclick = () => setMode(b.dataset.mode));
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
    const role = S.roles.get(root), row = document.createElement('div'), head = S.groups.get(root)[0];
    row.className = role;
    const c = role === 'target' ? COLORS.target : COLORS.clutter;
    row.innerHTML = `<span class="dot" style="background:rgb(${c})"></span><span class="name">${esc(root)} <small class="muted">${esc(head.category || '')}</small></span><span class="role">${role}</span>`;
    row.onclick = () => { S.roles.set(root, role === 'target' ? 'clutter' : 'target'); S.prepared = null; renderRoles(); taskChecks(); refreshSteps(); redraw(); };
    return row;
  }));
}
$('binAuto').onclick = () => { S.bin = null; S.prepared = null; redraw(); taskChecks(); };
$('robotAuto').onclick = () => { setRobot(S.robot); };
$('binSurface').onchange = () => { S.binSurface = $('binSurface').value; S.bin = null; setMode(S.mode); redraw(); taskChecks(); };
$('robotYaw').onchange = () => { if (S.robotPose) { S.robotPose[2] = ($('robotYaw').valueAsNumber || 0) * Math.PI / 180; S.robotPlaced = true; redraw(); } };
$('deskHeight').onchange = () => { S.prepared = null; redraw(); taskChecks(); };
$('task').oninput = () => { S.prepared = null; };

// Quick feedback mirroring pipeline/spec.py; the pipeline's own checks run when the scene is prepared.
function taskChecks() {
  if (!S.scene) return;
  const W = S.scene.desk_width_cm / 100, D = S.scene.desk_depth_cm / 100, hx = W / 2, hy = D / 2;
  const toScene = ([x, y]) => [x / 100 - hx, y / 100 - hy];
  const out = [], t = targets();
  const pts = t.map(r => { const p = S.groups.get(r).find(o => o.name === r) || S.groups.get(r)[0]; return [r, toScene([p.x, p.y])]; });
  if (!t.length) out.push(['bad', 'Mark at least one target.']);
  else out.push(['ok', t.length + ' target(s): ' + t.join(', ')]);
  if (S.blocked) out.push(['bad', 'The layout has blocking geometry problems (step 2).']);
  const bin = S.bin && toScene(S.bin);
  $('binInfo').textContent = S.bin ? `${S.binSurface} bin at (${fmt(bin[0])}, ${fmt(bin[1])}) m` : 'Auto: nearest clear spot in reach';
  const pose = S.robotPose && toScene(S.robotPose);
  $('robotInfo').textContent = (S.robotPlaced ? '' : 'Auto · ') + `${S.robot} at (${fmt(pose[0])}, ${fmt(pose[1])}) m`;
  if (!mobile()) {
    if (S.robotPlaced) {
      const gap = Math.max(Math.abs(pose[0]) - hx, Math.abs(pose[1]) - hy) - .125;
      if (gap < 0) out.push(['bad', 'The pedestal overlaps the desk: move it beside an edge.']);
      else if (gap > .2) out.push(['bad', `The pedestal is ${fmt(gap)} m from the desk edge (max 0.20 m).`]);
    }
    for (const [name, p] of pts) {
      const r = Math.hypot(p[0] - pose[0], p[1] - pose[1]);
      if (r < .25 || r > .85) out.push(['bad', `${name} is ${fmt(r)} m from the robot (reach 0.25–0.85 m).`]);
    }
    if (bin) {
      if (Math.abs(bin[0]) > hx - .131 || Math.abs(bin[1]) > hy - .131) out.push(['bad', 'The goal bin must sit fully on the desk.']);
      for (const [root, parts] of S.groups) for (const o of parts) {
        const yaw = o.yaw * Math.PI / 180, ex = (Math.abs(Math.cos(yaw)) * o.width + Math.abs(Math.sin(yaw)) * o.depth) / 200,
          ey = (Math.abs(Math.sin(yaw)) * o.width + Math.abs(Math.cos(yaw)) * o.depth) / 200, [ox, oy] = toScene([o.x, o.y]);
        if (Math.abs(ox - bin[0]) < ex + .131 && Math.abs(oy - bin[1]) < ey + .131) { out.push(['bad', `The goal bin overlaps ${root}.`]); break; }
      }
      if (Math.hypot(bin[0] - pose[0], bin[1] - pose[1]) > .85) out.push(['bad', 'The goal bin is beyond the robot\'s reach (0.85 m).']);
    }
  } else {
    const radius = MOBILE[S.robot] / 100;
    const gap = Math.hypot(Math.max(0, Math.abs(pose[0]) - hx), Math.max(0, Math.abs(pose[1]) - hy));
    if (S.robotPlaced && gap < radius) out.push(['bad', `The base must start ${fmt(radius)} m clear of the desk.`]);
    for (const [name, p] of pts) {
      const edge = Math.min(hx - Math.abs(p[0]), hy - Math.abs(p[1]));
      if (edge > .3) out.push(['bad', `${name} is ${fmt(edge)} m in from the nearest desk edge (arm reach 0.30 m).`]);
    }
    if (bin && S.binSurface === 'floor') {
      const g = Math.hypot(Math.max(0, Math.abs(bin[0]) - hx - .16), Math.max(0, Math.abs(bin[1]) - hy - .16));
      if (g < .25) out.push(['bad', 'A floor bin must stand 0.25 m clear of the desk.']);
    }
  }
  $('taskIssues').replaceChildren(...out.map(([k, text]) => { const li = document.createElement('li'); li.className = k; li.textContent = text; return li; }));
  refreshSteps();
}

// The ingest sidecar (docs/scene-interface.md): roles by prim path, desk height, robot and goal (capture frame, metres).
function primPath(root) {
  const index = S.scene.objects.findIndex(o => o.name === root) + 1;
  return S.groups.get(root).length === 1 ? `/Workspace/Object_${index}_${root.replace(/[^A-Za-z0-9_]/g, '_')}` : `/Workspace/Assembly_${index}`;
}
function sidecar() {
  const roles = {};
  for (const root of S.groups.keys()) roles[primPath(root)] = S.roles.get(root) === 'target' ? 'target' : 'clutter';
  const side = {desk_height: deskH() / 100, roles, robot: {type: S.robot}};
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

// ------------------------------------------------------------------ 5 simulate
$('prepare').onclick = async () => {
  if (!S.scene) return;
  const box = $('prepOut');
  $('prepare').disabled = true; $('runBox').hidden = true;
  box.innerHTML = '<p class="status">Validating the scene and designing variations… (OpenAI designer: up to a minute)</p>';
  try {
    const result = await post('/api/prepare', {name: $('sceneName').value || S.captureId, robot: S.robot, usda: exportUsd(),
      sidecar: sidecar(), task: $('task').value, count: $('count').valueAsNumber || 6, designer: $('designer').value});
    S.prepared = result; $('sceneName').value = result.name;
    renderPrepared();
  } catch (e) { box.innerHTML = `<p class="status bad">${esc(e.message)}</p>`; }
  finally { $('prepare').disabled = false; }
};
function describe(env) {
  if (env.control) return 'Control: the layout as captured';
  const change = env.changes.map(c => `${c.entity} ${c.field} → ${Array.isArray(c.value) ? '(' + c.value.map(v => fmt(v, 3)).join(', ') + ')' : fmt(c.value, 3)}`).join('; ');
  return `${env.factor} = ${fmt(env.parameter, 3)} · ${change}`;
}
function renderPrepared() {
  const r = S.prepared, box = $('prepOut');
  if (!r.ingest_ok) {
    box.innerHTML = `<ul class="issues"><li class="bad">The pipeline rejected the scene. Fix it in steps 2–4 and try again.</li></ul><pre class="log">${esc(r.ingest_log)}</pre>`;
    return;
  }
  const warns = (r.ingest_log.match(/^\s*warn\s+.*$/gm) || []).map(w => `<li>${esc(w.trim().replace(/^warn\s+/, ''))}</li>`).join('');
  if (!r.designer_ok) {
    box.innerHTML = `<ul class="issues"><li class="ok">Scene accepted by ingest.</li>${warns}<li class="bad">The variation designer failed.</li></ul><pre class="log">${esc(r.designer_log)}</pre>`;
    return;
  }
  const rows = r.environments.map(env => `<tr>
      <td><input type="radio" name="initial" value="${env.id}" ${env.id === r.suggested.initial ? 'checked' : ''} ${env.build_error ? 'disabled' : ''}></td>
      <td><input type="checkbox" name="adverse" value="${env.id}" ${env.id === r.suggested.adverse ? 'checked' : ''} ${env.build_error ? 'disabled' : ''}></td>
      <td title="${esc(env.id)}">${esc(describe(env))}${env.build_error ? `<div class="status bad">Won't build: ${esc(env.build_error)}</div>` : ''}</td>
      <td><div class="bar"><i style="width:${Math.round(env.extremeness * 100)}%"></i></div></td></tr>`).join('');
  box.innerHTML = `<ul class="issues"><li class="ok">Scene accepted: ${esc(r.scene)}</li>${warns}
      <li class="ok">Designer: ${esc(r.designer?.source || '')}${r.designer?.model ? ' (' + esc(r.designer.model) + ')' : ''}</li></ul>
    <table class="variants"><thead><tr><th>Initial</th><th>Adverse</th><th>Variation</th><th>Stress</th></tr></thead><tbody>${rows}</tbody></table>
    <div class="minimaps"><figure><figcaption>Initial</figcaption><svg id="mapInitial"></svg></figure><figure><figcaption>Adverse</figcaption><svg id="mapAdverse"></svg></figure></div>
    <details><summary>Ingest and designer logs</summary><pre class="log">${esc(r.ingest_log)}\n\n${esc(r.designer_log)}</pre></details>`;
  const broken = r.environments.filter(e => e.build_error);
  if (broken.length) box.querySelector('.issues').insertAdjacentHTML('beforeend',
    `<li class="bad">${broken.length} of ${r.environments.length} scene(s) fail to build locally, so they can't run. First error: ${esc(broken[0].build_error)}</li>`);
  box.querySelectorAll('input').forEach(i => i.onchange = drawMaps);
  drawMaps();
  $('runBox').hidden = false;
}
function chosen() {
  const initial = document.querySelector('input[name=initial]:checked')?.value;
  const adverse = [...document.querySelectorAll('input[name=adverse]:checked')].map(i => i.value).filter(v => v !== initial);
  return {initial, adverse};
}
const envById = id => S.prepared?.environments.find(e => e.id === id);
async function drawMaps() {
  const {initial, adverse} = chosen();
  await miniMap($('mapInitial'), envById(initial)?.spec);
  await miniMap($('mapAdverse'), envById(adverse[0])?.spec, envById(initial)?.spec);
}
// Top-down map of a scene spec (scene frame, metres): desk, clutter, obstacles, targets, bin, robot.
const specCache = new Map();
async function loadSpec(path) {
  if (!path) return null;
  if (!specCache.has(path)) specCache.set(path, fetch(fileUrl(path)).then(r => r.ok ? r.json() : null).catch(() => null));
  return specCache.get(path);
}
async function miniMap(svg, specPath, basePath, height = 150) {
  if (!svg) return;
  const spec = await loadSpec(specPath), base = basePath && basePath !== specPath ? await loadSpec(basePath) : null;
  if (!spec) { svg.innerHTML = ''; return; }
  const [sx, sy] = spec.desk.size, pts = [[-sx / 2, -sy / 2], [sx / 2, sy / 2], spec.bin.center];
  if (spec.robot_mount) pts.push(spec.robot_mount.position);
  if (spec.robot?.start) pts.push(spec.robot.start);
  const pad = .25 + (spec.robot?.start ? (MOBILE[spec.robot.type] || 35) / 100 : 0), xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
  svg.setAttribute('viewBox', `${x0} ${-y1} ${x1 - x0} ${y1 - y0}`);
  svg.style.width = '100%'; svg.style.height = height + 'px';
  const rect = (x, y, w, h, fill, extra = '') => `<rect x="${x}" y="${-(y + h)}" width="${w}" height="${h}" fill="${fill}" ${extra}/>`;
  let out = rect(-sx / 2, -sy / 2, sx, sy, 'rgb(225,205,170)');
  for (const b of [...(spec.clutter || []), ...(spec.obstacles || [])]) out += rect(b.min[0], b.min[1], b.max[0] - b.min[0], b.max[1] - b.min[1], 'rgb(112,132,160)');
  const bin = spec.bin, [iw, id] = bin.inner_size;
  out += rect(bin.center[0] - iw / 2, bin.center[1] - id / 2, iw, id, 'none', 'stroke="rgb(58,156,104)" stroke-width="0.015"');
  if (spec.robot_mount) { const p = spec.robot_mount.position; out += rect(p[0] - .125, p[1] - .125, .25, .25, 'rgb(62,68,82)'); }
  if (spec.robot?.start) out += `<circle cx="${spec.robot.start[0]}" cy="${-spec.robot.start[1]}" r="${(MOBILE[spec.robot.type] || 35) / 100}" fill="rgb(62,68,82)" opacity=".85"/>`;
  for (const c of base?.cans || []) out += `<circle cx="${c.position[0]}" cy="${-c.position[1]}" r="${c.radius}" fill="none" stroke="rgb(226,92,52)" stroke-width="0.006" stroke-dasharray="0.012"/>`;
  for (const c of spec.cans) out += `<circle cx="${c.position[0]}" cy="${-c.position[1]}" r="${c.radius}" fill="rgb(226,92,52)"/>`;
  svg.innerHTML = out;
}
$('run').onclick = async () => {
  const {initial, adverse} = chosen();
  if (!initial || !adverse.length) { $('runStatus').innerHTML = '<p class="status bad">Choose one initial and at least one adverse scenario.</p>'; return; }
  const runs = [{env: initial, label: 'initial', title: 'Initial · ' + describe(envById(initial))},
    ...adverse.map((env, i) => ({env, label: adverse.length > 1 ? 'adverse-' + (i + 1) : 'adverse', title: 'Adverse · ' + describe(envById(env))}))];
  $('run').disabled = true;
  try {
    S.status = await post('/api/run', {name: S.prepared.name, batch_dir: S.prepared.batch_dir, runs,
      seeds: $('seeds').valueAsNumber || 1, jitter: ($('jitter').valueAsNumber || 0) / 1000});
    renderRunStatus(); startPolling(S.prepared.name);
  } catch (e) { $('runStatus').innerHTML = `<p class="status bad">${esc(e.message)}</p>`; $('run').disabled = false; }
};
function startPolling(name) {
  clearInterval(poll);
  poll = setInterval(async () => {
    try {
      S.status = await get('/api/status?name=' + encodeURIComponent(name));
      renderRunStatus();
      if (!S.status.running) { clearInterval(poll); $('run').disabled = false; refreshSteps(); loadHistory(); go(6); }
    } catch (e) { /* keep polling through a restart */ }
  }, 4000);
}
const clock = s => Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
function renderRunStatus() {
  const st = S.status; if (!st) return;
  $('runStatus').innerHTML = st.envs.map(env => {
    const last = env.log_tail.trim().split('\n').filter(Boolean).at(-1) || '';
    return `<div class="envrow"><div class="top"><b>${esc(env.title)}</b><span class="chip ${env.state}">${env.state} ${env.started ? clock(env.elapsed_s) : ''}</span></div>
      <div class="last">${esc(env.state === 'failed' ? failure(env) : last)}</div><details><summary>Log</summary><pre class="log">${esc(env.log_tail)}</pre></details></div>`;
  }).join('');
  refreshSteps();
}

// ------------------------------------------------------------------ 6 results
// Where a failed scenario stopped, from the pipeline log: before Antioch (build/push) or in the run itself.
function failure(env) {
  const lines = env.log_tail.trim().split('\n').filter(Boolean), last = lines.at(-1) || '';
  const reached = /^eval\s/m.test(env.log_tail) ? 'Antioch ran but the pipeline failed afterwards'
    : /^pushed\s/m.test(env.log_tail) ? 'The scene was uploaded but the Antioch run did not start'
    : /^built\s/m.test(env.log_tail) ? 'The scene built locally but the upload to Antioch failed'
    : 'Failed before reaching Antioch (building the scene)';
  return env.state === 'interrupted' ? 'Interrupted: the web app stopped during this run.' : `${reached}: ${last}`;
}
function renderResults() {
  const box = $('results'), st = S.status;
  if (!st) { box.innerHTML = '<div class="nores">No run in this session yet. Pick an earlier run on the right.</div>'; return; }
  $('bundle').href = '/api/bundle?name=' + encodeURIComponent(st.name);
  box.replaceChildren(...st.envs.map(env => {
    const card = document.createElement('article');
    card.className = 'result';
    const runs = env.runs || [];
    const verdicts = runs.map(r => {
      const ok = String(r.outcome).endsWith('passed');
      const contacts = r.clutter_contacts ? Object.keys(r.clutter_contacts).length : 0;
      return `<span class="verdict">seed ${esc(r.seed ?? '–')}: <b class="${ok ? 'ok' : 'bad'}">${ok ? 'passed' : esc(String(r.outcome).replace(/^.*\./, ''))}</b>
        · ${esc(r.cans_cleared ?? '?')}/${esc(r.cans_total ?? '?')} cleared${contacts ? ' · ' + contacts + ' clutter contact(s)' : ''}
        ${(r.failures || []).filter(Boolean).length ? ' · ' + esc(r.failures.filter(Boolean).join(', ')) : ''}${r.error ? ' · ' + esc(r.error) : ''}</span>`;
    }).join('');
    card.innerHTML = `<div class="side"><div><h3>${esc(env.title)}</h3>
        <p class="sub">${esc(env.env)} · ${env.state}${env.invocation_id ? ' · invocation ' + esc(env.invocation_id) : ''}</p></div>
        <svg class="map"></svg></div>
      <div class="media"></div><div class="verdicts">${verdicts}</div><svg class="plot"></svg><div class="downloads"></div>
      ${env.state !== 'done' ? `<p class="status bad">${esc(failure(env))}</p><details open><summary>Log</summary><pre class="log">${esc(env.log_tail)}</pre></details>` : ''}`;
    card.querySelectorAll('pre.log').forEach(pre => requestAnimationFrame(() => { pre.scrollTop = pre.scrollHeight; }));
    if (!runs.length) card.querySelector('.plot').remove();
    miniMap(card.querySelector('.map'), env.spec, env.label === 'initial' ? null : st.envs.find(e => e.label === 'initial')?.spec, 92);
    const run = runs.find(r => r.video) || runs[0];
    const media = card.querySelector('.media');
    if (run?.video?.mp4) {
      const video = document.createElement('video');
      video.src = fileUrl(run.video.mp4); video.controls = true; video.muted = true; video.preload = 'metadata';
      media.append(video);
      media.insertAdjacentHTML('beforeend', `<div class="controls"><a class="button" href="${fileUrl(run.video.mp4, true)}">Download video (MP4)</a></div>`);
    } else if (run?.video?.frames) {
      media.append(framePlayer(run.video.frames, env.label));
      media.insertAdjacentHTML('beforeend', `<p class="hint">No ffmpeg here, so the frames play in the browser. Save WebM records the clip; install ffmpeg (winget install ffmpeg) for MP4s.</p>`);
    }
    else if (env.state === 'done') media.innerHTML = '<p class="muted">No review-camera video was recorded for this run.</p>';
    const downloads = card.querySelector('.downloads');
    const order = {telemetry: 0, video: 1, frames: 2, data: 3, image: 4, log: 5, file: 6};
    for (const r of runs) {
      const files = [...r.artifacts].sort((a, b) => order[a.kind] - order[b.kind] || a.name.localeCompare(b.name));
      if (runs.length > 1) downloads.insertAdjacentHTML('beforeend', `<b>Seed ${esc(r.seed)}</b>`);
      for (const f of files) downloads.insertAdjacentHTML('beforeend',
        `<div class="dl-${f.kind}"><span class="k">${f.kind}</span><a href="${fileUrl(f.path, true)}">${esc(f.name)}</a> <small class="muted">${(f.bytes / 1e6).toFixed(f.bytes > 1e5 ? 1 : 3)} MB</small></div>`);
      const traj = files.find(f => f.name.endsWith('trajectory.json'));
      if (traj && r === run) plotTrajectory(card.querySelector('.plot'), traj.path);
    }
    downloads.insertAdjacentHTML('beforeend', `<div><span class="k">log</span><a href="${fileUrl(env.log, true)}">pipeline log</a> · <a href="${fileUrl(env.spec, true)}">scene spec</a></div>`);
    return card;
  }));
}
// Height of the hand and of each target over time, from the scenario's trajectory.json (10 Hz).
async function plotTrajectory(svg, path) {
  try {
    const data = await (await fetch(fileUrl(path))).json(), samples = data.samples || [];
    if (!samples.length) return;
    const T = samples.at(-1).t || 1, zs = samples.flatMap(s => [s.hand[2], ...s.cans.map(c => c[2])]);
    const z0 = Math.min(...zs), z1 = Math.max(...zs), W = 600, H = 150, px = t => 30 + t / T * (W - 40), py = z => H - 18 - (z - z0) / (z1 - z0 || 1) * (H - 30);
    const line = (get, color, width = 1.5) => `<polyline fill="none" stroke="${color}" stroke-width="${width}" points="${samples.map(s => px(s.t) + ',' + py(get(s))).join(' ')}"/>`;
    const n = samples[0].cans.length;
    let out = `<text x="30" y="11" font-size="11" fill="#5d6675">height (m) vs time: hand (dark), targets (orange) · ${fmt(T, 1)} s</text>`;
    out += `<text x="2" y="${py(z1) + 4}" font-size="10" fill="#5d6675">${fmt(z1)}</text><text x="2" y="${py(z0)}" font-size="10" fill="#5d6675">${fmt(z0)}</text>`;
    out += line(s => s.hand[2], '#1d2430');
    for (let i = 0; i < n; i++) out += line(s => s.cans[i][2], 'rgb(226,92,52)', 2);
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.innerHTML = out;
  } catch (e) { /* the plot is optional */ }
}
// Plays video_frames.zip when no MP4 could be made (no ffmpeg), and records it to WebM for download.
function framePlayer(zip, label) {
  const wrap = document.createElement('div'), canvas = document.createElement('canvas');
  canvas.className = 'player'; canvas.width = 960; canvas.height = 540;
  wrap.innerHTML = '<div class="controls"><button class="play">▶</button><input type="range" min="0" value="0"><span class="t"></span><button class="rec">Save WebM</button></div>';
  wrap.prepend(canvas);
  const ctx = canvas.getContext('2d'), slider = wrap.querySelector('input'), frames = [];
  let fps = 30, i = 0, timer = null;
  const show = k => { const img = frames[k]; if (img?.complete) ctx.drawImage(img, 0, 0, canvas.width, canvas.height); slider.value = k; wrap.querySelector('.t').textContent = (k / fps).toFixed(1) + ' s'; };
  get('/api/frames?zip=' + encodeURIComponent(zip)).then(meta => {
    fps = meta.fps; slider.max = meta.count - 1;
    for (let k = 0; k < meta.count; k++) { const img = new Image(); img.src = `/api/frame?zip=${encodeURIComponent(zip)}&i=${k}`; frames.push(img); }
    frames[0].onload = () => show(0);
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
$('playBoth').onclick = () => {
  document.querySelectorAll('#results video').forEach(v => { v.currentTime = 0; v.play(); });
  document.querySelectorAll('#results .media > div').forEach(p => p.play?.());
};
async function loadHistory() {
  try {
    const {jobs} = await get('/api/jobs');
    S.hasHistory = jobs.length > 0; refreshSteps();
    $('history').replaceChildren(new Option('—', ''), ...jobs.map(j => new Option(
      `${j.name} · ${new Date(j.created * 1000).toLocaleString()} · ${j.labels.map((l, k) => l + ' ' + j.states[k]).join(', ')}`, j.name)));
  } catch (e) { /* none yet */ }
}
$('history').onchange = async () => {
  const name = $('history').value; if (!name) return;
  try { S.status = await get('/api/status?name=' + encodeURIComponent(name)); refreshSteps(); go(6); if (S.status.running) startPolling(name); }
  catch (e) { $('results').innerHTML = `<div class="nores">${esc(e.message)}</div>`; }
};

// ------------------------------------------------------------------ start
(async () => {
  try {
    const config = await get('/api/config');
    S.robots = config.robots; S.openai = config.openai; S.defaultTask = config.task;
    $('task').value = config.task;
    if (!config.openai) $('designer').value = 'offline';
    $('health').innerHTML = config.openai ? 'OpenAI key: set' : 'OpenAI key: <b class="bad">missing</b> (example scene and offline designer still work)';
  } catch (e) { $('health').textContent = 'Server not reachable.'; }
  renderRobots(); setMode('target'); loadHistory(); go(1);
})();
