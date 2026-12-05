// Orthographic scene view for the web app. Same projection and rasteriser as Nick's SceneView
// (capture/overlay/renderer.js), plus: colours chosen by the app (roles), extra parts drawn around the desk
// (goal bin, robot, floor, legs), picking that returns the part itself, and clicks mapped to desk/floor XY.
'use strict';

// Object-local faces of a box or upright elliptical cylinder, as capture/scene_review.py's surfaces().
function prism(shape, width, depth, height, segments = 28) {
  const w = width / 2, d = depth / 2, h = height / 2;
  const ring = shape === 'cylinder'
    ? Array.from({length: segments}, (_, i) => [w * Math.cos(i * 2 * Math.PI / segments), d * Math.sin(i * 2 * Math.PI / segments)])
    : [[-w, -d], [w, -d], [w, d], [-w, d]];
  const bottom = ring.map(([x, y]) => [x, y, -h]), top = ring.map(([x, y]) => [x, y, h]);
  return [bottom, top, ...ring.map((_, i) => [bottom[(i + ring.length - 1) % ring.length], bottom[i], top[i], top[(i + ring.length - 1) % ring.length]])];
}

class TaskView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', {alpha: false});
    this.extras = [];
    this.colorOf = () => [150, 150, 150];
    this.home();
    new ResizeObserver(() => this.draw()).observe(canvas);
  }
  home() { this.azimuth = -0.42; this.elevation = 0.72; this.zoom = 1; this.pan = [0, 0]; }
  top() { this.azimuth = 0; this.elevation = Math.PI / 2; }
  bind(scene, meshes) { this.scene = scene; this.meshes = meshes; this.home(); this.draw(); }
  basis() {
    const a = this.azimuth, e = this.elevation;
    return {ca: Math.cos(a), sa: Math.sin(a), ce: Math.cos(e), se: Math.sin(e)};
  }
  groundDelta(dx, dy) {
    const {ca, sa, se} = this.basis();
    const right = dx / this.scale, forward = -dy / (this.scale * se);
    return [right * ca - forward * sa, right * sa + forward * ca];
  }
  // Screen point -> world XY (cm) on the horizontal plane at height z (desk top is z = 0).
  groundAt(sx, sy, z = 0) {
    if (!this.frame) return null;
    const {ca, sa, ce, se} = this.basis(), {w, h, cx, cy, zc} = this.frame;
    const u = (sx - w / 2) / this.scale, v = (h / 2 - sy) / this.scale;
    const f = (v - (z - zc) * ce) / Math.max(se, 1e-6);
    return [u * ca - f * sa + cx, u * sa + f * ca + cy];
  }
  hit(x, y) {
    const id = this.pick?.[Math.floor(y) * this.canvas.width + Math.floor(x)] || 0;
    return id ? this.drawn[id - 1] : null;
  }
  parts() {
    const s = this.scene;
    const desk = {name: 'Desktop', kind: 'desk', shape: s.desktop_shape, x: s.desk_width_cm / 2, y: s.desk_depth_cm / 2, z: -1.5,
      yaw: 0, tilt: 0, width: s.desk_width_cm, depth: s.desk_depth_cm, height: 3, mesh: this.meshes[0]};
    return [...this.extras.filter(p => p.under), desk,
      ...s.objects.map((o, i) => ({...o, kind: 'object', index: i, ref: o, mesh: this.meshes[i + 1]})),
      ...this.extras.filter(p => !p.under)];
  }
  draw(selected = new Set()) {
    const canvas = this.canvas;
    const w = Math.max(1, Math.round(canvas.clientWidth)), h = Math.max(1, Math.round(canvas.clientHeight));
    if (!this.image || w !== canvas.width || h !== canvas.height) {
      canvas.width = w; canvas.height = h;
      this.image = this.ctx.createImageData(w, h); this.pixels = new Uint32Array(this.image.data.buffer);
      this.depth = new Float32Array(w * h); this.pick = new Int32Array(w * h);
    }
    this.pixels.fill(0xffeef2f4); this.depth.fill(-Infinity); this.pick.fill(0);
    this.selected = selected;
    if (!this.scene) { this.ctx.putImageData(this.image, 0, 0); this.frame = null; return; }
    const s = this.scene, cx = s.desk_width_cm / 2 + this.pan[0], cy = s.desk_depth_cm / 2 + this.pan[1];
    const {ca, sa, ce, se} = this.basis();
    const parts = this.parts();
    // Frame the desk plus a fixed margin, so placing a marker never rescales the view under the cursor.
    const dcx = s.desk_width_cm / 2, dcy = s.desk_depth_cm / 2;  // framing ignores panning
    let reach = Math.hypot(dcx, dcy) + (this.margin || 0), zmin = -3, zmax = 0;
    for (const p of parts) {
      if (p.frame === false) continue;
      const r = Math.hypot(p.width, p.depth) / 2;
      reach = Math.max(reach, Math.hypot(p.x - dcx, p.y - dcy) + r);
      zmin = Math.min(zmin, p.z - p.height / 2); zmax = Math.max(zmax, p.z + p.height / 2);
    }
    const span = 2 * reach, zc = (zmin + zmax) / 2;
    this.scale = this.zoom * Math.min(w * .94 / span, h * .9 / (span * se + (zmax - zmin) * ce));
    this.frame = {w, h, cx, cy, zc};
    this.drawn = parts;
    parts.forEach((part, index) => {
      const id = index + 1, yaw = part.yaw * Math.PI / 180, tilt = (part.tilt || 0) * Math.PI / 180;
      const co = Math.cos(yaw), si = Math.sin(yaw), ct = Math.cos(tilt), st = Math.sin(tilt);
      const base = this.colorOf(part), tint = selected.has(part.name) ? 34 : 0;
      for (const face of part.mesh) {
        const pts = face.map(([x, y, z]) => {
          const vy = y * ct - z * st, wz = part.z + y * st + z * ct;
          const wx = part.x + x * co - vy * si - cx, wy = part.y + x * si + vy * co - cy;
          const f = -wx * sa + wy * ca;
          return [w / 2 + (wx * ca + wy * sa) * this.scale, h / 2 - (f * se + (wz - zc) * ce) * this.scale, -f * ce + wz * se];
        });
        const [a, b, c] = pts, ux = b[0] - a[0], uy = b[1] - a[1], uz = (b[2] - a[2]) * this.scale,
          vx = c[0] - a[0], vy = c[1] - a[1], vz = (c[2] - a[2]) * this.scale;
        const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, mag = Math.hypot(nx, ny, nz);
        if (!mag || Math.abs(nz) < 1e-7) continue;
        const light = .7 + .3 * Math.abs((-.4 * nx - .6 * ny + .69 * nz) / mag);
        const [r, g, bl] = base.map(v => Math.min(255, Math.round(v * light + tint)));
        const rgba = (255 << 24) | (bl << 16) | (g << 8) | r;
        for (let i = 1; i < pts.length - 1; i++) this.triangle(a, pts[i], pts[i + 1], part.pickable === false ? 0 : id, rgba);
      }
    });
    this.ctx.putImageData(this.image, 0, 0);
    // Labels for task markers, drawn over the raster.
    this.ctx.font = '600 12px system-ui, sans-serif'; this.ctx.textAlign = 'center';
    for (const p of parts) {
      if (!p.label) continue;
      const wx = p.x - cx, wy = p.y - cy, f = -wx * sa + wy * ca, wz = p.z + p.height / 2 + 4;
      const x = w / 2 + (wx * ca + wy * sa) * this.scale, y = h / 2 - (f * se + (wz - zc) * ce) * this.scale - 6;
      const m = this.ctx.measureText(p.label).width;
      this.ctx.fillStyle = 'rgba(255,255,255,.88)'; this.ctx.fillRect(x - m / 2 - 5, y - 13, m + 10, 18);
      this.ctx.fillStyle = '#1d2430'; this.ctx.fillText(p.label, x, y);
    }
  }
  triangle(a, b, c, id, color) {
    const w = this.canvas.width, h = this.canvas.height;
    const ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - a[0], vy = c[1] - a[1], det = ux * vy - uy * vx;
    if (Math.abs(det) < 1e-7) return;
    const left = Math.max(0, Math.floor(Math.min(a[0], b[0], c[0]))), right = Math.min(w - 1, Math.ceil(Math.max(a[0], b[0], c[0])));
    const top = Math.max(0, Math.floor(Math.min(a[1], b[1], c[1]))), bottom = Math.min(h - 1, Math.ceil(Math.max(a[1], b[1], c[1])));
    const dz1 = b[2] - a[2], dz2 = c[2] - a[2];
    for (let y = top; y <= bottom; y++) {
      const dy = y + .5 - a[1]; let index = y * w + left;
      let u = ((left + .5 - a[0]) * vy - dy * vx) / det, v = (ux * dy - uy * (left + .5 - a[0])) / det;
      for (let x = left; x <= right; x++, index++, u += vy / det, v -= uy / det) {
        if (u < 0 || v < 0 || u + v > 1) continue;
        const z = a[2] + u * dz1 + v * dz2;
        if (z >= this.depth[index]) { this.depth[index] = z; this.pick[index] = id; this.pixels[index] = color; }
      }
    }
  }
}
