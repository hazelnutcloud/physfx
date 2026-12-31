/**
 * Articulated 3D Glock 19 (9×19mm Parabellum) Procedural CAD Asset Generator
 * Target runtime: Baku (headless Blender 5.3 Psychoscript)
 *
 * Coordinate Contract (Blender -> glTF Y-up):
 *   Scale: 1.0 = 1.0 m (G19 length ~0.187 m, height ~0.129 m, slide 0.174 m)
 *   +X = muzzle, -X = rear slide / beavertail
 *   +Z = top / optic (-> +Y in glTF), -Z = grip / magazine (-> -Y in glTF)
 *   -Y = right / ejection port side (-> +Z in glTF, facing default Three.js camera)
 *   +Y = left / slide stop & mag release side (-> -Z in glTF)
 *
 * Usage via Baku CLI:
 *   BAKU_RUNTIME_DIR=/tmp/baku ba --session physfx-g19 script --root /path/to/repo \
 *     web/firearms/g19/build_g19.js \
 *     --params '{"exportGlb":true,"glbPath":"web/firearms/g19/model.glb"}'
 */

const BARREL_AXIS_Z = 0.020;       // Iconic low Glock bore axis
const SLIDE_BOT_Z = 0.0062;        // Slide bottom rail line
const SLIDE_TOP_Z = 0.0358;        // Slide flat top deck
const SLIDE_REAR_X = -0.068;       // Rear slide face
const SLIDE_FRONT_X = 0.106;       // Front slide face (174 mm slide)
const MUZZLE_ANCHOR_X = 0.112;     // Threaded muzzle shoulder (187 mm OAL from -0.075 beavertail)
const THREAD_PROT_LEN = 0.010;     // MuzzleTip local X under MuzzleAnchor
const SLIDE_TRAVEL_M = 0.042;      // 42 mm G19 slide recoil stroke
const GRIP_TAN = Math.tan((22 * Math.PI) / 180); // Iconic 22 deg Glock grip angle (~0.4040)

const EXPORT_OBJECTS = [
  // Exterior opaque CAD shell
  'LowerFrame',
  'FrontSight',
  'RearSight',
  'Optic_RMR',
  // Translucent CAD cutaway shells
  'Slide',
  'Muzzle_Suppressor_Shell',
  // Dynamic barrel & muzzle hierarchy
  'TiltingBarrel',
  'Barrel_Assembly',
  'MuzzleAnchor',
  'Muzzle_A2',
  'Muzzle_Brake',
  'Muzzle_Suppressor_Baffles',
  'MuzzleTip',
  // Articulated animated mechanics & internals
  'RecoilSpring',
  'StrikerAssembly',
  'Trigger',
  'SlideStop',
  'FireSelector',
  'Magazine_G19',
  'ChamberRound_9mm',
  // Anchors & brass prototype
  'EjectionPortAnchor',
  'BrassCasing_9mm',
];

// ============================================================================
// Pure JS Watertight Hard-Surface CAD Mesh Builder
// ============================================================================

function v3Sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function v3Add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function v3Scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function v3Dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function v3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function v3Len(a) { return Math.hypot(a[0], a[1], a[2]); }
function v3Norm(a) {
  const l = v3Len(a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}

function polySignedArea2D(pts) {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const q = pts[(i + 1) % pts.length];
    a += p[0] * q[1] - q[0] * p[1];
  }
  return a * 0.5;
}

function ptInTri2D(p, a, b, c) {
  const c1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
  const c2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]);
  const c3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]);
  return c1 >= -1e-11 && c2 >= -1e-11 && c3 >= -1e-11;
}

function triangulateCCW(pts) {
  const n = pts.length;
  if (n < 3) return [];
  const idx = [];
  for (let i = 0; i < n; i++) idx.push(i);
  const tris = [];
  let guard = n * n + 10;
  while (idx.length > 3 && guard-- > 0) {
    let earFound = false;
    const m = idx.length;
    for (let i = 0; i < m; i++) {
      const iPrev = idx[(i + m - 1) % m];
      const iCurr = idx[i];
      const iNext = idx[(i + 1) % m];
      const a = pts[iPrev], b = pts[iCurr], c = pts[iNext];
      const cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
      if (cross <= 1e-12) continue;
      let contains = false;
      for (let j = 0; j < m; j++) {
        const k = idx[j];
        if (k === iPrev || k === iCurr || k === iNext) continue;
        if (ptInTri2D(pts[k], a, b, c)) {
          contains = true;
          break;
        }
      }
      if (!contains) {
        tris.push([iPrev, iCurr, iNext]);
        idx.splice(i, 1);
        earFound = true;
        break;
      }
    }
    if (!earFound) {
      tris.push([idx[0], idx[1], idx[2]]);
      idx.splice(1, 1);
    }
  }
  if (idx.length === 3) tris.push([idx[0], idx[1], idx[2]]);
  return tris;
}

class MeshBuilder {
  constructor(origin = [0, 0, 0]) {
    this.ox = origin[0];
    this.oy = origin[1];
    this.oz = origin[2];
    this.verts = [];
    this.faces = [];
    this.matIdx = [];
    this.mat = 0;
  }

  setMat(idx) {
    this.mat = idx;
    return this;
  }

  addVertW(x, y, z) {
    const id = this.verts.length / 3;
    this.verts.push(x - this.ox, y - this.oy, z - this.oz);
    return id;
  }

  addTri(a, b, c) {
    if (a === b || b === c || c === a) return;
    this.faces.push([a, b, c]);
    this.matIdx.push(this.mat);
  }

  addQuad(a, b, c, d) {
    this.faces.push([a, b, c, d]);
    this.matIdx.push(this.mat);
  }

  addBoxW(x0, x1, y0, y1, z0, z1) {
    const ax = Math.min(x0, x1), bx = Math.max(x0, x1);
    const ay = Math.min(y0, y1), by = Math.max(y0, y1);
    const az = Math.min(z0, z1), bz = Math.max(z0, z1);
    const v = [
      this.addVertW(ax, ay, az),
      this.addVertW(bx, ay, az),
      this.addVertW(bx, by, az),
      this.addVertW(ax, by, az),
      this.addVertW(ax, ay, bz),
      this.addVertW(bx, ay, bz),
      this.addVertW(bx, by, bz),
      this.addVertW(ax, by, bz),
    ];
    this.addQuad(v[0], v[3], v[2], v[1]); // -Z
    this.addQuad(v[4], v[5], v[6], v[7]); // +Z
    this.addQuad(v[0], v[1], v[5], v[4]); // -Y
    this.addQuad(v[2], v[3], v[7], v[6]); // +Y
    this.addQuad(v[0], v[4], v[7], v[3]); // -X
    this.addQuad(v[1], v[2], v[6], v[5]); // +X
    return this;
  }

  addChamferBoxW(x0, x1, y0, y1, z0, z1, bevel = 0.0012) {
    const ax = Math.min(x0, x1), bx = Math.max(x0, x1);
    const ay = Math.min(y0, y1), by = Math.max(y0, y1);
    const az = Math.min(z0, z1), bz = Math.max(z0, z1);
    const c = Math.min(bevel, (bx - ax) * 0.35, (by - ay) * 0.35, (bz - az) * 0.35);
    if (c < 1e-5) return this.addBoxW(ax, bx, ay, by, az, bz);
    const prof = [
      [ax + c, az],
      [bx - c, az],
      [bx, az + c],
      [bx, bz - c],
      [bx - c, bz],
      [ax + c, bz],
      [ax, bz - c],
      [ax, az + c],
    ];
    return this.addExtrudeYW(prof, ay, by, c);
  }

  addExtrudeYW(rawPts, y0, y1, bevelY = 0) {
    const ay = Math.min(y0, y1), by = Math.max(y0, y1);
    let pts = rawPts.map(p => [p[0], p[1]]);
    if (polySignedArea2D(pts) < 0) pts.reverse();
    const n = pts.length;
    const tris = triangulateCCW(pts);

    const insetPoly = (d) => {
      if (d <= 1e-6) return pts;
      return pts.map((p, i) => {
        const prev = pts[(i + n - 1) % n];
        const next = pts[(i + 1) % n];
        const e1 = [p[0] - prev[0], p[1] - prev[1]];
        const e2 = [next[0] - p[0], next[1] - p[1]];
        const l1 = Math.hypot(e1[0], e1[1]) || 1;
        const l2 = Math.hypot(e2[0], e2[1]) || 1;
        const n1 = [-e1[1] / l1, e1[0] / l1];
        const n2 = [-e2[1] / l2, e2[0] / l2];
        let bx = n1[0] + n2[0], bz = n1[1] + n2[1];
        const bl = Math.hypot(bx, bz) || 1;
        bx /= bl; bz /= bl;
        const dot = Math.max(0.4, bx * n1[0] + bz * n1[1]);
        const step = Math.min(d / dot, d * 1.6);
        return [p[0] + bx * step, p[1] + bz * step];
      });
    };

    const byEff = Math.min(bevelY, (by - ay) * 0.35);
    const rings = [];
    if (byEff > 1e-5) {
      const pIn = insetPoly(byEff * 0.85);
      rings.push({ y: ay, p: pIn });
      rings.push({ y: ay + byEff, p: pts });
      rings.push({ y: by - byEff, p: pts });
      rings.push({ y: by, p: pIn });
    } else {
      rings.push({ y: ay, p: pts });
      rings.push({ y: by, p: pts });
    }

    const rIds = rings.map(r => r.p.map(pt => this.addVertW(pt[0], r.y, pt[1])));
    const first = rIds[0];
    for (const [a, b, c] of tris) this.addTri(first[a], first[b], first[c]);
    const last = rIds[rIds.length - 1];
    for (const [a, b, c] of tris) this.addTri(last[a], last[c], last[b]);

    for (let r = 0; r < rIds.length - 1; r++) {
      const r0 = rIds[r], r1 = rIds[r + 1];
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        this.addQuad(r0[i], r1[i], r1[j], r0[j]);
      }
    }
    return this;
  }

  addExtrudeXW(rawPts, x0, x1) {
    const ax = Math.min(x0, x1), bx = Math.max(x0, x1);
    let pts = rawPts.map(p => [p[0], p[1]]);
    if (polySignedArea2D(pts) < 0) pts.reverse();
    const n = pts.length;
    const tris = triangulateCCW(pts);

    const r0 = pts.map(p => this.addVertW(ax, p[0], p[1]));
    const r1 = pts.map(p => this.addVertW(bx, p[0], p[1]));

    for (const [a, b, c] of tris) this.addTri(r0[a], r0[c], r0[b]);
    for (const [a, b, c] of tris) this.addTri(r1[a], r1[b], r1[c]);
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      this.addQuad(r0[i], r0[j], r1[j], r1[i]);
    }
    return this;
  }

  addRingExtrudeXW(outerYZ, innerYZ, x0, x1) {
    const ax = Math.min(x0, x1), bx = Math.max(x0, x1);
    const outPts = outerYZ.slice();
    const inPts = innerYZ.slice();
    if (polySignedArea2D(outPts) < 0) outPts.reverse();
    if (polySignedArea2D(inPts) < 0) inPts.reverse();
    const n = outPts.length;

    const o0 = outPts.map(p => this.addVertW(ax, p[0], p[1]));
    const o1 = outPts.map(p => this.addVertW(bx, p[0], p[1]));
    const i0 = inPts.map(p => this.addVertW(ax, p[0], p[1]));
    const i1 = inPts.map(p => this.addVertW(bx, p[0], p[1]));

    for (let k = 0; k < n; k++) {
      const j = (k + 1) % n;
      this.addQuad(o0[k], o0[j], o1[j], o1[k]);
      this.addQuad(i0[j], i0[k], i1[k], i1[j]);
      this.addQuad(o1[k], o1[j], i1[j], i1[k]);
      this.addQuad(o0[j], o0[k], i0[k], i0[j]);
    }
    return this;
  }

  addRevolveXW(profileXR, segs = 32, cy = 0, cz = BARREL_AXIS_Z, closedLoop = false) {
    const rings = [];
    const pts = profileXR.slice();

    if (closedLoop) {
      if (polySignedArea2D(pts) > 0) pts.reverse();
      for (const [x, r] of pts) {
        const ring = [];
        for (let s = 0; s < segs; s++) {
          const t = (s / segs) * Math.PI * 2;
          ring.push(this.addVertW(x, cy + r * Math.cos(t), cz + r * Math.sin(t)));
        }
        rings.push(ring);
      }
      const m = rings.length;
      for (let k = 0; k < m; k++) {
        const r0 = rings[k];
        const r1 = rings[(k + 1) % m];
        for (let s = 0; s < segs; s++) {
          const s2 = (s + 1) % segs;
          this.addQuad(r0[s], r1[s], r1[s2], r0[s2]);
        }
      }
      return this;
    }

    const first = pts[0], last = pts[pts.length - 1];
    const items = [];
    if (first[1] > 1e-6) items.push({ pole: true, id: this.addVertW(first[0], cy, cz) });
    for (const [x, r] of pts) {
      if (r <= 1e-6) {
        items.push({ pole: true, id: this.addVertW(x, cy, cz) });
      } else {
        const ring = [];
        for (let s = 0; s < segs; s++) {
          const t = (s / segs) * Math.PI * 2;
          ring.push(this.addVertW(x, cy + r * Math.cos(t), cz + r * Math.sin(t)));
        }
        items.push({ pole: false, ring });
      }
    }
    if (last[1] > 1e-6) items.push({ pole: true, id: this.addVertW(last[0], cy, cz) });

    for (let k = 0; k < items.length - 1; k++) {
      const a = items[k], b = items[k + 1];
      if (a.pole && b.pole) continue;
      if (a.pole && !b.pole) {
        for (let s = 0; s < segs; s++) {
          const s2 = (s + 1) % segs;
          this.addTri(a.id, b.ring[s2], b.ring[s]);
        }
      } else if (!a.pole && b.pole) {
        for (let s = 0; s < segs; s++) {
          const s2 = (s + 1) % segs;
          this.addTri(b.id, a.ring[s], a.ring[s2]);
        }
      } else {
        for (let s = 0; s < segs; s++) {
          const s2 = (s + 1) % segs;
          this.addQuad(a.ring[s], b.ring[s], b.ring[s2], a.ring[s2]);
        }
      }
    }
    return this;
  }

  addCylinderW(p0, p1, r0, r1 = r0, segs = 20) {
    const axis = v3Sub(p1, p0);
    const len = v3Len(axis);
    if (len < 1e-6) return this;
    const fwd = v3Scale(axis, 1 / len);
    const ref = Math.abs(fwd[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    const u = v3Norm(v3Cross(ref, fwd));
    const v = v3Cross(fwd, u);

    const ring0 = [], ring1 = [];
    for (let s = 0; s < segs; s++) {
      const t = (s / segs) * Math.PI * 2;
      const c = Math.cos(t), sn = Math.sin(t);
      const dir = v3Add(v3Scale(u, c), v3Scale(v, sn));
      const q0 = v3Add(p0, v3Scale(dir, r0));
      const q1 = v3Add(p1, v3Scale(dir, r1));
      ring0.push(this.addVertW(q0[0], q0[1], q0[2]));
      ring1.push(this.addVertW(q1[0], q1[1], q1[2]));
    }
    const c0 = this.addVertW(p0[0], p0[1], p0[2]);
    const c1 = this.addVertW(p1[0], p1[1], p1[2]);
    for (let s = 0; s < segs; s++) {
      const s2 = (s + 1) % segs;
      this.addTri(c0, ring0[s2], ring0[s]);
      this.addTri(c1, ring1[s], ring1[s2]);
      this.addQuad(ring0[s], ring0[s2], ring1[s2], ring1[s]);
    }
    return this;
  }

  addTubeW(points, radius, segs = 10) {
    const n = points.length;
    if (n < 2) return this;
    const tangents = [];
    for (let i = 0; i < n; i++) {
      if (i === 0) tangents.push(v3Norm(v3Sub(points[1], points[0])));
      else if (i === n - 1) tangents.push(v3Norm(v3Sub(points[n - 1], points[n - 2])));
      else tangents.push(v3Norm(v3Sub(points[i + 1], points[i - 1])));
    }

    const ref0 = Math.abs(tangents[0][2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    let u = v3Norm(v3Cross(ref0, tangents[0]));
    let v = v3Cross(tangents[0], u);

    const rings = [];
    for (let i = 0; i < n; i++) {
      if (i > 0) {
        const tPrev = tangents[i - 1], tCurr = tangents[i];
        const b = v3Cross(tPrev, tCurr);
        const bLen = v3Len(b);
        if (bLen > 1e-6) {
          const axis = v3Scale(b, 1 / bLen);
          const cosA = Math.max(-1, Math.min(1, v3Dot(tPrev, tCurr)));
          const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
          const rot = (vec) => {
            const kxv = v3Cross(axis, vec);
            const kdv = v3Dot(axis, vec);
            return [
              vec[0] * cosA + kxv[0] * sinA + axis[0] * kdv * (1 - cosA),
              vec[1] * cosA + kxv[1] * sinA + axis[1] * kdv * (1 - cosA),
              vec[2] * cosA + kxv[2] * sinA + axis[2] * kdv * (1 - cosA),
            ];
          };
          u = v3Norm(rot(u));
          v = v3Norm(v3Cross(tCurr, u));
        }
      }
      const p = points[i];
      const ring = [];
      for (let s = 0; s < segs; s++) {
        const a = (s / segs) * Math.PI * 2;
        const off = v3Add(v3Scale(u, Math.cos(a) * radius), v3Scale(v, Math.sin(a) * radius));
        const q = v3Add(p, off);
        ring.push(this.addVertW(q[0], q[1], q[2]));
      }
      rings.push(ring);
    }

    const cStart = this.addVertW(points[0][0], points[0][1], points[0][2]);
    const cEnd = this.addVertW(points[n - 1][0], points[n - 1][1], points[n - 1][2]);
    for (let s = 0; s < segs; s++) {
      const s2 = (s + 1) % segs;
      this.addTri(cStart, rings[0][s2], rings[0][s]);
      this.addTri(cEnd, rings[n - 1][s], rings[n - 1][s2]);
    }
    for (let i = 0; i < n - 1; i++) {
      const r0 = rings[i], r1 = rings[i + 1];
      for (let s = 0; s < segs; s++) {
        const s2 = (s + 1) % segs;
        this.addQuad(r0[s], r0[s2], r1[s2], r1[s]);
      }
    }
    return this;
  }

  addLoftedRingsW(ringList, capStart = true, capEnd = true) {
    const m = ringList.length;
    if (m < 2) return this;
    const n = ringList[0].length;
    const rIds = ringList.map(r => r.map(p => this.addVertW(p[0], p[1], p[2])));

    for (let k = 0; k < m - 1; k++) {
      const a = rIds[k], b = rIds[k + 1];
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        this.addQuad(a[i], a[j], b[j], b[i]);
      }
    }
    if (capStart) {
      let cx = 0, cy = 0, cz = 0;
      for (const p of ringList[0]) { cx += p[0]; cy += p[1]; cz += p[2]; }
      const c = this.addVertW(cx / n, cy / n, cz / n);
      for (let i = 0; i < n; i++) this.addTri(c, rIds[0][(i + 1) % n], rIds[0][i]);
    }
    if (capEnd) {
      let cx = 0, cy = 0, cz = 0;
      for (const p of ringList[m - 1]) { cx += p[0]; cy += p[1]; cz += p[2]; }
      const c = this.addVertW(cx / n, cy / n, cz / n);
      for (let i = 0; i < n; i++) this.addTri(c, rIds[m - 1][i], rIds[m - 1][(i + 1) % n]);
    }
    return this;
  }

  addTubeSectorXW(x0, x1, rIn, rOut, ang0, ang1, segs = 6, cy = 0, cz = BARREL_AXIS_Z) {
    const pts = [];
    for (let i = 0; i <= segs; i++) {
      const a = ang0 + (ang1 - ang0) * (i / segs);
      pts.push([cy + rOut * Math.cos(a), cz + rOut * Math.sin(a)]);
    }
    for (let i = segs; i >= 0; i--) {
      const a = ang0 + (ang1 - ang0) * (i / segs);
      pts.push([cy + rIn * Math.cos(a), cz + rIn * Math.sin(a)]);
    }
    return this.addExtrudeXW(pts, x0, x1);
  }

  toBuffers() {
    const positions = new Float32Array(this.verts);
    let totalIdx = 0;
    for (const f of this.faces) totalIdx += f.length;
    const face_vertices = new Int32Array(totalIdx);
    const face_sizes = new Int32Array(this.faces.length);
    const material_indices = new Int32Array(this.matIdx);
    let off = 0;
    for (let i = 0; i < this.faces.length; i++) {
      const f = this.faces[i];
      face_sizes[i] = f.length;
      for (let j = 0; j < f.length; j++) face_vertices[off++] = f[j];
    }
    return { positions, face_vertices, face_sizes, material_indices };
  }
}

// ============================================================================
// Materials (Tactical CAD Palette Matching M4A1 Showcase)
// ============================================================================

function makeMaterial(name, opts) {
  const mat = D.materials.new(name);
  mat.use_nodes = true;
  const nt = mat.node_tree;
  const bsdf = nt.nodes.get('Principled BSDF');
  bsdf.inputs.get('Base Color').default_value = opts.color;
  bsdf.inputs.get('Metallic').default_value = opts.metallic ?? 0.6;
  bsdf.inputs.get('Roughness').default_value = opts.roughness ?? 0.38;
  if (opts.alpha !== undefined && opts.alpha < 1.0) {
    bsdf.inputs.get('Alpha').default_value = opts.alpha;
    try { mat.surface_render_method = 'BLENDED'; } catch (_) {}
  }
  if (opts.emissionColor) {
    bsdf.inputs.get('Emission Color').default_value = opts.emissionColor;
    bsdf.inputs.get('Emission Strength').default_value = opts.emissionStrength ?? 0.6;
  }
  return mat;
}

function createMaterials() {
  return {
    polymer: makeMaterial('CAD_Polymer_Glock', {
      color: [0.042, 0.056, 0.072, 1.0],
      metallic: 0.14,
      roughness: 0.56,
    }),
    gunmetal: makeMaterial('CAD_Gunmetal', {
      color: [0.062, 0.085, 0.106, 1.0],
      metallic: 0.78,
      roughness: 0.34,
    }),
    steelDark: makeMaterial('CAD_Steel_Dark', {
      color: [0.09, 0.115, 0.14, 1.0],
      metallic: 0.88,
      roughness: 0.26,
    }),
    stainless: makeMaterial('CAD_Stainless', {
      color: [0.46, 0.52, 0.56, 1.0],
      metallic: 0.92,
      roughness: 0.20,
    }),
    translucentShell: makeMaterial('CAD_Cutaway_Glass', {
      color: [0.07, 0.26, 0.22, 1.0],
      metallic: 0.25,
      roughness: 0.20,
      alpha: 0.34,
      emissionColor: [0.12, 0.85, 0.55, 1.0],
      emissionStrength: 0.16,
    }),
    amberMech: makeMaterial('CAD_Internal_Amber', {
      color: [0.92, 0.52, 0.08, 1.0],
      metallic: 0.86,
      roughness: 0.24,
      emissionColor: [0.96, 0.58, 0.07, 1.0],
      emissionStrength: 0.58,
    }),
    phosphorAccent: makeMaterial('CAD_Phosphor_Accent', {
      color: [0.18, 0.92, 0.58, 1.0],
      metallic: 0.4,
      roughness: 0.28,
      emissionColor: [0.22, 0.95, 0.61, 1.0],
      emissionStrength: 0.65,
    }),
    brass: makeMaterial('CAD_Brass_9mm', {
      color: [0.90, 0.68, 0.22, 1.0],
      metallic: 0.94,
      roughness: 0.18,
      emissionColor: [0.85, 0.60, 0.15, 1.0],
      emissionStrength: 0.25,
    }),
    copper: makeMaterial('CAD_Copper_FMJ', {
      color: [0.84, 0.38, 0.16, 1.0],
      metallic: 0.92,
      roughness: 0.22,
      emissionColor: [0.85, 0.35, 0.12, 1.0],
      emissionStrength: 0.25,
    }),
    opticGlass: makeMaterial('CAD_Optic_Lens', {
      color: [0.12, 0.88, 0.58, 1.0],
      metallic: 0.1,
      roughness: 0.06,
      alpha: 0.18,
      emissionColor: [0.22, 0.95, 0.61, 1.0],
      emissionStrength: 0.34,
    }),
  };
}

async function commitMesh(name, builder, origin, materials, opts = {}) {
  const mesh = D.meshes.new(name);
  const obj = D.objects.new(name, mesh);
  C.scene.collection.objects.link(obj);
  obj.location = origin;
  for (const m of materials) mesh.materials.append(m);

  const buf = builder.toBuffers();
  await bulk.mesh_upload({
    object: name,
    positions: buf.positions,
    face_vertices: buf.face_vertices,
    face_sizes: buf.face_sizes,
    material_indices: buf.material_indices,
    smooth: !!opts.smooth,
  });

  if (opts.smooth && opts.edgeSplitAngleDeg) {
    const mod = obj.modifiers.new('CADEdgeSplit', 'EDGE_SPLIT');
    mod.split_angle = (opts.edgeSplitAngleDeg * Math.PI) / 180;
    mod.use_edge_angle = true;
  }

  return obj;
}

function createEmpty(name, location, parent = null) {
  const obj = D.objects.new(name, null);
  C.scene.collection.objects.link(obj);
  obj.empty_display_type = 'PLAIN_AXES';
  obj.empty_display_size = 0.015;
  if (parent) {
    obj.parent = parent;
    obj.matrix_parent_inverse = Matrix.Identity(4);
  }
  obj.location = location;
  return obj;
}

// ============================================================================
// Part Builders — Iconic Glock 19 Gen4/Gen5 MOS Compact 9x19mm
// ============================================================================

/** Helper: center X of grip magwell along Glock 22-deg grip axis as a function of Z. */
function gripCenterX(z) {
  // At z = -0.006 (top of grip under frame), center X = -0.0365
  // Going downward (-Z), X moves rearward by GRIP_TAN * (z - (-0.006))
  return -0.0365 + (z + 0.006) * GRIP_TAN;
}

function buildLowerFrame() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0); // Polymer

  // 1. Dust Cover & Upper Frame Chassis (x = -0.068 .. +0.104, z = -0.0065 .. +0.0058)
  // Left (+Y) and Right (-Y) continuous upper frame side walls framing internal trigger/locking block
  const frameSideXZ = [
    [-0.067,  0.0058],
    [ 0.1035, 0.0058],
    [ 0.1042, 0.0030],
    [ 0.1025, -0.0055],
    [ 0.044,  -0.0055],
    [ 0.042,  -0.0065],
    [-0.062,  -0.0065],
    [-0.0745, -0.0035], // Rear Glock beavertail tang sweep
    [-0.0745,  0.0018],
    [-0.067,   0.0058],
  ];
  b.addExtrudeYW(frameSideXZ, 0.0086, 0.0132, 0.0010);
  b.addExtrudeYW(frameSideXZ, -0.0132, -0.0086, 0.0010);

  // Solid front dust-cover floor beneath recoil spring (x = +0.032 .. +0.103)
  b.addChamferBoxW(0.032, 0.1032, -0.0124, 0.0124, -0.0060, 0.0018, 0.0010);

  // MIL-STD-1913 Under-Barrel Accessory Rail (Picatinny dust cover rail, x = +0.056 .. +0.101)
  b.addExtrudeXW([
    [-0.0094, -0.0056],
    [ 0.0094, -0.0056],
    [ 0.0112, -0.0082],
    [ 0.0088, -0.0106],
    [-0.0088, -0.0106],
    [-0.0112, -0.0082],
  ], 0.056, 0.074);
  b.addExtrudeXW([
    [-0.0094, -0.0056],
    [ 0.0094, -0.0056],
    [ 0.0112, -0.0082],
    [ 0.0088, -0.0106],
    [-0.0088, -0.0106],
    [-0.0112, -0.0082],
  ], 0.079, 0.101);
  // Continuous recessed rail neck bridging the cross-slot cleanly
  b.addBoxW(0.0565, 0.1005, -0.0082, 0.0082, -0.0076, -0.0054);

  // Rear bridge under slide (x = -0.074 .. -0.056) closing rear tang
  b.addChamferBoxW(-0.0740, -0.0560, -0.0120, 0.0120, -0.0052, 0.0048, 0.0012);
  // Frame center locking-block bridge ahead of trigger slot (x = +0.018 .. +0.033)
  b.addBoxW(0.018, 0.033, -0.0090, 0.0090, -0.0058, 0.0020);
  // Extended ergonomic beavertail spur tucking down into grip web
  b.addExtrudeYW([
    [-0.0752,  0.0016],
    [-0.0560,  0.0020],
    [-0.0560, -0.0155],
    [-0.0650, -0.0145],
    [-0.0700, -0.0075],
    [-0.0752, -0.0028],
  ], -0.0116, 0.0116, 0.0022);

  // 2. Iconic Squared Glock Trigger Guard (with undercut & serrated hook front face!)
  b.addExtrudeYW([
    [-0.0190, -0.0060],
    [-0.0120, -0.0060],
    [-0.0120, -0.0285],
    [-0.0080, -0.0315],
    [ 0.0345, -0.0315],
    [ 0.0372, -0.0275],
    [ 0.0372, -0.0055],
    [ 0.0432, -0.0055],
    [ 0.0432, -0.0298],
    [ 0.0375, -0.0365],
    [-0.0110, -0.0365],
    [-0.0195, -0.0308],
  ], -0.0068, 0.0068, 0.0012);

  // Front trigger-guard tactical hook serrations (4 crisp horizontal ribs on +X face)
  for (let i = 0; i < 4; i++) {
    const rz = -0.011 - i * 0.0052;
    b.addChamferBoxW(0.0426, 0.0442, -0.0056, 0.0056, rz - 0.0013, rz + 0.0013, 0.0005);
  }

  // 3. Hollow Angled Glock 22-Degree Polymer Grip + Magwell (z = -0.006 .. -0.083)
  // Built as 4 separate watertight walls (left, right, front strap w/ 3 finger grooves, backstrap w/ palm swell)
  // surrounding an open angled double-stack magwell cavity so Magazine_G19 seats & drops cleanly!
  const zStations = [-0.006, -0.016, -0.028, -0.040, -0.052, -0.064, -0.074, -0.083];
  const halfDepth = 0.0242; // 48.4 mm front-to-back outer depth
  const magHalfX = 0.0176;  // 35.2 mm interior magwell fore-aft clearance
  const magHalfY = 0.0118;  // 23.6 mm interior magwell width clearance
  const outerHalfY = 0.0149; // 29.8 mm total grip width

  // Front strap finger-groove profile offset (+X) & rear palm-swell offset (-X)
  const frontBump = [0.0000, 0.0005, 0.0022, -0.0008, 0.0020, -0.0008, 0.0018, 0.0010];
  const backSwell = [0.0000, 0.0038, 0.0016, -0.0018, -0.0034, -0.0028, -0.0010, 0.0000];

  // Left (+Y) & Right (-Y) hollow grip side shells
  const gripSidePoly = [];
  for (let i = 0; i < zStations.length; i++) {
    const z = zStations[i];
    const cx = gripCenterX(z);
    gripSidePoly.push([cx + halfDepth + frontBump[i] - 0.0018, z]);
  }
  for (let i = zStations.length - 1; i >= 0; i--) {
    const z = zStations[i];
    const cx = gripCenterX(z);
    gripSidePoly.push([cx - halfDepth + backSwell[i] + 0.0018, z]);
  }
  b.addExtrudeYW(gripSidePoly,  magHalfY, outerHalfY, 0.0014);
  b.addExtrudeYW(gripSidePoly, -outerHalfY, -magHalfY, 0.0014);

  // Front strap with sculpted Glock Gen4 finger grooves!
  const frontStrapPoly = [];
  for (let i = 0; i < zStations.length; i++) {
    const z = zStations[i];
    const cx = gripCenterX(z);
    frontStrapPoly.push([cx + halfDepth + frontBump[i], z]);
  }
  for (let i = zStations.length - 1; i >= 0; i--) {
    const z = zStations[i];
    const cx = gripCenterX(z);
    frontStrapPoly.push([cx + magHalfX, z]);
  }
  b.addExtrudeYW(frontStrapPoly, -(outerHalfY - 0.0012), (outerHalfY - 0.0012), 0.0004);

  // Backstrap with ergonomic Glock palm swell & high-tang web!
  const backStrapPoly = [];
  for (let i = 0; i < zStations.length; i++) {
    const z = zStations[i];
    const cx = gripCenterX(z);
    backStrapPoly.push([cx - magHalfX, z]);
  }
  for (let i = zStations.length - 1; i >= 0; i--) {
    const z = zStations[i];
    const cx = gripCenterX(z);
    backStrapPoly.push([cx - halfDepth + backSwell[i], z]);
  }
  b.addExtrudeYW(backStrapPoly, -(outerHalfY - 0.0012), (outerHalfY - 0.0012), 0.0004);

  // Subtle flush-beveled tactical grip stipple panel frames & thumb index ledges on both sides
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? outerHalfY - 0.0003 : -(outerHalfY + 0.00045);
    const y1 = side > 0 ? outerHalfY + 0.00045 : -(outerHalfY - 0.0003);
    // Textured side panel border (subtle 0.45 mm Glock RTF relief)
    b.addExtrudeYW([
      [gripCenterX(-0.025) + 0.0135, -0.025],
      [gripCenterX(-0.025) - 0.0145, -0.025],
      [gripCenterX(-0.072) - 0.0155, -0.072],
      [gripCenterX(-0.072) + 0.0130, -0.072],
    ], y0, y1, 0.0003);
    // Upper forward index finger memory rest ridge
    const yr0 = side > 0 ? 0.0128 : -0.0139;
    const yr1 = side > 0 ? 0.0139 : -0.0128;
    b.addChamferBoxW(0.032, 0.058, yr0, yr1, -0.0040, 0.0022, 0.0005);
  }

  // Flared bottom polymer magwell rim (4 crisp chamfered trim bars framing open magwell)
  const cxBot = gripCenterX(-0.083);
  b.addChamferBoxW(cxBot - 0.026, cxBot + 0.026,  magHalfY + 0.0002, outerHalfY + 0.0018, -0.0838, -0.0792, 0.0010);
  b.addChamferBoxW(cxBot - 0.026, cxBot + 0.026, -(outerHalfY + 0.0018), -(magHalfY + 0.0002), -0.0838, -0.0792, 0.0010);
  b.addChamferBoxW(cxBot + magHalfX + 0.0002, cxBot + 0.0265, -0.0152, 0.0152, -0.0836, -0.0794, 0.0010);
  b.addChamferBoxW(cxBot - 0.0265, cxBot - magHalfX - 0.0002, -0.0152, 0.0152, -0.0836, -0.0794, 0.0010);

  // 4. Steel Frame Controls & Pins (Material 1 = Steel Dark, Material 2 = Stainless Guide Rails)
  b.setMat(1);
  // Reversible rectangular Glock Gen4/Gen5 Mag Release Button (Left +Y side behind trigger guard)
  b.addChamferBoxW(-0.022, -0.0135, 0.0138, 0.0172, -0.0245, -0.0168, 0.0009);
  // Bilateral Slide Lock Takedown Tabs (x = +0.035 .. +0.041)
  b.addChamferBoxW(0.0355, 0.0405, -0.0150, 0.0150, -0.0010, 0.0042, 0.0006);
  // Cross-Frame Pins: Trigger Pin, Locking Block Pin, Rear Trigger Housing Pin
  b.addCylinderW([0.006, -0.0138, -0.0025], [0.006, 0.0138, -0.0025], 0.0019, 0.0019, 14);
  b.addCylinderW([0.010, -0.0138,  0.0024], [0.010, 0.0138,  0.0024], 0.0016, 0.0016, 14);
  b.addCylinderW([-0.052, -0.0138, -0.0008], [-0.052, 0.0138, -0.0008], 0.0017, 0.0017, 14);

  // Embedded Stainless Steel Frame Slide Rails (visible through translucent Slide!)
  b.setMat(2);
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? 0.0076 : -0.0104;
    const y1 = side > 0 ? 0.0104 : -0.0076;
    b.addBoxW( 0.020,  0.038, y0, y1, 0.0056, 0.0086); // Front steel frame rail
    b.addBoxW(-0.056, -0.038, y0, y1, 0.0056, 0.0086); // Rear steel frame rail
  }

  return b;
}

function buildSlide() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0); // Translucent CAD Glass

  const x0 = SLIDE_REAR_X;  // -0.068
  const x1 = SLIDE_FRONT_X; // +0.106
  const xPort0 = -0.004;
  const xPort1 =  0.032;
  const hw = 0.0128;        // 25.6 mm slide width
  const wall = 0.0028;      // 2.8 mm wall thickness
  const zBot = SLIDE_BOT_Z; // 0.0062
  const zTop = SLIDE_TOP_Z; // 0.0358
  const bev = 0.0029;       // Classic 45-deg Glock top slide bevel
  const eps = 0.0002;

  // Full closed U-arch cross-section in YZ (used behind and ahead of ejection port!)
  const archSection = (topZ) => [
    [-hw,           zBot],
    [-hw + wall,    zBot],
    [-hw + wall,    topZ - bev - 0.0010],
    [-hw + bev + 0.0008, topZ - wall],
    [ hw - bev - 0.0008, topZ - wall],
    [ hw - wall,    topZ - bev - 0.0010],
    [ hw - wall,    zBot],
    [ hw,           zBot],
    [ hw,           topZ - bev],
    [ hw - bev,     topZ],
    [-hw + bev,     topZ],
    [-hw,           topZ - bev],
  ];

  // 1. Rear Slide Body behind MOS cut (x = -0.068 .. -0.054)
  b.addExtrudeXW(archSection(zTop), x0, -0.054);

  // 2. Milled MOS Optic Cut Section (x = -0.054 .. -0.012, top slightly lowered by 1.6 mm for Optic_RMR)
  b.addExtrudeXW(archSection(zTop - 0.0014), -0.054 + eps, -0.012 - eps);

  // 3. Bridge between MOS cut and ejection port (x = -0.012 .. -0.004)
  b.addExtrudeXW(archSection(zTop), -0.012, xPort0);

  // 4. Ejection Port Cutaway Section (x = -0.004 .. +0.032):
  // Left (+Y) wall + partial top bridge stays solid; right (-Y) & top-right OPEN for brass ejection!
  b.addExtrudeXW([
    [ hw - wall,     zBot],
    [ hw,            zBot],
    [ hw,            zTop - bev],
    [ hw - bev,      zTop],
    [ 0.0042,        zTop],
    [ 0.0042,        zTop - wall],
    [ hw - bev - 0.0006, zTop - wall],
    [ hw - wall,     zTop - bev - 0.0008],
  ], xPort0 + eps, xPort1 - eps);
  // Lower right (-Y) slide rail skirt beneath the open ejection port
  b.addBoxW(xPort0 + eps, xPort1 - eps, -hw, -(hw - wall), zBot, 0.0172);

  // 5. Front Slide Body ahead of ejection port (x = +0.032 .. +0.1005)
  b.addExtrudeXW(archSection(zTop), xPort1, 0.1005);

  // 6. Front Slide Muzzle Nose Face (x = +0.1005 .. +0.1060) with TRUE pierced barrel bore + recoil-spring cap!
  // Upper barrel bushing bulkhead using addRingExtrudeXW (16 outer points -> 16 inner bore circle points)
  const zSplit = 0.0138;
  const barrelR = 0.0074; // Clearance around 13.6 mm tilting barrel
  const bz = BARREL_AXIS_Z;
  const noseOuter = [
    [ hw,       bz],
    [ hw,       zTop - bev - 0.001],
    [ hw - bev, zTop - 0.0008],
    [ hw * 0.4, zTop - 0.0008],
    [ 0.0,      zTop - 0.0008],
    [-hw * 0.4, zTop - 0.0008],
    [-hw + bev, zTop - 0.0008],
    [-hw,       zTop - bev - 0.001],
    [-hw,       bz],
    [-hw,       zSplit + 0.001],
    [-hw * 0.7, zSplit],
    [-hw * 0.35, zSplit],
    [ 0.0,      zSplit],
    [ hw * 0.35, zSplit],
    [ hw * 0.7, zSplit],
    [ hw,       zSplit + 0.001],
  ];
  const noseInner = noseOuter.map(([py, pz]) => {
    const a = Math.atan2(pz - bz, py);
    return [barrelR * Math.cos(a), bz + barrelR * Math.sin(a)];
  });
  b.addRingExtrudeXW(noseOuter, noseInner, 0.1006, x1);

  // Lower front recoil-spring nose collar (z = 0.0062 .. 0.0138) with pierced spring-rod guide hole!
  const rz = 0.0095;
  const rSpr = 0.0044;
  const lowOuter = [
    [ hw - 0.0014, rz],
    [ hw - 0.0014, zSplit - 0.0002],
    [ 0.006,       zSplit - 0.0002],
    [ 0.0,         zSplit - 0.0002],
    [-0.006,       zSplit - 0.0002],
    [-(hw - 0.0014), zSplit - 0.0002],
    [-(hw - 0.0014), rz],
    [-(hw - 0.0022), zBot + 0.0002],
    [-0.005,       zBot + 0.0002],
    [ 0.0,         zBot + 0.0002],
    [ 0.005,       zBot + 0.0002],
    [ hw - 0.0022, zBot + 0.0002],
  ];
  const lowInner = lowOuter.map(([py, pz]) => {
    const a = Math.atan2(pz - rz, py);
    return [rSpr * Math.cos(a), rz + rSpr * Math.sin(a)];
  });
  b.addRingExtrudeXW(lowOuter, lowInner, 0.1006, x1 - 0.0006);

  // 7. Rear Slide Backplate Cover (closes striker channel at x = -0.068 .. -0.065)
  b.addChamferBoxW(x0 - 0.0004, x0 + 0.0028, -(hw - wall + 0.0006), (hw - wall + 0.0006), zBot + 0.0015, zTop - 0.0026, 0.0008);

  // 8. Iconic Glock Rear Slide Serrations (7 vertical ribs per side) & Gen5 Front Serrations (5 per side)
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? hw - 0.0001 : -(hw + 0.0010);
    const y1 = side > 0 ? hw + 0.0010 : -(hw - 0.0001);
    // 7 Rear Serrations
    for (let i = 0; i < 7; i++) {
      const sx = -0.062 + i * 0.0042;
      b.addChamferBoxW(sx, sx + 0.0021, y0, y1, zBot + 0.0032, zTop - bev - 0.0014, 0.0004);
    }
    // 5 Front Gen5 Serrations
    for (let i = 0; i < 5; i++) {
      const sx = 0.072 + i * 0.0042;
      b.addChamferBoxW(sx, sx + 0.0021, y0, y1, zBot + 0.0032, zTop - bev - 0.0014, 0.0004);
    }
  }

  // 9. Right-Side (-Y) External Extractor Bar behind ejection port
  b.addChamferBoxW(-0.024, -0.0038, -(hw + 0.0009), -(hw - 0.0004), 0.0195, 0.0246, 0.0005);

  return b;
}

function buildFrontSight() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0); // Dark steel body
  // Glock polymer/steel front blade seated at front of slide (x = +0.092 .. +0.100)
  b.addChamferBoxW(0.0918, 0.1004, -0.0020, 0.0020, SLIDE_TOP_Z - 0.0004, SLIDE_TOP_Z + 0.0056, 0.0005);
  // Glowing phosphor tritium aiming dot on rear (-X) face
  b.setMat(1);
  b.addCylinderW([0.0912, 0, SLIDE_TOP_Z + 0.0034], [0.0922, 0, SLIDE_TOP_Z + 0.0034], 0.0012, 0.0012, 12);
  return b;
}

function buildRearSight() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);
  const x0 = -0.0648, x1 = -0.0568;
  // Dovetailed combat rear sight base
  b.addChamferBoxW(x0, x1, -0.0092, 0.0092, SLIDE_TOP_Z - 0.0004, SLIDE_TOP_Z + 0.0018, 0.0005);
  // Twin left/right U-notch sight blades (4.4 mm central aiming channel!)
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? 0.0022 : -0.0086;
    const y1 = side > 0 ? 0.0086 : -0.0022;
    b.addExtrudeYW([
      [x0 + 0.0002, SLIDE_TOP_Z + 0.0014],
      [x1 - 0.0002, SLIDE_TOP_Z + 0.0014],
      [x1 - 0.0014, SLIDE_TOP_Z + 0.0062],
      [x0 + 0.0006, SLIDE_TOP_Z + 0.0062],
    ], y0, y1, 0.0005);
  }
  // Iconic Glock phosphor U-notch outline accent on rear (-X) face
  b.setMat(1);
  b.addBoxW(x0 - 0.0004, x0 + 0.0005, -0.0034, -0.0023, SLIDE_TOP_Z + 0.0018, SLIDE_TOP_Z + 0.0054);
  b.addBoxW(x0 - 0.0004, x0 + 0.0005,  0.0023,  0.0034, SLIDE_TOP_Z + 0.0018, SLIDE_TOP_Z + 0.0054);
  b.addBoxW(x0 - 0.0004, x0 + 0.0005, -0.0034,  0.0034, SLIDE_TOP_Z + 0.0012, SLIDE_TOP_Z + 0.0022);
  return b;
}

function buildOpticRMR() {
  const b = new MeshBuilder([0, 0, 0]);
  const zBase = SLIDE_TOP_Z - 0.0015; // Seated cleanly into milled MOS cut!
  const x0 = -0.0535, x1 = -0.0125;   // 41 mm Trijicon RMR Type 2 length
  const hw = 0.0138;                  // 27.6 mm RMR width

  // 1. MOS Mounting Plate + Low-Profile RMR Aluminum Deck Base
  b.setMat(1);
  b.addChamferBoxW(x0 - 0.0006, x1 + 0.0006, -0.0126, 0.0126, zBase - 0.0004, zBase + 0.0020, 0.0005);
  b.setMat(0);
  b.addChamferBoxW(x0, x1, -hw, hw, zBase + 0.0018, zBase + 0.0082, 0.0012);

  // Side +/- brightness buttons & top windage/elevation adjuster turrets
  b.setMat(1);
  b.addChamferBoxW(-0.044, -0.036, hw - 0.0002, hw + 0.0012, zBase + 0.0032, zBase + 0.0068, 0.0005);
  b.addChamferBoxW(-0.044, -0.036, -(hw + 0.0012), -(hw - 0.0002), zBase + 0.0032, zBase + 0.0068, 0.0005);
  // LED emitter emitter recess box on rear deck
  b.addChamferBoxW(-0.050, -0.042, -0.0042, 0.0042, zBase + 0.0078, zBase + 0.0102, 0.0006);
  // Adjustment screw caps
  b.addCylinderW([-0.035, 0, zBase + 0.0078], [-0.035, 0, zBase + 0.0096], 0.0024, 0.0024, 12);
  b.addCylinderW([-0.025, -(hw + 0.0009), zBase + 0.0052], [-0.025, -(hw - 0.001), zBase + 0.0052], 0.0020, 0.0020, 12);

  // 2. Iconic Trijicon RMR Patented "Owl-Ear" Concave-Top Protective Hood!
  // Positioned over forward half of RMR (x = -0.030 .. -0.013)
  b.setMat(0);
  const hx0 = -0.0295, hx1 = -0.0132;
  const hBot = zBase + 0.0078;
  const hPeak = zBase + 0.0235;
  const hDip = zBase + 0.0214; // Iconic subtle center dip between outer owl-ears!
  const tWall = 0.0025;

  const hoodOuter = [
    [ hw,          hBot],
    [ hw,          hPeak - 0.0018],
    [ hw - 0.0022, hPeak],
    [ hw - 0.0052, hPeak - 0.0004],
    [ 0.0,         hDip],
    [-(hw - 0.0052), hPeak - 0.0004],
    [-(hw - 0.0022), hPeak],
    [-hw,          hPeak - 0.0018],
    [-hw,          hBot],
    [-(hw - tWall), hBot],
    [-(hw - tWall), hPeak - tWall - 0.0012],
    [-(hw - 0.0046), hPeak - tWall],
    [ 0.0,         hDip - tWall],
    [ hw - 0.0046, hPeak - tWall],
    [ hw - tWall,  hPeak - tWall - 0.0012],
    [ hw - tWall,  hBot],
  ];
  b.addExtrudeXW(hoodOuter, hx0, hx1);

  // Sloped rear reinforcement struts sweeping down from hood pillars to base deck
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? hw - tWall : -hw;
    const y1 = side > 0 ? hw : -(hw - tWall);
    b.addExtrudeYW([
      [-0.044, hBot],
      [hx0 + 0.0005, hBot],
      [hx0 + 0.0005, hBot + 0.0075],
      [-0.040, hBot + 0.0025],
    ], y0, y1, 0.0004);
  }

  // 3. Translucent Reflex Optic Glass Pane (`CAD_Optic_Lens`)!
  b.setMat(2);
  b.addBoxW(-0.0225, -0.0205, -(hw - tWall - 0.0004), (hw - tWall - 0.0004), hBot + 0.0004, hDip - tWall - 0.0004);

  return b;
}

function buildTiltingBarrel() {
  // Pivot placed at [0.046, 0, BARREL_AXIS_Z]:
  // Under +5 deg glTF Z-rotation (muzzle UP, breech DOWN), muzzle lifts cleanly +5.0 mm
  // while rear chamber hood drops -4.2 mm into the frame — exact Browning short-recoil tilt!
  const pivot = [0.046, 0, BARREL_AXIS_Z];
  const b = new MeshBuilder(pivot);
  b.setMat(0); // Highlighted Amber Internal

  const cz = BARREL_AXIS_Z;

  // 1. Squared Glock Chamber Hood Block (visible directly through open ejection port!)
  // x = -0.003 .. +0.031, chamfered upper corners matching slide port
  b.addExtrudeXW([
    [-0.0086, cz - 0.0052],
    [ 0.0086, cz - 0.0052],
    [ 0.0086, cz + 0.0114],
    [ 0.0062, cz + 0.0140],
    [-0.0062, cz + 0.0140],
    [-0.0086, cz + 0.0114],
  ], -0.0032, 0.0312);

  // Lower Browning Tilting Locking-Lug Cam Foot beneath chamber (x = +0.002 .. +0.025)
  b.addExtrudeYW([
    [0.001, cz - 0.0048],
    [0.025, cz - 0.0048],
    [0.025, cz - 0.0118],
    [0.016, cz - 0.0124],
    [0.004, cz - 0.0092],
  ], -0.0056, 0.0056, 0.0008);

  // Feed ramp lip at rear lower breech (-0.007 .. -0.002)
  b.addExtrudeYW([
    [-0.0068, cz - 0.0078],
    [-0.0022, cz - 0.0045],
    [-0.0022, cz - 0.0092],
    [-0.0062, cz - 0.0102],
  ], -0.0046, 0.0046, 0.0005);

  // 2. Precision 4.02" 9x19mm Cylindrical Barrel Tube (x = +0.030 .. +0.1055, OD 13.6 mm, Bore 9.0 mm)
  b.addRevolveXW([
    [0.0300, 0.0068],
    [0.1055, 0.0068],
    [0.1055, 0.0045], // Exact 9.0 mm bore diameter
    [0.0300, 0.0045],
  ], 32, 0, cz, true);

  return b;
}

function buildBarrelAssembly() {
  // Forward threaded barrel extension parented directly under TiltingBarrel (local origin [0,0,0] = world [0.046, 0, BARREL_AXIS_Z]).
  // Tilts seamlessly UP +5 deg WITH TiltingBarrel on recoil AND scales along local +X for 3.4" G26 .. 5.3" G34!
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Local X = 0 corresponds to world X = 0.046; world slide nose = +0.106 (local +0.060); MuzzleAnchor = +0.112 (local +0.066)
  b.addRevolveXW([
    [0.0000, 0.0056], // Coaxial inner telescoping sleeve recessed inside TiltingBarrel (zero Z-fighting)
    [0.0588, 0.0056],
    [0.0595, 0.0069], // Threaded muzzle shoulder flush at slide nose (+0.1055)
    [0.0606, 0.0069],
    [0.0608, 0.0064], // Crisp 1/2x28 thread grooves
    [0.0618, 0.0067],
    [0.0628, 0.0064],
    [0.0638, 0.0067],
    [0.0648, 0.0064],
    [0.0660, 0.0066], // MuzzleAnchor local X = +0.066 (world +0.112)
    [0.0660, 0.0045], // Exact 9.0 mm recessed target crown
    [0.0000, 0.0045],
  ], 32, 0, 0, true);

  return b;
}

function buildRecoilSpring() {
  // Dual captive Glock recoil spring assembly under barrel (z = 0.0095).
  // Origin strictly at REAR seat [0.024, 0, 0.0095] so scale.x compresses cleanly rearward!
  const xRear = 0.024;
  const xFront = 0.1005;
  const rz = 0.0095;
  const b = new MeshBuilder([xRear, 0, rz]);
  b.setMat(0);

  // Rear circular locking-block seat flange
  b.addRevolveXW([
    [xRear,          0.0044],
    [xRear + 0.0026, 0.0044],
    [xRear + 0.0026, 0.0018],
    [xRear,          0.0018],
  ], 20, 0, rz, true);

  // Central captive telescoping steel guide rod
  b.addCylinderW([xRear + 0.001, 0, rz], [xFront, 0, rz], 0.0019, 0.0017, 16);

  // Front stepped spring retainer nose cap
  b.addRevolveXW([
    [xFront - 0.0032, 0.0040],
    [xFront + 0.0010, 0.0036],
    [xFront + 0.0010, 0.0017],
    [xFront - 0.0032, 0.0017],
  ], 20, 0, rz, true);

  // Outer Helical Flat-Wire Recoil Spring (15 crisp turns)
  const pts = [];
  const turns = 15;
  const steps = turns * 10;
  const len = (xFront - 0.0035) - (xRear + 0.0030);
  const rCoil = 0.0035;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const ang = t * turns * Math.PI * 2;
    pts.push([
      xRear + 0.0030 + t * len,
      Math.cos(ang) * rCoil,
      rz + Math.sin(ang) * rCoil,
    ]);
  }
  b.addTubeW(pts, 0.00075, 8);

  return b;
}

function buildStrikerAssembly() {
  // Iconic Glock Safe-Action internal striker + firing pin spring + cruciform trigger bar!
  const b = new MeshBuilder([-0.036, 0, BARREL_AXIS_Z]);
  b.setMat(0);
  const cz = BARREL_AXIS_Z;

  // 1. Horizontal Striker / Firing Pin Shaft + Downward Sear Engagement Lug
  b.addCylinderW([-0.062, 0, cz], [-0.005, 0, cz], 0.0022, 0.0016, 16);
  // Striker front tip + safety plunger block
  b.addChamferBoxW(-0.022, -0.006, -0.0028, 0.0028, cz - 0.0036, cz + 0.0036, 0.0006);
  // Downward Striker Sear Lug (engages cruciform trigger bar!)
  b.addChamferBoxW(-0.046, -0.037, -0.0024, 0.0024, cz - 0.0110, cz - 0.0012, 0.0005);

  // 2. Helical Striker Spring (9 tight coils around rear striker rod)
  const pts = [];
  const turns = 9;
  const steps = turns * 8;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const ang = t * turns * Math.PI * 2;
    pts.push([
      -0.058 + t * 0.034,
      Math.cos(ang) * 0.0032,
      cz + Math.sin(ang) * 0.0032,
    ]);
  }
  b.addTubeW(pts, 0.00055, 7);

  // 3. Cruciform Trigger Bar + Rear Trigger Housing Connector running from trigger to striker lug
  b.addChamferBoxW(-0.052, 0.005, -0.0068, -0.0046, -0.0025, 0.0030, 0.0004);
  // Rear cruciform sear plate right beneath striker lug
  b.addChamferBoxW(-0.056, -0.038, -0.0068, 0.0062, 0.0058, 0.0084, 0.0005);
  // Vertical transfer arm joining trigger bar up to cruciform sear plate
  b.addChamferBoxW(-0.052, -0.045, -0.0068, -0.0044, 0.0020, 0.0080, 0.0004);

  return b;
}

function buildTrigger() {
  // Pivot strictly at upper trigger pin [0.006, 0, -0.0025] so -0.28 rad glTF Z rotation pulls rearward!
  const px = 0.006, pz = -0.0025;
  const b = new MeshBuilder([px, 0, pz]);
  b.setMat(0);

  // Curved Glock Polymer Trigger Shoe hanging cleanly inside open trigger guard
  b.addExtrudeYW([
    [px - 0.0030, pz + 0.0032],
    [px + 0.0035, pz + 0.0032],
    [px + 0.0072, pz - 0.0055],
    [px + 0.0038, pz - 0.0140],
    [px + 0.0075, pz - 0.0238],
    [px + 0.0026, pz - 0.0262],
    [px - 0.0030, pz - 0.0170],
    [px - 0.0018, pz - 0.0075],
  ], -0.0036, 0.0036, 0.0008);

  // Iconic Central Safe-Action Trigger Safety Dingus (blade) protruding from trigger face!
  b.setMat(1);
  b.addExtrudeYW([
    [px + 0.0045, pz - 0.0075],
    [px + 0.0086, pz - 0.0112],
    [px + 0.0094, pz - 0.0205],
    [px + 0.0058, pz - 0.0228],
    [px + 0.0028, pz - 0.0140],
  ], -0.0012, 0.0012, 0.0003);

  return b;
}

function buildSlideStop() {
  // Left-side (+Y) Glock Slide Stop / Slide Release Lever pivoting near trigger pin
  const origin = [0.006, 0.0132, 0.0028];
  const b = new MeshBuilder(origin);
  b.setMat(0);

  // Forward pivot arm extending rearward along left frame wall
  b.addChamferBoxW(-0.0155, 0.0082, 0.0126, 0.0146, 0.0012, 0.0056, 0.0005);
  // Upward lock tooth engaging slide lock-open notch
  b.addChamferBoxW(-0.0125, -0.0038, 0.0122, 0.0148, 0.0050, 0.0086, 0.0005);
  // Textured Extended Thumb Release Shelf protruding slightly outward on +Y
  b.addChamferBoxW(-0.0185, -0.0045, 0.0142, 0.0172, 0.0022, 0.0062, 0.0006);

  return b;
}

function buildFireSelector() {
  // Subtle Glock Safe-Action trigger-bar / safety detent marker on left upper rear frame
  const origin = [-0.044, 0.0136, 0.0010];
  const b = new MeshBuilder(origin);
  b.setMat(0);

  b.addCylinderW([-0.044, 0.0124, 0.0010], [-0.044, 0.0152, 0.0010], 0.0026, 0.0024, 14);
  b.addChamferBoxW(-0.044, -0.0365, 0.0134, 0.0154, -0.0004, 0.0024, 0.0004);
  return b;
}

function buildMagazineG19() {
  // 15-round double-stack Glock 19 magazine angled along exact 22-degree grip angle!
  const origin = [gripCenterX(-0.044), 0, -0.044];
  const b = new MeshBuilder(origin);
  b.setMat(0);

  const halfX = 0.0162; // 32.4 mm fore-aft body
  const halfY = 0.0108; // 21.6 mm double-stack width
  const c = 0.0024;

  const makeRing = (z, sx = 1.0, sy = 1.0) => {
    const cx = gripCenterX(z);
    const hx = halfX * sx;
    const hy = halfY * sy;
    return [
      [cx + hx,      hy - c, z],
      [cx + hx,     -(hy - c), z],
      [cx + hx - c, -hy, z],
      [cx - hx + c, -hy, z],
      [cx - hx,     -(hy - c), z],
      [cx - hx,      hy - c, z],
      [cx - hx + c,  hy, z],
      [cx + hx - c,  hy, z],
    ];
  };

  // Main polymer-overmolded magazine body (from feed lips at z = +0.007 down to base at z = -0.0825)
  b.addLoftedRingsW([
    makeRing( 0.0070, 0.86, 0.80), // Tapered steel feed lips at top
    makeRing( 0.0010, 0.96, 0.95),
    makeRing(-0.0060, 1.00, 1.00),
    makeRing(-0.0825, 1.00, 1.00),
  ], true, true);

  // Iconic Glock Flared Polymer Magazine Baseplate protruding cleanly beneath magwell (z = -0.0825 .. -0.0890)
  b.setMat(1);
  const cxBase = gripCenterX(-0.0855);
  b.addExtrudeYW([
    [cxBase - 0.0192, -0.0822],
    [cxBase + 0.0218, -0.0822], // Forward finger-rest toe lip
    [cxBase + 0.0202, -0.0888],
    [cxBase - 0.0185, -0.0888],
  ], -0.0132, 0.0132, 0.0014);

  // Rear stainless witness-hole spine strip
  b.setMat(2);
  const cxTop = gripCenterX(-0.018);
  const cxBot = gripCenterX(-0.072);
  b.addExtrudeYW([
    [cxTop - halfX - 0.0005, -0.018],
    [cxTop - halfX + 0.0012, -0.018],
    [cxBot - halfX + 0.0012, -0.072],
    [cxBot - halfX - 0.0005, -0.072],
  ], -0.0036, 0.0036, 0.0003);

  return b;
}

function buildChamberRound9mm() {
  // Accurate 9x19mm Parabellum cartridge (29.69 mm OAL: 19.15 mm brass case + 10.54 mm copper RN FMJ)
  const cz = BARREL_AXIS_Z;
  const xBase = -0.0015;
  const b = new MeshBuilder([xBase + 0.0148, 0, cz]);

  // Brass case (19.15 mm)
  b.setMat(0);
  b.addRevolveXW([
    [xBase + 0.0000, 0.00485],
    [xBase + 0.0012, 0.00498], // 9.96 mm rim
    [xBase + 0.0014, 0.00430], // Extractor groove
    [xBase + 0.0030, 0.00430],
    [xBase + 0.0038, 0.00496], // 9.93 mm base
    [xBase + 0.01915, 0.00482], // 9.65 mm tapered mouth
  ], 24, 0, cz, false);

  // Round-nose 9mm 124gr FMJ copper bullet (10.54 mm exposed, 9.02 mm dia)
  b.setMat(1);
  b.addRevolveXW([
    [xBase + 0.0190, 0.00451],
    [xBase + 0.0228, 0.00446],
    [xBase + 0.0258, 0.00390],
    [xBase + 0.0280, 0.00270],
    [xBase + 0.0293, 0.00120],
    [xBase + 0.0297, 0.00000],
  ], 24, 0, cz, false);

  return b;
}

function buildMuzzleA2() {
  // Flush knurled 1/2x28 thread protector / bare Glock crown (10 mm long, OD 14.8 mm, ID 9.2 mm)
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  b.addRevolveXW([
    [-0.0050, 0.0073],
    [ 0.0092, 0.0073],
    [ 0.0100, 0.0065],
    [ 0.0100, 0.0046],
    [-0.0050, 0.0046],
  ], 28, 0, 0, true);

  // Subtle radial knurling ribs around thread protector
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    b.addTubeSectorXW(-0.0038, 0.0080, 0.0071, 0.0078, a - 0.11, a + 0.11, 2, 0, 0);
  }
  return b;
}

function buildMuzzleBrake() {
  // Sleek Micro Pistol Compensator (Radian Ramjet / KKM style, 28 mm long, slide-matched chamfered profile!)
  // Features 1 wide top anti-climb recoil port + twin aggressive lateral blast chambers!
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const hw = 0.0124; // Matches Glock slide width cleanly!
  const hTop = 0.0142;
  const hBot = -0.0108;
  const bev = 0.0028;
  const boreR = 0.0050; // 10 mm generous 9mm comp bore

  // Seamless chamfered bulkhead with true circular pierced 10 mm bore
  const addBulkhead = (x0, x1) => {
    const outer = [
      [ hw,       0.0],
      [ hw,       hTop - bev],
      [ hw - bev, hTop],
      [ hw * 0.4, hTop],
      [ 0.0,      hTop],
      [-hw * 0.4, hTop],
      [-hw + bev, hTop],
      [-hw,       hTop - bev],
      [-hw,       0.0],
      [-hw,       hBot + bev],
      [-hw + bev, hBot],
      [-hw * 0.4, hBot],
      [ 0.0,      hBot],
      [ hw * 0.4, hBot],
      [ hw - bev, hBot],
      [ hw,       hBot + bev],
    ];
    const inner = outer.map(([py, pz]) => {
      const a = Math.atan2(pz, py);
      return [boreR * Math.cos(a), boreR * Math.sin(a)];
    });
    b.addRingExtrudeXW(outer, inner, x0, x1);
  };

  // Rear mounting collar + front sloped baffle crown
  addBulkhead(-0.0045, 0.0055);
  addBulkhead(0.0200, 0.0280);

  // Solid lower bridge floor beneath the open gas expansion chamber
  b.addExtrudeXW([
    [-hw + 0.0002, hBot + bev],
    [-hw + bev,    hBot + 0.0002],
    [ hw - bev,    hBot + 0.0002],
    [ hw - 0.0002, hBot + bev],
    [ hw - 0.0002, -0.0056],
    [-hw + 0.0002, -0.0056],
  ], 0.0045, 0.0210);

  // Upper twin side rails flanking the wide open top anti-climb gas port & side ports
  for (const s of [-1, 1]) {
    const y0 = s > 0 ? 0.0076 : -hw + 0.0002;
    const y1 = s > 0 ? hw - 0.0002 : -0.0076;
    b.addBoxW(0.0048, 0.0208, y0, y1, 0.0078, hTop - 0.0020);
  }

  return b;
}

function buildSuppressorShell() {
  // Cylindrical 9mm Pistol Suppressor Can (160 mm long, OD 34 mm, translucent CAD shell)
  // Includes rear Nielsen recoil-booster piston collar + front wrench-notch endcap
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  b.addRevolveXW([
    [-0.004, 0.0110],
    [-0.002, 0.0158], // Nielsen booster housing rear collar
    [ 0.020, 0.0158],
    [ 0.023, 0.0170], // Main 34 mm OD 9mm suppressor tube
    [ 0.088, 0.0170],
    [ 0.090, 0.0175], // Modular mid-seam collar ring
    [ 0.093, 0.0175],
    [ 0.095, 0.0170],
    [ 0.155, 0.0170],
    [ 0.159, 0.0150], // Chamfered front endcap
    [ 0.159, 0.0052], // 10.4 mm 9mm exit aperture
    [ 0.153, 0.0052],
    [ 0.153, 0.0154], // Hollow inner wall cavity exposing 7 baffles
    [ 0.022, 0.0154],
    [ 0.022, 0.0095],
    [-0.004, 0.0095],
  ], 32, 0, 0, true);

  // Scalloped grip flutes on rear Nielsen booster collar
  for (let i = 0; i < 10; i++) {
    const a = (i / 10) * Math.PI * 2;
    b.addTubeSectorXW(-0.001, 0.018, 0.0155, 0.0168, a - 0.12, a + 0.12, 2, 0, 0);
  }

  // Front endcap tool wrench notches
  for (let i = 0; i < 4; i++) {
    const a = i * (Math.PI / 2) + Math.PI / 4;
    b.addTubeSectorXW(0.157, 0.1615, 0.0112, 0.0146, a - 0.28, a + 0.28, 3, 0, 0);
  }

  return b;
}

function buildSuppressorBaffles() {
  // 7 Distinct Glowing Amber Conical 9mm K-Baffles inside translucent can!
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const count = 7;
  const xFirst = 0.026;
  const pitch = 0.0180;
  const coneLen = 0.0115;
  const wall = 0.0016;
  const rOut = 0.0150;
  const rIn = 0.0051; // 10.2 mm 9mm bore clearance
  const rMid = 0.0132;

  for (let i = 0; i < count; i++) {
    const xTip = xFirst + i * pitch;
    const xBase = xTip + coneLen;
    b.addRevolveXW([
      [xTip, rIn],
      [xTip, rIn + wall * 1.1],
      [xBase - 0.0020, rOut],
      [xBase + 0.0030, rOut],
      [xBase + 0.0030, rMid],
      [xBase, rMid],
      [xTip + wall * 1.2, rIn],
    ], 28, 0, 0, true);

    if (i < count - 1) {
      for (const ang of [Math.PI * 0.5, -Math.PI * 0.5]) {
        b.addTubeSectorXW(xBase + 0.0026, xTip + pitch + 0.0010, rMid + 0.0004, rOut - 0.0004, ang - 0.12, ang + 0.12, 2, 0, 0);
      }
    }
  }

  return b;
}

function buildBrassCasing9mm() {
  // Accurate 9x19mm straight-walled Parabellum brass casing strictly centered at (0, 0, 0)!
  // Overall length 19.15 mm (x = -0.009575 .. +0.009575), Ø9.96 mm rim, Ø9.65 mm hollow mouth
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const x0 = -0.009575;
  b.addRevolveXW([
    [x0 + 0.0000,  0.00225],
    [x0 + 0.0000,  0.00482],
    [x0 + 0.0003,  0.00498], // 9.96 mm head rim
    [x0 + 0.0012,  0.00498],
    [x0 + 0.0014,  0.00430], // Extractor groove
    [x0 + 0.0030,  0.00430],
    [x0 + 0.0038,  0.00496], // 9.93 mm case web
    [x0 + 0.01915, 0.00482], // 9.65 mm straight-taper mouth outer
    [x0 + 0.01915, 0.00446], // 8.92 mm hollow mouth inner
    [x0 + 0.0052,  0.00415], // Thick brass web base interior
    [x0 + 0.0052,  0.00060], // Flash hole
    [x0 + 0.0012,  0.00060],
    [x0 + 0.0012,  0.00225],
  ], 28, 0, 0, true);

  // Recessed small-pistol copper primer cup
  b.setMat(1);
  b.addRevolveXW([
    [x0 + 0.0002, 0.00220],
    [x0 + 0.0011, 0.00220],
  ], 18, 0, 0, false);

  return b;
}

// ============================================================================
// Studio Lighting & Multi-Angle Verification Contact Sheets
// ============================================================================

function setupStudioLighting() {
  const world = C.scene.world || D.worlds.new('CADWorld');
  C.scene.world = world;
  world.use_nodes = true;
  const bg = world.node_tree.nodes.get('Background');
  if (bg) {
    bg.inputs.get('Color').default_value = [0.025, 0.035, 0.045, 1.0];
    bg.inputs.get('Strength').default_value = 0.85;
  }

  const addArea = (name, loc, target, energy, size, color) => {
    const ld = D.lights.new(name, 'AREA');
    ld.energy = energy;
    ld.size = size;
    ld.color = color;
    const lo = D.objects.new(name, ld);
    C.scene.collection.objects.link(lo);
    lo.location = loc;
    lo.rotation_euler = Vector(target).sub(Vector(loc)).to_track_quat('-Z', 'Y').to_euler();
    return lo;
  };

  addArea('KeyLight',  [ 0.12, -0.55, 0.35], [0.01, 0.0, -0.01], 18, 0.45, [0.92, 0.97, 1.0]);
  addArea('RimTop',    [-0.08,  0.22, 0.48], [0.01, 0.0, -0.01], 15, 0.50, [0.45, 1.0, 0.78]);
  addArea('FillLeft',  [ 0.05,  0.52, 0.18], [0.01, 0.0, -0.01], 12, 0.40, [0.85, 0.92, 1.0]);
  addArea('BackRim',   [ 0.42, -0.26, 0.14], [0.05, 0.0,  0.01], 10, 0.30, [1.0, 0.78, 0.48]);

  C.scene.render.engine = 'BLENDER_EEVEE';
  C.scene.eevee.taa_render_samples = 24;
  C.scene.view_settings.view_transform = 'AgX';
  C.scene.view_settings.look = 'AgX - High Contrast';
}

function setVisibility(names, visible) {
  for (const n of names) {
    const ob = D.objects.get(n);
    if (ob) {
      ob.hide_viewport = !visible;
      ob.hide_render = !visible;
    }
  }
}

// ============================================================================
// Main Build Pipeline
// ============================================================================

const opts = typeof params === 'object' && params ? params : {};
const doExport = opts.exportGlb !== false;
const glbPath = opts.glbPath || 'web/firearms/g19/model.glb';
const renderDir = opts.renderDir || null;

await ba.session.reset({ width: 1280, height: 720, fps: 24 });

const mats = createMaterials();

const lowerObj = await commitMesh('LowerFrame', buildLowerFrame(), [0, 0, 0], [mats.polymer, mats.steelDark, mats.stainless], { smooth: false });
const slideObj = await commitMesh('Slide', buildSlide(), [0, 0, 0], [mats.translucentShell], { smooth: false });

const attachToSlide = (obj) => {
  obj.parent = slideObj;
  obj.matrix_parent_inverse = Matrix.Identity(4);
  obj.location = [0, 0, 0];
  return obj;
};
const frontSightObj = attachToSlide(await commitMesh('FrontSight', buildFrontSight(), [0, 0, 0], [mats.steelDark, mats.phosphorAccent], { smooth: false }));
const rearSightObj = attachToSlide(await commitMesh('RearSight', buildRearSight(), [0, 0, 0], [mats.steelDark, mats.phosphorAccent], { smooth: false }));
const opticObj = attachToSlide(await commitMesh('Optic_RMR', buildOpticRMR(), [0, 0, 0], [mats.gunmetal, mats.steelDark, mats.opticGlass], { smooth: false }));

const tiltBarrelObj = await commitMesh('TiltingBarrel', buildTiltingBarrel(), [0.046, 0, BARREL_AXIS_Z], [mats.amberMech], { smooth: true, edgeSplitAngleDeg: 34 });
const attachToBarrel = (obj, loc = [0, 0, 0]) => {
  obj.parent = tiltBarrelObj;
  obj.matrix_parent_inverse = Matrix.Identity(4);
  obj.location = loc;
  return obj;
};
const barrelAssyObj = attachToBarrel(await commitMesh('Barrel_Assembly', buildBarrelAssembly(), [0, 0, 0], [mats.steelDark], { smooth: true, edgeSplitAngleDeg: 34 }), [0, 0, 0]);

const muzzleAnchor = createEmpty('MuzzleAnchor', [MUZZLE_ANCHOR_X - 0.046, 0, 0], tiltBarrelObj);
const attachToMuzzle = (obj, loc = [0, 0, 0]) => {
  obj.parent = muzzleAnchor;
  obj.matrix_parent_inverse = Matrix.Identity(4);
  obj.location = loc;
  return obj;
};

const muzzleA2 = attachToMuzzle(await commitMesh('Muzzle_A2', buildMuzzleA2(), [0, 0, 0], [mats.steelDark], { smooth: false }));
const muzzleBrake = attachToMuzzle(await commitMesh('Muzzle_Brake', buildMuzzleBrake(), [0, 0, 0], [mats.steelDark], { smooth: false }));
const suppShell = attachToMuzzle(await commitMesh('Muzzle_Suppressor_Shell', buildSuppressorShell(), [0, 0, 0], [mats.translucentShell], { smooth: true, edgeSplitAngleDeg: 32 }));
const suppBaffles = attachToMuzzle(await commitMesh('Muzzle_Suppressor_Baffles', buildSuppressorBaffles(), [0, 0, 0], [mats.amberMech], { smooth: true, edgeSplitAngleDeg: 32 }));
const muzzleTip = createEmpty('MuzzleTip', [THREAD_PROT_LEN, 0, 0], muzzleAnchor);

const recoilSprObj = await commitMesh('RecoilSpring', buildRecoilSpring(), [0.024, 0, 0.0095], [mats.amberMech], { smooth: true, edgeSplitAngleDeg: 45 });
const strikerObj = await commitMesh('StrikerAssembly', buildStrikerAssembly(), [-0.036, 0, BARREL_AXIS_Z], [mats.amberMech], { smooth: true, edgeSplitAngleDeg: 38 });
const trigObj = await commitMesh('Trigger', buildTrigger(), [0.006, 0, -0.0025], [mats.amberMech, mats.phosphorAccent], { smooth: false });
const slideStopObj = await commitMesh('SlideStop', buildSlideStop(), [0.006, 0.0132, 0.0028], [mats.amberMech], { smooth: false });
const selectorObj = await commitMesh('FireSelector', buildFireSelector(), [-0.044, 0.0136, 0.0010], [mats.amberMech], { smooth: false });
const magObj = await commitMesh('Magazine_G19', buildMagazineG19(), [gripCenterX(-0.044), 0, -0.044], [mats.gunmetal, mats.polymer, mats.stainless], { smooth: false });
const roundObj = await commitMesh('ChamberRound_9mm', buildChamberRound9mm(), [-0.0015 + 0.0148, 0, BARREL_AXIS_Z], [mats.brass, mats.copper], { smooth: true, edgeSplitAngleDeg: 35 });

const ejectionAnchor = createEmpty('EjectionPortAnchor', [0.014, -0.016, BARREL_AXIS_Z + 0.006]);
const brassObj = await commitMesh('BrassCasing_9mm', buildBrassCasing9mm(), [0, 0, 0], [mats.brass, mats.copper], { smooth: true, edgeSplitAngleDeg: 35 });

C.view_layer.update();

// ============================================================================
// Multi-Angle Visual Verification Contact Sheets
// ============================================================================

const renders = {};
if (renderDir) {
  setupStudioLighting();

  // Sheet 1: 6-Angle Overview Sheet (Bare thread protector, neutral closed slide)
  setVisibility(['Muzzle_Brake', 'Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles', 'BrassCasing_9mm'], false);
  C.view_layer.update();

  const sheet1Path = `${renderDir}/g19_overview_sheet.png`;
  await ba.render.contact_sheet({
    path: sheet1Path,
    preset: 'eevee_fast',
    cols: 3,
    tile_width: 512,
    tile_height: 360,
    title: 'Glock 19 (9x19mm) — 6-Angle Articulated CAD Verification',
    views: [
      { label: 'Right / Ejection Side',  location: [ 0.012, -0.44, -0.012], target: [0.012, 0.0, -0.016], lens: 54 },
      { label: 'Left Side (Slide Stop)', location: [ 0.012,  0.44, -0.012], target: [0.012, 0.0, -0.016], lens: 54 },
      { label: 'Front 3/4 Tactical',     location: [ 0.28,  -0.31,  0.075], target: [0.015, 0.0, -0.015], lens: 54 },
      { label: 'Rear 3/4 Tactical',      location: [-0.26,  -0.29,  0.082], target: [0.012, 0.0, -0.014], lens: 54 },
      { label: 'Ejection Port Cutaway',  location: [ 0.018, -0.22,  0.062], target: [0.014, 0.0,  0.018], lens: 62, clip_start: 0.01 },
      { label: 'Shooter POV (RMR ADS)',  location: [-0.21,   0.00,  0.0475], target: [0.100, 0.0,  0.0445], lens: 52, clip_start: 0.01 },
    ],
  });
  renders.overviewSheet = sheet1Path;

  // Sheet 2: Slide Recoil + Tilted Barrel, Internals X-Ray, Muzzle Comp, 9mm Suppressor + 7 Baffles, Mag Drop, 9mm Brass Macro
  const tilePaths = [];

  // Tile A: Slide Locked Back (-42 mm) + TiltingBarrel +5 deg (carrying threaded crown!) + RecoilSpring Compressed 0.54x!
  // Note: in Blender, glTF +Z rotation maps to Blender -Y rotation (tilting +X muzzle UP toward +Z)!
  slideObj.location = [-SLIDE_TRAVEL_M, 0, 0];
  tiltBarrelObj.rotation_euler = [0, -(5 * Math.PI) / 180, 0];
  recoilSprObj.scale = [0.54, 1.0, 1.0];
  C.view_layer.update();
  const pRecoil = `${renderDir}/_g19_tile_recoil.png`;
  await ba.render.frame({
    path: pRecoil, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [-0.010, -0.42, 0.032], target: [-0.005, 0.0, 0.002], lens: 54, clip_start: 0.01 },
  });
  tilePaths.push({ path: pRecoil, label: 'Slide Lock (-42mm) + Barrel +5°' });

  // Restore rest pose
  slideObj.location = [0, 0, 0];
  tiltBarrelObj.rotation_euler = [0, 0, 0];
  recoilSprObj.scale = [1.0, 1.0, 1.0];
  C.view_layer.update();

  // Tile B: Internals X-Ray (Slide & Sights Hidden -> TiltingBarrel, RecoilSpring, StrikerAssembly, ChamberRound_9mm)
  setVisibility(['Slide', 'FrontSight', 'RearSight', 'Optic_RMR'], false);
  const pXray = `${renderDir}/_g19_tile_xray.png`;
  await ba.render.frame({
    path: pXray, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.02, -0.32, 0.040], target: [0.018, 0.0, 0.008], lens: 58, clip_start: 0.01 },
  });
  tilePaths.push({ path: pXray, label: 'Internals (Barrel/Spring/Striker)' });
  setVisibility(['Slide', 'FrontSight', 'RearSight', 'Optic_RMR'], true);

  // Tile C: Micro Pistol Compensator (Muzzle_Brake)
  setVisibility(['Muzzle_A2'], false);
  setVisibility(['Muzzle_Brake'], true);
  const pBrake = `${renderDir}/_g19_tile_comp.png`;
  await ba.render.frame({
    path: pBrake, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.22, -0.18, 0.055], target: [0.092, 0.0, 0.014], lens: 62, clip_start: 0.01 },
  });
  tilePaths.push({ path: pBrake, label: 'Muzzle: Micro Pistol Comp' });

  // Tile D: 9mm Suppressor Translucent Can + 7 Conical Baffles
  setVisibility(['Muzzle_Brake'], false);
  setVisibility(['Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles'], true);
  const pSupp = `${renderDir}/_g19_tile_supp.png`;
  await ba.render.frame({
    path: pSupp, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.16, -0.52, 0.055], target: [0.095, 0.0, -0.005], lens: 52, clip_start: 0.01 },
  });
  tilePaths.push({ path: pSupp, label: '9mm Suppressor + 7 Baffles' });

  // Tile E: Magazine Drop Pose (-65 mm drop) + Bare Muzzle
  setVisibility(['Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles'], false);
  setVisibility(['Muzzle_A2'], true);
  magObj.location = [gripCenterX(-0.044) - 0.065 * GRIP_TAN, 0, -0.044 - 0.065];
  C.view_layer.update();
  const pMag = `${renderDir}/_g19_tile_magdrop.png`;
  await ba.render.frame({
    path: pMag, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [-0.01, -0.44, -0.035], target: [-0.01, 0.0, -0.045], lens: 50, clip_start: 0.01 },
  });
  tilePaths.push({ path: pMag, label: '15rd Mag Drop Along 22° Grip' });
  magObj.location = [gripCenterX(-0.044), 0, -0.044];
  C.view_layer.update();

  // Tile F: Isolated 9x19mm Straight-Walled Brass Casing Macro
  setVisibility(EXPORT_OBJECTS, false);
  setVisibility(['BrassCasing_9mm'], true);
  const pBrass = `${renderDir}/_g19_tile_brass.png`;
  await ba.render.frame({
    path: pBrass, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.028, -0.042, 0.016], target: [0.0, 0.0, 0.0], lens: 76, clip_start: 0.003 },
  });
  tilePaths.push({ path: pBrass, label: 'BrassCasing_9mm Macro (Origin)' });

  const sheet2Path = `${renderDir}/g19_details_sheet.png`;
  await ba.render.contact_sheet({
    path: sheet2Path,
    images: tilePaths.map(t => t.path),
    labels: tilePaths.map(t => t.label),
    cols: 3,
    tile_width: 512,
    tile_height: 360,
    title: 'Glock 19 (9x19mm) — Recoil Tilt, Internals, Comp/Suppressor, Mag & 9mm Brass',
  });
  renders.detailsSheet = sheet2Path;

  // Restore ALL objects visible & in exact neutral rest pose before GLB export!
  setVisibility(EXPORT_OBJECTS, true);
  C.view_layer.update();
}

let exportInfo = null;
if (doExport) {
  exportInfo = await ba.export.glb({
    path: glbPath,
    objects: EXPORT_OBJECTS,
    apply_modifiers: true,
  });
}

return {
  objectCount: EXPORT_OBJECTS.length,
  objects: EXPORT_OBJECTS,
  barrel_axis_z: BARREL_AXIS_Z,
  slide_travel_m: SLIDE_TRAVEL_M,
  anchors_blender: {
    TiltingBarrel_pivot: [0.046, 0, BARREL_AXIS_Z],
    Barrel_Assembly_world: [0.046, 0, BARREL_AXIS_Z],
    MuzzleAnchor_world: [MUZZLE_ANCHOR_X, 0, BARREL_AXIS_Z],
    MuzzleTip_world: [MUZZLE_ANCHOR_X + THREAD_PROT_LEN, 0, BARREL_AXIS_Z],
    EjectionPortAnchor: [0.014, -0.016, BARREL_AXIS_Z + 0.006],
    RecoilSpring_rear: [0.024, 0, 0.0095],
    Trigger_pin: [0.006, 0, -0.0025],
    SlideStop_pin: [0.006, 0.0132, 0.0028],
    Magazine_G19: [gripCenterX(-0.044), 0, -0.044],
  },
  anchors_gltf_yup: {
    TiltingBarrel_pivot: [0.046, BARREL_AXIS_Z, 0],
    Barrel_Assembly_world: [0.046, BARREL_AXIS_Z, 0],
    MuzzleAnchor_world: [MUZZLE_ANCHOR_X, BARREL_AXIS_Z, 0],
    MuzzleTip_world: [MUZZLE_ANCHOR_X + THREAD_PROT_LEN, BARREL_AXIS_Z, 0],
    EjectionPortAnchor: [0.014, BARREL_AXIS_Z + 0.006, 0.016],
    RecoilSpring_rear: [0.024, 0.0095, 0],
    Trigger_pin: [0.006, -0.0025, 0],
    SlideStop_pin: [0.006, 0.0028, -0.0132],
    Magazine_G19: [gripCenterX(-0.044), -0.044, 0],
  },
  renders,
  exportInfo,
};
