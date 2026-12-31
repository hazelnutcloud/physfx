/**
 * Articulated 3D M134D Minigun (7.62x51mm NATO 6-Barrel Rotary) Procedural CAD Generator
 * Target runtime: Baku (headless Blender 5.3 Psychoscript)
 *
 * Coordinate Contract (Blender -> glTF Y-up):
 *   Scale: 1.0 = 1.0 m (22.0" M134D overall length ~0.85 m, centered near rotor/feeder origin)
 *   +X = muzzle, -X = rear spade grips
 *   +Z = top drive motor / chainsaw D-handle (-> +Y in glTF), -Z = 500-rd belt box (-> -Y in glTF)
 *   -Y = right / brass & steel link ejection chute side (-> +Z in glTF, facing Three.js camera)
 *   +Y = left / feeder-delinker & curved AmmoChute side (-> -Z in glTF)
 *
 * Usage via Baku CLI:
 *   BAKU_RUNTIME_DIR=/tmp/baku ba --session physfx-m134 script --root /path/to/repo \
 *     web/firearms/m134/build_m134.js \
 *     --params '{"exportGlb":true,"glbPath":"web/firearms/m134/model.glb"}'
 */

const BARREL_AXIS_Z = 0.020;       // Central 6-barrel rotor & BoltCarrierGroup centerline
const MOTOR_AXIS_Z = 0.120;        // Top-mounted 24V DC planetary electric drive motor centerline
const CLUSTER_RADIUS = 0.032;      // 64 mm bolt-circle diameter for 6-barrel Gatling bundle
const BARREL_BREECH_X = 0.045;     // BarrelCluster & Barrel_Assembly origin (front rotor face)
const MUZZLE_ANCHOR_X = 0.460;     // MuzzleAnchor world X (exposed barrel span = 0.415 m)
const A2_LENGTH = 0.052;           // MuzzleTip local X under MuzzleAnchor (world X = 0.512 m)
const MOTOR_ORIGIN_X = -0.055;     // DriveMotor axial origin inside translucent MotorHousing
const ROTOR_ORIGIN_X = -0.058;     // BoltCarrierGroup axial origin inside translucent UpperReceiver

// 6 barrels at 60-degree intervals (90 deg = 12 o'clock firing station, 270 deg = 6 o'clock)
const BARREL_ANGLES = [
  Math.PI * (30 / 180),
  Math.PI * (90 / 180),
  Math.PI * (150 / 180),
  Math.PI * (210 / 180),
  Math.PI * (270 / 180),
  Math.PI * (330 / 180),
];

const EXPORT_OBJECTS = [
  // Exterior opaque CAD shell
  'LowerReceiver',
  'AmmoChute',
  'Magazine_M134',
  // Translucent CAD cutaway shells
  'UpperReceiver',
  'MotorHousing',
  'Muzzle_Suppressor_Shell',
  // Spinning 6-barrel rotary hierarchy & dynamic muzzle
  'BarrelCluster',
  'Barrel_Assembly',
  'MuzzleAnchor',
  'Muzzle_A2',
  'Muzzle_Brake',
  'Muzzle_Suppressor_Baffles',
  'MuzzleTip',
  // Highlighted amber internals & articulated controls
  'DriveMotor',
  'BoltCarrierGroup',
  'Trigger',
  'FireSelector',
  // Anchors & 7.62x51mm brass prototype
  'EjectionPortAnchor',
  'BrassCasing_762',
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

  addChamferBoxW(x0, x1, y0, y1, z0, z1, bevel = 0.002) {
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

  addTubeSectorXW(x0, x1, rIn, rOut, ang0, ang1, segs = 12, cy = 0, cz = BARREL_AXIS_Z) {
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

  addTubeW(points, radius, segs = 14) {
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

  addGearXW(x0, x1, rRoot, rTip, rBore, teeth, cy = 0, cz = 0) {
    const outer = [];
    const inner = [];
    const totalPts = teeth * 4;
    for (let i = 0; i < teeth; i++) {
      const aBase = (i / teeth) * Math.PI * 2;
      const step = (Math.PI * 2) / teeth;
      const angles = [
        [aBase + step * 0.08, rRoot],
        [aBase + step * 0.22, rTip],
        [aBase + step * 0.50, rTip],
        [aBase + step * 0.64, rRoot],
      ];
      for (const [a, r] of angles) {
        outer.push([cy + r * Math.cos(a), cz + r * Math.sin(a)]);
      }
    }
    for (let k = 0; k < totalPts; k++) {
      const a = (k / totalPts) * Math.PI * 2;
      inner.push([cy + rBore * Math.cos(a), cz + rBore * Math.sin(a)]);
    }
    return this.addRingExtrudeXW(outer, inner, x0, x1);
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
// Materials (Tactical CAD Palette for Blender Previews & Clean glTF Slots)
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
    gunmetal: makeMaterial('CAD_Gunmetal', {
      color: [0.06, 0.085, 0.105, 1.0],
      metallic: 0.78,
      roughness: 0.36,
    }),
    polymer: makeMaterial('CAD_Polymer', {
      color: [0.045, 0.06, 0.075, 1.0],
      metallic: 0.18,
      roughness: 0.56,
    }),
    steelDark: makeMaterial('CAD_Steel_Dark', {
      color: [0.095, 0.12, 0.145, 1.0],
      metallic: 0.88,
      roughness: 0.28,
    }),
    stainless: makeMaterial('CAD_Stainless', {
      color: [0.46, 0.52, 0.56, 1.0],
      metallic: 0.92,
      roughness: 0.24,
    }),
    translucentShell: makeMaterial('CAD_Cutaway_Glass', {
      color: [0.07, 0.26, 0.22, 1.0],
      metallic: 0.25,
      roughness: 0.22,
      alpha: 0.32,
      emissionColor: [0.12, 0.85, 0.55, 1.0],
      emissionStrength: 0.16,
    }),
    amberMech: makeMaterial('CAD_Internal_Amber', {
      color: [0.92, 0.52, 0.08, 1.0],
      metallic: 0.85,
      roughness: 0.26,
      emissionColor: [0.96, 0.58, 0.07, 1.0],
      emissionStrength: 0.62,
    }),
    copperCoil: makeMaterial('CAD_Motor_Copper', {
      color: [0.88, 0.42, 0.12, 1.0],
      metallic: 0.92,
      roughness: 0.24,
      emissionColor: [0.96, 0.48, 0.08, 1.0],
      emissionStrength: 0.52,
    }),
    phosphorAccent: makeMaterial('CAD_Phosphor_Accent', {
      color: [0.18, 0.90, 0.58, 1.0],
      metallic: 0.4,
      roughness: 0.3,
      emissionColor: [0.22, 0.95, 0.61, 1.0],
      emissionStrength: 0.45,
    }),
    brass: makeMaterial('CAD_Brass_762', {
      color: [0.88, 0.66, 0.22, 1.0],
      metallic: 0.94,
      roughness: 0.20,
      emissionColor: [0.85, 0.60, 0.15, 1.0],
      emissionStrength: 0.28,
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
  obj.empty_display_size = 0.03;
  if (parent) {
    obj.parent = parent;
    obj.matrix_parent_inverse = Matrix.Identity(4);
  }
  obj.location = location;
  return obj;
}

// ============================================================================
// Part Builders — Iconic M134D 6-Barrel Rotary Minigun
// ============================================================================

/**
 * Translucent Cylindrical Main Rotor Housing (`UpperReceiver`)
 * Exposes internal glowing amber 6-station rotary cam track & bolts inside!
 */
function buildUpperReceiver() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const cz = BARREL_AXIS_Z;
  const xRear = -0.165;
  const xFront = 0.045;
  const rIn = 0.059;
  const rOut = 0.068;

  // Main rotor cylindrical shell with lower-right (-Y, bottom-right) brass/link ejection cutout
  // Angles in YZ plane: 0 = +Y (left), PI/2 = +Z (top), PI = -Y (right), 3PI/2 = -Z (bottom)
  // Cutout sits on lower-right between 1.04*PI and 1.38*PI across x = [-0.088 .. +0.015]
  b.addTubeSectorXW(xRear, xFront, rIn, rOut, -0.58 * Math.PI, 1.04 * Math.PI, 28, 0, cz);
  // Close lower-right arc behind and ahead of ejection chute opening
  b.addTubeSectorXW(xRear, -0.088, rIn + 0.0003, rOut - 0.0003, 1.03 * Math.PI, 1.43 * Math.PI, 8, 0, cz);
  b.addTubeSectorXW(0.015, xFront, rIn + 0.0003, rOut - 0.0003, 1.03 * Math.PI, 1.43 * Math.PI, 8, 0, cz);

  // Heavy machined stiffening rings & front/rear flanged collars
  const addCollar = (xa, xb, rA, rB) => {
    b.addRevolveXW([
      [xa, rA],
      [xa, rB],
      [xb, rB],
      [xb, rA],
    ], 36, 0, cz, true);
  };
  addCollar(xRear - 0.004, xRear + 0.014, rIn - 0.002, rOut + 0.007); // Rear mounting flange
  addCollar(-0.072, -0.056, rOut - 0.001, rOut + 0.005);              // Mid stiffening rib
  addCollar(xFront - 0.018, xFront + 0.004, rIn - 0.006, rOut + 0.008); // Front barrel nose collar

  // 6 external hex socket bolts around front nose flange
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2;
    const by = Math.cos(a) * (rOut + 0.003);
    const bz = cz + Math.sin(a) * (rOut + 0.003);
    b.addCylinderW([xFront - 0.022, by, bz], [xFront + 0.008, by, bz], 0.0045, 0.0045, 6);
  }

  // Top gearbox transfer bridge joining UpperReceiver to MotorHousing
  b.addChamferBoxW(-0.015, 0.036, -0.034, 0.034, cz + rOut - 0.008, MOTOR_AXIS_Z - 0.024, 0.003);

  return b;
}

/**
 * Translucent Top-Mounted 24V DC Planetary Electric Drive Motor Casing (`MotorHousing`)
 */
function buildMotorHousing() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const mz = MOTOR_AXIS_Z;
  const xRear = -0.145;
  const xFront = 0.036;
  const rIn = 0.0315;
  const rOut = 0.0375;

  // Hollow cylindrical motor sleeve so glowing amber DriveMotor shines through!
  b.addRevolveXW([
    [xRear, rIn],
    [xRear, rOut],
    [xFront - 0.026, rOut],
    [xFront - 0.022, rOut + 0.004],
    [xFront, rOut + 0.004],
    [xFront, rIn - 0.003],
    [xFront - 0.022, rIn - 0.003],
    [xFront - 0.026, rIn],
  ], 32, 0, mz, true);

  // Machined radial cooling fins along motor barrel
  for (let i = 0; i < 6; i++) {
    const fx = -0.128 + i * 0.020;
    b.addRevolveXW([
      [fx, rOut - 0.0005],
      [fx + 0.001, rOut + 0.0045],
      [fx + 0.006, rOut + 0.0045],
      [fx + 0.007, rOut - 0.0005],
    ], 32, 0, mz, true);
  }

  // Rear motor brush end-cap ring with open inspection center
  b.addRevolveXW([
    [xRear - 0.012, 0.014],
    [xRear - 0.012, rOut - 0.004],
    [xRear + 0.001, rOut - 0.001],
    [xRear + 0.001, 0.014],
  ], 28, 0, mz, true);

  // Front planetary gearbox nose cap ring
  b.addRevolveXW([
    [xFront - 0.001, 0.016],
    [xFront - 0.001, rOut + 0.003],
    [xFront + 0.008, rOut - 0.004],
    [xFront + 0.008, 0.016],
  ], 28, 0, mz, true);

  return b;
}

/**
 * Exterior Opaque Cast Mounting Frame, Rear Spade Grips, GCU Control Box,
 * Top Chainsaw/D-Handle Carrying Bar, and Dillon-Style Feeder/Delinker (`LowerReceiver`)
 */
function buildLowerReceiver() {
  const b = new MeshBuilder([0, 0, 0]);
  const cz = BARREL_AXIS_Z;

  // --- 1. Heavy Cast Lower Cradle & Pintle Mount Frame ---
  b.setMat(0);
  // Lower structural beam & mounting saddle under rotor housing
  b.addChamferBoxW(-0.172, 0.048, -0.056, 0.056, -0.068, -0.038, 0.004);
  // Heavy pintle mount lug & horizontal cross-pin boss under center of mass
  b.addChamferBoxW(-0.048, 0.022, -0.026, 0.026, -0.106, -0.064, 0.004);
  b.setMat(1);
  b.addCylinderW([-0.013, -0.034, -0.088], [-0.013, 0.034, -0.088], 0.011, 0.011, 18);

  // --- 2. Rear Endplate, Solenoid Gun Control Unit (GCU) & Power Conduit ---
  b.setMat(0);
  // Heavy rear receiver endplate bulkhead closing back of rotor housing
  b.addRevolveXW([
    [-0.184, 0.000],
    [-0.184, 0.064],
    [-0.176, 0.072],
    [-0.165, 0.072],
    [-0.165, 0.000],
  ], 32, 0, cz, false);

  // Rear Gun Control Unit (GCU) / Solenoid Control Box behind bulkhead
  b.addChamferBoxW(-0.252, -0.180, -0.052, 0.052, -0.028, 0.074, 0.005);
  // Control box top cooling ribs & power relay plug
  b.setMat(1);
  for (let i = 0; i < 4; i++) {
    const rx = -0.242 + i * 0.014;
    b.addBoxW(rx, rx + 0.005, -0.044, 0.044, 0.073, 0.079);
  }
  // Armored 24V DC power cable curving from GCU up into rear of MotorHousing!
  b.addTubeW([
    [-0.215, 0.026, 0.072],
    [-0.215, 0.030, 0.104],
    [-0.192, 0.024, 0.120],
    [-0.156, 0.012, 0.120],
  ], 0.0085, 14);
  // Heavy circular Mil-Spec cannon plug on motor rear
  b.addCylinderW([-0.162, 0.012, 0.120], [-0.146, 0.012, 0.120], 0.013, 0.013, 16);

  // --- 3. Iconic Twin Rear Spade Grips & Thumb Trigger Bridge ---
  b.setMat(0);
  // Twin forged horizontal mounting arms sweeping back from GCU to spade handles
  for (const side of [-1, 1]) {
    const yArm = side * 0.068;
    // Upper arm
    b.addChamferBoxW(-0.330, -0.246, yArm - 0.012, yArm + 0.012, 0.048, 0.066, 0.003);
    // Lower arm
    b.addChamferBoxW(-0.330, -0.246, yArm - 0.012, yArm + 0.012, -0.056, -0.038, 0.003);
    // Rear diagonal gusset into GCU
    b.addCylinderW([-0.248, side * 0.045, 0.054], [-0.305, yArm, 0.056], 0.010, 0.010, 14);
    b.addCylinderW([-0.248, side * 0.045, -0.042], [-0.305, yArm, -0.046], 0.010, 0.010, 14);
  }
  // Upper & lower horizontal crossbars uniting the twin spade grips
  b.addChamferBoxW(-0.326, -0.304, -0.078, 0.078, 0.046, 0.064, 0.003);
  b.addChamferBoxW(-0.326, -0.304, -0.078, 0.078, -0.056, -0.040, 0.003);

  // Ergonomic ribbed vertical spade grip handles (polymer texture)
  b.setMat(2);
  for (const side of [-1, 1]) {
    const yGrip = side * 0.070;
    b.addCylinderW([-0.322, yGrip, -0.048], [-0.322, yGrip, 0.052], 0.0155, 0.0155, 20);
    // Tactile finger-grip ribs along handles
    for (let r = 0; r < 6; r++) {
      const gz = -0.034 + r * 0.014;
      b.addCylinderW([-0.322, yGrip, gz - 0.003], [-0.322, yGrip, gz + 0.003], 0.0172, 0.0172, 20);
    }
  }
  // Rear curved palm-guard loop behind spade grips
  b.setMat(1);
  b.addTubeW([
    [-0.322, -0.070, 0.055],
    [-0.342, -0.056, 0.032],
    [-0.346, -0.048, 0.002],
    [-0.342, -0.056, -0.030],
    [-0.322, -0.070, -0.048],
  ], 0.0055, 10);
  b.addTubeW([
    [-0.322, 0.070, 0.055],
    [-0.342, 0.056, 0.032],
    [-0.346, 0.048, 0.002],
    [-0.342, 0.056, -0.030],
    [-0.322, 0.070, -0.048],
  ], 0.0055, 10);

  // --- 4. Iconic Top Chainsaw / D-Handle Carrying Bar (Predator / M134D Signature!) ---
  b.setMat(1);
  // Twin heavy mounting brackets clamping onto front & rear of housing (clear of MotorHousing!)
  b.addChamferBoxW(-0.172, -0.148, -0.072, -0.052, 0.042, 0.094, 0.003);
  b.addChamferBoxW(-0.172, -0.148,  0.052,  0.072, 0.042, 0.094, 0.003);
  b.addChamferBoxW( 0.022,  0.048, -0.072, -0.052, 0.042, 0.096, 0.003);
  b.addChamferBoxW( 0.022,  0.048,  0.052,  0.072, 0.042, 0.096, 0.003);

  // Left and right arching tubular carry-bar legs clearing MotorHousing with crisp margins
  for (const side of [-1, 1]) {
    const yLeg = side * 0.062;
    b.addTubeW([
      [-0.160, yLeg, 0.090],
      [-0.160, yLeg, 0.170],
      [-0.142, yLeg, 0.198],
      [ 0.038, yLeg, 0.198],
      [ 0.068, yLeg, 0.174],
      [ 0.090, yLeg, 0.120],
      [ 0.036, yLeg, 0.092],
    ], 0.0092, 14);
  }
  // Top horizontal polymer-wrapped chainsaw grip bar spanning left-to-right at top & front
  b.setMat(2);
  b.addCylinderW([-0.052, -0.068, 0.198], [-0.052, 0.068, 0.198], 0.0142, 0.0142, 18);
  b.addCylinderW([ 0.084, -0.066, 0.134], [ 0.084, 0.066, 0.134], 0.0132, 0.0132, 18);
  // Tactile ribbed grip sleeves on top crossbar
  for (let i = -3; i <= 3; i++) {
    const gy = i * 0.015;
    b.addCylinderW([-0.052, gy - 0.004, 0.198], [-0.052, gy + 0.004, 0.198], 0.0158, 0.0158, 18);
  }

  // --- 5. Precision Feeder / Delinker Assembly & Right-Side Ejection Chute ---
  b.setMat(0);
  // Heavy Dillon-Aero rotary delinker housing mounted on left/bottom flank (+Y / -Z)
  b.addChamferBoxW(-0.138, 0.012, 0.015, 0.094, -0.094, -0.012, 0.005);
  // Cylindrical delinker drum bulge
  b.addRevolveXW([
    [-0.128, 0.000],
    [-0.128, 0.032],
    [-0.120, 0.038],
    [ 0.004, 0.038],
    [ 0.010, 0.031],
    [ 0.010, 0.000],
  ], 24, 0.064, -0.048, false);
  // Delinker intake mouth collar receiving AmmoChute
  b.setMat(1);
  b.addChamferBoxW(-0.104, -0.022, 0.046, 0.102, -0.104, -0.072, 0.003);

  // Right-side (-Y) angled brass & M13 steel-link ejection deflector chute!
  b.setMat(1);
  b.addExtrudeXW([
    [-0.052, -0.014],
    [-0.086, -0.038],
    [-0.080, -0.046],
    [-0.046, -0.022],
  ], -0.086, 0.014);
  // Upper deflector hood over ejection port
  b.addExtrudeXW([
    [-0.058, 0.012],
    [-0.084, -0.006],
    [-0.078, -0.014],
    [-0.052, 0.004],
  ], -0.086, 0.014);
  // Front & rear ejection chute side cheeks
  b.addChamferBoxW(-0.092, -0.084, -0.084, -0.048, -0.048, 0.010, 0.0015);
  b.addChamferBoxW( 0.012,  0.020, -0.084, -0.048, -0.048, 0.010, 0.0015);

  return b;
}

/**
 * Curved Flexible Metallic Linked-Belt Feed Chute (`AmmoChute`)
 * Interlocking articulated metallic chute segments + visible brass 7.62 linked rounds!
 */
function buildAmmoChute() {
  const b = new MeshBuilder([0, 0, 0]);

  // Smooth S-curve spine from Magazine_M134 top mouth up into Feeder/Delinker intake
  const nSegs = 10;
  const xCenter = -0.064;
  for (let i = 0; i < nSegs; i++) {
    const t = i / (nSegs - 1);
    // Cubic ease S-curve in Y-Z plane from (y=0.044, z=-0.156) up to (y=0.076, z=-0.096)
    const s = t * t * (3 - 2 * t);
    const py = 0.042 + 0.036 * s + Math.sin(t * Math.PI) * 0.016;
    const pz = -0.154 + 0.058 * t;
    const halfX = 0.038;
    const halfY = 0.014;
    const halfZ = 0.0052;

    // Outer interlocking steel chute vertebra frame (front & rear walls + side ribs)
    b.setMat(0);
    b.addChamferBoxW(xCenter - halfX, xCenter + halfX, py - halfY, py + halfY, pz - halfZ, pz + halfZ, 0.0015);

    // Side hinge pins on each flexible chute segment
    b.setMat(1);
    b.addCylinderW([xCenter - halfX - 0.003, py, pz], [xCenter - halfX + 0.002, py, pz], 0.0035, 0.0035, 10);
    b.addCylinderW([xCenter + halfX - 0.002, py, pz], [xCenter + halfX + 0.003, py, pz], 0.0035, 0.0035, 10);

    // Visible golden brass 7.62x51mm linked cartridge peeking slightly along chute centerline!
    if (i > 0 && i < nSegs - 1) {
      b.setMat(2);
      b.addCylinderW(
        [xCenter - 0.026, py - halfY - 0.0015, pz],
        [xCenter + 0.026, py - halfY - 0.0015, pz],
        0.0036, 0.0026, 10
      );
    }
  }

  // Heavy lower feed-chute adapter flange bolted onto top of Magazine_M134
  b.setMat(1);
  b.addChamferBoxW(xCenter - 0.044, xCenter + 0.044, 0.018, 0.064, -0.162, -0.148, 0.002);

  return b;
}

/**
 * Heavy Steel 500-Round Linked Ammo Box (`Magazine_M134`)
 * Drops & swaps cleanly on Reload / BOX SWAP!
 */
function buildMagazineM134() {
  const origin = [-0.072, 0.012, -0.222];
  const b = new MeshBuilder(origin);

  const x0 = -0.178, x1 = 0.034;
  const y0 = -0.056, y1 = 0.080;
  const z0 = -0.292, z1 = -0.156;

  // Main heavy stamped-steel 500-rd belt box body
  b.setMat(0);
  b.addChamferBoxW(x0, x1, y0, y1, z0, z1, 0.005);

  // Overhanging hinged top steel lid
  b.setMat(1);
  b.addChamferBoxW(x0 - 0.005, x1 + 0.005, y0 - 0.004, y1 + 0.004, z1 - 0.006, z1 + 0.009, 0.003);

  // Stamped stiffening vertical ribs on both right (-Y) and left (+Y) faces
  b.setMat(0);
  for (const sideY of [y0, y1]) {
    const dir = sideY < 0 ? -1 : 1;
    for (let i = 0; i < 4; i++) {
      const rx = x0 + 0.028 + i * 0.050;
      b.addChamferBoxW(
        rx - 0.007, rx + 0.007,
        sideY + (dir > 0 ? -0.001 : -0.0045),
        sideY + (dir > 0 ?  0.0045 :  0.001),
        z0 + 0.014, z1 - 0.014, 0.0015
      );
    }
    // Horizontal lower reinforcement rail
    b.addChamferBoxW(
      x0 + 0.012, x1 - 0.012,
      sideY + (dir > 0 ? -0.001 : -0.0045),
      sideY + (dir > 0 ?  0.0045 :  0.001),
      z0 + 0.010, z0 + 0.022, 0.0015
    );
  }

  // Heavy steel toggle latches on front (+X) & rear (-X) faces
  b.setMat(1);
  b.addChamferBoxW(x1 - 0.001, x1 + 0.011, -0.008, 0.032, z1 - 0.038, z1 + 0.004, 0.002);
  b.addChamferBoxW(x0 - 0.011, x0 + 0.001, -0.008, 0.032, z1 - 0.038, z1 + 0.004, 0.002);

  // Folding steel wire carry handle on front face
  b.addTubeW([
    [x1 + 0.004, -0.024, -0.238],
    [x1 + 0.016, -0.024, -0.246],
    [x1 + 0.016,  0.048, -0.246],
    [x1 + 0.004,  0.048, -0.238],
  ], 0.004, 10);

  // Bottom protective corner skid rails (keep clear above floorY = -0.36)
  b.addChamferBoxW(x0 + 0.008, x1 - 0.008, y0 + 0.006, y0 + 0.022, z0 - 0.006, z0 + 0.002, 0.0015);
  b.addChamferBoxW(x0 + 0.008, x1 - 0.008, y1 - 0.022, y1 - 0.006, z0 - 0.006, z0 + 0.002, 0.0015);

  return b;
}

/**
 * Spinning 6-Barrel Rotor Hub & Coupling (`BarrelCluster`)
 * CRITICAL: Origin strictly at [BARREL_BREECH_X, 0, BARREL_AXIS_Z] so `BarrelCluster.rotation.x`
 * rotates both this hub AND its child `Barrel_Assembly` cleanly on-axis at up to 667 RPM!
 */
function buildBarrelCluster() {
  const origin = [BARREL_BREECH_X, 0, BARREL_AXIS_Z];
  const b = new MeshBuilder(origin);
  const cz = BARREL_AXIS_Z;
  const x0 = BARREL_BREECH_X;

  // Heavy amber-highlighted rotary barrel-lock coupling disk at front rotor face
  b.setMat(0);
  b.addRevolveXW([
    [x0 - 0.014, 0.010],
    [x0 - 0.014, 0.054],
    [x0 + 0.002, 0.056],
    [x0 + 0.018, 0.052],
    [x0 + 0.022, 0.044],
    [x0 + 0.022, 0.010],
  ], 36, 0, cz, true);

  // 6 machined breech locking collars around each barrel seat
  b.setMat(1);
  for (const ang of BARREL_ANGLES) {
    const cy = Math.cos(ang) * CLUSTER_RADIUS;
    const bz = cz + Math.sin(ang) * CLUSTER_RADIUS;
    b.addRevolveXW([
      [x0 - 0.006, 0.0092],
      [x0 - 0.006, 0.0124],
      [x0 + 0.024, 0.0120],
      [x0 + 0.028, 0.0102],
      [x0 + 0.028, 0.0092],
    ], 18, cy, bz, true);
  }

  // Central rotor hub spindle stub
  b.setMat(0);
  b.addRevolveXW([
    [x0 - 0.022, 0.000],
    [x0 - 0.022, 0.014],
    [x0 + 0.032, 0.014],
    [x0 + 0.036, 0.010],
    [x0 + 0.036, 0.000],
  ], 20, 0, cz, false);

  return b;
}

/**
 * 6-Barrel Circular Gatling Bundle + Mid & Front Ventilated Clamp Disks (`Barrel_Assembly`)
 * Parented directly to `BarrelCluster` at local `[0, 0, 0]`!
 * Scales cleanly along +X when the user adjusts Barrel Length (18.0" .. 26.0") while spinning!
 */
function buildBarrelAssembly() {
  const origin = [BARREL_BREECH_X, 0, BARREL_AXIS_Z];
  const b = new MeshBuilder(origin);
  const cz = BARREL_AXIS_Z;
  const xStart = BARREL_BREECH_X;
  const xEnd = MUZZLE_ANCHOR_X;
  const span = xEnd - xStart; // 0.415 m

  // 6 precision 7.62x51mm NATO heavy rotary barrels with true hollow pierced bores (r_bore = 3.81 mm)
  b.setMat(0);
  for (const ang of BARREL_ANGLES) {
    const cy = Math.cos(ang) * CLUSTER_RADIUS;
    const bz = cz + Math.sin(ang) * CLUSTER_RADIUS;
    b.addRevolveXW([
      [xStart,            0.00385],
      [xStart,            0.0094],
      [xStart + 0.048,    0.0090],
      [xStart + 0.056,    0.0079],
      [xStart + span * 0.72, 0.0075],
      [xEnd - 0.012,      0.0072],
      [xEnd,              0.0072],
      [xEnd,              0.00385],
    ], 18, cy, bz, true);
  }

  // Central hollow rotor tie-shaft spine tying clamp disks together
  b.setMat(1);
  b.addRevolveXW([
    [xStart + 0.025, 0.0045],
    [xStart + 0.025, 0.0085],
    [xEnd - 0.012,   0.0085],
    [xEnd - 0.012,   0.0045],
  ], 18, 0, cz, true);

  // Mid-Barrel & Front-Barrel True Pierced 6-Barrel Gatling Clamp Cages!
  // Zero obstruction inside the 6 hollow 7.62mm barrel bores!
  const addPiercedGatlingClamp = (xa, xb, rPeak, rValley) => {
    // 1. Central hub collar gripping the tie-shaft spine (r = 0.0085 .. 0.019)
    b.addRevolveXW([
      [xa, 0.0085],
      [xa, 0.0195],
      [xb, 0.0195],
      [xb, 0.0085],
    ], 24, 0, cz, true);

    // 2. Outer scalloped perimeter ring staying strictly OUTSIDE all 6 barrels (rIn = 0.0398)
    const outer = [];
    const inner = [];
    const nPts = 48;
    for (let k = 0; k < nPts; k++) {
      const a = (k / nPts) * Math.PI * 2;
      const lobe = 0.5 + 0.5 * Math.cos(6 * (a - Math.PI / 6));
      const rO = rValley + (rPeak - rValley) * Math.pow(lobe, 0.65);
      outer.push([rO * Math.cos(a), cz + rO * Math.sin(a)]);
      inner.push([0.0398 * Math.cos(a), cz + 0.0398 * Math.sin(a)]);
    }
    b.addRingExtrudeXW(outer, inner, xa, xb);

    // 3. 6 radial web spokes strictly BETWEEN adjacent barrels (0, 60, 120, 180, 240, 300 deg)
    for (let i = 0; i < 6; i++) {
      const a = (i / 6) * Math.PI * 2;
      b.addTubeSectorXW(xa + 0.0005, xb - 0.0005, 0.0188, 0.0404, a - 0.14, a + 0.14, 3, 0, cz);
    }

    // 4. 6 individual hollow barrel clamp sleeves gripping each barrel outer wall (rIn = 0.0074)
    for (const ang of BARREL_ANGLES) {
      const cy = Math.cos(ang) * CLUSTER_RADIUS;
      const bz = cz + Math.sin(ang) * CLUSTER_RADIUS;
      b.addRevolveXW([
        [xa - 0.001, 0.0074],
        [xa - 0.001, 0.0112],
        [xb + 0.001, 0.0112],
        [xb + 0.001, 0.0074],
      ], 16, cy, bz, true);
    }
  };

  b.setMat(1);
  // Mid-barrel ventilated clamp cage (halfway down the 6 barrels)
  addPiercedGatlingClamp(xStart + 0.188, xStart + 0.214, 0.0462, 0.0418);
  // Front-barrel heavy alignment clamp cage near muzzle end
  addPiercedGatlingClamp(xEnd - 0.046, xEnd - 0.020, 0.0458, 0.0416);

  // Machined individual 6-barrel muzzle crown collars rotating WITH the 6 barrels!
  for (const ang of BARREL_ANGLES) {
    const cy = Math.cos(ang) * CLUSTER_RADIUS;
    const bz = cz + Math.sin(ang) * CLUSTER_RADIUS;
    b.addRevolveXW([
      [xEnd - 0.014, 0.0071],
      [xEnd - 0.014, 0.0094],
      [xEnd,         0.0092],
      [xEnd,         0.0071],
    ], 16, cy, bz, true);
  }

  // External stainless tightening clamp bolts between barrels on both disks
  b.setMat(2);
  for (const diskX of [xStart + 0.201, xEnd - 0.033]) {
    for (let i = 0; i < 6; i++) {
      const a = (i / 6) * Math.PI * 2; // Midway between adjacent barrels (0, 60, 120, ...)
      const rBolt = 0.026;
      const by = Math.cos(a) * rBolt;
      const bz = cz + Math.sin(a) * rBolt;
      b.addCylinderW([diskX - 0.016, by, bz], [diskX + 0.016, by, bz], 0.0032, 0.0032, 8);
    }
  }

  return b;
}

/**
 * Glowing Amber 24V DC Electric Drive Motor Armature & Planetary Gears (`DriveMotor`)
 * Origin strictly on central motor shaft axis `[MOTOR_ORIGIN_X, 0, MOTOR_AXIS_Z]` so
 * `DriveMotor.rotation.x` spins smoothly inside translucent `MotorHousing`!
 */
function buildDriveMotor() {
  const origin = [MOTOR_ORIGIN_X, 0, MOTOR_AXIS_Z];
  const b = new MeshBuilder(origin);
  const mz = MOTOR_AXIS_Z;

  // Central hardened motor shaft running full length of MotorHousing
  b.setMat(1);
  b.addRevolveXW([
    [-0.148, 0.000],
    [-0.148, 0.0075],
    [ 0.040, 0.0075],
    [ 0.040, 0.000],
  ], 18, 0, mz, false);

  // Segmented rear copper commutator ring
  b.setMat(0);
  b.addRevolveXW([
    [-0.136, 0.0075],
    [-0.136, 0.018],
    [-0.114, 0.018],
    [-0.114, 0.0075],
  ], 24, 0, mz, true);

  // Main slotted laminated 24V DC armature core + 8 copper coil winding bars
  b.setMat(0);
  b.addRevolveXW([
    [-0.106, 0.0075],
    [-0.106, 0.022],
    [-0.012, 0.022],
    [-0.012, 0.0075],
  ], 24, 0, mz, true);

  b.setMat(2); // copperCoil
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    const wy = Math.cos(a) * 0.0245;
    const wz = mz + Math.sin(a) * 0.0245;
    b.addCylinderW([-0.104, wy, wz], [-0.014, wy, wz], 0.0052, 0.0052, 10);
  }

  // Coplanar front sun pinion gear + 3-planet planetary reduction gear cluster + carrier plate!
  b.setMat(0);
  b.addGearXW(0.004, 0.024, 0.0085, 0.0112, 0.006, 10, 0, mz);
  // Planetary carrier spider disk & pins uniting all 3 planets cleanly to the shaft
  b.setMat(1);
  b.addRevolveXW([
    [0.024, 0.006],
    [0.024, 0.0245],
    [0.029, 0.0245],
    [0.029, 0.006],
  ], 24, 0, mz, true);
  b.setMat(0);
  for (let p = 0; p < 3; p++) {
    const a = (p / 3) * Math.PI * 2 + 0.3;
    const py = Math.cos(a) * 0.0192;
    const pz = mz + Math.sin(a) * 0.0192;
    b.addGearXW(0.004, 0.023, 0.0064, 0.0086, 0.0032, 9, py, pz);
    b.setMat(1);
    b.addCylinderW([0.002, py, pz], [0.030, py, pz], 0.0030, 0.0030, 10);
    b.setMat(0);
  }

  return b;
}

/**
 * Glowing Amber 6-Station Rotary Cam Track & Reciprocating Bolt Assembly (`BoltCarrierGroup`)
 * Visible inside translucent `UpperReceiver`!
 */
function buildBoltCarrierGroup() {
  const origin = [ROTOR_ORIGIN_X, 0, BARREL_AXIS_Z];
  const b = new MeshBuilder(origin);
  const cz = BARREL_AXIS_Z;

  // Main central 6-flute forged rotary rotor core shaft
  b.setMat(0);
  b.addRevolveXW([
    [-0.156, 0.000],
    [-0.156, 0.022],
    [-0.148, 0.026],
    [ 0.032, 0.026],
    [ 0.038, 0.020],
    [ 0.038, 0.000],
  ], 24, 0, cz, false);

  // Main rear rotor drive spur gear meshing upward toward the planetary motor drive!
  b.addGearXW(0.006, 0.028, 0.044, 0.052, 0.024, 24, 0, cz);

  // Front & rear helical cam-track guide rings visible through cutaway shell
  b.setMat(1);
  b.addRevolveXW([
    [-0.146, 0.046],
    [-0.146, 0.055],
    [-0.132, 0.055],
    [-0.132, 0.046],
  ], 32, 0, cz, true);
  b.addRevolveXW([
    [-0.028, 0.046],
    [-0.028, 0.055],
    [-0.016, 0.055],
    [-0.016, 0.046],
  ], 32, 0, cz, true);

  // 6 individual reciprocating rotary bolt heads staggered along sinusoidal Gatling cam cycle!
  for (let i = 0; i < 6; i++) {
    const ang = BARREL_ANGLES[i];
    const cy = Math.cos(ang) * CLUSTER_RADIUS;
    const bz = cz + Math.sin(ang) * CLUSTER_RADIUS;

    // Sinusoidal cam stroke: 12 o'clock (ang = PI/2) fully forward locked in battery,
    // 6 o'clock (ang = 3PI/2) fully retracted for feed/extraction!
    const camPhase = Math.sin(ang); // +1 at 12 o'clock, -1 at 6 o'clock
    const boltRearX = -0.118 + camPhase * 0.026;
    const boltFrontX = boltRearX + 0.088;

    b.setMat(0);
    // Main rectangular-beveled bolt carrier track shoe
    b.addCylinderW([boltRearX, cy, bz], [boltFrontX, cy, bz], 0.0096, 0.0092, 12);
    // Cam follower roller stud projecting radially outward into housing cam track!
    const rOuter = CLUSTER_RADIUS + 0.020;
    b.setMat(1);
    b.addCylinderW(
      [boltRearX + 0.020, cy, bz],
      [boltRearX + 0.020, Math.cos(ang) * rOuter, cz + Math.sin(ang) * rOuter],
      0.0046, 0.0046, 10
    );
    // Striker/firing-pin collar at front bolt face
    b.addCylinderW([boltFrontX, cy, bz], [boltFrontX + 0.008, cy, bz], 0.0076, 0.0068, 12);
  }

  return b;
}

/**
 * Rear Spade-Grip Twin Thumb Firing Paddles (`Trigger`)
 * Origin at upper pivot hinge `[-0.312, 0, 0.048]` so Z-rotation depresses cleanly!
 */
function buildTrigger() {
  const ox = -0.312, oy = 0, oz = 0.048;
  const b = new MeshBuilder([ox, oy, oz]);
  b.setMat(0);

  // Central cross pivot axle
  b.addCylinderW([ox, -0.044, oz], [ox, 0.044, oz], 0.0045, 0.0045, 12);

  // Twin ergonomic thumb-press firing paddles straddling center of spade grips
  for (const side of [-1, 1]) {
    const py = side * 0.032;
    b.addChamferBoxW(ox - 0.016, ox + 0.004, py - 0.014, py + 0.014, oz - 0.032, oz + 0.004, 0.0022);
    // Knurled thumb-pad lip facing shooter (-X)
    b.addChamferBoxW(ox - 0.022, ox - 0.013, py - 0.016, py + 0.016, oz - 0.030, oz - 0.008, 0.0018);
  }
  // Linking actuator rocker bar down into solenoid microswitch
  b.addChamferBoxW(ox - 0.006, ox + 0.014, -0.016, 0.016, oz - 0.024, oz - 0.012, 0.0015);

  return b;
}

/**
 * Rear GCU Control-Box Fire-Rate Selector Toggle (`FireSelector`: SAFE / 2000 / 4000)
 */
function buildFireSelector() {
  const ox = -0.228, oy = -0.052, oz = 0.046;
  const b = new MeshBuilder([ox, oy, oz]);
  b.setMat(0);

  // Selector mounting collar & rotary shaft on right (-Y) face of GCU
  b.addCylinderW([ox, oy + 0.006, oz], [ox, oy - 0.006, oz], 0.012, 0.011, 18);
  // Crisp tactical rotary switch wing lever
  b.addChamferBoxW(ox - 0.006, ox + 0.022, oy - 0.014, oy - 0.004, oz - 0.0045, oz + 0.0045, 0.0015);
  // Opposite detent indicator pointer
  b.addChamferBoxW(ox - 0.014, ox - 0.004, oy - 0.012, oy - 0.004, oz - 0.0035, oz + 0.0035, 0.001);

  return b;
}

/**
 * Classic M134D 6-Barrel Flash-Suppressor Clamp Cage (`Muzzle_A2`, local to MuzzleAnchor)
 * Coaxial full-clearance annular cage (`rIn = 0.0412 > 0.0392` outer barrel sweep) so all 6
 * barrels spin freely at 667 RPM with ZERO clipping and 100% open unobstructed 7.62mm bores!
 */
function buildMuzzleA2() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Rear heavy circular mounting collar strictly OUTSIDE the 6-barrel sweep circle (rIn = 0.0412)
  b.addRevolveXW([
    [-0.010, 0.0412],
    [-0.010, 0.0475],
    [ 0.008, 0.0485],
    [ 0.014, 0.0468],
    [ 0.014, 0.0412],
  ], 40, 0, 0, true);

  // Front slotted flash-cage outer shroud ring
  b.addRevolveXW([
    [0.040, 0.0412],
    [0.040, 0.0475],
    [0.052, 0.0465],
    [0.052, 0.0412],
  ], 40, 0, 0, true);

  // 12 crisp uniform radial flash-suppressor birdcage prongs around full circumference!
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    b.addTubeSectorXW(0.012, 0.042, 0.0414, 0.0472, a - 0.095, a + 0.095, 3, 0, 0);
  }

  // Central aerodynamic gas-deflector nose cone strictly INSIDE the 6-barrel circle (r = 0.016 < 0.0226)
  b.addRevolveXW([
    [-0.006, 0.000],
    [-0.006, 0.0165],
    [ 0.024, 0.0165],
    [ 0.042, 0.0105],
    [ 0.050, 0.0040],
    [ 0.050, 0.000],
  ], 24, 0, 0, false);

  return b;
}

/**
 * Heavy Ported Gatling Compensator Ring (`Muzzle_Brake`, local to MuzzleAnchor)
 * Wide inner clearance (`rIn_flat = 0.0415`) so all 6 spinning barrels never clip!
 */
function buildMuzzleBrake() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Rear heavy threaded octagonal mounting collar (inner vertex radius 0.0450 -> flat = 0.0416 > 0.0392!)
  const makeOctRing = (r) => {
    const pts = [];
    for (let k = 0; k < 8; k++) {
      const a = (k / 8) * Math.PI * 2 + Math.PI / 8;
      pts.push([r * Math.cos(a), r * Math.sin(a)]);
    }
    return pts;
  };
  const innerOct = makeOctRing(0.0450);
  const outerOct = makeOctRing(0.0550);
  const outerFat = makeOctRing(0.0580);

  // Rear mounting block
  b.addRingExtrudeXW(outerOct, innerOct, -0.010, 0.012);
  // Twin aggressive blast-baffle plates (creates two wide open lateral +/-Y gas exhaust ports!)
  b.addRingExtrudeXW(outerFat, makeOctRing(0.0446), 0.028, 0.038);
  b.addRingExtrudeXW(outerFat, makeOctRing(0.0442), 0.056, 0.068);

  // Top & bottom solid structural cheek plates framing wide left/right (+/-Y) gas ports
  b.addChamferBoxW(0.010, 0.068, -0.028, 0.028,  0.044,  0.056, 0.002);
  b.addChamferBoxW(0.010, 0.068, -0.028, 0.028, -0.056, -0.044, 0.002);

  // Central inner hub nose strictly inside the 6-barrel clearance (r = 0.0165)
  b.addRevolveXW([
    [-0.008, 0.000],
    [-0.008, 0.0165],
    [ 0.022, 0.0165],
    [ 0.030, 0.0110],
    [ 0.030, 0.000],
  ], 20, 0, 0, false);

  return b;
}

/**
 * Translucent Futuristic Cylindrical Rotary Blast Shroud / Suppressor Sleeve
 * (`Muzzle_Suppressor_Shell`, local to MuzzleAnchor)
 */
function buildSuppressorShell() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const rIn = 0.049;
  const rOut = 0.0555;
  const x0 = -0.016;
  const x1 = 0.206;

  // Heavy cylindrical shroud sleeve enclosing full 6-barrel muzzle plane
  b.addRevolveXW([
    [x0,          0.040],
    [x0,          rOut + 0.003],
    [x0 + 0.018,  rOut + 0.003],
    [x0 + 0.024,  rOut],
    [x1 - 0.016,  rOut],
    [x1 - 0.008,  rOut - 0.004],
    [x1,          rOut - 0.004],
    [x1,          0.040],
    [x1 - 0.007,  0.040],
    [x1 - 0.007,  rIn],
    [x0 + 0.012,  rIn],
    [x0 + 0.012,  0.040],
  ], 40, 0, 0, true);

  // 6 external longitudinal CAD cooling/stiffening flutes along shroud exterior
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2;
    b.addTubeSectorXW(x0 + 0.028, x1 - 0.022, rOut - 0.0005, rOut + 0.0038, a - 0.06, a + 0.06, 3, 0, 0);
  }

  return b;
}

/**
 * Glowing Amber 7-Stage Multi-Ring Rotary Shroud Baffles (`Muzzle_Suppressor_Baffles`)
 */
function buildSuppressorBaffles() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const count = 7;
  const xStart = 0.012;
  const pitch = 0.0265;
  const rOut = 0.0480;
  const rConeIn = 0.0395;

  // 7 concentric angled conical expansion-chamber rings visible inside Muzzle_Suppressor_Shell
  for (let i = 0; i < count; i++) {
    const bx = xStart + i * pitch;
    b.addRevolveXW([
      [bx,          rOut - 0.0035],
      [bx,          rOut],
      [bx + 0.006,  rOut],
      [bx + 0.018,  rConeIn + 0.0035],
      [bx + 0.018,  rConeIn],
      [bx + 0.013,  rConeIn],
      [bx + 0.004,  rOut - 0.0035],
    ], 36, 0, 0, true);
  }

  // Central coaxial gas-deflector core tube running inside the 6-barrel circle (r = 0.017)
  b.addRevolveXW([
    [xStart - 0.006, 0.008],
    [xStart - 0.006, 0.0175],
    [xStart + (count - 1) * pitch + 0.018, 0.0175],
    [xStart + (count - 1) * pitch + 0.018, 0.008],
  ], 24, 0, 0, true);

  return b;
}

/**
 * Precision 7.62x51mm NATO Bottleneck Brass Casing (`BrassCasing_762`)
 * Strictly centered at world origin `(0, 0, 0)` (51.18 mm long, 12.01 mm rim dia, 8.72 mm neck)
 */
function buildBrassCasing762() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const x0 = -0.02559; // half of 51.18 mm
  b.addRevolveXW([
    [x0 + 0.0000, 0.00265],
    [x0 + 0.0000, 0.00580],
    [x0 + 0.0005, 0.00600], // 12.01 mm rim
    [x0 + 0.0014, 0.00600],
    [x0 + 0.0017, 0.00518], // extractor groove
    [x0 + 0.0036, 0.00518],
    [x0 + 0.0046, 0.00597], // 11.94 mm base
    [x0 + 0.0396, 0.00575], // shoulder start
    [x0 + 0.0434, 0.00436], // 8.72 mm neck
    [x0 + 0.05118, 0.00436], // mouth outer
    [x0 + 0.05118, 0.00391], // hollow mouth inner (7.82 mm ID)
    [x0 + 0.0434, 0.00391],
    [x0 + 0.0392, 0.00480],
    [x0 + 0.0070, 0.00480],
    [x0 + 0.0070, 0.00080],
    [x0 + 0.0014, 0.00080],
    [x0 + 0.0014, 0.00265],
  ], 28, 0, 0, true);

  // Recessed brass/copper primer cup
  b.setMat(1);
  b.addRevolveXW([
    [x0 + 0.0003, 0.00260],
    [x0 + 0.0013, 0.00260],
  ], 18, 0, 0, false);

  return b;
}

// ============================================================================
// Studio Lighting & Multi-Angle Visual Verification Contact Sheets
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

  addArea('KeyLight',  [0.25, -1.25, 0.70],  [0.06, 0.0, -0.02], 52, 1.0, [0.92, 0.97, 1.0]);
  addArea('RimTop',    [-0.10, 0.55, 1.05],  [0.06, 0.0,  0.00], 42, 1.2, [0.45, 1.0, 0.78]);
  addArea('FillLeft',  [0.12, 1.20, 0.35],   [0.06, 0.0, -0.02], 32, 0.9, [0.85, 0.92, 1.0]);
  addArea('BackRim',   [0.95, -0.60, 0.30],  [0.20, 0.0,  0.02], 26, 0.6, [1.0, 0.78, 0.48]);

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
const glbPath = opts.glbPath || 'web/firearms/m134/model.glb';
const renderDir = opts.renderDir || null;

await ba.session.reset({ width: 1280, height: 720, fps: 24 });

const mats = createMaterials();

// Exterior opaque CAD shells
const lowerObj = await commitMesh('LowerReceiver', buildLowerReceiver(), [0, 0, 0], [mats.gunmetal, mats.steelDark, mats.polymer], { smooth: true, edgeSplitAngleDeg: 32 });
const chuteObj = await commitMesh('AmmoChute', buildAmmoChute(), [0, 0, 0], [mats.stainless, mats.steelDark, mats.brass], { smooth: false });
const magObj = await commitMesh('Magazine_M134', buildMagazineM134(), [-0.072, 0.012, -0.222], [mats.gunmetal, mats.steelDark], { smooth: false });

// Translucent CAD cutaway shells
const upperObj = await commitMesh('UpperReceiver', buildUpperReceiver(), [0, 0, 0], [mats.translucentShell], { smooth: true, edgeSplitAngleDeg: 32 });
const motorHousingObj = await commitMesh('MotorHousing', buildMotorHousing(), [0, 0, 0], [mats.translucentShell], { smooth: true, edgeSplitAngleDeg: 32 });

// Spinning 6-barrel rotary cluster (origin strictly on central rotor axis!)
const barrelClusterObj = await commitMesh('BarrelCluster', buildBarrelCluster(), [BARREL_BREECH_X, 0, BARREL_AXIS_Z], [mats.amberMech, mats.steelDark], { smooth: true, edgeSplitAngleDeg: 32 });
const barrelAssemblyObj = await commitMesh('Barrel_Assembly', buildBarrelAssembly(), [BARREL_BREECH_X, 0, BARREL_AXIS_Z], [mats.steelDark, mats.gunmetal, mats.stainless], { smooth: true, edgeSplitAngleDeg: 32 });
barrelAssemblyObj.parent = barrelClusterObj;
barrelAssemblyObj.matrix_parent_inverse = Matrix.Identity(4);
barrelAssemblyObj.location = [0, 0, 0];

// Muzzle anchor & swappable 6-barrel muzzle devices
const muzzleAnchor = createEmpty('MuzzleAnchor', [MUZZLE_ANCHOR_X, 0, BARREL_AXIS_Z]);
const attachToMuzzle = (obj, loc = [0, 0, 0]) => {
  obj.parent = muzzleAnchor;
  obj.matrix_parent_inverse = Matrix.Identity(4);
  obj.location = loc;
  return obj;
};
const muzzleA2 = attachToMuzzle(await commitMesh('Muzzle_A2', buildMuzzleA2(), [0, 0, 0], [mats.steelDark], { smooth: true, edgeSplitAngleDeg: 32 }));
const muzzleBrake = attachToMuzzle(await commitMesh('Muzzle_Brake', buildMuzzleBrake(), [0, 0, 0], [mats.steelDark], { smooth: false }));
const suppShell = attachToMuzzle(await commitMesh('Muzzle_Suppressor_Shell', buildSuppressorShell(), [0, 0, 0], [mats.translucentShell], { smooth: true, edgeSplitAngleDeg: 32 }));
const suppBaffles = attachToMuzzle(await commitMesh('Muzzle_Suppressor_Baffles', buildSuppressorBaffles(), [0, 0, 0], [mats.amberMech], { smooth: true, edgeSplitAngleDeg: 32 }));
const muzzleTip = createEmpty('MuzzleTip', [A2_LENGTH, 0, 0], muzzleAnchor);

// Highlighted amber internals & articulated controls
const driveMotorObj = await commitMesh('DriveMotor', buildDriveMotor(), [MOTOR_ORIGIN_X, 0, MOTOR_AXIS_Z], [mats.amberMech, mats.stainless, mats.copperCoil], { smooth: true, edgeSplitAngleDeg: 32 });
const bcgObj = await commitMesh('BoltCarrierGroup', buildBoltCarrierGroup(), [ROTOR_ORIGIN_X, 0, BARREL_AXIS_Z], [mats.amberMech, mats.stainless], { smooth: true, edgeSplitAngleDeg: 32 });
const trigObj = await commitMesh('Trigger', buildTrigger(), [-0.312, 0, 0.048], [mats.amberMech], { smooth: false });
const selObj = await commitMesh('FireSelector', buildFireSelector(), [-0.228, -0.052, 0.046], [mats.amberMech], { smooth: false });

// Ejection chute anchor & 7.62x51mm brass prototype at world origin
const ejectionAnchor = createEmpty('EjectionPortAnchor', [-0.035, -0.078, -0.038]);
const brassObj = await commitMesh('BrassCasing_762', buildBrassCasing762(), [0, 0, 0], [mats.brass, mats.copperCoil], { smooth: true, edgeSplitAngleDeg: 35 });

C.view_layer.update();

// Optional multi-angle visual verification contact sheets
const renders = {};
if (renderDir) {
  setupStudioLighting();

  // Sheet 1: 6-Angle Full-Silhouette & Cutaway Contact Sheet
  setVisibility(['Muzzle_Brake', 'Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles', 'BrassCasing_762'], false);
  C.view_layer.update();

  const sheet1Path = `${renderDir}/m134_overview_sheet.png`;
  await ba.render.contact_sheet({
    path: sheet1Path,
    preset: 'eevee_fast',
    cols: 3,
    tile_width: 512,
    tile_height: 360,
    title: 'M134D 7.62 Minigun — 6-Angle Articulated CAD Verification',
    views: [
      { label: 'Right Side (Ejection Chute)',   location: [ 0.08, -1.48, -0.02], target: [0.06, 0.0, -0.03], lens: 50 },
      { label: 'Left Side (Delinker & Chute)',  location: [ 0.08,  1.48, -0.02], target: [0.06, 0.0, -0.03], lens: 50 },
      { label: 'Front 3/4 (Down 6 Barrels)',    location: [ 0.94, -0.76,  0.22], target: [0.08, 0.0, -0.02], lens: 50 },
      { label: 'Rear 3/4 (Spade Grips & GCU)',  location: [-0.84, -0.72,  0.24], target: [0.04, 0.0, -0.01], lens: 50 },
      { label: 'Translucent Rotor/Motor Cutaway', location: [-0.04, -0.56, 0.14], target: [-0.04, 0.0, 0.045], lens: 54 },
      { label: 'Front Bore Axial View',         location: [ 0.96, -0.08,  0.05], target: [0.22, 0.0,  0.02], lens: 56 },
    ],
  });
  renders.overviewSheet = sheet1Path;

  // Sheet 2: Muzzle Devices, Rotary Shroud Cutaway, Spin Rotation Check, Internals X-Ray & 7.62 Brass Macro
  const tilePaths = [];

  // Tile A: Muzzle Flash Cage (Muzzle_A2)
  setVisibility(['Muzzle_A2'], true);
  setVisibility(['Muzzle_Brake', 'Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles', 'BrassCasing_762'], false);
  const pA2 = `${renderDir}/_tile_m134_a2.png`;
  await ba.render.frame({
    path: pA2, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.68, -0.24, 0.11], target: [0.46, 0.0, BARREL_AXIS_Z], lens: 58, clip_start: 0.01 },
  });
  tilePaths.push({ path: pA2, label: 'Muzzle: 6-Barrel Flash Cage' });

  // Tile B: Heavy Ported Gatling Compensator (Muzzle_Brake)
  setVisibility(['Muzzle_A2'], false);
  setVisibility(['Muzzle_Brake'], true);
  const pBrake = `${renderDir}/_tile_m134_brake.png`;
  await ba.render.frame({
    path: pBrake, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.68, -0.25, 0.11], target: [0.475, 0.0, BARREL_AXIS_Z], lens: 58, clip_start: 0.01 },
  });
  tilePaths.push({ path: pBrake, label: 'Muzzle: Ported Gatling Clamp' });

  // Tile C: Translucent Rotary Blast Shroud + 7 Multi-Ring Baffles
  setVisibility(['Muzzle_Brake'], false);
  setVisibility(['Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles'], true);
  const pSupp = `${renderDir}/_tile_m134_shroud.png`;
  await ba.render.frame({
    path: pSupp, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.78, -0.44, 0.14], target: [0.54, 0.0, BARREL_AXIS_Z], lens: 55, clip_start: 0.01 },
  });
  tilePaths.push({ path: pSupp, label: 'Rotary Shroud + 7 Baffle Rings' });

  // Tile D: On-Axis Spin Rotation Verification (BarrelCluster + DriveMotor rotated +30 deg around X)
  setVisibility(['Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles'], false);
  setVisibility(['Muzzle_A2'], true);
  barrelClusterObj.rotation_euler = [Math.PI / 6, 0, 0];
  driveMotorObj.rotation_euler = [Math.PI / 3, 0, 0];
  C.view_layer.update();
  const pSpin = `${renderDir}/_tile_m134_spin.png`;
  await ba.render.frame({
    path: pSpin, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.65, -0.46, 0.15], target: [0.16, 0.0, 0.03], lens: 50, clip_start: 0.01 },
  });
  tilePaths.push({ path: pSpin, label: 'Spin Check (+30 deg Cluster X)' });
  barrelClusterObj.rotation_euler = [0, 0, 0];
  driveMotorObj.rotation_euler = [0, 0, 0];
  C.view_layer.update();

  // Tile E: Internals X-Ray (DriveMotor Armature/Planetary Gears + 6-Station Cam Rotor)
  setVisibility(['UpperReceiver', 'MotorHousing'], false);
  const pXray = `${renderDir}/_tile_m134_internals.png`;
  await ba.render.frame({
    path: pXray, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [-0.05, -0.48, 0.12], target: [-0.05, 0.0, 0.055], lens: 55, clip_start: 0.01 },
  });
  tilePaths.push({ path: pXray, label: 'Internals X-Ray (Motor + 6 Bolts)' });
  setVisibility(['UpperReceiver', 'MotorHousing'], true);

  // Tile F: 7.62x51mm NATO Brass Casing Prototype Macro (at Origin)
  setVisibility(EXPORT_OBJECTS, false);
  setVisibility(['BrassCasing_762'], true);
  const pBrass = `${renderDir}/_tile_m134_brass.png`;
  await ba.render.frame({
    path: pBrass, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.068, -0.108, 0.038], target: [0.0, 0.0, 0.0], lens: 76, clip_start: 0.005 },
  });
  tilePaths.push({ path: pBrass, label: 'BrassCasing_762 Macro (Origin)' });

  const sheet2Path = `${renderDir}/m134_details_sheet.png`;
  await ba.render.contact_sheet({
    path: sheet2Path,
    images: tilePaths.map(t => t.path),
    labels: tilePaths.map(t => t.label),
    cols: 3,
    tile_width: 512,
    tile_height: 360,
    title: 'M134D 7.62 — Muzzle Devices, Shroud Baffles, Spin Axis, Internals & 7.62 Brass',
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
  motor_axis_z: MOTOR_AXIS_Z,
  cluster_radius: CLUSTER_RADIUS,
  anchors_blender: {
    BarrelCluster: [BARREL_BREECH_X, 0, BARREL_AXIS_Z],
    Barrel_Assembly_local: [0, 0, 0],
    MuzzleAnchor: [MUZZLE_ANCHOR_X, 0, BARREL_AXIS_Z],
    MuzzleTip_world: [MUZZLE_ANCHOR_X + A2_LENGTH, 0, BARREL_AXIS_Z],
    DriveMotor: [MOTOR_ORIGIN_X, 0, MOTOR_AXIS_Z],
    BoltCarrierGroup: [ROTOR_ORIGIN_X, 0, BARREL_AXIS_Z],
    Trigger_pivot: [-0.312, 0, 0.048],
    FireSelector_axis: [-0.228, -0.052, 0.046],
    Magazine_M134: [-0.072, 0.012, -0.222],
    EjectionPortAnchor: [-0.035, -0.078, -0.038],
  },
  anchors_gltf_yup: {
    BarrelCluster: [BARREL_BREECH_X, BARREL_AXIS_Z, 0],
    MuzzleAnchor: [MUZZLE_ANCHOR_X, BARREL_AXIS_Z, 0],
    MuzzleTip_world: [MUZZLE_ANCHOR_X + A2_LENGTH, BARREL_AXIS_Z, 0],
    DriveMotor: [MOTOR_ORIGIN_X, MOTOR_AXIS_Z, 0],
    BoltCarrierGroup: [ROTOR_ORIGIN_X, BARREL_AXIS_Z, 0],
    Trigger_pivot: [-0.312, 0.048, 0],
    FireSelector_axis: [-0.228, 0.046, 0.052],
    Magazine_M134: [-0.072, -0.222, -0.012],
    EjectionPortAnchor: [-0.035, -0.038, 0.078],
  },
  renders,
  exportInfo,
};
