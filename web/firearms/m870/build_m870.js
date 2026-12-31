/**
 * Articulated 3D Remington M870 (12-Gauge Pump Shotgun) Procedural CAD Asset Generator
 * Target runtime: Baku (headless Blender 5.3 Psychoscript)
 *
 * Coordinate Contract (Blender -> glTF Y-up):
 *   Scale: 1.0 = 1.0 m (18.5" Tactical M870 = 0.980 m overall: x = -0.418..+0.562)
 *   +X = muzzle, -X = buttstock
 *   +Z = top rail/sights (-> +Y in glTF), -Z = loading port/trigger (-> -Y in glTF)
 *   -Y = right / ejection port side (-> +Z in glTF, facing default Three.js camera)
 *   +Y = left side (-> -Z in glTF)
 *
 * Usage via Baku CLI:
 *   BAKU_RUNTIME_DIR=/tmp/baku ba --session physfx-m870 script --root /path/to/repo \
 *     web/firearms/m870/build_m870.js --params '{"exportGlb":true,"glbPath":"web/firearms/m870/model.glb"}'
 */

const BARREL_AXIS_Z = 0.028;       // 12ga smoothbore centerline (ID 18.5 mm, OD 22.8 mm)
const TUBE_AXIS_Z = -0.001;        // Under-barrel tubular magazine centerline (OD 25.4 mm, ID 22.4 mm)
const RAIL_TOP_Z = 0.0565;         // Low-profile receiver Picatinny top rail plane
const SIGHT_LINE_Z = 0.069;        // Ghost-ring rear aperture & front tritium bead centerline
const BARREL_BREECH_X = 0.092;     // Barrel_Assembly origin (18.5" = 0.470 m -> muzzle at +0.562)
const MUZZLE_ANCHOR_X = 0.562;     // MuzzleAnchor world X
const CHOKE_LENGTH = 0.014;        // Flush/extended cylinder choke crown tip under MuzzleAnchor
const PUMP_TRAVEL_M = 0.095;       // Exact 95 mm rearward pump forend + action bars + bolt stroke

const EXPORT_OBJECTS = [
  // Exterior opaque CAD shell
  'Stock_Shotgun',
  'FrontSight_Bead',
  'TriggerGuard',
  // Translucent CAD cutaway shells
  'UpperReceiver',
  'TubeMagazine',
  'Muzzle_Suppressor_Shell',
  // Dynamic barrel & muzzle hierarchy
  'Barrel_Assembly',
  'MuzzleAnchor',
  'Muzzle_A2',
  'Muzzle_Brake',
  'Muzzle_Suppressor_Baffles',
  'MuzzleTip',
  // Articulated animated mechanics & highlighted amber internals
  'PumpForend',
  'ActionBars',
  'BoltCarrierGroup',
  'LoadingGate',
  'TubeShells',
  'BufferSpring',
  'Trigger',
  'FireSelector',
  'ChamberRound_12ga',
  // Anchors & 12ga shotshell prototype
  'EjectionPortAnchor',
  'Shotshell_12ga',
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

  addChamferBoxW(x0, x1, y0, y1, z0, z1, bevel = 0.0015) {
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

  addTubeW(points, radius, segs = 12) {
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

  addPicatinnyRailW(x0, x1, basePos, centerCross, orient = '+Z', pitch = 0.010) {
    const neckHalf = 0.0078;
    const wideHalf = 0.0106;
    const topHalf = 0.0080;
    const hNeck = 0.0018;
    const hMid = 0.0038;
    const hTop = 0.0060;
    const slotBase = 0.0032;

    const mapYZ = (u, v) => {
      if (orient === '+Z') return [centerCross + u, basePos + v];
      return [centerCross + u, basePos + v];
    };

    const spineYZ = [
      mapYZ(-neckHalf, 0),
      mapYZ(neckHalf, 0),
      mapYZ(neckHalf, hNeck),
      mapYZ(wideHalf * 0.92, slotBase),
      mapYZ(-wideHalf * 0.92, slotBase),
      mapYZ(-neckHalf, hNeck),
    ];
    this.addExtrudeXW(spineYZ, x0, x1);

    const lugLen = 0.0048;
    const lugYZ = [
      mapYZ(-(neckHalf - 0.0002), hNeck - 0.0002),
      mapYZ( (neckHalf - 0.0002), hNeck - 0.0002),
      mapYZ(wideHalf, hMid),
      mapYZ(topHalf, hTop),
      mapYZ(-topHalf, hTop),
      mapYZ(-wideHalf, hMid),
    ];

    const span = x1 - x0;
    const count = Math.max(1, Math.floor((span - 0.002) / pitch));
    const totalSpan = (count - 1) * pitch + lugLen;
    const startX = x0 + (span - totalSpan) * 0.5;
    for (let i = 0; i < count; i++) {
      const lx0 = startX + i * pitch;
      const lx1 = lx0 + lugLen;
      this.addExtrudeXW(lugYZ, lx0, lx1);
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

// Helper: append an authentic 2-3/4" 12-gauge ribbed shotshell along X into a MeshBuilder
function appendShotshell12ga(b, xRear, cy, cz, hullLen, matBrass, matHull, hollowMouth = false) {
  const brassLen = 0.0155;
  const rRim = 0.0110;
  const rBrass = 0.01025;
  const rHull = 0.0101;
  const xEnd = xRear + hullLen;

  // High-brass base + beveled extraction rim
  b.setMat(matBrass);
  b.addRevolveXW([
    [xRear + 0.0000, 0.0032],
    [xRear + 0.0000, rRim - 0.0004],
    [xRear + 0.0004, rRim],
    [xRear + 0.0018, rRim],
    [xRear + 0.0022, rBrass],
    [xRear + brassLen, rBrass],
    [xRear + brassLen, rHull - 0.0004],
  ], 24, cy, cz, false);

  // Brass primer cup center
  b.addCylinderW([xRear - 0.0001, cy, cz], [xRear + 0.0005, cy, cz], 0.0031, 0.0031, 14);

  // Ribbed red polyethylene hull body
  b.setMat(matHull);
  if (hollowMouth) {
    // Fired open/semi-crimped shotshell mouth with true hollow interior cavity
    b.addRevolveXW([
      [xRear + brassLen - 0.0002, rHull],
      [xEnd - 0.0040, rHull],
      [xEnd, rHull - 0.0003],
      [xEnd, rHull - 0.0016],
      [xRear + brassLen + 0.004, rHull - 0.0016],
      [xRear + brassLen + 0.004, 0.0020],
      [xRear + brassLen - 0.0002, 0.0020],
    ], 24, cy, cz, true);
  } else {
    // Unfired star-crimped nose shotshell
    b.addRevolveXW([
      [xRear + brassLen - 0.0002, rHull],
      [xEnd - 0.0038, rHull],
      [xEnd - 0.0008, rHull - 0.0018],
      [xEnd, rHull - 0.0034],
      [xEnd - 0.0022, 0.0018],
      [xEnd - 0.0022, 0.0000],
    ], 24, cy, cz, false);
  }

  // 16 subtle longitudinal shell-hull grip flutes along plastic body
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    b.addTubeSectorXW(
      xRear + brassLen + 0.0015,
      xEnd - 0.0045,
      rHull - 0.0002,
      rHull + 0.00028,
      a - 0.055,
      a + 0.055,
      1,
      cy,
      cz
    );
  }
}

// ============================================================================
// Materials (Tactical CAD Palette matching physfx showcase)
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
      metallic: 0.15,
      roughness: 0.56,
    }),
    rubber: makeMaterial('CAD_Rubber_Pad', {
      color: [0.03, 0.04, 0.05, 1.0],
      metallic: 0.05,
      roughness: 0.78,
    }),
    steelDark: makeMaterial('CAD_Steel_Dark', {
      color: [0.085, 0.11, 0.135, 1.0],
      metallic: 0.88,
      roughness: 0.28,
    }),
    chrome: makeMaterial('CAD_Chrome_Steel', {
      color: [0.58, 0.64, 0.68, 1.0],
      metallic: 0.95,
      roughness: 0.18,
    }),
    translucentShell: makeMaterial('CAD_Cutaway_Glass', {
      color: [0.07, 0.26, 0.22, 1.0],
      metallic: 0.25,
      roughness: 0.20,
      alpha: 0.32,
      emissionColor: [0.12, 0.85, 0.55, 1.0],
      emissionStrength: 0.14,
    }),
    amberMech: makeMaterial('CAD_Internal_Amber', {
      color: [0.92, 0.52, 0.08, 1.0],
      metallic: 0.85,
      roughness: 0.26,
      emissionColor: [0.96, 0.58, 0.07, 1.0],
      emissionStrength: 0.55,
    }),
    phosphorAccent: makeMaterial('CAD_Phosphor_Accent', {
      color: [0.18, 0.90, 0.58, 1.0],
      metallic: 0.4,
      roughness: 0.28,
      emissionColor: [0.22, 0.95, 0.61, 1.0],
      emissionStrength: 0.65,
    }),
    brass: makeMaterial('CAD_Brass_12ga', {
      color: [0.88, 0.66, 0.22, 1.0],
      metallic: 0.94,
      roughness: 0.20,
      emissionColor: [0.85, 0.60, 0.15, 1.0],
      emissionStrength: 0.25,
    }),
    redHull: makeMaterial('CAD_Shotshell_Red', {
      color: [0.62, 0.032, 0.028, 1.0],
      metallic: 0.10,
      roughness: 0.34,
      emissionColor: [0.58, 0.035, 0.025, 1.0],
      emissionStrength: 0.16,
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
  obj.empty_display_size = 0.025;
  if (parent) {
    obj.parent = parent;
    obj.matrix_parent_inverse = Matrix.Identity(4);
  }
  obj.location = location;
  return obj;
}

// ============================================================================
// Part Builders (All 24 Articulated M870 12ga Nodes)
// ============================================================================

function buildUpperReceiver() {
  // Iconic milled steel Remington 870 rounded-top receiver (x = -0.095..+0.095, translucent CAD!)
  // Right-side (-Y) ejection port open at x = +0.006..+0.080, z = +0.014..+0.040
  // Bottom loading port open at x = -0.008..+0.078, y = -0.0135..+0.0135
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const xRear = -0.100, xFront = 0.095;
  const xPort0 = 0.004, xPort1 = 0.080;
  const yOut = 0.0195, yIn = 0.0155;
  const zBot = -0.019, zShoulder = 0.036, zTop = 0.050;
  const eps = 0.00025;

  // Rounded-top M870 milled steel arch running continuously across full receiver length (z >= 0.036)
  // Smooth arch profile in YZ extruded along X
  const archOut = [
    [-yOut, zShoulder],
    [-yOut * 0.94, 0.0430],
    [-yOut * 0.72, 0.0480],
    [-yOut * 0.36, zTop],
    [ yOut * 0.36, zTop],
    [ yOut * 0.72, 0.0480],
    [ yOut * 0.94, 0.0430],
    [ yOut, zShoulder],
    [ yIn,  zShoulder],
    [ yIn * 0.88, 0.0415],
    [ yIn * 0.62, 0.0452],
    [ yIn * 0.28, 0.0468],
    [-yIn * 0.28, 0.0468],
    [-yIn * 0.62, 0.0452],
    [-yIn * 0.88, 0.0415],
    [-yIn,  zShoulder],
  ];
  b.addExtrudeXW(archOut, xRear, xFront);

  // Continuous Left (+Y) flat milled steel receiver slab (full length, zBot..zShoulder)
  b.addBoxW(xRear + eps, xFront - eps, yIn, yOut, zBot, zShoulder + 0.0005);

  // Right (-Y) milled steel receiver slabs framing the crisp ejection port cutout!
  // Rear right wall (behind ejection port)
  b.addBoxW(xRear + eps, xPort0, -yOut, -yIn, zBot, zShoulder + 0.0005);
  // Front right pillar (ahead of ejection port)
  b.addBoxW(xPort1, xFront - eps, -yOut, -yIn, zBot, zShoulder + 0.0005);
  // Lower right skirt below ejection port
  b.addBoxW(xPort0 - 0.0004, xPort1 + 0.0004, -yOut, -yIn, zBot, 0.0145);

  // Bottom receiver floor rails flanking the open bottom loading port (x = -0.008..+0.078)
  b.addBoxW(xRear + 0.001, -0.0075, -yIn - 0.0004, yIn + 0.0004, zBot, -0.0145);
  b.addBoxW(0.0785, xFront - 0.001, -yIn - 0.0004, yIn + 0.0004, zBot, -0.0145);
  // Narrow side lips along loading port
  b.addBoxW(-0.008, 0.079, 0.0132, yIn + 0.0004, zBot, -0.0148);
  b.addBoxW(-0.008, 0.079, -yIn - 0.0004, -0.0132, zBot, -0.0148);

  // Rear receiver bulkhead wall (mating cleanly with Stock_Shotgun wrist!)
  const rearWallYZ = [
    [-yOut, zBot + 0.001],
    [ yOut, zBot + 0.001],
    [ yOut, zShoulder],
    [ yOut * 0.72, 0.0480],
    [ yOut * 0.36, zTop],
    [-yOut * 0.36, zTop],
    [-yOut * 0.72, 0.0480],
    [-yOut, zShoulder],
  ];
  b.addExtrudeXW(rearWallYZ, xRear - 0.004, xRear + 0.005);

  // Front receiver barrel & magazine-tube sockets (clean thick steel nose)
  // Upper barrel socket ring (x = +0.085..+0.102)
  b.addRevolveXW([
    [0.085, 0.0176],
    [0.102, 0.0176],
    [0.102, 0.0143],
    [0.085, 0.0143],
  ], 28, 0, BARREL_AXIS_Z, true);
  // Lower tube-magazine socket collar (x = +0.085..+0.100)
  b.addRevolveXW([
    [0.085, 0.0156],
    [0.100, 0.0156],
    [0.100, 0.0128],
    [0.085, 0.0128],
  ], 28, 0, TUBE_AXIS_Z, true);
  // Front web joining upper & lower receiver sockets
  b.addBoxW(0.086, 0.0952, -0.0172, 0.0172, 0.009, 0.018);

  // Signature M870 rear-angled bevel contour & receiver trigger-plate cross pins
  b.addCylinderW([-0.072, -yOut - 0.0012, -0.008], [-0.072, yOut + 0.0012, -0.008], 0.0026, 0.0026, 14);
  b.addCylinderW([-0.022, -yOut - 0.0012, -0.008], [-0.022, yOut + 0.0012, -0.008], 0.0024, 0.0024, 14);

  return b;
}

function buildTubeMagazine() {
  // Translucent under-barrel 6-round +2 tactical tubular magazine (x = +0.092..+0.542)
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);
  const cz = TUBE_AXIS_Z;

  // Hollow main tube + tactical +2 extension tube (ID 22.4 mm, OD 25.4 mm)
  b.addRevolveXW([
    [0.092, 0.0127],
    [0.532, 0.0127],
    [0.536, 0.0112],
    [0.536, 0.0015],
    [0.530, 0.0015],
    [0.530, 0.0112],
    [0.092, 0.0112],
  ], 32, 0, cz, true);
  // Solid front center endplug
  b.addCylinderW([0.5295, 0, cz], [0.5365, 0, cz], 0.0024, 0.0024, 12);

  // Knurled +2 Extension Tube Coupler Nut (just ahead of Barrel Lug Ring at x = 0.366..0.388)
  b.addRevolveXW([
    [0.366, 0.0148],
    [0.386, 0.0148],
    [0.388, 0.0138],
    [0.388, 0.0126],
    [0.366, 0.0126],
  ], 28, 0, cz, true);
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    b.addTubeSectorXW(0.368, 0.384, 0.0146, 0.0155, a - 0.11, a + 0.11, 2, 0, cz);
  }

  // Front chamfered magazine tube endcap + forward sling swivel stud
  b.addRevolveXW([
    [0.526, 0.0142],
    [0.538, 0.0142],
    [0.542, 0.0122],
    [0.542, 0.0050],
    [0.536, 0.0050],
    [0.536, 0.0125],
    [0.526, 0.0125],
  ], 28, 0, cz, true);
  b.addCylinderW([0.540, 0, cz], [0.548, 0, cz], 0.0038, 0.0028, 14);

  return b;
}

function buildTubeShells() {
  // 5 visible 2-3/4" red 12ga shotshells stacked inside translucent TubeMagazine + bright follower!
  const b = new MeshBuilder([0.26, 0, TUBE_AXIS_Z]);
  const cz = TUBE_AXIS_Z;
  const shellLen = 0.058;
  const pitch = 0.060;

  for (let i = 0; i < 5; i++) {
    const xRear = 0.098 + i * pitch;
    appendShotshell12ga(b, xRear, 0, cz, shellLen, 0, 1, false);
  }

  // High-visibility anodized aluminum magazine follower cup ahead of the 5th shell
  b.setMat(0);
  b.addRevolveXW([
    [0.399, 0.0098],
    [0.402, 0.0108],
    [0.418, 0.0108],
    [0.420, 0.0098],
    [0.420, 0.0068],
    [0.404, 0.0068],
    [0.404, 0.0020],
    [0.399, 0.0020],
  ], 24, 0, cz, true);

  return b;
}

function buildBufferSpring() {
  // Coiled magazine tube spring inside translucent TubeMagazine (x = 0.412..0.528)
  // Origin at rear of spring so any scale.x modulation stays strictly inside TubeMagazine!
  const cz = TUBE_AXIS_Z;
  const xStart = 0.412;
  const xEnd = 0.528;
  const b = new MeshBuilder([xStart, 0, cz]);
  b.setMat(0);

  const turns = 13;
  const ptsPerTurn = 14;
  const totalPts = turns * ptsPerTurn + 1;
  const coilR = 0.0091;
  const pts = [];
  for (let i = 0; i < totalPts; i++) {
    const u = i / (totalPts - 1);
    const ang = u * turns * Math.PI * 2;
    const x = xStart + u * (xEnd - xStart);
    pts.push([x, coilR * Math.cos(ang), cz + coilR * Math.sin(ang)]);
  }
  b.addTubeW(pts, 0.0011, 8);
  return b;
}

function buildStockShotgun() {
  // Iconic Remington 870 Police / Tactical curved semi-pistol-grip buttstock + rubber recoil pad
  // x = -0.418..-0.092 (buttpad to receiver rear face)
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Sculpted 12-station lofted curved shotgun stock profile (fluid Remington 870 Monte Carlo curve!)
  const stations = [
    // Mates flush into rear of UpperReceiver (x = -0.099)
    { x: -0.098, zTop:  0.0445, zBot: -0.0185, hwTop: 0.0168, hwBot: 0.0172 },
    { x: -0.116, zTop:  0.0365, zBot: -0.0275, hwTop: 0.0154, hwBot: 0.0162 },
    // Curved wrist / semi-pistol grip neck (iconic M870 ergonomic drop)
    { x: -0.140, zTop:  0.0230, zBot: -0.0440, hwTop: 0.0145, hwBot: 0.0156 },
    { x: -0.164, zTop:  0.0125, zBot: -0.0620, hwTop: 0.0148, hwBot: 0.0168 },
    { x: -0.184, zTop:  0.0095, zBot: -0.0695, hwTop: 0.0158, hwBot: 0.0174 }, // Pistol-grip heel cap
    { x: -0.204, zTop:  0.0085, zBot: -0.0645, hwTop: 0.0165, hwBot: 0.0166 }, // Smooth curved toe transition
    { x: -0.228, zTop:  0.0075, zBot: -0.0685, hwTop: 0.0172, hwBot: 0.0168 },
    // Straight tactical comb + sloped lower butt toe
    { x: -0.262, zTop:  0.0055, zBot: -0.0790, hwTop: 0.0182, hwBot: 0.0176 },
    { x: -0.305, zTop:  0.0028, zBot: -0.0935, hwTop: 0.0191, hwBot: 0.0185 },
    { x: -0.352, zTop: -0.0005, zBot: -0.1105, hwTop: 0.0198, hwBot: 0.0192 },
    { x: -0.396, zTop: -0.0045, zBot: -0.1255, hwTop: 0.0202, hwBot: 0.0196 },
  ];

  const makeStockRing = (st) => {
    const zMid = (st.zTop + st.zBot) * 0.5;
    const h = (st.zTop - st.zBot) * 0.5;
    const wt = st.hwTop;
    const wb = st.hwBot;
    const wm = (wt + wb) * 0.52;
    // 12-point smooth rounded oval cross-section (CCW viewed from +X)
    return [
      [st.x,  0.0,       st.zTop],
      [st.x, -wt * 0.62, st.zTop - h * 0.14],
      [st.x, -wt * 0.96, zMid + h * 0.42],
      [st.x, -wm,        zMid],
      [st.x, -wb * 0.95, zMid - h * 0.44],
      [st.x, -wb * 0.62, st.zBot + h * 0.14],
      [st.x,  0.0,       st.zBot],
      [st.x,  wb * 0.62, st.zBot + h * 0.14],
      [st.x,  wb * 0.95, zMid - h * 0.44],
      [st.x,  wm,        zMid],
      [st.x,  wt * 0.96, zMid + h * 0.42],
      [st.x,  wt * 0.62, st.zTop - h * 0.14],
    ];
  };

  b.addLoftedRingsW(stations.map(makeStockRing), true, true);

  // Checkered semi-pistol-grip tactile side grip panels
  b.setMat(1);
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? 0.0156 : -0.0176;
    const y1 = side > 0 ? 0.0176 : -0.0156;
    b.addExtrudeYW([
      [-0.125,  0.004],
      [-0.174, -0.018],
      [-0.180, -0.058],
      [-0.144, -0.044],
    ], y0, y1, 0.0007);
  }

  // Thick SuperCell Rubber Recoil Pad (x = -0.418..-0.396) with traction ribs & sling stud
  const padStations = [
    { x: -0.395, zTop: -0.0042, zBot: -0.1258, hwTop: 0.0206, hwBot: 0.0200 },
    { x: -0.414, zTop: -0.0060, zBot: -0.1275, hwTop: 0.0202, hwBot: 0.0195 },
    { x: -0.418, zTop: -0.0095, zBot: -0.1235, hwTop: 0.0172, hwBot: 0.0168 },
  ];
  b.addLoftedRingsW(padStations.map(makeStockRing), true, true);

  // Horizontal shock-vent ribs along rubber buttpad face
  for (let i = 0; i < 6; i++) {
    const rz = -0.020 - i * 0.018;
    b.addChamferBoxW(-0.420, -0.415, -0.0145, 0.0145, rz - 0.0026, rz + 0.0026, 0.0008);
  }

  // Lower rear sling swivel stud
  b.setMat(2);
  b.addCylinderW([-0.345, 0, -0.108], [-0.345, 0, -0.121], 0.0038, 0.0030, 14);

  return b;
}

function buildTriggerGuard() {
  // M870 aluminum trigger-plate assembly, curved trigger guard bow, and left-side Action Bar Lock
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Trigger plate base nesting seamlessly into bottom rear of UpperReceiver
  b.addChamferBoxW(-0.094, -0.007, -0.0142, 0.0142, -0.0235, -0.0165, 0.0012);

  // Sculpted rounded Remington 870 trigger guard bow (leaves open center slot for Trigger!)
  b.addExtrudeYW([
    [-0.088, -0.020],
    [-0.068, -0.020],
    [-0.064, -0.048],
    [-0.036, -0.052],
    [-0.024, -0.038],
    [-0.020, -0.021],
    [-0.011, -0.021],
    [-0.016, -0.044],
    [-0.034, -0.059],
    [-0.069, -0.056],
    [-0.082, -0.038],
  ], -0.0072, 0.0072, 0.0015);

  // Rear safety housing web thickening behind trigger bow (cross-bolt FireSelector passes through!)
  b.addChamferBoxW(-0.086, -0.066, -0.0095, 0.0095, -0.038, -0.020, 0.0014);

  // Iconic M870 Left-Side (+Y) Action Bar Lock / Slide Release lever in front of trigger bow
  b.setMat(1);
  b.addExtrudeYW([
    [-0.022, -0.020],
    [-0.012, -0.020],
    [-0.010, -0.037],
    [-0.018, -0.039],
  ], 0.0078, 0.0132, 0.0009);

  return b;
}

function buildTrigger() {
  // Curved Remington 870 shotgun trigger pivoted cleanly at upper trigger pin [-0.054, 0, -0.022]
  const ox = -0.054, oz = -0.022;
  const b = new MeshBuilder([ox, 0, oz]);
  b.setMat(0);

  // Internal trigger pivot boss
  b.addCylinderW([ox, -0.006, oz], [ox, 0.006, oz], 0.0044, 0.0044, 16);

  // Curved steel trigger shoe sweeping down into TriggerGuard bow
  b.addExtrudeYW([
    [ox - 0.0038, oz - 0.001],
    [ox + 0.0038, oz - 0.001],
    [ox + 0.0022, oz - 0.014],
    [ox + 0.0062, oz - 0.024],
    [ox + 0.0128, oz - 0.029],
    [ox + 0.0098, oz - 0.0315],
    [ox + 0.0012, oz - 0.0255],
    [ox - 0.0042, oz - 0.014],
  ], -0.0034, 0.0034, 0.0008);

  return b;
}

function buildFireSelector() {
  // Iconic M870 Cross-Bolt Safety Push-Button behind trigger guard (x = -0.075, z = -0.029)
  const ox = -0.075, oz = -0.029;
  const b = new MeshBuilder([ox, 0, oz]);

  // Main knurled cross-bolt steel button cylinder (clearly readable on both flanks!)
  b.setMat(0);
  b.addCylinderW([ox, -0.0155, oz], [ox, 0.0155, oz], 0.0044, 0.0044, 18);

  // Left-side (+Y) red FIRE-indicator band ring
  b.setMat(1);
  b.addCylinderW([ox, 0.0102, oz], [ox, 0.0146, oz], 0.0047, 0.0047, 18);

  return b;
}

function buildLoadingGate() {
  // Pivoting M870 chrome shell-lifter spoon on bottom loading port
  // Origin EXACTLY at rear hinge [-0.006, 0, -0.016]; spoon extends forward (+X) to +0.074!
  // Positive glTF rotation.z tilts the forward (+X) end UPWARD inward into the receiver!
  const ox = -0.006, oz = -0.016;
  const b = new MeshBuilder([ox, 0, oz]);
  b.setMat(0);

  // Rear hinge knuckle cylinder
  b.addCylinderW([ox, -0.0128, oz], [ox, 0.0128, oz], 0.0026, 0.0026, 14);

  // Curved concave stamped-steel carrier spoon body (x = -0.005..+0.073)
  b.addExtrudeYW([
    [-0.005, -0.0185],
    [ 0.073, -0.0182],
    [ 0.075, -0.0148],
    [ 0.068, -0.0138],
    [ 0.004, -0.0142],
    [-0.005, -0.0135],
  ], -0.0120, 0.0120, 0.0010);

  // Raised side guide flanges cradling a 12ga shotshell as it lifts into the chamber!
  b.addChamferBoxW(0.004, 0.068,  0.0095,  0.0124, -0.0150, -0.0092, 0.0007);
  b.addChamferBoxW(0.004, 0.068, -0.0124, -0.0095, -0.0150, -0.0092, 0.0007);

  // Iconic M870 central thumb relief slot ridge accent
  b.addChamferBoxW(0.014, 0.060, -0.0055, 0.0055, -0.0192, -0.0176, 0.0005);

  return b;
}

function buildPumpForend() {
  // Iconic ribbed Remington 870 Police "Corn-Cob" Tactical Pump Forend
  // Wraps TubeMagazine at x = +0.195..+0.348 (153 mm long; at -95 mm rear stroke stops at x = +0.100,
  // maintaining 5 mm crisp mechanical clearance in front of UpperReceiver front face x = +0.095!)
  const cz = TUBE_AXIS_Z;
  const x0 = 0.195, x1 = 0.348;
  const b = new MeshBuilder([(x0 + x1) * 0.5, 0, cz]);
  b.setMat(0);

  // Hollow cylindrical/contoured core wrapping ActionBars tube sleeve (rIn = 0.0147 clears sleeve 0.0144!)
  // Open top relief channel at +Z (ang 62°..118°) clears the smoothbore 12ga barrel cleanly!
  const angStart = (116 * Math.PI) / 180;
  const angEnd = (424 * Math.PI) / 180; // 308° wrap around bottom & sides of magazine tube!

  // Smoothly flared front & rear tactical hand-stop collars
  b.addTubeSectorXW(x0, x0 + 0.014, 0.0147, 0.0238, angStart, angEnd, 24, 0, cz);
  b.addTubeSectorXW(x1 - 0.014, x1, 0.0147, 0.0232, angStart, angEnd, 24, 0, cz);

  // Main continuous structural core sleeve
  b.addTubeSectorXW(x0 + 0.013, x1 - 0.013, 0.0147, 0.0206, angStart, angEnd, 24, 0, cz);

  // 11 Deep Sculpted "Corn-Cob" Circumferential Rib Rings (unmistakable M870 silhouette!)
  const nRibs = 11;
  const ribStart = x0 + 0.018;
  const ribEnd = x1 - 0.018;
  const ribPitch = (ribEnd - ribStart) / (nRibs - 1);
  for (let i = 0; i < nRibs; i++) {
    const cx = ribStart + i * ribPitch;
    // Slight barrel-palm swell in the middle of the forend for realistic tactical ergonomics
    const swell = Math.sin((i / (nRibs - 1)) * Math.PI) * 0.0018;
    const rOuter = 0.0226 + swell;
    b.addTubeSectorXW(cx - 0.0038, cx + 0.0038, 0.0202, rOuter, angStart + 0.04, angEnd - 0.04, 24, 0, cz);
  }

  // Bottom horizontal gripping spine strip + front forend castle-nut ring
  b.setMat(1);
  b.addChamferBoxW(x0 + 0.016, x1 - 0.016, -0.0065, 0.0065, cz - 0.0252, cz - 0.0204, 0.0012);
  b.addRevolveXW([
    [x1 - 0.002, 0.0176],
    [x1 + 0.006, 0.0176],
    [x1 + 0.006, 0.0131],
    [x1 - 0.002, 0.0131],
  ], 24, 0, cz, true);

  return b;
}

function buildActionBars() {
  // Iconic M870 Twin Parallel Forged-Steel Action Bars + Forend Action Tube Sleeve!
  // Slides -0.095 m along -X together with PumpForend & BoltCarrierGroup!
  const cz = TUBE_AXIS_Z;
  const b = new MeshBuilder([0.16, 0, cz]);
  b.setMat(0);

  // Cylindrical steel action-bar tube sleeve inside PumpForend (rides smoothly on TubeMagazine!)
  b.addRevolveXW([
    [0.194, 0.0144],
    [0.346, 0.0144],
    [0.346, 0.0130],
    [0.194, 0.0130],
  ], 24, 0, cz, true);

  // Twin Parallel Heavy Steel Action Bars (Left +Y & Right -Y) linking forend tube into receiver!
  // Rear tip at x = +0.008 -> at -0.095 m stroke reaches x = -0.087 (strictly inside UpperReceiver!)
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? 0.0128 : -0.0154;
    const y1 = side > 0 ? 0.0154 : -0.0128;
    // Main longitudinal bar running straight from forend sleeve back into receiver
    b.addChamferBoxW(0.008, 0.204, y0, y1, cz - 0.0042, cz + 0.0055, 0.0006);
    // Upward cam-notch lug engaging BoltCarrierGroup slide block inside receiver
    b.addChamferBoxW(0.014, 0.056, y0 + (side > 0 ? -0.0022 : 0), y1 + (side > 0 ? 0 : 0.0022), cz + 0.0045, cz + 0.0165, 0.0007);
    // Front weld gusset joining bar smoothly to action-bar tube sleeve
    b.addChamferBoxW(0.194, 0.222, y0, y1, cz - 0.0052, cz + 0.0052, 0.0007);
  }

  // Internal cross-yoke slide block underneath BoltCarrierGroup linking left & right action bars
  b.addChamferBoxW(0.018, 0.054, -0.0130, 0.0130, cz + 0.0095, cz + 0.0175, 0.0009);

  return b;
}

function buildBoltCarrierGroup() {
  // Heavy M870 Milled-Steel Breech Bolt + Tilting Locking Block + Right-Side Extractor Claw
  // Located inside translucent UpperReceiver at x = -0.002..+0.076
  // At -0.095 m pump stroke: moves to x = -0.097..-0.019 (stays inside UpperReceiver -0.100, opens entire port!)
  const cz = BARREL_AXIS_Z;
  const b = new MeshBuilder([0.037, 0, cz]);
  b.setMat(0);

  // Main heavy rectangular/rounded-top M870 breech bolt body
  const boltProfYZ = [
    [-0.0128, cz - 0.0110],
    [ 0.0128, cz - 0.0110],
    [ 0.0132, cz + 0.0065],
    [ 0.0095, cz + 0.0125],
    [-0.0095, cz + 0.0125],
    [-0.0132, cz + 0.0065],
  ];
  b.addExtrudeXW(boltProfYZ, -0.002, 0.074);

  // Iconic M870 Top Rising Locking-Block Wedge (locks into barrel extension!)
  b.setMat(1);
  b.addExtrudeYW([
    [0.024, cz + 0.0115],
    [0.056, cz + 0.0115],
    [0.052, cz + 0.0168],
    [0.030, cz + 0.0168],
  ], -0.0085, 0.0085, 0.0008);

  // Crisp Right-Side (-Y) Spring-Loaded Steel Extractor Claw visible right through ejection port!
  b.addChamferBoxW(0.044, 0.078, -0.0148, -0.0116, cz - 0.0032, cz + 0.0038, 0.0007);
  // Extractor hook nose
  b.addChamferBoxW(0.074, 0.0795, -0.0146, -0.0095, cz - 0.0028, cz + 0.0032, 0.0005);

  // Bolt face rim & firing-pin channel detail at front (+0.074)
  b.setMat(0);
  b.addRevolveXW([
    [0.073, 0.0115],
    [0.076, 0.0115],
    [0.076, 0.0092],
    [0.073, 0.0092],
  ], 24, 0, cz, true);

  return b;
}

function buildChamberRound12ga() {
  // Chambered 2-3/4" red 12ga shotshell resting at breech (brass head & red stripe visible when bolt opens!)
  const cz = BARREL_AXIS_Z;
  const xRear = 0.076;
  const b = new MeshBuilder([xRear + 0.029, 0, cz]);
  appendShotshell12ga(b, xRear, 0, cz, 0.058, 0, 1, false);
  return b;
}

function buildFrontSightBead() {
  // Opaque CAD tactical receiver Picatinny rail + Rear Ghost-Ring Aperture Sight + Front Winged Tritium Bead!
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // 1. Low-profile tactical receiver top Picatinny rail (x = -0.082..+0.078, flush at RAIL_TOP_Z = 0.0565)
  b.addChamferBoxW(-0.084, 0.080, -0.0102, 0.0102, 0.0492, 0.0518, 0.0008);
  b.addPicatinnyRailW(-0.082, 0.078, RAIL_TOP_Z - 0.0060, 0, '+Z', 0.010);

  // 2. Protected Rear Ghost-Ring Aperture Sight mounted at rear of rail (x = -0.078..-0.050)
  const zAp = SIGHT_LINE_Z; // 0.069
  b.addChamferBoxW(-0.078, -0.050, -0.0132, 0.0132, RAIL_TOP_Z - 0.0005, RAIL_TOP_Z + 0.0068, 0.0012);
  // Protective twin side ghost-ring sight ears
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? 0.0085 : -0.0132;
    const y1 = side > 0 ? 0.0132 : -0.0085;
    b.addExtrudeYW([
      [-0.076, RAIL_TOP_Z + 0.0055],
      [-0.052, RAIL_TOP_Z + 0.0055],
      [-0.056, zAp + 0.0085],
      [-0.072, zAp + 0.0085],
    ], y0, y1, 0.0008);
  }
  // True pierced Ghost-Ring Aperture Ring centered at z = SIGHT_LINE_Z!
  b.addRevolveXW([
    [-0.068, 0.0058],
    [-0.061, 0.0058],
    [-0.061, 0.0036],
    [-0.068, 0.0036],
  ], 24, 0, zAp, true);
  // Windage adjustment knob (-Y)
  b.addCylinderW([-0.064, -0.0180, RAIL_TOP_Z + 0.0035], [-0.064, -0.0128, RAIL_TOP_Z + 0.0035], 0.0036, 0.0036, 14);

  // 3. Tactical Front Winged Sight Ramp + Glowing Phosphor Bead near 18.5" Muzzle (x = +0.514..+0.550)
  // Clamped smoothly onto Barrel_Assembly top (z = BARREL_AXIS_Z + 0.0114 = 0.0394)
  b.addRevolveXW([
    [0.518, 0.0132],
    [0.546, 0.0132],
    [0.546, 0.0112],
    [0.518, 0.0112],
  ], 24, 0, BARREL_AXIS_Z, true);
  // Sloped tactical front sight ramp pedestal
  b.addExtrudeYW([
    [0.512, BARREL_AXIS_Z + 0.0110],
    [0.548, BARREL_AXIS_Z + 0.0110],
    [0.548, zAp - 0.0075],
    [0.532, zAp - 0.0075],
  ], -0.0068, 0.0068, 0.0011);
  // Protective twin front sight wings
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? 0.0046 : -0.0076;
    const y1 = side > 0 ? 0.0076 : -0.0046;
    b.addExtrudeYW([
      [0.530, zAp - 0.0085],
      [0.548, zAp - 0.0085],
      [0.546, zAp + 0.0065],
      [0.534, zAp + 0.0065],
    ], y0, y1, 0.0007);
  }
  // Glowing tactical tritium front bead post centered at SIGHT_LINE_Z = 0.069!
  b.setMat(1);
  b.addChamferBoxW(0.537, 0.544, -0.0018, 0.0018, zAp - 0.0080, zAp + 0.0012, 0.0004);
  b.addCylinderW([0.5355, 0, zAp - 0.0005], [0.5455, 0, zAp - 0.0005], 0.0022, 0.0022, 14);

  return b;
}

function buildBarrelAssembly() {
  // Heavy 18.5" (0.470 m) Smoothbore 12-Gauge Barrel + Under-Barrel Guide Lug + Tactical Barrel-Tube Clamp
  // Origin at [BARREL_BREECH_X = 0.092, 0, BARREL_AXIS_Z = 0.028]
  const cz = BARREL_AXIS_Z;
  const b = new MeshBuilder([BARREL_BREECH_X, 0, cz]);
  b.setMat(0);

  // Thick smoothbore 12ga barrel (bore ID 18.5 mm = r 0.00925; reinforced chamber OD 28.4 mm tapering to 22.8 mm)
  b.addRevolveXW([
    [0.092, 0.0142], // Receiver barrel tenon / reinforced 3" chamber
    [0.148, 0.0142],
    [0.185, 0.0120], // Graceful M870 forcing-cone taper
    [0.240, 0.0114],
    [0.556, 0.0114], // Heavy tactical cylinder wall
    [0.562, 0.0112], // MuzzleAnchor X = 0.562
    [0.562, 0.00925], // True 18.5 mm 12-gauge bore exit!
    [0.165, 0.00925],
    [0.155, 0.0104], // 12-gauge chamber cavity (20.8 mm ID)
    [0.092, 0.0104],
  ], 32, 0, cz, true);

  // Iconic M870 Brazed Under-Barrel Magazine Guide Lug Ring (at x = 0.352..0.367, ahead of PumpForend!)
  b.addRevolveXW([
    [0.352, 0.0152],
    [0.366, 0.0152],
    [0.366, 0.0129],
    [0.352, 0.0129],
  ], 28, 0, TUBE_AXIS_Z, true);
  b.addChamferBoxW(0.353, 0.365, -0.0085, 0.0085, TUBE_AXIS_Z + 0.011, cz - 0.0095, 0.0010);

  // Heavy Tactical Front Barrel-to-Magazine-Tube Clamp (x = 0.486..0.506) with cross-bolt & sling rail
  b.addRevolveXW([
    [0.486, 0.0140],
    [0.506, 0.0140],
    [0.506, 0.0113],
    [0.486, 0.0113],
  ], 24, 0, cz, true);
  b.addRevolveXW([
    [0.486, 0.0152],
    [0.506, 0.0152],
    [0.506, 0.0128],
    [0.486, 0.0128],
  ], 24, 0, TUBE_AXIS_Z, true);
  b.addChamferBoxW(0.486, 0.506, -0.0138, 0.0138, TUBE_AXIS_Z + 0.006, cz - 0.004, 0.0012);
  // Transverse clamp bolt head
  b.addCylinderW([0.496, -0.0168, 0.0135], [0.496, 0.0168, 0.0135], 0.0032, 0.0032, 14);

  return b;
}

function buildMuzzleA2() {
  // Flush Extended Cylinder Bore Rem-Choke Crown (length 14 mm, knurled band + 4 choke notches!)
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  b.addRevolveXW([
    [0.000, 0.0112],
    [0.002, 0.0122],
    [0.0125, 0.0122],
    [0.014, 0.0112],
    [0.014, 0.00925],
    [0.000, 0.00925],
  ], 32, 0, 0, true);

  // Subtle knurled choke grip ridges
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    b.addTubeSectorXW(0.003, 0.010, 0.0121, 0.0127, a - 0.08, a + 0.08, 1, 0, 0);
  }
  return b;
}

function buildMuzzleBrake() {
  // Aggressive Toothed Stand-Off Breacher Brake (length 64 mm, OD 31 mm, 8 gas ports + 6 crown breaching teeth!)
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Rear threaded choke collar
  b.addRevolveXW([
    [0.000, 0.0118],
    [0.003, 0.0148],
    [0.014, 0.0148],
    [0.014, 0.0096],
    [0.000, 0.0096],
  ], 28, 0, 0, true);

  // Mid solid divider ring & front crown base ring
  b.addRevolveXW([
    [0.028, 0.0156],
    [0.036, 0.0156],
    [0.036, 0.0096],
    [0.028, 0.0096],
  ], 28, 0, 0, true);
  b.addRevolveXW([
    [0.050, 0.0156],
    [0.056, 0.0156],
    [0.056, 0.0098],
    [0.050, 0.0098],
  ], 28, 0, 0, true);

  // 4 thick longitudinal struts framing 8 wide-open radial gas-venting chambers (2 rows × 4 ports!)
  for (let i = 0; i < 4; i++) {
    const a = i * (Math.PI / 2) + Math.PI / 4;
    b.addTubeSectorXW(0.0135, 0.0505, 0.0098, 0.0154, a - 0.22, a + 0.22, 3, 0, 0);
  }

  // 6 Menacing Jagged Door-Breaching Stand-Off Teeth protruding from the front crown (x = 0.055..0.065)
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2;
    const da = 0.26;
    const rIn = 0.0102, rOut = 0.0156;
    // Tapered tooth block built as clean lofted ring pair
    const makeRing = (x, span) => [
      [x, rOut * Math.cos(a - span), rOut * Math.sin(a - span)],
      [x, rOut * Math.cos(a + span), rOut * Math.sin(a + span)],
      [x, rIn  * Math.cos(a + span), rIn  * Math.sin(a + span)],
      [x, rIn  * Math.cos(a - span), rIn  * Math.sin(a - span)],
    ];
    b.addLoftedRingsW([
      makeRing(0.0552, da),
      makeRing(0.0615, da * 0.72),
      makeRing(0.0650, da * 0.28),
    ], true, true);
  }

  return b;
}

function buildSuppressorShell() {
  // Iconic SilencerCo Salvo-12 Rectangular Eccentric Shotgun Suppressor (translucent CAD cutaway!)
  // Length 232 mm (x = -0.004..+0.228), width 46 mm (y = -0.023..+0.023),
  // eccentric downward profile (z = -0.044..+0.018 relative to bore axis -> clears top sight line!)
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const hw = 0.0230;
  const zTop = 0.0185;
  const zBot = -0.0445;
  const c = 0.0052;
  const wall = 0.0032;

  const makeOctRect = (w, top, bot, ch) => [
    [ w,       top - ch],
    [ w - ch,  top],
    [-w + ch,  top],
    [-w,       top - ch],
    [-w,       bot + ch],
    [-w + ch,  bot],
    [ w - ch,  bot],
    [ w,       bot + ch],
  ];

  const outerYZ = makeOctRect(hw, zTop, zBot, c);
  const innerYZ = makeOctRect(hw - wall, zTop - wall, zBot + wall, c * 0.75);

  // Rear choke-mount adapter collar + rear rectangular bulkhead
  b.addRevolveXW([
    [-0.006, 0.0138],
    [ 0.012, 0.0138],
    [ 0.012, 0.0096],
    [-0.006, 0.0096],
  ], 24, 0, 0, true);

  // Hollow rectangular Salvo-12 outer shell casing (translucent so all 7 internal baffle plates shine!)
  b.addRingExtrudeXW(outerYZ, innerYZ, 0.012, 0.222);

  // Rear & front thick rectangular endcap bulkheads pierced cleanly by the 12ga shot-wad bore!
  const boreRing8 = [];
  const rBore = 0.0102;
  for (let i = 0; i < 8; i++) {
    const p = outerYZ[i];
    const a = Math.atan2(p[1], p[0]);
    boreRing8.push([rBore * Math.cos(a), rBore * Math.sin(a)]);
  }
  b.addRingExtrudeXW(outerYZ, boreRing8, 0.006, 0.0125);
  b.addRingExtrudeXW(outerYZ, boreRing8, 0.2215, 0.230);

  // Signature external Salvo-12 twin horizontal stiffening tie-rod rails along lower flanks
  for (const side of [-1, 1]) {
    b.addCylinderW([0.008, side * (hw + 0.0014), -0.028], [0.228, side * (hw + 0.0014), -0.028], 0.0024, 0.0024, 10);
    b.addCylinderW([0.008, side * (hw + 0.0014),  0.002], [0.228, side * (hw + 0.0014),  0.002], 0.0024, 0.0024, 10);
  }

  return b;
}

function buildSuppressorBaffles() {
  // 7 Internal Rectangular Salvo-12 Baffle Plates + Twin Internal Shot-Wad Guide Rods!
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const count = 7;
  const xFirst = 0.032;
  const pitch = 0.027;
  const hw = 0.0192;
  const zTop = 0.0148;
  const zBot = -0.0408;
  const c = 0.0038;
  const rBore = 0.0100;

  const plateOuter = [
    [ hw,      zTop - c],
    [ hw - c,  zTop],
    [-hw + c,  zTop],
    [-hw,      zTop - c],
    [-hw,      zBot + c],
    [-hw + c,  zBot],
    [ hw - c,  zBot],
    [ hw,      zBot + c],
  ];
  const plateInner = plateOuter.map(([py, pz]) => {
    const a = Math.atan2(pz, py);
    return [rBore * Math.cos(a), rBore * Math.sin(a)];
  });

  // 7 heavy stepped rectangular baffle bulkheads with eccentric lower blast-expansion vents
  for (let i = 0; i < count; i++) {
    const xb = xFirst + i * pitch;
    b.addRingExtrudeXW(plateOuter, plateInner, xb, xb + 0.0048);
    // Angled gas-deflector lip under each baffle guiding expanding gas downward into lower chamber
    b.addExtrudeYW([
      [xb + 0.0045, -0.0125],
      [xb + 0.0135, -0.0260],
      [xb + 0.0105, -0.0285],
      [xb + 0.0015, -0.0150],
    ], -0.0155, 0.0155, 0.0005);
  }

  // Iconic Salvo-12 Internal Steel Shot-Wad Guide Rods preventing shot-cup petals from snagging baffles!
  for (const ang of [Math.PI * 0.25, Math.PI * 0.75, -Math.PI * 0.75, -Math.PI * 0.25]) {
    const gy = 0.0108 * Math.cos(ang);
    const gz = 0.0108 * Math.sin(ang);
    b.addCylinderW([0.016, gy, gz], [0.220, gy, gz], 0.0014, 0.0014, 8);
  }

  return b;
}

function buildShotshell12ga() {
  // Standalone 12-Gauge Fired Shotshell Prototype strictly centered at world origin (0, 0, 0)
  // 64 mm long (x = -0.032..+0.032), brass rimmed head + ribbed red polyethylene hull + hollow mouth
  const b = new MeshBuilder([0, 0, 0]);
  appendShotshell12ga(b, -0.032, 0, 0, 0.064, 0, 1, true);
  return b;
}

// ============================================================================
// Studio Lighting & Verification Renders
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

  addArea('KeyLight',  [0.25, -1.25, 0.65],  [0.08, 0.0, 0.01], 48, 0.95, [0.92, 0.97, 1.0]);
  addArea('RimTop',    [-0.10, 0.45, 1.00],  [0.08, 0.0, 0.01], 36, 1.15, [0.45, 1.0, 0.78]);
  addArea('FillLeft',  [0.10, 1.15, 0.35],   [0.08, 0.0, 0.01], 28, 0.85, [0.85, 0.92, 1.0]);
  addArea('BackRim',   [0.95, -0.55, 0.25],  [0.28, 0.0, 0.01], 24, 0.55, [1.0, 0.78, 0.48]);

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
const glbPath = opts.glbPath || 'web/firearms/m870/model.glb';
const renderDir = opts.renderDir || null;

await ba.session.reset({ width: 1280, height: 720, fps: 24 });

const mats = createMaterials();

// Translucent CAD cutaway shells
const upperObj = await commitMesh('UpperReceiver', buildUpperReceiver(), [0, 0, 0], [mats.translucentShell], { smooth: true, edgeSplitAngleDeg: 32 });
const tubeObj = await commitMesh('TubeMagazine', buildTubeMagazine(), [0, 0, 0], [mats.translucentShell], { smooth: true, edgeSplitAngleDeg: 32 });

// Opaque CAD exterior chassis
const stockObj = await commitMesh('Stock_Shotgun', buildStockShotgun(), [0, 0, 0], [mats.polymer, mats.rubber, mats.steelDark], { smooth: true, edgeSplitAngleDeg: 36 });
const sightObj = await commitMesh('FrontSight_Bead', buildFrontSightBead(), [0, 0, 0], [mats.steelDark, mats.phosphorAccent], { smooth: false });
const tgObj = await commitMesh('TriggerGuard', buildTriggerGuard(), [0, 0, 0], [mats.gunmetal, mats.steelDark], { smooth: true, edgeSplitAngleDeg: 34 });

// Dynamic barrel & muzzle hierarchy
const barrelObj = await commitMesh('Barrel_Assembly', buildBarrelAssembly(), [BARREL_BREECH_X, 0, BARREL_AXIS_Z], [mats.steelDark], { smooth: true, edgeSplitAngleDeg: 32 });

const muzzleAnchor = createEmpty('MuzzleAnchor', [MUZZLE_ANCHOR_X, 0, BARREL_AXIS_Z]);
const attachToMuzzle = (obj, loc = [0, 0, 0]) => {
  obj.parent = muzzleAnchor;
  obj.matrix_parent_inverse = Matrix.Identity(4);
  obj.location = loc;
  return obj;
};

const muzzleA2 = attachToMuzzle(await commitMesh('Muzzle_A2', buildMuzzleA2(), [0, 0, 0], [mats.steelDark], { smooth: true, edgeSplitAngleDeg: 32 }));
const muzzleBrake = attachToMuzzle(await commitMesh('Muzzle_Brake', buildMuzzleBrake(), [0, 0, 0], [mats.steelDark], { smooth: false }));
const suppShell = attachToMuzzle(await commitMesh('Muzzle_Suppressor_Shell', buildSuppressorShell(), [0, 0, 0], [mats.translucentShell], { smooth: false }));
const suppBaffles = attachToMuzzle(await commitMesh('Muzzle_Suppressor_Baffles', buildSuppressorBaffles(), [0, 0, 0], [mats.amberMech], { smooth: false }));
const muzzleTip = createEmpty('MuzzleTip', [CHOKE_LENGTH, 0, 0], muzzleAnchor);

// Articulated internals & controls
const pumpObj = await commitMesh('PumpForend', buildPumpForend(), [0.2715, 0, TUBE_AXIS_Z], [mats.polymer, mats.steelDark], { smooth: true, edgeSplitAngleDeg: 34 });
const barsObj = await commitMesh('ActionBars', buildActionBars(), [0.16, 0, TUBE_AXIS_Z], [mats.amberMech], { smooth: false });
const boltObj = await commitMesh('BoltCarrierGroup', buildBoltCarrierGroup(), [0.037, 0, BARREL_AXIS_Z], [mats.amberMech, mats.chrome], { smooth: true, edgeSplitAngleDeg: 32 });
const gateObj = await commitMesh('LoadingGate', buildLoadingGate(), [-0.006, 0, -0.016], [mats.chrome], { smooth: false });
const shellsObj = await commitMesh('TubeShells', buildTubeShells(), [0.26, 0, TUBE_AXIS_Z], [mats.brass, mats.redHull], { smooth: true, edgeSplitAngleDeg: 34 });
const springObj = await commitMesh('BufferSpring', buildBufferSpring(), [0.412, 0, TUBE_AXIS_Z], [mats.amberMech], { smooth: true, edgeSplitAngleDeg: 45 });
const trigObj = await commitMesh('Trigger', buildTrigger(), [-0.054, 0, -0.022], [mats.amberMech], { smooth: false });
const selObj = await commitMesh('FireSelector', buildFireSelector(), [-0.075, 0, -0.029], [mats.steelDark, mats.redHull], { smooth: true, edgeSplitAngleDeg: 32 });
const chRoundObj = await commitMesh('ChamberRound_12ga', buildChamberRound12ga(), [0.076 + 0.029, 0, BARREL_AXIS_Z], [mats.brass, mats.redHull], { smooth: true, edgeSplitAngleDeg: 34 });

const ejectionAnchor = createEmpty('EjectionPortAnchor', [0.042, -0.024, BARREL_AXIS_Z]);
const shellProtoObj = await commitMesh('Shotshell_12ga', buildShotshell12ga(), [0, 0, 0], [mats.brass, mats.redHull], { smooth: true, edgeSplitAngleDeg: 34 });

C.view_layer.update();

// Optional multi-angle visual verification contact sheets
const renders = {};
if (renderDir) {
  setupStudioLighting();

  // Sheet 1: Full-Shotgun 6-Angle Inspection Sheet (Cylinder Bore Choke attached)
  setVisibility(['Muzzle_Brake', 'Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles', 'Shotshell_12ga'], false);
  C.view_layer.update();

  const sheet1Path = `${renderDir}/m870_overview_sheet.png`;
  await ba.render.contact_sheet({
    path: sheet1Path,
    preset: 'eevee_fast',
    cols: 3,
    tile_width: 512,
    tile_height: 340,
    title: 'Remington M870 12ga — 6-Angle Articulated CAD Verification',
    views: [
      { label: 'Right / Ejection Side',  location: [0.08, -1.52, 0.00],  target: [0.08, 0.0, -0.02], lens: 50 },
      { label: 'Left Side',              location: [0.08,  1.52, 0.00],  target: [0.08, 0.0, -0.02], lens: 50 },
      { label: 'Front 3/4 Tactical',     location: [1.02, -1.12, 0.28],  target: [0.08, 0.0, -0.01], lens: 50 },
      { label: 'Rear 3/4 Tactical',      location: [-0.82, -0.86, 0.24], target: [0.06, 0.0, -0.01], lens: 50 },
      { label: 'Receiver & Tube Cutaway',location: [0.16, -0.52, 0.07],  target: [0.16, 0.0, 0.01],  lens: 55 },
      { label: 'Shooter POV (Ghost Ring)',location: [-0.36, 0.00, 0.071], target: [0.54, 0.0, 0.069], lens: 52, clip_start: 0.02 },
    ],
  });
  renders.overviewSheet = sheet1Path;

  // Sheet 2: Pump Rearward Stroke, Loading Gate, Breacher Brake, Salvo-12 Suppressor, X-Ray & 12ga Shell Macro
  const tilePaths = [];

  // Tile A: Pump Rearward Stroke (-95 mm PumpForend, ActionBars, BoltCarrierGroup) + LoadingGate flipped inward
  pumpObj.location = [0.2715 - PUMP_TRAVEL_M, 0, TUBE_AXIS_Z];
  barsObj.location = [0.16 - PUMP_TRAVEL_M, 0, TUBE_AXIS_Z];
  boltObj.location = [0.037 - PUMP_TRAVEL_M, 0, BARREL_AXIS_Z];
  gateObj.rotation_euler = [0, -0.42, 0]; // Blender -Y rotation tilts +X nose upward (+Z)!
  C.view_layer.update();
  const pPump = `${renderDir}/_tile_pump_stroke.png`;
  await ba.render.frame({
    path: pPump, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.14, -0.56, 0.06], target: [0.14, 0.0, 0.005], lens: 55, clip_start: 0.01 },
  });
  tilePaths.push({ path: pPump, label: 'Pump Rearward (-95mm) + Gate Up' });

  // Restore exact rest pose
  pumpObj.location = [0.2715, 0, TUBE_AXIS_Z];
  barsObj.location = [0.16, 0, TUBE_AXIS_Z];
  boltObj.location = [0.037, 0, BARREL_AXIS_Z];
  gateObj.rotation_euler = [0, 0, 0];
  C.view_layer.update();

  // Tile B: Bottom-Right Underside View (LoadingGate, TriggerGuard, Cross-Bolt Safety, Corn-Cob Forend)
  const pBottom = `${renderDir}/_tile_bottom_gate.png`;
  await ba.render.frame({
    path: pBottom, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.02, -0.34, -0.22], target: [0.03, 0.0, -0.01], lens: 58, clip_start: 0.01 },
  });
  tilePaths.push({ path: pBottom, label: 'Bottom Loading Gate & Trigger' });

  // Tile C: Toothed Stand-Off Breacher Brake Close-Up
  setVisibility(['Muzzle_A2'], false);
  setVisibility(['Muzzle_Brake'], true);
  const pBrake = `${renderDir}/_tile_breacher_brake.png`;
  await ba.render.frame({
    path: pBrake, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.70, -0.20, 0.08], target: [0.585, 0.0, 0.024], lens: 62, clip_start: 0.01 },
  });
  tilePaths.push({ path: pBrake, label: 'Muzzle: Toothed Breacher Brake' });

  // Tile D: Salvo-12 Rectangular Shotgun Suppressor (Translucent Shell + 7 Internal Baffle Plates!)
  setVisibility(['Muzzle_Brake'], false);
  setVisibility(['Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles'], true);
  const pSupp = `${renderDir}/_tile_salvo12.png`;
  await ba.render.frame({
    path: pSupp, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.80, -0.44, 0.11], target: [0.66, 0.0, 0.012], lens: 56, clip_start: 0.01 },
  });
  tilePaths.push({ path: pSupp, label: 'Salvo-12 Rectangular + 7 Baffles' });

  // Tile E: Internal X-Ray (UpperReceiver & TubeMagazine hidden -> Bolt, ActionBars, TubeShells, Spring!)
  setVisibility(['Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles'], false);
  setVisibility(['Muzzle_A2'], true);
  setVisibility(['UpperReceiver', 'TubeMagazine'], false);
  const pXray = `${renderDir}/_tile_xray.png`;
  await ba.render.frame({
    path: pXray, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.22, -0.68, 0.09], target: [0.22, 0.0, 0.008], lens: 54, clip_start: 0.01 },
  });
  tilePaths.push({ path: pXray, label: 'Internals X-Ray (Bars/Shells/Spring)' });
  setVisibility(['UpperReceiver', 'TubeMagazine'], true);

  // Tile F: Isolated 12ga Ribbed Red Shotshell Macro (Origin 0,0,0)
  setVisibility(EXPORT_OBJECTS, false);
  setVisibility(['Shotshell_12ga'], true);
  const pShell = `${renderDir}/_tile_shotshell.png`;
  await ba.render.frame({
    path: pShell, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.085, -0.125, 0.045], target: [0.0, 0.0, 0.0], lens: 76, clip_start: 0.005 },
  });
  tilePaths.push({ path: pShell, label: 'Shotshell_12ga Macro (Origin)' });

  const sheet2Path = `${renderDir}/m870_details_sheet.png`;
  await ba.render.contact_sheet({
    path: sheet2Path,
    images: tilePaths.map(t => t.path),
    labels: tilePaths.map(t => t.label),
    cols: 3,
    tile_width: 512,
    tile_height: 360,
    title: 'Remington M870 12ga — Pump Stroke, Loading Gate, Breacher, Salvo-12 & 12ga Hull',
  });
  renders.detailsSheet = sheet2Path;

  // Restore ALL 24 objects visible & in exact neutral rest pose before GLB export!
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
  exportedNodes: EXPORT_OBJECTS,
  overallLengthM: 0.562 - (-0.418),
  barrel_axis_z: BARREL_AXIS_Z,
  tube_axis_z: TUBE_AXIS_Z,
  anchors_blender: {
    Barrel_Assembly: [BARREL_BREECH_X, 0, BARREL_AXIS_Z],
    MuzzleAnchor: [MUZZLE_ANCHOR_X, 0, BARREL_AXIS_Z],
    MuzzleTip_world: [MUZZLE_ANCHOR_X + CHOKE_LENGTH, 0, BARREL_AXIS_Z],
    EjectionPortAnchor: [0.042, -0.024, BARREL_AXIS_Z],
    PumpForend: [0.2715, 0, TUBE_AXIS_Z],
    ActionBars: [0.16, 0, TUBE_AXIS_Z],
    BoltCarrierGroup: [0.037, 0, BARREL_AXIS_Z],
    LoadingGate_hinge: [-0.006, 0, -0.016],
    BufferSpring: [0.412, 0, TUBE_AXIS_Z],
    Trigger_pin: [-0.054, 0, -0.022],
    FireSelector_axis: [-0.075, 0, -0.029],
  },
  renders,
  exportInfo,
};
