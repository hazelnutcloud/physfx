/**
 * Articulated 3D M4A1 (5.56x45mm NATO) Procedural CAD Asset Generator
 * Target runtime: Baku (headless Blender 5.3 Psychoscript)
 *
 * Coordinate Contract (Blender -> glTF Y-up):
 *   Scale: 1.0 = 1.0 m (14.5" M4A1 + A2 = 0.848 m)
 *   +X = muzzle, -X = buttstock
 *   +Z = top rail/optic (-> +Y in glTF), -Z = magazine (-> -Y in glTF)
 *   -Y = right / ejection port side (-> +Z in glTF, facing default Three.js camera)
 *   +Y = left / bolt catch & primary selector side (-> -Z in glTF)
 *
 * Usage via Baku CLI:
 *   ba --session m4a1-build script --root /path/to/repo web/firearms/m4a1/build_m4a1.js \
 *     --params '{"exportGlb":true,"glbPath":"web/firearms/m4a1/model.glb"}'
 */

const BARREL_AXIS_Z = 0.024;        // Bore, BCG, and BufferTube collinear centerline
const RAIL_TOP_Z = 0.055;           // MIL-STD-1913 top rail plane (31 mm over bore)
const BARREL_BREECH_X = 0.072;      // Barrel_Assembly origin (14.5" = 0.368 m -> tip at +0.440)
const MUZZLE_ANCHOR_X = 0.440;      // MuzzleAnchor world X
const A2_LENGTH = 0.048;            // MuzzleTip local X under MuzzleAnchor
const BUFFER_REAR_INNER_X = -0.290; // BufferSpring origin (rear inner wall of BufferTube)
const BUFFER_SPRING_LEN = 0.1955;   // 0.45 * 0.1955 = 0.088 m exact BCG/buffer stroke

const EXPORT_OBJECTS = [
  // Exterior opaque CAD shell
  'LowerReceiver',
  'Handguard_RIS',
  'Stock_SOPMOD',
  'PistolGrip_A2',
  'Optic_Holo',
  'FrontSight_GasBlock',
  'GasTube',
  // Translucent CAD cutaway shells
  'UpperReceiver',
  'BufferTube',
  'Muzzle_Suppressor_Shell',
  // Dynamic barrel & muzzle hierarchy
  'Barrel_Assembly',
  'MuzzleAnchor',
  'Muzzle_A2',
  'Muzzle_Brake',
  'Muzzle_Suppressor_Baffles',
  'MuzzleTip',
  // Articulated animated mechanics
  'BoltCarrierGroup',
  'BufferWeight',
  'BufferSpring',
  'ChargingHandle',
  'EjectionPortCover',
  'Trigger',
  'FireSelector',
  'BoltCatch',
  'Magazine_STANAG',
  'ChamberRound_556',
  // Anchors & brass prototype
  'EjectionPortAnchor',
  'BrassCasing_556',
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

  /**
   * Seamless single-piece extruded annular solid along X between outerYZ and innerYZ rings
   * of equal length N (both CCW in YZ). Produces 100% manifold pure-quad CAD topology with
   * a true circular/polygonal pierced bore!
   */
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
      // Outer wall (+radial normal)
      this.addQuad(o0[k], o0[j], o1[j], o1[k]);
      // Inner bore wall (-radial normal)
      this.addQuad(i0[j], i0[k], i1[k], i1[j]);
      // Front cap at bx (+X normal): outer CCW -> inner
      this.addQuad(o1[k], o1[j], i1[j], i1[k]);
      // Rear cap at ax (-X normal)
      this.addQuad(o0[j], o0[k], i0[k], i0[j]);
    }
    return this;
  }

  addExtrudeZW(rawPts, z0, z1) {
    const az = Math.min(z0, z1), bz = Math.max(z0, z1);
    let pts = rawPts.map(p => [p[0], p[1]]);
    if (polySignedArea2D(pts) < 0) pts.reverse();
    const n = pts.length;
    const tris = triangulateCCW(pts);

    const r0 = pts.map(p => this.addVertW(p[0], p[1], az));
    const r1 = pts.map(p => this.addVertW(p[0], p[1], bz));

    for (const [a, b, c] of tris) this.addTri(r0[a], r0[c], r0[b]);
    for (const [a, b, c] of tris) this.addTri(r1[a], r1[b], r1[c]);
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      this.addQuad(r0[i], r0[j], r1[j], r1[i]);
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
    const hNeck = 0.0020;
    const hMid = 0.0040;
    const hTop = 0.0062;
    const slotBase = 0.0034;

    const mapYZ = (u, v) => {
      if (orient === '+Z') return [centerCross + u, basePos + v];
      if (orient === '-Z') return [centerCross - u, basePos - v];
      if (orient === '+Y') return [basePos + v, centerCross - u];
      if (orient === '-Y') return [basePos - v, centerCross + u];
      return [centerCross + u, basePos + v];
    };

    // Continuous recessed rail spine
    const spineYZ = [
      mapYZ(-neckHalf, 0),
      mapYZ(neckHalf, 0),
      mapYZ(neckHalf, hNeck),
      mapYZ(wideHalf * 0.92, slotBase),
      mapYZ(-wideHalf * 0.92, slotBase),
      mapYZ(-neckHalf, hNeck),
    ];
    this.addExtrudeXW(spineYZ, x0, x1);

    // Machined dovetail recoil lugs (slight 0.15 mm micro-seat into spine so zero shared edges!)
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

  // Watertight open-arc cylindrical sector (must have ang1 - ang0 < 2*PI; use addRevolveXW for full rings!)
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
      metallic: 0.15,
      roughness: 0.58,
    }),
    steelDark: makeMaterial('CAD_Steel_Dark', {
      color: [0.09, 0.115, 0.14, 1.0],
      metallic: 0.88,
      roughness: 0.28,
    }),
    stainless: makeMaterial('CAD_Stainless', {
      color: [0.42, 0.48, 0.52, 1.0],
      metallic: 0.92,
      roughness: 0.22,
    }),
    translucentShell: makeMaterial('CAD_Cutaway_Glass', {
      color: [0.07, 0.26, 0.22, 1.0],
      metallic: 0.25,
      roughness: 0.22,
      alpha: 0.34,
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
      roughness: 0.3,
      emissionColor: [0.22, 0.95, 0.61, 1.0],
      emissionStrength: 0.45,
    }),
    brass: makeMaterial('CAD_Brass_556', {
      color: [0.88, 0.66, 0.22, 1.0],
      metallic: 0.94,
      roughness: 0.20,
      emissionColor: [0.85, 0.60, 0.15, 1.0],
      emissionStrength: 0.25,
    }),
    copper: makeMaterial('CAD_Copper_FMJ', {
      color: [0.82, 0.36, 0.16, 1.0],
      metallic: 0.92,
      roughness: 0.24,
      emissionColor: [0.85, 0.35, 0.12, 1.0],
      emissionStrength: 0.25,
    }),
    opticGlass: makeMaterial('CAD_Optic_Lens', {
      color: [0.12, 0.88, 0.58, 1.0],
      metallic: 0.1,
      roughness: 0.08,
      alpha: 0.28,
      emissionColor: [0.22, 0.95, 0.61, 1.0],
      emissionStrength: 0.35,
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
// Part Builders (All 28 Articulated M4A1 Nodes — Zero Non-Manifold Edges!)
// ============================================================================

function buildUpperReceiver() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const xRear = -0.092, xFront = 0.106;
  const xPort0 = -0.018, xPort1 = 0.062;
  const rIn = 0.0132, rOut = 0.0168;
  const cz = BARREL_AXIS_Z;
  const eps = 0.00025; // prevents exact-coordinate vertex welding between independent sub-solids

  // Continuous left (+Y) & top arch wrapping bolt carrier bore across FULL upper length!
  // Right (-Y) arch exists behind port (xRear..xPort0) and ahead of port (xPort1..xFront)
  b.addTubeSectorXW(xRear, xFront, rIn, rOut, -0.58, Math.PI - 0.52, 16, 0, cz);
  // Right (-Y) closing wall segments behind & ahead of ejection port (micro-offset in angle to avoid shared-edge weld)
  b.addTubeSectorXW(xRear, xPort0, rIn + eps, rOut - eps, Math.PI - 0.56, Math.PI + 0.58, 8, 0, cz);
  b.addTubeSectorXW(xPort1, xFront, rIn + eps, rOut - eps, Math.PI - 0.56, Math.PI + 0.58, 8, 0, cz);

  // Continuous left (+Y) forged lower skirt flush to z = 0.000
  b.addBoxW(xRear + eps, xFront - eps, 0.0114, 0.0164, 0.0000, 0.0175);
  // Right (-Y) forged lower skirts behind, below, and ahead of ejection port
  b.addBoxW(xRear + eps, xPort0 - eps, -0.0164, -0.0114, 0.0000, 0.0175);
  b.addBoxW(xPort1 + eps, xFront - eps, -0.0164, -0.0114, 0.0000, 0.0175);
  // Lower dust-cover lip running under ejection port
  b.addBoxW(xPort0 - 0.0006, xPort1 + 0.0006, -0.0167, -0.0117, 0.0000, 0.0145);

  // Continuous top flat-top rail deck walls flanking the internal charging-handle/gas-key channel
  b.addBoxW(xRear + 0.0005, xFront - 0.0005, -0.0124, -0.0068, 0.0358, 0.0490);
  b.addBoxW(xRear + 0.0005, xFront - 0.0005, 0.0068, 0.0124, 0.0358, 0.0490);
  b.addBoxW(xRear + 0.0003, xFront - 0.0003, -0.0114, 0.0114, 0.0472, 0.0492);

  // Dust cover hinge lugs at front & rear of ejection port (-Y, z = 0.0145)
  b.addChamferBoxW(xPort0 - 0.0055, xPort0 - 0.0003, -0.0202, -0.0155, 0.0120, 0.0170, 0.0008);
  b.addChamferBoxW(xPort1 + 0.0003, xPort1 + 0.0055, -0.0202, -0.0155, 0.0120, 0.0170, 0.0008);

  // Flat-top MIL-STD-1913 Picatinny rail flush at RAIL_TOP_Z = 0.055
  b.addPicatinnyRailW(-0.088, 0.104, RAIL_TOP_Z - 0.0062, 0, '+Z', 0.010);

  // Iconic Triangular M4A1 Brass Deflector behind ejection port (-Y side, stays outside bore!)
  b.addExtrudeZW([
    [-0.042, -0.0158],
    [-0.0185, -0.0158],
    [-0.0255, -0.0282],
    [-0.0365, -0.0258],
  ], 0.0142, 0.0338);

  // Forward Assist Housing + Plunger on rear right (-Y flank, stays strictly OUTSIDE bolt bore!)
  b.addCylinderW([-0.080, -0.0270, 0.0165], [-0.044, -0.0162, 0.0195], 0.0058, 0.0068, 18);
  b.addCylinderW([-0.087, -0.0290, 0.0159], [-0.0795, -0.0268, 0.0166], 0.0069, 0.0069, 18);

  // Left-side (+Y) forged cam-pin clearance bulge
  b.addChamferBoxW(0.018, 0.064, 0.0148, 0.0196, 0.024, 0.039, 0.0022);

  // Front barrel-nut threaded collar nose
  b.addRevolveXW([
    [0.0965, 0.0182],
    [0.1062, 0.0182],
    [0.1062, 0.0134],
    [0.0965, 0.0134],
  ], 28, 0, cz, true);

  return b;
}

function buildBufferTube() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);
  const cz = BARREL_AXIS_Z;

  // Hollow cylindrical carbine/A5 receiver extension tube
  // Outer: x = -0.295..-0.092 (OD 29.6 mm), Inner cavity: x = -0.290..-0.092 (ID 25.4 mm)
  b.addRevolveXW([
    [-0.295, 0.0134],
    [-0.293, 0.0148],
    [-0.092, 0.0148],
    [-0.092, 0.0127],
    [-0.290, 0.0127],
    [-0.290, 0.0008],
    [-0.295, 0.0008],
  ], 32, 0, cz, true);
  // Solid rear center plug (slightly longer/wider inside rear cap wall -> zero shared boundary!)
  b.addCylinderW([-0.2952, 0, cz], [-0.2898, 0, cz], 0.0014, 0.0014, 12);

  // Receiver Endplate (x = -0.0942..-0.0902)
  b.addExtrudeXW([
    [-0.0155, 0.002],
    [0.0155, 0.002],
    [0.0168, 0.024],
    [0.0140, 0.040],
    [-0.0140, 0.040],
    [-0.0168, 0.024],
  ], -0.0942, -0.0902);

  // Crenellated Castle Nut (rIn = 0.0146 overlaps tube slightly so zero shared edge weld!)
  b.addRevolveXW([
    [-0.1042, 0.0166],
    [-0.1032, 0.0176],
    [-0.0945, 0.0176],
    [-0.0945, 0.0146],
    [-0.1042, 0.0146],
  ], 24, 0, cz, true);
  for (let i = 0; i < 4; i++) {
    const a = i * (Math.PI / 2) + Math.PI / 4;
    b.addTubeSectorXW(-0.1034, -0.0950, 0.0172, 0.0184, a - 0.14, a + 0.14, 2, 0, cz);
  }

  // Lower 6-position stock locking rail fin (single watertight polygon in XZ with 6 crisp notches!)
  const finTop = cz - 0.0132;
  const finBot = cz - 0.0218;
  const finNotch = finBot + 0.0034;
  const finXZ = [[-0.286, finTop], [-0.114, finTop], [-0.114, finBot]];
  const holes = 6;
  const xH0 = -0.276, xH1 = -0.132;
  const step = (xH1 - xH0) / holes;
  for (let i = holes - 1; i >= 0; i--) {
    const n1 = xH0 + i * step + 0.009;
    const n0 = xH0 + i * step;
    finXZ.push([n1, finBot], [n1, finNotch], [n0, finNotch], [n0, finBot]);
  }
  finXZ.push([-0.286, finBot]);
  b.addExtrudeYW(finXZ, -0.0052, 0.0052, 0.0006);

  return b;
}

function buildLowerReceiver() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // 1. Rear Buffer-Tube Receiver Extension Tower (x = -0.092..-0.072, wraps BufferTube)
  b.addTubeSectorXW(-0.092, -0.072, 0.0147, 0.0186, -0.5, Math.PI + 0.5, 20, 0, BARREL_AXIS_Z);
  // Sculpted tapered rear neck blending tower down to pistol grip tang
  b.addExtrudeYW([
    [-0.092, 0.019],
    [-0.0715, 0.019],
    [-0.0715, -0.0365],
    [-0.0885, -0.0345],
    [-0.092, -0.016],
  ], -0.0156, 0.0156, 0.0012);

  // 2. Forged Fire-Control Pocket Walls (x = -0.072..+0.022) leaving hollow center for Trigger!
  const fcProfileXZ = [
    [-0.072, 0.000],
    [0.0215, 0.000],
    [0.0215, -0.047],
    [0.012, -0.042],
    [-0.046, -0.042],
    [-0.072, -0.036],
  ];
  b.addExtrudeYW(fcProfileXZ, 0.0094, 0.0153, 0.0012);
  b.addExtrudeYW(fcProfileXZ, -0.0153, -0.0094, 0.0012);
  // Raised forged side-panel reinforcement border around selector/trigger markings
  b.addChamferBoxW(-0.068, 0.016, 0.0146, 0.0164, -0.037, -0.003, 0.0012);
  b.addChamferBoxW(-0.068, 0.016, -0.0164, -0.0146, -0.037, -0.003, 0.0012);
  // Bottom floor behind & ahead of open trigger slot (x = -0.028..-0.002 stays open for Trigger!)
  b.addBoxW(-0.0715, -0.0285, -0.0138, 0.0138, -0.0418, -0.0338);
  b.addBoxW(-0.0015, 0.0205, -0.0138, 0.0138, -0.0418, -0.0338);

  // 3. Hollow Magwell (open shaft x = +0.024..+0.090, y = -0.0118..+0.0118)
  const magWallXZ = [
    [0.0195, 0.000],
    [0.096, 0.000],
    [0.1045, -0.0065],
    [0.094, -0.056],
    [0.096, -0.064],
    [0.0185, -0.064],
    [0.0195, -0.054],
  ];
  b.addExtrudeYW(magWallXZ, 0.0118, 0.0168, 0.0012);
  b.addExtrudeYW(magWallXZ, -0.0168, -0.0118, 0.0012);
  // Front & rear magwell walls (slight Y inset inside side walls so ZERO shared boundary edges!)
  b.addExtrudeYW([
    [0.090, -0.0004],
    [0.1038, -0.0068],
    [0.0946, -0.0636],
    [0.090, -0.0636],
  ], -0.0148, 0.0148, 0.0010);
  b.addBoxW(0.0198, 0.0240, -0.0148, 0.0148, -0.0636, -0.0004);

  // Front magwell tactical gripping serrations (4 horizontal ribs)
  for (let i = 0; i < 4; i++) {
    const gz = -0.018 - i * 0.0095;
    const gx = 0.101 - i * 0.0016;
    b.addChamferBoxW(gx - 0.0022, gx + 0.0012, -0.0115, 0.0115, gz - 0.0022, gz + 0.0022, 0.0007);
  }

  // Seamless single-piece beveled bottom flared magwell lip (annular ring extruded along Z -> ZERO nm edges!)
  const magLipOut = [
    [0.0165, -0.0188], [0.0975, -0.0188], [0.0975, 0.0188], [0.0165, 0.0188],
  ];
  const magLipIn = [
    [0.0242, -0.0116], [0.0898, -0.0116], [0.0898, 0.0116], [0.0242, 0.0116],
  ];
  // Build as 4 clean non-touching chamfered trim bars with micro-overlap into walls
  b.addChamferBoxW(0.0168, 0.0972, 0.0119, 0.0186, -0.0644, -0.0582, 0.0012);
  b.addChamferBoxW(0.0168, 0.0972, -0.0186, -0.0119, -0.0644, -0.0582, 0.0012);
  b.addChamferBoxW(0.0902, 0.0976, -0.0178, 0.0178, -0.0642, -0.0584, 0.0011);
  b.addChamferBoxW(0.0164, 0.0238, -0.0178, 0.0178, -0.0642, -0.0584, 0.0011);

  // 4. Forged Side Fence & Mag Release Guard on Right Side (-Y)
  b.addChamferBoxW(0.014, 0.054, -0.0198, -0.0156, -0.012, -0.007, 0.0010);
  b.addChamferBoxW(0.014, 0.054, -0.0198, -0.0156, -0.029, -0.024, 0.0010);
  b.setMat(1);
  b.addChamferBoxW(0.024, 0.042, -0.0214, -0.0158, -0.0225, -0.0135, 0.0020);
  // Left-side (+Y) Bolt Catch Protective Fence & Mag Catch Bar
  b.setMat(0);
  b.addChamferBoxW(0.006, 0.022, 0.0154, 0.0194, -0.018, -0.0135, 0.0008);
  b.addChamferBoxW(0.024, 0.044, 0.0156, 0.0184, -0.0215, -0.0150, 0.0008);

  // 5. Enhanced Tactical Trigger Guard Loop
  b.addExtrudeYW([
    [-0.0485, -0.0395],
    [-0.0395, -0.0395],
    [-0.0350, -0.0612],
    [0.0120, -0.0612],
    [0.0160, -0.0475],
    [0.0220, -0.0505],
    [0.0160, -0.0672],
    [-0.0415, -0.0672],
  ], -0.0064, 0.0064, 0.0014);

  // 6. Front Pivot Pin Ears & Takedown/Trigger/Hammer Pins
  b.addCylinderW([0.098, -0.0166, -0.004], [0.098, 0.0166, -0.004], 0.0072, 0.0072, 20);
  b.setMat(1);
  b.addCylinderW([-0.078, -0.0176, -0.004], [-0.078, 0.0176, -0.004], 0.0042, 0.0042, 16);
  b.addCylinderW([0.098, -0.0182, -0.004], [0.098, 0.0182, -0.004], 0.0042, 0.0042, 16);
  b.addCylinderW([-0.015, -0.0170, -0.024], [-0.015, 0.0170, -0.024], 0.0022, 0.0022, 12);
  b.addCylinderW([0.003, -0.0170, -0.018], [0.003, 0.0170, -0.018], 0.0022, 0.0022, 12);

  // 7. Rear Pistol Grip Mounting Tang
  b.setMat(0);
  b.addExtrudeYW([
    [-0.088, -0.034],
    [-0.046, -0.040],
    [-0.056, -0.054],
    [-0.082, -0.050],
  ], -0.0110, 0.0110, 0.0012);

  return b;
}

function buildHandguardRIS() {
  const b = new MeshBuilder([0, 0, 0]);
  const cz = BARREL_AXIS_Z;
  b.setMat(1);

  // 1. Tapered Delta Ring & Barrel Nut Assembly (x = +0.104..+0.122)
  b.addRevolveXW([
    [0.104, 0.0245],
    [0.107, 0.0252],
    [0.119, 0.0228],
    [0.122, 0.0218],
    [0.122, 0.0152],
    [0.104, 0.0152],
  ], 32, 0, cz, true);

  // 2. Front Handguard Retaining Cap (x = +0.276..+0.282)
  b.addRevolveXW([
    [0.276, 0.0235],
    [0.282, 0.0235],
    [0.282, 0.0115],
    [0.276, 0.0115],
  ], 32, 0, cz, true);

  // 3. KAC M4 RAS 7" Quad-Rail Cage (x = +0.122..+0.276)
  b.setMat(0);
  const x0 = 0.122, x1 = 0.276;
  const rIn = 0.0172, rOut = 0.0224;

  // Front & rear full closed collar rings (using addRevolveXW -> 0 degenerate tris & 0 non-manifold edges!)
  b.addRevolveXW([
    [x0 + 0.0002, rOut],
    [x0 + 0.0122, rOut],
    [x0 + 0.0122, rIn],
    [x0 + 0.0002, rIn],
  ], 28, 0, cz, true);
  b.addRevolveXW([
    [x1 - 0.0122, rOut],
    [x1 - 0.0002, rOut],
    [x1 - 0.0002, rIn],
    [x1 - 0.0122, rIn],
  ], 28, 0, cz, true);

  // 4 Longitudinal Rail Spine Beams at 0 (+Y), 90 (+Z), 180 (-Y), 270 (-Z)
  // Micro-inset slightly in rIn/rOut so they overlap collar interiors without sharing exact vertices!
  const cardAngles = [0, Math.PI * 0.5, Math.PI, Math.PI * 1.5];
  for (const ca of cardAngles) {
    b.addTubeSectorXW(x0 + 0.0115, x1 - 0.0115, rIn + 0.0003, rOut - 0.0002, ca - 0.36, ca + 0.36, 4, 0, cz);
  }

  // Diagonal cooling vent cross-ribs (6 crisp pierced vents on each 45° diagonal face exposing Barrel & GasTube!)
  const diagAngles = [Math.PI * 0.25, Math.PI * 0.75, Math.PI * 1.25, Math.PI * 1.75];
  const nVents = 6;
  const ventSpan = (x1 - 0.012) - (x0 + 0.012);
  const ribPitch = ventSpan / nVents;
  for (let i = 1; i < nVents; i++) {
    const rx = x0 + 0.012 + i * ribPitch;
    for (const da of diagAngles) {
      b.addTubeSectorXW(rx - 0.0032, rx + 0.0032, rIn + 0.0007, rOut - 0.0006, da - 0.44, da + 0.44, 3, 0, cz);
    }
  }

  // 4 Full MIL-STD-1913 Quad Picatinny Rails (15 lugs each!)
  // Top rail (+Z) flush at RAIL_TOP_Z = 0.055!
  b.addBoxW(x0 + 0.001, x1 - 0.001, -0.0074, 0.0074, cz + rOut - 0.0015, RAIL_TOP_Z - 0.0058);
  b.addPicatinnyRailW(x0 + 0.002, x1 - 0.002, RAIL_TOP_Z - 0.0062, 0, '+Z', 0.010);
  b.addPicatinnyRailW(x0 + 0.002, x1 - 0.002, cz - rOut + 0.0008, 0, '-Z', 0.010);
  b.addPicatinnyRailW(x0 + 0.002, x1 - 0.002, rOut - 0.0008, cz, '+Y', 0.010);
  b.addPicatinnyRailW(x0 + 0.002, x1 - 0.002, -rOut + 0.0008, cz, '-Y', 0.010);

  return b;
}

function buildStockSOPMOD() {
  const b = new MeshBuilder([0, 0, 0]);
  const cz = BARREL_AXIS_Z;
  b.setMat(0);

  // Authentic LMT / B5 Crane SOPMOD stock positioned at x = -0.360..-0.174
  // Top spine capped cleanly at cz + 0.0172 (z = +0.0412) so ChargingHandle (-88 mm pull) clears smoothly above it!
  b.addRevolveXW([
    [-0.348, 0.0174],
    [-0.220, 0.0174],
    [-0.174, 0.0168],
    [-0.174, 0.0151],
    [-0.302, 0.0151],
    [-0.302, 0.0040],
    [-0.348, 0.0040],
  ], 28, 0, cz, true);

  // Subtle beveled top cheek crest ridge (max z = cz + 0.0178 = 0.0418 < ChargingHandle bottom 0.0422!)
  b.addChamferBoxW(-0.347, -0.178, -0.0095, 0.0095, cz + 0.0145, cz + 0.0178, 0.0014);

  // 2. Signature SOPMOD Twin Sloped Battery Cheek Tubes (Left +Y & Right -Y)
  for (const side of [-1, 1]) {
    const yFront = side * 0.0165;
    const yRear = side * 0.0232;
    const zPod = cz - 0.0065;
    // Sleek tapered cheek pod + nose cone cap
    b.addCylinderW([-0.344, yRear, zPod], [-0.186, yFront, zPod + 0.0015], 0.0136, 0.0086, 20);
    b.addCylinderW([-0.186, yFront, zPod + 0.0015], [-0.175, side * 0.0145, zPod + 0.002], 0.0086, 0.0042, 16);
    // Connecting web blending pod smoothly into center sleeve
    b.addExtrudeXW([
      [side * 0.011, zPod + 0.012],
      [side * 0.022, zPod + 0.005],
      [side * 0.022, zPod - 0.010],
      [side * 0.009, zPod - 0.011],
    ], -0.343, -0.190);
    // Rear rubber battery cap & QD sling swivel socket
    b.setMat(1);
    b.addCylinderW([-0.351, yRear, zPod], [-0.343, yRear, zPod], 0.0110, 0.0116, 18);
    b.addCylinderW([-0.312, side * 0.024, cz - 0.024], [-0.312, side * 0.0285, cz - 0.024], 0.0066, 0.0066, 16);
    b.setMat(0);
  }

  // 3. Sculpted Lower SOPMOD Structural Frame with Iconic Open Triangular Sling / Latch Cutout!
  // Rear vertical butt column
  b.addExtrudeYW([
    [-0.348, cz - 0.010],
    [-0.316, cz - 0.010],
    [-0.316, cz - 0.106],
    [-0.348, cz - 0.106],
  ], -0.0148, 0.0148, 0.0024);
  // Sloped lower toe bar framing the open sling/latch window!
  b.addExtrudeYW([
    [-0.320, cz - 0.088],
    [-0.184, cz - 0.024],
    [-0.175, cz - 0.011],
    [-0.194, cz - 0.011],
    [-0.278, cz - 0.052],
    [-0.320, cz - 0.106],
  ], -0.0138, 0.0138, 0.0022);
  // Upper buffer-rail shroud above the cutout
  b.addChamferBoxW(-0.320, -0.176, -0.0125, 0.0125, cz - 0.024, cz - 0.008, 0.0018);

  // Adjustment Lever Paddle nested cleanly inside the open triangular frame!
  b.setMat(1);
  b.addExtrudeYW([
    [-0.282, cz - 0.036],
    [-0.214, cz - 0.022],
    [-0.218, cz - 0.035],
    [-0.278, cz - 0.050],
  ], -0.0068, 0.0068, 0.0012);

  // 4. Angled Rubber Buttpad with Non-Slip Tactical Tread Ribs (x = -0.360..-0.346)
  b.setMat(1);
  b.addExtrudeYW([
    [-0.360, cz + 0.017],
    [-0.346, cz + 0.018],
    [-0.346, cz - 0.106],
    [-0.358, cz - 0.104],
  ], -0.0182, 0.0182, 0.0030);

  for (let i = 0; i < 6; i++) {
    const rz = (cz + 0.008) - i * 0.0185;
    b.addChamferBoxW(-0.362, -0.358, -0.0140, 0.0140, rz - 0.0028, rz + 0.0028, 0.0010);
  }

  return b;
}

function buildPistolGripA2() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Classic M4A1 A2 Pistol Grip blended seamlessly up into LowerReceiver rear tang & trigger guard ear
  const rings = [];
  const stations = [
    { xf: -0.042, xb: -0.088, z: -0.035, hw: 0.0144 }, // flush under lower receiver + rear beavertail
    { xf: -0.049, xb: -0.089, z: -0.052, hw: 0.0146 },
    { xf: -0.055, xb: -0.095, z: -0.070, hw: 0.0156 },
    { xf: -0.052, xb: -0.101, z: -0.082, hw: 0.0160 }, // iconic A2 finger groove nub
    { xf: -0.061, xb: -0.107, z: -0.097, hw: 0.0162 },
    { xf: -0.068, xb: -0.114, z: -0.119, hw: 0.0158 },
    { xf: -0.074, xb: -0.120, z: -0.139, hw: 0.0152 },
    { xf: -0.076, xb: -0.119, z: -0.145, hw: 0.0138 },
  ];

  for (const st of stations) {
    const w = st.hw;
    const c = 0.0042;
    rings.push([
      [st.xf,       w - c,   st.z],
      [st.xf,      -(w - c), st.z],
      [st.xf - c,  -w,       st.z],
      [st.xb + c,  -w,       st.z],
      [st.xb,      -(w - c), st.z],
      [st.xb,       w - c,   st.z],
      [st.xb + c,   w,       st.z],
      [st.xf - c,   w,       st.z],
    ]);
  }
  b.addLoftedRingsW(rings, true, true);

  // Crisp beveled side grip panels
  b.setMat(1);
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? 0.0154 : -0.0172;
    const y1 = side > 0 ? 0.0172 : -0.0154;
    b.addExtrudeYW([
      [-0.063, -0.066],
      [-0.092, -0.070],
      [-0.111, -0.129],
      [-0.079, -0.127],
    ], y0, y1, 0.0008);
  }

  return b;
}

function buildOpticHolo() {
  const b = new MeshBuilder([0, 0, 0]);
  const zRail = RAIL_TOP_Z; // 0.055

  // 1. Sleek EOTech EXPS3-Style Tactical Holographic Reflex Sight (authentic 52 mm height over rail!)
  // Window centerline aligns directly at z = 0.090 m with the M4A1 Front Sight Post (z = 0.092 m)!
  b.setMat(0);
  // Lower QD Picatinny Clamp Base
  b.addChamferBoxW(-0.026, 0.056, -0.0162, 0.0162, zRail - 0.0008, zRail + 0.0118, 0.0018);
  // Left-side (+Y) QD throw lever
  b.setMat(1);
  b.addChamferBoxW(-0.018, 0.016, 0.0158, 0.0218, zRail + 0.0012, zRail + 0.0102, 0.0012);
  // Forward sloped transverse CR123 battery compartment housing (x = +0.026..+0.064)
  b.setMat(0);
  b.addExtrudeYW([
    [0.025, zRail + 0.010],
    [0.064, zRail + 0.010],
    [0.064, zRail + 0.025],
    [0.056, zRail + 0.031],
    [0.025, zRail + 0.031],
  ], -0.0212, 0.0212, 0.0024);
  // Cylindrical battery cap (-Y right side)
  b.setMat(1);
  b.addCylinderW([0.047, -0.0248, zRail + 0.0205], [0.047, 0.0228, zRail + 0.0205], 0.0086, 0.0086, 20);

  // Iconic Angled U-Shaped Protective Aluminum Roll-Cage Hood (z = zRail+0.011 .. zRail+0.052 = 0.107 m!)
  b.setMat(0);
  const hx0 = -0.024, hx1 = 0.034;
  const hBot = zRail + 0.011, hTop = zRail + 0.052;
  // Left (+Y) & Right (-Y) sleek angled hood pillars (slight gap/overlap from bridge to keep 0 nm edges!)
  const hoodSideXZ = [
    [hx0, hBot],
    [hx1, hBot],
    [hx1 - 0.002, hTop - 0.009],
    [hx1 - 0.009, hTop - 0.002],
    [hx0 + 0.006, hTop - 0.002],
    [hx0, hTop - 0.008],
  ];
  b.addExtrudeYW(hoodSideXZ, 0.0172, 0.0222, 0.0012);
  b.addExtrudeYW(hoodSideXZ, -0.0222, -0.0172, 0.0012);
  // Top protective hood bridge
  b.addChamferBoxW(hx0 + 0.005, hx1 - 0.008, -0.0218, 0.0218, hTop - 0.0046, hTop, 0.0013);

  // Inner recessed optic lens bezel framing the open HUD reticle window (micro-offset -> 0 nm edges!)
  b.setMat(1);
  b.addBoxW(-0.016, 0.022, -0.0170, 0.0170, hBot + 0.0005, hBot + 0.0068);
  b.addBoxW(-0.016, 0.022, -0.0170, 0.0170, hTop - 0.0095, hTop - 0.0048);
  b.addBoxW(-0.0155, 0.0215, 0.0132, 0.0171, hBot + 0.0070, hTop - 0.0097);
  b.addBoxW(-0.0155, 0.0215, -0.0171, -0.0132, hBot + 0.0070, hTop - 0.0097);
  // Rear keypad + windage/elevation adjuster caps (-Y)
  b.addChamferBoxW(-0.0265, -0.0162, -0.0135, 0.0135, hBot + 0.0005, hBot + 0.0095, 0.0010);
  b.addCylinderW([0.002, -0.0242, zRail + 0.021], [0.002, -0.0195, zRail + 0.021], 0.0040, 0.0040, 14);
  b.addCylinderW([0.016, -0.0242, zRail + 0.021], [0.016, -0.0195, zRail + 0.021], 0.0040, 0.0040, 14);

  // Glowing holographic HUD reticle glass pane centered inside open window!
  b.setMat(2);
  b.addBoxW(0.002, 0.0045, -0.0128, 0.0128, hBot + 0.0074, hTop - 0.0102);

  // 2. Compact Folding Rear BUIS (KAC 300m-style Back-Up Iron Sight) at rear of upper rail
  b.setMat(1);
  b.addChamferBoxW(-0.086, -0.056, -0.0128, 0.0128, zRail - 0.0008, zRail + 0.0078, 0.0014);
  b.addCylinderW([-0.072, -0.0190, zRail + 0.0048], [-0.072, -0.0122, zRail + 0.0048], 0.0038, 0.0038, 14);
  b.setMat(0);
  b.addChamferBoxW(-0.082, -0.044, -0.0080, 0.0080, zRail + 0.0074, zRail + 0.0132, 0.0012);
  b.addCylinderW([-0.048, 0, zRail + 0.0120], [-0.048, 0, zRail + 0.0162], 0.0054, 0.0054, 16);

  return b;
}

function buildFrontSightGasBlock() {
  const b = new MeshBuilder([0, 0, 0]);
  const cz = BARREL_AXIS_Z;
  b.setMat(0);

  // Iconic M4A1 F-marked A-Frame Front Sight Base (x = +0.282..+0.326)
  const clampRing = (x0, x1) => {
    b.addRevolveXW([
      [x0, 0.0128],
      [x1, 0.0128],
      [x1, 0.0094],
      [x0, 0.0094],
    ], 24, 0, cz, true);
  };
  clampRing(0.282, 0.296);
  clampRing(0.312, 0.326);
  b.addChamferBoxW(0.282, 0.326, -0.0075, 0.0075, cz + 0.009, cz + 0.023, 0.0015);

  // Bottom Taper-Pin Bosses, Bayonet Lug & Front Sling Swivel
  b.addChamferBoxW(0.283, 0.325, -0.0085, 0.0085, cz - 0.021, cz - 0.010, 0.0012);
  b.addChamferBoxW(0.314, 0.333, -0.0055, 0.0055, cz - 0.027, cz - 0.019, 0.0008);
  b.addChamferBoxW(0.316, 0.333, -0.0082, 0.0082, cz - 0.029, cz - 0.025, 0.0006);
  b.addExtrudeYW([
    [0.287, cz - 0.020],
    [0.295, cz - 0.020],
    [0.295, cz - 0.036],
    [0.287, cz - 0.036],
  ], -0.006, 0.006, 0.0010);

  // True Pierced Triangular A-Frame Sight Tower
  b.addExtrudeYW([
    [0.283, cz + 0.020],
    [0.293, cz + 0.020],
    [0.307, cz + 0.064],
    [0.297, cz + 0.064],
  ], -0.0056, 0.0056, 0.0010);

  b.addExtrudeYW([
    [0.315, cz + 0.020],
    [0.325, cz + 0.020],
    [0.316, cz + 0.064],
    [0.306, cz + 0.064],
  ], -0.0056, 0.0056, 0.0010);

  b.addChamferBoxW(0.296, 0.318, -0.0085, 0.0085, cz + 0.056, cz + 0.064, 0.0012);

  // Protective Winged Front Sight Ears (Left +Y & Right -Y)
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? 0.0048 : -0.0085;
    const y1 = side > 0 ? 0.0085 : -0.0048;
    b.addExtrudeYW([
      [0.297, cz + 0.062],
      [0.317, cz + 0.062],
      [0.313, cz + 0.078],
      [0.301, cz + 0.078],
    ], y0, y1, 0.0007);
  }

  // Centered M4 Front Sight Post (tip at z = cz + 0.070 = +0.094 m, aligns dead-center in Optic_Holo!)
  b.setMat(1);
  b.addCylinderW([0.307, 0, cz + 0.063], [0.307, 0, cz + 0.067], 0.0038, 0.0038, 12);
  b.addCylinderW([0.307, 0, cz + 0.067], [0.307, 0, cz + 0.074], 0.0011, 0.0009, 12);

  return b;
}

function buildGasTube() {
  const b = new MeshBuilder([0, 0, 0]);
  const cz = BARREL_AXIS_Z;
  b.setMat(0);

  const pts = [
    [0.306, 0, cz + 0.017],
    [0.285, 0, cz + 0.017],
    [0.272, 0, cz + 0.0155],
    [0.258, 0, cz + 0.0142],
    [0.180, 0, cz + 0.0142],
    [0.120, 0, cz + 0.0142],
    [0.094, 0, cz + 0.0142],
  ];
  b.addTubeW(pts, 0.0023, 14);
  return b;
}

function buildBarrelAssembly() {
  const b = new MeshBuilder([BARREL_BREECH_X, 0, BARREL_AXIS_Z]);
  b.setMat(0);

  const prof = [
    [0.072, 0.0124],
    [0.106, 0.0124],
    [0.109, 0.0112],
    [0.132, 0.0112],
    [0.140, 0.0092],
    [0.275, 0.0084],
    [0.282, 0.0095], // 0.750" gas-block journal
    [0.326, 0.0095],
    [0.330, 0.0092],
    [0.368, 0.0092],
    [0.371, 0.0076], // M203 grenade-launcher step cut
    [0.398, 0.0076],
    [0.401, 0.0092],
    [0.431, 0.0092],
    [0.433, 0.0078], // crush-washer / 1/2-28 muzzle shoulder
    [0.440, 0.0078], // MuzzleAnchor X = 0.440
    [0.440, 0.0028], // 5.56 mm bore exit
    [0.112, 0.0028],
    [0.104, 0.0052], // 5.56 NATO chamber cavity
    [0.072, 0.0052],
  ];

  b.addRevolveXW(prof, 32, 0, BARREL_AXIS_Z, true);
  return b;
}

function buildMuzzleA2() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Authentic A2 Birdcage Flash Hider (48 mm long, OD 22 mm, ID 14 mm)
  // Rear crush washer + wrench-flat collar
  b.addRevolveXW([
    [0.000, 0.0095],
    [0.003, 0.0108],
    [0.004, 0.0108],
    [0.005, 0.0110],
    [0.0132, 0.0110],
    [0.0132, 0.0070],
    [0.000, 0.0070],
  ], 28, 0, 0, true);

  // 5 pierced radial compensation slots across upper arc (+Z is PI/2) + solid anti-dust bottom bar
  // Slight 0.2 mm axial overlap into rear/front collars and 0.1 mm radial inset -> ZERO non-manifold edges!
  const ribs = [[180, 360], [20, 40], [60, 80], [100, 120], [140, 160]];
  for (const [d0, d1] of ribs) {
    const segs = Math.max(2, Math.round((d1 - d0) / 14));
    b.addTubeSectorXW(0.0128, 0.0412, 0.0071, 0.0109, (d0 * Math.PI) / 180, (d1 * Math.PI) / 180, segs, 0, 0);
  }

  // Front chamfered crown ring
  b.addRevolveXW([
    [0.0408, 0.0110],
    [0.0465, 0.0110],
    [0.048, 0.0098],
    [0.048, 0.0068],
    [0.0408, 0.0070],
  ], 28, 0, 0, true);

  return b;
}

function buildMuzzleBrake() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Aggressive Dual-Chamber Side-Ported Tactical Compensator (64 mm long, 25 mm wide x 24 mm tall)
  // Rear threaded collar
  b.addRevolveXW([
    [0.000, 0.0095],
    [0.004, 0.0112],
    [0.0115, 0.0112],
    [0.0115, 0.0040],
    [0.000, 0.0040],
  ], 24, 0, 0, true);

  // Seamless single-piece chamfered octagonal baffle bulkhead with true circular 7.6 mm bore!
  // Uses addRingExtrudeXW (16 outer points paired with 16 inner bore circle points -> ZERO non-manifold edges!)
  const addBaffleWall = (x0, x1, hy = 0.0128, hz = 0.0118) => {
    const c = 0.0032;
    const r = 0.0038;
    // 16 CCW points around chamfered octagon (matching 16 angles starting at 0 = +Y!)
    const outer = [
      [ hy,      0.0],
      [ hy,      hz - c],
      [ hy - c,  hz],
      [ hy * 0.4, hz],
      [ 0.0,     hz],
      [-hy * 0.4, hz],
      [-hy + c,  hz],
      [-hy,      hz - c],
      [-hy,      0.0],
      [-hy,     -(hz - c)],
      [-hy + c, -hz],
      [-hy * 0.4, -hz],
      [ 0.0,    -hz],
      [ hy * 0.4, -hz],
      [ hy - c, -hz],
      [ hy,     -(hz - c)],
    ];
    // 16 matching CCW points on inner circular bore aligned radially with each outer vertex!
    const inner = outer.map(([py, pz]) => {
      const a = Math.atan2(pz, py);
      return [r * Math.cos(a), r * Math.sin(a)];
    });
    b.addRingExtrudeXW(outer, inner, x0, x1);
  };

  // 3 Heavy Machined Baffle Bulkheads (Rear, Mid divider, Front crown)
  addBaffleWall(0.0110, 0.0172, 0.0128, 0.0118);
  addBaffleWall(0.0320, 0.0382, 0.0128, 0.0118);
  addBaffleWall(0.0560, 0.0640, 0.0124, 0.0114);

  // Bottom solid rail bridging both wide-open side chambers (micro-inset in Y/Z so zero shared edges with bulkheads!)
  b.addExtrudeXW([
    [-0.0126, -0.0086],
    [-0.0096, -0.0116],
    [0.0096, -0.0116],
    [0.0126, -0.0086],
    [0.0126, -0.0072],
    [-0.0126, -0.0072],
  ], 0.0125, 0.0625);

  // Top compensator rail with 2 real pierced top recoil-control gas ports
  const topStrip = (x0, x1) => {
    b.addExtrudeXW([
      [-0.0126, 0.0072],
      [0.0126, 0.0072],
      [0.0126, 0.0086],
      [0.0096, 0.0116],
      [-0.0096, 0.0116],
      [-0.0126, 0.0086],
    ], x0, x1);
  };
  topStrip(0.0125, 0.0222);
  topStrip(0.0268, 0.0442);
  topStrip(0.0488, 0.0625);

  // Top rail side bridges flanking the 2 top compensator ports
  for (const s of [-1, 1]) {
    const y0 = s > 0 ? 0.0055 : -0.0120;
    const y1 = s > 0 ? 0.0120 : -0.0055;
    b.addBoxW(0.0218, 0.0272, y0, y1, 0.0075, 0.0111);
    b.addBoxW(0.0438, 0.0492, y0, y1, 0.0075, 0.0111);
  }

  return b;
}

function buildSuppressorShell() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  b.addRevolveXW([
    [-0.008, 0.0150],
    [-0.006, 0.0206],
    [0.014, 0.0206],
    [0.017, 0.0190],
    [0.048, 0.0190],
    [0.0495, 0.0195],
    [0.0525, 0.0195],
    [0.054, 0.0190],
    [0.140, 0.0190],
    [0.1415, 0.0195],
    [0.1445, 0.0195],
    [0.146, 0.0190],
    [0.164, 0.0190],
    [0.168, 0.0170],
    [0.168, 0.0043],
    [0.162, 0.0043],
    [0.162, 0.0172],
    [0.016, 0.0172],
    [0.016, 0.0112],
    [-0.008, 0.0112],
  ], 32, 0, 0, true);

  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    b.addTubeSectorXW(-0.005, 0.013, 0.0202, 0.0216, a - 0.11, a + 0.11, 2, 0, 0);
  }

  for (let i = 0; i < 4; i++) {
    const a = i * (Math.PI / 2) + Math.PI / 4;
    b.addTubeSectorXW(0.166, 0.172, 0.0128, 0.0166, a - 0.28, a + 0.28, 3, 0, 0);
  }

  return b;
}

function buildSuppressorBaffles() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // 7 Distinct Internal Conical K/Omega Baffles
  const count = 7;
  const xFirst = 0.028;
  const pitch = 0.0195;
  const coneLen = 0.0125;
  const wall = 0.0018;
  const rOut = 0.0167;
  const rIn = 0.0038;
  const rMid = 0.0148;

  for (let i = 0; i < count; i++) {
    const xTip = xFirst + i * pitch;
    const xBase = xTip + coneLen;
    b.addRevolveXW([
      [xTip, rIn],
      [xTip, rIn + wall * 1.15],
      [xBase - 0.0022, rOut],
      [xBase + 0.0032, rOut],
      [xBase + 0.0032, rMid],
      [xBase, rMid],
      [xTip + wall * 1.25, rIn],
    ], 28, 0, 0, true);

    if (i < count - 1) {
      for (const ang of [Math.PI * 0.5, -Math.PI * 0.5]) {
        b.addTubeSectorXW(xBase + 0.0028, xTip + pitch + 0.0012, rMid + 0.0004, rOut - 0.0004, ang - 0.12, ang + 0.12, 2, 0, 0);
      }
    }
  }

  return b;
}

function buildBoltCarrierGroup() {
  const cz = BARREL_AXIS_Z;
  const b = new MeshBuilder([0, 0, cz]);
  b.setMat(0);

  b.addRevolveXW([
    [-0.087, 0.0108],
    [-0.085, 0.0117],
    [0.034, 0.0117],
    [0.036, 0.0106],
    [0.036, 0.0068],
    [-0.087, 0.0068],
  ], 28, 0, cz, true);

  b.addCylinderW([-0.045, 0, cz], [0.036, 0, cz], 0.0070, 0.0070, 20);

  // Ejection-port flat face (-Y) with 8 forward-assist serrations & 2 gas vent ports
  b.addBoxW(-0.072, 0.032, -0.0122, -0.0098, cz - 0.0062, cz + 0.0062);
  for (let i = 0; i < 8; i++) {
    const sx = -0.064 + i * 0.0056;
    b.addChamferBoxW(sx, sx + 0.0028, -0.0128, -0.0118, cz - 0.0054, cz + 0.0054, 0.0005);
  }
  b.setMat(1);
  b.addCylinderW([0.009, -0.0126, cz + 0.001], [0.009, -0.0114, cz + 0.001], 0.0022, 0.0022, 12);
  b.addCylinderW([0.019, -0.0126, cz + 0.001], [0.019, -0.0114, cz + 0.001], 0.0022, 0.0022, 12);

  // Bolted Carrier Gas Key (stays 100% inside UpperReceiver even at -88 mm stroke!)
  b.setMat(0);
  b.addChamferBoxW(0.006, 0.042, -0.0044, 0.0044, cz + 0.0105, cz + 0.0185, 0.0010);
  b.setMat(1);
  b.addCylinderW([0.041, 0, cz + 0.0145], [0.056, 0, cz + 0.0145], 0.0027, 0.0027, 14);
  b.addCylinderW([0.014, 0, cz + 0.0180], [0.014, 0, cz + 0.0200], 0.0024, 0.0024, 12);
  b.addCylinderW([0.029, 0, cz + 0.0180], [0.029, 0, cz + 0.0200], 0.0024, 0.0024, 12);

  // Cam pin head
  b.addChamferBoxW(0.022, 0.031, -0.0055, 0.0055, cz + 0.0112, cz + 0.0142, 0.0008);

  // 7-Lug Rotating Bolt Head & Extractor Claw
  b.setMat(0);
  b.addCylinderW([0.035, 0, cz], [0.048, 0, cz], 0.0066, 0.0066, 20);
  for (let i = 0; i < 7; i++) {
    const a = (i / 7) * Math.PI * 2 + 0.2;
    b.addTubeSectorXW(0.042, 0.048, 0.0063, 0.0094, a - 0.18, a + 0.18, 2, 0, cz);
  }
  b.setMat(1);
  b.addChamferBoxW(0.032, 0.048, -0.0102, -0.0065, cz - 0.0022, cz + 0.0022, 0.0006);

  return b;
}

function buildBufferWeight() {
  const cz = BARREL_AXIS_Z;
  const b = new MeshBuilder([-0.088, 0, cz]);
  b.setMat(0);

  b.addRevolveXW([
    [-0.175, 0.0080],
    [-0.173, 0.0104],
    [-0.163, 0.0104],
    [-0.161, 0.0080],
    [-0.130, 0.0080],
    [-0.129, 0.0074],
    [-0.126, 0.0074],
    [-0.125, 0.0080],
    [-0.0945, 0.0080],
    [-0.0945, 0.0122],
    [-0.089, 0.0122],
    [-0.088, 0.0114],
  ], 28, 0, cz, false);

  return b;
}

function buildBufferSpring() {
  const cz = BARREL_AXIS_Z;
  const b = new MeshBuilder([BUFFER_REAR_INNER_X, 0, cz]);
  b.setMat(0);

  const turns = 22;
  const stepsPerTurn = 12;
  const totalSteps = turns * stepsPerTurn;
  const coilRadius = 0.0108;
  const wireRadius = 0.00090;

  const pts = [];
  for (let i = 0; i <= totalSteps; i++) {
    const t = i / totalSteps;
    let xLocal;
    const endFrac = 0.03;
    if (t < endFrac) {
      xLocal = wireRadius + (t / endFrac) * (wireRadius * 1.1);
    } else if (t > 1 - endFrac) {
      xLocal = BUFFER_SPRING_LEN - wireRadius - ((1 - t) / endFrac) * (wireRadius * 1.1);
    } else {
      const u = (t - endFrac) / (1 - 2 * endFrac);
      xLocal = wireRadius * 2.1 + u * (BUFFER_SPRING_LEN - wireRadius * 4.2);
    }
    const ang = t * turns * Math.PI * 2;
    pts.push([
      BUFFER_REAR_INNER_X + xLocal,
      coilRadius * Math.cos(ang),
      cz + coilRadius * Math.sin(ang),
    ]);
  }

  b.addTubeW(pts, wireRadius, 8);
  return b;
}

function buildChargingHandle() {
  // Origin at (-0.092, 0, 0.0455): clears Stock_SOPMOD top ridge (+0.0418) cleanly across full -88 mm pull!
  const b = new MeshBuilder([-0.092, 0, 0.0455]);
  b.setMat(0);

  // Slim aluminum stem running inside upper receiver top channel
  b.addChamferBoxW(-0.092, 0.038, -0.0056, 0.0056, 0.0434, 0.0468, 0.0006);
  b.addBoxW(0.034, 0.040, -0.0048, 0.0048, 0.0410, 0.0460);

  // Winged AR-15 T-Handle at rear (z = 0.0422..0.0492 clears Stock_SOPMOD cleanly!)
  b.addExtrudeZW([
    [-0.089, -0.0095],
    [-0.097, -0.0115],
    [-0.104, -0.0295],
    [-0.114, -0.0305],
    [-0.116, -0.0240],
    [-0.110, -0.0105],
    [-0.110,  0.0105],
    [-0.116,  0.0240],
    [-0.114,  0.0305],
    [-0.104,  0.0295],
    [-0.097,  0.0115],
    [-0.089,  0.0095],
  ], 0.0422, 0.0492);

  // Left-side (+Y) Tactical Extended Latch Lever Tab
  b.setMat(1);
  b.addExtrudeZW([
    [-0.094, 0.0110],
    [-0.098, 0.0335],
    [-0.106, 0.0345],
    [-0.106, 0.0120],
  ], 0.0428, 0.0486);

  return b;
}

function buildEjectionPortCover() {
  // Bottom hinge axis slightly proud of UpperReceiver wall (y = -0.0185, z = 0.0145)
  // so rotating +105 deg around +X flips cleanly outward & downward with zero receiver clipping!
  const ox = 0.022, oy = -0.0185, oz = 0.0145;
  const b = new MeshBuilder([ox, oy, oz]);
  b.setMat(0);

  b.addChamferBoxW(-0.018, 0.062, -0.0196, -0.0172, 0.0145, 0.0335, 0.0008);
  b.addChamferBoxW(-0.010, 0.054, -0.0206, -0.0194, 0.0180, 0.0300, 0.0007);
  b.setMat(1);
  b.addCylinderW([-0.022, oy, oz], [0.066, oy, oz], 0.0014, 0.0014, 12);
  b.addCylinderW([-0.016, oy, oz], [-0.002, oy, oz], 0.0023, 0.0023, 12);
  b.addCylinderW([0.046, oy, oz], [0.060, oy, oz], 0.0023, 0.0023, 12);
  b.addChamferBoxW(0.017, 0.027, -0.0210, -0.0174, 0.0305, 0.0340, 0.0006);

  return b;
}

function buildTrigger() {
  const b = new MeshBuilder([-0.015, 0, -0.024]);
  b.setMat(0);

  b.addCylinderW([-0.015, -0.0055, -0.024], [-0.015, 0.0055, -0.024], 0.0046, 0.0046, 16);
  b.addChamferBoxW(-0.036, 0.004, -0.0042, 0.0042, -0.028, -0.020, 0.0008);

  b.addExtrudeYW([
    [-0.0185, -0.026],
    [-0.0115, -0.026],
    [-0.0135, -0.040],
    [-0.0105, -0.051],
    [-0.0035, -0.0575],
    [-0.0065, -0.0600],
    [-0.0150, -0.0535],
    [-0.0195, -0.041],
  ], -0.0028, 0.0028, 0.0007);

  return b;
}

function buildFireSelector() {
  const ox = -0.048, oz = -0.020;
  const b = new MeshBuilder([ox, 0, oz]);
  b.setMat(0);

  b.addCylinderW([ox, -0.0168, oz], [ox, 0.0168, oz], 0.0046, 0.0046, 18);

  // Left-side (+Y) Primary AR-15 Sloped Thumb Lever
  b.addExtrudeYW([
    [ox + 0.0105, oz],
    [ox + 0.0040, oz + 0.0052],
    [ox - 0.0190, oz + 0.0042],
    [ox - 0.0205, oz - 0.0012],
    [ox - 0.0160, oz - 0.0052],
    [ox + 0.0040, oz - 0.0052],
  ], 0.0164, 0.0226, 0.0010);

  // Right-side (-Y) Tactical Ambidextrous Selector Indicator Lever
  b.addExtrudeYW([
    [ox + 0.0095, oz],
    [ox + 0.0038, oz + 0.0045],
    [ox - 0.0145, oz + 0.0035],
    [ox - 0.0155, oz - 0.0015],
    [ox - 0.0120, oz - 0.0045],
    [ox + 0.0038, oz - 0.0045],
  ], -0.0218, -0.0164, 0.0009);

  return b;
}

function buildBoltCatch() {
  const ox = 0.014, oy = 0.0145, oz = -0.004;
  const b = new MeshBuilder([ox, oy, oz]);
  b.setMat(0);

  b.addChamferBoxW(ox - 0.0035, ox + 0.0035, oy - 0.0045, oy + 0.0035, oz - 0.005, oz + 0.005, 0.0006);
  b.addChamferBoxW(ox - 0.0082, ox + 0.0082, oy + 0.0015, oy + 0.0072, oz + 0.0015, oz + 0.0165, 0.0010);
  for (let i = 0; i < 3; i++) {
    const rz = oz + 0.0045 + i * 0.0042;
    b.addBoxW(ox - 0.0068, ox + 0.0068, oy + 0.0069, oy + 0.0080, rz - 0.0009, rz + 0.0009);
  }
  b.addChamferBoxW(ox - 0.0052, ox + 0.0052, oy + 0.0015, oy + 0.0062, oz - 0.0120, oz - 0.0010, 0.0008);

  return b;
}

function buildMagazineSTANAG() {
  const b = new MeshBuilder([0.056, 0, -0.064]);
  b.setMat(0);

  const halfLen = 0.0308;
  const halfW = 0.0109;
  const c = 0.0022;

  const makeRing = (cx, cz, tiltRad, scaleX = 1.0, scaleY = 1.0) => {
    const hl = halfLen * scaleX;
    const hw = halfW * scaleY;
    const cosT = Math.cos(tiltRad), sinT = Math.sin(tiltRad);
    const pt = (dx, y) => [cx + dx * cosT, y, cz + dx * sinT];
    return [
      pt( hl,       hw - c),
      pt( hl,      -(hw - c)),
      pt( hl - c,  -hw),
      pt(-hl + c,  -hw),
      pt(-hl,      -(hw - c)),
      pt(-hl,       hw - c),
      pt(-hl + c,   hw),
      pt( hl - c,   hw),
    ];
  };

  const rings = [];
  rings.push(makeRing(0.056,  0.006, 0.0, 0.96, 0.92));
  rings.push(makeRing(0.056, -0.004, 0.0, 1.00, 1.00));
  rings.push(makeRing(0.056, -0.066, 0.0, 1.00, 1.00));

  const nArc = 6;
  const maxAng = 0.30;
  const R = 0.46;
  const arcPivotX = 0.056 + R;
  const arcPivotZ = -0.066;
  let lastCx = 0.056, lastCz = -0.066, lastAng = 0;
  for (let i = 1; i <= nArc; i++) {
    const ang = (i / nArc) * maxAng;
    const cx = arcPivotX - R * Math.cos(ang);
    const cz = arcPivotZ - R * Math.sin(ang);
    rings.push(makeRing(cx, cz, ang, 1.00, 1.00));
    lastCx = cx; lastCz = cz; lastAng = ang;
  }

  b.addLoftedRingsW(rings, true, true);

  const fpRings = [
    makeRing(lastCx + Math.sin(lastAng) * 0.0005, lastCz - Math.cos(lastAng) * 0.0005, lastAng, 1.05, 1.12),
    makeRing(lastCx + Math.sin(lastAng) * 0.0065, lastCz - Math.cos(lastAng) * 0.0065, lastAng, 1.05, 1.12),
  ];
  b.setMat(1);
  b.addLoftedRingsW(fpRings, true, true);

  // Stamped vertical reinforcing witness ribs
  b.setMat(0);
  const ribOffsets = [-0.015, 0.014];
  for (const side of [-1, 1]) {
    for (const dxOff of ribOffsets) {
      const ribRings = [];
      for (let i = 0; i <= nArc; i++) {
        const ang = (i / nArc) * maxAng;
        const cx = arcPivotX - R * Math.cos(ang) + dxOff * Math.cos(ang);
        const cz = arcPivotZ - R * Math.sin(ang) + dxOff * Math.sin(ang);
        const rH = 0.0038;
        const yIn = side * (halfW - 0.0005);
        const yOut = side * (halfW + 0.0015);
        const cosT = Math.cos(ang), sinT = Math.sin(ang);
        const p = (dx, y) => [cx + dx * cosT, y, cz + dx * sinT];
        if (side > 0) {
          ribRings.push([p(rH, yOut), p(rH, yIn), p(-rH, yIn), p(-rH, yOut)]);
        } else {
          ribRings.push([p(rH, yIn), p(rH, yOut), p(-rH, yOut), p(-rH, yIn)]);
        }
      }
      b.addLoftedRingsW(ribRings, true, true);
    }
  }

  return b;
}

function buildChamberRound556() {
  const cz = BARREL_AXIS_Z;
  const xBase = 0.049;
  const b = new MeshBuilder([xBase + 0.0287, 0, cz]);

  b.setMat(0);
  b.addRevolveXW([
    [xBase + 0.0000, 0.00465],
    [xBase + 0.0012, 0.00480],
    [xBase + 0.0014, 0.00415],
    [xBase + 0.0032, 0.00415],
    [xBase + 0.0040, 0.00478],
    [xBase + 0.0365, 0.00450],
    [xBase + 0.0398, 0.00322],
    [xBase + 0.0447, 0.00322],
  ], 24, 0, cz, false);

  b.setMat(1);
  b.addRevolveXW([
    [xBase + 0.0445, 0.00285],
    [xBase + 0.0480, 0.00278],
    [xBase + 0.0515, 0.00230],
    [xBase + 0.0545, 0.00145],
    [xBase + 0.0568, 0.00045],
    [xBase + 0.0574, 0.00000],
  ], 24, 0, cz, false);

  return b;
}

function buildBrassCasing556() {
  // Centered strictly at world origin (0, 0, 0) per frozen contract
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const x0 = -0.02235;
  b.addRevolveXW([
    [x0 + 0.0000, 0.00220],
    [x0 + 0.0000, 0.00462],
    [x0 + 0.0004, 0.00480],
    [x0 + 0.0013, 0.00480],
    [x0 + 0.0015, 0.00415],
    [x0 + 0.0032, 0.00415],
    [x0 + 0.0041, 0.00478],
    [x0 + 0.0365, 0.00450],
    [x0 + 0.0398, 0.00322],
    [x0 + 0.0447, 0.00322],
    [x0 + 0.0447, 0.00282],
    [x0 + 0.0370, 0.00282],
    [x0 + 0.0340, 0.00340],
    [x0 + 0.0060, 0.00340],
    [x0 + 0.0060, 0.00050],
    [x0 + 0.0012, 0.00050],
    [x0 + 0.0012, 0.00220],
  ], 28, 0, 0, true);

  b.setMat(1);
  b.addRevolveXW([
    [x0 + 0.0002, 0.00215],
    [x0 + 0.0011, 0.00215],
  ], 18, 0, 0, false);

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

  addArea('KeyLight',  [0.25, -1.15, 0.65],  [0.05, 0.0, 0.02], 45, 0.9, [0.92, 0.97, 1.0]);
  addArea('RimTop',    [-0.15, 0.45, 0.95],  [0.05, 0.0, 0.02], 35, 1.1, [0.45, 1.0, 0.78]);
  addArea('FillLeft',  [0.10, 1.10, 0.35],   [0.05, 0.0, 0.02], 26, 0.8, [0.85, 0.92, 1.0]);
  addArea('BackRim',   [0.85, -0.55, 0.25],  [0.20, 0.0, 0.02], 22, 0.5, [1.0, 0.78, 0.48]);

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
const glbPath = opts.glbPath || 'web/firearms/m4a1/model.glb';
const renderDir = opts.renderDir || null;

await ba.session.reset({ width: 1280, height: 720, fps: 24 });

const mats = createMaterials();

const upperObj = await commitMesh('UpperReceiver', buildUpperReceiver(), [0, 0, 0], [mats.translucentShell], { smooth: true, edgeSplitAngleDeg: 32 });
const bufferTubeObj = await commitMesh('BufferTube', buildBufferTube(), [0, 0, 0], [mats.translucentShell], { smooth: true, edgeSplitAngleDeg: 32 });
const lowerObj = await commitMesh('LowerReceiver', buildLowerReceiver(), [0, 0, 0], [mats.gunmetal, mats.steelDark], { smooth: false });
const handguardObj = await commitMesh('Handguard_RIS', buildHandguardRIS(), [0, 0, 0], [mats.gunmetal, mats.steelDark], { smooth: true, edgeSplitAngleDeg: 32 });
const stockObj = await commitMesh('Stock_SOPMOD', buildStockSOPMOD(), [0, 0, 0], [mats.polymer, mats.steelDark], { smooth: true, edgeSplitAngleDeg: 34 });
const gripObj = await commitMesh('PistolGrip_A2', buildPistolGripA2(), [0, 0, 0], [mats.polymer, mats.gunmetal], { smooth: true, edgeSplitAngleDeg: 35 });
const opticObj = await commitMesh('Optic_Holo', buildOpticHolo(), [0, 0, 0], [mats.gunmetal, mats.steelDark, mats.opticGlass], { smooth: false });
const fsbObj = await commitMesh('FrontSight_GasBlock', buildFrontSightGasBlock(), [0, 0, 0], [mats.steelDark, mats.phosphorAccent], { smooth: true, edgeSplitAngleDeg: 32 });
const gasTubeObj = await commitMesh('GasTube', buildGasTube(), [0, 0, 0], [mats.stainless], { smooth: true, edgeSplitAngleDeg: 40 });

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
const suppShell = attachToMuzzle(await commitMesh('Muzzle_Suppressor_Shell', buildSuppressorShell(), [0, 0, 0], [mats.translucentShell], { smooth: true, edgeSplitAngleDeg: 32 }));
const suppBaffles = attachToMuzzle(await commitMesh('Muzzle_Suppressor_Baffles', buildSuppressorBaffles(), [0, 0, 0], [mats.amberMech], { smooth: true, edgeSplitAngleDeg: 32 }));
const muzzleTip = createEmpty('MuzzleTip', [A2_LENGTH, 0, 0], muzzleAnchor);

const bcgObj = await commitMesh('BoltCarrierGroup', buildBoltCarrierGroup(), [0, 0, BARREL_AXIS_Z], [mats.amberMech, mats.stainless], { smooth: true, edgeSplitAngleDeg: 32 });
const bufWtObj = await commitMesh('BufferWeight', buildBufferWeight(), [-0.088, 0, BARREL_AXIS_Z], [mats.amberMech], { smooth: true, edgeSplitAngleDeg: 32 });
const bufSprObj = await commitMesh('BufferSpring', buildBufferSpring(), [BUFFER_REAR_INNER_X, 0, BARREL_AXIS_Z], [mats.amberMech], { smooth: true, edgeSplitAngleDeg: 45 });
const chObj = await commitMesh('ChargingHandle', buildChargingHandle(), [-0.092, 0, 0.0455], [mats.steelDark, mats.phosphorAccent], { smooth: false });
const epcObj = await commitMesh('EjectionPortCover', buildEjectionPortCover(), [0.022, -0.0185, 0.0145], [mats.gunmetal, mats.steelDark], { smooth: false });
const trigObj = await commitMesh('Trigger', buildTrigger(), [-0.015, 0, -0.024], [mats.amberMech], { smooth: false });
const selObj = await commitMesh('FireSelector', buildFireSelector(), [-0.048, 0, -0.020], [mats.amberMech], { smooth: false });
const catchObj = await commitMesh('BoltCatch', buildBoltCatch(), [0.014, 0.0145, -0.004], [mats.amberMech], { smooth: false });
const magObj = await commitMesh('Magazine_STANAG', buildMagazineSTANAG(), [0.056, 0, -0.064], [mats.gunmetal, mats.steelDark], { smooth: false });
const roundObj = await commitMesh('ChamberRound_556', buildChamberRound556(), [0.049 + 0.0287, 0, BARREL_AXIS_Z], [mats.brass, mats.copper], { smooth: true, edgeSplitAngleDeg: 35 });

const ejectionAnchor = createEmpty('EjectionPortAnchor', [0.022, -0.022, BARREL_AXIS_Z]);
const brassObj = await commitMesh('BrassCasing_556', buildBrassCasing556(), [0, 0, 0], [mats.brass, mats.copper], { smooth: true, edgeSplitAngleDeg: 35 });

C.view_layer.update();

// Optional multi-angle visual verification contact sheets
const renders = {};
if (renderDir) {
  setupStudioLighting();

  // Sheet 1: Full-Rifle 6-Angle Inspection Sheet (A2 attached, dust cover open +105 deg)
  setVisibility(['Muzzle_Brake', 'Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles', 'BrassCasing_556'], false);
  epcObj.rotation_euler = [(105 * Math.PI) / 180, 0, 0];
  C.view_layer.update();

  const sheet1Path = `${renderDir}/m4a1_overview_sheet.png`;
  await ba.render.contact_sheet({
    path: sheet1Path,
    preset: 'eevee_fast',
    cols: 3,
    tile_width: 512,
    tile_height: 340,
    title: 'M4A1 5.56 — 6-Angle Articulated CAD Verification (Dust Cover Open)',
    views: [
      { label: 'Right / Ejection Side',  location: [0.06, -1.38, 0.01],  target: [0.06, 0.0, -0.02], lens: 50 },
      { label: 'Left Side (Bolt Catch)', location: [0.06,  1.38, 0.01],  target: [0.06, 0.0, -0.02], lens: 50 },
      { label: 'Front 3/4 Tactical',     location: [0.82, -0.84, 0.24],  target: [0.06, 0.0, -0.01], lens: 50 },
      { label: 'Rear 3/4 Tactical',      location: [-0.74, -0.78, 0.24], target: [0.05, 0.0, -0.01], lens: 50 },
      { label: 'Receiver Cutaway',       location: [-0.04, -0.44, 0.08], target: [-0.04, 0.0, 0.015], lens: 62 },
      { label: 'Shooter POV (ADS)',      location: [-0.36, 0.00, 0.094], target: [0.307, 0.0, 0.092], lens: 52, clip_start: 0.02 },
    ],
  });
  renders.overviewSheet = sheet1Path;

  // Sheet 2: Muzzle Devices, Suppressor 7-Baffle Cutaway, Full Recoil Stroke, Internals & Brass Macro
  const tilePaths = [];

  // Tile A: Muzzle A2 Close-Up
  setVisibility(['Muzzle_A2'], true);
  setVisibility(['Muzzle_Brake', 'Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles', 'BrassCasing_556'], false);
  const pA2 = `${renderDir}/_tile_a2.png`;
  await ba.render.frame({
    path: pA2, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.54, -0.17, 0.08], target: [0.45, 0.0, 0.024], lens: 65, clip_start: 0.01 },
  });
  tilePaths.push({ path: pA2, label: 'Muzzle: A2 Birdcage' });

  // Tile B: Muzzle Brake Dual-Chamber Close-Up
  setVisibility(['Muzzle_A2'], false);
  setVisibility(['Muzzle_Brake'], true);
  const pBrake = `${renderDir}/_tile_brake.png`;
  await ba.render.frame({
    path: pBrake, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.55, -0.17, 0.08], target: [0.465, 0.0, 0.024], lens: 65, clip_start: 0.01 },
  });
  tilePaths.push({ path: pBrake, label: 'Muzzle: Dual-Chamber Brake' });

  // Tile C: Suppressor Translucent Shell + 7 Conical Baffles (full length framed!)
  setVisibility(['Muzzle_Brake'], false);
  setVisibility(['Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles'], true);
  const pSupp = `${renderDir}/_tile_suppressor.png`;
  await ba.render.frame({
    path: pSupp, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.64, -0.35, 0.11], target: [0.525, 0.0, 0.024], lens: 58, clip_start: 0.01 },
  });
  tilePaths.push({ path: pSupp, label: 'Suppressor: Translucent + 7 Baffles' });

  // Tile D: Full Recoil Stroke Verification (-88mm BCG/Buffer/CH, BufferSpring 0.55x)
  setVisibility(['Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles'], false);
  setVisibility(['Muzzle_A2'], true);
  bcgObj.location = [-0.088, 0, BARREL_AXIS_Z];
  bufWtObj.location = [-0.088 - 0.088, 0, BARREL_AXIS_Z];
  bufSprObj.scale = [0.55, 1.0, 1.0];
  chObj.location = [-0.092 - 0.088, 0, 0.0455];
  C.view_layer.update();
  const pRecoil = `${renderDir}/_tile_recoil.png`;
  await ba.render.frame({
    path: pRecoil, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [-0.09, -0.45, 0.075], target: [-0.09, 0.0, 0.022], lens: 58, clip_start: 0.01 },
  });
  tilePaths.push({ path: pRecoil, label: 'Full Recoil (-88mm) & Spring 0.55x' });

  // Restore exact neutral rest pose
  bcgObj.location = [0, 0, BARREL_AXIS_Z];
  bufWtObj.location = [-0.088, 0, BARREL_AXIS_Z];
  bufSprObj.scale = [1.0, 1.0, 1.0];
  chObj.location = [-0.092, 0, 0.0455];
  epcObj.rotation_euler = [0, 0, 0];
  C.view_layer.update();

  // Tile E: Internal BCG + Buffer Spring + Chamber Round X-Ray
  setVisibility(['UpperReceiver', 'BufferTube', 'EjectionPortCover'], false);
  const pXray = `${renderDir}/_tile_internals.png`;
  await ba.render.frame({
    path: pXray, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [-0.05, -0.44, 0.08], target: [-0.05, 0.0, 0.020], lens: 58, clip_start: 0.01 },
  });
  tilePaths.push({ path: pXray, label: 'Internals X-Ray (BCG/Spring/Round)' });
  setVisibility(['UpperReceiver', 'BufferTube', 'EjectionPortCover'], true);

  // Tile F: Isolated 5.56mm Bottleneck Brass Casing Prototype Macro (full rim-to-hollow-mouth framing!)
  setVisibility(EXPORT_OBJECTS, false);
  setVisibility(['BrassCasing_556'], true);
  const pBrass = `${renderDir}/_tile_brass.png`;
  await ba.render.frame({
    path: pBrass, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.062, -0.095, 0.034], target: [0.0, 0.0, 0.0], lens: 78, clip_start: 0.005 },
  });
  tilePaths.push({ path: pBrass, label: 'BrassCasing_556 Macro (Origin)' });

  const sheet2Path = `${renderDir}/m4a1_details_sheet.png`;
  await ba.render.contact_sheet({
    path: sheet2Path,
    images: tilePaths.map(t => t.path),
    labels: tilePaths.map(t => t.label),
    cols: 3,
    tile_width: 512,
    tile_height: 360,
    title: 'M4A1 5.56 — Muzzle Devices, Recoil Stroke, Internals & 5.56mm Brass',
  });
  renders.detailsSheet = sheet2Path;

  // Restore ALL 28 objects visible & in exact neutral rest pose before GLB export!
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
  barrel_axis_z: BARREL_AXIS_Z,
  rail_top_z: RAIL_TOP_Z,
  anchors_blender: {
    Barrel_Assembly: [BARREL_BREECH_X, 0, BARREL_AXIS_Z],
    MuzzleAnchor: [MUZZLE_ANCHOR_X, 0, BARREL_AXIS_Z],
    MuzzleTip_world: [MUZZLE_ANCHOR_X + A2_LENGTH, 0, BARREL_AXIS_Z],
    EjectionPortAnchor: [0.022, -0.022, BARREL_AXIS_Z],
    BufferSpring: [BUFFER_REAR_INNER_X, 0, BARREL_AXIS_Z],
    ChargingHandle: [-0.092, 0, 0.0455],
    EjectionPortCover_hinge: [0.022, -0.0185, 0.0145],
    Trigger_pin: [-0.015, 0, -0.024],
    FireSelector_axis: [-0.048, 0, -0.020],
    BoltCatch_pin: [0.014, 0.0145, -0.004],
  },
  anchors_gltf_yup: {
    Barrel_Assembly: [BARREL_BREECH_X, BARREL_AXIS_Z, 0],
    MuzzleAnchor: [MUZZLE_ANCHOR_X, BARREL_AXIS_Z, 0],
    MuzzleTip_world: [MUZZLE_ANCHOR_X + A2_LENGTH, BARREL_AXIS_Z, 0],
    EjectionPortAnchor: [0.022, BARREL_AXIS_Z, 0.022],
    BufferSpring: [BUFFER_REAR_INNER_X, BARREL_AXIS_Z, 0],
    ChargingHandle: [-0.092, 0.0455, 0],
    EjectionPortCover_hinge: [0.022, 0.0145, 0.0185],
    Trigger_pin: [-0.015, -0.024, 0],
    FireSelector_axis: [-0.048, -0.020, 0],
    BoltCatch_pin: [0.014, -0.004, -0.0145],
  },
  renders,
  exportInfo,
};
