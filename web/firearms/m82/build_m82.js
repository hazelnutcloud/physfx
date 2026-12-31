/**
 * Articulated 3D Barrett M82A1 (.50 BMG / 12.7x99mm) Procedural CAD Asset Generator
 * Target runtime: Baku (headless Blender 5.3 Psychoscript)
 *
 * Coordinate Contract (Blender -> glTF Y-up):
 *   Scale: 1.0 = 1.0 m (29" M82A1 + Arrowhead Tank Brake = 1.450 m / 57.1")
 *   +X = muzzle, -X = buttstock
 *   +Z = top rail/scope (-> +Y in glTF), -Z = magazine/bipod (-> -Y in glTF)
 *   -Y = right / ejection port & charging handle side (-> +Z in glTF, facing Three.js camera)
 *   +Y = left / thumb safety & bolt catch side (-> -Z in glTF)
 *
 * Usage via Baku CLI:
 *   BAKU_RUNTIME_DIR=/tmp/baku ba --session physfx-m82 script --root /path/to/repo \
 *     web/firearms/m82/build_m82.js \
 *     --params '{"exportGlb":true,"glbPath":"web/firearms/m82/model.glb"}'
 */

const BARREL_AXIS_Z = 0.032;        // Bore, reciprocating barrel sleeve, BCG & twin recoil springs
const RAIL_TOP_Z = 0.076;           // Full-length MIL-STD-1913 top rail plane (44 mm over bore)
const SCOPE_AXIS_Z = 0.126;         // Long-range variable sniper scope optical centerline
const BARREL_BREECH_X = 0.130;      // Barrel_Assembly origin (29.0" = 0.7366 m -> crown at +0.8666)
const BARREL_LEN_29 = 0.7366;       // 29.0 inches in meters
const MUZZLE_ANCHOR_X = BARREL_BREECH_X + BARREL_LEN_29; // +0.8666 m
const A2_LENGTH = 0.044;            // Heavy machined bare target crown collar
const BRAKE_LENGTH = 0.124;         // Iconic Barrett dual-baffle swept arrowhead tank brake
const SUPP_LENGTH = 0.320;          // Massive Barrett QDL .50 BMG suppressor can
const SPRING_REAR_X = -0.452;       // BufferSpring origin (rear inner bulkhead of UpperReceiver)
const SPRING_LEN = 0.322;           // 0.45 * 0.322 = 0.145 m exact massive .50 BMG BCG stroke!
const BOLT_TRAVEL_M = 0.145;
const BARREL_RECIP_M = 0.026;

const EXPORT_OBJECTS = [
  // Exterior opaque CAD shell
  'LowerReceiver',
  'PistolGrip',
  'Bipod_M82',
  'Optic_Scope',
  // Translucent CAD cutaway shells
  'UpperReceiver',
  'Muzzle_Suppressor_Shell',
  // Dynamic short-recoil barrel & muzzle hierarchy
  'Barrel_Assembly',
  'MuzzleAnchor',
  'Muzzle_A2',
  'Muzzle_Brake',
  'Muzzle_Suppressor_Baffles',
  'MuzzleTip',
  // Articulated animated mechanics & amber internals
  'BoltCarrierGroup',
  'BufferSpring',
  'ChargingHandle',
  'Trigger',
  'FireSelector',
  'BoltCatch',
  'Magazine_M82',
  'ChamberRound_50BMG',
  // Anchors & .50 BMG brass prototype
  'EjectionPortAnchor',
  'BrassCasing_50BMG',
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

  addChamferBoxW(x0, x1, y0, y1, z0, z1, bevel = 0.0018) {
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

  /**
   * Seamless watertight extruded annular solid along X with optional swept-back X shift
   * as a function of |y| (for Barrett M82A1 swept arrowhead tank brake baffles!).
   */
  addSweptRingExtrudeXW(outerYZ, innerYZ, x0, x1, sweepPerM = 0) {
    const ax = Math.min(x0, x1), bx = Math.max(x0, x1);
    const outPts = outerYZ.slice();
    const inPts = innerYZ.slice();
    if (polySignedArea2D(outPts) < 0) outPts.reverse();
    if (polySignedArea2D(inPts) < 0) inPts.reverse();
    const n = outPts.length;

    const o0 = outPts.map(p => this.addVertW(ax - Math.abs(p[0]) * sweepPerM, p[0], p[1]));
    const o1 = outPts.map(p => this.addVertW(bx - Math.abs(p[0]) * sweepPerM, p[0], p[1]));
    const i0 = inPts.map(p => this.addVertW(ax - Math.abs(p[0]) * sweepPerM, p[0], p[1]));
    const i1 = inPts.map(p => this.addVertW(bx - Math.abs(p[0]) * sweepPerM, p[0], p[1]));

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

  /**
   * True 3D fluted heavy barrel tube (100% manifold closed annular loop with genuine recessed
   * longitudinal barrel flutes and circular inner 12.7 mm bore!).
   */
  addFlutedBarrelTubeXW(stations, fluteCount = 8, segs = 64, cy = 0, cz = BARREL_AXIS_Z) {
    // stations: [{ x, rOut, rIn, fluteDepth }] ordered from rear to front
    const outerRings = [];
    const innerRings = [];

    for (const st of stations) {
      const oRing = [];
      const iRing = [];
      for (let s = 0; s < segs; s++) {
        const a = (s / segs) * Math.PI * 2;
        let r = st.rOut;
        if (st.fluteDepth > 1e-6) {
          // Crisp flat-bottomed concave barrel flute scallops
          const phase = Math.cos(a * fluteCount);
          const groove = Math.max(0, (phase - 0.15) / 0.85);
          r -= st.fluteDepth * Math.pow(groove, 1.35);
        }
        oRing.push(this.addVertW(st.x, cy + r * Math.cos(a), cz + r * Math.sin(a)));
        iRing.push(this.addVertW(st.x, cy + st.rIn * Math.cos(a), cz + st.rIn * Math.sin(a)));
      }
      outerRings.push(oRing);
      innerRings.push(iRing);
    }

    const m = stations.length;
    for (let k = 0; k < m - 1; k++) {
      const o0 = outerRings[k], o1 = outerRings[k + 1];
      const i0 = innerRings[k], i1 = innerRings[k + 1];
      for (let s = 0; s < segs; s++) {
        const s2 = (s + 1) % segs;
        this.addQuad(o0[s], o0[s2], o1[s2], o1[s]); // outer surface
        this.addQuad(i0[s2], i0[s], i1[s], i1[s2]); // inner bore
      }
    }
    // Front (+X) & Rear (-X) annular caps
    const oStart = outerRings[0], iStart = innerRings[0];
    const oEnd = outerRings[m - 1], iEnd = innerRings[m - 1];
    for (let s = 0; s < segs; s++) {
      const s2 = (s + 1) % segs;
      this.addQuad(oStart[s2], oStart[s], iStart[s], iStart[s2]);
      this.addQuad(oEnd[s], oEnd[s2], iEnd[s2], iEnd[s]);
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

  addPicatinnyRailW(x0, x1, basePos, centerCross, orient = '+Z', pitch = 0.010) {
    const neckHalf = 0.0080;
    const wideHalf = 0.0108;
    const topHalf = 0.0082;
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

// ============================================================================
// Tactical CAD Materials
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
      metallic: 0.80,
      roughness: 0.34,
    }),
    polymer: makeMaterial('CAD_Polymer', {
      color: [0.042, 0.056, 0.070, 1.0],
      metallic: 0.15,
      roughness: 0.60,
    }),
    steelDark: makeMaterial('CAD_Steel_Dark', {
      color: [0.09, 0.118, 0.145, 1.0],
      metallic: 0.90,
      roughness: 0.26,
    }),
    stainless: makeMaterial('CAD_Stainless', {
      color: [0.46, 0.52, 0.56, 1.0],
      metallic: 0.94,
      roughness: 0.20,
    }),
    translucentShell: makeMaterial('CAD_Cutaway_Glass', {
      color: [0.07, 0.26, 0.22, 1.0],
      metallic: 0.25,
      roughness: 0.22,
      alpha: 0.33,
      emissionColor: [0.12, 0.85, 0.55, 1.0],
      emissionStrength: 0.14,
    }),
    amberMech: makeMaterial('CAD_Internal_Amber', {
      color: [0.92, 0.52, 0.08, 1.0],
      metallic: 0.85,
      roughness: 0.25,
      emissionColor: [0.96, 0.58, 0.07, 1.0],
      emissionStrength: 0.58,
    }),
    phosphorAccent: makeMaterial('CAD_Phosphor_Accent', {
      color: [0.18, 0.90, 0.58, 1.0],
      metallic: 0.4,
      roughness: 0.3,
      emissionColor: [0.22, 0.95, 0.61, 1.0],
      emissionStrength: 0.45,
    }),
    brass: makeMaterial('CAD_Brass_50BMG', {
      color: [0.90, 0.68, 0.22, 1.0],
      metallic: 0.95,
      roughness: 0.18,
      emissionColor: [0.88, 0.62, 0.15, 1.0],
      emissionStrength: 0.28,
    }),
    copper: makeMaterial('CAD_Copper_FMJ', {
      color: [0.84, 0.36, 0.15, 1.0],
      metallic: 0.92,
      roughness: 0.22,
      emissionColor: [0.85, 0.35, 0.12, 1.0],
      emissionStrength: 0.25,
    }),
    opticGlass: makeMaterial('CAD_Optic_Lens', {
      color: [0.12, 0.88, 0.58, 1.0],
      metallic: 0.1,
      roughness: 0.08,
      alpha: 0.28,
      emissionColor: [0.22, 0.95, 0.61, 1.0],
      emissionStrength: 0.42,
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
  obj.empty_display_size = 0.030;
  if (parent) {
    obj.parent = parent;
    obj.matrix_parent_inverse = Matrix.Identity(4);
  }
  obj.location = location;
  return obj;
}

// ============================================================================
// Part Builders — Barrett M82A1 (.50 BMG)
// ============================================================================

function buildUpperReceiver() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const xRear = -0.460;
  const xFront = 0.278;
  const yOut = 0.0265;
  const yIn = 0.0226;
  const zBot = 0.0040;
  const zTop = 0.0695;
  const xPort0 = 0.015;
  const xPort1 = 0.175;
  const xSlot0 = -0.228;
  const eps = 0.0003;

  // 1. Continuous Left (+Y) Stamped Sheet-Steel Receiver Wall (full length -0.476..+0.264)
  b.addChamferBoxW(xRear, xFront, yIn, yOut, zBot, zTop, 0.0014);
  // Stamped longitudinal stiffening bead along left wall
  b.addChamferBoxW(-0.440, 0.220, yOut - 0.0005, yOut + 0.0022, 0.028, 0.039, 0.0009);

  // 2. Continuous Top Flat-Top Stamped Steel Deck (z = 0.0645..0.0700)
  b.addChamferBoxW(xRear + eps, xFront - eps, -(yOut - eps), yOut - eps, 0.0642, zTop + 0.0005, 0.0014);

  // 3. Rear Heavy Recoil Bulkhead Plate (anchors twin recoil springs at x = -0.468)
  b.addChamferBoxW(xRear - 0.002, xRear + 0.0085, -(yOut - 0.0004), yOut - 0.0004, zBot + eps, zTop - eps, 0.0012);

  // 4. Right (-Y) Stamped Wall split cleanly around the GIANT 160 mm Ejection Port & Charging Track Slot!
  // Rear solid section behind charging handle slot
  b.addChamferBoxW(xRear + eps, xSlot0, -yOut, -yIn, zBot, zTop, 0.0014);
  // Upper & lower walls flanking charging-handle track slot (-0.242 .. -0.012, open Z = 0.024..0.040!)
  b.addChamferBoxW(xSlot0 - eps, xPort0 + eps, -yOut, -yIn, zBot, 0.0245, 0.0010);
  b.addChamferBoxW(xSlot0 - eps, xPort0 + eps, -yOut, -yIn, 0.0400, zTop - 0.0004, 0.0010);
  // Narrow lower & upper structural rails framing massive .50 BMG Ejection Port (-0.012 .. +0.148, open Z = 0.013..0.056!)
  b.addChamferBoxW(xPort0 - eps, xPort1 + eps, -yOut, -yIn, zBot, 0.0132, 0.0010);
  b.addChamferBoxW(xPort0 - eps, xPort1 + eps, -yOut, -yIn, 0.0558, zTop - 0.0004, 0.0010);
  // Front right wall ahead of ejection port (+0.148 .. +0.264)
  b.addChamferBoxW(xPort1, xFront - eps, -yOut, -yIn, zBot, zTop, 0.0014);
  // Stamped longitudinal stiffening bead on rear & front right wall
  b.addChamferBoxW(-0.440, xSlot0 - 0.008, -yOut - 0.0022, -yOut + 0.0005, 0.028, 0.039, 0.0009);
  b.addChamferBoxW(xPort1 + 0.010, 0.235, -yOut - 0.0022, -yOut + 0.0005, 0.028, 0.039, 0.0009);

  // 5. Front Heavy Barrel-Guide Bushing Nose Plate (true circular bore clearing reciprocating fluted barrel!)
  const hy = yOut - 0.0008;
  const c = 0.0038;
  const cz = BARREL_AXIS_Z;
  const rBore = 0.0196;
  const noseOuter = [
    [ hy,      cz],
    [ hy,      zTop - c],
    [ hy - c,  zTop],
    [ 0.0,     zTop],
    [-hy + c,  zTop],
    [-hy,      zTop - c],
    [-hy,      cz],
    [-hy,      zBot + c],
    [-hy + c,  zBot],
    [ 0.0,     zBot],
    [ hy - c,  zBot],
    [ hy,      zBot + c],
  ];
  const noseInner = noseOuter.map(([py, pz]) => {
    const a = Math.atan2(pz - cz, py);
    return [rBore * Math.cos(a), cz + rBore * Math.sin(a)];
  });
  b.addSweptRingExtrudeXW(noseOuter, noseInner, xFront - 0.006, xFront + 0.010, 0);
  // Protruding front steel barrel-guide collar bushing
  b.addRevolveXW([
    [xFront + 0.009, 0.0245],
    [xFront + 0.024, 0.0245],
    [xFront + 0.027, 0.0228],
    [xFront + 0.027, 0.0194],
    [xFront + 0.009, 0.0194],
  ], 32, 0, cz, true);

  // 6. Full-Length Elevated MIL-STD-1913 Picatinny Top Rail (X = -0.270 .. +0.272, flush at RAIL_TOP_Z = 0.076)
  b.addPicatinnyRailW(-0.270, 0.272, RAIL_TOP_Z - 0.0062, 0, '+Z', 0.010);

  // 7. Twin Stationary Internal Recoil-Spring Guide Rods (inside UpperReceiver so glowing amber coils compress along them!)
  for (const sy of [-0.0145, 0.0145]) {
    b.addCylinderW([SPRING_REAR_X - 0.002, sy, cz], [-0.134, sy, cz], 0.0024, 0.0024, 12);
  }

  // 8. Rear Cheekpiece Rest Pad Contour on top-rear of UpperReceiver (-0.454 .. -0.276)
  b.addChamferBoxW(-0.454, -0.276, -0.024, 0.024, zTop - 0.0005, zTop + 0.0045, 0.0025);

  return b;
}

function buildLowerReceiver() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const yW = 0.0268;
  const eps = 0.0003;

  // 1. Integral Rear Stamped-Steel Buttstock Housing (-0.460 .. -0.148)
  // Upper chassis side skirts mating flush with UpperReceiver at z = +0.004
  b.addChamferBoxW(-0.460, -0.148, -yW, yW, -0.044, 0.0042, 0.0018);
  // Lower tapered rear stock keel down toward buttpad toe & monopod bay
  b.addExtrudeYW([
    [-0.460, -0.042],
    [-0.352, -0.042],
    [-0.368, -0.092],
    [-0.460, -0.094],
  ], -0.0215, 0.0215, 0.0020);
  // Sloped angular Barrett lower stock belly strut
  b.addExtrudeYW([
    [-0.368, -0.088],
    [-0.238, -0.042],
    [-0.286, -0.042],
    [-0.368, -0.068],
  ], -0.0175, 0.0175, 0.0018);

  // 2. Heavy Sorbothane Anti-Recoil Rubber Buttpad (-0.482 .. -0.459, Z = -0.096 .. +0.068)
  b.setMat(1);
  b.addExtrudeYW([
    [-0.482,  0.066],
    [-0.459,  0.068],
    [-0.459, -0.096],
    [-0.480, -0.094],
  ], -0.0265, 0.0265, 0.0036);
  // Non-slip horizontal Sorbothane recoil ribs on rear face
  for (let i = 0; i < 8; i++) {
    const rz = 0.052 - i * 0.019;
    b.addChamferBoxW(-0.4855, -0.480, -0.0215, 0.0215, rz - 0.0032, rz + 0.0032, 0.0010);
  }

  // 3. Deployable Rear Precision Monopod Leg under Buttstock (X = -0.424, down to Z = -0.194)
  b.setMat(2);
  b.addChamferBoxW(-0.448, -0.400, -0.019, 0.019, -0.106, -0.088, 0.0020); // monopod mount rail
  b.addCylinderW([-0.424, 0, -0.104], [-0.424, 0, -0.150], 0.0115, 0.0115, 20); // upper housing
  b.setMat(1);
  b.addCylinderW([-0.424, 0, -0.148], [-0.424, 0, -0.168], 0.0142, 0.0142, 20); // knurled elevation wheel
  b.setMat(2);
  b.addCylinderW([-0.424, 0, -0.166], [-0.424, 0, -0.184], 0.0082, 0.0082, 16); // threaded rod
  b.setMat(1);
  b.addCylinderW([-0.424, 0, -0.182], [-0.424, 0, -0.194], 0.0148, 0.0165, 20); // rubber rear foot pad

  // 4. Fire-Control Pocket & Trigger Housing (-0.150 .. -0.032) with hollow center slot for Trigger!
  b.setMat(0);
  b.addChamferBoxW(-0.150, -0.030,  0.0125,  yW, -0.044, 0.0042, 0.0014);
  b.addChamferBoxW(-0.150, -0.030, -yW, -0.0125, -0.044, 0.0042, 0.0014);
  // Bottom floor behind & ahead of trigger slot (open X = -0.115 .. -0.072)
  b.addBoxW(-0.149, -0.115, -0.022, 0.022, -0.044, -0.034);
  b.addBoxW(-0.072, -0.032, -0.022, 0.022, -0.044, -0.034);
  // Heavy Oversized Rectangular Barrett Trigger Guard Loop
  b.addExtrudeYW([
    [-0.142, -0.042],
    [-0.132, -0.042],
    [-0.128, -0.071],
    [-0.056, -0.071],
    [-0.046, -0.042],
    [-0.036, -0.042],
    [-0.048, -0.078],
    [-0.136, -0.078],
  ], -0.0095, 0.0095, 0.0016);

  // 5. MASSIVE Rectangular .50 BMG Steel Magwell (-0.032 .. +0.138, open shaft for 10-rd steel box mag!)
  const mwX0 = -0.032, mwX1 = 0.138;
  const mwZBot = -0.078;
  const mwInY = 0.0235;
  const mwOutY = 0.0282;
  // Left & right magwell side walls
  b.addChamferBoxW(mwX0, mwX1,  mwInY,  mwOutY, mwZBot, 0.0042, 0.0014);
  b.addChamferBoxW(mwX0, mwX1, -mwOutY, -mwInY, mwZBot, 0.0042, 0.0014);
  // Rear & front magwell walls (slight Y inset -> zero shared boundary edges!)
  b.addChamferBoxW(mwX0, mwX0 + 0.0068, -(mwOutY - 0.0005), mwOutY - 0.0005, mwZBot, 0.0038, 0.0010);
  b.addChamferBoxW(mwX1 - 0.0068, mwX1, -(mwOutY - 0.0005), mwOutY - 0.0005, mwZBot, 0.0038, 0.0010);
  // Heavy flared magwell collar lip at bottom
  b.addChamferBoxW(mwX0 - 0.0035, mwX1 + 0.0035,  mwInY + 0.0004,  mwOutY + 0.0036, mwZBot - 0.002, mwZBot + 0.0085, 0.0014);
  b.addChamferBoxW(mwX0 - 0.0035, mwX1 + 0.0035, -mwOutY - 0.0036, -mwInY - 0.0004, mwZBot - 0.002, mwZBot + 0.0085, 0.0014);
  b.addChamferBoxW(mwX1 - 0.0062, mwX1 + 0.0038, -(mwOutY + 0.0025), mwOutY + 0.0025, mwZBot - 0.0015, mwZBot + 0.0082, 0.0012);
  b.addChamferBoxW(mwX0 - 0.0038, mwX0 + 0.0062, -(mwOutY + 0.0025), mwOutY + 0.0025, mwZBot - 0.0015, mwZBot + 0.0082, 0.0012);
  // Heavy Barrett paddle magazine release behind magwell
  b.setMat(2);
  b.addChamferBoxW(-0.048, -0.031, -0.0115, 0.0115, -0.072, -0.048, 0.0014);

  // 6. Forward Stamped Sheet-Steel Lower Receiver & Bipod Mount Nose (+0.138 .. +0.280)
  b.setMat(0);
  b.addChamferBoxW(0.136, 0.278, -yW, yW, -0.034, 0.0042, 0.0018);
  // Sloped front chin bevel under barrel bushing
  b.addExtrudeYW([
    [0.138, -0.034],
    [0.270, -0.034],
    [0.282, -0.016],
    [0.282,  0.004],
    [0.138,  0.004],
  ], -(yW - 0.0008), yW - 0.0008, 0.0014);
  // Heavy Bipod Yoke Mounting Block underneath front nose
  b.setMat(2);
  b.addChamferBoxW(0.220, 0.266, -0.024, 0.024, -0.046, -0.032, 0.0020);

  // 7. Heavy Cross-Receiver Takedown Pins & Sling Loop
  b.addCylinderW([-0.425, -(yW + 0.0055), -0.006], [-0.425, yW + 0.0055, -0.006], 0.0062, 0.0062, 18);
  b.addCylinderW([-0.155, -(yW + 0.0050), -0.006], [-0.155, yW + 0.0050, -0.006], 0.0058, 0.0058, 18);
  b.addCylinderW([ 0.242, -(yW + 0.0055), -0.006], [ 0.242, yW + 0.0055, -0.006], 0.0062, 0.0062, 18);

  // 8. ICONIC Barrett M82A1 Folding Carry Handle (mounted ahead of ejection port +0.178..+0.266, angled off right-top!)
  b.setMat(2);
  b.addChamferBoxW(0.178, 0.194, -0.033, -0.0255, 0.038, 0.062, 0.0012);
  b.addChamferBoxW(0.252, 0.268, -0.033, -0.0255, 0.038, 0.062, 0.0012);
  const rodPts = [
    [0.186, -0.030, 0.052],
    [0.186, -0.068, 0.088],
    [0.198, -0.072, 0.092],
    [0.248, -0.072, 0.092],
    [0.260, -0.068, 0.088],
    [0.260, -0.030, 0.052],
  ];
  b.addTubeW(rodPts, 0.0044, 14);
  b.setMat(1);
  b.addCylinderW([0.194, -0.072, 0.092], [0.252, -0.072, 0.092], 0.0112, 0.0112, 20);
  for (let i = 0; i < 4; i++) {
    const gx = 0.202 + i * 0.014;
    b.addCylinderW([gx - 0.003, -0.072, 0.092], [gx + 0.003, -0.072, 0.092], 0.0124, 0.0124, 18);
  }

  return b;
}

function buildPistolGrip() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Classic Barrett M82A1 M16A2-style Polymer Pistol Grip under LowerReceiver (-0.150 .. -0.105)
  const stations = [
    { xf: -0.128, xb: -0.178, z: -0.041, hw: 0.0152 },
    { xf: -0.135, xb: -0.180, z: -0.058, hw: 0.0156 },
    { xf: -0.141, xb: -0.187, z: -0.076, hw: 0.0164 },
    { xf: -0.138, xb: -0.193, z: -0.089, hw: 0.0168 }, // iconic A2 finger groove nub
    { xf: -0.148, xb: -0.200, z: -0.106, hw: 0.0170 },
    { xf: -0.155, xb: -0.207, z: -0.128, hw: 0.0165 },
    { xf: -0.162, xb: -0.214, z: -0.149, hw: 0.0158 },
    { xf: -0.164, xb: -0.212, z: -0.156, hw: 0.0144 },
  ];

  const rings = stations.map((st) => {
    const w = st.hw;
    const c = 0.0044;
    return [
      [st.xf,       w - c,   st.z],
      [st.xf,      -(w - c), st.z],
      [st.xf - c,  -w,       st.z],
      [st.xb + c,  -w,       st.z],
      [st.xb,      -(w - c), st.z],
      [st.xb,       w - c,   st.z],
      [st.xb + c,   w,       st.z],
      [st.xf - c,   w,       st.z],
    ];
  });
  b.addLoftedRingsW(rings, true, true);

  // Side stippled grip panels
  b.setMat(1);
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? 0.0162 : -0.0180;
    const y1 = side > 0 ? 0.0180 : -0.0162;
    b.addExtrudeYW([
      [-0.150, -0.072],
      [-0.184, -0.076],
      [-0.204, -0.138],
      [-0.168, -0.136],
    ], y0, y1, 0.0009);
  }

  return b;
}

function buildBipodM82() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Heavy-duty Deployed Barrett M82A1 Folding Steel Bipod under Front Receiver (+0.236, Z = -0.044)
  // Swivel mounting yoke & pivot pin
  b.addChamferBoxW(0.218, 0.256, -0.036, 0.036, -0.068, -0.042, 0.0022);
  b.addCylinderW([0.237, -0.042, -0.056], [0.237, 0.042, -0.056], 0.0068, 0.0068, 18);

  // Twin splayed heavy telescoping steel legs reaching down to Z = -0.348 (just above floorY = -0.38!)
  for (const side of [-1, 1]) {
    const pTop = [0.237, side * 0.032, -0.058];
    const pMid = [0.285, side * 0.106, -0.208];
    const pBot = [0.326, side * 0.168, -0.336];

    // Heavy upper leg hinge knuckle
    b.setMat(0);
    b.addCylinderW([0.226, side * 0.032, -0.058], [0.248, side * 0.032, -0.058], 0.0115, 0.0115, 18);
    // Outer upper telescoping steel leg tube
    b.addCylinderW(pTop, pMid, 0.0102, 0.0102, 20);
    // Knurled leg-lock collar at mid joint
    b.setMat(1);
    b.addCylinderW(
      v3Add(pMid, v3Scale(v3Norm(v3Sub(pTop, pMid)), 0.016)),
      v3Add(pMid, v3Scale(v3Norm(v3Sub(pBot, pMid)), 0.010)),
      0.0132, 0.0132, 20
    );
    // Inner lower telescoping steel leg tube with height detent rings
    b.setMat(0);
    b.addCylinderW(pMid, pBot, 0.0076, 0.0076, 18);
    for (let d = 1; d <= 3; d++) {
      const f = d * 0.24;
      const q0 = v3Add(pMid, v3Scale(v3Sub(pBot, pMid), f));
      const q1 = v3Add(pMid, v3Scale(v3Sub(pBot, pMid), f + 0.035));
      b.addCylinderW(q0, q1, 0.0088, 0.0088, 16);
    }

    // Iconic Barrett Heavy Serrated Steel Skid / Spike Foot Plate!
    b.setMat(1);
    const fx = pBot[0], fy = pBot[1], fz = pBot[2];
    b.addChamferBoxW(fx - 0.022, fx + 0.034, fy - 0.015, fy + 0.015, fz - 0.012, fz + 0.004, 0.0018);
    // Aggressive front & rear ground cleats/spikes
    b.addExtrudeYW([
      [fx + 0.018, fz - 0.012],
      [fx + 0.034, fz - 0.012],
      [fx + 0.036, fz - 0.024],
      [fx + 0.024, fz - 0.022],
    ], fy - 0.013, fy + 0.013, 0.0010);
    b.addExtrudeYW([
      [fx - 0.022, fz - 0.012],
      [fx - 0.008, fz - 0.012],
      [fx - 0.012, fz - 0.022],
      [fx - 0.023, fz - 0.024],
    ], fy - 0.013, fy + 0.013, 0.0010);
  }

  // Heavy folding recoil-tension cross-brace linkage between legs
  b.setMat(1);
  b.addCylinderW([0.258, -0.064, -0.125], [0.258, 0.064, -0.125], 0.0042, 0.0042, 14);
  b.addCylinderW([0.237, 0, -0.064], [0.258, 0, -0.125], 0.0045, 0.0045, 14);

  return b;
}

function buildOpticScope() {
  const b = new MeshBuilder([0, 0, 0]);
  const zRail = RAIL_TOP_Z;
  const cz = SCOPE_AXIS_Z;

  // 1. Heavy Barrett Zero-Gap Tactical 34 mm Dual-Clamp Steel Scope Rings (X = -0.145 & +0.045)
  b.setMat(1);
  for (const rx of [-0.145, 0.045]) {
    // Rail clamp foot
    b.addChamferBoxW(rx - 0.015, rx + 0.015, -0.0175, 0.0175, zRail - 0.0010, zRail + 0.016, 0.0016);
    // Tall riser pedestal column up to 34 mm tube
    b.addChamferBoxW(rx - 0.013, rx + 0.013, -0.0135, 0.0135, zRail + 0.014, cz - 0.015, 0.0016);
    // Heavy circular scope ring collar + side clamp ears
    b.addRevolveXW([
      [rx - 0.013, 0.0232],
      [rx + 0.013, 0.0232],
      [rx + 0.013, 0.0168],
      [rx - 0.013, 0.0168],
    ], 28, 0, cz, true);
    b.addChamferBoxW(rx - 0.012, rx + 0.012, -0.0285, 0.0285, cz - 0.0055, cz + 0.0055, 0.0012);
    // Cross-rail clamping hex nuts (+Y left side)
    b.addCylinderW([rx, 0.016, zRail + 0.007], [rx, 0.0235, zRail + 0.007], 0.0052, 0.0052, 6);
  }

  // 2. Massive Long-Range Variable Tactical Sniper Scope Body (5-25x56mm + Sunshade, X = -0.275 .. +0.238)
  b.setMat(0);
  // Hollow main body revolved profile (ocular bell -> mag ring -> 34mm tube -> 56mm objective bell -> sunshade!)
  b.addRevolveXW([
    [-0.275, 0.0200], // rear ocular bezel edge
    [-0.275, 0.0228],
    [-0.268, 0.0238],
    [-0.205, 0.0238], // fast-focus ocular bell
    [-0.194, 0.0218],
    [-0.188, 0.0246], // magnification zoom ring
    [-0.166, 0.0246],
    [-0.160, 0.0172], // 34 mm main tube
    [ 0.078, 0.0172],
    [ 0.095, 0.0200],
    [ 0.142, 0.0315], // flared 56 mm objective bell
    [ 0.166, 0.0322],
    [ 0.168, 0.0316], // sunshade seam
    [ 0.238, 0.0316], // extended tubular anti-glare sunshade
    [ 0.238, 0.0284], // hollow sunshade bore
    [ 0.160, 0.0284],
    [ 0.155, 0.0265],
    [ 0.155, 0.0220], // inner objective step
    [-0.258, 0.0220],
    [-0.258, 0.0195],
    [-0.264, 0.0195],
    [-0.264, 0.0200],
  ], 36, 0, cz, true);

  // Magnification Throw Lever Fin on zoom ring
  b.setMat(1);
  b.addCylinderW([-0.177, 0.018, cz + 0.016], [-0.177, 0.034, cz + 0.032], 0.0036, 0.0028, 12);

  // Central Turret Saddle Box (X = -0.078 .. -0.022)
  b.setMat(0);
  b.addChamferBoxW(-0.078, -0.022, -0.0215, 0.0215, cz - 0.0205, cz + 0.0215, 0.0025);

  // Tall Knurled Tactical Elevation Turret (+Z top)
  b.setMat(1);
  b.addCylinderW([-0.050, 0, cz + 0.020], [-0.050, 0, cz + 0.030], 0.0155, 0.0155, 24);
  b.addCylinderW([-0.050, 0, cz + 0.029], [-0.050, 0, cz + 0.050], 0.0182, 0.0176, 24);
  // Tactical Windage Turret (-Y right side)
  b.addCylinderW([-0.050, -0.020, cz], [-0.050, -0.044, cz], 0.0142, 0.0138, 22);
  // Side Parallax Focus & Illumination Knob (+Y left side)
  b.addCylinderW([-0.050, 0.020, cz], [-0.050, 0.044, cz], 0.0148, 0.0142, 22);
  b.addCylinderW([-0.050, 0.042, cz], [-0.050, 0.052, cz], 0.0108, 0.0105, 18);

  // Translucent Glowing Green CAD Optic Glass Lenses (Front 56 mm Objective & Rear Ocular!)
  b.setMat(2);
  b.addCylinderW([0.158, 0, cz], [0.163, 0, cz], 0.0280, 0.0280, 32);
  b.addCylinderW([-0.264, 0, cz], [-0.259, 0, cz], 0.0192, 0.0192, 28);
  // Illuminated Tactical Mil-Dot Reticle Crosshair inside ocular plane (visible in Shooter POV ADS!)
  b.addBoxW(-0.220, -0.218, -0.0175, 0.0175, cz - 0.00035, cz + 0.00035);
  b.addBoxW(-0.220, -0.218, -0.00035, 0.00035, cz - 0.0175, cz + 0.0175);
  for (const off of [-0.010, -0.005, 0.005, 0.010]) {
    b.addBoxW(-0.220, -0.218, off - 0.00035, off + 0.00035, cz - 0.0014, cz + 0.0014);
    b.addBoxW(-0.220, -0.218, -0.0014, 0.0014, cz + off - 0.00035, cz + off + 0.00035);
  }

  return b;
}

function buildBarrelAssembly() {
  // Origin at [BARREL_BREECH_X, 0, BARREL_AXIS_Z] = [0.130, 0, 0.032] -> extends 0.7366 m (29.0") to MuzzleAnchor!
  const cz = BARREL_AXIS_Z;
  const b = new MeshBuilder([BARREL_BREECH_X, 0, cz]);
  b.setMat(0);

  // 1. Heavy Forged Reciprocating Barrel Extension / Breech Sleeve inside Translucent UpperReceiver (+0.130..+0.292)
  b.addRevolveXW([
    [0.130, 0.0110], // .50 BMG chamber mouth
    [0.130, 0.0206], // heavy locking breech collar
    [0.178, 0.0206],
    [0.184, 0.0190], // barrel recoil-spring stop shoulder
    [0.198, 0.0214], // accelerator / return flange
    [0.210, 0.0214],
    [0.214, 0.0186], // smooth cylindrical guide sleeve through UpperReceiver nose bushing
    [0.296, 0.0186],
    [0.296, 0.00635], // 12.7 mm bore
    [0.225, 0.00635],
    [0.205, 0.0105], // .50 BMG bottleneck chamber
    [0.130, 0.0105],
  ], 32, 0, cz, true);

  // 2. Massive Exposed 29" Heavy Tapered FLUTED .50 BMG Barrel (+0.294 .. +0.8666) with 8 crisp deep flutes!
  const xStart = 0.294;
  const xMuzzle = MUZZLE_ANCHOR_X; // 0.8666
  const stations = [
    { x: xStart,       rOut: 0.0184, rIn: 0.00635, fluteDepth: 0.0000 },
    { x: 0.312,        rOut: 0.0180, rIn: 0.00635, fluteDepth: 0.0000 },
    { x: 0.326,        rOut: 0.0178, rIn: 0.00635, fluteDepth: 0.0031 }, // deep crisp Barrett flute start!
    { x: 0.450,        rOut: 0.0169, rIn: 0.00635, fluteDepth: 0.0030 },
    { x: 0.600,        rOut: 0.0158, rIn: 0.00635, fluteDepth: 0.0028 },
    { x: 0.740,        rOut: 0.0148, rIn: 0.00635, fluteDepth: 0.0025 },
    { x: 0.802,        rOut: 0.0143, rIn: 0.00635, fluteDepth: 0.0024 },
    { x: 0.818,        rOut: 0.0142, rIn: 0.00635, fluteDepth: 0.0000 }, // flute end runout
    { x: 0.846,        rOut: 0.0141, rIn: 0.00635, fluteDepth: 0.0000 }, // brake shoulder
    { x: 0.848,        rOut: 0.0126, rIn: 0.00635, fluteDepth: 0.0000 }, // heavy muzzle threads
    { x: xMuzzle,      rOut: 0.0126, rIn: 0.00635, fluteDepth: 0.0000 }, // exact barrel crown
  ];
  b.addFlutedBarrelTubeXW(stations, 8, 80, 0, cz);

  return b;
}

function buildMuzzleA2() {
  // Heavy Machined .50 BMG Bare Target Crown & Knurled Thread Protector Collar (44 mm long)
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  b.addRevolveXW([
    [-0.016, 0.0142],
    [-0.014, 0.0162],
    [ 0.036, 0.0162],
    [ 0.044, 0.0146], // chamfered target crown
    [ 0.044, 0.0082], // recessed 11-deg target crown bevel
    [ 0.038, 0.0068],
    [-0.016, 0.0068],
  ], 32, 0, 0, true);

  // Subtle machined wrench flats / knurl flutes around collar
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    b.addTubeSectorXW(-0.010, 0.024, 0.0160, 0.0172, a - 0.14, a + 0.14, 2, 0, 0);
  }

  return b;
}

function buildMuzzleBrake() {
  // ICONIC BARRETT M82A1 DUAL-BAFFLE SWEPT ARROWHEAD TANK MUZZLE BRAKE (124 mm long, 102 mm swept arrowhead wingspan!)
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // 1. Heavy Rear Barrel-Clamp Collar, Jam Nut & Locking Pin (-0.018 .. +0.022)
  b.addRevolveXW([
    [-0.018, 0.0155],
    [-0.015, 0.0195],
    [ 0.002, 0.0195],
    [ 0.004, 0.0222],
    [ 0.022, 0.0222],
    [ 0.022, 0.0074],
    [-0.018, 0.0074],
  ], 32, 0, 0, true);
  b.addChamferBoxW(-0.010, 0.015, -0.026, 0.026, -0.010, 0.010, 0.0020);
  b.addCylinderW([0.003, -0.029, 0], [0.003, 0.029, 0], 0.0042, 0.0042, 6);

  // 2. Authentic Swept Arrowhead Top & Bottom Armored Plates!
  // Crisp triangular wedge flaring sharply back to +/-51 mm rear wingtips and converging cleanly to +/-23 mm arrowhead nose!
  const plateXY = [
    [0.018, -0.021],
    [0.026, -0.051], // razor swept arrowhead rear wingtip (-Y)
    [0.044, -0.051],
    [0.114, -0.024],
    [0.124, -0.018], // sleek arrowhead nose (-Y)
    [0.124,  0.018], // sleek arrowhead nose (+Y)
    [0.114,  0.024],
    [0.044,  0.051],
    [0.026,  0.051], // razor swept arrowhead rear wingtip (+Y)
    [0.018,  0.021],
  ];
  // Outer bevelled chamfered top & bottom plates (tight 38 mm overall height so silhouette looks razor-sharp!)
  const plateInnerXY = [
    [0.020, -0.019],
    [0.028, -0.048],
    [0.043, -0.048],
    [0.112, -0.022],
    [0.122, -0.016],
    [0.122,  0.016],
    [0.112,  0.022],
    [0.043,  0.048],
    [0.028,  0.048],
    [0.020,  0.019],
  ];
  b.addExtrudeZW(plateXY,       0.0165,  0.0215);
  b.addExtrudeZW(plateInnerXY,  0.0214,  0.0238);
  b.addExtrudeZW(plateXY,      -0.0215, -0.0165);
  b.addExtrudeZW(plateInnerXY, -0.0238, -0.0214);

  // 3. Three Heavy Swept-Back Pierced Tank Baffle Bulkheads (flush inside arrowhead wing contour!)
  const addArrowheadBulkhead = (x0, x1, hy, hz, sweepPerM) => {
    const c = 0.0028;
    const rBore = 0.0078; // 15.6 mm .50 BMG bore clearance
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
    const inner = outer.map(([py, pz]) => {
      const a = Math.atan2(pz, py);
      return [rBore * Math.cos(a), rBore * Math.sin(a)];
    });
    b.addSweptRingExtrudeXW(outer, inner, x0, x1, sweepPerM);
  };

  // Rear chamber backplate (swept rearward matching rear arrowhead wingtips!)
  addArrowheadBulkhead(0.028, 0.038, 0.047, 0.0172, 0.22);
  // Center dual-chamber chevron divider (aggressive 26° rearward sweep redirecting propellant blast!)
  addArrowheadBulkhead(0.075, 0.086, 0.037, 0.0172, 0.46);
  // Front heavy arrowhead muzzle crown wall (swept cleanly along front wedge!)
  addArrowheadBulkhead(0.114, 0.124, 0.022, 0.0172, 0.34);

  return b;
}

function buildSuppressorShell() {
  // Massive Barrett QDL .50 BMG Quick-Detach Suppressor Shell (320 mm long, 66 mm OD, translucent CAD!)
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  b.addRevolveXW([
    [-0.016, 0.0210],
    [-0.012, 0.0345], // heavy QDL quick-detach locking collar
    [ 0.024, 0.0345],
    [ 0.030, 0.0330], // main titanium/inconel suppressor body (66 mm OD)
    [ 0.110, 0.0330],
    [ 0.113, 0.0340], // weld reinforcement ring 1
    [ 0.120, 0.0340],
    [ 0.123, 0.0330],
    [ 0.215, 0.0330],
    [ 0.218, 0.0340], // weld reinforcement ring 2
    [ 0.225, 0.0340],
    [ 0.228, 0.0330],
    [ 0.310, 0.0330],
    [ 0.320, 0.0292], // beveled front endcap
    [ 0.320, 0.0080], // .50 BMG bore exit
    [ 0.311, 0.0080],
    [ 0.311, 0.0296], // hollow inner chamber wall
    [ 0.026, 0.0296],
    [ 0.026, 0.0170],
    [-0.016, 0.0170],
  ], 36, 0, 0, true);

  // Heavy QDL indexing wrench lugs around rear collar
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    b.addTubeSectorXW(-0.010, 0.020, 0.0342, 0.0365, a - 0.10, a + 0.10, 2, 0, 0);
  }
  // Front endcap flash-hider tines
  for (let i = 0; i < 4; i++) {
    const a = i * (Math.PI / 2) + Math.PI / 4;
    b.addTubeSectorXW(0.317, 0.326, 0.0210, 0.0272, a - 0.26, a + 0.26, 3, 0, 0);
  }

  return b;
}

function buildSuppressorBaffles() {
  // 9 Heavy Conical .50 BMG Inconel Baffles glowing amber inside translucent QDL shell!
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const count = 9;
  const xFirst = 0.042;
  const pitch = 0.0285;
  const coneLen = 0.0185;
  const wall = 0.0028;
  const rOut = 0.0289;
  const rMid = 0.0258;
  const rIn = 0.0076; // 15.2 mm .50 BMG central bore

  for (let i = 0; i < count; i++) {
    const xTip = xFirst + i * pitch;
    const xBase = xTip + coneLen;
    b.addRevolveXW([
      [xTip, rIn],
      [xTip, rIn + wall * 1.15],
      [xBase - 0.0032, rOut],
      [xBase + 0.0045, rOut],
      [xBase + 0.0045, rMid],
      [xBase, rMid],
      [xTip + wall * 1.3, rIn],
    ], 32, 0, 0, true);

    if (i < count - 1) {
      for (const ang of [Math.PI * 0.5, -Math.PI * 0.5]) {
        b.addTubeSectorXW(xBase + 0.0040, xTip + pitch + 0.0015, rMid + 0.0005, rOut - 0.0005, ang - 0.14, ang + 0.14, 2, 0, 0);
      }
    }
  }

  return b;
}

function buildBoltCarrierGroup() {
  // Massive Barrett M82A1 Forged-Steel Bolt Carrier (-0.130 .. +0.056, slides -0.145 m along -X!)
  // Rear at -0.130 mates flush with front of twin recoil springs (SPRING_REAR_X + SPRING_LEN = -0.130)!
  // Front bolt face at +0.056 seats cleanly behind giant 138.4 mm ChamberRound_50BMG (+0.057..+0.195)!
  const cz = BARREL_AXIS_Z;
  const b = new MeshBuilder([0, 0, cz]);
  b.setMat(0);

  // Heavy main square-chamfered carrier sled riding inside UpperReceiver
  b.addChamferBoxW(-0.130, 0.018, -0.0205, 0.0205, cz - 0.0175, cz + 0.0205, 0.0032);
  // Twin rear recoil-spring drive sockets on back of carrier (Y = +/-0.0145)
  b.setMat(1);
  for (const sy of [-0.0145, 0.0145]) {
    b.addCylinderW([-0.134, sy, cz], [-0.116, sy, cz], 0.0085, 0.0085, 16);
  }

  // Heavy central cylindrical bolt body housing + helical cam-pin slot boss
  b.setMat(0);
  b.addCylinderW([-0.036, 0, cz], [0.036, 0, cz], 0.0162, 0.0155, 24);
  b.setMat(1);
  b.addChamferBoxW(-0.020, 0.016, -0.0075, 0.0075, cz + 0.0145, cz + 0.0228, 0.0014);

  // Massive 3-Lug Rotating .50 BMG Bolt Head (+0.034 .. +0.056) & Heavy Extractor Claw
  b.setMat(0);
  b.addCylinderW([0.032, 0, cz], [0.056, 0, cz], 0.0132, 0.0132, 24);
  for (let i = 0; i < 3; i++) {
    const a = (i / 3) * Math.PI * 2 + 0.35;
    b.addTubeSectorXW(0.038, 0.055, 0.0126, 0.0185, a - 0.42, a + 0.42, 4, 0, cz);
  }
  // Heavy right-side (-Y) extractor claw reaching onto .50 BMG rim
  b.setMat(1);
  b.addChamferBoxW(0.028, 0.060, -0.0192, -0.0130, cz - 0.0045, cz + 0.0045, 0.0010);

  return b;
}

function buildChargingHandle() {
  // Heavy Right-Side (-Y) Barrett M82A1 Charging Handle protruding cleanly through UpperReceiver slot
  const cz = BARREL_AXIS_Z;
  const ox = -0.044;
  const b = new MeshBuilder([ox, -0.022, cz]);
  b.setMat(0);

  // Heavy forged stem extending through right-side receiver slot (-Y = -0.018 .. -0.048)
  b.addChamferBoxW(ox - 0.0075, ox + 0.0075, -0.048, -0.018, cz - 0.0052, cz + 0.0052, 0.0014);
  // Swept downward & rearward ergonomic Barrett steel charging arm
  b.addCylinderW([ox, -0.046, cz], [ox - 0.012, -0.074, cz - 0.010], 0.0068, 0.0078, 18);
  // Heavy knurled cylindrical charging handle knob
  b.setMat(1);
  b.addCylinderW([ox - 0.012, -0.066, cz - 0.008], [ox - 0.018, -0.088, cz - 0.015], 0.0108, 0.0102, 20);

  return b;
}

function buildBufferSpring() {
  // TWIN Parallel Heavy Helical Barrett Recoil Springs inside Translucent UpperReceiver!
  // Origin at [SPRING_REAR_X, 0, BARREL_AXIS_Z] = [-0.468, 0, 0.032], length = 0.322 m
  // Compressing scale.x to 0.55 yields exact 0.45 * 0.322 = 0.145 m bolt carrier travel!
  const cz = BARREL_AXIS_Z;
  const b = new MeshBuilder([SPRING_REAR_X, 0, cz]);
  b.setMat(0);

  const turns = 24;
  const stepsPerTurn = 10;
  const totalSteps = turns * stepsPerTurn;
  const coilRadius = 0.0068;
  const wireRadius = 0.00135;

  for (const sy of [-0.0145, 0.0145]) {
    const pts = [];
    for (let i = 0; i <= totalSteps; i++) {
      const t = i / totalSteps;
      let xLocal;
      const endFrac = 0.03;
      if (t < endFrac) {
        xLocal = wireRadius + (t / endFrac) * (wireRadius * 1.1);
      } else if (t > 1 - endFrac) {
        xLocal = SPRING_LEN - wireRadius - ((1 - t) / endFrac) * (wireRadius * 1.1);
      } else {
        const u = (t - endFrac) / (1 - 2 * endFrac);
        xLocal = wireRadius * 2.1 + u * (SPRING_LEN - wireRadius * 4.2);
      }
      const ang = t * turns * Math.PI * 2;
      pts.push([
        SPRING_REAR_X + xLocal,
        sy + coilRadius * Math.cos(ang),
        cz + coilRadius * Math.sin(ang),
      ]);
    }
    b.addTubeW(pts, wireRadius, 8);
  }

  return b;
}

function buildTrigger() {
  const ox = -0.095, oz = -0.030;
  const b = new MeshBuilder([ox, 0, oz]);
  b.setMat(0);

  b.addCylinderW([ox, -0.0085, oz], [ox, 0.0085, oz], 0.0052, 0.0052, 16);
  b.addChamferBoxW(ox - 0.022, ox + 0.020, -0.0055, 0.0055, oz - 0.005, oz + 0.005, 0.0010);

  // Heavy match-grade curved sniper trigger blade
  b.addExtrudeYW([
    [ox - 0.0045, oz - 0.002],
    [ox + 0.0045, oz - 0.002],
    [ox + 0.0020, oz - 0.018],
    [ox + 0.0065, oz - 0.031],
    [ox + 0.0135, oz - 0.039],
    [ox + 0.0095, oz - 0.042],
    [ox - 0.0005, oz - 0.033],
    [ox - 0.0055, oz - 0.019],
  ], -0.0042, 0.0042, 0.0009);

  return b;
}

function buildFireSelector() {
  // Left-side (+Y) Barrett M82A1 Thumb Safety Lever
  const ox = -0.135, oz = -0.024;
  const b = new MeshBuilder([ox, 0, oz]);
  b.setMat(0);

  b.addCylinderW([ox, -0.0272, oz], [ox, 0.0272, oz], 0.0055, 0.0055, 18);
  // Left-side (+Y) sculpted Barrett thumb safety lever
  b.addExtrudeYW([
    [ox + 0.012, oz],
    [ox + 0.005, oz + 0.0065],
    [ox - 0.024, oz + 0.0052],
    [ox - 0.026, oz - 0.0018],
    [ox - 0.020, oz - 0.0065],
    [ox + 0.005, oz - 0.0065],
  ], 0.0268, 0.0342, 0.0012);

  return b;
}

function buildBoltCatch() {
  // Left-side (+Y) Heavy Steel Bolt Hold-Open Latch Paddle
  const ox = -0.018, oy = 0.025, oz = 0.002;
  const b = new MeshBuilder([ox, oy, oz]);
  b.setMat(0);

  b.addChamferBoxW(ox - 0.005, ox + 0.005, oy - 0.005, oy + 0.005, oz - 0.006, oz + 0.006, 0.0008);
  b.addChamferBoxW(ox - 0.011, ox + 0.011, oy + 0.002, oy + 0.0095, oz + 0.002, oz + 0.022, 0.0012);
  for (let i = 0; i < 3; i++) {
    const rz = oz + 0.006 + i * 0.0052;
    b.addBoxW(ox - 0.009, ox + 0.009, oy + 0.0092, oy + 0.0108, rz - 0.0012, rz + 0.0012);
  }
  b.addChamferBoxW(ox - 0.007, ox + 0.007, oy + 0.002, oy + 0.0082, oz - 0.014, oz - 0.001, 0.0010);

  return b;
}

function buildMagazineM82() {
  // HUGE Heavy Rectangular 10-Round Stamped Steel .50 BMG Box Magazine!
  // Fits cleanly inside LowerReceiver magwell (X = -0.025..+0.131, Y = +/-0.0235, Z = -0.078..+0.004)
  // Extends down to Z = -0.236 (unmistakably gigantic Barrett .50 box mag, clears floorY = -0.38!)
  const ox = 0.053, oz = -0.078;
  const b = new MeshBuilder([ox, 0, oz]);
  b.setMat(0);

  const halfLen = 0.076; // 152 mm long front-to-back for 138 mm .50 BMG!
  const halfW = 0.0222;  // 44.4 mm wide heavy double-stack steel body!
  const c = 0.0038;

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

  // Straight upper insertion tower + subtle iconic Barrett slight forward-canted lower body
  const tilt = 0.065;
  const rings = [
    makeRing(0.053,  0.002, 0.0,  0.97, 0.94),
    makeRing(0.053, -0.012, 0.0,  1.00, 1.00),
    makeRing(0.053, -0.080, 0.0,  1.00, 1.00),
    makeRing(0.057, -0.155, tilt * 0.5, 1.00, 1.00),
    makeRing(0.062, -0.228, tilt, 1.00, 1.00),
  ];
  b.addLoftedRingsW(rings, true, true);

  // Heavy Welded Steel Floorplate Basepad with Flared Lip
  b.setMat(1);
  const fpRings = [
    makeRing(0.0625, -0.228, tilt, 1.045, 1.09),
    makeRing(0.0632, -0.239, tilt, 1.045, 1.09),
  ];
  b.addLoftedRingsW(fpRings, true, true);

  // Heavy Stamped Vertical Steel Stiffening Ribs on Left (+Y) & Right (-Y) Faces (3 ribs per side!)
  b.setMat(0);
  const ribOffsets = [-0.044, 0.000, 0.044];
  for (const side of [-1, 1]) {
    for (const dxOff of ribOffsets) {
      const rH = 0.0068;
      const yIn = side * (halfW - 0.0008);
      const yOut = side * (halfW + 0.0026);
      const makeRibRing = (cx, cz, ang) => {
        const cosT = Math.cos(ang), sinT = Math.sin(ang);
        const rx = cx + dxOff * cosT;
        const rz = cz + dxOff * sinT;
        const p = (dx, y) => [rx + dx * cosT, y, rz + dx * sinT];
        return side > 0
          ? [p(rH, yOut), p(rH, yIn), p(-rH, yIn), p(-rH, yOut)]
          : [p(rH, yIn), p(rH, yOut), p(-rH, yOut), p(-rH, yIn)];
      };
      b.addLoftedRingsW([
        makeRibRing(0.053, -0.086, 0.0),
        makeRibRing(0.057, -0.155, tilt * 0.5),
        makeRibRing(0.0615, -0.222, tilt),
      ], true, true);
    }
  }

  return b;
}

function buildChamberRound50BMG() {
  // GIANT 138.4 mm .50 BMG (12.7x99mm) Cartridge seated cleanly in front of bolt face (+0.056) inside ejection port!
  const cz = BARREL_AXIS_Z;
  const xBase = 0.057; // spans X = +0.057 .. +0.1954 (brass base in open port, spitzer tip entering breech!)
  const b = new MeshBuilder([xBase + 0.0692, 0, cz]);

  // Massive 99.3 mm Bottleneck Brass Case (20.42 mm rim/base dia -> 14.22 mm neck dia!)
  b.setMat(0);
  b.addRevolveXW([
    [xBase + 0.0000, 0.00990],
    [xBase + 0.0022, 0.01021], // 20.42 mm rim
    [xBase + 0.0026, 0.00865], // extractor groove
    [xBase + 0.0068, 0.00865],
    [xBase + 0.0086, 0.01018], // case head body
    [xBase + 0.0758, 0.00938], // long tapered brass body
    [xBase + 0.0848, 0.00711], // bottleneck shoulder
    [xBase + 0.0993, 0.00711], // case mouth
  ], 28, 0, cz, false);

  // Massive 58 mm Copper-Jacketed M33 Spitzer Projectile (protruding 39.1 mm beyond case mouth!)
  b.setMat(1);
  b.addRevolveXW([
    [xBase + 0.0990, 0.00650],
    [xBase + 0.1065, 0.00642],
    [xBase + 0.1160, 0.00545],
    [xBase + 0.1255, 0.00385],
    [xBase + 0.1335, 0.00185],
    [xBase + 0.1384, 0.00000],
  ], 28, 0, cz, false);

  return b;
}

function buildBrassCasing50BMG() {
  // Accurate Massive 12.7x99mm (.50 BMG) Spent Bottleneck Brass Casing centered at EXACT (0, 0, 0)!
  // Case length = 99.3 mm (-0.04965 .. +0.04965), base dia = 20.42 mm, hollow mouth ID = 12.7 mm!
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const x0 = -0.04965;
  b.addRevolveXW([
    [x0 + 0.0000, 0.00405],
    [x0 + 0.0000, 0.00985],
    [x0 + 0.0008, 0.01021], // 20.42 mm rim
    [x0 + 0.0024, 0.01021],
    [x0 + 0.0028, 0.00865], // extractor groove
    [x0 + 0.0068, 0.00865],
    [x0 + 0.0086, 0.01018], // thick case web
    [x0 + 0.0758, 0.00938], // tapered brass body
    [x0 + 0.0848, 0.00711], // bottleneck shoulder
    [x0 + 0.0993, 0.00711], // case mouth outer lip
    [x0 + 0.0993, 0.00635], // true hollow 12.7 mm inner neck!
    [x0 + 0.0820, 0.00635],
    [x0 + 0.0730, 0.00780],
    [x0 + 0.0125, 0.00780], // thick solid brass web interior
    [x0 + 0.0125, 0.00120],
    [x0 + 0.0024, 0.00120],
    [x0 + 0.0024, 0.00405], // recessed large .50 BMG primer pocket
  ], 32, 0, 0, true);

  // Large .50 BMG Boxer Primer Cup (8.0 mm diameter)
  b.setMat(1);
  b.addRevolveXW([
    [x0 + 0.0004, 0.00398],
    [x0 + 0.0022, 0.00398],
  ], 20, 0, 0, false);

  return b;
}

// ============================================================================
// Studio Lighting & Multi-Angle CAD Verification Renders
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

  addArea('KeyLight',  [0.35, -1.65, 0.90],  [0.18, 0.0, 0.02], 75, 1.3, [0.92, 0.97, 1.0]);
  addArea('RimTop',    [-0.15, 0.65, 1.25],  [0.18, 0.0, 0.02], 55, 1.5, [0.45, 1.0, 0.78]);
  addArea('FillLeft',  [0.20, 1.55, 0.45],   [0.18, 0.0, 0.02], 42, 1.2, [0.85, 0.92, 1.0]);
  addArea('BackRim',   [1.15, -0.75, 0.35],  [0.35, 0.0, 0.02], 35, 0.8, [1.0, 0.78, 0.48]);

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
const glbPath = opts.glbPath || 'web/firearms/m82/model.glb';
const renderDir = opts.renderDir || null;
const parentMuzzleToBarrel = Boolean(opts.parentMuzzleToBarrel); // default false: top-level sibling per @platform-engine #81!
const parentChargingToBcg = opts.parentChargingToBcg !== false;  // default true: reciprocating M82 handle parented to BCG!

await ba.session.reset({ width: 1280, height: 720, fps: 24 });

const mats = createMaterials();

// Exterior Opaque CAD Shells
const lowerObj = await commitMesh('LowerReceiver', buildLowerReceiver(), [0, 0, 0], [mats.gunmetal, mats.polymer, mats.steelDark], { smooth: false });
const gripObj = await commitMesh('PistolGrip', buildPistolGrip(), [0, 0, 0], [mats.polymer, mats.gunmetal], { smooth: true, edgeSplitAngleDeg: 35 });
const bipodObj = await commitMesh('Bipod_M82', buildBipodM82(), [0, 0, 0], [mats.steelDark, mats.gunmetal], { smooth: true, edgeSplitAngleDeg: 34 });
const scopeObj = await commitMesh('Optic_Scope', buildOpticScope(), [0, 0, 0], [mats.gunmetal, mats.steelDark, mats.opticGlass], { smooth: true, edgeSplitAngleDeg: 34 });

// Translucent CAD Cutaway Upper Receiver
const upperObj = await commitMesh('UpperReceiver', buildUpperReceiver(), [0, 0, 0], [mats.translucentShell], { smooth: false });

// Dynamic Short-Recoil Fluted 29" Barrel + Muzzle Hierarchy
const barrelObj = await commitMesh('Barrel_Assembly', buildBarrelAssembly(), [BARREL_BREECH_X, 0, BARREL_AXIS_Z], [mats.amberMech], { smooth: true, edgeSplitAngleDeg: 34 });

const muzzleAnchor = parentMuzzleToBarrel
  ? createEmpty('MuzzleAnchor', [BARREL_LEN_29, 0, 0], barrelObj)
  : createEmpty('MuzzleAnchor', [MUZZLE_ANCHOR_X, 0, BARREL_AXIS_Z], null);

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
const muzzleTip = createEmpty('MuzzleTip', [BRAKE_LENGTH, 0, 0], muzzleAnchor);

// Articulated Animated Internals & Controls
const bcgObj = await commitMesh('BoltCarrierGroup', buildBoltCarrierGroup(), [0, 0, BARREL_AXIS_Z], [mats.amberMech, mats.stainless], { smooth: true, edgeSplitAngleDeg: 32 });
const bufSprObj = await commitMesh('BufferSpring', buildBufferSpring(), [SPRING_REAR_X, 0, BARREL_AXIS_Z], [mats.amberMech], { smooth: true, edgeSplitAngleDeg: 45 });
const chObj = await commitMesh('ChargingHandle', buildChargingHandle(), [-0.044, -0.022, BARREL_AXIS_Z], [mats.steelDark, mats.phosphorAccent], { smooth: true, edgeSplitAngleDeg: 34 });
if (parentChargingToBcg) {
  chObj.parent = bcgObj;
  chObj.matrix_parent_inverse = Matrix.Identity(4);
  chObj.location = [-0.044, -0.022, 0];
}
const trigObj = await commitMesh('Trigger', buildTrigger(), [-0.095, 0, -0.030], [mats.amberMech], { smooth: false });
const selObj = await commitMesh('FireSelector', buildFireSelector(), [-0.135, 0, -0.024], [mats.amberMech], { smooth: false });
const catchObj = await commitMesh('BoltCatch', buildBoltCatch(), [-0.018, 0.025, 0.002], [mats.amberMech], { smooth: false });
const magObj = await commitMesh('Magazine_M82', buildMagazineM82(), [0.053, 0, -0.078], [mats.gunmetal, mats.steelDark], { smooth: false });
const roundObj = await commitMesh('ChamberRound_50BMG', buildChamberRound50BMG(), [0.057 + 0.0692, 0, BARREL_AXIS_Z], [mats.brass, mats.copper], { smooth: true, edgeSplitAngleDeg: 35 });

// Anchors & Isolated .50 BMG Brass Casing Prototype
const ejectionAnchor = createEmpty('EjectionPortAnchor', [0.090, -0.032, BARREL_AXIS_Z]);
const brassObj = await commitMesh('BrassCasing_50BMG', buildBrassCasing50BMG(), [0, 0, 0], [mats.brass, mats.copper], { smooth: true, edgeSplitAngleDeg: 35 });

C.view_layer.update();

// Optional Multi-Angle Visual Verification Contact Sheets
const renders = {};
if (renderDir) {
  setupStudioLighting();

  // Sheet 1: Full-Rifle 6-Angle Overview (Iconic Arrowhead Tank Brake mounted!)
  setVisibility(['Muzzle_A2', 'Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles', 'BrassCasing_50BMG'], false);
  setVisibility(['Muzzle_Brake'], true);
  C.view_layer.update();

  const sheet1Path = `${renderDir}/m82_overview_sheet.png`;
  await ba.render.contact_sheet({
    path: sheet1Path,
    preset: 'eevee_fast',
    cols: 3,
    tile_width: 560,
    tile_height: 360,
    title: 'Barrett M82A1 .50 BMG — 6-Angle Articulated CAD Overview (Arrowhead Tank Brake)',
    views: [
      { label: 'Right / Ejection Side',   location: [0.25, -2.28, 0.02],  target: [0.25, 0.0, -0.04], lens: 48 },
      { label: 'Left Side (Safety/Mag)',  location: [0.25,  2.28, 0.02],  target: [0.25, 0.0, -0.04], lens: 48 },
      { label: 'Front 3/4 Tactical',      location: [1.56, -1.62, 0.40],  target: [0.24, 0.0, -0.04], lens: 46 },
      { label: 'Rear 3/4 Tactical',       location: [-1.14, -1.36, 0.36], target: [0.20, 0.0, -0.03], lens: 46 },
      { label: 'Upper Receiver Cutaway',  location: [-0.04, -0.78, 0.14], target: [-0.04, 0.0, 0.03], lens: 58 },
      { label: 'Shooter POV (Scope ADS)', location: [-0.49,  0.00, 0.126], target: [0.40, 0.0, 0.126], lens: 48, clip_start: 0.02 },
    ],
  });
  renders.overviewSheet = sheet1Path;

  // Sheet 2: Arrowhead Tank Brake, Bare Crown, QDL .50 Suppressor (9 Baffles), Short-Recoil + Bolt Stroke, X-Ray Internals & .50 BMG Brass Macro
  const tilePaths = [];

  // Tile A: Iconic Dual-Baffle Swept Arrowhead Tank Brake Close-Up
  setVisibility(['Muzzle_Brake'], true);
  setVisibility(['Muzzle_A2', 'Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles', 'BrassCasing_50BMG'], false);
  const pBrake = `${renderDir}/_tile_arrowhead_brake.png`;
  await ba.render.frame({
    path: pBrake, preset: 'eevee_fast', width: 560, height: 360,
    view: { location: [1.10, -0.34, 0.14], target: [0.91, 0.0, BARREL_AXIS_Z], lens: 62, clip_start: 0.01 },
  });
  tilePaths.push({ path: pBrake, label: 'Muzzle_Brake: Arrowhead Tank Brake' });

  // Tile B: Heavy Fluted Barrel + Bare Target Crown (Muzzle_A2)
  setVisibility(['Muzzle_Brake'], false);
  setVisibility(['Muzzle_A2'], true);
  const pA2 = `${renderDir}/_tile_bare_crown.png`;
  await ba.render.frame({
    path: pA2, preset: 'eevee_fast', width: 560, height: 360,
    view: { location: [1.00, -0.32, 0.12], target: [0.80, 0.0, BARREL_AXIS_Z], lens: 62, clip_start: 0.01 },
  });
  tilePaths.push({ path: pA2, label: 'Muzzle_A2: Bare Crown + Fluted Barrel' });

  // Tile C: QDL .50 BMG Suppressor Translucent Can + 9 Conical Baffles
  setVisibility(['Muzzle_A2'], false);
  setVisibility(['Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles'], true);
  const pSupp = `${renderDir}/_tile_qdl_suppressor.png`;
  await ba.render.frame({
    path: pSupp, preset: 'eevee_fast', width: 560, height: 360,
    view: { location: [1.18, -0.56, 0.17], target: [1.02, 0.0, BARREL_AXIS_Z], lens: 58, clip_start: 0.01 },
  });
  tilePaths.push({ path: pSupp, label: 'QDL .50 Suppressor + 9 Conical Baffles' });

  // Tile D: Full Short-Recoil Stroke (-26mm Barrel + -145mm BCG + Twin Recoil Springs 0.55x!)
  setVisibility(['Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles'], false);
  setVisibility(['Muzzle_Brake'], true);
  barrelObj.location = [BARREL_BREECH_X - BARREL_RECIP_M, 0, BARREL_AXIS_Z];
  if (!parentMuzzleToBarrel) {
    muzzleAnchor.location = [MUZZLE_ANCHOR_X - BARREL_RECIP_M, 0, BARREL_AXIS_Z];
  }
  bcgObj.location = [-BOLT_TRAVEL_M, 0, BARREL_AXIS_Z];
  if (!parentChargingToBcg) {
    chObj.location = [-0.044 - BOLT_TRAVEL_M, -0.022, BARREL_AXIS_Z];
  }
  bufSprObj.scale = [0.55, 1.0, 1.0];
  C.view_layer.update();
  const pRecoil = `${renderDir}/_tile_recoil_stroke.png`;
  await ba.render.frame({
    path: pRecoil, preset: 'eevee_fast', width: 560, height: 360,
    view: { location: [-0.10, -0.82, 0.13], target: [-0.10, 0.0, 0.028], lens: 58, clip_start: 0.01 },
  });
  tilePaths.push({ path: pRecoil, label: 'Recoil Stroke (-26mm Bbl / -145mm BCG)' });

  // Restore neutral rest pose
  barrelObj.location = [BARREL_BREECH_X, 0, BARREL_AXIS_Z];
  if (!parentMuzzleToBarrel) {
    muzzleAnchor.location = [MUZZLE_ANCHOR_X, 0, BARREL_AXIS_Z];
  }
  bcgObj.location = [0, 0, BARREL_AXIS_Z];
  if (!parentChargingToBcg) {
    chObj.location = [-0.044, -0.022, BARREL_AXIS_Z];
  }
  bufSprObj.scale = [1.0, 1.0, 1.0];
  C.view_layer.update();

  // Tile E: Internals X-Ray (Twin Parallel Recoil Springs + Massive BCG + Breech + 138mm .50 BMG Round)
  setVisibility(['UpperReceiver'], false);
  const pXray = `${renderDir}/_tile_internals_xray.png`;
  await ba.render.frame({
    path: pXray, preset: 'eevee_fast', width: 560, height: 360,
    view: { location: [-0.04, -0.82, 0.16], target: [-0.04, 0.0, 0.028], lens: 56, clip_start: 0.01 },
  });
  tilePaths.push({ path: pXray, label: 'Internals X-Ray (Twin Springs/BCG/.50)' });
  setVisibility(['UpperReceiver'], true);

  // Tile F: Isolated 12.7x99mm (.50 BMG) Brass Casing Prototype Macro (at exact origin)
  setVisibility(EXPORT_OBJECTS, false);
  setVisibility(['BrassCasing_50BMG'], true);
  const pBrass = `${renderDir}/_tile_brass_50bmg.png`;
  await ba.render.frame({
    path: pBrass, preset: 'eevee_fast', width: 560, height: 360,
    view: { location: [0.115, -0.185, 0.068], target: [0.0, 0.0, 0.0], lens: 76, clip_start: 0.005 },
  });
  tilePaths.push({ path: pBrass, label: 'BrassCasing_50BMG Macro (99.3mm)' });

  const sheet2Path = `${renderDir}/m82_details_sheet.png`;
  await ba.render.contact_sheet({
    path: sheet2Path,
    images: tilePaths.map(t => t.path),
    labels: tilePaths.map(t => t.label),
    cols: 3,
    tile_width: 560,
    tile_height: 360,
    title: 'Barrett M82A1 .50 BMG — Tank Brake, QDL 9-Baffle Can, Short-Recoil & .50 Brass',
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
  overallLengthM: (MUZZLE_ANCHOR_X + BRAKE_LENGTH) - (-0.482),
  barrel_axis_z: BARREL_AXIS_Z,
  rail_top_z: RAIL_TOP_Z,
  scope_axis_z: SCOPE_AXIS_Z,
  parentMuzzleToBarrel,
  parentChargingToBcg,
  anchors_blender: {
    Barrel_Assembly: [BARREL_BREECH_X, 0, BARREL_AXIS_Z],
    MuzzleAnchor_world: [MUZZLE_ANCHOR_X, 0, BARREL_AXIS_Z],
    MuzzleTip_brake_world: [MUZZLE_ANCHOR_X + BRAKE_LENGTH, 0, BARREL_AXIS_Z],
    EjectionPortAnchor: [0.090, -0.032, BARREL_AXIS_Z],
    BufferSpring: [SPRING_REAR_X, 0, BARREL_AXIS_Z],
    ChargingHandle: [-0.044, -0.022, BARREL_AXIS_Z],
    Trigger_pin: [-0.095, 0, -0.030],
    FireSelector_axis: [-0.135, 0, -0.024],
    BoltCatch_pin: [-0.018, 0.025, 0.002],
  },
  renders,
  exportInfo,
};
