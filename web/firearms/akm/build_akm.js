/**
 * Articulated 3D AKM (7.62x39mm Soviet) Procedural CAD Asset Generator
 * Target runtime: Baku (headless Blender 5.3 Psychoscript)
 *
 * Coordinate Contract (Blender -> glTF Y-up):
 *   Scale: 1.0 = 1.0 m (16.34" AKM + slant compensator = 0.883 m)
 *   +X = muzzle, -X = buttstock
 *   +Z = top sight line (-> +Y in glTF), -Z = magazine (-> -Y in glTF)
 *   -Y = right / ejection / charging handle / selector side (-> +Z in glTF, facing Three.js camera)
 *   +Y = left side (-> -Z in glTF)
 *
 * Usage via Baku CLI:
 *   BAKU_RUNTIME_DIR=/tmp/baku ba --session physfx-akm script --root /path/to/repo \
 *     web/firearms/akm/build_akm.js \
 *     --params '{"exportGlb":true,"glbPath":"web/firearms/akm/model.glb"}'
 */

const BARREL_AXIS_Z = 0.024;        // Bore & rotating bolt centerline
const GAS_AXIS_Z = 0.049;           // Long-stroke gas piston & gas tube centerline (+25 mm over bore)
const BARREL_BREECH_X = 0.072;      // Barrel_Assembly origin inside front trunnion
const MUZZLE_ANCHOR_X = 0.487;      // MuzzleAnchor world X (16.34" = 0.415 m barrel)
const SLANT_COMP_LEN = 0.028;       // MuzzleTip local X under MuzzleAnchor
const RECOIL_SPRING_REAR_X = -0.134;// BufferSpring origin at rear trunnion recoil guide block
const RECOIL_SPRING_LEN = 0.204;    // Compresses cleanly to ~0.50x on -0.102 m BCG stroke

const EXPORT_OBJECTS = [
  // Exterior opaque CAD shell
  'LowerReceiver',
  'Stock_AKM',
  'Handguard_AKM',
  'PistolGrip_AKM',
  'RearSight_Tangent',
  'GasBlock_AKM',
  'FrontSight_AKM',
  // Translucent CAD cutaway shells
  'DustCover',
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
  'BufferSpring',
  'FireSelector',
  'Trigger',
  'MagCatch',
  'Magazine_AKM',
  'ChamberRound_762',
  // Anchors & casing prototype
  'EjectionPortAnchor',
  'BrassCasing_762x39',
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

  /**
   * Slanted hollow cylinder along X where front face x1(ang) = xBase + slantSlope * dir(ang).
   * Used for the iconic 45-degree AKM slant muzzle compensator!
   */
  addSlantedTubeXW(x0, x1Fn, rIn, rOut, segs = 32, cy = 0, cz = 0) {
    const o0 = [], o1 = [], i0 = [], i1 = [];
    for (let s = 0; s < segs; s++) {
      const a = (s / segs) * Math.PI * 2;
      const ca = Math.cos(a), sa = Math.sin(a);
      const x1o = x1Fn(ca, sa, rOut);
      const x1i = x1Fn(ca, sa, rIn);
      o0.push(this.addVertW(x0, cy + rOut * ca, cz + rOut * sa));
      o1.push(this.addVertW(x1o, cy + rOut * ca, cz + rOut * sa));
      i0.push(this.addVertW(x0, cy + rIn * ca, cz + rIn * sa));
      i1.push(this.addVertW(x1i, cy + rIn * ca, cz + rIn * sa));
    }
    for (let s = 0; s < segs; s++) {
      const s2 = (s + 1) % segs;
      this.addQuad(o0[s], o0[s2], o1[s2], o1[s]); // outer
      this.addQuad(i0[s2], i0[s], i1[s], i1[s2]); // inner bore
      this.addQuad(o1[s], o1[s2], i1[s2], i1[s]); // front slanted crown
      this.addQuad(o0[s2], o0[s], i0[s], i0[s2]); // rear face
    }
    return this;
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
// Materials (Soviet AKM Tactical CAD Palette: Blued Steel + Laminated Wood)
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
    stampedSteel: makeMaterial('AKM_Stamped_Steel', {
      color: [0.055, 0.072, 0.088, 1.0],
      metallic: 0.84,
      roughness: 0.34,
    }),
    steelDark: makeMaterial('AKM_Steel_Dark', {
      color: [0.085, 0.105, 0.125, 1.0],
      metallic: 0.90,
      roughness: 0.28,
    }),
    woodLaminate: makeMaterial('AKM_Russian_Wood', {
      color: [0.22, 0.095, 0.042, 1.0],
      metallic: 0.08,
      roughness: 0.44,
    }),
    bakelite: makeMaterial('AKM_Bakelite', {
      color: [0.25, 0.075, 0.032, 1.0],
      metallic: 0.10,
      roughness: 0.38,
    }),
    chrome: makeMaterial('AKM_Chrome_Piston', {
      color: [0.62, 0.68, 0.72, 1.0],
      metallic: 0.96,
      roughness: 0.18,
    }),
    translucentShell: makeMaterial('CAD_Cutaway_Glass', {
      color: [0.07, 0.26, 0.22, 1.0],
      metallic: 0.25,
      roughness: 0.22,
      alpha: 0.32,
      emissionColor: [0.12, 0.85, 0.55, 1.0],
      emissionStrength: 0.15,
    }),
    amberMech: makeMaterial('CAD_Internal_Amber', {
      color: [0.92, 0.52, 0.08, 1.0],
      metallic: 0.85,
      roughness: 0.26,
      emissionColor: [0.96, 0.58, 0.07, 1.0],
      emissionStrength: 0.58,
    }),
    phosphorAccent: makeMaterial('CAD_Phosphor_Accent', {
      color: [0.18, 0.90, 0.58, 1.0],
      metallic: 0.4,
      roughness: 0.3,
      emissionColor: [0.22, 0.95, 0.61, 1.0],
      emissionStrength: 0.48,
    }),
    brass762: makeMaterial('CAD_Brass_762x39', {
      color: [0.86, 0.62, 0.20, 1.0],
      metallic: 0.92,
      roughness: 0.22,
      emissionColor: [0.85, 0.58, 0.14, 1.0],
      emissionStrength: 0.26,
    }),
    copper: makeMaterial('CAD_Copper_FMJ', {
      color: [0.82, 0.36, 0.16, 1.0],
      metallic: 0.92,
      roughness: 0.24,
      emissionColor: [0.85, 0.35, 0.12, 1.0],
      emissionStrength: 0.25,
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
// AKM Part Builders (Authentic Stamped Izhmash 1959 AKM 7.62x39mm)
// ============================================================================

function buildLowerReceiver() {
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const xRear = -0.138;
  const xFront = 0.112;
  const yOut = 0.0175;
  const yIn = 0.0144;
  const zBot = -0.016;
  const zTop = 0.036;
  const eps = 0.00025;

  // 1. Stamped Sheet-Metal Receiver Side Walls (Left +Y & Right -Y)
  // Left wall full height to zTop = 0.036
  b.addChamferBoxW(xRear, xFront, yIn, yOut, zBot, zTop, 0.0010);
  // Right wall (-Y): slightly lower rail under ejection cutout (x = -0.068..+0.086 -> z = 0.023)
  b.addChamferBoxW(xRear, -0.068, -yOut, -yIn, zBot, zTop, 0.0010);
  b.addChamferBoxW(-0.068 + eps, 0.086 - eps, -yOut, -yIn, zBot, 0.0235, 0.0009);
  b.addChamferBoxW(0.086, xFront, -yOut, -yIn, zBot, zTop, 0.0010);

  // 2. Bottom Floor Plates (leaving open trigger slot x = -0.052..-0.016 & open magwell x = +0.018..+0.088)
  b.addBoxW(xRear + eps, -0.052, -(yIn + 0.0005), yIn + 0.0005, zBot, zBot + 0.0032);
  b.addBoxW(-0.016, 0.018, -(yIn + 0.0005), yIn + 0.0005, zBot, zBot + 0.0032);
  b.addBoxW(0.088, xFront - eps, -(yIn + 0.0005), yIn + 0.0005, zBot, zBot + 0.0032);

  // 3. Internal Forged Front Trunnion Block (supports Barrel_Assembly at x = +0.072..+0.112)
  b.setMat(1);
  b.addBoxW(0.086, xFront - eps, -(yIn - 0.0004), yIn - 0.0004, zBot + 0.0028, 0.010);
  b.addBoxW(0.086, xFront - eps, 0.0096, yIn - 0.0004, 0.010, zTop - 0.001);
  b.addBoxW(0.086, xFront - eps, -(yIn - 0.0004), -0.0096, 0.010, zTop - 0.001);
  // Internal Rear Trunnion Block (holds recoil spring guide & stock tang at x = -0.138..-0.114)
  b.addBoxW(xRear + eps, -0.114, -(yIn - 0.0004), yIn - 0.0004, zBot + 0.0030, zTop - 0.0020);
  // Rear upper stock mounting tang protruding rearward into wooden stock
  b.addChamferBoxW(-0.172, -0.136, -0.0078, 0.0078, 0.0285, 0.0352, 0.0010);
  // Stationary Rear Square Dust-Cover Retaining Button protruding out rear of receiver!
  b.addChamferBoxW(-0.1455, -0.1355, -0.0050, 0.0050, 0.0410, 0.0495, 0.0008);

  // Internal stamped guide rails along both receiver walls for BCG
  b.addBoxW(-0.113, 0.085, 0.0102, yIn - 0.0002, 0.0265, 0.0305);
  b.addBoxW(-0.113, 0.085, -(yIn - 0.0002), -0.0102, 0.0185, 0.0225);

  // 4. Iconic AKM Oval Stamped Magwell Dimples (Both Sides — crisp raised lip + recessed dark pocket!)
  b.setMat(0);
  for (const side of [-1, 1]) {
    const yBase = side * (yOut - 0.0003);
    const yRidge = side * (yOut + 0.0020);
    const y0 = Math.min(yBase, yRidge);
    const y1 = Math.max(yBase, yRidge);
    // Crisp beveled oval perimeter frame around x = +0.028..+0.076, z = -0.010..+0.009
    b.addChamferBoxW(0.032, 0.072, y0, y1, 0.0058, 0.0092, 0.0009);
    b.addChamferBoxW(0.032, 0.072, y0, y1, -0.0102, -0.0068, 0.0009);
    b.addChamferBoxW(0.027, 0.0335, y0, y1, -0.0078, 0.0068, 0.0009);
    b.addChamferBoxW(0.0705, 0.077, y0, y1, -0.0078, 0.0068, 0.0009);
    // Dark stamped inner depression plate inside oval dimple
    b.setMat(1);
    const yIn0 = side > 0 ? yOut - 0.0002 : -(yOut + 0.0006);
    const yIn1 = side > 0 ? yOut + 0.0006 : -(yOut - 0.0002);
    b.addBoxW(0.034, 0.070, yIn0, yIn1, -0.0066, 0.0056);
    b.setMat(0);
  }

  // 5. Authentic Izhmash AKM Dome Rivet Pattern + Fire-Control Axis Pins
  b.setMat(1);
  const rivetCoords = [
    // 3 Front trunnion rivets
    [0.092, 0.020],
    [0.105, 0.024],
    [0.101, -0.005],
    // Center support rivet
    [0.014, -0.008],
    // 2 Rear trunnion rivets
    [-0.126, 0.022],
    [-0.114, 0.008],
    // Trigger-guard / pistol-grip reinforcement plate rivets
    [-0.064, -0.011],
  ];
  for (const [rx, rz] of rivetCoords) {
    b.addCylinderW([rx, -(yOut + 0.0018), rz], [rx, yOut + 0.0018, rz], 0.0026, 0.0026, 12);
  }
  // Fire-control hammer & trigger axis pins + auto-sear pin
  b.addCylinderW([-0.032, -(yOut + 0.0016), -0.005], [-0.032, yOut + 0.0016, -0.005], 0.0030, 0.0030, 12);
  b.addCylinderW([-0.056, -(yOut + 0.0016), 0.004], [-0.056, yOut + 0.0016, 0.004], 0.0030, 0.0030, 12);
  b.addCylinderW([0.004, -(yOut + 0.0014), 0.017], [0.004, yOut + 0.0014, 0.017], 0.0022, 0.0022, 10);

  // 6. Right-Side (-Y) Selector Stop Bracket & АВ/ОД Detent Grooves
  b.setMat(0);
  // Selector stop plate under trigger guard on right side
  b.addChamferBoxW(0.018, 0.034, -0.0215, -0.0172, -0.0175, -0.0135, 0.0006);
  // Selector detent indicator bosses (AUTO middle, SEMI lower)
  b.setMat(1);
  b.addChamferBoxW(0.016, 0.030, -0.0186, -0.0172, -0.0015, 0.0010, 0.0004);
  b.addChamferBoxW(0.016, 0.030, -0.0186, -0.0172, -0.0115, -0.0090, 0.0004);

  // 7. Stamped AKM Trigger Guard Loop & Magazine Catch Housing Bracket
  b.setMat(0);
  // Bottom riveted reinforcement plate under receiver
  b.addChamferBoxW(-0.088, 0.019, -0.0142, 0.0142, -0.0186, -0.0156, 0.0008);
  // Iconic bent sheet-metal AKM trigger guard loop
  b.addExtrudeYW([
    [-0.068, -0.017],
    [-0.058, -0.017],
    [-0.055, -0.048],
    [-0.006, -0.048],
    [-0.002, -0.017],
    [0.004, -0.017],
    [0.000, -0.053],
    [-0.061, -0.053],
  ], -0.0068, 0.0068, 0.0010);

  // Stamped U-shaped mag-catch guard housing right behind magwell (x = +0.001..+0.018)
  b.addBoxW(0.000, 0.018, 0.0052, 0.0086, -0.036, -0.016);
  b.addBoxW(0.000, 0.018, -0.0086, -0.0052, -0.036, -0.016);
  // Magwell front reinforcement lip
  b.addChamferBoxW(0.086, 0.098, -0.0158, 0.0158, -0.0205, -0.0155, 0.0008);

  return b;
}

function buildDustCover() {
  // Translucent CAD Cutaway Shell: Iconic Ribbed Stamped Sheet-Metal AKM Top Cover!
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const xRear = -0.140;
  const xFront = 0.099;
  const xSlotRear = -0.068; // clears reciprocating charging handle at full -0.102 m stroke!
  const xSlotFront = 0.084;
  const yOut = 0.0182;
  const yIn = 0.0162;

  // Dome cross-section arch (centered around y = 0, z = 0.036 -> dome peak z = 0.0615)
  // Built as smooth multi-segment arch from left skirt (+Y, z=0.035) over top to right skirt (-Y)
  const buildDomeSpan = (x0, x1, rightBottomZ, isRib = false) => {
    const rAdd = isRib ? 0.0019 : 0.0;
    const thick = isRib ? 0.0022 : 0.0019;
    // Left side wall + top arch + right wall down to rightBottomZ
    // Parametric points (y, z) from left bottom (+Y) over top to right bottom (-Y)
    const archPtsOut = [
      [ yOut + rAdd, 0.0352],
      [ yOut + rAdd, 0.0465],
      [ 0.0155 + rAdd * 0.85, 0.0550 + rAdd * 0.55],
      [ 0.0095 + rAdd * 0.5,  0.0598 + rAdd * 0.85],
      [ 0.0000,               0.0616 + rAdd],
      [-0.0095 - rAdd * 0.5,  0.0598 + rAdd * 0.85],
      [-0.0155 - rAdd * 0.85, 0.0550 + rAdd * 0.55],
      [-(yOut + rAdd),        Math.max(rightBottomZ, 0.0465)],
    ];
    if (rightBottomZ < 0.0460) {
      archPtsOut.push([-(yOut + rAdd), rightBottomZ]);
    }
    const archPtsIn = [];
    for (let i = archPtsOut.length - 1; i >= 0; i--) {
      const [py, pz] = archPtsOut[i];
      // Offset inward toward dome center (0, 0.038)
      const dy = py - 0.0;
      const dz = pz - 0.038;
      const dl = Math.hypot(dy, dz) || 1;
      archPtsIn.push([py - (dy / dl) * thick, pz - (dz / dl) * thick]);
    }
    const poly = archPtsOut.concat(archPtsIn);
    b.addExtrudeXW(poly, x0, x1);
  };

  // Rear closed section (behind ejection slot, full right wall down to z = 0.0352)
  buildDomeSpan(xRear, xSlotRear, 0.0352, false);
  // Mid section OVER open right-side ejection & charging-handle slot (right edge raised to z = 0.0485!)
  buildDomeSpan(xSlotRear + 0.0003, xSlotFront - 0.0003, 0.0485, false);
  // Front closed collar meeting RearSight_Tangent block
  buildDomeSpan(xSlotFront, xFront, 0.0352, false);

  // Rear closed end wall of dust cover (leaving cutout for recoil spring lock button at z = 0.039..0.049!)
  b.addExtrudeXW([
    [ yOut, 0.0352],
    [ yOut, 0.0465],
    [ 0.0155, 0.0550],
    [ 0.0095, 0.0598],
    [ 0.0000, 0.0616],
    [-0.0095, 0.0598],
    [-0.0155, 0.0550],
    [-yOut, 0.0465],
    [-yOut, 0.0352],
    [-0.0062, 0.0352],
    [-0.0062, 0.0485],
    [ 0.0062, 0.0485],
    [ 0.0062, 0.0352],
  ], xRear - 0.0020, xRear - 0.0002);

  // 3 Iconic AKM Stamped Transverse Strengthening Ribs across the top arch!
  const ribXs = [-0.092, -0.044, 0.004];
  for (const rx of ribXs) {
    const rBot = rx > xSlotRear ? 0.0490 : 0.0385;
    buildDomeSpan(rx - 0.0052, rx + 0.0052, rBot, true);
  }

  return b;
}

function buildStockAKM() {
  // Classic Izhmash Laminated Russian Birch Fixed AKM Buttstock (x = -0.368..-0.138, 230 mm)
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const stations = [
    { x: -0.138, zTop: 0.0335, zBot: -0.0155, hw: 0.0166, c: 0.0045 },
    { x: -0.158, zTop: 0.0315, zBot: -0.0205, hw: 0.0152, c: 0.0050 },
    { x: -0.184, zTop: 0.0280, zBot: -0.0275, hw: 0.0140, c: 0.0055 }, // slim gripping wrist
    { x: -0.218, zTop: 0.0235, zBot: -0.0440, hw: 0.0148, c: 0.0058 },
    { x: -0.256, zTop: 0.0190, zBot: -0.0660, hw: 0.0160, c: 0.0062 },
    { x: -0.296, zTop: 0.0145, zBot: -0.0875, hw: 0.0170, c: 0.0065 },
    { x: -0.334, zTop: 0.0102, zBot: -0.1045, hw: 0.0178, c: 0.0068 },
    { x: -0.362, zTop: 0.0070, zBot: -0.1145, hw: 0.0182, c: 0.0068 },
  ];

  const rings = stations.map(st => {
    const w = st.hw;
    const h = st.zTop - st.zBot;
    const c = Math.min(st.c, w * 0.48, h * 0.34);
    const c2 = c * 0.38;
    // Smooth 12-point contoured laminated Russian birch cross-section
    return [
      [st.x,  w,        st.zTop - c],
      [st.x,  w - c2,   st.zTop - c2],
      [st.x,  w - c,    st.zTop],
      [st.x, -(w - c),  st.zTop],
      [st.x, -(w - c2), st.zTop - c2],
      [st.x, -w,        st.zTop - c],
      [st.x, -w,        st.zBot + c],
      [st.x, -(w - c2), st.zBot + c2],
      [st.x, -(w - c),  st.zBot],
      [st.x,  w - c,    st.zBot],
      [st.x,  w - c2,   st.zBot + c2],
      [st.x,  w,        st.zBot + c],
    ];
  });
  b.addLoftedRingsW(rings, true, true);

  // Steel Ribbed AKM Buttplate (x = -0.368..-0.361) + Cleaning-Kit Trapdoor Boss
  b.setMat(1);
  const bpRings = [
    stations[7],
    { x: -0.368, zTop: 0.0062, zBot: -0.1135, hw: 0.0178, c: 0.0065 },
  ].map(st => {
    const w = st.hw + 0.0006, c = 0.0065, c2 = c * 0.38;
    return [
      [st.x,  w,        st.zTop - c],
      [st.x,  w - c2,   st.zTop - c2 + 0.0004],
      [st.x,  w - c,    st.zTop + 0.0005],
      [st.x, -(w - c),  st.zTop + 0.0005],
      [st.x, -(w - c2), st.zTop - c2 + 0.0004],
      [st.x, -w,        st.zTop - c],
      [st.x, -w,        st.zBot + c],
      [st.x, -(w - c2), st.zBot + c2 - 0.0004],
      [st.x, -(w - c),  st.zBot - 0.0005],
      [st.x,  w - c,    st.zBot - 0.0005],
      [st.x,  w - c2,   st.zBot + c2 - 0.0004],
      [st.x,  w,        st.zBot + c],
    ];
  });
  b.addLoftedRingsW(bpRings, true, true);

  // Buttplate grip tread ridges & circular cleaning-kit trapdoor
  for (let i = 0; i < 6; i++) {
    const rz = -0.006 - i * 0.018;
    b.addChamferBoxW(-0.370, -0.3675, -0.0125, 0.0125, rz - 0.0022, rz + 0.0022, 0.0006);
  }
  b.addCylinderW([-0.3705, 0, -0.044], [-0.367, 0, -0.044], 0.0085, 0.0085, 16);

  // Authentic AKM Underside Rear Sling Swivel Loop (x = -0.332..-0.312)
  b.addChamferBoxW(-0.334, -0.310, -0.0062, 0.0062, -0.106, -0.096, 0.0010);
  b.addExtrudeYW([
    [-0.330, -0.105],
    [-0.314, -0.105],
    [-0.314, -0.120],
    [-0.330, -0.120],
  ], -0.0030, 0.0030, 0.0008);

  return b;
}

function buildPistolGripAKM() {
  // Iconic Slim Steep-Angled Soviet AKM Bakelite/Wood Checkered Pistol Grip
  const b = new MeshBuilder([0, 0, 0]);

  // Steel upper ferrule cap sitting flush under receiver bottom
  b.setMat(1);
  b.addChamferBoxW(-0.106, -0.066, -0.0138, 0.0138, -0.024, -0.0155, 0.0012);

  // Sculpted slender AKM pistol grip body
  b.setMat(0);
  const stations = [
    { xf: -0.067, xb: -0.105, z: -0.022, hw: 0.0132 },
    { xf: -0.071, xb: -0.108, z: -0.038, hw: 0.0138 },
    { xf: -0.077, xb: -0.114, z: -0.058, hw: 0.0148 }, // subtle palm swell
    { xf: -0.083, xb: -0.120, z: -0.080, hw: 0.0146 },
    { xf: -0.089, xb: -0.125, z: -0.104, hw: 0.0138 },
    { xf: -0.093, xb: -0.127, z: -0.120, hw: 0.0128 },
    { xf: -0.095, xb: -0.125, z: -0.125, hw: 0.0112 },
  ];

  const rings = stations.map(st => {
    const w = st.hw, c = 0.0040;
    return [
      [st.xf,      w - c,   st.z],
      [st.xf,     -(w - c), st.z],
      [st.xf - c, -w,       st.z],
      [st.xb + c, -w,       st.z],
      [st.xb,     -(w - c), st.z],
      [st.xb,      w - c,   st.z],
      [st.xb + c,  w,       st.z],
      [st.xf - c,  w,       st.z],
    ];
  });
  b.addLoftedRingsW(rings, true, true);

  // Raised checkered side grip panels
  b.setMat(1);
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? 0.0140 : -0.0156;
    const y1 = side > 0 ? 0.0156 : -0.0140;
    b.addExtrudeYW([
      [-0.080, -0.044],
      [-0.105, -0.048],
      [-0.118, -0.108],
      [-0.094, -0.106],
    ], y0, y1, 0.0007);
  }

  return b;
}

function buildHandguardAKM() {
  // Iconic AKM Laminated Wood Lower Palm-Swell Handguard + Upper Gas-Tube Wood Cover
  const b = new MeshBuilder([0, 0, 0]);
  const cz = BARREL_AXIS_Z;
  const gz = GAS_AXIS_Z;

  // 1. Lower Wooden AKM Handguard (x = +0.112..+0.274) with unmistakable AKM Palm Swells!
  b.setMat(0);
  const lowerStations = [
    { x: 0.112, zTop: 0.032, zBot: -0.006, hw: 0.0168, bulge: 0.000 },
    { x: 0.132, zTop: 0.033, zBot: -0.007, hw: 0.0176, bulge: 0.0020 },
    { x: 0.162, zTop: 0.034, zBot: -0.008, hw: 0.0182, bulge: 0.0044 }, // iconic AKM palm swell peak!
    { x: 0.200, zTop: 0.034, zBot: -0.007, hw: 0.0182, bulge: 0.0046 },
    { x: 0.236, zTop: 0.033, zBot: -0.005, hw: 0.0174, bulge: 0.0024 },
    { x: 0.262, zTop: 0.031, zBot: -0.002, hw: 0.0160, bulge: 0.0005 },
    { x: 0.274, zTop: 0.029, zBot:  0.000, hw: 0.0152, bulge: 0.000 },
  ];

  // U-shaped outer silhouette wrapping underside & sides of barrel up to zTop
  const lowerRings = lowerStations.map(st => {
    const w = st.hw;
    const wb = st.hw + st.bulge;
    const zMid = 0.015;
    const zLow = st.zBot;
    return [
      [st.x,  w * 0.86, st.zTop],
      [st.x,  w * 0.55, st.zTop - 0.002],
      [st.x, -w * 0.55, st.zTop - 0.002],
      [st.x, -w * 0.86, st.zTop],
      [st.x, -wb,       zMid + 0.004],
      [st.x, -wb,       zMid - 0.005],
      [st.x, -w * 0.78, zLow + 0.003],
      [st.x, -w * 0.35, zLow],
      [st.x,  w * 0.35, zLow],
      [st.x,  w * 0.78, zLow + 0.003],
      [st.x,  wb,       zMid - 0.005],
      [st.x,  wb,       zMid + 0.004],
    ];
  });
  b.addLoftedRingsW(lowerRings, true, true);

  // Stamped Steel Front Handguard Retainer Cap + Sling Loop & Locking Lever (x = +0.274..+0.286)
  b.setMat(1);
  b.addExtrudeXW([
    [ 0.0145, 0.032],
    [-0.0145, 0.032],
    [-0.0168, 0.014],
    [-0.0125, -0.001],
    [ 0.0125, -0.001],
    [ 0.0168, 0.014],
  ], 0.274, 0.285);
  // Left-side (+Y) front sling loop
  b.addExtrudeYW([
    [0.274, 0.012],
    [0.284, 0.012],
    [0.284, 0.000],
    [0.274, 0.000],
  ], 0.0155, 0.0235, 0.0010);

  // 2. Upper Wooden AKM Gas-Tube Handguard (x = +0.138..+0.266) — crisp ventilation gap above lower handguard!
  b.setMat(0);
  const upperStations = [
    { x: 0.138, rY: 0.0138, zTop: gz + 0.0138, zBot: gz - 0.0095 },
    { x: 0.156, rY: 0.0152, zTop: gz + 0.0152, zBot: gz - 0.0102 },
    { x: 0.202, rY: 0.0156, zTop: gz + 0.0156, zBot: gz - 0.0102 },
    { x: 0.248, rY: 0.0152, zTop: gz + 0.0152, zBot: gz - 0.0102 },
    { x: 0.266, rY: 0.0138, zTop: gz + 0.0138, zBot: gz - 0.0095 },
  ];
  const upperRings = upperStations.map(st => {
    const ry = st.rY;
    return [
      [st.x,  ry,        gz - 0.002],
      [st.x,  ry * 0.85, gz + 0.007],
      [st.x,  ry * 0.45, st.zTop],
      [st.x, -ry * 0.45, st.zTop],
      [st.x, -ry * 0.85, gz + 0.007],
      [st.x, -ry,        gz - 0.002],
      [st.x, -ry * 0.82, st.zBot],
      [st.x,  ry * 0.82, st.zBot],
    ];
  });
  b.addLoftedRingsW(upperRings, true, true);

  // Front & Rear Steel Gas-Tube Retaining Ferrules capping the wooden upper handguard
  b.setMat(1);
  b.addRevolveXW([
    [0.131, 0.0138],
    [0.139, 0.0138],
    [0.139, 0.0085],
    [0.131, 0.0085],
  ], 24, 0, gz, true);
  b.addRevolveXW([
    [0.265, 0.0138],
    [0.273, 0.0138],
    [0.273, 0.0085],
    [0.265, 0.0085],
  ], 24, 0, gz, true);

  return b;
}

function buildRearSightTangent() {
  // Iconic AKM Front-Trunnion Rear Tangent Leaf Sight Block (x = +0.098..+0.156)
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Base block straddling front trunnion and barrel breech
  b.addExtrudeYW([
    [0.098, 0.035],
    [0.156, 0.035],
    [0.156, 0.058],
    [0.146, 0.064],
    [0.104, 0.066],
    [0.098, 0.062],
  ], -0.0136, 0.0136, 0.0014);

  // Protective side ear walls flanking the graduated tangent leaf blade
  for (const side of [-1, 1]) {
    const y0 = side > 0 ? 0.0076 : -0.0138;
    const y1 = side > 0 ? 0.0138 : -0.0076;
    b.addExtrudeYW([
      [0.098, 0.060],
      [0.148, 0.060],
      [0.144, 0.0685],
      [0.102, 0.0695],
    ], y0, y1, 0.0008);
  }

  // Graduated Tangent Leaf Sight Blade (U-notch at rear x = 0.099, z = 0.0695)
  b.setMat(1);
  b.addChamferBoxW(0.099, 0.146, -0.0068, 0.0068, 0.0650, 0.0688, 0.0006);
  // Twin rear sight notch pillars framing the center U-notch!
  b.addChamferBoxW(0.0985, 0.104, 0.0018, 0.0072, 0.0682, 0.0725, 0.0004);
  b.addChamferBoxW(0.0985, 0.104, -0.0072, -0.0018, 0.0682, 0.0725, 0.0004);

  // Elevation Range Slider Block + Twin Spring-Loaded Side Push Buttons
  b.addChamferBoxW(0.118, 0.130, -0.0112, 0.0112, 0.0656, 0.0714, 0.0009);
  b.addCylinderW([0.124, -0.0142, 0.0684], [0.124, 0.0142, 0.0684], 0.0028, 0.0028, 12);

  // Right-side (-Y) Gas-Tube Locking Lever on Rear Sight Block
  b.addCylinderW([0.128, -0.0168, 0.049], [0.128, -0.0128, 0.049], 0.0034, 0.0034, 12);
  b.addChamferBoxW(0.126, 0.146, -0.0176, -0.0142, 0.0465, 0.0515, 0.0006);

  return b;
}

function buildGasBlockAKM() {
  // Iconic 45-Degree Angled AKM Gas Block + Exposed Upper Steel Gas Tube!
  const b = new MeshBuilder([0, 0, 0]);
  const cz = BARREL_AXIS_Z;
  const gz = GAS_AXIS_Z;

  // 1. Upper Steel Vented Gas Tube (connecting rear sight block x=0.145 to 45° gas block x=0.348)
  // Rear covered section (under upper wood handguard)
  b.setMat(0);
  b.addRevolveXW([
    [0.145, 0.0085],
    [0.278, 0.0085],
    [0.278, 0.0070],
    [0.145, 0.0070],
  ], 24, 0, gz, true);
  // Exposed forward vented section (x = 0.278..0.336): open side vent slots so chrome long-stroke piston flashes visibly!
  b.addTubeSectorXW(0.278, 0.336, 0.0070, 0.0085, 0.38, Math.PI - 0.38, 10, 0, gz);
  b.addTubeSectorXW(0.278, 0.336, 0.0070, 0.0085, Math.PI + 0.38, Math.PI * 2 - 0.38, 10, 0, gz);
  // 3 steel cross-bridges dividing the side vent slots cleanly
  for (const vx of [0.292, 0.308, 0.324]) {
    b.addRevolveXW([
      [vx - 0.0030, 0.0086],
      [vx + 0.0030, 0.0086],
      [vx + 0.0030, 0.0071],
      [vx - 0.0030, 0.0071],
    ], 24, 0, gz, true);
  }
  b.addRevolveXW([
    [0.335, 0.0086],
    [0.348, 0.0086],
    [0.348, 0.0070],
    [0.335, 0.0070],
  ], 24, 0, gz, true);

  // 2. Iconic 45-Degree Forward-Raked AKM Gas Block (x = +0.326..+0.370)
  b.setMat(1);
  // Barrel clamp collar sleeve
  b.addRevolveXW([
    [0.326, 0.0114],
    [0.366, 0.0114],
    [0.366, 0.0082],
    [0.326, 0.0082],
  ], 28, 0, cz, true);

  // Unmistakable 45-degree angled AKM gas port tower rising from barrel (z=0.024) to gas chamber (z=0.049)
  b.addExtrudeYW([
    [0.330, cz + 0.007],
    [0.356, cz + 0.007],
    [0.374, gz + 0.007],
    [0.344, gz + 0.007],
  ], -0.0082, 0.0082, 0.0014);

  // Cylindrical upper gas-piston chamber housing + front angled cap
  b.addCylinderW([0.338, 0, gz], [0.372, 0, gz], 0.0108, 0.0104, 24);
  b.addCylinderW([0.372, 0, gz], [0.377, 0, gz], 0.0102, 0.0076, 20);

  // Lower AKM Bayonet Lug + Under-Barrel Cleaning Rod Guide Loop
  b.addChamferBoxW(0.330, 0.362, -0.0072, 0.0072, cz - 0.0195, cz - 0.0085, 0.0010);
  // Bayonet mount T-rail lug sticking forward underneath gas block
  b.addChamferBoxW(0.344, 0.369, -0.0052, 0.0052, cz - 0.0255, cz - 0.0180, 0.0007);
  // Cleaning-rod pass-through ring around z = cz - 0.0148
  b.addRevolveXW([
    [0.332, 0.0048],
    [0.344, 0.0048],
    [0.344, 0.0028],
    [0.332, 0.0028],
  ], 18, 0, cz - 0.0148, true);

  return b;
}

function buildFrontSightAKM() {
  // Iconic Hooded AKM Front Sight Tower + Spring Muzzle Detent Pin + Under-Barrel Cleaning Rod!
  const b = new MeshBuilder([0, 0, 0]);
  const cz = BARREL_AXIS_Z;
  const rodZ = cz - 0.0148;

  // 1. Front Sight Base Barrel Clamp Collar (x = +0.440..+0.478)
  b.setMat(0);
  b.addRevolveXW([
    [0.440, 0.0110],
    [0.478, 0.0110],
    [0.478, 0.0076],
    [0.440, 0.0076],
  ], 28, 0, cz, true);

  // Classic AKM Spring-Loaded Muzzle Device Locking Detent Pin protruding forward above barrel!
  b.addCylinderW([0.464, 0, cz + 0.0115], [0.478, 0, cz + 0.0115], 0.0038, 0.0038, 14);
  b.setMat(1);
  b.addCylinderW([0.477, 0, cz + 0.0115], [0.486, 0, cz + 0.0115], 0.0018, 0.0016, 12);

  // Lower Cleaning-Rod Catch Boss & Guide Ring under Front Sight Base
  b.setMat(0);
  b.addChamferBoxW(0.444, 0.476, -0.0068, 0.0068, cz - 0.0195, cz - 0.0082, 0.0010);
  b.addRevolveXW([
    [0.446, 0.0048],
    [0.462, 0.0048],
    [0.462, 0.0028],
    [0.446, 0.0028],
  ], 18, 0, rodZ, true);

  // Swept Trapezoidal AKM Front Sight Tower Neck
  b.addExtrudeYW([
    [0.442, cz + 0.008],
    [0.476, cz + 0.008],
    [0.470, cz + 0.036],
    [0.452, cz + 0.036],
  ], -0.0068, 0.0068, 0.0012);

  // Horizontal Cylindrical Windage Drum Housing at z = cz + 0.036 (0.060)
  b.addCylinderW([0.461, -0.0115, cz + 0.036], [0.461, 0.0115, cz + 0.036], 0.0056, 0.0056, 18);

  // Iconic AKM Open-Top C-Hooded Circular Front Sight Protective Ears (center z = cz + 0.047 = 0.071)
  const hoodZ = cz + 0.0465;
  // Left (+Y) curved protective ear (-65 deg to +60 deg from +Y, leaving iconic open top slot!)
  b.addTubeSectorXW(0.454, 0.468, 0.0086, 0.0114, -0.95, 1.15, 10, 0, hoodZ);
  // Right (-Y) curved protective ear
  b.addTubeSectorXW(0.454, 0.468, 0.0086, 0.0114, Math.PI - 1.15, Math.PI + 0.95, 10, 0, hoodZ);

  // Centered Adjustable AKM Front Sight Post (tip at z = 0.0712 -> crisp ADS alignment!)
  b.setMat(1);
  b.addCylinderW([0.461, 0, cz + 0.036], [0.461, 0, cz + 0.0475], 0.0012, 0.0010, 12);

  // 2. Iconic Under-Barrel Steel AKM Cleaning Rod (x = +0.264..+0.478, z = rodZ = 0.0092)
  b.setMat(0);
  b.addCylinderW([0.264, 0, rodZ], [0.466, 0, rodZ], 0.0022, 0.0022, 14);
  // Slotted conical cleaning-rod head tucked right under the front sight base
  b.addRevolveXW([
    [0.465, 0.0022],
    [0.468, 0.0040],
    [0.476, 0.0040],
    [0.478, 0.0028],
    [0.478, 0.0000],
  ], 16, 0, rodZ, false);

  return b;
}

function buildBarrelAssembly() {
  // Authentic 16.34" (415 mm) AKM 7.62x39mm Stepped Chrome-Lined Barrel (x = +0.072..+0.487)
  const b = new MeshBuilder([BARREL_BREECH_X, 0, BARREL_AXIS_Z]);
  b.setMat(0);

  const prof = [
    [0.072, 0.0118], // chamber trunnion journal
    [0.114, 0.0118],
    [0.120, 0.0102], // rear sight journal
    [0.158, 0.0102],
    [0.164, 0.0086], // under handguard taper
    [0.274, 0.0082],
    [0.285, 0.0079],
    [0.326, 0.0082], // gas block journal
    [0.366, 0.0082],
    [0.370, 0.0076], // forward exposed barrel profile
    [0.440, 0.0076], // front sight journal
    [0.478, 0.0076],
    [0.479, 0.0070], // M14x1 LH muzzle thread collar
    [0.487, 0.0070], // MUZZLE_ANCHOR_X = 0.487
    [0.487, 0.0038], // 7.62 mm bore exit!
    [0.114, 0.0038],
    [0.106, 0.0058], // 7.62x39mm tapered chamber cavity
    [0.072, 0.0058],
  ];

  b.addRevolveXW(prof, 32, 0, BARREL_AXIS_Z, true);
  return b;
}

function buildMuzzleSlantComp() {
  // Code 0 (`Muzzle_A2`): Iconic Soviet AKM 45-Degree Slant Muzzle Compensator (28 mm long!)
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Rear threaded collar with detent lock notch collar
  b.addRevolveXW([
    [0.000, 0.0088],
    [0.002, 0.0102],
    [0.010, 0.0102],
    [0.010, 0.0064],
    [0.000, 0.0064],
  ], 28, 0, 0, true);

  // Slanted 45-degree compensator snout: shorter on upper-right (-Y/+Z) to direct gas up-right
  // and push muzzle down-left!
  const dirY = -Math.SQRT1_2; // -Y (right)
  const dirZ =  Math.SQRT1_2; // +Z (up)
  b.addSlantedTubeXW(
    0.0098,
    (ca, sa, r) => 0.0205 - (ca * dirY + sa * dirZ) * (r * 0.85),
    0.0066,
    0.0101,
    32,
    0,
    0
  );

  return b;
}

function buildMuzzleFighterBrake() {
  // Code 1 (`Muzzle_Brake`): Iconic AK-74 / Fighter Loud Dual-Chamber Tactical Muzzle Brake (76 mm)
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Rear collar + iconic large cylindrical expansion chamber sleeve (x = 0.000..0.036)
  b.addRevolveXW([
    [0.000, 0.0095],
    [0.003, 0.0118],
    [0.009, 0.0118],
    [0.011, 0.0132],
    [0.035, 0.0132],
    [0.036, 0.0124],
    [0.036, 0.0052],
    [0.000, 0.0052],
  ], 28, 0, 0, true);

  // Front Dual-Chamber Side-Ported Compensator Body (x = 0.036..0.076)
  const addBaffleWall = (x0, x1, hy = 0.0124, hz = 0.0122) => {
    const c = 0.0034;
    const r = 0.0046; // 9.2 mm bore clearance for 7.62mm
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
      return [r * Math.cos(a), r * Math.sin(a)];
    });
    b.addRingExtrudeXW(outer, inner, x0, x1);
  };

  // 3 Heavy Baffle Bulkheads (Rear chamber wall, Mid divider, Front zig-zag crown)
  addBaffleWall(0.0355, 0.0415, 0.0124, 0.0122);
  addBaffleWall(0.0530, 0.0585, 0.0124, 0.0122);
  addBaffleWall(0.0695, 0.0760, 0.0120, 0.0118);

  // Top & Bottom Structural Rails bridging both massive lateral gas-redirect ports
  b.addExtrudeXW([
    [-0.0122, -0.0086],
    [-0.0090, -0.0120],
    [ 0.0090, -0.0120],
    [ 0.0122, -0.0086],
    [ 0.0122, -0.0074],
    [-0.0122, -0.0074],
  ], 0.0365, 0.0745);

  const topRail = (x0, x1) => {
    b.addExtrudeXW([
      [-0.0122, 0.0074],
      [ 0.0122, 0.0074],
      [ 0.0122, 0.0086],
      [ 0.0090, 0.0120],
      [-0.0090, 0.0120],
      [-0.0122, 0.0086],
    ], x0, x1);
  };
  topRail(0.0365, 0.0450);
  topRail(0.0490, 0.0615);
  topRail(0.0655, 0.0745);

  // Side strips framing top recoil-control gas ports
  for (const s of [-1, 1]) {
    const y0 = s > 0 ? 0.0056 : -0.0118;
    const y1 = s > 0 ? 0.0118 : -0.0056;
    b.addBoxW(0.0446, 0.0494, y0, y1, 0.0076, 0.0114);
    b.addBoxW(0.0611, 0.0659, y0, y1, 0.0076, 0.0114);
  }

  return b;
}

function buildPBS1SuppressorShell() {
  // Code 2 (`Muzzle_Suppressor_Shell`, Translucent Cutaway): Iconic Stepped Cylindrical Soviet PBS-1!
  // Total length 196 mm: wider Ø49 mm rear expansion cylinder stepping down cleanly to Ø40 mm front tube!
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  b.addRevolveXW([
    [-0.006, 0.0138],
    [-0.004, 0.0182], // rear mounting collar
    [ 0.012, 0.0182],
    [ 0.016, 0.0245], // iconic PBS-1 wide rear expansion cylinder (OD 49 mm!)
    [ 0.114, 0.0245],
    [ 0.122, 0.0200], // iconic PBS-1 stepped diameter transition (OD 40 mm!)
    [ 0.186, 0.0200],
    [ 0.190, 0.0176], // beveled front endcap
    [ 0.190, 0.0052], // 10.4 mm exit aperture for 7.62mm
    [ 0.183, 0.0052],
    [ 0.183, 0.0178],
    [ 0.120, 0.0178],
    [ 0.112, 0.0220],
    [ 0.018, 0.0220],
    [ 0.014, 0.0140],
    [-0.006, 0.0140],
  ], 36, 0, 0, true);

  // Authentic PBS-1 longitudinal knurling/grip ribs around the wide rear cylinder
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    b.addTubeSectorXW(0.024, 0.106, 0.0242, 0.0254, a - 0.075, a + 0.075, 2, 0, 0);
  }
  // Rear mounting collar spanner lugs
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    b.addTubeSectorXW(-0.003, 0.011, 0.0180, 0.0194, a - 0.13, a + 0.13, 2, 0, 0);
  }

  return b;
}

function buildPBS1SuppressorBaffles() {
  // Highlighted Amber Internal 7 Conical Soviet PBS-1 Baffles + Rear Wipe Retainer Stack!
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  // Rear PBS-1 rubber-wipe retainer washer ring inside wide rear chamber (x = 0.022..0.032)
  b.addRevolveXW([
    [0.022, 0.0212],
    [0.032, 0.0212],
    [0.032, 0.0062],
    [0.022, 0.0062],
  ], 28, 0, 0, true);

  // 7 Conical Steel Baffles: first 3 larger inside Ø49 mm rear stage, last 4 stepped inside Ø40 mm front tube!
  const baffles = [
    { x: 0.040, rOut: 0.0214 },
    { x: 0.062, rOut: 0.0214 },
    { x: 0.084, rOut: 0.0214 },
    { x: 0.106, rOut: 0.0172 },
    { x: 0.125, rOut: 0.0172 },
    { x: 0.144, rOut: 0.0172 },
    { x: 0.163, rOut: 0.0172 },
  ];
  const rIn = 0.0048;
  const coneLen = 0.0130;
  const wall = 0.0019;

  for (let i = 0; i < baffles.length; i++) {
    const { x, rOut } = baffles[i];
    const rMid = rOut - 0.0020;
    const xBase = x + coneLen;
    b.addRevolveXW([
      [x, rIn],
      [x, rIn + wall * 1.15],
      [xBase - 0.0022, rOut],
      [xBase + 0.0032, rOut],
      [xBase + 0.0032, rMid],
      [xBase, rMid],
      [x + wall * 1.25, rIn],
    ], 28, 0, 0, true);

    // Connecting spacer tie-rods (authentic PBS-1 mono-stack baffle separator rails!)
    if (i < baffles.length - 1) {
      const nextR = Math.min(rOut, baffles[i + 1].rOut);
      for (const ang of [Math.PI * 0.5, -Math.PI * 0.5]) {
        b.addTubeSectorXW(xBase + 0.0028, baffles[i + 1].x + 0.0010, nextR - 0.0022, nextR - 0.0004, ang - 0.11, ang + 0.11, 2, 0, 0);
      }
    }
  }

  return b;
}

function buildBoltCarrierGroup() {
  // Highlighted Amber Internal Heavy AKM Bolt Carrier + Integrated Right-Side Hooked Charging Handle + Long-Stroke Gas Piston!
  const cz = BARREL_AXIS_Z;
  const gz = GAS_AXIS_Z;
  const b = new MeshBuilder([0, 0, cz]);

  // 1. Heavy Milled Steel AKM Bolt Carrier Body (x = -0.024..+0.076)
  b.setMat(0);
  // Lower carrier body riding on receiver rails
  b.addChamferBoxW(-0.024, 0.074, -0.0132, 0.0132, cz - 0.0065, cz + 0.0125, 0.0016);
  // Right-side (-Y) iconic AK carrier side lightening flute & cam track shoulder
  b.addChamferBoxW(-0.020, 0.068, -0.0156, -0.0122, cz - 0.0025, cz + 0.0105, 0.0010);
  // Upper gas-piston stem housing rising cleanly into DustCover dome (z = cz+0.011..gz+0.007)
  b.addCylinderW([-0.022, 0, gz - 0.002], [0.088, 0, gz], 0.0074, 0.0068, 22);
  b.addChamferBoxW(-0.022, 0.072, -0.0076, 0.0076, cz + 0.008, gz - 0.001, 0.0012);

  // 2. Rotating 2-Lug AKM Bolt Head nested inside front of carrier (x = +0.024..+0.074)
  b.setMat(1);
  b.addCylinderW([0.024, 0, cz], [0.073, 0, cz], 0.0068, 0.0068, 20);
  // 2 Massive AK Rotating Locking Lugs (Left +Y & Right -Y) + Right-Side Extractor Claw
  b.addChamferBoxW(0.060, 0.072, 0.0055, 0.0112, cz - 0.0042, cz + 0.0042, 0.0008);
  b.addChamferBoxW(0.060, 0.072, -0.0112, -0.0055, cz - 0.0042, cz + 0.0042, 0.0008);
  b.addChamferBoxW(0.056, 0.074, -0.0098, -0.0062, cz - 0.0018, cz + 0.0022, 0.0005);

  // 3. ICONIC INTEGRATED RIGHT-SIDE (-Y) UPTURNED HOOKED AKM CHARGING HANDLE!
  // Protrudes cleanly out of the ejection slot at x = +0.044..+0.060, curves outward & UPWARD!
  b.setMat(0);
  const handlePts = [
    [0.050, -0.0130, cz + 0.0050],
    [0.049, -0.0235, cz + 0.0058],
    [0.047, -0.0325, cz + 0.0078],
    [0.045, -0.0395, cz + 0.0125],
    [0.044, -0.0432, cz + 0.0185],
  ];
  // Sculpted flattened-oval hooked handle lofted along curve!
  const handleRings = handlePts.map((p, idx) => {
    const rx = idx === 0 ? 0.0072 : idx === 4 ? 0.0046 : 0.0058;
    const rz = idx === 0 ? 0.0050 : idx === 4 ? 0.0038 : 0.0044;
    const ring = [];
    const segs = 12;
    for (let s = 0; s < segs; s++) {
      const a = (s / segs) * Math.PI * 2;
      ring.push([p[0] + rx * Math.cos(a), p[1], p[2] + rz * Math.sin(a)]);
    }
    return ring;
  });
  b.addLoftedRingsW(handleRings, true, true);

  // 4. ICONIC LONG-STROKE GAS PISTON extending forward into the gas tube & 45° gas block!
  b.setMat(1);
  // Slender chrome-plated gas piston op-rod (x = +0.086..+0.322)
  b.addCylinderW([0.086, 0, gz], [0.322, 0, gz], 0.0038, 0.0040, 18);
  // Fluted Chrome Gas-Piston Head (x = +0.320..+0.348) with 3 iconic gas-seal ring grooves!
  b.addRevolveXW([
    [0.320, 0.0040],
    [0.323, 0.0063],
    [0.328, 0.0063],
    [0.329, 0.0052],
    [0.331, 0.0052],
    [0.332, 0.0063],
    [0.336, 0.0063],
    [0.337, 0.0052],
    [0.339, 0.0052],
    [0.340, 0.0063],
    [0.346, 0.0063],
    [0.348, 0.0054],
    [0.348, 0.0000],
  ], 22, 0, gz, false);

  return b;
}

function buildRecoilSpring() {
  // Highlighted Amber AKM Telescoping Recoil-Spring Guide Rod + Helical Wire Spring
  // Origin strictly at rear trunnion [RECOIL_SPRING_REAR_X, 0, 0.046] with ALL geometry at local x >= 0
  // so scaling `scale.x` compresses cleanly without distorting the stationary rear lock button!
  const sz = 0.046;
  const b = new MeshBuilder([RECOIL_SPRING_REAR_X, 0, sz]);
  b.setMat(0);

  // Telescoping twin-wire guide rod core
  b.addCylinderW([RECOIL_SPRING_REAR_X + 0.001, 0, sz], [RECOIL_SPRING_REAR_X + RECOIL_SPRING_LEN, 0, sz], 0.0022, 0.0022, 12);

  // 26-Turn Helical Recoil Spring visible through translucent DustCover!
  const turns = 26;
  const stepsPerTurn = 10;
  const totalSteps = turns * stepsPerTurn;
  const coilRadius = 0.0054;
  const wireRadius = 0.00082;

  const pts = [];
  for (let i = 0; i <= totalSteps; i++) {
    const t = i / totalSteps;
    const xLocal = 0.004 + t * (RECOIL_SPRING_LEN - 0.009);
    const ang = t * turns * Math.PI * 2;
    pts.push([
      RECOIL_SPRING_REAR_X + xLocal,
      coilRadius * Math.cos(ang),
      sz + coilRadius * Math.sin(ang),
    ]);
  }
  b.addTubeW(pts, wireRadius, 8);
  return b;
}

function buildFireSelector() {
  // Iconic HUGE Stamped Sheet-Metal AKM Right-Side Safety / Fire Selector Paddle!
  // Origin at rear pivot [-0.088, -0.0195, 0.004]
  // Rest pose (0 rad) = SAFE (covers right-side charging-handle slot up to z = 0.032!)
  // Rotates downward clockwise around glTF +Z to AUTO (-0.26 rad) and SEMI (-0.46 rad),
  // giving generous clearance below the reciprocating charging handle at full -102 mm stroke!
  const ox = -0.088, oy = -0.0195, oz = 0.004;
  const b = new MeshBuilder([ox, oy, oz]);
  b.setMat(0);

  // Stamped Circular Rear Pivot Boss + Shaft entering receiver
  b.addCylinderW([ox, -0.0225, oz], [ox, -0.0145, oz], 0.0070, 0.0070, 20);
  b.addCylinderW([ox, -0.0235, oz], [ox, -0.0218, oz], 0.0036, 0.0036, 14);

  // Long Swept Stamped Sheet-Metal Selector Lever Blade (x = -0.095..+0.044)
  b.addExtrudeYW([
    [-0.095, -0.002],
    [-0.082, -0.002],
    [ 0.042,  0.012],
    [ 0.044,  0.021],
    [ 0.026,  0.032], // upper dust-blocking cutout flange on SAFE!
    [-0.048,  0.031],
    [-0.060,  0.018],
    [-0.084,  0.011],
    [-0.095,  0.009],
  ], -0.0212, -0.0182, 0.0005);

  // Stamped Longitudinal Strengthening Rib along blade
  b.addChamferBoxW(-0.078, 0.028, -0.0224, -0.0208, 0.010, 0.016, 0.0005);

  // Iconic Outward-Bent Serrated Front Thumb-Shelf Tab (y = -0.021..-0.031!)
  b.setMat(1);
  b.addChamferBoxW(0.024, 0.045, -0.0305, -0.0205, 0.0125, 0.0195, 0.0008);
  // 3 serrated thumb grip notches on underside of shelf
  for (let i = 0; i < 3; i++) {
    const sx = 0.027 + i * 0.0055;
    b.addBoxW(sx, sx + 0.0026, -0.0308, -0.0218, 0.0112, 0.0130);
  }

  return b;
}

function buildTrigger() {
  // Authentic Curved Stamped-Steel AKM Trigger hanging inside trigger guard
  const b = new MeshBuilder([-0.032, 0, -0.014]);
  b.setMat(0);

  b.addCylinderW([-0.032, -0.0060, -0.014], [-0.032, 0.0060, -0.014], 0.0044, 0.0044, 16);
  b.addExtrudeYW([
    [-0.0355, -0.014],
    [-0.0285, -0.014],
    [-0.0300, -0.028],
    [-0.0265, -0.039],
    [-0.0195, -0.0445],
    [-0.0225, -0.0472],
    [-0.0315, -0.0415],
    [-0.0365, -0.029],
  ], -0.0032, 0.0032, 0.0007);

  return b;
}

function buildMagCatch() {
  // Iconic AK Paddle Magazine Release Lever behind magwell (x = +0.004..+0.016, z = -0.018..-0.052)
  const ox = 0.010, oy = 0, oz = -0.022;
  const b = new MeshBuilder([ox, oy, oz]);
  b.setMat(0);

  // Pivot pin + upper locking hook nose engaging rear magazine lug
  b.addCylinderW([ox, -0.0092, oz], [ox, 0.0092, oz], 0.0026, 0.0026, 12);
  b.addExtrudeYW([
    [0.006, -0.018],
    [0.021, -0.018],
    [0.021, -0.024],
    [0.013, -0.026],
    [0.011, -0.049],
    [0.004, -0.051],
    [0.004, -0.024],
  ], -0.0048, 0.0048, 0.0008);

  return b;
}

function buildMagazineAKM() {
  // UNMISTAKABLE Deeply Curved 30-Round Stamped-Steel Ribbed 7.62x39mm Banana Magazine!
  // Origin placed at front-top rock-and-lock lug [0.082, 0, -0.014] so rotating +22 deg around glTF +Z
  // cleanly rocks the curved banana magazine forward out of the receiver magwell!
  const b = new MeshBuilder([0.082, 0, -0.014]);
  b.setMat(0);

  const halfLen = 0.0325; // ~65 mm front-to-back mag spine depth for 7.62x39mm
  const halfW = 0.0124;   // ~25 mm steel AK mag width
  const c = 0.0026;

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

  // Top feed-lip tower inside receiver magwell (x center = 0.052)
  const rings = [];
  rings.push(makeRing(0.052,  0.010, 0.0, 0.94, 0.90));
  rings.push(makeRing(0.052, -0.014, 0.0, 1.00, 1.00));

  // Deep iconic 7.62x39mm circular arc (~37 deg banana curvature, radius R = 0.305 m, length ~200 mm!)
  const nArc = 10;
  const maxAng = 0.64; // ~36.7 degrees iconic AK-47 / AKM curve!
  const R = 0.305;
  const arcPivotX = 0.052 + R;
  const arcPivotZ = -0.014;
  let lastCx = 0.052, lastCz = -0.014, lastAng = 0;

  for (let i = 1; i <= nArc; i++) {
    const ang = (i / nArc) * maxAng;
    const cx = arcPivotX - R * Math.cos(ang);
    const cz = arcPivotZ - R * Math.sin(ang);
    rings.push(makeRing(cx, cz, ang, 1.00, 1.00));
    lastCx = cx; lastCz = cz; lastAng = ang;
  }
  b.addLoftedRingsW(rings, true, true);

  // Authentic Stamped Steel Floorplate at bottom of banana magazine
  b.setMat(1);
  const fpRings = [
    makeRing(lastCx + Math.sin(lastAng) * 0.0006, lastCz - Math.cos(lastAng) * 0.0006, lastAng, 1.05, 1.12),
    makeRing(lastCx + Math.sin(lastAng) * 0.0068, lastCz - Math.cos(lastAng) * 0.0068, lastAng, 1.05, 1.12),
  ];
  b.addLoftedRingsW(fpRings, true, true);

  // Iconic Soviet Stamped-Steel Magazine Details:
  // 1. Raised Rear Spine Weld Seam running down the entire concave rear face
  const spineRings = [];
  for (let i = 0; i <= nArc; i++) {
    const ang = (i / nArc) * maxAng;
    const cx = arcPivotX - R * Math.cos(ang);
    const cz = arcPivotZ - R * Math.sin(ang);
    const cosT = Math.cos(ang), sinT = Math.sin(ang);
    const p = (dx, y) => [cx + dx * cosT, y, cz + dx * sinT];
    spineRings.push([
      p(-halfLen + 0.001,  0.0046),
      p(-halfLen + 0.001, -0.0046),
      p(-halfLen - 0.0032, -0.0036),
      p(-halfLen - 0.0032,  0.0036),
    ]);
  }
  b.addLoftedRingsW(spineRings, true, true);

  // 2. Iconic Izhmash European Stamped-Steel Magazine Ribs:
  //    2 bold vertical curved reinforcing flutes + 3 lower horizontal grip ribs on BOTH sides!
  b.setMat(0);
  for (const side of [-1, 1]) {
    const yIn = side * (halfW - 0.0005);
    const yOut = side * (halfW + 0.0022);
    // 2 Curved Longitudinal Rib Panels running along the banana arc
    for (const dxOff of [-0.012, 0.011]) {
      const rH = 0.0044;
      const vRings = [];
      for (let i = 1; i <= nArc - 1; i++) {
        const ang = (i / nArc) * maxAng;
        const cx = arcPivotX - R * Math.cos(ang) + dxOff * Math.cos(ang);
        const cz = arcPivotZ - R * Math.sin(ang) + dxOff * Math.sin(ang);
        const cosT = Math.cos(ang), sinT = Math.sin(ang);
        const p = (dx, y) => [cx + dx * cosT, y, cz + dx * sinT];
        if (side > 0) {
          vRings.push([p(rH, yOut), p(rH, yIn), p(-rH, yIn), p(-rH, yOut)]);
        } else {
          vRings.push([p(rH, yIn), p(rH, yOut), p(-rH, yOut), p(-rH, yIn)]);
        }
      }
      b.addLoftedRingsW(vRings, true, true);
    }
    // 3 Crisp Horizontal Cross-Ribs near lower half of banana mag
    for (const frac of [0.54, 0.70, 0.84]) {
      const ang0 = (frac - 0.026) * maxAng;
      const ang1 = (frac + 0.026) * maxAng;
      const hRings = [];
      for (const ang of [ang0, ang1]) {
        const cx = arcPivotX - R * Math.cos(ang);
        const cz = arcPivotZ - R * Math.sin(ang);
        const cosT = Math.cos(ang), sinT = Math.sin(ang);
        const p = (dx, y) => [cx + dx * cosT, y, cz + dx * sinT];
        if (side > 0) {
          hRings.push([p(halfLen - 0.006, yOut + 0.0004), p(halfLen - 0.006, yIn), p(-halfLen + 0.006, yIn), p(-halfLen + 0.006, yOut + 0.0004)]);
        } else {
          hRings.push([p(halfLen - 0.006, yIn), p(halfLen - 0.006, yOut - 0.0004), p(-halfLen + 0.006, yOut - 0.0004), p(-halfLen + 0.006, yIn)]);
        }
      }
      b.addLoftedRingsW(hRings, true, true);
    }
  }

  // Front & Rear Steel Locking Lugs at top of magazine
  b.setMat(1);
  b.addChamferBoxW(0.082, 0.090, -0.0068, 0.0068, -0.0175, -0.0115, 0.0008);
  b.addChamferBoxW(0.013, 0.021, -0.0062, 0.0062, -0.0215, -0.0155, 0.0008);

  return b;
}

function buildChamberRound762() {
  // Authentic Tapered 7.62x39mm M43 Soviet Cartridge (56.0 mm OAL) visible in chamber
  const cz = BARREL_AXIS_Z;
  const xBase = 0.056;
  const b = new MeshBuilder([xBase + 0.028, 0, cz]);

  // Strongly tapered 38.7 mm 7.62x39mm bottleneck case
  b.setMat(0);
  b.addRevolveXW([
    [xBase + 0.0000, 0.00550],
    [xBase + 0.0014, 0.00568], // Ø11.35 mm rim
    [xBase + 0.0016, 0.00490], // extractor groove
    [xBase + 0.0034, 0.00490],
    [xBase + 0.0042, 0.00565], // case base
    [xBase + 0.0310, 0.00503], // steep Soviet taper to Ø10.07 mm shoulder!
    [xBase + 0.0342, 0.00430], // bottleneck shoulder
    [xBase + 0.0387, 0.00430], // Ø8.6 mm neck
  ], 24, 0, cz, false);

  // Pointed 7.92 mm M43 FMJ copper-jacketed bullet (17.3 mm exposed)
  b.setMat(1);
  b.addRevolveXW([
    [xBase + 0.0385, 0.00396],
    [xBase + 0.0435, 0.00385],
    [xBase + 0.0485, 0.00315],
    [xBase + 0.0528, 0.00190],
    [xBase + 0.0554, 0.00055],
    [xBase + 0.0560, 0.00000],
  ], 24, 0, cz, false);

  return b;
}

function buildBrassCasing762x39() {
  // Authentic Spent Tapered 7.62x39mm Bottleneck Casing centered strictly at (0, 0, 0)!
  const b = new MeshBuilder([0, 0, 0]);
  b.setMat(0);

  const x0 = -0.01935; // 38.7 mm total length centered on X=0
  b.addRevolveXW([
    [x0 + 0.0000, 0.00260],
    [x0 + 0.0000, 0.00550],
    [x0 + 0.0004, 0.00568],
    [x0 + 0.0014, 0.00568],
    [x0 + 0.0016, 0.00490],
    [x0 + 0.0034, 0.00490],
    [x0 + 0.0042, 0.00565],
    [x0 + 0.0310, 0.00503],
    [x0 + 0.0342, 0.00430],
    [x0 + 0.0387, 0.00430],
    [x0 + 0.0387, 0.00385], // hollow case mouth wall
    [x0 + 0.0338, 0.00385],
    [x0 + 0.0305, 0.00425],
    [x0 + 0.0065, 0.00425],
    [x0 + 0.0065, 0.00070],
    [x0 + 0.0014, 0.00070],
    [x0 + 0.0014, 0.00260],
  ], 28, 0, 0, true);

  // Brass primer cup seated in case head
  b.setMat(1);
  b.addRevolveXW([
    [x0 + 0.0002, 0.00255],
    [x0 + 0.0013, 0.00255],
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

  addArea('KeyLight',  [0.25, -1.18, 0.65],  [0.06, 0.0, 0.01], 48, 0.9, [0.94, 0.97, 1.0]);
  addArea('RimTop',    [-0.15, 0.45, 0.95],  [0.06, 0.0, 0.01], 36, 1.1, [0.45, 1.0, 0.78]);
  addArea('FillLeft',  [0.10, 1.15, 0.35],   [0.06, 0.0, 0.01], 28, 0.8, [0.85, 0.92, 1.0]);
  addArea('BackRim',   [0.90, -0.55, 0.25],  [0.22, 0.0, 0.02], 24, 0.5, [1.0, 0.78, 0.48]);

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
const glbPath = opts.glbPath || 'web/firearms/akm/model.glb';
const renderDir = opts.renderDir || null;

await ba.session.reset({ width: 1280, height: 720, fps: 24 });

const mats = createMaterials();

// Exterior Opaque CAD Shell
const lowerObj = await commitMesh('LowerReceiver', buildLowerReceiver(), [0, 0, 0], [mats.stampedSteel, mats.steelDark], { smooth: false });
const stockObj = await commitMesh('Stock_AKM', buildStockAKM(), [0, 0, 0], [mats.woodLaminate, mats.steelDark], { smooth: true, edgeSplitAngleDeg: 34 });
const handguardObj = await commitMesh('Handguard_AKM', buildHandguardAKM(), [0, 0, 0], [mats.woodLaminate, mats.steelDark], { smooth: true, edgeSplitAngleDeg: 34 });
const gripObj = await commitMesh('PistolGrip_AKM', buildPistolGripAKM(), [0, 0, 0], [mats.bakelite, mats.steelDark], { smooth: true, edgeSplitAngleDeg: 35 });
const rearSightObj = await commitMesh('RearSight_Tangent', buildRearSightTangent(), [0, 0, 0], [mats.steelDark, mats.stampedSteel], { smooth: false });
const gasBlockObj = await commitMesh('GasBlock_AKM', buildGasBlockAKM(), [0, 0, 0], [mats.stampedSteel, mats.steelDark], { smooth: true, edgeSplitAngleDeg: 32 });
const frontSightObj = await commitMesh('FrontSight_AKM', buildFrontSightAKM(), [0, 0, 0], [mats.steelDark, mats.phosphorAccent], { smooth: true, edgeSplitAngleDeg: 32 });

// Translucent CAD Cutaway Shell
const dustCoverObj = await commitMesh('DustCover', buildDustCover(), [0, 0, 0], [mats.translucentShell], { smooth: true, edgeSplitAngleDeg: 32 });

// Dynamic Barrel & Muzzle Hierarchy
const barrelObj = await commitMesh('Barrel_Assembly', buildBarrelAssembly(), [BARREL_BREECH_X, 0, BARREL_AXIS_Z], [mats.steelDark], { smooth: true, edgeSplitAngleDeg: 32 });

const muzzleAnchor = createEmpty('MuzzleAnchor', [MUZZLE_ANCHOR_X, 0, BARREL_AXIS_Z]);
const attachToMuzzle = (obj, loc = [0, 0, 0]) => {
  obj.parent = muzzleAnchor;
  obj.matrix_parent_inverse = Matrix.Identity(4);
  obj.location = loc;
  return obj;
};

const muzzleSlant = attachToMuzzle(await commitMesh('Muzzle_A2', buildMuzzleSlantComp(), [0, 0, 0], [mats.steelDark], { smooth: true, edgeSplitAngleDeg: 32 }));
const muzzleBrake = attachToMuzzle(await commitMesh('Muzzle_Brake', buildMuzzleFighterBrake(), [0, 0, 0], [mats.steelDark], { smooth: false }));
const suppShell = attachToMuzzle(await commitMesh('Muzzle_Suppressor_Shell', buildPBS1SuppressorShell(), [0, 0, 0], [mats.translucentShell], { smooth: true, edgeSplitAngleDeg: 32 }));
const suppBaffles = attachToMuzzle(await commitMesh('Muzzle_Suppressor_Baffles', buildPBS1SuppressorBaffles(), [0, 0, 0], [mats.amberMech], { smooth: true, edgeSplitAngleDeg: 32 }));
const muzzleTip = createEmpty('MuzzleTip', [SLANT_COMP_LEN, 0, 0], muzzleAnchor);

// Articulated Internal Mechanics & Controls
const bcgObj = await commitMesh('BoltCarrierGroup', buildBoltCarrierGroup(), [0, 0, BARREL_AXIS_Z], [mats.amberMech, mats.chrome], { smooth: true, edgeSplitAngleDeg: 32 });
const springObj = await commitMesh('BufferSpring', buildRecoilSpring(), [RECOIL_SPRING_REAR_X, 0, 0.046], [mats.amberMech], { smooth: true, edgeSplitAngleDeg: 45 });
const selObj = await commitMesh('FireSelector', buildFireSelector(), [-0.088, -0.0195, 0.004], [mats.steelDark, mats.phosphorAccent], { smooth: false });
const trigObj = await commitMesh('Trigger', buildTrigger(), [-0.032, 0, -0.014], [mats.amberMech], { smooth: false });
const magCatchObj = await commitMesh('MagCatch', buildMagCatch(), [0.010, 0, -0.022], [mats.steelDark], { smooth: false });
const magObj = await commitMesh('Magazine_AKM', buildMagazineAKM(), [0.082, 0, -0.014], [mats.stampedSteel, mats.steelDark], { smooth: false });
const roundObj = await commitMesh('ChamberRound_762', buildChamberRound762(), [0.056 + 0.028, 0, BARREL_AXIS_Z], [mats.brass762, mats.copper], { smooth: true, edgeSplitAngleDeg: 35 });

// Anchors & 7.62x39mm Brass Prototype (strictly at world origin 0,0,0)
const ejectionAnchor = createEmpty('EjectionPortAnchor', [0.030, -0.024, BARREL_AXIS_Z + 0.005]);
const brassObj = await commitMesh('BrassCasing_762x39', buildBrassCasing762x39(), [0, 0, 0], [mats.brass762, mats.copper], { smooth: true, edgeSplitAngleDeg: 35 });

C.view_layer.update();

// Optional Multi-Angle Visual Verification Contact Sheets
const renders = {};
if (renderDir) {
  setupStudioLighting();

  // Sheet 1: Full-Rifle 6-Angle Overview (Slant Comp attached, Selector flipped down to AUTO)
  setVisibility(['Muzzle_Brake', 'Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles', 'BrassCasing_762x39'], false);
  // Note: Blender -Y is right side, so rotating FireSelector down around +Y is +0.26 rad in Blender!
  // (In glTF Y-up, Blender +Y maps to glTF -Z, so glTF -0.26 rad around +Z == Blender +0.26 rad around +Y!)
  selObj.rotation_euler = [0, 0.26, 0];
  C.view_layer.update();

  const sheet1Path = `${renderDir}/akm_overview_sheet.png`;
  await ba.render.contact_sheet({
    path: sheet1Path,
    preset: 'eevee_fast',
    cols: 3,
    tile_width: 512,
    tile_height: 340,
    title: 'AKM 7.62x39mm — 6-Angle Articulated CAD Verification (AUTO Selector)',
    views: [
      { label: 'Right / Selector & Handle', location: [0.07, -1.42, -0.01], target: [0.07, 0.0, -0.03], lens: 50 },
      { label: 'Left Side (Dimples & Wood)', location: [0.07,  1.42, -0.01], target: [0.07, 0.0, -0.03], lens: 50 },
      { label: 'Front 3/4 Tactical',        location: [0.88, -0.88,  0.22], target: [0.08, 0.0, -0.02], lens: 50 },
      { label: 'Rear 3/4 Tactical',         location: [-0.78, -0.80, 0.22], target: [0.06, 0.0, -0.02], lens: 50 },
      { label: 'Dust Cover Cutaway',        location: [-0.01, -0.44, 0.08], target: [-0.01, 0.0, 0.020], lens: 60 },
      { label: 'Shooter POV (Iron Sights)', location: [-0.30, 0.00,  0.0715], target: [0.461, 0.0, 0.0705], lens: 62, clip_start: 0.02 },
    ],
  });
  renders.overviewSheet = sheet1Path;

  // Sheet 2: Slant Comp, Fighter Brake, PBS-1 Suppressor + 7 Baffles, Full -102mm Long-Stroke Recoil, Mag Rock-and-Lock, 7.62x39 Casing
  const tilePaths = [];

  // Tile A: Slant Compensator + Hooded Front Sight + Cleaning Rod
  setVisibility(['Muzzle_A2'], true);
  setVisibility(['Muzzle_Brake', 'Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles', 'BrassCasing_762x39'], false);
  const pSlant = `${renderDir}/_tile_slant.png`;
  await ba.render.frame({
    path: pSlant, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.58, -0.20, 0.09], target: [0.475, 0.0, 0.034], lens: 62, clip_start: 0.01 },
  });
  tilePaths.push({ path: pSlant, label: 'Muzzle: AKM Slant Comp + Front Sight' });

  // Tile B: AK-74 / Fighter Dual-Chamber Brake
  setVisibility(['Muzzle_A2'], false);
  setVisibility(['Muzzle_Brake'], true);
  const pBrake = `${renderDir}/_tile_brake.png`;
  await ba.render.frame({
    path: pBrake, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.60, -0.22, 0.09], target: [0.515, 0.0, 0.028], lens: 62, clip_start: 0.01 },
  });
  tilePaths.push({ path: pBrake, label: 'Muzzle: AK Fighter Dual Brake' });

  // Tile C: Stepped PBS-1 Suppressor + 7 Conical Baffles Cutaway
  setVisibility(['Muzzle_Brake'], false);
  setVisibility(['Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles'], true);
  const pSupp = `${renderDir}/_tile_pbs1.png`;
  await ba.render.frame({
    path: pSupp, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.72, -0.38, 0.11], target: [0.575, 0.0, 0.024], lens: 58, clip_start: 0.01 },
  });
  tilePaths.push({ path: pSupp, label: 'PBS-1 Stepped Suppressor (7 Baffles)' });

  // Tile D: Full Long-Stroke Piston Recoil (-102 mm) + Recoil Spring Compression (0.52x)
  setVisibility(['Muzzle_Suppressor_Shell', 'Muzzle_Suppressor_Baffles'], false);
  setVisibility(['Muzzle_A2'], true);
  bcgObj.location = [-0.102, 0, BARREL_AXIS_Z];
  springObj.scale = [0.52, 1.0, 1.0];
  C.view_layer.update();
  const pRecoil = `${renderDir}/_tile_recoil.png`;
  await ba.render.frame({
    path: pRecoil, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.06, -0.56, 0.085], target: [0.06, 0.0, 0.028], lens: 55, clip_start: 0.01 },
  });
  tilePaths.push({ path: pRecoil, label: 'Full Recoil (-102mm) + Piston/Spring' });

  // Restore BCG & test Mag Rock-and-Lock (+22 deg forward rock!) + X-ray internals
  bcgObj.location = [0, 0, BARREL_AXIS_Z];
  springObj.scale = [1.0, 1.0, 1.0];
  setVisibility(['DustCover'], false);
  // In Blender, rotating bottom (-Z) forward (+X) around +Y is -22 deg (-0.384 rad)
  // (Wait: Blender +Y -> glTF -Z, so Blender -22 deg around +Y == glTF +22 deg around +Z!)
  magObj.rotation_euler = [0, (-22 * Math.PI) / 180, 0];
  magObj.location = [0.082, 0, -0.014 - 0.035];
  C.view_layer.update();
  const pRock = `${renderDir}/_tile_mag_rock.png`;
  await ba.render.frame({
    path: pRock, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.05, -0.56, 0.02], target: [0.05, 0.0, -0.05], lens: 52, clip_start: 0.01 },
  });
  tilePaths.push({ path: pRock, label: 'X-Ray Long-Stroke + 22° Mag Rock' });

  // Restore exact neutral rest pose (SAFE selector, seated mag, dust cover visible)
  setVisibility(['DustCover'], true);
  selObj.rotation_euler = [0, 0, 0];
  magObj.rotation_euler = [0, 0, 0];
  magObj.location = [0.082, 0, -0.014];
  C.view_layer.update();

  // Tile F: Isolated 7.62x39mm Bottleneck Casing Macro
  setVisibility(EXPORT_OBJECTS, false);
  setVisibility(['BrassCasing_762x39'], true);
  const pBrass = `${renderDir}/_tile_brass762.png`;
  await ba.render.frame({
    path: pBrass, preset: 'eevee_fast', width: 512, height: 360,
    view: { location: [0.058, -0.088, 0.032], target: [0.0, 0.0, 0.0], lens: 78, clip_start: 0.005 },
  });
  tilePaths.push({ path: pBrass, label: 'BrassCasing_762x39 Macro (Origin)' });

  const sheet2Path = `${renderDir}/akm_details_sheet.png`;
  await ba.render.contact_sheet({
    path: sheet2Path,
    images: tilePaths.map(t => t.path),
    labels: tilePaths.map(t => t.label),
    cols: 3,
    tile_width: 512,
    tile_height: 360,
    title: 'AKM 7.62x39mm — Muzzle Devices, PBS-1 Cutaway, Recoil, Mag Rock & 7.62x39 Casing',
  });
  renders.detailsSheet = sheet2Path;

  // Restore ALL objects visible & exact neutral rest pose before GLB export!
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
  barrel_axis_z: BARREL_AXIS_Z,
  gas_axis_z: GAS_AXIS_Z,
  anchors_blender: {
    Barrel_Assembly: [BARREL_BREECH_X, 0, BARREL_AXIS_Z],
    MuzzleAnchor: [MUZZLE_ANCHOR_X, 0, BARREL_AXIS_Z],
    MuzzleTip_world: [MUZZLE_ANCHOR_X + SLANT_COMP_LEN, 0, BARREL_AXIS_Z],
    EjectionPortAnchor: [0.030, -0.024, BARREL_AXIS_Z + 0.005],
    BufferSpring: [RECOIL_SPRING_REAR_X, 0, 0.046],
    FireSelector_pivot: [-0.088, -0.0195, 0.004],
    Trigger_pin: [-0.032, 0, -0.014],
    MagCatch_pin: [0.010, 0, -0.022],
    Magazine_AKM_lug: [0.082, 0, -0.014],
  },
  anchors_gltf_yup: {
    Barrel_Assembly: [BARREL_BREECH_X, BARREL_AXIS_Z, 0],
    MuzzleAnchor: [MUZZLE_ANCHOR_X, BARREL_AXIS_Z, 0],
    MuzzleTip_world: [MUZZLE_ANCHOR_X + SLANT_COMP_LEN, BARREL_AXIS_Z, 0],
    EjectionPortAnchor: [0.030, BARREL_AXIS_Z + 0.005, 0.024],
    BufferSpring: [RECOIL_SPRING_REAR_X, 0.046, 0],
    FireSelector_pivot: [-0.088, 0.004, 0.0195],
    Trigger_pin: [-0.032, -0.014, 0],
    MagCatch_pin: [0.010, -0.022, 0],
    Magazine_AKM_lug: [0.082, -0.014, 0],
  },
  renders,
  exportInfo,
};
