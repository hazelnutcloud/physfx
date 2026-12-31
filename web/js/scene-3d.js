/**
 * Three.js Stylized Tactical CAD / Wireframe Hologram 3D Cockpit Renderer.
 * Loads articulated `web/firearms/m4a1/model.glb` (with procedural CAD fallback
 * only if the GLB is unavailable), renders translucent cutaway housing with
 * glowing amber internal action, physics-driven animations, live muzzle VFX,
 * 32-instance pooled floor-bouncing 5.56mm brass casings, and 5 camera presets.
 */

import * as THREE from "../vendor/three.module.min.js";
import { GLTFLoader } from "../vendor/GLTFLoader.js";
import { OrbitControls } from "../vendor/OrbitControls.js";

const FLOOR_Y = -0.35;
const BRASS_POOL_SIZE = 32;
const SPARK_POOL_SIZE = 16;
const INCH_TO_M = 0.0254;
const BASE_BARREL_IN = 14.5;
const BCG_TRAVEL_M = 0.088;
const MAG_DROP_M = 0.24;

const TRANSLUCENT_SHELLS = new Set([
  "UpperReceiver",
  "BufferTube",
  "Muzzle_Suppressor_Shell",
]);

const INTERNAL_AMBER_PARTS = new Set([
  "BoltCarrierGroup",
  "BufferWeight",
  "BufferSpring",
  "Trigger",
  "Muzzle_Suppressor_Baffles",
  "ChamberRound_556",
]);

const ACCENT_CONTROL_PARTS = new Set([
  "ChargingHandle",
  "EjectionPortCover",
  "FireSelector",
  "BoltCatch",
  "Magazine_STANAG",
]);

const SELECTOR_ANGLES = {
  safe: 0.0,
  semi: Math.PI * 0.5,
  burst: Math.PI * 0.78,
  auto: Math.PI,
};

const SURFACE_RESTITUTION = {
  concrete: 0.52,
  steel: 0.66,
  wood: 0.4,
  dirt: 0.16,
};

const CAMERA_PRESETS = {
  tac34: {
    pos: new THREE.Vector3(0.46, 0.17, 0.68),
    target: new THREE.Vector3(0.05, 0.01, 0.0),
    fov: 36,
  },
  side: {
    pos: new THREE.Vector3(0.06, 0.025, 0.92),
    target: new THREE.Vector3(0.06, 0.01, 0.0),
    fov: 34,
  },
  ejection: {
    pos: new THREE.Vector3(0.05, 0.075, 0.34),
    target: new THREE.Vector3(-0.01, 0.025, 0.0),
    fov: 35,
  },
  muzzle: {
    pos: new THREE.Vector3(0.64, 0.06, 0.28),
    target: new THREE.Vector3(0.46, 0.024, 0.0),
    fov: 34,
  },
  shooter: {
    pos: new THREE.Vector3(-0.34, 0.093, 0.004),
    target: new THREE.Vector3(0.44, 0.091, 0.0),
    fov: 42,
  },
};

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function easeOutCubic(t) {
  const u = 1 - clamp(t, 0, 1);
  return 1 - u * u * u;
}

export class FirearmScene3D {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.onCameraPresetChange = options.onCameraPresetChange || null;
    this.onModelLoaded = options.onModelLoaded || null;

    this.width = Math.max(1, canvas.clientWidth || window.innerWidth);
    this.height = Math.max(1, canvas.clientHeight || window.innerHeight);

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(this.width, this.height, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.18;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0x070b0f, 0.22);

    this.camera = new THREE.PerspectiveCamera(36, this.width / this.height, 0.02, 30);
    this.camera.position.copy(CAMERA_PRESETS.tac34.pos);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.minDistance = 0.16;
    this.controls.maxDistance = 2.6;
    this.controls.maxPolarAngle = Math.PI * 0.62;
    this.controls.target.copy(CAMERA_PRESETS.tac34.target);
    this.controls.update();

    this.activeCameraPreset = "tac34";
    this.cameraTween = null;

    this.controls.addEventListener("start", () => {
      // Yield immediately to manual user orbit/zoom.
      this.cameraTween = null;
    });

    canvas.addEventListener("dblclick", () => {
      this.setCameraPreset(this.activeCameraPreset);
    });

    // World & Weapon Roots
    this.weaponRoot = new THREE.Group();
    this.weaponRoot.name = "WeaponRoot";
    this.weaponRecoilGroup = new THREE.Group();
    this.weaponRecoilGroup.name = "WeaponRecoilGroup";
    this.weaponRoot.add(this.weaponRecoilGroup);
    this.scene.add(this.weaponRoot);

    this.modelRoot = null;
    this.isFallbackModel = false;
    this.nodes = new Map();
    this.rest = new Map();
    this.barrelBounds = { minX: 0.08, maxX: 0.44, length: 0.36 };
    this.suppressorExitOffsetX = 0.165;

    // Materials cached for dynamic thermal/state highlights
    this.baffleMaterials = [];
    this.boltCatchMaterials = [];
    this.bcgMaterials = [];

    // Weapon visual & mechanical state
    this.state = {
      fireMode: "semi",
      muzzleDevice: "a2",
      barrelLengthIn: 14.5,
      floorSurface: "concrete",
      rpm: 820,
      bufferTwang: 0.75,
      boltLockedOpen: false,
      chambered: true,
      dustCoverOpen: false,
      magInserted: true,
      triggerHeld: false,
    };

    // Kinematic animation states
    this.recoilX = 0;
    this.recoilVelX = 0;
    this.recoilPitch = 0;
    this.recoilPitchVel = 0;
    this.recoilYaw = 0;
    this.recoilYawVel = 0;
    this.magSlamImpulse = 0;

    this.bcgTravel = 0; // 0..1
    this.bcgCycleTimer = 0;
    this.bcgCycleDuration = 0.072;
    this.bcgCycling = false;

    this.twangAmp = 0;
    this.twangPhase = 0;

    this.rackActive = false;
    this.rackTimer = 0;
    this.rackDuration = 0.42;

    this.dustCoverAngle = 0;
    this.triggerAngle = 0;
    this.triggerPulse = 0;
    this.triggerBlockedTimer = 0;
    this.selectorAngle = SELECTOR_ANGLES.semi;
    this.boltCatchAngle = 0;
    this.magDrop = 0;
    this.magDropTarget = 0;

    // Muzzle VFX state
    this.baffleHeat = 0;
    this.vfx = {
      timer: 0,
      duration: 0.085,
      mode: "a2",
      isFrp: false,
      ringTimer: 0,
      ringDuration: 0.24,
      smokeTimer: 0,
      smokeDuration: 0.42,
    };

    // Pooled 3D Brass & Floor Sparks
    this.brassPool = [];
    this.brassCursor = 0;
    this.brassInstanced = null;
    this.sparkPool = [];
    this.sparkCursor = 0;

    // Reusable temp objects (zero hot-path allocations in render loop)
    this._dummy = new THREE.Object3D();
    this._tmpVecA = new THREE.Vector3();
    this._tmpVecB = new THREE.Vector3();
    this._tmpQuat = new THREE.Quaternion();

    this._setupLighting();
    this._setupFloorReticleGrid();
    this._setupMuzzleVfx();
    this._setupFloorSparks();

    this._resizeObserver = new ResizeObserver(() => this.resize());
    this._resizeObserver.observe(canvas.parentElement || canvas);

    this._lastTime = performance.now();
    this._rafId = 0;
    this._disposed = false;
    this._loop = this._loop.bind(this);
    this._rafId = requestAnimationFrame(this._loop);
  }

  _setupLighting() {
    const hemi = new THREE.HemisphereLight(0x3a647a, 0x070c10, 0.9);
    this.scene.add(hemi);

    // Cool overhead architectural key
    const keyLight = new THREE.DirectionalLight(0xcfe9ff, 1.35);
    keyLight.position.set(1.4, 2.2, 1.8);
    this.scene.add(keyLight);

    // Crisp phosphor-green CAD rim light from rear-left
    const rimGreen = new THREE.DirectionalLight(0x38f29c, 1.25);
    rimGreen.position.set(-1.6, 1.1, -1.5);
    this.scene.add(rimGreen);

    // Subtle cool cyan fill on ejection port side
    const fillLight = new THREE.DirectionalLight(0x4cb8d6, 0.65);
    fillLight.position.set(0.3, -0.4, 1.6);
    this.scene.add(fillLight);

    // Warm internal amber highlight near receiver/action
    this.internalLight = new THREE.PointLight(0xf59e0b, 0.85, 1.2, 2.0);
    this.internalLight.position.set(-0.02, 0.04, 0.14);
    this.weaponRecoilGroup.add(this.internalLight);

    // Dynamic muzzle flash burst light
    this.muzzleLight = new THREE.PointLight(0xffb44c, 0.0, 2.8, 1.8);
    this.muzzleLight.position.set(0.48, 0.03, 0.0);
    this.weaponRecoilGroup.add(this.muzzleLight);
  }

  _setupFloorReticleGrid() {
    const floorGroup = new THREE.Group();
    floorGroup.name = "ReticleFloorGrid";
    floorGroup.position.y = FLOOR_Y;

    // Subtle dark datum base disk
    const diskGeo = new THREE.CircleGeometry(1.65, 64);
    diskGeo.rotateX(-Math.PI / 2);
    const diskMat = new THREE.MeshBasicMaterial({
      color: 0x071016,
      transparent: true,
      opacity: 0.68,
      depthWrite: false,
    });
    const disk = new THREE.Mesh(diskGeo, diskMat);
    disk.position.y = -0.002;
    floorGroup.add(disk);

    // Cartesian minor tactical grid
    const gridPos = [];
    const extent = 1.4;
    const step = 0.1;
    for (let v = -extent; v <= extent + 0.001; v += step) {
      const len = Math.sqrt(Math.max(0, extent * extent - v * v));
      if (len > 0.02) {
        gridPos.push(-len, 0, v, len, 0, v);
        gridPos.push(v, 0, -len, v, 0, len);
      }
    }
    const gridGeo = new THREE.BufferGeometry();
    gridGeo.setAttribute("position", new THREE.Float32BufferAttribute(gridPos, 3));
    const gridMat = new THREE.LineBasicMaterial({
      color: 0x38f29c,
      transparent: true,
      opacity: 0.12,
      depthWrite: false,
    });
    floorGroup.add(new THREE.LineSegments(gridGeo, gridMat));

    // Major crosshairs (+X muzzle axis & Z lateral axis)
    const axisGeo = new THREE.BufferGeometry();
    axisGeo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(
        [-1.45, 0.001, 0, 1.45, 0.001, 0, 0, 0.001, -1.45, 0, 0.001, 1.45],
        3
      )
    );
    const axisMat = new THREE.LineBasicMaterial({
      color: 0x38f29c,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
    });
    floorGroup.add(new THREE.LineSegments(axisGeo, axisMat));

    // Concentric range reticle rings (0.25m, 0.50m, 0.85m, 1.25m)
    const radii = [0.25, 0.5, 0.85, 1.25];
    for (let i = 0; i < radii.length; i++) {
      const r = radii[i];
      const segs = 72;
      const ringPts = [];
      for (let s = 0; s < segs; s++) {
        const a0 = (s / segs) * Math.PI * 2;
        const a1 = ((s + 1) / segs) * Math.PI * 2;
        ringPts.push(Math.cos(a0) * r, 0.001, Math.sin(a0) * r);
        ringPts.push(Math.cos(a1) * r, 0.001, Math.sin(a1) * r);
      }
      const ringGeo = new THREE.BufferGeometry();
      ringGeo.setAttribute("position", new THREE.Float32BufferAttribute(ringPts, 3));
      const ringMat = new THREE.LineBasicMaterial({
        color: i === 0 ? 0xf59e0b : 0x38f29c,
        transparent: true,
        opacity: i === 0 ? 0.32 : 0.2 - i * 0.03,
        depthWrite: false,
      });
      floorGroup.add(new THREE.LineSegments(ringGeo, ringMat));
    }

    // Muzzle axis directional chevron on floor (+X)
    const chevronGeo = new THREE.BufferGeometry();
    chevronGeo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(
        [0.92, 0.002, -0.05, 1.0, 0.002, 0, 1.0, 0.002, 0, 0.92, 0.002, 0.05],
        3
      )
    );
    floorGroup.add(
      new THREE.LineSegments(
        chevronGeo,
        new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.55 })
      )
    );

    this.scene.add(floorGroup);
  }

  _setupMuzzleVfx() {
    this.vfxAnchor = new THREE.Group();
    this.vfxAnchor.name = "MuzzleVfxAnchor";
    this.weaponRecoilGroup.add(this.vfxAnchor);

    // 1. A2 Star Flash (crossed glowing diamond blades + bright core cone)
    this.vfxA2Group = new THREE.Group();
    const starShape = new THREE.BufferGeometry();
    const starVerts = new Float32Array([
      // Forward main petal (+X)
      0.0, 0.0, 0.0, 0.06, 0.022, 0.0, 0.16, 0.0, 0.0,
      0.0, 0.0, 0.0, 0.16, 0.0, 0.0, 0.06, -0.022, 0.0,
      // Upper-forward radial prong
      0.0, 0.0, 0.0, 0.035, 0.08, 0.0, 0.055, 0.02, 0.0,
      // Lower-forward radial prong
      0.0, 0.0, 0.0, 0.055, -0.02, 0.0, 0.035, -0.08, 0.0,
    ]);
    starShape.setAttribute("position", new THREE.BufferAttribute(starVerts, 3));

    this.vfxA2Mat = new THREE.MeshBasicMaterial({
      color: 0xffc857,
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    for (let i = 0; i < 3; i++) {
      const plane = new THREE.Mesh(starShape, this.vfxA2Mat);
      plane.rotation.x = (i * Math.PI) / 3;
      this.vfxA2Group.add(plane);
    }
    const coreGeo = new THREE.ConeGeometry(0.028, 0.11, 10);
    coreGeo.rotateZ(-Math.PI / 2);
    coreGeo.translate(0.055, 0, 0);
    this.vfxCoreMat = new THREE.MeshBasicMaterial({
      color: 0xfff5d6,
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.vfxA2Group.add(new THREE.Mesh(coreGeo, this.vfxCoreMat));
    this.vfxA2Group.visible = false;
    this.vfxAnchor.add(this.vfxA2Group);

    // 2. Holographic Expanding Shock Ring (perpendicular to +X)
    const shockGeo = new THREE.RingGeometry(0.024, 0.032, 36);
    shockGeo.rotateY(Math.PI / 2);
    this.vfxShockRingMat = new THREE.MeshBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.vfxShockRing = new THREE.Mesh(shockGeo, this.vfxShockRingMat);
    this.vfxShockRing.visible = false;
    this.vfxAnchor.add(this.vfxShockRing);

    // 3. Muzzle Brake Twin Lateral Side-Port Jets (±95°, swept 5° rearward)
    this.vfxBrakeGroup = new THREE.Group();
    const jetConeGeo = new THREE.ConeGeometry(0.032, 0.19, 12, 1, true);
    // Point cone tip along +Z then rotate slightly back (-X) by 5°
    jetConeGeo.rotateX(Math.PI / 2);
    jetConeGeo.translate(0, 0, 0.095);

    this.vfxBrakeMat = new THREE.MeshBasicMaterial({
      color: 0xff9f2e,
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    const jetRight = new THREE.Mesh(jetConeGeo, this.vfxBrakeMat);
    jetRight.position.set(-0.012, 0, 0.01);
    jetRight.rotation.y = -0.09; // +95° from +X muzzle axis
    const jetLeft = new THREE.Mesh(jetConeGeo, this.vfxBrakeMat);
    jetLeft.position.set(-0.012, 0, -0.01);
    jetLeft.rotation.y = Math.PI + 0.09; // -95° from +X muzzle axis

    // Inner white-hot lateral cores
    const innerJetGeo = new THREE.ConeGeometry(0.014, 0.12, 10);
    innerJetGeo.rotateX(Math.PI / 2);
    innerJetGeo.translate(0, 0, 0.06);
    const innerRight = new THREE.Mesh(innerJetGeo, this.vfxCoreMat);
    innerRight.position.copy(jetRight.position);
    innerRight.rotation.copy(jetRight.rotation);
    const innerLeft = new THREE.Mesh(innerJetGeo, this.vfxCoreMat);
    innerLeft.position.copy(jetLeft.position);
    innerLeft.rotation.copy(jetLeft.rotation);

    // Twin lateral shock rings
    const sideRingGeo = new THREE.RingGeometry(0.018, 0.025, 28);
    this.vfxBrakeRingMat = new THREE.MeshBasicMaterial({
      color: 0xffb733,
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.vfxBrakeRingR = new THREE.Mesh(sideRingGeo, this.vfxBrakeRingMat);
    this.vfxBrakeRingR.position.set(-0.015, 0, 0.04);
    this.vfxBrakeRingL = new THREE.Mesh(sideRingGeo, this.vfxBrakeRingMat);
    this.vfxBrakeRingL.position.set(-0.015, 0, -0.04);

    // Subdued forward muzzle tip flash for brake
    const brakeFwd = new THREE.Mesh(coreGeo, this.vfxBrakeMat);
    brakeFwd.scale.set(0.55, 0.55, 0.55);

    this.vfxBrakeGroup.add(
      jetRight,
      jetLeft,
      innerRight,
      innerLeft,
      this.vfxBrakeRingR,
      this.vfxBrakeRingL,
      brakeFwd
    );
    this.vfxBrakeGroup.visible = false;
    this.vfxAnchor.add(this.vfxBrakeGroup);

    // 4. Suppressor Forward Gas Bleed Puff & Cold-Bore FRP Flash
    this.vfxSuppGroup = new THREE.Group();
    const puffGeo = new THREE.ConeGeometry(0.042, 0.16, 14, 1, true);
    puffGeo.rotateZ(-Math.PI / 2);
    puffGeo.translate(0.08, 0, 0);
    this.vfxSuppGasMat = new THREE.MeshBasicMaterial({
      color: 0x7de6c4,
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.vfxSuppGas = new THREE.Mesh(puffGeo, this.vfxSuppGasMat);

    // Brighter, hotter First-Round Pop flash cone (shown when isFrp === true)
    const frpGeo = new THREE.ConeGeometry(0.036, 0.14, 12);
    frpGeo.rotateZ(-Math.PI / 2);
    frpGeo.translate(0.07, 0, 0);
    this.vfxFrpMat = new THREE.MeshBasicMaterial({
      color: 0xffaa2b,
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.vfxFrpFlash = new THREE.Mesh(frpGeo, this.vfxFrpMat);
    this.vfxSuppGroup.add(this.vfxSuppGas, this.vfxFrpFlash);
    this.vfxSuppGroup.visible = false;
    this.vfxAnchor.add(this.vfxSuppGroup);
  }

  _setupFloorSparks() {
    const sparkGeo = new THREE.RingGeometry(0.012, 0.018, 24);
    sparkGeo.rotateX(-Math.PI / 2);
    for (let i = 0; i < SPARK_POOL_SIZE; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0xf59e0b,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(sparkGeo, mat);
      mesh.visible = false;
      mesh.position.y = FLOOR_Y + 0.003;
      this.scene.add(mesh);
      this.sparkPool.push({ mesh, mat, active: false, age: 0, duration: 0.34, scaleMax: 3.5 });
    }
  }

  async loadModel(modelUrl = "./firearms/m4a1/model.glb") {
    const loader = new GLTFLoader();
    try {
      const gltf = await new Promise((resolve, reject) => {
        loader.load(modelUrl, resolve, undefined, reject);
      });
      this._mountWeaponScene(gltf.scene, false);
    } catch (err) {
      console.warn(
        `[scene-3d] Could not load "${modelUrl}" (${err?.message || err}); using procedural CAD hologram fallback.`
      );
      const fallback = this._buildProceduralFallbackM4A1();
      this._mountWeaponScene(fallback, true);
    }
  }

  _mountWeaponScene(rootObj, isFallback) {
    if (this.modelRoot) {
      this.weaponRecoilGroup.remove(this.modelRoot);
    }
    this.modelRoot = rootObj;
    this.isFallbackModel = isFallback;
    this.nodes.clear();
    this.rest.clear();
    this.baffleMaterials = [];
    this.boltCatchMaterials = [];
    this.bcgMaterials = [];

    this.weaponRecoilGroup.add(rootObj);

    // Index all named nodes first
    rootObj.traverse((obj) => {
      if (obj.name) {
        this.nodes.set(obj.name, obj);
      }
    });

    // Collect mesh list BEFORE appending EdgesGeometry wireframe children
    const meshes = [];
    rootObj.traverse((obj) => {
      if (obj.isMesh) {
        meshes.push(obj);
      }
    });

    // Apply Stylized Tactical CAD / Wireframe Hologram materials
    for (const mesh of meshes) {
      const role = this._classifyNodeRole(mesh);
      if (role === "brassPrototype") {
        continue;
      }
      this._applyCadStyle(mesh, role);
    }

    // Record exact rest transforms for every named node
    for (const [name, obj] of this.nodes.entries()) {
      this.rest.set(name, {
        position: obj.position.clone(),
        rotation: obj.rotation.clone(),
        scale: obj.scale.clone(),
      });
    }

    // Compute Barrel_Assembly local X bounds for exact rear-pinned scaling
    const barrel = this._getNode("Barrel_Assembly");
    if (barrel) {
      const box = this._computeLocalBounds(barrel);
      if (box && isFinite(box.min.x) && isFinite(box.max.x) && box.max.x - box.min.x > 0.05) {
        this.barrelBounds = {
          minX: box.min.x,
          maxX: box.max.x,
          length: box.max.x - box.min.x,
        };
      }
    }

    // Measure Suppressor shell length relative to MuzzleAnchor for accurate VFX exit
    const suppShell = this._getNode("Muzzle_Suppressor_Shell");
    if (suppShell) {
      const box = this._computeLocalBounds(suppShell);
      if (box && isFinite(box.max.x) && box.max.x > 0.04) {
        this.suppressorExitOffsetX = suppShell.position.x + box.max.x * suppShell.scale.x + 0.01;
      }
    }

    // Build 32-instance brass casing pool from BrassCasing_556 prototype
    this._setupBrassPool();

    // Apply current weapon configuration (barrel length, muzzle device, selector, chamber round)
    this.applyConfig({
      barrelLengthIn: this.state.barrelLengthIn,
      muzzleDevice: this.state.muzzleDevice,
      fireMode: this.state.fireMode,
      floorSurface: this.state.floorSurface,
      rpm: this.state.rpm,
      bufferTwang: this.state.bufferTwang,
    });
    this.applyWeaponState({
      boltLockedOpen: this.state.boltLockedOpen,
      chambered: this.state.chambered,
      dustCoverOpen: this.state.dustCoverOpen,
      magInserted: this.state.magInserted,
      fireMode: this.state.fireMode,
    });

    if (typeof this.onModelLoaded === "function") {
      this.onModelLoaded({
        isFallback,
        nodeNames: Array.from(this.nodes.keys()),
      });
    }
  }

  _classifyNodeRole(mesh) {
    let cur = mesh;
    while (cur) {
      const n = cur.name || "";
      if (n === "BrassCasing_556") return "brassPrototype";
      if (TRANSLUCENT_SHELLS.has(n)) return "translucent";
      if (INTERNAL_AMBER_PARTS.has(n)) return "internalAmber";
      if (ACCENT_CONTROL_PARTS.has(n)) return "accentControl";
      cur = cur.parent;
    }
    return "opaqueShell";
  }

  _applyCadStyle(mesh, role) {
    const nodeName = this._nearestNamedPart(mesh);
    const origMat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    const origName = String(origMat?.name || "").toLowerCase();
    const isOpticLens =
      origName.includes("optic_lens") ||
      (this._hasAncestor(mesh, "Optic_Holo") &&
        (origName.includes("lens") ||
          origName.includes("glass") ||
          origMat?.transparent ||
          (origMat?.opacity != null && origMat.opacity < 0.9)));

    let mat;
    let edgeColor = 0x38f29c;
    let edgeOpacity = 0.66;

    if (isOpticLens) {
      mat = new THREE.MeshStandardMaterial({
        color: 0x1ee69a,
        emissive: 0x38f29c,
        emissiveIntensity: 0.72,
        roughness: 0.08,
        metalness: 0.1,
        transparent: true,
        opacity: 0.22,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      mesh.renderOrder = 4;
      mesh.material = mat;
      return;
    }

    if (role === "translucent") {
      mat = new THREE.MeshStandardMaterial({
        color: 0x0e1d26,
        emissive: 0x0a2e28,
        emissiveIntensity: 0.42,
        roughness: 0.24,
        metalness: 0.35,
        transparent: true,
        opacity: nodeName === "Muzzle_Suppressor_Shell" ? 0.3 : 0.34,
        depthWrite: false,
        side: THREE.FrontSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
      mesh.renderOrder = 3;
      edgeColor = 0x38f29c;
      edgeOpacity = 0.88;
    } else if (role === "internalAmber") {
      const isRound = nodeName === "ChamberRound_556";
      const isSpring = nodeName === "BufferSpring";
      const isBaffles = nodeName === "Muzzle_Suppressor_Baffles";
      mat = new THREE.MeshStandardMaterial({
        color: isRound ? 0xb8893a : 0x3a2208,
        emissive: isRound ? 0xd97706 : 0xf59e0b,
        emissiveIntensity: isSpring ? 1.15 : isBaffles ? 0.72 : 0.92,
        roughness: isRound ? 0.3 : 0.36,
        metalness: 0.72,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
      mesh.renderOrder = 1;
      edgeColor = isRound ? 0xfde68a : 0xfbbf24;
      edgeOpacity = 0.9;

      if (isBaffles) this.baffleMaterials.push(mat);
      if (nodeName === "BoltCarrierGroup") this.bcgMaterials.push(mat);
    } else if (role === "accentControl") {
      mat = new THREE.MeshStandardMaterial({
        color: 0x16202a,
        emissive: 0x08201e,
        emissiveIntensity: 0.38,
        roughness: 0.48,
        metalness: 0.7,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
      mesh.renderOrder = 2;
      edgeColor = 0x5ef7b5;
      edgeOpacity = 0.76;
      if (nodeName === "BoltCatch") {
        this.boltCatchMaterials.push(mat);
      }
    } else {
      // Opaque CAD Shell (#121920 dark anodized slate gunmetal)
      mat = new THREE.MeshStandardMaterial({
        color: 0x121920,
        emissive: 0x061418,
        emissiveIntensity: 0.32,
        roughness: 0.56,
        metalness: 0.68,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
      mesh.renderOrder = 2;
      edgeColor = 0x38f29c;
      edgeOpacity = 0.64;
    }

    mesh.material = mat;

    // Add crisp EdgesGeometry CAD crease lines (threshold 22°)
    if (mesh.geometry) {
      const edgesGeo = new THREE.EdgesGeometry(mesh.geometry, 22);
      const edgeMat = new THREE.LineBasicMaterial({
        color: edgeColor,
        transparent: true,
        opacity: edgeOpacity,
        depthWrite: false,
      });
      const lines = new THREE.LineSegments(edgesGeo, edgeMat);
      lines.name = `${mesh.name || "mesh"}_CadEdges`;
      lines.renderOrder = mesh.renderOrder + 1;
      mesh.add(lines);
    }
  }

  _hasAncestor(obj, targetName) {
    let cur = obj;
    while (cur) {
      if (cur.name === targetName) return true;
      cur = cur.parent;
    }
    return false;
  }

  _nearestNamedPart(obj) {
    let cur = obj;
    while (cur) {
      if (
        TRANSLUCENT_SHELLS.has(cur.name) ||
        INTERNAL_AMBER_PARTS.has(cur.name) ||
        ACCENT_CONTROL_PARTS.has(cur.name)
      ) {
        return cur.name;
      }
      cur = cur.parent;
    }
    return obj.name || "";
  }

  _computeLocalBounds(obj) {
    const box = new THREE.Box3();
    let found = false;
    obj.updateMatrixWorld(true);
    const invRoot = obj.matrixWorld.clone().invert();
    obj.traverse((child) => {
      if (child.isMesh && child.geometry) {
        child.geometry.computeBoundingBox();
        if (child.geometry.boundingBox) {
          const b = child.geometry.boundingBox.clone();
          const rel = new THREE.Matrix4().multiplyMatrices(invRoot, child.matrixWorld);
          b.applyMatrix4(rel);
          box.union(b);
          found = true;
        }
      }
    });
    return found ? box : null;
  }

  _setupBrassPool() {
    if (this.brassInstanced) {
      this.scene.remove(this.brassInstanced);
      this.brassInstanced.dispose();
      this.brassInstanced = null;
    }

    let brassGeo = null;
    const proto = this._getNode("BrassCasing_556");
    if (proto) {
      proto.visible = false;
      proto.traverse((child) => {
        if (!brassGeo && child.isMesh && child.geometry) {
          brassGeo = child.geometry.clone();
        }
      });
    }

    if (!brassGeo) {
      // Realistic 5.56x45mm bottleneck casing fallback (~45 mm long, ~9.5 mm base dia)
      const pts = [
        new THREE.Vector2(0.0048, -0.022),
        new THREE.Vector2(0.0048, -0.019),
        new THREE.Vector2(0.0042, -0.0185),
        new THREE.Vector2(0.0047, -0.017),
        new THREE.Vector2(0.0045, 0.009),
        new THREE.Vector2(0.0032, 0.0145),
        new THREE.Vector2(0.0031, 0.0225),
      ];
      brassGeo = new THREE.LatheGeometry(pts, 12);
      brassGeo.rotateZ(Math.PI / 2);
    }

    const brassMat = new THREE.MeshStandardMaterial({
      color: 0xe6b84c,
      emissive: 0x8a5209,
      emissiveIntensity: 0.72,
      roughness: 0.28,
      metalness: 0.88,
    });

    this.brassInstanced = new THREE.InstancedMesh(brassGeo, brassMat, BRASS_POOL_SIZE);
    this.brassInstanced.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.brassInstanced.frustumCulled = false;

    this.brassPool = [];
    this._dummy.scale.set(0, 0, 0);
    this._dummy.position.set(0, -10, 0);
    this._dummy.updateMatrix();
    for (let i = 0; i < BRASS_POOL_SIZE; i++) {
      this.brassInstanced.setMatrixAt(i, this._dummy.matrix);
      this.brassPool.push({
        active: false,
        casingId: null,
        pos: new THREE.Vector3(0, -10, 0),
        vel: new THREE.Vector3(),
        rot: new THREE.Euler(),
        angVel: new THREE.Vector3(),
        age: 0,
        life: 6.0,
        bounces: 0,
      });
    }
    this.brassInstanced.instanceMatrix.needsUpdate = true;
    this.scene.add(this.brassInstanced);
  }

  _getNode(name) {
    if (this.nodes.has(name)) return this.nodes.get(name);
    const lower = name.toLowerCase();
    for (const [k, v] of this.nodes.entries()) {
      if (k.toLowerCase() === lower) return v;
    }
    return null;
  }

  /**
   * Apply tune/configuration updates (barrel length, muzzle device, surface, RPM, twang).
   */
  applyConfig(cfg = {}) {
    if (cfg.barrelLengthIn != null) {
      this.state.barrelLengthIn = clamp(Number(cfg.barrelLengthIn) || 14.5, 10.3, 20.0);
    }
    if (cfg.muzzleDevice) {
      this.state.muzzleDevice = cfg.muzzleDevice;
    }
    if (cfg.fireMode) {
      this.state.fireMode = cfg.fireMode;
    }
    if (cfg.floorSurface) {
      this.state.floorSurface = cfg.floorSurface;
    }
    if (cfg.rpm != null) {
      this.state.rpm = clamp(Number(cfg.rpm) || 820, 600, 1050);
    }
    if (cfg.bufferTwang != null) {
      this.state.bufferTwang = clamp(Number(cfg.bufferTwang) || 0.75, 0, 1.5);
    }

    this._syncBarrelAndMuzzle();
  }

  _syncBarrelAndMuzzle() {
    const deltaM = (this.state.barrelLengthIn - BASE_BARREL_IN) * INCH_TO_M;

    const barrel = this._getNode("Barrel_Assembly");
    const barrelRest = this.rest.get("Barrel_Assembly");
    let scaleFactor = 1.0;
    if (barrel && barrelRest) {
      const baseLen = Math.max(0.15, this.barrelBounds.length);
      scaleFactor = clamp((baseLen + deltaM) / baseLen, 0.55, 1.65);
      const s0 = barrelRest.scale.x;
      const s1 = s0 * scaleFactor;
      barrel.scale.x = s1;
      // Pin rear end of barrel cleanly inside upper receiver regardless of pivot origin
      barrel.position.x = barrelRest.position.x + (s0 - s1) * this.barrelBounds.minX;
    }

    const anchor = this._getNode("MuzzleAnchor");
    const anchorRest = this.rest.get("MuzzleAnchor");
    if (anchor && anchorRest) {
      if (barrel && anchor.parent === barrel) {
        // Counter-scale if MuzzleAnchor is nested inside Barrel_Assembly so muzzle devices keep true proportions
        anchor.scale.x = anchorRest.scale.x / scaleFactor;
        anchor.position.x = anchorRest.position.x;
      } else {
        anchor.position.x = anchorRest.position.x + deltaM;
      }
    }

    const dev = this.state.muzzleDevice;
    const mA2 = this._getNode("Muzzle_A2");
    const mBrake = this._getNode("Muzzle_Brake");
    const mSuppShell = this._getNode("Muzzle_Suppressor_Shell");
    const mSuppBaffles = this._getNode("Muzzle_Suppressor_Baffles");

    if (mA2) mA2.visible = dev === "a2";
    if (mBrake) mBrake.visible = dev === "brake";
    if (mSuppShell) mSuppShell.visible = dev === "suppressor";
    if (mSuppBaffles) mSuppBaffles.visible = dev === "suppressor";

    this._syncMuzzleVfxPosition();
  }

  _syncMuzzleVfxPosition() {
    const muzzleTip = this._getNode("MuzzleTip");
    const anchor = this._getNode("MuzzleAnchor");
    const dev = this.state.muzzleDevice;

    this.weaponRecoilGroup.updateMatrixWorld(true);
    const invRecoil = this.weaponRecoilGroup.matrixWorld.clone().invert();

    if (dev === "suppressor" && anchor) {
      this._tmpVecA.set(this.suppressorExitOffsetX, 0, 0);
      anchor.localToWorld(this._tmpVecA);
      this._tmpVecA.applyMatrix4(invRecoil);
      this.vfxAnchor.position.copy(this._tmpVecA);
    } else if (muzzleTip) {
      muzzleTip.getWorldPosition(this._tmpVecA);
      this._tmpVecA.applyMatrix4(invRecoil);
      this.vfxAnchor.position.copy(this._tmpVecA);
    } else if (anchor) {
      anchor.getWorldPosition(this._tmpVecA);
      this._tmpVecA.applyMatrix4(invRecoil);
      this._tmpVecA.x += dev === "suppressor" ? 0.165 : 0.048;
      this.vfxAnchor.position.copy(this._tmpVecA);
    } else {
      const deltaM = (this.state.barrelLengthIn - BASE_BARREL_IN) * INCH_TO_M;
      this.vfxAnchor.position.set(0.47 + deltaM + (dev === "suppressor" ? 0.13 : 0), 0.032, 0);
    }
    this.muzzleLight.position.copy(this.vfxAnchor.position);
    this.muzzleLight.position.x += 0.04;
  }

  applyWeaponState(ws = {}) {
    if (ws.fireMode) this.state.fireMode = ws.fireMode;
    if (ws.boltLockedOpen != null) this.state.boltLockedOpen = Boolean(ws.boltLockedOpen);
    if (ws.chambered != null) this.state.chambered = Boolean(ws.chambered);
    if (ws.dustCoverOpen != null) this.state.dustCoverOpen = Boolean(ws.dustCoverOpen);
    if (ws.magInserted != null) {
      this.state.magInserted = Boolean(ws.magInserted);
      this.magDropTarget = this.state.magInserted ? 0 : 1;
    }

    const roundNode = this._getNode("ChamberRound_556");
    if (roundNode) {
      roundNode.visible = this.state.chambered && !this.state.boltLockedOpen;
    }
  }

  setTriggerHeld(held) {
    this.state.triggerHeld = Boolean(held);
  }

  /**
   * Dispatch real-time AudioWorklet `fxEvent` into 3D kinematics, VFX & brass pool.
   */
  handleFxEvent(evt) {
    if (!evt || !evt.kind) return;
    switch (evt.kind) {
      case "shot":
        this.triggerShot(evt);
        break;
      case "dryFire":
        this.triggerPulse = 1.0;
        break;
      case "blockedTrigger":
        this.triggerBlockedTimer = 0.14;
        break;
      case "safetyClick": {
        const nextMode = evt.mode ?? evt.fireMode;
        if (nextMode) this.state.fireMode = nextMode;
        break;
      }
      case "brassBounce":
        this.syncBrassBounce(evt);
        break;
      case "reloadStage":
        this.handleReloadStage(evt.stage);
        break;
      case "rackBolt": {
        const stg = String(evt.stage || "pull").toLowerCase();
        if (stg === "pull" || stg === "pull_start") {
          this.triggerRackBolt(false);
        } else if (stg === "rear") {
          const shouldEject = evt.ejectedRound != null ? Boolean(evt.ejectedRound) : this.state.chambered;
          if (shouldEject) {
            this._spawnBrassCasing(evt.casingId ?? null, true);
          }
        }
        break;
      }
      case "boltRelease":
        if (evt.wasLockedOpen !== false) {
          this.triggerBoltRelease();
        }
        break;
      case "magEject":
        if (evt.action === "inserted") {
          this.magDropTarget = 0.0;
          this.state.magInserted = true;
          this.magSlamImpulse = 0.008;
        } else {
          this.magDropTarget = 1.0;
          this.state.magInserted = false;
        }
        break;
      default:
        break;
    }
  }

  triggerShot(evt = {}) {
    const dev = evt.muzzleDevice || this.state.muzzleDevice || "a2";
    const isFrp = Boolean(evt.isFrp);
    const barrelFactor = clamp(14.5 / (this.state.barrelLengthIn || 14.5), 0.78, 1.25);

    // 1. Weapon recoil & muzzle climb (tamed by brake, modulated by barrel length)
    let kickScale = 1.0 * barrelFactor;
    let climbScale = 1.0 * barrelFactor;
    if (dev === "brake") {
      kickScale *= 0.82;
      climbScale *= 0.44; // Side-ported brake strongly tames muzzle climb
    } else if (dev === "suppressor") {
      kickScale *= 0.96;
      climbScale *= 0.78;
    }

    this.recoilVelX -= 0.42 * kickScale;
    this.recoilPitchVel += (0.58 + Math.random() * 0.14) * climbScale;
    this.recoilYawVel += (Math.random() - 0.5) * 0.14 * climbScale;

    // 2. Bolt Carrier Group + Buffer Weight + Buffer Spring cycle
    this.bcgCycling = true;
    this.bcgCycleTimer = 0;
    const cyclePeriod = 60 / Math.max(600, this.state.rpm || 820);
    this.bcgCycleDuration = clamp(cyclePeriod * 0.86, 0.05, 0.095);
    this.state.dustCoverOpen = true;
    this.triggerPulse = 1.0;

    // Buffer spring axial twang excitation
    this.twangAmp = Math.min(1.0, this.twangAmp + 0.55 * (0.35 + this.state.bufferTwang));

    // 3. Muzzle VFX
    this._syncMuzzleVfxPosition();
    this.vfx.mode = dev;
    this.vfx.isFrp = isFrp;
    this.vfx.timer = 0.0001;
    this.vfx.duration = dev === "suppressor" ? (isFrp ? 0.095 : 0.065) : 0.075;
    this.vfx.ringTimer = 0.0001;
    this.vfx.ringDuration = dev === "suppressor" ? (isFrp ? 0.24 : 0.18) : 0.23;
    this.vfx.smokeTimer = 0.0001;
    this.vfx.smokeDuration = dev === "suppressor" ? 0.52 : 0.22;

    if (dev === "suppressor") {
      this.baffleHeat = clamp(this.baffleHeat + (isFrp ? 0.58 : 0.22), 0, 1.35);
    }

    // Random roll on A2 star flash for lively per-shot variation
    this.vfxA2Group.rotation.x = Math.random() * Math.PI * 2;
    this.vfxBrakeGroup.rotation.x = (Math.random() - 0.5) * 0.14;

    // 4. Spawn 3D spinning 5.56mm brass casing from EjectionPortAnchor
    this._spawnBrassCasing(evt.casingId ?? null, false);
  }

  triggerRackBolt(ejectedRound = false) {
    this.rackActive = true;
    this.rackTimer = 0;
    this.state.dustCoverOpen = true;
    this.state.boltLockedOpen = false;
    if (ejectedRound) {
      this._spawnBrassCasing(null, true);
    }
  }

  triggerBoltRelease() {
    this.state.boltLockedOpen = false;
    this.bcgCycling = false;
    this.twangAmp = Math.min(1.0, this.twangAmp + 0.72 * (0.4 + this.state.bufferTwang));
    this.recoilVelX += 0.11; // Forward BCG lock-up momentum impulse
  }

  handleReloadStage(stage) {
    const s = String(stage || "").toLowerCase();
    if (s === "mag_out" || s.includes("eject") || s.includes("remove")) {
      this.magDropTarget = 1.0;
      this.state.magInserted = false;
    } else if (s === "mag_in" || s === "mag_seat" || s.includes("insert")) {
      this.magDropTarget = 0.0;
      this.state.magInserted = true;
      this.magSlamImpulse = 0.008;
    } else if (s === "bolt_release" || s.includes("slap")) {
      this.triggerBoltRelease();
    } else if (s === "rack_pull" || s === "charging_handle") {
      this.triggerRackBolt(false);
    } else if (s.includes("done") || s.includes("complete")) {
      this.magDropTarget = 0.0;
      this.state.magInserted = true;
    }
  }

  _spawnBrassCasing(casingId, gentle = false) {
    if (!this.brassInstanced || this.brassPool.length === 0) return;

    const slot = this.brassPool[this.brassCursor];
    this.brassCursor = (this.brassCursor + 1) % BRASS_POOL_SIZE;

    const portAnchor = this._getNode("EjectionPortAnchor");
    this.weaponRecoilGroup.updateMatrixWorld(true);
    if (portAnchor) {
      portAnchor.getWorldPosition(slot.pos);
    } else {
      this._tmpVecA.set(0.015, 0.032, 0.028);
      this.weaponRecoilGroup.localToWorld(this._tmpVecA);
      slot.pos.copy(this._tmpVecA);
    }

    const scale = gentle ? 0.52 : 1.0;
    slot.vel.set(
      (-0.22 + (Math.random() - 0.5) * 0.55) * scale,
      (1.25 + Math.random() * 0.55) * scale,
      (1.65 + Math.random() * 0.72) * scale
    );
    slot.rot.set(Math.random() * Math.PI, Math.random() * Math.PI, Math.random() * Math.PI);
    slot.angVel.set(
      (14 + Math.random() * 14) * (Math.random() < 0.5 ? 1 : -1),
      (18 + Math.random() * 18) * (Math.random() < 0.5 ? 1 : -1),
      (10 + Math.random() * 12) * (Math.random() < 0.5 ? 1 : -1)
    );
    slot.active = true;
    slot.casingId = casingId;
    slot.age = 0;
    slot.life = 5.8;
    slot.bounces = 0;
  }

  syncBrassBounce(evt) {
    const casingId = evt.casingId;
    const speed = clamp(Number(evt.speed) || 1.2, 0.15, 4.5);
    const surface = evt.surface || this.state.floorSurface || "concrete";
    const restitution = SURFACE_RESTITUTION[surface] ?? 0.48;

    let slot = null;
    if (casingId != null) {
      slot = this.brassPool.find((b) => b.active && b.casingId === casingId) || null;
    }
    if (!slot) {
      // Pick the freshest airborne/bouncing casing so floor sparks stay visually synced
      for (let i = 0; i < this.brassPool.length; i++) {
        const b = this.brassPool[i];
        if (b.active && b.age < 2.2) {
          if (!slot || b.age < slot.age) slot = b;
        }
      }
    }

    if (slot) {
      slot.pos.y = FLOOR_Y + 0.007;
      slot.vel.y = Math.max(0.18, speed * restitution * 0.58);
      slot.vel.x *= 0.78;
      slot.vel.z *= 0.78;
      slot.angVel.multiplyScalar(0.72);
      slot.bounces++;
      this._spawnFloorSpark(slot.pos.x, slot.pos.z, clamp(speed * 0.5, 0.35, 1.4));
    }
  }

  _spawnFloorSpark(x, z, intensity = 0.8) {
    const s = this.sparkPool[this.sparkCursor];
    this.sparkCursor = (this.sparkCursor + 1) % SPARK_POOL_SIZE;
    s.active = true;
    s.age = 0;
    s.duration = 0.28 + intensity * 0.1;
    s.scaleMax = 2.2 + intensity * 2.4;
    s.mesh.position.set(x, FLOOR_Y + 0.003, z);
    s.mesh.scale.set(0.5, 0.5, 0.5);
    s.mesh.visible = true;
    s.mat.opacity = clamp(0.75 * intensity, 0.25, 0.9);
  }

  setCameraPreset(presetId) {
    const base = CAMERA_PRESETS[presetId];
    if (!base) return;
    this.activeCameraPreset = presetId;

    const toPos = base.pos.clone();
    const toTarget = base.target.clone();

    // Track dynamic barrel/muzzle length when framing MUZZLE preset
    if (presetId === "muzzle") {
      const deltaM = (this.state.barrelLengthIn - BASE_BARREL_IN) * INCH_TO_M;
      const suppExtra = this.state.muzzleDevice === "suppressor" ? 0.08 : 0.0;
      toPos.x += deltaM + suppExtra;
      toTarget.x += deltaM + suppExtra;
    }

    this.cameraTween = {
      fromPos: this.camera.position.clone(),
      toPos,
      fromTarget: this.controls.target.clone(),
      toTarget,
      fromFov: this.camera.fov,
      toFov: base.fov,
      elapsed: 0,
      duration: 0.52,
    };

    if (typeof this.onCameraPresetChange === "function") {
      this.onCameraPresetChange(presetId);
    }
  }

  resize() {
    const parent = this.canvas.parentElement;
    const w = Math.max(1, parent ? parent.clientWidth : window.innerWidth);
    const h = Math.max(1, parent ? parent.clientHeight : window.innerHeight);
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  _loop(now) {
    if (this._disposed) return;
    this._rafId = requestAnimationFrame(this._loop);
    const dt = clamp((now - this._lastTime) * 0.001, 0.001, 0.05);
    this._lastTime = now;

    this._updateCamera(dt);
    this._updateKinematics(dt);
    this._updateMuzzleVfx(dt);
    this._updateBrassAndSparks(dt);

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  _updateCamera(dt) {
    if (!this.cameraTween) return;
    const tw = this.cameraTween;
    tw.elapsed += dt;
    const t = easeOutCubic(tw.elapsed / tw.duration);
    this.camera.position.lerpVectors(tw.fromPos, tw.toPos, t);
    this.controls.target.lerpVectors(tw.fromTarget, tw.toTarget, t);
    const nextFov = lerp(tw.fromFov, tw.toFov, t);
    if (Math.abs(nextFov - this.camera.fov) > 0.01) {
      this.camera.fov = nextFov;
      this.camera.updateProjectionMatrix();
    }
    if (tw.elapsed >= tw.duration) {
      this.cameraTween = null;
    }
  }

  _updateKinematics(dt) {
    // 1. Recoil damped spring oscillator
    const stiffnessX = 240;
    const dampingX = 24;
    this.recoilVelX += (-stiffnessX * this.recoilX - dampingX * this.recoilVelX) * dt;
    this.recoilX = clamp(this.recoilX + this.recoilVelX * dt, -0.055, 0.02);

    const stiffnessP = 180;
    const dampingP = 20;
    this.recoilPitchVel += (-stiffnessP * this.recoilPitch - dampingP * this.recoilPitchVel) * dt;
    this.recoilPitch = clamp(this.recoilPitch + this.recoilPitchVel * dt, -0.04, 0.14);

    this.recoilYawVel += (-160 * this.recoilYaw - 18 * this.recoilYawVel) * dt;
    this.recoilYaw = clamp(this.recoilYaw + this.recoilYawVel * dt, -0.04, 0.04);

    this.magSlamImpulse *= Math.exp(-18 * dt);

    // Subtle idle hologram breathing micro-hover
    const hoverY = Math.sin(this._lastTime * 0.0014) * 0.003;
    this.weaponRecoilGroup.position.set(this.recoilX, hoverY + this.magSlamImpulse, 0);
    this.weaponRecoilGroup.rotation.set(0, this.recoilYaw, this.recoilPitch);

    // 2. Bolt Carrier Group, Charging Handle, Buffer Weight & Buffer Spring
    let chTravel = 0;
    if (this.rackActive) {
      this.rackTimer += dt;
      const p = clamp(this.rackTimer / this.rackDuration, 0, 1);
      if (p < 0.42) {
        chTravel = easeOutCubic(p / 0.42);
      } else if (p < 0.56) {
        chTravel = 1.0;
      } else {
        chTravel = 1.0 - easeOutCubic((p - 0.56) / 0.44);
      }
      this.bcgTravel = chTravel;
      if (p >= 1.0) {
        this.rackActive = false;
        this.twangAmp = Math.min(1.0, this.twangAmp + 0.65 * (0.4 + this.state.bufferTwang));
      }
    } else if (this.bcgCycling) {
      this.bcgCycleTimer += dt;
      const u = clamp(this.bcgCycleTimer / this.bcgCycleDuration, 0, 1);
      if (u < 0.34) {
        this.bcgTravel = easeOutCubic(u / 0.34);
      } else if (this.state.boltLockedOpen) {
        this.bcgTravel = 1.0;
        this.bcgCycling = false;
      } else {
        this.bcgTravel = 1.0 - easeOutCubic((u - 0.34) / 0.66);
      }
      if (u >= 1.0) {
        this.bcgCycling = false;
        this.bcgTravel = this.state.boltLockedOpen ? 1.0 : 0.0;
      }
    } else {
      const targetBcg = this.state.boltLockedOpen ? 1.0 : 0.0;
      this.bcgTravel = lerp(this.bcgTravel, targetBcg, clamp(dt * 28, 0, 1));
    }

    // Damped high-frequency axial spring twang oscillation
    this.twangAmp *= Math.exp(-5.5 * dt);
    this.twangPhase += dt * 118; // fast crisp mechanical shimmer
    const twangOsc = Math.sin(this.twangPhase) * this.twangAmp * 0.045;

    const bcg = this._getNode("BoltCarrierGroup");
    const bcgRest = this.rest.get("BoltCarrierGroup");
    if (bcg && bcgRest) {
      bcg.position.x = bcgRest.position.x - this.bcgTravel * BCG_TRAVEL_M;
    }

    const bufWeight = this._getNode("BufferWeight");
    const bufWeightRest = this.rest.get("BufferWeight");
    if (bufWeight && bufWeightRest) {
      bufWeight.position.x = bufWeightRest.position.x - this.bcgTravel * BCG_TRAVEL_M;
    }

    const bufSpring = this._getNode("BufferSpring");
    const bufSpringRest = this.rest.get("BufferSpring");
    if (bufSpring && bufSpringRest) {
      const compressScale = clamp(1.0 - 0.45 * this.bcgTravel + twangOsc, 0.48, 1.08);
      bufSpring.scale.x = bufSpringRest.scale.x * compressScale;
    }

    const ch = this._getNode("ChargingHandle");
    const chRest = this.rest.get("ChargingHandle");
    if (ch && chRest) {
      ch.position.x = chRest.position.x - chTravel * BCG_TRAVEL_M;
    }

    // Pulse internal amber glow slightly brighter when BCG moves
    const bcgGlow = 0.88 + this.bcgTravel * 0.65 + this.twangAmp * 0.35;
    for (let i = 0; i < this.bcgMaterials.length; i++) {
      this.bcgMaterials[i].emissiveIntensity = bcgGlow;
    }
    this.internalLight.intensity = 0.8 + this.bcgTravel * 0.75;

    // 3. Ejection Port Cover (+105° around X)
    const targetDust = this.state.dustCoverOpen ? (105 * Math.PI) / 180 : 0.0;
    this.dustCoverAngle = lerp(this.dustCoverAngle, targetDust, clamp(dt * 24, 0, 1));
    const dust = this._getNode("EjectionPortCover");
    const dustRest = this.rest.get("EjectionPortCover");
    if (dust && dustRest) {
      dust.rotation.x = dustRest.rotation.x + this.dustCoverAngle;
    }

    // 4. Trigger pivot (-0.28 rad around Z; stiff micro-twitch when blocked on SAFE)
    this.triggerPulse = Math.max(0, this.triggerPulse - dt * 10);
    let targetTrig = 0;
    if (this.triggerBlockedTimer > 0) {
      this.triggerBlockedTimer = Math.max(0, this.triggerBlockedTimer - dt);
      targetTrig = -0.045 * Math.sin(this.triggerBlockedTimer * 90);
    } else if (this.state.fireMode !== "safe" && (this.state.triggerHeld || this.triggerPulse > 0)) {
      targetTrig = -0.28;
    }
    this.triggerAngle = lerp(this.triggerAngle, targetTrig, clamp(dt * 35, 0, 1));
    const trig = this._getNode("Trigger");
    const trigRest = this.rest.get("Trigger");
    if (trig && trigRest) {
      trig.rotation.z = trigRest.rotation.z + this.triggerAngle;
    }

    // 5. Fire Selector angular detent snap
    const targetSel = SELECTOR_ANGLES[this.state.fireMode] ?? SELECTOR_ANGLES.semi;
    this.selectorAngle = lerp(this.selectorAngle, targetSel, clamp(dt * 22, 0, 1));
    const sel = this._getNode("FireSelector");
    const selRest = this.rest.get("FireSelector");
    if (sel && selRest) {
      sel.rotation.z = selRest.rotation.z + this.selectorAngle;
    }

    // 6. Bolt Catch paddle tilt + alert emissive when locked open
    const targetCatch = this.state.boltLockedOpen ? 0.28 : 0.0;
    this.boltCatchAngle = lerp(this.boltCatchAngle, targetCatch, clamp(dt * 24, 0, 1));
    const boltCatch = this._getNode("BoltCatch");
    const boltCatchRest = this.rest.get("BoltCatch");
    if (boltCatch && boltCatchRest) {
      boltCatch.rotation.x = boltCatchRest.rotation.x - this.boltCatchAngle;
    }
    for (let i = 0; i < this.boltCatchMaterials.length; i++) {
      const m = this.boltCatchMaterials[i];
      if (this.state.boltLockedOpen) {
        m.emissive.setHex(0xef4444);
        m.emissiveIntensity = 1.15;
      } else {
        m.emissive.setHex(0x08201e);
        m.emissiveIntensity = 0.38;
      }
    }

    // 7. STANAG Magazine drop (-0.24 m along -Y) & seat
    this.magDrop = lerp(this.magDrop, this.magDropTarget, clamp(dt * 12, 0, 1));
    const mag = this._getNode("Magazine_STANAG");
    const magRest = this.rest.get("Magazine_STANAG");
    if (mag && magRest) {
      mag.position.y = magRest.position.y - this.magDrop * MAG_DROP_M;
      mag.rotation.z = magRest.rotation.z + this.magDrop * 0.14;
      mag.visible = this.magDrop < 0.96;
    }
  }

  _updateMuzzleVfx(dt) {
    // Suppressor baffle thermal heat decay
    this.baffleHeat = Math.max(0, this.baffleHeat * Math.exp(-0.55 * dt));
    for (let i = 0; i < this.baffleMaterials.length; i++) {
      const m = this.baffleMaterials[i];
      m.emissiveIntensity = 0.68 + this.baffleHeat * 1.9;
    }

    // Active flash pulse
    if (this.vfx.timer > 0) {
      this.vfx.timer += dt;
      const p = clamp(this.vfx.timer / this.vfx.duration, 0, 1);
      const env = Math.pow(1 - p, 1.8);

      const mode = this.vfx.mode;
      this.vfxA2Group.visible = mode === "a2";
      this.vfxBrakeGroup.visible = mode === "brake";
      this.vfxSuppGroup.visible = mode === "suppressor";

      if (mode === "a2") {
        this.vfxA2Mat.opacity = env * 0.95;
        this.vfxCoreMat.opacity = env * 1.0;
        const sc = 0.75 + p * 0.85;
        this.vfxA2Group.scale.set(sc, sc * 0.9, sc * 0.9);
        this.muzzleLight.color.setHex(0xffc355);
        this.muzzleLight.intensity = env * 8.5;
      } else if (mode === "brake") {
        this.vfxBrakeMat.opacity = env * 0.96;
        this.vfxCoreMat.opacity = env * 1.0;
        this.vfxBrakeRingMat.opacity = env * 0.78;
        const jetScale = 0.7 + p * 0.85;
        this.vfxBrakeGroup.scale.set(1.0, jetScale, jetScale);
        const rScale = 0.7 + p * 3.4;
        this.vfxBrakeRingR.scale.set(rScale, rScale, 1);
        this.vfxBrakeRingL.scale.set(rScale, rScale, 1);
        this.vfxBrakeRingR.position.z = 0.04 + p * 0.14;
        this.vfxBrakeRingL.position.z = -0.04 - p * 0.14;
        this.muzzleLight.color.setHex(0xffa438);
        this.muzzleLight.intensity = env * 9.5;
      } else {
        // Suppressor: subdued gas puff, OR dramatically hotter amber FRP flash!
        this.vfxFrpFlash.visible = this.vfx.isFrp;
        this.vfxFrpMat.opacity = this.vfx.isFrp ? env * 0.95 : 0;
        this.vfxFrpFlash.scale.setScalar(0.85 + p * 0.9);
        this.muzzleLight.color.setHex(this.vfx.isFrp ? 0xff9b26 : 0x5ef7b5);
        this.muzzleLight.intensity = this.vfx.isFrp ? env * 6.8 : env * 1.3;
      }

      if (p >= 1) {
        this.vfx.timer = 0;
        this.vfxA2Group.visible = false;
        this.vfxBrakeGroup.visible = false;
        this.vfxFrpFlash.visible = false;
        this.muzzleLight.intensity = 0;
      }
    }

    // Expanding radial holographic shock ring
    if (this.vfx.ringTimer > 0) {
      this.vfx.ringTimer += dt;
      const rp = clamp(this.vfx.ringTimer / this.vfx.ringDuration, 0, 1);
      const suppressedCalm = this.vfx.mode === "suppressor" && !this.vfx.isFrp;
      this.vfxShockRing.visible = true;
      const ringScale = 0.6 + easeOutCubic(rp) * (suppressedCalm ? 2.4 : 4.8);
      this.vfxShockRing.scale.setScalar(ringScale);
      this.vfxShockRing.position.x = 0.02 + rp * (suppressedCalm ? 0.07 : 0.14);
      this.vfxShockRingMat.color.setHex(
        suppressedCalm ? 0x38f29c : this.vfx.isFrp ? 0xff8c1a : 0xfbbf24
      );
      this.vfxShockRingMat.opacity = (1 - rp) * (suppressedCalm ? 0.35 : 0.72);
      if (rp >= 1) {
        this.vfx.ringTimer = 0;
        this.vfxShockRing.visible = false;
      }
    }

    // Suppressor lingering gas-bleed cone
    if (this.vfx.smokeTimer > 0) {
      this.vfx.smokeTimer += dt;
      const sp = clamp(this.vfx.smokeTimer / this.vfx.smokeDuration, 0, 1);
      if (this.vfx.mode === "suppressor") {
        this.vfxSuppGroup.visible = true;
        this.vfxSuppGas.visible = true;
        const sc = 0.6 + easeOutCubic(sp) * 1.9;
        this.vfxSuppGas.scale.set(sc * 1.1, sc * 0.7, sc * 0.7);
        this.vfxSuppGas.position.x = sp * 0.08;
        this.vfxSuppGasMat.color.setHex(this.vfx.isFrp ? 0xffb347 : 0x7de6c4);
        this.vfxSuppGasMat.opacity = (1 - sp) * (this.vfx.isFrp ? 0.42 : 0.28);
      }
      if (sp >= 1) {
        this.vfx.smokeTimer = 0;
        this.vfxSuppGas.visible = false;
        if (this.vfx.timer === 0) {
          this.vfxSuppGroup.visible = false;
        }
      }
    }
  }

  _updateBrassAndSparks(dt) {
    if (this.brassInstanced) {
      const restitution = SURFACE_RESTITUTION[this.state.floorSurface] ?? 0.5;
      let dirty = false;

      for (let i = 0; i < BRASS_POOL_SIZE; i++) {
        const b = this.brassPool[i];
        if (!b.active) continue;
        dirty = true;
        b.age += dt;
        if (b.age >= b.life) {
          b.active = false;
          this._dummy.scale.set(0, 0, 0);
          this._dummy.position.set(0, -10, 0);
          this._dummy.updateMatrix();
          this.brassInstanced.setMatrixAt(i, this._dummy.matrix);
          continue;
        }

        // Ballistic gravity & floor collision at y = FLOOR_Y
        b.vel.y -= 9.81 * dt;
        b.pos.addScaledVector(b.vel, dt);
        b.rot.x += b.angVel.x * dt;
        b.rot.y += b.angVel.y * dt;
        b.rot.z += b.angVel.z * dt;

        const floorContactY = FLOOR_Y + 0.0055;
        if (b.pos.y <= floorContactY) {
          b.pos.y = floorContactY;
          const impactSpeed = Math.abs(b.vel.y);
          if (impactSpeed > 0.22) {
            b.vel.y = impactSpeed * restitution;
            b.vel.x *= 0.72;
            b.vel.z *= 0.72;
            b.angVel.multiplyScalar(0.68);
            b.bounces++;
            this._spawnFloorSpark(b.pos.x, b.pos.z, clamp(impactSpeed * 0.45, 0.25, 1.1));
          } else {
            b.vel.y = 0;
            b.vel.x *= Math.exp(-9 * dt);
            b.vel.z *= Math.exp(-9 * dt);
            b.angVel.multiplyScalar(Math.exp(-10 * dt));
            // Settle casing flat on floor
            b.rot.z = lerp(b.rot.z, 0, clamp(dt * 12, 0, 1));
          }
        }

        const fade = b.age > b.life - 0.8 ? clamp((b.life - b.age) / 0.8, 0, 1) : 1.0;
        this._dummy.position.copy(b.pos);
        this._dummy.rotation.copy(b.rot);
        this._dummy.scale.setScalar(fade);
        this._dummy.updateMatrix();
        this.brassInstanced.setMatrixAt(i, this._dummy.matrix);
      }

      if (dirty) {
        this.brassInstanced.instanceMatrix.needsUpdate = true;
      }
    }

    // Update expanding floor bounce reticle sparks
    for (let i = 0; i < SPARK_POOL_SIZE; i++) {
      const s = this.sparkPool[i];
      if (!s.active) continue;
      s.age += dt;
      const p = clamp(s.age / s.duration, 0, 1);
      const sc = 0.5 + easeOutCubic(p) * s.scaleMax;
      s.mesh.scale.set(sc, sc, sc);
      s.mat.opacity = (1 - p) * 0.72;
      if (p >= 1) {
        s.active = false;
        s.mesh.visible = false;
      }
    }
  }

  /**
   * Procedural CAD hologram fallback M4A1 built ONLY if `model.glb` is absent.
   * Implements all frozen node names, pivots, and Y-up metric coordinates.
   */
  _buildProceduralFallbackM4A1() {
    const root = new THREE.Group();
    root.name = "M4A1_ProceduralFallback";

    const addBox = (name, w, h, d, x, y, z, parent = root) => {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d));
      mesh.name = name;
      mesh.position.set(x, y, z);
      parent.add(mesh);
      return mesh;
    };

    const addCyl = (name, rTop, rBot, len, x, y, z, rotZ = Math.PI / 2, parent = root) => {
      const geo = new THREE.CylinderGeometry(rTop, rBot, len, 16);
      geo.rotateZ(rotZ);
      const mesh = new THREE.Mesh(geo);
      mesh.name = name;
      mesh.position.set(x, y, z);
      parent.add(mesh);
      return mesh;
    };

    // Exterior opaque shell
    addBox("LowerReceiver", 0.19, 0.062, 0.036, -0.015, -0.016, 0);
    addBox("Handguard_RIS", 0.185, 0.052, 0.048, 0.178, 0.032, 0);
    addBox("Stock_SOPMOD", 0.21, 0.115, 0.044, -0.305, 0.004, 0);
    const grip = addBox("PistolGrip_A2", 0.038, 0.105, 0.03, -0.088, -0.088, 0);
    grip.rotation.z = -0.32;
    addBox("Optic_Holo", 0.085, 0.048, 0.038, 0.01, 0.088, 0);
    addBox("FrontSight_GasBlock", 0.032, 0.072, 0.022, 0.29, 0.054, 0);
    addCyl("GasTube", 0.0028, 0.0028, 0.21, 0.185, 0.048, 0);

    // Translucent cutaway shells
    addBox("UpperReceiver", 0.195, 0.054, 0.038, -0.012, 0.038, 0);
    addCyl("BufferTube", 0.0155, 0.0155, 0.195, -0.205, 0.032, 0);

    // Internal glowing amber mechanics
    addCyl("BoltCarrierGroup", 0.012, 0.012, 0.145, -0.015, 0.036, 0);
    addCyl("BufferWeight", 0.011, 0.011, 0.065, -0.145, 0.032, 0);

    // BufferSpring with rear-end origin at x = -0.295 so scale.x compresses cleanly
    const springGroup = new THREE.Group();
    springGroup.name = "BufferSpring";
    springGroup.position.set(-0.295, 0.032, 0);
    const springPts = [];
    const coils = 16;
    const steps = coils * 10;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const ang = t * coils * Math.PI * 2;
      springPts.push(new THREE.Vector3(t * 0.125, Math.cos(ang) * 0.01, Math.sin(ang) * 0.01));
    }
    const springCurve = new THREE.CatmullRomCurve3(springPts);
    const springMesh = new THREE.Mesh(new THREE.TubeGeometry(springCurve, 120, 0.0018, 6, false));
    springMesh.name = "BufferSpring_Coil";
    springGroup.add(springMesh);
    root.add(springGroup);

    addBox("ChargingHandle", 0.045, 0.012, 0.052, -0.105, 0.055, 0);

    // Hinged EjectionPortCover
    const dustGroup = new THREE.Group();
    dustGroup.name = "EjectionPortCover";
    dustGroup.position.set(0.012, 0.024, 0.02);
    const dustMesh = new THREE.Mesh(new THREE.BoxGeometry(0.068, 0.018, 0.003));
    dustMesh.position.set(0, 0.009, 0);
    dustGroup.add(dustMesh);
    root.add(dustGroup);

    // Pivoted Trigger
    const trigGroup = new THREE.Group();
    trigGroup.name = "Trigger";
    trigGroup.position.set(-0.048, -0.034, 0);
    const trigMesh = new THREE.Mesh(new THREE.BoxGeometry(0.008, 0.026, 0.007));
    trigMesh.position.set(0, -0.013, 0);
    trigGroup.add(trigMesh);
    root.add(trigGroup);

    // Selector on left (-Z)
    const selGroup = new THREE.Group();
    selGroup.name = "FireSelector";
    selGroup.position.set(-0.065, -0.016, -0.02);
    const selMesh = new THREE.Mesh(new THREE.BoxGeometry(0.024, 0.006, 0.005));
    selMesh.position.set(0.008, 0, 0);
    selGroup.add(selMesh);
    root.add(selGroup);

    // BoltCatch on left (-Z)
    addBox("BoltCatch", 0.014, 0.022, 0.006, 0.002, 0.006, -0.021);

    // Magazine & Chamber Round
    const mag = addBox("Magazine_STANAG", 0.064, 0.175, 0.024, 0.022, -0.115, 0);
    mag.rotation.z = 0.12;
    addCyl("ChamberRound_556", 0.0045, 0.0045, 0.048, 0.028, 0.034, 0.004);

    // Barrel + Dynamic MuzzleAnchor
    addCyl("Barrel_Assembly", 0.0095, 0.0105, 0.365, 0.255, 0.032, 0);

    const muzzleAnchor = new THREE.Group();
    muzzleAnchor.name = "MuzzleAnchor";
    muzzleAnchor.position.set(0.438, 0.032, 0);
    root.add(muzzleAnchor);

    addCyl("Muzzle_A2", 0.011, 0.011, 0.046, 0.023, 0, 0, Math.PI / 2, muzzleAnchor);
    addBox("Muzzle_Brake", 0.056, 0.022, 0.026, 0.028, 0, 0, muzzleAnchor);
    addCyl(
      "Muzzle_Suppressor_Shell",
      0.0195,
      0.0195,
      0.165,
      0.084,
      0,
      0,
      Math.PI / 2,
      muzzleAnchor
    );

    const bafflesGroup = new THREE.Group();
    bafflesGroup.name = "Muzzle_Suppressor_Baffles";
    for (let i = 0; i < 7; i++) {
      const baffle = new THREE.Mesh(new THREE.ConeGeometry(0.0155, 0.016, 14, 1, true));
      baffle.rotation.z = -Math.PI / 2;
      baffle.position.set(0.024 + i * 0.02, 0, 0);
      bafflesGroup.add(baffle);
    }
    muzzleAnchor.add(bafflesGroup);

    const muzzleTip = new THREE.Object3D();
    muzzleTip.name = "MuzzleTip";
    muzzleTip.position.set(0.052, 0, 0);
    muzzleAnchor.add(muzzleTip);

    // Anchors & Brass Prototype
    const portAnchor = new THREE.Object3D();
    portAnchor.name = "EjectionPortAnchor";
    portAnchor.position.set(0.014, 0.034, 0.025);
    root.add(portAnchor);

    const brassProto = addCyl("BrassCasing_556", 0.0046, 0.0046, 0.044, 0, 0, 0);
    brassProto.visible = false;

    return root;
  }

  dispose() {
    this._disposed = true;
    cancelAnimationFrame(this._rafId);
    this._resizeObserver.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
  }
}
