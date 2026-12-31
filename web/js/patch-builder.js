/**
 * Declarative `physfx` v2.0 firearm patch composer, environment/surface/perspective/ammo
 * catalog, and first-principles ballistic telemetry calculator.
 *
 * Pure ES module with zero DOM or Web API dependencies — safe to import in browser main
 * threads, `AudioWorkletGlobalScope`, and Node.js unit tests.
 */

/** 5 selectable acoustic spaces (switching changes structuralKey -> crossfaded recompile). */
export const ENVIRONMENTS = [
  {
    id: "indoor_range",
    key: "1",
    label: "Indoor Range",
    shortLabel: "Range",
    description: "22m baffled concrete shooting bay with crisp early slapback",
    spaceMode: "IndoorShoebox",
    roomDimensionsM: [8.5, 22.0, 3.4],
    terrainPreset: null,
    wallAbsorption: 0.34,
    baseRt60S: 0.85,
    earlyMix: 0.58,
    tailSendDb: 7.5,
    groundResistivity: 35000.0,
  },
  {
    id: "open_valley",
    key: "2",
    label: "Open Valley",
    shortLabel: "Valley",
    description: "Wide outdoor range with rolling horizon reflections",
    spaceMode: "OutdoorTerrain",
    roomDimensionsM: null,
    terrainPreset: "open_valley",
    wallAbsorption: 0.32,
    baseRt60S: 1.45,
    earlyMix: 0.45,
    tailSendDb: 6.5,
    groundResistivity: 200.0,
  },
  {
    id: "urban_canyon",
    key: "3",
    label: "Urban Canyon",
    shortLabel: "Canyon",
    description: "Hard concrete street facades with bright multi-wall flutter",
    spaceMode: "OutdoorTerrain",
    roomDimensionsM: null,
    terrainPreset: "urban_canyon",
    wallAbsorption: 0.18,
    baseRt60S: 1.75,
    earlyMix: 0.62,
    tailSendDb: 8.5,
    groundResistivity: 45000.0,
  },
  {
    id: "forest",
    key: "4",
    label: "Forest",
    shortLabel: "Forest",
    description: "Dense timber canopy with rapid high-frequency absorption",
    spaceMode: "OutdoorTerrain",
    roomDimensionsM: null,
    terrainPreset: "forest",
    wallAbsorption: 0.56,
    baseRt60S: 0.95,
    earlyMix: 0.52,
    tailSendDb: 6.0,
    groundResistivity: 90.0,
  },
  {
    id: "concrete_tunnel",
    key: "5",
    label: "Concrete Tunnel",
    shortLabel: "Tunnel",
    description: "68m poured-concrete gallery with cavernous reverberant bloom",
    spaceMode: "IndoorShoebox",
    roomDimensionsM: [5.2, 68.0, 4.6],
    terrainPreset: null,
    wallAbsorption: 0.12,
    baseRt60S: 2.35,
    earlyMix: 0.5,
    tailSendDb: 9.0,
    groundResistivity: 60000.0,
  },
];

/** 3 listener perspectives (all live-modulatable via macros without graph recompile). */
export const PERSPECTIVES = [
  {
    id: "shooter_pov",
    label: "Shooter POV",
    shortLabel: "Shooter",
    defaultDistanceM: 0.75,
    azimuthDeg: 170.0,
    missDistanceM: 3.0,
    mechDistanceM: 0.28,
    shellsDistanceM: 1.55,
    panAzimuthDeg: 0.0,
    micSensitivitySplDb: 156.0,
    enableCrack: false,
  },
  {
    id: "bystander",
    label: "Bystander / Side",
    shortLabel: "Side",
    defaultDistanceM: 6.0,
    azimuthDeg: 90.0,
    missDistanceM: 4.0,
    mechDistanceM: 5.5,
    shellsDistanceM: 5.8,
    panAzimuthDeg: -10.0,
    micSensitivitySplDb: 146.0,
    enableCrack: false,
  },
  {
    id: "downrange_flyby",
    label: "Downrange Flyby",
    shortLabel: "Flyby",
    defaultDistanceM: 65.0,
    azimuthDeg: 8.0,
    missDistanceM: 3.0,
    mechDistanceM: 65.0,
    shellsDistanceM: 65.0,
    panAzimuthDeg: 6.0,
    micSensitivitySplDb: 140.0,
    enableCrack: true,
  },
];

/** 4 floor surfaces for brass casing bounce physics & modal body (structuralKey). */
export const FLOOR_SURFACES = [
  {
    id: "concrete",
    label: "Concrete",
    restitution: 0.56,
    hardness: 0.9,
    material: "concrete",
    floorSizeScale: 0.85,
    floorDampingScale: 3.2,
    floorResidualMix: 0.65,
    brassBounceGain: 1.0,
  },
  {
    id: "wood",
    label: "Wood",
    restitution: 0.44,
    hardness: 0.62,
    material: "wood",
    floorSizeScale: 1.15,
    floorDampingScale: 2.8,
    floorResidualMix: 0.55,
    brassBounceGain: 0.82,
  },
  {
    id: "steel",
    label: "Steel",
    restitution: 0.66,
    hardness: 0.96,
    material: "steel",
    floorSizeScale: 0.65,
    floorDampingScale: 9.5,
    floorResidualMix: 0.72,
    brassBounceGain: 1.12,
  },
  {
    id: "dirt",
    label: "Dirt",
    restitution: 0.22,
    hardness: 0.22,
    material: "concrete",
    floorSizeScale: 1.65,
    floorDampingScale: 14.0,
    floorResidualMix: 0.78,
    brassBounceGain: 0.34,
  },
];

/** 3 ammunition load presets driving Mach number and uncorking muzzle pressure. */
export const AMMO_PRESETS = [
  {
    id: "m855",
    label: "M855 62gr NATO",
    mach: 2.74,
    pressureScale: 1.0,
  },
  {
    id: "hot_p",
    label: "+P 55gr Hot",
    mach: 2.97,
    pressureScale: 1.18,
  },
  {
    id: "subsonic",
    label: "Subsonic 77gr",
    mach: 0.89,
    pressureScale: 0.44,
  },
];

/** 3 live-modulatable muzzle devices mapped to `FirearmBlast.params.muzzle_device`. */
export const MUZZLE_DEVICES = [
  { id: "a2", code: 0, label: "A2 Flash Hider" },
  { id: "brake", code: 1, label: "Muzzle Brake" },
  { id: "suppressor", code: 2, label: "Suppressor" },
];

const CANONICAL_MUZZLE_IDS = ["a2", "brake", "suppressor"];

const DEFAULT_FIRE_MODE_LABELS = {
  safe: "SAFE",
  semi: "SEMI",
  burst: "BURST",
  auto: "AUTO",
  pump: "PUMP",
  low: "2000",
  high: "4000",
};

export function clampNumber(value, min, max, fallback) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  if (n < min) return min;
  if (n > max) return max;
  return n;
}

export function getEnvironmentById(id) {
  return ENVIRONMENTS.find((e) => e.id === id) || ENVIRONMENTS[0];
}

export function getPerspectiveById(id) {
  return PERSPECTIVES.find((p) => p.id === id) || PERSPECTIVES[0];
}

export function getFloorSurfaceById(id) {
  return FLOOR_SURFACES.find((s) => s.id === id) || FLOOR_SURFACES[0];
}

export function getFireModes(profile = null) {
  if (Array.isArray(profile?.fireModes) && profile.fireModes.length > 0) {
    return profile.fireModes.map((m) => String(m));
  }
  return ["safe", "semi", "burst", "auto"];
}

export function getFireModeLabel(mode, profile = null) {
  const key = String(mode || "");
  if (profile?.fireModeLabels && typeof profile.fireModeLabels[key] === "string") {
    return profile.fireModeLabels[key];
  }
  return DEFAULT_FIRE_MODE_LABELS[key] || key.toUpperCase();
}

export function getAmmoPresets(profile = null) {
  if (Array.isArray(profile?.ammoPresets) && profile.ammoPresets.length > 0) {
    return profile.ammoPresets.map((a, idx) => ({
      id: String(a.id || `ammo_${idx}`),
      label: String(a.label || a.shortLabel || a.id || `Load ${idx + 1}`),
      shortLabel: String(a.shortLabel || a.label || a.id || `Load ${idx + 1}`),
      mach: clampNumber(a.mach, 0.3, 5.0, 2.0),
      pressureScale: clampNumber(a.pressureScale, 0.15, 2.5, 1.0),
    }));
  }
  return AMMO_PRESETS;
}

export function getAmmoPresetById(id, profile = null) {
  const list = getAmmoPresets(profile);
  return list.find((a) => a.id === id) || list[0];
}

export function getMuzzleDevices(profile = null) {
  const raw = profile?.muzzleDevices;
  if (Array.isArray(raw) && raw.length > 0) {
    return raw.map((d, idx) => {
      const code = Number.isFinite(Number(d?.code))
        ? clampNumber(Math.round(Number(d.code)), 0, 2, Math.min(idx, 2))
        : Math.min(idx, 2);
      const rawId = typeof d?.id === "string" ? d.id : CANONICAL_MUZZLE_IDS[code];
      const canonicalId = CANONICAL_MUZZLE_IDS.includes(rawId)
        ? rawId
        : CANONICAL_MUZZLE_IDS[code];
      const fallback = MUZZLE_DEVICES[code] || MUZZLE_DEVICES[0];
      const label = String(d?.label || d?.shortLabel || fallback.label);
      const shortLabel = String(d?.shortLabel || d?.label || fallback.label);
      return { id: canonicalId, rawId, code, label, shortLabel };
    });
  }
  if (raw && typeof raw === "object") {
    return MUZZLE_DEVICES.map((base) => {
      const override = raw[base.id];
      if (typeof override === "string") {
        return { ...base, rawId: base.id, label: override, shortLabel: override };
      }
      if (override && typeof override === "object") {
        const label = String(override.label || override.shortLabel || base.label);
        const shortLabel = String(override.shortLabel || override.label || label);
        return { ...base, rawId: base.id, label, shortLabel };
      }
      return { ...base, rawId: base.id, shortLabel: base.label };
    });
  }
  return MUZZLE_DEVICES.map((d) => ({ ...d, rawId: d.id, shortLabel: d.label }));
}

export function getMuzzleDeviceById(id, profile = null) {
  const list = getMuzzleDevices(profile);
  return (
    list.find((d) => d.id === id || d.rawId === id || String(d.code) === String(id)) ||
    list[0]
  );
}

export function getBarrelBounds(profile = null) {
  const b = profile?.barrelLengthInBounds || profile?.barrelRangeIn;
  if (Array.isArray(b) && b.length >= 2) {
    const lo = clampNumber(b[0], 2.0, 48.0, 10.3);
    const hi = clampNumber(b[1], lo, 48.0, 20.0);
    return [lo, hi];
  }
  const def = Number(profile?.defaultBarrelLengthIn);
  if (Number.isFinite(def) && (def < 10.3 || def > 20.0)) {
    return [Math.min(2.0, def), Math.max(40.0, def)];
  }
  return [10.3, 20.0];
}

export function getRpmBounds(profile = null) {
  const b = profile?.rpmBounds || profile?.rpmRange;
  if (Array.isArray(b) && b.length >= 2) {
    const lo = clampNumber(b[0], 20, 6000, 600);
    const hi = clampNumber(b[1], lo, 6000, 1050);
    return [lo, hi];
  }
  const def = Number(profile?.defaultRpm);
  if (Number.isFinite(def) && (def < 600 || def > 1050)) {
    return [Math.min(30, def), Math.max(4500, def)];
  }
  return [600, 1050];
}

/**
 * Constructs the canonical factory-spec tune state from a firearm `profile.json`.
 * Safe to call with `null`/`undefined` (falls back to M4A1 factory defaults).
 */
export function DEFAULT_TUNE_STATE(profile = null) {
  const p = profile && typeof profile === "object" ? profile : {};
  const d = p.defaults && typeof p.defaults === "object" ? p.defaults : {};
  const fireModes = getFireModes(p);
  const ammoPresets = getAmmoPresets(p);
  const [barrelMin, barrelMax] = getBarrelBounds(p);
  const [rpmMin, rpmMax] = getRpmBounds(p);

  const defaultAmmoId = d.ammoPreset || ammoPresets[0].id;
  const ammoMeta = getAmmoPresetById(defaultAmmoId, p);
  const defaultMuzzleId = getMuzzleDeviceById(d.muzzleDevice || "a2", p).id;
  const defaultFireMode =
    p.defaultFireMode && fireModes.includes(p.defaultFireMode)
      ? p.defaultFireMode
      : fireModes.find((m) => m !== "safe") || fireModes[0] || "semi";

  const defaultBarrelFallback = clampNumber(p.defaultBarrelLengthIn, barrelMin, barrelMax, 14.5);
  const defaultRpmFallback = clampNumber(p.defaultRpm, rpmMin, rpmMax, 800);
  const defaultTwangFallback = p.hasBufferTwang === false ? 0.0 : 0.65;

  return {
    weaponId: p.id || "m4a1",
    fireMode: defaultFireMode,
    environment: d.environment || "indoor_range",
    perspective: d.perspective || "shooter_pov",
    muzzleDevice: defaultMuzzleId,
    suppressorDamping: clampNumber(d.suppressorDamping, 0.0, 1.0, 0.78),
    frpIntensity: clampNumber(d.frpIntensity, 0.0, 1.0, 0.75),
    ammoPreset: ammoMeta.id,
    machNumber: clampNumber(d.machNumber ?? ammoMeta.mach, 0.3, 5.0, ammoMeta.mach),
    barrelLengthIn: clampNumber(
      d.barrelLengthIn ?? p.defaultBarrelLengthIn,
      barrelMin,
      barrelMax,
      defaultBarrelFallback
    ),
    rpm: clampNumber(d.rpm ?? p.defaultRpm, rpmMin, rpmMax, defaultRpmFallback),
    boltWeight: clampNumber(d.boltWeight, 0.0, 1.0, 0.5),
    boltDamping: clampNumber(d.boltDamping, 0.0, 1.0, 0.45),
    bufferTwang: clampNumber(d.bufferTwang, 0.0, 1.0, defaultTwangFallback),
    floorSurface: d.floorSurface || "concrete",
    distanceM: clampNumber(d.distanceM, 0.35, 500.0, 0.75),
    rt60Scale: clampNumber(d.rt60Scale, 0.2, 3.0, 1.0),
    micOverload: clampNumber(d.micOverload, 0.0, 1.0, 0.45),
    cinematicPunch: clampNumber(d.cinematicPunch, 0.0, 1.0, 0.6),
    motorRpm: clampNumber(d.motorRpm, 0.0, 1.0, 0.0),
    stems: {
      blast: true,
      mech: true,
      crack: true,
      shells: true,
      tail: true,
    },
  };
}

/**
 * Computes all live-modulatable `physfx` macro values from `profile` + `tuneState`.
 * Shared by both `buildFirearmPatch()` (compile-time defaults) and `worklet-processor.js`
 * (zero-recompile live RTPC updates).
 */
export function computeLiveMacroValues(profile, tuneState) {
  const baseState = DEFAULT_TUNE_STATE(profile);
  const st = tuneState && typeof tuneState === "object" ? { ...baseState, ...tuneState } : baseState;
  const persp = getPerspectiveById(st.perspective);
  const surface = getFloorSurfaceById(st.floorSurface);
  const ammo = getAmmoPresetById(st.ammoPreset, profile);
  const device = getMuzzleDeviceById(st.muzzleDevice, profile);
  const [barrelMin, barrelMax] = getBarrelBounds(profile);
  const refBarrelIn = clampNumber(profile?.defaultBarrelLengthIn, 2.0, 48.0, 14.5);

  const barrelIn = clampNumber(st.barrelLengthIn, barrelMin, barrelMax, refBarrelIn);
  const barrelLengthM = clampNumber(barrelIn * 0.0254, 0.08, 1.5, 0.3683);

  const mach = clampNumber(st.machNumber, 0.3, 5.0, ammo.mach);
  const basePressureMpa = clampNumber(profile?.baseMuzzlePressureMpa, 10.0, 180.0, 68.0);
  // Honor ammo preset pressure scale when Mach matches preset; scale smoothly with Mach & barrel length.
  const machRatioScale = Math.pow(clampNumber(mach / Math.max(0.3, ammo.mach), 0.25, 2.5, 1.0), 0.72);
  const barrelPressureScale = Math.pow(clampNumber(refBarrelIn / Math.max(2.0, barrelIn), 0.45, 2.2, 1.0), 0.32);
  const pressureScale = ammo.pressureScale * machRatioScale * barrelPressureScale;
  const muzzlePressureMpa = clampNumber(basePressureMpa * pressureScale, 10.0, 180.0, 68.0);

  const listenerDistM = clampNumber(st.distanceM, 0.35, 500.0, persp.defaultDistanceM);
  let mechDistM;
  let shellsDistM;
  if (persp.id === "shooter_pov") {
    // Keep receiver/bolt tight near shooter's cheek unless listener explicitly walks far back.
    mechDistM = listenerDistM <= 1.25
      ? clampNumber(persp.mechDistanceM + Math.max(0.0, listenerDistM - 0.75) * 0.5, 0.2, 500.0, 0.28)
      : clampNumber(listenerDistM * 0.85, 0.2, 500.0, 0.75);
    shellsDistM = clampNumber(Math.max(1.35, listenerDistM + 0.8), 0.5, 500.0, 1.55);
  } else {
    mechDistM = clampNumber(Math.max(0.28, listenerDistM * 0.92), 0.2, 500.0, persp.mechDistanceM);
    shellsDistM = clampNumber(Math.max(1.35, listenerDistM * 0.96), 0.5, 500.0, persp.shellsDistanceM);
  }

  return {
    barrel_length_m: barrelLengthM,
    muzzle_pressure_mpa: muzzlePressureMpa,
    muzzle_device: device.code,
    blast_azimuth_deg: clampNumber(persp.azimuthDeg, -180.0, 180.0, 170.0),
    suppressor_damping: clampNumber(st.suppressorDamping, 0.0, 1.0, 0.78),
    frp_intensity: clampNumber(st.frpIntensity, 0.0, 1.0, 0.75),
    mach_number: mach,
    miss_distance_m: clampNumber(persp.missDistanceM, 0.5, 100.0, 3.0),
    listener_distance_m: listenerDistM,
    mech_distance_m: mechDistM,
    shells_distance_m: shellsDistM,
    bolt_weight: clampNumber(st.boltWeight, 0.0, 1.0, 0.5),
    bolt_damping: clampNumber(st.boltDamping, 0.0, 1.0, 0.45),
    buffer_twang: clampNumber(st.bufferTwang, 0.0, 1.0, profile?.hasBufferTwang === false ? 0.0 : 0.65),
    surface_hardness: clampNumber(surface.hardness, 0.1, 1.0, 0.9),
    pan_azimuth_deg: clampNumber(persp.panAzimuthDeg, -90.0, 90.0, 0.0),
    rt60_scale: clampNumber(st.rt60Scale, 0.2, 3.0, 1.0),
    mic_sensitivity_spl_db: clampNumber(persp.micSensitivitySplDb, 100.0, 175.0, 156.0),
    mic_overload: clampNumber(st.micOverload, 0.0, 1.0, 0.45),
    cinematic_punch: clampNumber(st.cinematicPunch, 0.0, 1.0, 0.6),
    motor_rpm: clampNumber(st.motorRpm, 0.0, 1.0, 0.0),
  };
}

/**
 * Composes a strictly valid `physfx` v2.0 patch from `profile`, `patchTemplate`, and `tuneState`.
 *
 * `structuralKey` depends ONLY on `environment` and `floorSurface` (plus `weaponId`) so every
 * other parameter updates live via RTPC macros with zero WASM graph recompilation.
 */
export function buildFirearmPatch(profile, patchTemplate, tuneState) {
  const baseState = DEFAULT_TUNE_STATE(profile);
  const st = tuneState && typeof tuneState === "object" ? { ...baseState, ...tuneState } : baseState;
  const env = getEnvironmentById(st.environment);
  const surface = getFloorSurfaceById(st.floorSurface);
  const weaponId = profile?.id || st.weaponId || "m4a1";

  const structuralKey = `${weaponId}:${env.id}:${surface.id}`;

  // Deep clone template cleanly without relying on structuredClone (works in all JS runtimes).
  const patchObj = JSON.parse(JSON.stringify(patchTemplate));

  // Real-time interactive graphs must never fire static offline events on compile/crossfade.
  patchObj.events = [];

  if (patchObj.meta && typeof patchObj.meta === "object") {
    patchObj.meta.name = `${weaponId}_${env.id}_${surface.id}`;
  }

  // Sync caliber / baffle / projectile structural config from profile cleanly (`deny_unknown_fields`).
  if (patchObj.nodes?.blast) {
    const cfg = { ...(patchObj.nodes.blast.config || {}) };
    if (Number.isFinite(Number(profile?.caliberMm))) {
      cfg.caliber_mm = clampNumber(profile.caliberMm, 2.0, 50.0, cfg.caliber_mm ?? 5.56);
    }
    if (Number.isFinite(Number(profile?.baffleCount))) {
      cfg.baffle_count = Math.round(clampNumber(profile.baffleCount, 1, 12, cfg.baffle_count ?? 7));
    }
    patchObj.nodes.blast.config = cfg;
  }

  for (const nwId of ["nwave", "supersonic_refl"]) {
    if (patchObj.nodes?.[nwId]) {
      const cfg = { ...(patchObj.nodes[nwId].config || {}) };
      if (Number.isFinite(Number(profile?.caliberMm))) {
        cfg.caliber_mm = clampNumber(profile.caliberMm, 1.0, 500.0, cfg.caliber_mm ?? 5.56);
      }
      if (Number.isFinite(Number(profile?.projectileLengthMm))) {
        cfg.projectile_length_mm = clampNumber(
          profile.projectileLengthMm,
          2.0,
          3000.0,
          cfg.projectile_length_mm ?? 23.0
        );
      }
      patchObj.nodes[nwId].config = cfg;
    }
  }

  // Configure AcousticSpace (`env_space`) strictly per environment (`deny_unknown_fields`).
  if (patchObj.nodes?.env_space) {
    if (env.spaceMode === "IndoorShoebox") {
      patchObj.nodes.env_space.config = {
        space_mode: "IndoorShoebox",
        room_dimensions_m: env.roomDimensionsM.slice(),
      };
    } else {
      patchObj.nodes.env_space.config = {
        space_mode: "OutdoorTerrain",
        terrain_preset: env.terrainPreset,
      };
    }
    patchObj.nodes.env_space.params = {
      wall_absorption: env.wallAbsorption,
      rt60_s: `clamp(${env.baseRt60S} * macros.rt60_scale, 0.05, 18.0)`,
      early_mix: env.earlyMix,
      wet_mix: 1.0,
    };
  }

  // Update ground acoustic impedance per environment on AtmosphericPropagation buses.
  // Disable mono specular ground-bounce comb tap on blast_air & mech_air (source & listener
  // height = 0 preserves exact r1 = d, 1/r spreading, propagation delay, and ISO 9613-1 air
  // absorption while avoiding the ~456 Hz pipe-ring comb artifact at Side/Bystander distances
  // and indoor floor double-counting with AcousticSpace).
  for (const airNodeId of ["blast_air", "mech_air", "shells_air"]) {
    if (patchObj.nodes?.[airNodeId]?.params) {
      patchObj.nodes[airNodeId].params.ground_flow_resistivity = env.groundResistivity;
      if (airNodeId === "blast_air" || airNodeId === "mech_air") {
        patchObj.nodes[airNodeId].params.source_height_m = 0;
        patchObj.nodes[airNodeId].params.listener_height_m = 0;
      }
    }
  }

  // Tune blast -> environment reverb send level per acoustic space.
  if (Array.isArray(patchObj.connections)) {
    for (const conn of patchObj.connections) {
      if (conn.from === "blast_air.out" && conn.to === "env_space.in") {
        conn.gain_db = env.tailSendDb;
      }
    }
  }

  // Configure floor ModalBank (`floor_body`) strictly per surface (`deny_unknown_fields`).
  if (patchObj.nodes?.floor_body) {
    patchObj.nodes.floor_body.config = {
      material: surface.material,
      mode_count: patchObj.nodes.floor_body.config?.mode_count ?? 20,
    };
    patchObj.nodes.floor_body.params = {
      ...(patchObj.nodes.floor_body.params || {}),
      size_scale: surface.floorSizeScale,
      damping_scale: surface.floorDampingScale,
      residual_mix: surface.floorResidualMix,
    };
  }

  // Sync compile-time macro defaults with the active live tune state so the graph boots ready.
  const liveMacros = computeLiveMacroValues(profile, st);
  if (patchObj.macros && typeof patchObj.macros === "object") {
    for (const [name, value] of Object.entries(liveMacros)) {
      const spec = patchObj.macros[name];
      if (spec && typeof spec === "object") {
        spec.default = clampNumber(value, spec.min, spec.max, spec.default);
      }
    }
  }

  const patchJson = JSON.stringify(patchObj);
  return { patchObj, patchJson, structuralKey };
}

/**
 * Computes exact physical ballistic arrival geometry & peak SPL telemetry matching
 * `physfx_core::math::speed_of_sound_mps(20.0)` and `BallisticNWave::compute_arrival_time_s`.
 */
export function computeBallisticTelemetry(tuneState, profile = null) {
  const st = tuneState && typeof tuneState === "object" ? tuneState : DEFAULT_TUNE_STATE(profile);
  const persp = getPerspectiveById(st.perspective);
  const ammo = getAmmoPresetById(st.ammoPreset, profile);
  const device = getMuzzleDeviceById(st.muzzleDevice, profile);
  const [barrelMin, barrelMax] = getBarrelBounds(profile);
  const refBarrelIn = clampNumber(profile?.defaultBarrelLengthIn, 2.0, 48.0, 14.5);
  const caliberMm = clampNumber(profile?.caliberMm, 2.0, 50.0, 5.56);
  const basePressureMpa = clampNumber(profile?.baseMuzzlePressureMpa, 10.0, 180.0, 68.0);

  const tempC = 20.0;
  const speedOfSoundMps = 331.3 * Math.sqrt(1.0 + tempC / 273.15);
  const mach = clampNumber(st.machNumber, 0.3, 10.0, ammo.mach);
  const isSupersonic = mach > 1.0;

  const effectiveDistanceM = clampNumber(st.distanceM, 0.35, 500.0, persp.defaultDistanceM);
  const missM = persp.missDistanceM;
  const blastArrivalMs = (effectiveDistanceM / speedOfSoundMps) * 1000.0;

  let crackArrivalMs = null;
  let deltaMs = null;
  if (persp.id === "downrange_flyby" && isSupersonic) {
    const beta = Math.sqrt(mach * mach - 1.0);
    const emissionX = effectiveDistanceM - missM / beta;
    if (emissionX >= 0.0) {
      crackArrivalMs = ((effectiveDistanceM + missM * beta) / (mach * speedOfSoundMps)) * 1000.0;
      deltaMs = blastArrivalMs - crackArrivalMs;
    }
  }

  // First-principles peak SPL estimate at listener position (dB SPL re 20 uPa).
  const barrelIn = clampNumber(st.barrelLengthIn, barrelMin, barrelMax, refBarrelIn);
  const machRatioScale = Math.pow(clampNumber(mach / Math.max(0.3, ammo.mach), 0.25, 2.5, 1.0), 0.72);
  const pressureScale = Math.max(0.2, ammo.pressureScale * machRatioScale);

  // Reference 5.56mm M4A1 14.5" 68 MPa forward 1m uncorking peak ~184.5 dB SPL.
  let blast1mDb = 184.5;
  blast1mDb += 10.0 * Math.log10(Math.pow(caliberMm / 5.56, 1.15));
  blast1mDb += 20.0 * Math.log10(basePressureMpa / 68.0);
  // Shorter barrel increases uncorking pressure; longer barrel reduces it.
  blast1mDb += 10.0 * Math.log10(Math.pow(refBarrelIn / barrelIn, 1.85));
  blast1mDb += 20.0 * Math.log10(pressureScale);

  const azRad = (Math.abs(persp.azimuthDeg) * Math.PI) / 180.0;
  const cosAz = Math.cos(azRad); // +1 forward (0 deg), 0 side (90 deg), ~-0.985 rear (170 deg)
  const sinAz = Math.sin(azRad);

  if (device.code === 0) {
    // Bare / A2 flash hider: forward cardioid directivity (-12.5 dB toward shooter ear).
    const cardioidGain = 0.24 + 0.76 * Math.max(0.0, 0.5 * (1.0 + cosAz));
    blast1mDb += 20.0 * Math.log10(cardioidGain);
  } else if (device.code === 1) {
    // Muzzle brake: reduces forward blast slightly, redirects strong lateral concussion lobe at 90-125 deg.
    const lateralLobe = Math.pow(Math.max(0.0, sinAz), 1.35) * 7.2;
    const rearSpill = cosAz < 0 ? Math.abs(cosAz) * 3.8 : 0.0;
    const baseDir = 0.28 + 0.62 * Math.max(0.0, 0.5 * (1.0 + cosAz));
    blast1mDb += 20.0 * Math.log10(baseDir) - 1.5 + lateralLobe + rearSpill;
  } else {
    // Multi-baffle suppressor: ~22-34 dB shock attenuation + mild forward cardioid.
    const damping = clampNumber(st.suppressorDamping, 0.0, 1.0, 0.78);
    const attenDb = 20.5 + 13.5 * damping;
    const cardioidGain = 0.3 + 0.7 * Math.max(0.0, 0.5 * (1.0 + cosAz));
    blast1mDb += 20.0 * Math.log10(cardioidGain) - attenDb;
  }

  // Spherical 1/r spreading (clamped at 0.5 m near-field reference).
  const blastAtListenerDb = blast1mDb - 20.0 * Math.log10(Math.max(0.5, effectiveDistanceM));

  let estimatedPeakSplDb = blastAtListenerDb;
  if (persp.id === "downrange_flyby" && isSupersonic && crackArrivalMs !== null) {
    // Whitham N-wave peak (~160 dB SPL at 3m miss distance for 5.56mm, scaling with caliber & r^(-3/4)).
    const machFactor = Math.pow(Math.max(0.05, mach * mach - 1.0), 0.125) / Math.pow(2.74 * 2.74 - 1.0, 0.125);
    const caliberFactor = clampNumber(caliberMm / 5.56, 0.35, 3.0, 1.0);
    const crackSplDb =
      159.5 +
      20.0 * Math.log10(caliberFactor) +
      20.0 * Math.log10(Math.max(0.1, machFactor)) -
      15.0 * Math.log10(Math.max(0.5, missM) / 3.0);
    estimatedPeakSplDb = Math.max(blastAtListenerDb, crackSplDb);
  }

  estimatedPeakSplDb = clampNumber(estimatedPeakSplDb, 82.0, 195.0, 140.0);

  return {
    mach,
    isSupersonic,
    speedOfSoundMps,
    crackArrivalMs,
    blastArrivalMs,
    deltaMs,
    effectiveDistanceM,
    estimatedPeakSplDb,
  };
}
