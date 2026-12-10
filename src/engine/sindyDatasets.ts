import type { SindySystemPreset } from './types';

export interface SindyDataset {
  id: SindySystemPreset;
  category: 'warehouse' | 'scientific';
  label: string;
  domainNote: string;
  trueEquations: string[];
  varNames: string[];
  dim: number;
  samples: number;
  dt: number;
  signalStd: number;
  recommendedPolyOrder: number;
  recommendedThreshold: number;
  trajectory: Float32Array; // [samples x dim]
}

export function computeSignalStd(trajectory: Float32Array): number {
  if (trajectory.length === 0) return 0;
  let mean = 0;
  for (let i = 0; i < trajectory.length; i++) mean += trajectory[i];
  mean /= trajectory.length;
  let variance = 0;
  for (let i = 0; i < trajectory.length; i++) {
    const d = trajectory[i] - mean;
    variance += d * d;
  }
  return Math.sqrt(variance / trajectory.length);
}

function seededPrng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) % 100000) / 100000;
  };
}

function integrateRK4(
  x0: number[],
  samples: number,
  dt: number,
  rhs: (state: number[]) => number[],
  noiseStd: number,
  seed: number
): Float32Array {
  const dim = x0.length;
  const out = new Float32Array(samples * dim);
  const rand = seededPrng(seed);
  const boxMuller = (): number => {
    const u1 = Math.max(1e-6, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  let state = [...x0];
  for (let i = 0; i < samples; i++) {
    for (let d = 0; d < dim; d++) {
      const n = noiseStd > 0 ? boxMuller() * noiseStd : 0;
      out[i * dim + d] = state[d] + n;
    }

    const k1 = rhs(state);
    const k2 = rhs(state.map((v, d) => v + 0.5 * dt * k1[d]));
    const k3 = rhs(state.map((v, d) => v + 0.5 * dt * k2[d]));
    const k4 = rhs(state.map((v, d) => v + dt * k3[d]));
    state = state.map(
      (v, d) => v + (dt / 6) * (k1[d] + 2 * k2[d] + 2 * k3[d] + k4[d])
    );
  }
  return out;
}

export function getSindyLibraryLabels(
  dim: number,
  polyOrder: number,
  includeTrig: boolean,
  varNames: string[]
): string[] {
  const x = varNames[0] ?? 'x';
  const y = varNames[1] ?? 'y';
  const z = varNames[2] ?? 'z';
  const deg = Math.max(1, Math.min(3, polyOrder));
  const labels: string[] = ['1', x, y];
  if (dim > 2) labels.push(z);

  if (deg >= 2) {
    if (dim === 2) {
      labels.push(`${x}²`, `${x}·${y}`, `${y}²`);
    } else {
      labels.push(`${x}²`, `${x}·${y}`, `${x}·${z}`, `${y}²`, `${y}·${z}`, `${z}²`);
    }
  }

  if (deg >= 3 && !(dim === 3 && includeTrig)) {
    if (dim === 2) {
      labels.push(`${x}³`, `${x}²·${y}`, `${x}·${y}²`, `${y}³`);
    } else {
      labels.push(
        `${x}³`,
        `${x}²·${y}`,
        `${x}²·${z}`,
        `${x}·${y}²`,
        `${x}·${y}·${z}`,
        `${x}·${z}²`,
        `${y}³`,
        `${y}²·${z}`,
        `${y}·${z}²`,
        `${z}³`
      );
    }
  }

  if (includeTrig) {
    labels.push(`sin(${x})`, `cos(${x})`, `sin(${y})`, `cos(${y})`);
    if (dim > 2) labels.push(`sin(${z})`, `cos(${z})`);
  }

  return labels.slice(0, 20);
}

export function createSindyDataset(
  preset: SindySystemPreset,
  noiseStd = 0
): SindyDataset {
  if (preset === 'warehouse_inventory') {
    const samples = 280;
    const dt = 0.03;
    const varNames = ['S', 'R'];
    const trajectory = integrateRK4(
      [2.8, 0.3],
      samples,
      dt,
      ([s, r]) => [-0.55 * s + 1.4 * r - 0.28 * s * r, 1.95 - 1.15 * s - 0.35 * r],
      noiseStd,
      701
    );
    return {
      id: preset,
      category: 'warehouse',
      label: 'Efecto Látigo (Stock vs Reposición)',
      domainNote:
        'S: stock disponible (cientos de pallets) · R: flujo de reposición en tránsito. Captura oscilaciones de sobrepedido y merma no lineal (-0.28·S·R).',
      trueEquations: [
        'dS/dt = -0.55·S + 1.40·R - 0.28·S·R',
        'dR/dt = 1.95 - 1.15·S - 0.35·R',
      ],
      varNames,
      dim: 2,
      samples,
      dt,
      signalStd: computeSignalStd(trajectory),
      recommendedPolyOrder: 2,
      recommendedThreshold: 0.12,
      trajectory,
    };
  }

  if (preset === 'warehouse_cold_chain') {
    const samples = 260;
    const dt = 0.03;
    const varNames = ['T', 'P'];
    const trajectory = integrateRK4(
      [3.2, 0.4],
      samples,
      dt,
      ([t, p]) => [1.3 - 0.65 * t - 0.9 * p + 0.22 * t * p, 0.85 * t - 0.45 * p],
      noiseStd,
      702
    );
    return {
      id: preset,
      category: 'warehouse',
      label: 'Cámara de Frío (Térmica y Compresor)',
      domainNote:
        'T: desviación térmica sobre consigna (°C) · P: carga activa de compresores. Modela infiltración en muelle (+1.30) y acoplamiento térmico T·P.',
      trueEquations: [
        'dT/dt = 1.30 - 0.65·T - 0.90·P + 0.22·T·P',
        'dP/dt = 0.85·T - 0.45·P',
      ],
      varNames,
      dim: 2,
      samples,
      dt,
      signalStd: computeSignalStd(trajectory),
      recommendedPolyOrder: 2,
      recommendedThreshold: 0.1,
      trajectory,
    };
  }

  if (preset === 'warehouse_agv_congestion') {
    const samples = 360;
    const dt = 0.025;
    const varNames = ['q', 'v'];
    const trajectory = integrateRK4(
      [2.5, 0.2],
      samples,
      dt,
      ([q, v]) => [v, -1.2 * q + 0.9 * v - 0.9 * q * q * v],
      noiseStd,
      703
    );
    return {
      id: preset,
      category: 'warehouse',
      label: 'Congestión Sorter / Pasillo AGV',
      domainNote:
        'q: desviación de cola de bultos frente a capacidad · v: aceleración del flujo. El término cúbico -0.90·q²·v describe saturación de pasillos en hora punta.',
      trueEquations: ['dq/dt = 1.00·v', 'dv/dt = -1.20·q + 0.90·v - 0.90·q²·v'],
      varNames,
      dim: 2,
      samples,
      dt,
      signalStd: computeSignalStd(trajectory),
      recommendedPolyOrder: 3,
      recommendedThreshold: 0.15,
      trajectory,
    };
  }

  if (preset === 'damped_oscillator') {
    const samples = 260;
    const dt = 0.03;
    const varNames = ['x', 'v'];
    const trajectory = integrateRK4(
      [2.0, 0.0],
      samples,
      dt,
      ([x, v]) => [v, -2.0 * x - 0.35 * v],
      noiseStd,
      101
    );
    return {
      id: preset,
      category: 'scientific',
      label: 'Oscilador Armónico Amortiguado',
      domainNote: 'Sistema lineal clásico de segundo orden con fricción viscosa (-0.35·v).',
      trueEquations: ['dx/dt = 1.00·v', 'dv/dt = -2.00·x - 0.35·v'],
      varNames,
      dim: 2,
      samples,
      dt,
      signalStd: computeSignalStd(trajectory),
      recommendedPolyOrder: 2,
      recommendedThreshold: 0.1,
      trajectory,
    };
  }

  if (preset === 'lotka_volterra') {
    const samples = 300;
    const dt = 0.02;
    const varNames = ['x', 'y'];
    const trajectory = integrateRK4(
      [2.0, 1.0],
      samples,
      dt,
      ([x, y]) => [1.5 * x - 1.0 * x * y, -3.0 * y + 1.0 * x * y],
      noiseStd,
      202
    );
    return {
      id: preset,
      category: 'scientific',
      label: 'Lotka–Volterra (Depredador–Presa)',
      domainNote: 'Dinámica ecológica bilineal de competencia entre poblaciones x e y.',
      trueEquations: ['dx/dt = 1.50·x - 1.00·x·y', 'dy/dt = -3.00·y + 1.00·x·y'],
      varNames,
      dim: 2,
      samples,
      dt,
      signalStd: computeSignalStd(trajectory),
      recommendedPolyOrder: 2,
      recommendedThreshold: 0.15,
      trajectory,
    };
  }

  if (preset === 'van_der_pol') {
    const samples = 360;
    const dt = 0.025;
    const varNames = ['x', 'y'];
    const trajectory = integrateRK4(
      [2.0, 0.0],
      samples,
      dt,
      ([x, y]) => [y, 1.2 * (1 - x * x) * y - x],
      noiseStd,
      303
    );
    return {
      id: preset,
      category: 'scientific',
      label: 'Oscilador de Van der Pol (Cúbico)',
      domainNote: 'Ciclo límite no lineal de grado 3 con amortiguamiento adaptativo.',
      trueEquations: ['dx/dt = 1.00·y', 'dy/dt = -1.00·x + 1.20·y - 1.20·x²·y'],
      varNames,
      dim: 2,
      samples,
      dt,
      signalStd: computeSignalStd(trajectory),
      recommendedPolyOrder: 3,
      recommendedThreshold: 0.15,
      trajectory,
    };
  }

  // Lorenz 3D
  const samples = 420;
  const dt = 0.015;
  const varNames = ['x', 'y', 'z'];
  const trajectory = integrateRK4(
    [-8.0, 8.0, 27.0],
    samples,
    dt,
    ([x, y, z]) => [10.0 * (y - x), x * (28.0 - z) - y, x * y - (8 / 3) * z],
    noiseStd,
    404
  );
  return {
    id: preset,
    category: 'scientific',
    label: 'Atractor Caótico de Lorenz (3D)',
    domainNote: 'Convección atmosférica caótica en 3 dimensiones (7 términos no nulos).',
    trueEquations: [
      'dx/dt = -10.00·x + 10.00·y',
      'dy/dt = 28.00·x - 1.00·y - 1.00·x·z',
      'dz/dt = -2.67·z + 1.00·x·y',
    ],
    varNames,
    dim: 3,
    samples,
    dt,
    signalStd: computeSignalStd(trajectory),
    recommendedPolyOrder: 2,
    recommendedThreshold: 0.25,
    trajectory,
  };
}
