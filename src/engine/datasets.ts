import type {
  AutoencoderDataset,
  ClassificationDataset,
  ClassificationPreset,
  RegressionDataset,
  RegressionPreset,
} from './types';

function seededNoise(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) % 10000) / 10000;
  };
}

export function generateClassificationDataset(preset: ClassificationPreset): ClassificationDataset {
  const rand = seededNoise(1337);

  if (preset === 'spiral') {
    const perClass = 100;
    const samples = perClass * 2;
    const inputs = new Float32Array(samples * 2);
    const labels = new Int32Array(samples);

    for (let c = 0; c < 2; c++) {
      for (let i = 0; i < perClass; i++) {
        const idx = c * perClass + i;
        const r = (i / perClass) * 0.92 + 0.08;
        const theta = (i / perClass) * Math.PI * 2.5 + c * Math.PI + (rand() - 0.5) * 0.28;
        inputs[idx * 2] = r * Math.cos(theta);
        inputs[idx * 2 + 1] = r * Math.sin(theta);
        labels[idx] = c;
      }
    }

    return {
      id: 'spiral',
      label: 'Espiral Doble',
      description: 'Dos brazos entrelazados no linealmente separables en [-1, 1]².',
      samples,
      inputs,
      labels,
    };
  }

  if (preset === 'xor') {
    const samples = 180;
    const inputs = new Float32Array(samples * 2);
    const labels = new Int32Array(samples);

    for (let i = 0; i < samples; i++) {
      const q = i % 4;
      const sx = q === 0 || q === 2 ? -1 : 1;
      const sy = q === 0 || q === 1 ? 1 : -1;
      const x = sx * (0.18 + rand() * 0.72);
      const y = sy * (0.18 + rand() * 0.72);
      inputs[i * 2] = x;
      inputs[i * 2 + 1] = y;
      labels[i] = x * y > 0 ? 1 : 0;
    }

    return {
      id: 'xor',
      label: 'Cuadrantes XOR',
      description: 'Separación clásica por paridad de cuadrantes en espacio 2D.',
      samples,
      inputs,
      labels,
    };
  }

  // Concentric circles
  const samples = 200;
  const inputs = new Float32Array(samples * 2);
  const labels = new Int32Array(samples);
  for (let i = 0; i < samples; i++) {
    const cls = i < 100 ? 0 : 1;
    const radius = cls === 0 ? 0.12 + rand() * 0.28 : 0.62 + rand() * 0.28;
    const angle = rand() * Math.PI * 2;
    inputs[i * 2] = radius * Math.cos(angle);
    inputs[i * 2 + 1] = radius * Math.sin(angle);
    labels[i] = cls;
  }

  return {
    id: 'circles',
    label: 'Anillos Concéntricos',
    description: 'Clasificación radial entre núcleo interno y corona externa.',
    samples,
    inputs,
    labels,
  };
}

export function generateRegressionDataset(preset: RegressionPreset): RegressionDataset {
  const samples = 96;
  const inputs = new Float32Array(samples);
  const targets = new Float32Array(samples);

  for (let i = 0; i < samples; i++) {
    const x = -1 + (2 * i) / (samples - 1);
    inputs[i] = x;

    if (preset === 'wave') {
      targets[i] = 0.72 * Math.sin(x * Math.PI * 1.6) * Math.cos(x * 1.4);
    } else if (preset === 'step') {
      targets[i] = x < -0.35 ? -0.65 : x < 0.35 ? 0.15 : 0.75;
    } else {
      targets[i] = Math.exp(-Math.abs(x) * 1.4) * Math.cos(x * Math.PI * 3.0);
    }
  }

  const meta: Record<RegressionPreset, { label: string; formula: string }> = {
    wave: {
      label: 'Onda Armónica',
      formula: 'f(x) = 0.72 · sin(1.6πx) · cos(1.4x)',
    },
    step: {
      label: 'Escalón Suavizado',
      formula: 'f(x) = { -0.65, 0.15, 0.75 } por tramos',
    },
    damped: {
      label: 'Oscilación Amortiguada',
      formula: 'f(x) = exp(-1.4|x|) · cos(3πx)',
    },
  };

  return {
    id: preset,
    label: meta[preset].label,
    formula: meta[preset].formula,
    samples,
    inputs,
    targets,
  };
}

export function generateAutoencoderDataset(): AutoencoderDataset {
  const dim = 8;
  const patterns: Array<{ name: string; vec: number[] }> = [
    { name: 'Pulso Izquierdo', vec: [1.0, 0.9, 0.2, 0.0, 0.0, 0.0, 0.1, 0.0] },
    { name: 'Pulso Derecho', vec: [0.0, 0.1, 0.0, 0.0, 0.0, 0.2, 0.9, 1.0] },
    { name: 'Pico Central', vec: [0.0, 0.1, 0.4, 1.0, 1.0, 0.4, 0.1, 0.0] },
    { name: 'Doble Flanco', vec: [0.95, 0.4, 0.0, 0.0, 0.0, 0.0, 0.4, 0.95] },
    { name: 'Rampa Ascendente', vec: [0.05, 0.15, 0.28, 0.42, 0.56, 0.72, 0.86, 1.0] },
    { name: 'Rampa Descendente', vec: [1.0, 0.86, 0.72, 0.56, 0.42, 0.28, 0.15, 0.05] },
    { name: 'Onda Alterna', vec: [0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1] },
    { name: 'Valle Central', vec: [0.8, 0.7, 0.3, 0.05, 0.05, 0.3, 0.7, 0.8] },
  ];

  const inputs = new Float32Array(patterns.length * dim);
  patterns.forEach((p, row) => {
    for (let col = 0; col < dim; col++) {
      inputs[row * dim + col] = p.vec[col];
    }
  });

  return {
    names: patterns.map((p) => p.name),
    samples: patterns.length,
    dim,
    inputs,
  };
}
