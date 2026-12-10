import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ActivationKind,
  TaskKind,
  createWasmEngine,
  seededPrng,
} from './helpers/wasmHarness.mjs';

function makeClassificationDataset(preset) {
  const rand = seededPrng(1337);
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
    return { inputs, labels, samples };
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
    return { inputs, labels, samples };
  }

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
  return { inputs, labels, samples };
}

function makeRegressionDataset(preset) {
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
  return { inputs, targets, samples };
}

const ACTIVATIONS = [
  ['Tanh', ActivationKind.Tanh],
  ['SiLU', ActivationKind.SiLU],
  ['LeakyReLU', ActivationKind.LeakyReLU],
  ['Sigmoid', ActivationKind.Sigmoid],
];

test('02 · Kernels Tensor: cosineSimilarity y evaluación por bloques predictGrid2D', async () => {
  const engine = await createWasmEngine();
  const inPtr = engine.exports.getInputBufferPtr();
  const f32 = engine.f32();
  const base = inPtr >>> 2;

  f32.set([1, 2, 3, 4], base);
  f32.set([1, 2, 3, 4], base + 4);
  f32.set([-4, 2, -2, 2], base + 8); // ortogonal: -4+4-6+8 = 2? usar [-2, 1, 0, 0] -> -2+2=0

  const identical = engine.exports.cosineSimilarity(inPtr, inPtr + 16, 4);
  assert.ok(Math.abs(identical - 1.0) < 1e-5);

  f32.set([-2, 1, 0, 0], base + 8);
  const ortho = engine.exports.cosineSimilarity(inPtr, inPtr + 32, 4);
  assert.ok(Math.abs(ortho) < 1e-5);

  // Grilla 2D en bloques sobre XOR entrenado
  const ds = makeClassificationDataset('xor');
  engine.buildModel([2, 24, 24, 2], ActivationKind.Tanh, TaskKind.Classification, 42);
  engine.loadClassificationBatch(ds.inputs, ds.labels, ds.samples);
  engine.trainEpochs(200, 0.025);

  const res = 44;
  engine.exports.predictGrid2D(-1, 1, -1, 1, res);
  const gridPtr = engine.exports.getGridOutputBufferPtr() >>> 2;
  const grid = engine.f32().subarray(gridPtr, gridPtr + res * res);

  for (let i = 0; i < grid.length; i++) {
    assert.ok(grid[i] >= 0 && grid[i] <= 1, `Probabilidad fuera de rango [0,1]: ${grid[i]}`);
  }
  // Esquina (-0.9, -0.9) tiene x*y > 0 (clase 1), (-0.9, 0.9) tiene x*y < 0 (clase 0)
  assert.ok(grid[2 * res + 2] > 0.85);
  assert.ok(grid[(res - 3) * res + 2] < 0.15);
});

for (const preset of ['spiral', 'xor', 'circles']) {
  for (const [actName, actKind] of ACTIVATIONS) {
    test(`02 · Clasificación 2D (${preset}) converge con ${actName}`, async () => {
      const engine = await createWasmEngine();
      const ds = makeClassificationDataset(preset);
      engine.buildModel([2, 24, 24, 2], actKind, TaskKind.Classification, 42);
      engine.loadClassificationBatch(ds.inputs, ds.labels, ds.samples);

      const lr = actKind === ActivationKind.Sigmoid ? 0.032 : 0.025;
      const stats = engine.trainEpochs(450, lr);

      assert.ok(
        stats.accuracy >= 0.96,
        `${preset}/${actName} no alcanzó convergencia suficiente: acc=${stats.accuracy}, loss=${stats.loss}`
      );
      assert.ok(stats.loss < 0.25, `${preset}/${actName} loss alto: ${stats.loss}`);
      assert.equal(stats.telemetry.scratchUsedBytes, 0);
    });
  }
}

for (const preset of ['wave', 'step', 'damped']) {
  for (const [actName, actKind] of ACTIVATIONS) {
    test(`02 · Regresión 1D (${preset}) converge con ${actName}`, async () => {
      const engine = await createWasmEngine();
      const ds = makeRegressionDataset(preset);
      engine.buildModel([1, 24, 24, 1], actKind, TaskKind.Regression, 42);
      engine.loadContinuousBatch(ds.inputs, ds.targets, ds.samples);

      const epochs = preset === 'step' ? 1200 : 700;
      const stats = engine.trainEpochs(epochs, 0.025);
      const maxMse = preset === 'step' ? 0.009 : 0.005;

      assert.ok(
        stats.loss < maxMse,
        `${preset}/${actName} MSE fuera de rango: ${stats.loss.toFixed(6)} >= ${maxMse}`
      );
      assert.equal(stats.telemetry.scratchUsedBytes, 0);
    });
  }
}

test('02 · Autoencoder 8D -> 2D -> 8D reconstruye patrones sintéticos', async () => {
  const engine = await createWasmEngine();
  const patterns = [
    [1.0, 0.9, 0.2, 0.0, 0.0, 0.0, 0.1, 0.0],
    [0.0, 0.1, 0.0, 0.0, 0.0, 0.2, 0.9, 1.0],
    [0.0, 0.1, 0.4, 1.0, 1.0, 0.4, 0.1, 0.0],
    [0.95, 0.4, 0.0, 0.0, 0.0, 0.0, 0.4, 0.95],
    [0.05, 0.15, 0.28, 0.42, 0.56, 0.72, 0.86, 1.0],
    [1.0, 0.86, 0.72, 0.56, 0.42, 0.28, 0.15, 0.05],
    [0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1],
    [0.8, 0.7, 0.3, 0.05, 0.05, 0.3, 0.7, 0.8],
  ];
  const inputs = new Float32Array(patterns.flat());

  engine.buildModel([8, 12, 2, 12, 8], ActivationKind.Tanh, TaskKind.Autoencoder, 42);
  engine.loadContinuousBatch(inputs, inputs, patterns.length);
  const stats = engine.trainEpochs(450, 0.025);

  assert.ok(stats.loss < 0.004, `Autoencoder loss demasiado alto: ${stats.loss}`);
  const errs = engine.evaluateSampleErrors(inputs, patterns.length);
  for (let i = 0; i < errs.length; i++) {
    assert.ok(errs[i] < 0.02, `Error alto en patrón ${i}: ${errs[i]}`);
  }
  assert.equal(engine.getTelemetry().scratchUsedBytes, 0);
});
