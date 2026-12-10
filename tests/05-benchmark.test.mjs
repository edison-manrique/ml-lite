import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ActivationKind,
  TaskKind,
  createWasmEngine,
  integrateRK4Trajectory,
  seededPrng,
} from './helpers/wasmHarness.mjs';

test('05 · Rendimiento Stress: 4,000 épocas MLP con 0 bytes filtrados en memoria lineal', async () => {
  const engine = await createWasmEngine();
  const rand = seededPrng(99);
  const samples = 128;
  const inputs = new Float32Array(samples * 2);
  const labels = new Int32Array(samples);

  for (let i = 0; i < samples; i++) {
    const x = rand() * 2 - 1;
    const y = rand() * 2 - 1;
    inputs[i * 2] = x;
    inputs[i * 2 + 1] = y;
    labels[i] = x * y >= 0 ? 1 : 0;
  }

  engine.buildModel([2, 24, 24, 2], ActivationKind.SiLU, TaskKind.Classification, 123);
  engine.loadClassificationBatch(inputs, labels, samples);
  const before = engine.getTelemetry();

  const t0 = performance.now();
  const stats = engine.trainEpochs(4000, 0.02);
  const elapsedMs = performance.now() - t0;

  assert.equal(stats.step, 4000);
  assert.equal(stats.telemetry.persistentUsedBytes, before.persistentUsedBytes);
  assert.equal(stats.telemetry.persistentAllocs, before.persistentAllocs);
  assert.equal(stats.telemetry.scratchUsedBytes, 0);
  assert.ok(elapsedMs < 8000, `Rendimiento excesivamente lento: ${elapsedMs.toFixed(1)} ms`);
});

test('05 · Rendimiento Stress: 40 ejecuciones consecutivas de SINDy + RK4 sin fugas de Scratchpad', async () => {
  const engine = await createWasmEngine();
  const traj = integrateRK4Trajectory(
    [-8.0, 8.0, 27.0],
    420,
    0.015,
    ([x, y, z]) => [10.0 * (y - x), x * (28.0 - z) - y, x * y - (8 / 3) * z],
    0,
    404
  );

  // Calentar buffers persistentes de SINDy en la primera ejecución
  engine.fitAndSimulateSindy({
    trajectory: traj,
    samples: 420,
    dim: 3,
    dt: 0.015,
    polyOrder: 2,
    includeTrig: false,
    threshold: 0.25,
  });
  const baseTel = engine.getTelemetry();

  const t0 = performance.now();
  for (let run = 0; run < 40; run++) {
    const res = engine.fitAndSimulateSindy({
      trajectory: traj,
      samples: 420,
      dim: 3,
      dt: 0.015,
      polyOrder: 2,
      includeTrig: false,
      threshold: 0.25,
    });
    assert.equal(res.activeTerms, 7);
    assert.equal(res.telemetry.scratchUsedBytes, 0);
  }
  const elapsedMs = performance.now() - t0;
  const afterTel = engine.getTelemetry();

  assert.equal(afterTel.persistentUsedBytes, baseTel.persistentUsedBytes);
  assert.equal(afterTel.scratchUsedBytes, 0);
  assert.ok(elapsedMs < 3000, `40 ciclos SINDy 3D tardaron demasiado: ${elapsedMs.toFixed(1)} ms`);
});

test('05 · Rendimiento Benchmark: Mini-Batch Logístico, Grilla 2D por bloques y Auditoría Autoencoder Zero-Alloc', async () => {
  const engine = await createWasmEngine();
  const rand = seededPrng(777);

  // 1) Mini-batch Slotting [5 -> 24 -> 16 -> 3]
  const skus = 240;
  const xSlot = new Float32Array(skus * 5);
  const ySlot = new Int32Array(skus);
  for (let i = 0; i < skus; i++) {
    for (let j = 0; j < 5; j++) xSlot[i * 5 + j] = rand() * 2 - 1;
    ySlot[i] = i % 3;
  }
  engine.buildModel([5, 24, 16, 3], ActivationKind.SiLU, TaskKind.Classification, 42);
  engine.loadClassificationBatch(xSlot, ySlot, skus);
  const baseMb = engine.getTelemetry();
  const statsMb = engine.trainMiniBatch(30, 24, 0.014, 1e-4);
  assert.equal(statsMb.telemetry.persistentUsedBytes, baseMb.persistentUsedBytes);
  assert.equal(statsMb.telemetry.scratchUsedBytes, 0);

  // 2) Grilla espacial 2D 44x44 en bloques
  const xy = new Float32Array(64 * 2);
  const lbl = new Int32Array(64);
  for (let i = 0; i < 64; i++) {
    xy[i * 2] = rand() * 2 - 1;
    xy[i * 2 + 1] = rand() * 2 - 1;
    lbl[i] = i & 1;
  }
  engine.buildModel([2, 24, 24, 2], ActivationKind.Tanh, TaskKind.Classification, 42);
  engine.loadClassificationBatch(xy, lbl, 64);
  const baseGrid = engine.getTelemetry();
  const tGrid0 = performance.now();
  for (let f = 0; f < 160; f++) {
    engine.exports.predictGrid2D(-1.15, 1.15, -1.15, 1.15, 44);
  }
  const gridMs = performance.now() - tGrid0;
  const afterGrid = engine.getTelemetry();
  assert.equal(afterGrid.persistentUsedBytes, baseGrid.persistentUsedBytes);
  assert.equal(afterGrid.scratchUsedBytes, 0);
  assert.ok(gridMs < 3000, `Grilla 44x44 demasiado lenta: ${gridMs.toFixed(1)} ms`);

  // 3) Auditoría de reconstrucción Autoencoder
  const auditN = 120;
  const xAudit = new Float32Array(auditN * 5);
  for (let i = 0; i < xAudit.length; i++) xAudit[i] = rand() * 2 - 1;
  engine.buildModel([5, 10, 2, 10, 5], ActivationKind.SiLU, TaskKind.Autoencoder, 42);
  engine.loadContinuousBatch(xAudit, xAudit, auditN);
  engine.trainMiniBatch(20, 20, 0.014, 1e-5);
  const baseAudit = engine.getTelemetry();
  for (let p = 0; p < 300; p++) {
    engine.exports.evaluateReconstructionErrors(auditN);
  }
  const afterAudit = engine.getTelemetry();
  assert.equal(afterAudit.persistentUsedBytes, baseAudit.persistentUsedBytes);
  assert.equal(afterAudit.scratchUsedBytes, 0);
});

