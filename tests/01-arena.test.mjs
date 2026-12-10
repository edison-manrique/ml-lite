import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ActivationKind,
  TaskKind,
  createWasmEngine,
  integrateRK4Trajectory,
} from './helpers/wasmHarness.mjs';

test('01 · Arena Zero-Alloc: alineación, capacidades e invariantes en entrenamiento MLP y Grid 2D', async () => {
  const engine = await createWasmEngine();
  const initialTel = engine.getTelemetry();

  assert.equal(initialTel.persistentCapacityBytes, 2 * 1024 * 1024);
  assert.ok(initialTel.scratchCapacityBytes >= 4 * 1024 * 1024);
  assert.equal(initialTel.scratchUsedBytes, 0);

  const params = engine.buildModel([2, 24, 24, 2], ActivationKind.Tanh, TaskKind.Classification);
  assert.ok(params > 0);

  const samples = 64;
  const inputs = new Float32Array(samples * 2);
  const labels = new Int32Array(samples);
  for (let i = 0; i < samples; i++) {
    inputs[i * 2] = (i % 2 === 0 ? -1 : 1) * 0.5;
    inputs[i * 2 + 1] = 0.5;
    labels[i] = i % 2;
  }

  engine.loadClassificationBatch(inputs, labels, samples);
  const beforeTrain = engine.getTelemetry();

  const stats = engine.trainEpochs(250, 0.025);
  assert.equal(stats.telemetry.persistentUsedBytes, beforeTrain.persistentUsedBytes);
  assert.equal(stats.telemetry.persistentAllocs, beforeTrain.persistentAllocs);
  assert.equal(stats.telemetry.scratchUsedBytes, 0);
  assert.ok(stats.telemetry.scratchPeakBytes > 0);

  const mbStats = engine.trainMiniBatch(15, 16, 0.02, 1e-4);
  assert.equal(mbStats.telemetry.persistentUsedBytes, beforeTrain.persistentUsedBytes);
  assert.equal(mbStats.telemetry.scratchUsedBytes, 0);

  engine.exports.predictGrid2D(-1, 1, -1, 1, 44);
  assert.equal(engine.getTelemetry().scratchUsedBytes, 0);
  assert.equal(engine.getTelemetry().persistentUsedBytes, beforeTrain.persistentUsedBytes);
});

test('01 · Arena Zero-Alloc: invariantes en SINDy + RK4 y manejo seguro de parámetros inválidos', async () => {
  const engine = await createWasmEngine();

  const invalidRes = engine.fitAndSimulateSindy({
    trajectory: new Float32Array(12),
    samples: 4,
    dim: 2,
    dt: 0.02,
    polyOrder: 2,
    includeTrig: false,
    threshold: 0.1,
  });
  assert.equal(invalidRes.activeTerms, -1);
  assert.equal(invalidRes.telemetry.scratchUsedBytes, 0);

  const traj = integrateRK4Trajectory([1, 0], 180, 0.025, ([x, v]) => [v, -2 * x - 0.3 * v]);
  const before = engine.getTelemetry();
  const validRes = engine.fitAndSimulateSindy({
    trajectory: traj,
    samples: 180,
    dim: 2,
    dt: 0.025,
    polyOrder: 2,
    includeTrig: false,
    threshold: 0.1,
  });

  assert.ok(validRes.activeTerms > 0);
  assert.equal(validRes.telemetry.persistentUsedBytes, before.persistentUsedBytes);
  assert.equal(validRes.telemetry.scratchUsedBytes, 0);
  assert.ok(validRes.telemetry.scratchPeakBytes > 0);

  assert.equal(engine.buildModel([2], ActivationKind.Tanh, TaskKind.Classification), -1);
});
