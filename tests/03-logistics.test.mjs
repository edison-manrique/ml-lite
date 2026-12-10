import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ActivationKind,
  TaskKind,
  createWasmEngine,
  seededPrng,
} from './helpers/wasmHarness.mjs';

function normalizeSlottingFeatures(picks, weight, volume, coPick, cv) {
  return [
    (picks - 90) / 80,
    (weight - 14) / 12,
    (volume - 30) / 25,
    (coPick - 50) / 30,
    (cv - 0.6) / 0.45,
  ];
}

function normalizeAuditVector(declaredKg, scaleKg, volumeDm3, pickSeconds, unitsPerLine) {
  const diffRatio = (scaleKg - declaredKg) / Math.max(1, declaredKg);
  return [
    Math.max(-1, Math.min(1, (declaredKg - 15) / 15)),
    Math.max(-1, Math.min(1, diffRatio * 3.0)),
    Math.max(-1, Math.min(1, (volumeDm3 - 30) / 30)),
    Math.max(-1, Math.min(1, (pickSeconds - 32) / 30)),
    Math.max(-1, Math.min(1, (unitsPerLine - 6) / 6)),
  ];
}

test('03 · Logística: Slotting ABC (Zona A / B / C) converge con SiLU Mini-Batch', async () => {
  const engine = await createWasmEngine();
  const rand = seededPrng(8401);
  const samples = 240;
  const inputs = new Float32Array(samples * 5);
  const labels = new Int32Array(samples);

  for (let i = 0; i < samples; i++) {
    const zone = i % 3;
    const picks = zone === 0 ? 120 + rand() * 115 : zone === 1 ? 38 + rand() * 72 : 2 + rand() * 34;
    const weight = zone === 0 ? 0.4 + rand() * 9.5 : zone === 1 ? 6 + rand() * 14 : 16 + rand() * 22;
    const volume = zone === 0 ? 2 + rand() * 18 : zone === 1 ? 14 + rand() * 28 : 36 + rand() * 48;
    const coPick = zone === 0 ? 58 + rand() * 40 : zone === 1 ? 28 + rand() * 42 : 4 + rand() * 26;
    const cv = zone === 0 ? 0.08 + rand() * 0.35 : zone === 1 ? 0.25 + rand() * 0.55 : 0.5 + rand() * 0.9;

    inputs.set(normalizeSlottingFeatures(picks, weight, volume, coPick, cv), i * 5);
    labels[i] = zone;
  }

  engine.buildModel([5, 24, 16, 3], ActivationKind.SiLU, TaskKind.Classification, 42);
  engine.loadClassificationBatch(inputs, labels, samples);
  const stats = engine.trainMiniBatch(36, 24, 0.014, 1e-4);

  assert.ok(stats.accuracy >= 0.94, `Slotting accuracy baja: ${stats.accuracy}`);
  assert.equal(stats.telemetry.scratchUsedBytes, 0);

  const testBatch = new Float32Array([
    ...normalizeSlottingFeatures(185, 2.2, 6.5, 86, 0.15),
    ...normalizeSlottingFeatures(10, 29, 64, 12, 0.95),
  ]);
  const probs = engine.predictBatch(testBatch, 2, 3);
  assert.ok(probs[0] > probs[1] && probs[0] > probs[2], 'SKU de alta rotación debe ir a Zona A');
  assert.ok(probs[5] > probs[3] && probs[5] > probs[4], 'SKU pesado de baja rotación debe ir a Zona C');
});

test('03 · Logística: Predicción de Demanda 7 días con SiLU Mini-Batch', async () => {
  const engine = await createWasmEngine();
  const rand = seededPrng(9203);
  const samples = 220;
  const inputs = new Float32Array(samples * 5);
  const targets = new Float32Array(samples);

  for (let i = 0; i < samples; i++) {
    const lastWeek = 25 + rand() * 255;
    const trendPct = -25 + rand() * 65;
    const seasonality = 0.7 + rand() * 0.9;
    const leadTimeDays = 2 + Math.floor(rand() * 14);
    const inTransit = rand() * 180;

    const rawDemand =
      lastWeek * (1 + trendPct / 140) * (0.55 + 0.45 * seasonality) +
      (leadTimeDays > 9 ? 14 : 0) -
      inTransit * 0.04 +
      (rand() - 0.5) * 14;

    inputs.set(
      [
        (lastWeek - 140) / 100,
        trendPct / 40,
        (seasonality - 1.0) / 0.5,
        (leadTimeDays - 7) / 6,
        (inTransit - 80) / 80,
      ],
      i * 5
    );
    targets[i] = (Math.max(10, rawDemand) - 160) / 140;
  }

  engine.buildModel([5, 28, 16, 1], ActivationKind.SiLU, TaskKind.Regression, 42);
  engine.loadContinuousBatch(inputs, targets, samples);
  const stats = engine.trainMiniBatch(45, 22, 0.012, 1e-4);

  assert.ok(stats.loss < 0.015, `MSE demanda alto: ${stats.loss}`);
  assert.equal(stats.telemetry.scratchUsedBytes, 0);
});

test('03 · Logística: Auditoría de Báscula y Picking separa nominales de anomalías', async () => {
  const engine = await createWasmEngine();
  const rand = seededPrng(5117);
  const nominalSamples = 140;
  const nominalInputs = new Float32Array(nominalSamples * 5);

  for (let i = 0; i < nominalSamples; i++) {
    const declaredKg = 4 + rand() * 22;
    const scaleKg = declaredKg * (1 + (rand() - 0.5) * 0.045);
    const volumeDm3 = declaredKg * 1.9 + (rand() - 0.5) * 4;
    const pickSeconds = 18 + declaredKg * 0.7 + (rand() - 0.5) * 6;
    const unitsPerLine = 2 + Math.round(rand() * 8);
    nominalInputs.set(
      normalizeAuditVector(declaredKg, scaleKg, volumeDm3, pickSeconds, unitsPerLine),
      i * 5
    );
  }

  engine.buildModel([5, 10, 2, 10, 5], ActivationKind.SiLU, TaskKind.Autoencoder, 42);
  engine.loadContinuousBatch(nominalInputs, nominalInputs, nominalSamples);
  engine.trainMiniBatch(70, 20, 0.014, 1e-5);

  const auditBatch = new Float32Array([
    ...normalizeAuditVector(14.0, 14.1, 27.0, 27, 6),
    ...normalizeAuditVector(18.0, 11.4, 34.0, 31, 8),
    ...normalizeAuditVector(7.5, 7.4, 15.0, 22, 4),
    ...normalizeAuditVector(10.0, 15.8, 19.0, 26, 5),
  ]);

  const errs = engine.evaluateSampleErrors(auditBatch, 4);
  const maxNominal = Math.max(errs[0], errs[2]);
  const minAnomaly = Math.min(errs[1], errs[3]);

  assert.ok(
    minAnomaly > maxNominal * 4,
    `No se separaron anomalías (${minAnomaly}) vs nominal (${maxNominal})`
  );
  assert.equal(engine.getTelemetry().scratchUsedBytes, 0);
});

test('03 · Logística: Inferencia batch de catálogo real (1024 SKUs) y auditoría (512 ops) Zero-Alloc', async () => {
  const engine = await createWasmEngine();
  const rand = seededPrng(7741);

  // 1) Lote máximo 1024 SKUs para Slotting
  const trainIn = new Float32Array(240 * 5);
  const trainLbl = new Int32Array(240);
  for (let i = 0; i < 240; i++) {
    const z = i % 3;
    const picks = z === 0 ? 140 + rand() * 90 : z === 1 ? 45 + rand() * 55 : 4 + rand() * 25;
    const weight = z === 0 ? 1 + rand() * 8 : z === 1 ? 7 + rand() * 12 : 18 + rand() * 18;
    trainIn.set(normalizeSlottingFeatures(picks, weight, weight * 2, z === 0 ? 75 : 35, 0.25), i * 5);
    trainLbl[i] = z;
  }
  engine.buildModel([5, 24, 16, 3], ActivationKind.SiLU, TaskKind.Classification, 404);
  engine.loadClassificationBatch(trainIn, trainLbl, 240);
  engine.trainMiniBatch(24, 24, 0.014, 1e-4);

  const batchCount = 1024;
  const largeBatch = new Float32Array(batchCount * 5);
  for (let i = 0; i < batchCount; i++) {
    const isHeavy = i % 2 === 1;
    largeBatch.set(
      normalizeSlottingFeatures(isHeavy ? 8 : 195, isHeavy ? 30 : 2.1, isHeavy ? 62 : 7.0, isHeavy ? 12 : 85, isHeavy ? 0.9 : 0.16),
      i * 5
    );
  }
  const probs = engine.predictBatch(largeBatch, batchCount, 3);
  assert.equal(probs.length, batchCount * 3);
  assert.ok(probs[0] > probs[2], 'Fila par de alta rotación debe clasificar Zona A');
  assert.ok(probs[5] > probs[3], 'Fila impar pesada debe clasificar Zona C');
  assert.equal(engine.getTelemetry().scratchUsedBytes, 0);

  // 2) Auditoría de 512 operaciones de báscula
  const nom = new Float32Array(100 * 5);
  for (let i = 0; i < 100; i++) {
    const decl = 6 + rand() * 18;
    nom.set(normalizeAuditVector(decl, decl * 1.005, decl * 1.9, 25, 5), i * 5);
  }
  engine.buildModel([5, 10, 2, 10, 5], ActivationKind.Tanh, TaskKind.Autoencoder, 606);
  engine.loadContinuousBatch(nom, nom, 100);
  engine.trainMiniBatch(36, 20, 0.015, 1e-5);

  const audit512 = new Float32Array(512 * 5);
  for (let i = 0; i < 512; i++) {
    const anomaly = i === 511;
    audit512.set(normalizeAuditVector(15, anomaly ? 7.0 : 15.1, 28, 27, 6), i * 5);
  }
  const errs = engine.evaluateSampleErrors(audit512, 512);
  assert.equal(errs.length, 512);
  assert.ok(errs[511] > errs[0] * 4, 'Debe aislar la anomalía en la última fila del lote 512');
  assert.equal(engine.getTelemetry().scratchUsedBytes, 0);
});
