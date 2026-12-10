import assert from 'node:assert/strict';
import test from 'node:test';
import { createWasmEngine, integrateRK4Trajectory } from './helpers/wasmHarness.mjs';

test('04 · SINDy: Oscilador Armónico Amortiguado recupera términos exactos y simula RK4', async () => {
  const engine = await createWasmEngine();
  const samples = 260;
  const dt = 0.03;
  const traj = integrateRK4Trajectory(
    [2.0, 0.0],
    samples,
    dt,
    ([x, v]) => [v, -2.0 * x - 0.35 * v],
    0,
    101
  );

  const res = engine.fitAndSimulateSindy({
    trajectory: traj,
    samples,
    dim: 2,
    dt,
    polyOrder: 2,
    includeTrig: false,
    threshold: 0.1,
  });

  assert.equal(res.libSize, 6);
  assert.equal(res.activeTerms, 3);
  assert.ok(res.meanR2 >= 0.999, `R² inesperado: ${res.meanR2}`);
  assert.ok(Math.abs(res.xi[2 * 2 + 0] - 1.0) < 0.01);
  assert.ok(Math.abs(res.xi[1 * 2 + 1] - -2.0) < 0.01);
  assert.ok(Math.abs(res.xi[2 * 2 + 1] - -0.35) < 0.01);

  let simMse = 0;
  for (let i = 0; i < traj.length; i++) {
    const d = res.simulated[i] - traj[i];
    simMse += d * d;
  }
  simMse /= traj.length;
  assert.ok(simMse < 1e-4, `Error de integración RK4 alto: ${simMse}`);
});

test('04 · SINDy: Lotka–Volterra descubre términos bilineales x·y', async () => {
  const engine = await createWasmEngine();
  const samples = 300;
  const dt = 0.02;
  const traj = integrateRK4Trajectory(
    [2.0, 1.0],
    samples,
    dt,
    ([x, y]) => [1.5 * x - 1.0 * x * y, -3.0 * y + 1.0 * x * y],
    0,
    202
  );

  const res = engine.fitAndSimulateSindy({
    trajectory: traj,
    samples,
    dim: 2,
    dt,
    polyOrder: 2,
    includeTrig: false,
    threshold: 0.15,
  });

  assert.equal(res.activeTerms, 4);
  assert.ok(res.meanR2 >= 0.999);
  assert.ok(Math.abs(res.xi[1 * 2 + 0] - 1.5) < 0.02);
  assert.ok(Math.abs(res.xi[4 * 2 + 0] - -1.0) < 0.02);
  assert.ok(Math.abs(res.xi[2 * 2 + 1] - -3.0) < 0.02);
  assert.ok(Math.abs(res.xi[4 * 2 + 1] - 1.0) < 0.02);
});

test('04 · SINDy: Oscilador cúbico de Van der Pol (orden 3)', async () => {
  const engine = await createWasmEngine();
  const samples = 360;
  const dt = 0.025;
  const traj = integrateRK4Trajectory(
    [2.0, 0.0],
    samples,
    dt,
    ([x, y]) => [y, 1.2 * (1 - x * x) * y - x],
    0,
    303
  );

  const res = engine.fitAndSimulateSindy({
    trajectory: traj,
    samples,
    dim: 2,
    dt,
    polyOrder: 3,
    includeTrig: false,
    threshold: 0.15,
  });

  assert.equal(res.libSize, 10);
  assert.equal(res.activeTerms, 4);
  assert.ok(res.meanR2 >= 0.998);
  assert.ok(Math.abs(res.xi[1 * 2 + 1] - -1.0) < 0.03);
  assert.ok(Math.abs(res.xi[2 * 2 + 1] - 1.2) < 0.03);
  assert.ok(Math.abs(res.xi[7 * 2 + 1] - -1.2) < 0.03);
});

test('04 · SINDy: Oscilador de Duffing doble pozo (no linealidad cúbica x³)', async () => {
  const engine = await createWasmEngine();
  const samples = 340;
  const dt = 0.025;
  // dx/dt = v, dv/dt = x - 0.2 v - x^3
  const traj = integrateRK4Trajectory(
    [1.6, 0.2],
    samples,
    dt,
    ([x, v]) => [v, x - 0.2 * v - x * x * x],
    0,
    350
  );

  const res = engine.fitAndSimulateSindy({
    trajectory: traj,
    samples,
    dim: 2,
    dt,
    polyOrder: 3,
    includeTrig: false,
    threshold: 0.12,
  });

  // Orden 3 en 2D: [1, x, v, x^2, xv, v^2, x^3(6), x^2v(7), xv^2(8), v^3(9)]
  assert.equal(res.activeTerms, 4);
  assert.ok(res.meanR2 >= 0.999);
  assert.ok(Math.abs(res.xi[2 * 2 + 0] - 1.0) < 0.01);
  assert.ok(Math.abs(res.xi[1 * 2 + 1] - 1.0) < 0.02);
  assert.ok(Math.abs(res.xi[2 * 2 + 1] - -0.2) < 0.02);
  assert.ok(Math.abs(res.xi[6 * 2 + 1] - -1.0) < 0.02);
});

test('04 · SINDy: Atractor caótico de Lorenz en 3D recupera las 3 ecuaciones', async () => {
  const engine = await createWasmEngine();
  const samples = 420;
  const dt = 0.015;
  const traj = integrateRK4Trajectory(
    [-8.0, 8.0, 27.0],
    samples,
    dt,
    ([x, y, z]) => [10.0 * (y - x), x * (28.0 - z) - y, x * y - (8 / 3) * z],
    0,
    404
  );

  const res = engine.fitAndSimulateSindy({
    trajectory: traj,
    samples,
    dim: 3,
    dt,
    polyOrder: 2,
    includeTrig: false,
    threshold: 0.25,
  });

  assert.equal(res.libSize, 10);
  assert.equal(res.activeTerms, 7);
  assert.ok(res.meanR2 >= 0.998, `Lorenz R²=${res.meanR2}`);
  assert.ok(Math.abs(res.xi[1 * 3 + 1] - 28.0) < 0.15);
  assert.ok(Math.abs(res.xi[6 * 3 + 1] - -1.0) < 0.05);
  assert.ok(Math.abs(res.xi[3 * 3 + 2] - -(8 / 3)) < 0.05);
  assert.ok(Math.abs(res.xi[5 * 3 + 2] - 1.0) < 0.05);
});

test('04 · SINDy: Biblioteca trigonométrica identifica Péndulo No Lineal con sin(θ)', async () => {
  const engine = await createWasmEngine();
  const samples = 280;
  const dt = 0.025;
  const traj = integrateRK4Trajectory(
    [1.3, 0.0],
    samples,
    dt,
    ([theta, omega]) => [omega, -9.81 * Math.sin(theta) - 0.25 * omega],
    0,
    505
  );

  const res = engine.fitAndSimulateSindy({
    trajectory: traj,
    samples,
    dim: 2,
    dt,
    polyOrder: 1,
    includeTrig: true,
    threshold: 0.12,
  });

  assert.equal(res.libSize, 7);
  assert.equal(res.activeTerms, 3);
  assert.ok(res.meanR2 >= 0.999);
  assert.ok(Math.abs(res.xi[2 * 2 + 0] - 1.0) < 0.01);
  assert.ok(Math.abs(res.xi[2 * 2 + 1] - -0.25) < 0.02);
  assert.ok(Math.abs(res.xi[3 * 2 + 1] - -9.81) < 0.05);
});

test('04 · SINDy: Suavizado binomial recupera estructura dispersa con ruido gaussiano', async () => {
  const engine = await createWasmEngine();
  const samples = 300;
  const dt = 0.025;
  const traj = integrateRK4Trajectory(
    [2.0, 0.0],
    samples,
    dt,
    ([x, v]) => [v, -2.0 * x - 0.35 * v],
    0.012,
    606
  );

  const res = engine.fitAndSimulateSindy({
    trajectory: traj,
    samples,
    dim: 2,
    dt,
    polyOrder: 2,
    includeTrig: false,
    threshold: 0.14,
    smoothPasses: 3,
  });

  assert.equal(res.activeTerms, 3);
  assert.ok(res.meanR2 >= 0.95, `R² con ruido demasiado bajo: ${res.meanR2}`);
  assert.equal(res.telemetry.scratchUsedBytes, 0);
});

test('04 · SINDy Almacén: Efecto Látigo (Stock vs Reposición) recupera acoplamiento -0.28·S·R', async () => {
  const engine = await createWasmEngine();
  const samples = 280;
  const dt = 0.03;
  const traj = integrateRK4Trajectory(
    [2.8, 0.3],
    samples,
    dt,
    ([s, r]) => [-0.55 * s + 1.4 * r - 0.28 * s * r, 1.95 - 1.15 * s - 0.35 * r],
    0,
    701
  );

  const res = engine.fitAndSimulateSindy({
    trajectory: traj,
    samples,
    dim: 2,
    dt,
    polyOrder: 2,
    includeTrig: false,
    threshold: 0.12,
  });

  // Orden 2 en 2D: [1(0), S(1), R(2), S²(3), S·R(4), R²(5)]
  assert.equal(res.libSize, 6);
  assert.equal(res.activeTerms, 6);
  assert.ok(res.meanR2 >= 0.999, `Efecto Látigo R²=${res.meanR2}`);
  assert.ok(Math.abs(res.xi[1 * 2 + 0] - -0.55) < 0.01);
  assert.ok(Math.abs(res.xi[2 * 2 + 0] - 1.4) < 0.01);
  assert.ok(Math.abs(res.xi[4 * 2 + 0] - -0.28) < 0.01);
  assert.ok(Math.abs(res.xi[0 * 2 + 1] - 1.95) < 0.02);
  assert.ok(Math.abs(res.xi[1 * 2 + 1] - -1.15) < 0.01);
  assert.ok(Math.abs(res.xi[2 * 2 + 1] - -0.35) < 0.01);
  assert.equal(res.telemetry.scratchUsedBytes, 0);
});

test('04 · SINDy Almacén: Cámara de Frío recupera dinámica térmica y compresor P', async () => {
  const engine = await createWasmEngine();
  const samples = 260;
  const dt = 0.03;
  const traj = integrateRK4Trajectory(
    [3.2, 0.4],
    samples,
    dt,
    ([t, p]) => [1.3 - 0.65 * t - 0.9 * p + 0.22 * t * p, 0.85 * t - 0.45 * p],
    0,
    702
  );

  const res = engine.fitAndSimulateSindy({
    trajectory: traj,
    samples,
    dim: 2,
    dt,
    polyOrder: 2,
    includeTrig: false,
    threshold: 0.1,
  });

  // Orden 2 en 2D: [1(0), T(1), P(2), T²(3), T·P(4), P²(5)]
  assert.equal(res.activeTerms, 6);
  assert.ok(res.meanR2 >= 0.999, `Cámara Frío R²=${res.meanR2}`);
  assert.ok(Math.abs(res.xi[0 * 2 + 0] - 1.3) < 0.02);
  assert.ok(Math.abs(res.xi[1 * 2 + 0] - -0.65) < 0.01);
  assert.ok(Math.abs(res.xi[2 * 2 + 0] - -0.9) < 0.01);
  assert.ok(Math.abs(res.xi[4 * 2 + 0] - 0.22) < 0.01);
  assert.ok(Math.abs(res.xi[1 * 2 + 1] - 0.85) < 0.01);
  assert.ok(Math.abs(res.xi[2 * 2 + 1] - -0.45) < 0.01);
});

test('04 · SINDy Almacén: Congestión Sorter/AGV identifica saturación cúbica q²·v', async () => {
  const engine = await createWasmEngine();
  const samples = 360;
  const dt = 0.025;
  const traj = integrateRK4Trajectory(
    [2.5, 0.2],
    samples,
    dt,
    ([q, v]) => [v, -1.2 * q + 0.9 * v - 0.9 * q * q * v],
    0,
    703
  );

  const res = engine.fitAndSimulateSindy({
    trajectory: traj,
    samples,
    dim: 2,
    dt,
    polyOrder: 3,
    includeTrig: false,
    threshold: 0.15,
  });

  // Orden 3 en 2D: [1(0), q(1), v(2), ..., q²·v(7)]
  assert.equal(res.libSize, 10);
  assert.equal(res.activeTerms, 4);
  assert.ok(res.meanR2 >= 0.998, `Congestión AGV R²=${res.meanR2}`);
  assert.ok(Math.abs(res.xi[2 * 2 + 0] - 1.0) < 0.01);
  assert.ok(Math.abs(res.xi[1 * 2 + 1] - -1.2) < 0.02);
  assert.ok(Math.abs(res.xi[2 * 2 + 1] - 0.9) < 0.02);
  assert.ok(Math.abs(res.xi[7 * 2 + 1] - -0.9) < 0.02);
  assert.equal(res.telemetry.scratchUsedBytes, 0);
});

test('04 · SINDy Weak-Form + Savitzky-Golay: recupera ecuaciones con 10% de ruido relativo', async () => {
  const engine = await createWasmEngine();
  const calcStd = (arr) => {
    let mean = 0;
    for (let i = 0; i < arr.length; i++) mean += arr[i];
    mean /= arr.length;
    let v = 0;
    for (let i = 0; i < arr.length; i++) {
      const d = arr[i] - mean;
      v += d * d;
    }
    return Math.sqrt(v / arr.length);
  };

  // 1) Congestión Sorter / AGV (cúbico) con 10% de ruido
  const cleanAgv = integrateRK4Trajectory(
    [2.5, 0.2],
    360,
    0.025,
    ([q, v]) => [v, -1.2 * q + 0.9 * v - 0.9 * q * q * v],
    0,
    703
  );
  const agvNoisy = integrateRK4Trajectory(
    [2.5, 0.2],
    360,
    0.025,
    ([q, v]) => [v, -1.2 * q + 0.9 * v - 0.9 * q * q * v],
    0.1 * calcStd(cleanAgv),
    703
  );
  const resAgv = engine.fitAndSimulateSindy({
    trajectory: agvNoisy,
    samples: 360,
    dim: 2,
    dt: 0.025,
    polyOrder: 3,
    includeTrig: false,
    threshold: 0.15,
    smoothPasses: 3,
  });
  assert.equal(resAgv.activeTerms, 4);
  assert.ok(resAgv.meanR2 >= 0.96, `AGV con 10% ruido R²=${resAgv.meanR2}`);
  assert.equal(resAgv.telemetry.scratchUsedBytes, 0);

  // 2) Efecto Látigo Almacén con 10% de ruido
  const cleanInv = integrateRK4Trajectory(
    [2.8, 0.3],
    280,
    0.03,
    ([s, r]) => [-0.55 * s + 1.4 * r - 0.28 * s * r, 1.95 - 1.15 * s - 0.35 * r],
    0,
    701
  );
  const invNoisy = integrateRK4Trajectory(
    [2.8, 0.3],
    280,
    0.03,
    ([s, r]) => [-0.55 * s + 1.4 * r - 0.28 * s * r, 1.95 - 1.15 * s - 0.35 * r],
    0.1 * calcStd(cleanInv),
    701
  );
  const resInv = engine.fitAndSimulateSindy({
    trajectory: invNoisy,
    samples: 280,
    dim: 2,
    dt: 0.03,
    polyOrder: 2,
    includeTrig: false,
    threshold: 0.12,
    smoothPasses: 3,
  });
  assert.equal(resInv.activeTerms, 6);
  assert.ok(resInv.meanR2 >= 0.92, `Efecto Látigo con 10% ruido R²=${resInv.meanR2}`);
  assert.equal(resInv.telemetry.scratchUsedBytes, 0);

  // 3) Lorenz 3D con 10% de ruido
  const cleanLorenz = integrateRK4Trajectory(
    [-8.0, 8.0, 27.0],
    420,
    0.015,
    ([x, y, z]) => [10.0 * (y - x), x * (28.0 - z) - y, x * y - (8 / 3) * z],
    0,
    404
  );
  const lorenzNoisy = integrateRK4Trajectory(
    [-8.0, 8.0, 27.0],
    420,
    0.015,
    ([x, y, z]) => [10.0 * (y - x), x * (28.0 - z) - y, x * y - (8 / 3) * z],
    0.1 * calcStd(cleanLorenz),
    404
  );
  const resLorenz = engine.fitAndSimulateSindy({
    trajectory: lorenzNoisy,
    samples: 420,
    dim: 3,
    dt: 0.015,
    polyOrder: 2,
    includeTrig: false,
    threshold: 0.25,
    smoothPasses: 3,
  });
  assert.equal(resLorenz.activeTerms, 7);
  assert.ok(resLorenz.meanR2 >= 0.97, `Lorenz 10% ruido R²=${resLorenz.meanR2}`);
  assert.equal(resLorenz.telemetry.scratchUsedBytes, 0);
});

test('04 · SINDy Ensemble E-SINDy: elimina términos espurios con 16–18% de ruido extremo', async () => {
  const engine = await createWasmEngine();
  const calcStd = (arr) => {
    let mean = 0;
    for (let i = 0; i < arr.length; i++) mean += arr[i];
    mean /= arr.length;
    let v = 0;
    for (let i = 0; i < arr.length; i++) {
      const d = arr[i] - mean;
      v += d * d;
    }
    return Math.sqrt(v / arr.length);
  };

  // 1) Oscilador amortiguado con 18% de ruido relativo y biblioteca cúbica (10 términos por var)
  const cleanOsc = integrateRK4Trajectory(
    [2.0, 0.0],
    320,
    0.025,
    ([x, v]) => [v, -2.0 * x - 0.35 * v],
    0,
    808
  );
  const noisyOsc = integrateRK4Trajectory(
    [2.0, 0.0],
    320,
    0.025,
    ([x, v]) => [v, -2.0 * x - 0.35 * v],
    0.18 * calcStd(cleanOsc),
    808
  );
  const resOsc = engine.fitAndSimulateSindy({
    trajectory: noisyOsc,
    samples: 320,
    dim: 2,
    dt: 0.025,
    polyOrder: 3,
    includeTrig: false,
    threshold: 0.14,
    smoothPasses: 4,
    minInclusionProb: 0.65,
  });
  assert.equal(resOsc.activeTerms, 3, `Se esperaban 3 términos reales sin espurios, obtenidos=${resOsc.activeTerms}`);
  assert.ok(resOsc.meanR2 >= 0.9, `Oscilador 18% ruido R²=${resOsc.meanR2}`);
  assert.ok(resOsc.inclusionProbs[2 * 2 + 0] >= 0.85);
  assert.ok(resOsc.inclusionProbs[1 * 2 + 1] >= 0.85);
  assert.equal(resOsc.xi[6 * 2 + 1], 0, 'El término espurio x³ debe podarse a 0');
  assert.equal(resOsc.telemetry.scratchUsedBytes, 0);

  // 2) Congestión AGV / Sorter con 16% de ruido relativo
  const cleanAgv = integrateRK4Trajectory(
    [2.5, 0.2],
    360,
    0.025,
    ([q, v]) => [v, -1.2 * q + 0.9 * v - 0.9 * q * q * v],
    0,
    703
  );
  const noisyAgv = integrateRK4Trajectory(
    [2.5, 0.2],
    360,
    0.025,
    ([q, v]) => [v, -1.2 * q + 0.9 * v - 0.9 * q * q * v],
    0.16 * calcStd(cleanAgv),
    703
  );
  const resAgv = engine.fitAndSimulateSindy({
    trajectory: noisyAgv,
    samples: 360,
    dim: 2,
    dt: 0.025,
    polyOrder: 3,
    includeTrig: false,
    threshold: 0.15,
    smoothPasses: 4,
    minInclusionProb: 0.65,
  });
  assert.equal(resAgv.activeTerms, 4, `AGV con 16% ruido activos=${resAgv.activeTerms}`);
  assert.ok(resAgv.meanR2 >= 0.9, `AGV con 16% ruido R²=${resAgv.meanR2}`);
  assert.equal(resAgv.telemetry.scratchUsedBytes, 0);
});



