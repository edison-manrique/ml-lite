import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ActivationKind,
  createWasmEngine,
  seededPrng,
  TaskKind,
} from './helpers/wasmHarness.mjs';

const WIN_LINES = [
  [0, 1, 2],
  [3, 4, 5],
  [6, 7, 8],
  [0, 3, 6],
  [1, 4, 7],
  [2, 5, 8],
  [0, 4, 8],
  [2, 4, 6],
];

function checkMichi(board) {
  for (const [a, b, c] of WIN_LINES) {
    const v = board[a];
    if (v !== 0 && v === board[b] && v === board[c]) {
      return { winner: v, isDraw: false };
    }
  }
  return { winner: null, isDraw: !board.some((c) => c === 0) };
}

function findImmediateWin(board, player) {
  const tmp = [...board];
  for (let i = 0; i < 9; i++) {
    if (tmp[i] !== 0) continue;
    tmp[i] = player;
    if (checkMichi(tmp).winner === player) return i;
    tmp[i] = 0;
  }
  return -1;
}

test('06 · RL Juegos: Michi Q-Network [9→36→24→9] mejora tasa de victorias/no-derrota sin fugas', async () => {
  const engine = await createWasmEngine();
  engine.buildModel([9, 36, 24, 9], ActivationKind.SiLU, TaskKind.Regression, 91);

  const chooseMove = (board) => {
    const vec = Float32Array.from(board);
    const q = engine.predictBatch(vec, 1, 9);
    let best = -1;
    let bestQ = -Infinity;
    for (let i = 0; i < 9; i++) {
      if (board[i] === 0 && q[i] > bestQ) {
        bestQ = q[i];
        best = i;
      }
    }
    return best;
  };

  const evalVsRandom = (games = 40) => {
    const rng = seededPrng(4049);
    let wins = 0;
    let draws = 0;
    for (let g = 0; g < games; g++) {
      const b = new Array(9).fill(0);
      let turn = g % 2 === 0 ? 1 : -1;
      for (let ply = 0; ply < 9; ply++) {
        const legal = [];
        for (let i = 0; i < 9; i++) if (b[i] === 0) legal.push(i);
        if (legal.length === 0) break;
        if (turn === 1) {
          b[chooseMove(b)] = 1;
        } else {
          b[legal[Math.floor(rng() * legal.length)]] = -1;
        }
        const st = checkMichi(b);
        if (st.winner === 1) {
          wins++;
          break;
        }
        if (st.winner === -1) break;
        if (st.isDraw) {
          draws++;
          break;
        }
        turn = turn === 1 ? -1 : 1;
      }
    }
    return ((wins + draws) / games) * 100;
  };

  const baselineNonLoss = evalVsRandom(40);

  const rng = seededPrng(9101);
  const maxReplay = 512;
  const replayX = new Float32Array(maxReplay * 9);
  const replayY = new Float32Array(maxReplay * 9);
  let rCount = 0;
  let rWrite = 0;

  for (let round = 0; round < 3; round++) {
    const transitions = [];
    const eps = Math.max(0.15, 0.5 - round * 0.14);
    for (let ep = 0; ep < 140; ep++) {
      const b = new Array(9).fill(0);
      let turn = ep % 2 === 0 ? 1 : -1;
      let pendingState = null;
      let pendingAction = -1;
      for (let ply = 0; ply < 9; ply++) {
        const legal = [];
        for (let i = 0; i < 9; i++) if (b[i] === 0) legal.push(i);
        if (legal.length === 0) break;
        if (turn === 1) {
          const sv = Float32Array.from(b);
          let act = -1;
          if (rng() < eps) {
            const w = findImmediateWin(b, 1);
            const blk = findImmediateWin(b, -1);
            act = rng() < 0.4 && (w >= 0 || blk >= 0) ? (w >= 0 ? w : blk) : legal[Math.floor(rng() * legal.length)];
          } else {
            act = chooseMove(b);
          }
          if (pendingState !== null) {
            transitions.push({ state: pendingState, action: pendingAction, reward: 0, nextState: sv, nextBoard: [...b] });
          }
          b[act] = 1;
          const st = checkMichi(b);
          if (st.winner === 1) {
            transitions.push({ state: sv, action: act, reward: 1, nextState: null, nextBoard: null });
            pendingState = null;
            break;
          } else if (st.isDraw) {
            transitions.push({ state: sv, action: act, reward: 0.25, nextState: null, nextBoard: null });
            pendingState = null;
            break;
          }
          pendingState = sv;
          pendingAction = act;
        } else {
          const w = findImmediateWin(b, -1);
          const blk = findImmediateWin(b, 1);
          const oppAct = ep % 3 !== 0 && w >= 0 ? w : ep % 3 !== 0 && blk >= 0 ? blk : legal[Math.floor(rng() * legal.length)];
          b[oppAct] = -1;
          const st = checkMichi(b);
          if (st.winner === -1) {
            if (pendingState !== null) transitions.push({ state: pendingState, action: pendingAction, reward: -1, nextState: null, nextBoard: null });
            break;
          } else if (st.isDraw) {
            if (pendingState !== null) transitions.push({ state: pendingState, action: pendingAction, reward: 0.25, nextState: null, nextBoard: null });
            break;
          }
        }
        turn = turn === 1 ? -1 : 1;
      }
    }

    const cnt = Math.min(transitions.length, 400);
    const curB = new Float32Array(cnt * 9);
    const nextB = new Float32Array(cnt * 9);
    for (let i = 0; i < cnt; i++) {
      curB.set(transitions[i].state, i * 9);
      if (transitions[i].nextState) nextB.set(transitions[i].nextState, i * 9);
    }
    const curQ = new Float32Array(engine.predictBatch(curB, cnt, 9));
    const nextQ = new Float32Array(engine.predictBatch(nextB, cnt, 9));
    for (let i = 0; i < cnt; i++) {
      const tr = transitions[i];
      const target = new Float32Array(9);
      for (let c = 0; c < 9; c++) target[c] = tr.state[c] !== 0 ? -0.95 : curQ[i * 9 + c];
      let td = tr.reward;
      if (tr.nextState && tr.nextBoard) {
        let mx = -Infinity;
        for (let c = 0; c < 9; c++) if (tr.nextBoard[c] === 0 && nextQ[i * 9 + c] > mx) mx = nextQ[i * 9 + c];
        if (Number.isFinite(mx)) td = tr.reward + 0.9 * mx;
      }
      target[tr.action] = Math.max(-1, Math.min(1, td));
      replayX.set(tr.state, rWrite * 9);
      replayY.set(target, rWrite * 9);
      rWrite = (rWrite + 1) % maxReplay;
      if (rCount < maxReplay) rCount++;
    }

    engine.loadContinuousBatch(replayX.subarray(0, rCount * 9), replayY.subarray(0, rCount * 9), rCount);
    const stats = engine.trainMiniBatch(12, 32, 0.012, 1e-4);
    assert.equal(stats.telemetry.scratchUsedBytes, 0);
  }

  const trainedNonLoss = evalVsRandom(40);
  assert.ok(
    trainedNonLoss >= Math.max(70, baselineNonLoss + 10),
    `Michi debía mejorar claramente: base=${baselineNonLoss}%, entrenado=${trainedNonLoss}%`
  );
  assert.equal(engine.getTelemetry().scratchUsedBytes, 0);
});

test('06 · RL Juegos: Piedra, Papel o Tijera [12→24→16→3] aprende patrón secuencial cíclico', async () => {
  const engine = await createWasmEngine();
  engine.buildModel([12, 24, 16, 3], ActivationKind.SiLU, TaskKind.Classification, 77);

  const histX = new Float32Array(128 * 12);
  const histY = new Int32Array(128);
  let count = 0;
  let lastOpp = [0, 1, 2];
  let lastAi = 0;
  let oppPrev = 0;

  let lateWins = 0;
  let lateDecisive = 0;

  for (let r = 0; r < 54; r++) {
    const ctx = new Float32Array(12);
    ctx[lastOpp[0]] = 1;
    ctx[3 + lastOpp[1]] = 1;
    ctx[6 + lastOpp[2]] = 1;
    ctx[9 + lastAi] = 1;

    const probs = engine.predictBatch(ctx, 1, 3);
    let pred = 0;
    if (probs[1] > probs[pred]) pred = 1;
    if (probs[2] > probs[pred]) pred = 2;
    const aiMove = (pred + 1) % 3;

    // Bot cíclico predecible: 0 -> 1 -> 2 -> 0
    const botMove = (oppPrev + 1) % 3;
    if (r >= 24 && botMove !== aiMove) {
      lateDecisive++;
      if ((botMove + 1) % 3 === aiMove) lateWins++;
    }

    histX.set(ctx, count * 12);
    histY[count] = botMove;
    count++;

    oppPrev = botMove;
    lastOpp = [botMove, lastOpp[0], lastOpp[1]];
    lastAi = aiMove;

    engine.loadClassificationBatch(histX.subarray(0, count * 12), histY.subarray(0, count), count);
    const stats = engine.trainMiniBatch(6, Math.min(16, count), 0.024, 1e-4);
    assert.equal(stats.telemetry.scratchUsedBytes, 0);
  }

  const winPct = lateDecisive > 0 ? (lateWins / lateDecisive) * 100 : 100;
  assert.ok(winPct >= 80, `Tasa de victoria en rondas tardías insuficiente: ${winPct.toFixed(1)}%`);
});

test('06 · RL Juegos: Pista de Carreras [6→24→16→2] aprende conducción LiDAR sin chocar', async () => {
  const engine = await createWasmEngine();
  engine.buildModel([6, 24, 16, 2], ActivationKind.Tanh, TaskKind.Regression, 307);

  // Óvalo simple centrado en (320, 190) con rx=225, ry=122, ancho medio=40
  const N = 120;
  const wps = [];
  for (let i = 0; i < N; i++) {
    const t = (i / N) * Math.PI * 2;
    wps.push({ x: 320 + 225 * Math.cos(t), y: 190 + 122 * Math.sin(t) });
  }
  const closestInfo = (x, y) => {
    let bestD2 = Infinity;
    let bestIdx = 0;
    for (let i = 0; i < N; i++) {
      const dx = x - wps[i].x;
      const dy = y - wps[i].y;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = i;
      }
    }
    return { dist: Math.sqrt(bestD2), idx: bestIdx };
  };
  const SENSOR_ANGLES = [-1.05, -0.52, 0, 0.52, 1.05];
  const castSensors = (x, y, heading) => {
    const d = new Float32Array(5);
    for (let s = 0; s < 5; s++) {
      const ang = heading + SENSOR_ANGLES[s];
      let hit = 165;
      for (let r = 8; r <= 165; r += 8) {
        if (closestInfo(x + Math.cos(ang) * r, y + Math.sin(ang) * r).dist > 40) {
          hit = r;
          break;
        }
      }
      d[s] = hit / 165;
    }
    return d;
  };

  const replayX = new Float32Array(512 * 6);
  const replayY = new Float32Array(512 * 2);
  let rCount = 0;
  let rWrite = 0;

  for (let ep = 0; ep < 14; ep++) {
    let x = wps[0].x;
    let y = wps[0].y;
    let heading = Math.PI / 2;
    let speed = 2.0;

    for (let step = 0; step < 180; step++) {
      const sens = castSensors(x, y, heading);
      const feat = Float32Array.from([sens[0], sens[1], sens[2], sens[3], sens[4], speed / 4.8]);
      const safeSteer = Math.max(-1, Math.min(1, (sens[3] - sens[1]) * 1.9 + (sens[4] - sens[0]) * 0.9));
      const safeThrot = Math.max(-0.2, Math.min(1, sens[2] * 1.4 - Math.abs(safeSteer) * 0.6));

      replayX.set(feat, rWrite * 6);
      replayY[rWrite * 2] = safeSteer;
      replayY[rWrite * 2 + 1] = safeThrot;
      rWrite = (rWrite + 1) % 512;
      if (rCount < 512) rCount++;

      const pred = engine.predictBatch(feat, 1, 2);
      const g = Math.max(0.1, 0.55 - ep * 0.03);
      const steer = pred[0] * (1 - g) + safeSteer * g;
      const throt = pred[1] * (1 - g) + safeThrot * g;

      speed = Math.max(1.2, Math.min(4.8, speed * 0.86 + (1.3 + ((throt + 1) * 0.5) * 3.5) * 0.14));
      heading += steer * 0.115;
      x += Math.cos(heading) * speed;
      y += Math.sin(heading) * speed;
      if (closestInfo(x, y).dist > 36) break;
    }

    engine.loadContinuousBatch(replayX.subarray(0, rCount * 6), replayY.subarray(0, rCount * 2), rCount);
    const st = engine.trainMiniBatch(18, Math.min(32, rCount), 0.015, 1e-4);
    assert.equal(st.telemetry.scratchUsedBytes, 0);
  }

  // Evaluación pura 100% política WASM sin asistencia
  let x = wps[0].x;
  let y = wps[0].y;
  let heading = Math.PI / 2;
  let speed = 2.0;
  let stepsSurvived = 0;
  for (let step = 0; step < 180; step++) {
    const sens = castSensors(x, y, heading);
    const feat = Float32Array.from([sens[0], sens[1], sens[2], sens[3], sens[4], speed / 4.8]);
    const pred = engine.predictBatch(feat, 1, 2);
    const steer = Math.max(-1, Math.min(1, pred[0]));
    const throt = Math.max(-1, Math.min(1, pred[1]));
    speed = Math.max(1.2, Math.min(4.8, speed * 0.86 + (1.3 + ((throt + 1) * 0.5) * 3.5) * 0.14));
    heading += steer * 0.115;
    x += Math.cos(heading) * speed;
    y += Math.sin(heading) * speed;
    if (closestInfo(x, y).dist > 36) break;
    stepsSurvived++;
  }

  assert.ok(stepsSurvived >= 90, `El piloto autónomo sobrevivió pocos pasos sin chocar: ${stepsSurvived}`);
  assert.equal(engine.getTelemetry().scratchUsedBytes, 0);
});
