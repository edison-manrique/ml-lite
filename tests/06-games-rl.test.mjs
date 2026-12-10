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

function findAllWins(board, player) {
  const wins = [];
  const tmp = [...board];
  for (let i = 0; i < 9; i++) {
    if (tmp[i] !== 0) continue;
    tmp[i] = player;
    if (checkMichi(tmp).winner === player) wins.push(i);
    tmp[i] = 0;
  }
  return wins;
}

function encodeBoard27(board) {
  const vec = new Float32Array(27);
  for (let i = 0; i < 9; i++) {
    if (board[i] === 1) vec[i] = 1;
    else if (board[i] === -1) vec[9 + i] = 1;
    else vec[18 + i] = 1;
  }
  return vec;
}

function rotateBoard90(b) {
  return [b[6], b[3], b[0], b[7], b[4], b[1], b[8], b[5], b[2]];
}

test('06 · RL Juegos: Michi Q-Network [27→96→64→9] detecta remate inmediato antes que defender', async () => {
  const engine = await createWasmEngine();
  engine.buildModel([27, 96, 64, 9], ActivationKind.SiLU, TaskKind.Regression, 91);

  const chooseMove = (board) => {
    const q = engine.predictBatch(encodeBoard27(board), 1, 9);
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

  // Enumerar todos los tableros tácticos con remate simultáneo a amenaza rival
  const seen = new Set();
  const bothWinAndBlock = [];
  const blockOnly = [];
  const dfs = (b, turn) => {
    const key = `${b.join(',')}:${turn}`;
    if (seen.has(key)) return;
    seen.add(key);
    const st = checkMichi(b);
    if (st.winner !== null || st.isDraw) return;
    if (turn === 1) {
      const w1 = findAllWins(b, 1);
      const w2 = findAllWins(b, -1);
      if (w1.length > 0 && w2.length > 0) bothWinAndBlock.push({ b: [...b], wins: w1, threats: w2 });
      else if (w1.length === 0 && w2.length === 1) blockOnly.push({ b: [...b], threat: w2[0] });
    }
    for (let i = 0; i < 9; i++) {
      if (b[i] === 0) {
        b[i] = turn;
        dfs(b, -turn);
        b[i] = 0;
      }
    }
  };
  dfs(new Array(9).fill(0), 1);
  dfs(new Array(9).fill(0), -1);

  const rng = seededPrng(9101);
  const replayBoards = [];
  const replayKeys = new Set();

  const addRotations = (board) => {
    let cur = [...board];
    for (let r = 0; r < 4; r++) {
      const key = cur.join(',');
      if (!replayKeys.has(key) && replayBoards.length < 4200) {
        replayBoards.push([...cur]);
        replayKeys.add(key);
      }
      cur = rotateBoard90(cur);
    }
  };

  for (let round = 0; round < 3; round++) {
    const eps = Math.max(0.2, 0.82 - round * 0.14);
    for (let ep = 0; ep < 320; ep++) {
      const b = new Array(9).fill(0);
      if (ep % 2 === 1) {
        const pre = 1 + Math.floor(rng() * 6);
        let t = ep % 4 === 1 ? 1 : -1;
        for (let k = 0; k < pre; k++) {
          const leg = [];
          for (let i = 0; i < 9; i++) if (b[i] === 0) leg.push(i);
          if (leg.length === 0 || checkMichi(b).winner !== null) break;
          b[leg[Math.floor(rng() * leg.length)]] = t;
          t = -t;
        }
        const preSt = checkMichi(b);
        if (preSt.winner !== null || preSt.isDraw) continue;
      }
      for (let ply = 0; ply < 9; ply++) {
        const leg = [];
        for (let i = 0; i < 9; i++) if (b[i] === 0) leg.push(i);
        if (leg.length === 0) break;
        addRotations(b);
        const act = rng() < eps ? leg[Math.floor(rng() * leg.length)] : chooseMove(b);
        b[act] = 1;
        const st1 = checkMichi(b);
        if (st1.winner !== null || st1.isDraw) break;
        const leg2 = [];
        for (let i = 0; i < 9; i++) if (b[i] === 0) leg2.push(i);
        if (leg2.length === 0) break;
        const ow = findAllWins(b, -1)[0] ?? -1;
        const ob = findAllWins(b, 1)[0] ?? -1;
        const oact = ep % 3 !== 0 && ow >= 0 ? ow : ep % 3 !== 0 && ob >= 0 && rng() < 0.5 ? ob : leg2[Math.floor(rng() * leg2.length)];
        b[oact] = -1;
        const st2 = checkMichi(b);
        if (st2.winner !== null || st2.isDraw) break;
      }
    }

    const totalR = replayBoards.length;
    const curAll = new Float32Array(totalR * 9);
    for (let off = 0; off < totalR; off += 1000) {
      const ch = Math.min(1000, totalR - off);
      const inp = new Float32Array(ch * 27);
      for (let j = 0; j < ch; j++) inp.set(encodeBoard27(replayBoards[off + j]), j * 27);
      curAll.set(engine.predictBatch(inp, ch, 9), off * 9);
    }

    const scored = [];
    for (let i = 0; i < totalR; i++) {
      const b = replayBoards[i];
      const wins = findAllWins(b, 1);
      const threats = findAllWins(b, -1);
      let bm = -1;
      let bq = -Infinity;
      let sq = -Infinity;
      for (let a = 0; a < 9; a++) {
        if (b[a] === 0) {
          const q = curAll[i * 9 + a];
          if (q > bq) {
            sq = bq;
            bq = q;
            bm = a;
          } else if (q > sq) sq = q;
        }
      }
      let prio = rng() * 0.45;
      if (wins.length > 0 && !wins.includes(bm)) prio += 4.0;
      else if (wins.length === 0 && threats.length === 1 && bm !== threats[0]) prio += 3.5;
      else if (wins.length > 0 && bq - sq < 0.22) prio += 2.0;
      else if (wins.length > 0 && threats.length > 0) prio += 1.2;
      scored.push({ b, prio });
    }
    scored.sort((a, b) => b.prio - a.prio);

    const N = Math.min(totalR, 1920);
    const sel = scored.slice(0, N).map((s) => s.b);
    for (let i = sel.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const t = sel[i];
      sel[i] = sel[j];
      sel[j] = t;
    }

    const afterStates = [];
    const afterMeta = [];
    for (let i = 0; i < N; i++) {
      const b = sel[i];
      const row = new Array(9);
      for (let a = 0; a < 9; a++) {
        if (b[a] !== 0) {
          row[a] = { fixed: -1.0 };
          continue;
        }
        const b1 = [...b];
        b1[a] = 1;
        const s1 = checkMichi(b1);
        if (s1.winner === 1) {
          row[a] = { fixed: 1.0 };
          continue;
        }
        if (s1.isDraw) {
          row[a] = { fixed: 0.1 };
          continue;
        }
        if (findAllWins(b1, -1).length > 0) {
          row[a] = { fixed: -0.95 };
          continue;
        }
        const start = afterStates.length;
        for (let o = 0; o < 9; o++) {
          if (b1[o] === 0) {
            const b2 = [...b1];
            b2[o] = -1;
            const s2 = checkMichi(b2);
            if (!s2.isDraw && s2.winner === null) afterStates.push({ draw: false, b2 });
            else afterStates.push({ draw: true });
          }
        }
        row[a] = { fixed: null, start, end: afterStates.length };
      }
      afterMeta.push(row);
    }

    const validList = [];
    const validIdxMap = new Int32Array(afterStates.length).fill(-1);
    for (let k = 0; k < afterStates.length; k++) {
      if (!afterStates[k].draw) {
        validIdxMap[k] = validList.length;
        validList.push(afterStates[k].b2);
      }
    }
    const b2MaxQ = new Float32Array(validList.length);
    for (let off = 0; off < validList.length; off += 1000) {
      const ch = Math.min(1000, validList.length - off);
      const inp = new Float32Array(ch * 27);
      for (let j = 0; j < ch; j++) inp.set(encodeBoard27(validList[off + j]), j * 27);
      const out = engine.predictBatch(inp, ch, 9);
      for (let j = 0; j < ch; j++) {
        const bb = validList[off + j];
        let mx = -Infinity;
        for (let c = 0; c < 9; c++) if (bb[c] === 0 && out[j * 9 + c] > mx) mx = out[j * 9 + c];
        b2MaxQ[off + j] = Number.isFinite(mx) ? mx : 0;
      }
    }

    const batchX = new Float32Array(N * 27);
    const batchY = new Float32Array(N * 9);
    for (let i = 0; i < N; i++) {
      batchX.set(encodeBoard27(sel[i]), i * 27);
      const row = afterMeta[i];
      for (let a = 0; a < 9; a++) {
        const m = row[a];
        if (m.fixed !== null) batchY[i * 9 + a] = m.fixed;
        else {
          let mv = Infinity;
          for (let k = m.start; k < m.end; k++) {
            const v = afterStates[k].draw ? 0.1 : 0.65 * b2MaxQ[validIdxMap[k]];
            if (v < mv) mv = v;
          }
          batchY[i * 9 + a] = Math.max(-0.95, Math.min(0.65, mv));
        }
      }
    }

    const lr = 0.007 / (1 + 0.12 * round);
    const half = N > 1024 ? Math.ceil(N / 2) : N;
    for (let off = 0; off < N; off += half) {
      const ch = Math.min(half, N - off);
      engine.loadContinuousBatch(batchX.subarray(off * 27, (off + ch) * 27), batchY.subarray(off * 9, (off + ch) * 9), ch);
      const stats = engine.trainMiniBatch(20, 32, lr, 1e-4);
      assert.equal(stats.telemetry.scratchUsedBytes, 0);
    }
  }

  let bothWinHits = 0;
  for (const s of bothWinAndBlock) {
    if (s.wins.includes(chooseMove(s.b))) bothWinHits++;
  }
  const bothWinPct = (bothWinHits / bothWinAndBlock.length) * 100;

  let blockHits = 0;
  for (const s of blockOnly) {
    if (chooseMove(s.b) === s.threat) blockHits++;
  }
  const blockPct = (blockHits / blockOnly.length) * 100;

  assert.ok(
    bothWinPct >= 97,
    `Michi prefirió defender en lugar de ganar inmediatamente: remates=${bothWinPct.toFixed(1)}%`
  );
  assert.ok(blockPct >= 90, `Precisión defensiva insuficiente: ${blockPct.toFixed(1)}%`);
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
