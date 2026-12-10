import { ArenaAIEngine } from './aiEngine';
import { ActivationKind, TaskKind, type NetworkStats } from './types';

// ============================================================================
// 1. MICHI (TIC-TAC-TOE) — Q-LEARNING EN MEMORIA LINEAL WASM
// ============================================================================

export type MichiCell = -1 | 0 | 1; // 1 = Red Neuronal WASM ('O'), -1 = Rival ('X')

export interface MichiEvalStats {
  episodes: number;
  loss: number;
  winRatePct: number;
  nonLossRatePct: number;
}

const WIN_LINES: ReadonlyArray<[number, number, number]> = [
  [0, 1, 2],
  [3, 4, 5],
  [6, 7, 8],
  [0, 3, 6],
  [1, 4, 7],
  [2, 5, 8],
  [0, 4, 8],
  [2, 4, 6],
];

export function checkMichiState(board: ReadonlyArray<MichiCell>): {
  winner: MichiCell | null;
  isDraw: boolean;
  line: [number, number, number] | null;
} {
  for (let i = 0; i < WIN_LINES.length; i++) {
    const [a, b, c] = WIN_LINES[i];
    const v = board[a];
    if (v !== 0 && v === board[b] && v === board[c]) {
      return { winner: v, isDraw: false, line: [a, b, c] };
    }
  }
  const hasEmpty = board.some((c) => c === 0);
  return { winner: null, isDraw: !hasEmpty, line: null };
}

function getLegalCells(board: ReadonlyArray<MichiCell>): number[] {
  const out: number[] = [];
  for (let i = 0; i < 9; i++) {
    if (board[i] === 0) out.push(i);
  }
  return out;
}

function findImmediateWinningMove(board: ReadonlyArray<MichiCell>, player: -1 | 1): number {
  const tmp = [...board];
  for (let i = 0; i < 9; i++) {
    if (tmp[i] !== 0) continue;
    tmp[i] = player;
    if (checkMichiState(tmp).winner === player) return i;
    tmp[i] = 0;
  }
  return -1;
}

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) % 100000) / 100000;
  };
}

export class MichiLearningAgent {
  private readonly engine: ArenaAIEngine;
  private readonly maxReplay = 512;
  private readonly replayStates = new Float32Array(512 * 9);
  private readonly replayTargets = new Float32Array(512 * 9);
  private replayCount = 0;
  private replayWriteIdx = 0;
  private totalEpisodes = 0;
  private rand = createRng(9101);

  constructor(engine: ArenaAIEngine) {
    this.engine = engine;
  }

  resetModel(seed = 91): MichiEvalStats {
    this.engine.buildModel([9, 36, 24, 9], ActivationKind.SiLU, TaskKind.Regression, seed);
    this.replayCount = 0;
    this.replayWriteIdx = 0;
    this.totalEpisodes = 0;
    this.rand = createRng(9101);
    const evalRes = this.evaluateVsRandom(50);
    return {
      episodes: 0,
      loss: 0.25,
      winRatePct: evalRes.winRatePct,
      nonLossRatePct: evalRes.nonLossRatePct,
    };
  }

  private encodePerspective(board: ReadonlyArray<MichiCell>, perspective: 1 | -1): Float32Array {
    const vec = new Float32Array(9);
    for (let i = 0; i < 9; i++) vec[i] = board[i] * perspective;
    return vec;
  }

  chooseMove(
    board: ReadonlyArray<MichiCell>,
    perspective: 1 | -1 = 1
  ): { move: number; qValues: number[] } {
    const vec = this.encodePerspective(board, perspective);
    const out = this.engine.predictBatch(vec, 1, 9);
    const qValues: number[] = [];
    let bestMove = -1;
    let bestQ = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < 9; i++) {
      const q = out[i];
      qValues.push(q);
      if (board[i] === 0 && q > bestQ) {
        bestQ = q;
        bestMove = i;
      }
    }
    return { move: bestMove, qValues };
  }

  private pushReplay(stateVec: Float32Array, targetVec: Float32Array): void {
    const off = this.replayWriteIdx * 9;
    this.replayStates.set(stateVec, off);
    this.replayTargets.set(targetVec, off);
    this.replayWriteIdx = (this.replayWriteIdx + 1) % this.maxReplay;
    if (this.replayCount < this.maxReplay) this.replayCount++;
  }

  trainEpisodes(episodes = 160): { evalStats: MichiEvalStats; trainStats: NetworkStats } {
    const batchTransitions: Array<{
      state: Float32Array;
      action: number;
      reward: number;
      nextState: Float32Array | null;
      nextBoard: MichiCell[] | null;
    }> = [];

    const eps = Math.max(0.12, 0.55 - this.totalEpisodes / 900);

    for (let ep = 0; ep < episodes; ep++) {
      const board: MichiCell[] = [0, 0, 0, 0, 0, 0, 0, 0, 0];
      let turn: 1 | -1 = ep % 2 === 0 ? 1 : -1;
      const smartOpp = ep % 3 !== 0;

      // Mantener registro del último movimiento de la red para respaldo TD terminal
      let pendingState: Float32Array | null = null;
      let pendingAction = -1;

      for (let ply = 0; ply < 9; ply++) {
        const legal = getLegalCells(board);
        if (legal.length === 0) break;

        if (turn === 1) {
          const stateVec = this.encodePerspective(board, 1);
          let action = -1;
          if (this.rand() < eps) {
            // Exploración guiada 35% hacia táctica inmediata / 65% uniforme
            if (this.rand() < 0.35) {
              const winM = findImmediateWinningMove(board, 1);
              const blkM = findImmediateWinningMove(board, -1);
              action = winM >= 0 ? winM : blkM >= 0 ? blkM : legal[Math.floor(this.rand() * legal.length)];
            } else {
              action = legal[Math.floor(this.rand() * legal.length)];
            }
          } else {
            action = this.chooseMove(board, 1).move;
          }

          if (pendingState !== null && pendingAction >= 0) {
            batchTransitions.push({
              state: pendingState,
              action: pendingAction,
              reward: 0.0,
              nextState: stateVec,
              nextBoard: [...board],
            });
          }

          board[action] = 1;
          const res = checkMichiState(board);
          if (res.winner === 1) {
            batchTransitions.push({
              state: stateVec,
              action,
              reward: 1.0,
              nextState: null,
              nextBoard: null,
            });
            pendingState = null;
            break;
          } else if (res.isDraw) {
            batchTransitions.push({
              state: stateVec,
              action,
              reward: 0.25,
              nextState: null,
              nextBoard: null,
            });
            pendingState = null;
            break;
          } else {
            pendingState = stateVec;
            pendingAction = action;
          }
        } else {
          let oppAction = -1;
          if (smartOpp) {
            const w = findImmediateWinningMove(board, -1);
            const b = findImmediateWinningMove(board, 1);
            if (w >= 0) oppAction = w;
            else if (b >= 0 && this.rand() < 0.85) oppAction = b;
            else oppAction = legal[Math.floor(this.rand() * legal.length)];
          } else {
            oppAction = legal[Math.floor(this.rand() * legal.length)];
          }
          board[oppAction] = -1;
          const res = checkMichiState(board);
          if (res.winner === -1) {
            if (pendingState !== null && pendingAction >= 0) {
              batchTransitions.push({
                state: pendingState,
                action: pendingAction,
                reward: -1.0,
                nextState: null,
                nextBoard: null,
              });
              pendingState = null;
            }
            break;
          } else if (res.isDraw) {
            if (pendingState !== null && pendingAction >= 0) {
              batchTransitions.push({
                state: pendingState,
                action: pendingAction,
                reward: 0.25,
                nextState: null,
                nextBoard: null,
              });
              pendingState = null;
            }
            break;
          }
        }
        turn = turn === 1 ? -1 : 1;
      }
    }

    // Calcular objetivos Q con Bellman TD en lotes usando la red actual en WASM
    const count = Math.min(batchTransitions.length, 480);
    if (count > 0) {
      const curBatch = new Float32Array(count * 9);
      const nextBatch = new Float32Array(count * 9);
      for (let i = 0; i < count; i++) {
        curBatch.set(batchTransitions[i].state, i * 9);
        if (batchTransitions[i].nextState) {
          nextBatch.set(batchTransitions[i].nextState!, i * 9);
        }
      }

      const curPreds = new Float32Array(this.engine.predictBatch(curBatch, count, 9));
      const nextPreds = new Float32Array(this.engine.predictBatch(nextBatch, count, 9));

      for (let i = 0; i < count; i++) {
        const tr = batchTransitions[i];
        const target = new Float32Array(9);
        for (let c = 0; c < 9; c++) {
          target[c] = tr.state[c] !== 0 ? -0.95 : curPreds[i * 9 + c];
        }

        let tdTarget = tr.reward;
        if (tr.nextState && tr.nextBoard) {
          let maxNext = Number.NEGATIVE_INFINITY;
          for (let c = 0; c < 9; c++) {
            if (tr.nextBoard[c] === 0 && nextPreds[i * 9 + c] > maxNext) {
              maxNext = nextPreds[i * 9 + c];
            }
          }
          if (Number.isFinite(maxNext)) {
            tdTarget = tr.reward + 0.9 * maxNext;
          }
        }
        target[tr.action] = Math.max(-1.0, Math.min(1.0, tdTarget));
        this.pushReplay(tr.state, target);
      }
    }

    this.totalEpisodes += episodes;
    const activeBatch = this.replayCount;
    this.engine.loadContinuousBatch(
      this.replayStates.subarray(0, activeBatch * 9),
      this.replayTargets.subarray(0, activeBatch * 9),
      activeBatch
    );
    const trainStats = this.engine.trainMiniBatch(12, 32, 0.011, 1e-4);
    const evalRes = this.evaluateVsRandom(50);

    return {
      trainStats,
      evalStats: {
        episodes: this.totalEpisodes,
        loss: trainStats.loss,
        winRatePct: evalRes.winRatePct,
        nonLossRatePct: evalRes.nonLossRatePct,
      },
    };
  }

  evaluateVsRandom(games = 50): { winRatePct: number; nonLossRatePct: number } {
    const rng = createRng(4049);
    let wins = 0;
    let draws = 0;

    for (let g = 0; g < games; g++) {
      const board: MichiCell[] = [0, 0, 0, 0, 0, 0, 0, 0, 0];
      let turn: 1 | -1 = g % 2 === 0 ? 1 : -1;

      for (let ply = 0; ply < 9; ply++) {
        const legal = getLegalCells(board);
        if (legal.length === 0) break;
        if (turn === 1) {
          const m = this.chooseMove(board, 1).move;
          board[m] = 1;
        } else {
          const m = legal[Math.floor(rng() * legal.length)];
          board[m] = -1;
        }
        const res = checkMichiState(board);
        if (res.winner === 1) {
          wins++;
          break;
        }
        if (res.winner === -1) {
          break;
        }
        if (res.isDraw) {
          draws++;
          break;
        }
        turn = turn === 1 ? -1 : 1;
      }
    }
    return {
      winRatePct: (wins / games) * 100,
      nonLossRatePct: ((wins + draws) / games) * 100,
    };
  }
}

// ============================================================================
// 2. PIEDRA, PAPEL O TIJERA — PREDICTOR SECUENCIAL ADAPTATIVO EN WASM
// ============================================================================

export type RpsMove = 0 | 1 | 2; // 0 = Piedra, 1 = Papel, 2 = Tijera
export type RpsBotStyle = 'cycle' | 'wsls' | 'biased';

export const RPS_LABELS: ReadonlyArray<string> = ['Piedra', 'Papel', 'Tijera'];

export function counterMove(m: RpsMove): RpsMove {
  return ((m + 1) % 3) as RpsMove;
}

export function judgeRps(human: RpsMove, ai: RpsMove): 'human' | 'ai' | 'draw' {
  if (human === ai) return 'draw';
  if ((human + 1) % 3 === ai) return 'ai';
  return 'human';
}

export class RpsLearningAgent {
  private readonly engine: ArenaAIEngine;
  private readonly maxHistory = 192;
  private readonly histInputs = new Float32Array(192 * 12);
  private readonly histLabels = new Int32Array(192);
  private count = 0;
  private writeIdx = 0;
  private lastOppMoves: [RpsMove, RpsMove, RpsMove] = [0, 1, 2];
  private lastAiMove: RpsMove = 0;

  constructor(engine: ArenaAIEngine) {
    this.engine = engine;
  }

  resetModel(seed = 77): void {
    this.engine.buildModel([12, 24, 16, 3], ActivationKind.SiLU, TaskKind.Classification, seed);
    this.count = 0;
    this.writeIdx = 0;
    this.lastOppMoves = [0, 1, 2];
    this.lastAiMove = 0;
  }

  private encodeContext(): Float32Array {
    const x = new Float32Array(12);
    x[this.lastOppMoves[0]] = 1;
    x[3 + this.lastOppMoves[1]] = 1;
    x[6 + this.lastOppMoves[2]] = 1;
    x[9 + this.lastAiMove] = 1;
    return x;
  }

  predictAndChoose(): {
    aiMove: RpsMove;
    predictedHumanProbs: [number, number, number];
  } {
    const ctx = this.encodeContext();
    const probs = this.engine.predictBatch(ctx, 1, 3);
    const p: [number, number, number] = [probs[0], probs[1], probs[2]];
    let predHuman: RpsMove = 0;
    if (p[1] > p[predHuman]) predHuman = 1;
    if (p[2] > p[predHuman]) predHuman = 2;
    return {
      aiMove: counterMove(predHuman),
      predictedHumanProbs: p,
    };
  }

  observeAndLearn(
    actualHumanMove: RpsMove,
    aiMovePlayed: RpsMove,
    epochs = 5
  ): NetworkStats {
    const ctx = this.encodeContext();
    // Insertar 2 copias de la transición más reciente para adaptación ágil sin olvidar patrón base
    const repeats = this.count < 8 ? 2 : 1;
    for (let r = 0; r < repeats; r++) {
      this.histInputs.set(ctx, this.writeIdx * 12);
      this.histLabels[this.writeIdx] = actualHumanMove;
      this.writeIdx = (this.writeIdx + 1) % this.maxHistory;
      if (this.count < this.maxHistory) this.count++;
    }

    this.lastOppMoves = [actualHumanMove, this.lastOppMoves[0], this.lastOppMoves[1]];
    this.lastAiMove = aiMovePlayed;

    const batchSize = Math.min(this.count, 192);
    this.engine.loadClassificationBatch(
      this.histInputs.subarray(0, batchSize * 12),
      this.histLabels.subarray(0, batchSize),
      batchSize
    );
    return this.engine.trainMiniBatch(epochs, Math.min(16, batchSize), 0.022, 1e-4);
  }

  simulatePatternBot(
    style: RpsBotStyle,
    rounds = 60
  ): {
    aiWins: number;
    humanWins: number;
    draws: number;
    winRateCurve: number[];
    lastStats: NetworkStats | null;
  } {
    const rng = createRng(style === 'cycle' ? 11 : style === 'wsls' ? 22 : 33);
    let oppPrev: RpsMove = 0;
    let lastOutcome: 'human' | 'ai' | 'draw' = 'draw';
    let aiWins = 0;
    let humanWins = 0;
    let draws = 0;
    const winRateCurve: number[] = [];
    let lastStats: NetworkStats | null = null;

    for (let r = 0; r < rounds; r++) {
      const { aiMove } = this.predictAndChoose();
      let botMove: RpsMove = 0;

      if (style === 'cycle') {
        botMove = ((oppPrev + 1) % 3) as RpsMove;
      } else if (style === 'wsls') {
        if (lastOutcome === 'human') {
          botMove = oppPrev; // Si gana, repite
        } else if (lastOutcome === 'ai') {
          botMove = ((oppPrev + 1) % 3) as RpsMove; // Si pierde, cambia +1
        } else {
          botMove = ((oppPrev + 2) % 3) as RpsMove;
        }
      } else {
        const roll = rng();
        botMove = roll < 0.65 ? 0 : roll < 0.85 ? 1 : 2;
      }

      const outcome = judgeRps(botMove, aiMove);
      if (outcome === 'ai') aiWins++;
      else if (outcome === 'human') humanWins++;
      else draws++;

      oppPrev = botMove;
      lastOutcome = outcome;
      lastStats = this.observeAndLearn(botMove, aiMove, 4);

      if ((r + 1) % 5 === 0 || r === rounds - 1) {
        const decisive = Math.max(1, aiWins + humanWins);
        winRateCurve.push((aiWins / decisive) * 100);
      }
    }

    return { aiWins, humanWins, draws, winRateCurve, lastStats };
  }
}

// ============================================================================
// 3. CONDUCCIÓN AUTÓNOMA EN PISTA DE CARRERAS — LIDAR + POLÍTICA NEURONAL WASM
// ============================================================================

export type TrackId = 'oval' | 'chicane';

export interface TrackDefinition {
  id: TrackId;
  label: string;
  halfWidth: number;
  waypoints: ReadonlyArray<{ x: number; y: number; tx: number; ty: number }>;
  startX: number;
  startY: number;
  startHeading: number;
}

export interface CarState {
  x: number;
  y: number;
  heading: number;
  speed: number;
  crashed: boolean;
  progressIdx: number;
  laps: number;
  steps: number;
  sensorDistances: [number, number, number, number, number]; // Normalizado [0, 1]
  sensorEndpoints: Array<{ x: number; y: number }>;
}

const TRACK_W = 640;
const TRACK_H = 380;
const SENSOR_ANGLES = [-1.05, -0.52, 0.0, 0.52, 1.05] as const; // -60°, -30°, 0°, +30°, +60°
const MAX_SENSOR_RANGE = 165;

export function buildTrackDefinition(id: TrackId): TrackDefinition {
  const N = 160;
  const raw: Array<{ x: number; y: number }> = [];
  const cx = TRACK_W * 0.5;
  const cy = TRACK_H * 0.5;

  for (let i = 0; i < N; i++) {
    const t = (i / N) * Math.PI * 2;
    if (id === 'oval') {
      const rx = 225;
      const ry = 122;
      raw.push({
        x: cx + rx * Math.cos(t),
        y: cy + ry * Math.sin(t),
      });
    } else {
      // Circuito técnico con chicanes en rectas superior e inferior
      const rMod = 1 + 0.16 * Math.cos(2 * t) - 0.11 * Math.sin(3 * t);
      const rx = 210 * rMod;
      const ry = 114 * (1 + 0.14 * Math.sin(4 * t));
      raw.push({
        x: cx + rx * Math.cos(t),
        y: cy + ry * Math.sin(t),
      });
    }
  }

  const waypoints = raw.map((p, i) => {
    const prev = raw[(i - 1 + N) % N];
    const next = raw[(i + 1) % N];
    const dx = next.x - prev.x;
    const dy = next.y - prev.y;
    const len = Math.hypot(dx, dy) || 1;
    return { x: p.x, y: p.y, tx: dx / len, ty: dy / len };
  });

  const s = waypoints[0];
  return {
    id,
    label: id === 'oval' ? 'Óvalo de Velocidad' : 'Circuito Técnico S-Chicane',
    halfWidth: id === 'oval' ? 40 : 35,
    waypoints,
    startX: s.x,
    startY: s.y,
    startHeading: Math.atan2(s.ty, s.tx),
  };
}

function closestTrackInfo(
  track: TrackDefinition,
  x: number,
  y: number
): { dist: number; idx: number; lateralSigned: number } {
  const pts = track.waypoints;
  let bestDistSq = Number.POSITIVE_INFINITY;
  let bestIdx = 0;

  for (let i = 0; i < pts.length; i++) {
    const dx = x - pts[i].x;
    const dy = y - pts[i].y;
    const d2 = dx * dx + dy * dy;
    if (d2 < bestDistSq) {
      bestDistSq = d2;
      bestIdx = i;
    }
  }

  const wp = pts[bestIdx];
  const cross = wp.tx * (y - wp.y) - wp.ty * (x - wp.x);
  return {
    dist: Math.sqrt(bestDistSq),
    idx: bestIdx,
    lateralSigned: cross,
  };
}

function castTrackSensors(
  track: TrackDefinition,
  x: number,
  y: number,
  heading: number
): {
  distances: [number, number, number, number, number];
  endpoints: Array<{ x: number; y: number }>;
} {
  const distances: [number, number, number, number, number] = [1, 1, 1, 1, 1];
  const endpoints: Array<{ x: number; y: number }> = [];

  for (let s = 0; s < SENSOR_ANGLES.length; s++) {
    const ang = heading + SENSOR_ANGLES[s];
    const cosA = Math.cos(ang);
    const sinA = Math.sin(ang);
    let hitDist = MAX_SENSOR_RANGE;

    for (let r = 8; r <= MAX_SENSOR_RANGE; r += 7) {
      const px = x + cosA * r;
      const py = y + sinA * r;
      if (closestTrackInfo(track, px, py).dist > track.halfWidth) {
        // Refinar borde por bisección rápida de 3 pasos
        let lo = r - 7;
        let hi = r;
        for (let b = 0; b < 3; b++) {
          const mid = 0.5 * (lo + hi);
          if (closestTrackInfo(track, x + cosA * mid, y + sinA * mid).dist > track.halfWidth) {
            hi = mid;
          } else {
            lo = mid;
          }
        }
        hitDist = 0.5 * (lo + hi);
        break;
      }
    }
    distances[s] = Math.min(1, Math.max(0, hitDist / MAX_SENSOR_RANGE));
    endpoints.push({
      x: x + cosA * hitDist,
      y: y + sinA * hitDist,
    });
  }
  return { distances, endpoints };
}

export class TrackDrivingAgent {
  private readonly engine: ArenaAIEngine;
  private readonly maxReplay = 512;
  private readonly replayInputs = new Float32Array(512 * 6);
  private readonly replayTargets = new Float32Array(512 * 2);
  private replayCount = 0;
  private replayWriteIdx = 0;
  private totalEpisodes = 0;

  constructor(engine: ArenaAIEngine) {
    this.engine = engine;
  }

  resetModel(seed = 307): void {
    this.engine.buildModel([6, 24, 16, 2], ActivationKind.Tanh, TaskKind.Regression, seed);
    this.replayCount = 0;
    this.replayWriteIdx = 0;
    this.totalEpisodes = 0;
  }

  createInitialCar(track: TrackDefinition): CarState {
    const sensors = castTrackSensors(track, track.startX, track.startY, track.startHeading);
    return {
      x: track.startX,
      y: track.startY,
      heading: track.startHeading,
      speed: 2.0,
      crashed: false,
      progressIdx: 0,
      laps: 0,
      steps: 0,
      sensorDistances: sensors.distances,
      sensorEndpoints: sensors.endpoints,
    };
  }

  private encodeCarState(car: CarState): Float32Array {
    return new Float32Array([
      car.sensorDistances[0],
      car.sensorDistances[1],
      car.sensorDistances[2],
      car.sensorDistances[3],
      car.sensorDistances[4],
      Math.min(1, car.speed / 4.8),
    ]);
  }

  predictControl(car: CarState): { steer: number; throttle: number } {
    const out = this.engine.predictBatch(this.encodeCarState(car), 1, 2);
    return {
      steer: Math.max(-1, Math.min(1, out[0])),
      throttle: Math.max(-1, Math.min(1, out[1])),
    };
  }

  stepPhysics(
    track: TrackDefinition,
    car: CarState,
    steerInput: number,
    throttleInput: number
  ): CarState {
    if (car.crashed) return car;
    const steer = Math.max(-1, Math.min(1, steerInput));
    const throttleNorm = Math.max(0, Math.min(1, (throttleInput + 1) * 0.5));
    const nextSpeed = Math.max(1.2, Math.min(4.8, car.speed * 0.86 + (1.3 + throttleNorm * 3.5) * 0.14));
    const nextHeading = car.heading + steer * 0.115;
    const nx = car.x + Math.cos(nextHeading) * nextSpeed;
    const ny = car.y + Math.sin(nextHeading) * nextSpeed;

    const info = closestTrackInfo(track, nx, ny);
    const crashed = info.dist > track.halfWidth - 4;
    const wpTotal = track.waypoints.length;
    let laps = car.laps;
    if (car.progressIdx > wpTotal * 0.8 && info.idx < wpTotal * 0.2) {
      laps += 1;
    } else if (car.progressIdx < wpTotal * 0.2 && info.idx > wpTotal * 0.8) {
      laps = Math.max(0, laps - 1);
    }

    const sensors = castTrackSensors(track, nx, ny, nextHeading);
    return {
      x: nx,
      y: ny,
      heading: nextHeading,
      speed: crashed ? 0 : nextSpeed,
      crashed,
      progressIdx: info.idx,
      laps,
      steps: car.steps + 1,
      sensorDistances: sensors.distances,
      sensorEndpoints: sensors.endpoints,
    };
  }

  private pushSample(feat: Float32Array, steer: number, throttle: number): void {
    this.replayInputs.set(feat, this.replayWriteIdx * 6);
    this.replayTargets[this.replayWriteIdx * 2] = Math.max(-1, Math.min(1, steer));
    this.replayTargets[this.replayWriteIdx * 2 + 1] = Math.max(-1, Math.min(1, throttle));
    this.replayWriteIdx = (this.replayWriteIdx + 1) % this.maxReplay;
    if (this.replayCount < this.maxReplay) this.replayCount++;
  }

  recordHumanSample(car: CarState, steer: number, throttle: number): void {
    this.pushSample(this.encodeCarState(car), steer, throttle);
  }

  trainFromReplay(epochs = 16): NetworkStats | null {
    if (this.replayCount < 8) return null;
    this.engine.loadContinuousBatch(
      this.replayInputs.subarray(0, this.replayCount * 6),
      this.replayTargets.subarray(0, this.replayCount * 2),
      this.replayCount
    );
    return this.engine.trainMiniBatch(epochs, Math.min(32, this.replayCount), 0.014, 1e-4);
  }

  private computeSafeCorrection(track: TrackDefinition, car: CarState): { steer: number; throttle: number } {
    const [dL60, dL30, dC, dR30, dR60] = car.sensorDistances;
    const asymNear = dR30 - dL30;
    const asymWide = dR60 - dL60;
    const info = closestTrackInfo(track, car.x, car.y);
    const centerPull = -(info.lateralSigned / track.halfWidth) * 0.45;
    const rawSteer = asymNear * 1.9 + asymWide * 0.9 + centerPull;
    const steer = Math.max(-1, Math.min(1, rawSteer));
    const throttle = Math.max(-0.2, Math.min(1.0, dC * 1.45 - Math.abs(steer) * 0.65));
    return { steer, throttle };
  }

  trainAutonomousEpisodes(
    track: TrackDefinition,
    episodes = 10
  ): {
    episodesTotal: number;
    maxProgressPct: number;
    lapsCompleted: number;
    loss: number;
    telemetry: NetworkStats['telemetry'] | null;
  } {
    let bestProgress = 0;
    let maxLaps = 0;
    const rng = createRng(5500 + this.totalEpisodes);

    for (let ep = 0; ep < episodes; ep++) {
      let car = this.createInitialCar(track);
      // Pequeña perturbación inicial para generalizar en cualquier ángulo dentro del carril
      if (ep > 0) {
        car = {
          ...car,
          heading: car.heading + (rng() - 0.5) * 0.35,
          x: car.x + (rng() - 0.5) * 14,
          y: car.y + (rng() - 0.5) * 14,
        };
        const sensors = castTrackSensors(track, car.x, car.y, car.heading);
        car.sensorDistances = sensors.distances;
        car.sensorEndpoints = sensors.endpoints;
      }

      for (let step = 0; step < 260; step++) {
        const feat = this.encodeCarState(car);
        const policy = this.predictControl(car);
        const safe = this.computeSafeCorrection(track, car);

        // Guardar corrección centrada (ponderando más cerca de los bordes)
        const minRay = Math.min(...car.sensorDistances);
        this.pushSample(feat, safe.steer, safe.throttle);
        if (minRay < 0.3) {
          this.pushSample(feat, safe.steer, safe.throttle);
        }

        // Ejecutar política actual mezclada con guía decreciente (DAgger rollout)
        const guideWeight = Math.max(0.05, 0.55 - this.totalEpisodes * 0.015);
        const execSteer = policy.steer * (1 - guideWeight) + safe.steer * guideWeight;
        const execThrottle = policy.throttle * (1 - guideWeight) + safe.throttle * guideWeight;
        car = this.stepPhysics(track, car, execSteer, execThrottle);

        const totalProg = ((car.laps * track.waypoints.length + car.progressIdx) / track.waypoints.length) * 100;
        if (totalProg > bestProgress) bestProgress = totalProg;
        if (car.laps > maxLaps) maxLaps = car.laps;
        if (car.crashed) break;
      }
      this.totalEpisodes++;
    }

    const trainStats = this.trainFromReplay(18);
    // Evaluar rollout puro 100% red WASM sin ninguna asistencia
    const pureEval = this.evaluatePurePolicy(track);

    return {
      episodesTotal: this.totalEpisodes,
      maxProgressPct: Math.max(bestProgress, pureEval.progressPct),
      lapsCompleted: Math.max(maxLaps, pureEval.laps),
      loss: trainStats?.loss ?? 0,
      telemetry: trainStats?.telemetry ?? null,
    };
  }

  evaluatePurePolicy(track: TrackDefinition, maxSteps = 260): { progressPct: number; laps: number; crashed: boolean } {
    let car = this.createInitialCar(track);
    let maxProg = 0;
    for (let s = 0; s < maxSteps; s++) {
      const ctrl = this.predictControl(car);
      car = this.stepPhysics(track, car, ctrl.steer, ctrl.throttle);
      const p = ((car.laps * track.waypoints.length + car.progressIdx) / track.waypoints.length) * 100;
      if (p > maxProg) maxProg = p;
      if (car.crashed) break;
    }
    return { progressPct: maxProg, laps: car.laps, crashed: car.crashed };
  }

  getReplaySize(): number {
    return this.replayCount;
  }

  getEpisodesCount(): number {
    return this.totalEpisodes;
  }
}
