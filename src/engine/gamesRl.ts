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
  tacticalWinPct: number;
  blockPct: number;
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

function findAllImmediateWins(board: ReadonlyArray<MichiCell>, player: -1 | 1): number[] {
  const wins: number[] = [];
  const tmp = [...board];
  for (let i = 0; i < 9; i++) {
    if (tmp[i] !== 0) continue;
    tmp[i] = player;
    if (checkMichiState(tmp).winner === player) wins.push(i);
    tmp[i] = 0;
  }
  return wins;
}

function rotateBoard90(board: ReadonlyArray<MichiCell>): MichiCell[] {
  return [
    board[6],
    board[3],
    board[0],
    board[7],
    board[4],
    board[1],
    board[8],
    board[5],
    board[2],
  ];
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

// Conjunto de validación táctica (remates 1-mov, simultáneos ataque+defensa y bloqueos)
const TACTICAL_EVAL_CASES: ReadonlyArray<{
  board: MichiCell[];
  winMoves: number[];
  blockMoves: number[];
}> = (() => {
  const cases: Array<{ board: MichiCell[]; winMoves: number[]; blockMoves: number[] }> = [];
  const seen = new Set<string>();
  const dfs = (b: MichiCell[], turn: 1 | -1): void => {
    const key = `${b.join(',')}:${turn}`;
    if (seen.has(key)) return;
    seen.add(key);
    const st = checkMichiState(b);
    if (st.winner !== null || st.isDraw) return;
    if (turn === 1) {
      const w1 = findAllImmediateWins(b, 1);
      const w2 = findAllImmediateWins(b, -1);
      if ((w1.length > 0 || w2.length === 1) && cases.length < 320 && seen.size % 7 === 0) {
        cases.push({ board: [...b], winMoves: w1, blockMoves: w2 });
      }
    }
    for (let i = 0; i < 9; i++) {
      if (b[i] === 0) {
        b[i] = turn;
        dfs(b, turn === 1 ? -1 : 1);
        b[i] = 0;
      }
    }
  };
  dfs([0, 0, 0, 0, 0, 0, 0, 0, 0], 1);
  dfs([0, 0, 0, 0, 0, 0, 0, 0, 0], -1);
  return cases;
})();

export class MichiLearningAgent {
  private readonly engine: ArenaAIEngine;
  private readonly maxReplay = 4200;
  private replayBoards: MichiCell[][] = [];
  private replayKeys = new Set<string>();
  private totalEpisodes = 0;
  private trainRounds = 0;
  private rand = createRng(9101);

  constructor(engine: ArenaAIEngine) {
    this.engine = engine;
  }

  resetModel(seed = 91): MichiEvalStats {
    // 27 entradas one-hot [propias(9), rival(9), vacías(9)] -> [96 -> 64 -> 9]
    this.engine.buildModel([27, 96, 64, 9], ActivationKind.SiLU, TaskKind.Regression, seed);
    this.replayBoards = [];
    this.replayKeys.clear();
    this.totalEpisodes = 0;
    this.trainRounds = 0;
    this.rand = createRng(9101);
    const evalRes = this.evaluateVsRandom(50);
    const tacRes = this.evaluateTacticalSkill();
    return {
      episodes: 0,
      loss: 0.25,
      winRatePct: evalRes.winRatePct,
      nonLossRatePct: evalRes.nonLossRatePct,
      tacticalWinPct: tacRes.tacticalWinPct,
      blockPct: tacRes.blockPct,
    };
  }

  private encodePerspective(board: ReadonlyArray<MichiCell>, perspective: 1 | -1): Float32Array {
    const vec = new Float32Array(27);
    for (let i = 0; i < 9; i++) {
      const v = board[i] * perspective;
      if (v === 1) vec[i] = 1;
      else if (v === -1) vec[9 + i] = 1;
      else vec[18 + i] = 1;
    }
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

  private addBoardWithRotations(board: ReadonlyArray<MichiCell>): void {
    let cur = [...board] as MichiCell[];
    for (let r = 0; r < 4; r++) {
      const key = cur.join(',');
      if (!this.replayKeys.has(key)) {
        if (this.replayBoards.length < this.maxReplay) {
          this.replayBoards.push([...cur]);
          this.replayKeys.add(key);
        }
      }
      cur = rotateBoard90(cur);
    }
  }

  private prepareTrainingBatch(episodes: number): {
    batchX: Float32Array;
    batchY: Float32Array;
    sampleCount: number;
    lr: number;
  } {
    const rolloutEpisodes = Math.max(episodes, 260);
    const eps = Math.max(0.18, 0.82 - this.trainRounds * 0.14);

    // 1. Self-Play exploratorio (aperturas normales + tableros intermedios para cobertura táctica)
    for (let ep = 0; ep < rolloutEpisodes; ep++) {
      const board: MichiCell[] = [0, 0, 0, 0, 0, 0, 0, 0, 0];
      if (ep % 2 === 1) {
        const preMoves = 1 + Math.floor(this.rand() * 6);
        let t: 1 | -1 = ep % 4 === 1 ? 1 : -1;
        for (let k = 0; k < preMoves; k++) {
          const leg = getLegalCells(board);
          if (leg.length === 0 || checkMichiState(board).winner !== null) break;
          board[leg[Math.floor(this.rand() * leg.length)]] = t;
          t = t === 1 ? -1 : 1;
        }
        const preSt = checkMichiState(board);
        if (preSt.winner !== null || preSt.isDraw) continue;
      }

      for (let ply = 0; ply < 9; ply++) {
        const legal = getLegalCells(board);
        if (legal.length === 0) break;

        this.addBoardWithRotations(board);
        const action =
          this.rand() < eps
            ? legal[Math.floor(this.rand() * legal.length)]
            : this.chooseMove(board, 1).move;
        board[action] = 1;
        const st1 = checkMichiState(board);
        if (st1.winner !== null || st1.isDraw) break;

        const leg2 = getLegalCells(board);
        if (leg2.length === 0) break;
        const ow = findAllImmediateWins(board, -1)[0] ?? -1;
        const ob = findAllImmediateWins(board, 1)[0] ?? -1;
        const oact =
          ep % 3 !== 0 && ow >= 0
            ? ow
            : ep % 3 !== 0 && ob >= 0 && this.rand() < 0.5
              ? ob
              : leg2[Math.floor(this.rand() * leg2.length)];
        board[oact] = -1;
        const st2 = checkMichiState(board);
        if (st2.winner !== null || st2.isDraw) break;
      }
    }

    // 2. Priorización por error táctico / margen Q en toda la memoria de Replay
    const totalR = this.replayBoards.length;
    const curPredAll = new Float32Array(totalR * 9);
    for (let off = 0; off < totalR; off += 1000) {
      const chunk = Math.min(1000, totalR - off);
      const inp = new Float32Array(chunk * 27);
      for (let j = 0; j < chunk; j++) {
        inp.set(this.encodePerspective(this.replayBoards[off + j], 1), j * 27);
      }
      curPredAll.set(this.engine.predictBatch(inp, chunk, 9), off * 9);
    }

    const scored: Array<{ board: MichiCell[]; prio: number }> = [];
    for (let i = 0; i < totalR; i++) {
      const b = this.replayBoards[i];
      const wins = findAllImmediateWins(b, 1);
      const threats = findAllImmediateWins(b, -1);
      let bestMove = -1;
      let bestQ = Number.NEGATIVE_INFINITY;
      let secondQ = Number.NEGATIVE_INFINITY;
      for (let a = 0; a < 9; a++) {
        if (b[a] === 0) {
          const q = curPredAll[i * 9 + a];
          if (q > bestQ) {
            secondQ = bestQ;
            bestQ = q;
            bestMove = a;
          } else if (q > secondQ) {
            secondQ = q;
          }
        }
      }
      let prio = this.rand() * 0.45;
      if (wins.length > 0 && !wins.includes(bestMove)) prio += 4.0;
      else if (wins.length === 0 && threats.length === 1 && bestMove !== threats[0]) prio += 3.5;
      else if (wins.length > 0 && bestQ - secondQ < 0.22) prio += 2.0;
      else if (wins.length > 0 && threats.length > 0) prio += 1.2;
      else if (wins.length > 0 || threats.length > 0) prio += 0.5;
      scored.push({ board: b, prio });
    }
    scored.sort((a, b) => b.prio - a.prio);

    // Un único lote optimizado de 1024 muestras (máximo nativo WASM sin doblar pasadas)
    const N = Math.min(totalR, 1024);
    const selected = scored.slice(0, N).map((s) => s.board);
    for (let i = selected.length - 1; i > 0; i--) {
      const j = Math.floor(this.rand() * (i + 1));
      const tmp = selected[i];
      selected[i] = selected[j];
      selected[j] = tmp;
    }

    // 3. Respaldo Bellman Minimax 1-ply deduplicando tableros b2 idénticos (reduce ~5x forward passes)
    type ActionTargetMeta =
      | { fixed: number }
      | { fixed: null; indices: number[] };
    const afterMeta: ActionTargetMeta[][] = [];
    const validAfter: MichiCell[][] = [];
    const validKeyToIdx = new Map<string, number>();

    for (let i = 0; i < N; i++) {
      const b = selected[i];
      const rowMeta: ActionTargetMeta[] = new Array(9);
      for (let a = 0; a < 9; a++) {
        if (b[a] !== 0) {
          rowMeta[a] = { fixed: -1.0 };
          continue;
        }
        const b1 = [...b] as MichiCell[];
        b1[a] = 1;
        const s1 = checkMichiState(b1);
        if (s1.winner === 1) {
          rowMeta[a] = { fixed: 1.0 };
          continue;
        }
        if (s1.isDraw) {
          rowMeta[a] = { fixed: 0.1 };
          continue;
        }
        if (findAllImmediateWins(b1, -1).length > 0) {
          rowMeta[a] = { fixed: -0.95 };
          continue;
        }
        const indices: number[] = [];
        for (let o = 0; o < 9; o++) {
          if (b1[o] === 0) {
            const b2 = [...b1] as MichiCell[];
            b2[o] = -1;
            const s2 = checkMichiState(b2);
            if (!s2.isDraw && s2.winner === null) {
              const key = b2.join(',');
              let idx = validKeyToIdx.get(key);
              if (idx === undefined) {
                idx = validAfter.length;
                validKeyToIdx.set(key, idx);
                validAfter.push(b2);
              }
              indices.push(idx);
            } else {
              indices.push(-1);
            }
          }
        }
        rowMeta[a] = { fixed: null, indices };
      }
      afterMeta.push(rowMeta);
    }

    const b2MaxQ = new Float32Array(validAfter.length);
    for (let off = 0; off < validAfter.length; off += 1000) {
      const chunk = Math.min(1000, validAfter.length - off);
      const inp = new Float32Array(chunk * 27);
      for (let j = 0; j < chunk; j++) {
        inp.set(this.encodePerspective(validAfter[off + j], 1), j * 27);
      }
      const out = this.engine.predictBatch(inp, chunk, 9);
      for (let j = 0; j < chunk; j++) {
        const bb = validAfter[off + j];
        let mx = Number.NEGATIVE_INFINITY;
        for (let c = 0; c < 9; c++) {
          if (bb[c] === 0 && out[j * 9 + c] > mx) mx = out[j * 9 + c];
        }
        b2MaxQ[off + j] = Number.isFinite(mx) ? mx : 0;
      }
    }

    const batchX = new Float32Array(N * 27);
    const batchY = new Float32Array(N * 9);
    for (let i = 0; i < N; i++) {
      batchX.set(this.encodePerspective(selected[i], 1), i * 27);
      const row = afterMeta[i];
      for (let a = 0; a < 9; a++) {
        const m = row[a];
        if (m.fixed !== null) {
          batchY[i * 9 + a] = m.fixed;
        } else {
          let minVal = Number.POSITIVE_INFINITY;
          for (let k = 0; k < m.indices.length; k++) {
            const ref = m.indices[k];
            const v = ref < 0 ? 0.1 : 0.65 * b2MaxQ[ref];
            if (v < minVal) minVal = v;
          }
          batchY[i * 9 + a] = Math.max(-0.95, Math.min(0.65, minVal));
        }
      }
    }

    const lr = 0.0085 / (1 + 0.1 * this.trainRounds);
    return { batchX, batchY, sampleCount: N, lr };
  }

  trainEpisodes(episodes = 160): { evalStats: MichiEvalStats; trainStats: NetworkStats } {
    const { batchX, batchY, sampleCount, lr } = this.prepareTrainingBatch(episodes);
    this.engine.loadContinuousBatch(batchX, batchY, sampleCount);
    const trainStats = this.engine.trainMiniBatch(18, 32, lr, 1e-4);

    this.totalEpisodes += episodes;
    this.trainRounds++;
    const evalRes = this.evaluateVsRandom(40);
    const tacRes = this.evaluateTacticalSkill();

    return {
      trainStats,
      evalStats: {
        episodes: this.totalEpisodes,
        loss: trainStats.loss,
        winRatePct: evalRes.winRatePct,
        nonLossRatePct: evalRes.nonLossRatePct,
        tacticalWinPct: tacRes.tacticalWinPct,
        blockPct: tacRes.blockPct,
      },
    };
  }

  /**
   * Entrenamiento asíncrono por bloques de épocas que cede el control al bucle de eventos
   * tras cada micro-bloque (~18 ms) para evitar cualquier congelamiento en el navegador.
   */
  async trainEpisodesAsync(
    episodes = 160,
    onProgress?: (pct: number, phase: string) => void,
    isCancelled?: () => boolean
  ): Promise<{ evalStats: MichiEvalStats; trainStats: NetworkStats } | null> {
    const yieldFrame = (): Promise<void> =>
      new Promise((resolve) => {
        window.setTimeout(resolve, 0);
      });

    onProgress?.(10, 'Self-Play...');
    await yieldFrame();
    if (isCancelled?.()) return null;

    const { batchX, batchY, sampleCount, lr } = this.prepareTrainingBatch(episodes);
    this.engine.loadContinuousBatch(batchX, batchY, sampleCount);
    onProgress?.(32, 'Mini-batches...');
    await yieldFrame();
    if (isCancelled?.()) return null;

    const totalEpochs = 18;
    const chunkEpochs = 3;
    let trainStats: NetworkStats = this.engine.getStats();

    for (let epDone = 0; epDone < totalEpochs; epDone += chunkEpochs) {
      const stepEp = Math.min(chunkEpochs, totalEpochs - epDone);
      trainStats = this.engine.trainMiniBatch(stepEp, 32, lr, 1e-4);
      const pct = Math.round(35 + ((epDone + stepEp) / totalEpochs) * 55);
      onProgress?.(pct, `Época ${epDone + stepEp}/${totalEpochs}`);
      await yieldFrame();
      if (isCancelled?.()) return null;
    }

    this.totalEpisodes += episodes;
    this.trainRounds++;
    const evalRes = this.evaluateVsRandom(40);
    const tacRes = this.evaluateTacticalSkill();
    onProgress?.(100, 'Listo');

    return {
      trainStats,
      evalStats: {
        episodes: this.totalEpisodes,
        loss: trainStats.loss,
        winRatePct: evalRes.winRatePct,
        nonLossRatePct: evalRes.nonLossRatePct,
        tacticalWinPct: tacRes.tacticalWinPct,
        blockPct: tacRes.blockPct,
      },
    };
  }

  evaluateTacticalSkill(): { tacticalWinPct: number; blockPct: number } {
    let winTotal = 0;
    let winHit = 0;
    let blkTotal = 0;
    let blkHit = 0;
    const count = TACTICAL_EVAL_CASES.length;
    if (count === 0) return { tacticalWinPct: 100, blockPct: 100 };

    const inp = new Float32Array(count * 27);
    for (let i = 0; i < count; i++) {
      inp.set(this.encodePerspective(TACTICAL_EVAL_CASES[i].board, 1), i * 27);
    }
    const out = this.engine.predictBatch(inp, count, 9);

    for (let i = 0; i < count; i++) {
      const item = TACTICAL_EVAL_CASES[i];
      let bestMove = -1;
      let bestQ = Number.NEGATIVE_INFINITY;
      for (let a = 0; a < 9; a++) {
        if (item.board[a] === 0 && out[i * 9 + a] > bestQ) {
          bestQ = out[i * 9 + a];
          bestMove = a;
        }
      }
      if (item.winMoves.length > 0) {
        winTotal++;
        if (item.winMoves.includes(bestMove)) winHit++;
      } else if (item.blockMoves.length === 1) {
        blkTotal++;
        if (item.blockMoves[0] === bestMove) blkHit++;
      }
    }

    return {
      tacticalWinPct: winTotal > 0 ? (winHit / winTotal) * 100 : 100,
      blockPct: blkTotal > 0 ? (blkHit / blkTotal) * 100 : 100,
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

export type TrackId = 'oval' | 'chicane' | 'random';

export interface TrackDefinition {
  id: TrackId;
  seed: number;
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
  sensorDistances: [number, number, number, number, number, number, number]; // 7 haces LiDAR [0, 1]
  sensorEndpoints: Array<{ x: number; y: number }>;
}

const TRACK_W = 640;
const TRACK_H = 380;
// 7 rayos egocéntricos simétricos (-72°, -45°, -20°, 0°, +20°, +45°, +72°)
const SENSOR_ANGLES = [-1.25, -0.78, -0.35, 0.0, 0.35, 0.78, 1.25] as const;
const MAX_SENSOR_RANGE = 165;

export function buildTrackDefinition(
  id: TrackId,
  seed = 42,
  reverse = false
): TrackDefinition {
  const N = 160;
  const raw: Array<{ x: number; y: number }> = [];
  const cx = TRACK_W * 0.5;
  const cy = TRACK_H * 0.5;
  let halfWidth = id === 'oval' ? 40 : 35;

  if (id === 'random') {
    const rng = createRng(seed * 7919 + 13);
    const a2 = (rng() - 0.5) * 0.28;
    const p2 = rng() * Math.PI * 2;
    const a3 = (rng() - 0.5) * 0.22;
    const p3 = rng() * Math.PI * 2;
    const a4 = (rng() - 0.5) * 0.16;
    const p4 = rng() * Math.PI * 2;
    const rxBase = 185 + rng() * 32;
    const ryBase = 100 + rng() * 20;
    halfWidth = Math.round((30 + rng() * 9) * 10) / 10;

    for (let i = 0; i < N; i++) {
      const idx = reverse ? (N - i) % N : i;
      const t = (idx / N) * Math.PI * 2;
      const mod =
        1 +
        a2 * Math.cos(2 * t + p2) +
        a3 * Math.sin(3 * t + p3) +
        a4 * Math.cos(4 * t + p4);
      raw.push({
        x: cx + rxBase * mod * Math.cos(t),
        y: cy + ryBase * mod * Math.sin(t),
      });
    }
  } else {
    for (let i = 0; i < N; i++) {
      const idx = reverse ? (N - i) % N : i;
      const t = (idx / N) * Math.PI * 2;
      if (id === 'oval') {
        raw.push({
          x: cx + 225 * Math.cos(t),
          y: cy + 122 * Math.sin(t),
        });
      } else {
        const rMod = 1 + 0.16 * Math.cos(2 * t) - 0.11 * Math.sin(3 * t);
        const rx = 210 * rMod;
        const ry = 114 * (1 + 0.14 * Math.sin(4 * t));
        raw.push({
          x: cx + rx * Math.cos(t),
          y: cy + ry * Math.sin(t),
        });
      }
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
    seed,
    label:
      id === 'oval'
        ? 'Óvalo de Velocidad'
        : id === 'chicane'
          ? 'Circuito Técnico S-Chicane'
          : `Pista Aleatoria #${seed}`,
    halfWidth,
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
  distances: [number, number, number, number, number, number, number];
  endpoints: Array<{ x: number; y: number }>;
} {
  const distances: [number, number, number, number, number, number, number] = [
    1, 1, 1, 1, 1, 1, 1,
  ];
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
  private readonly maxReplay = 960;
  private readonly replayInputs = new Float32Array(960 * 8);
  private readonly replayTargets = new Float32Array(960 * 2);
  private replayCount = 0;
  private replayWriteIdx = 0;
  private totalEpisodes = 0;
  private trainRounds = 0;

  constructor(engine: ArenaAIEngine) {
    this.engine = engine;
  }

  resetModel(seed = 307): void {
    // 8 entradas egocéntricas [7 rayos LiDAR, velocidad] -> [40 -> 24 -> 2]
    this.engine.buildModel([8, 40, 24, 2], ActivationKind.Tanh, TaskKind.Regression, seed);
    this.replayCount = 0;
    this.replayWriteIdx = 0;
    this.totalEpisodes = 0;
    this.trainRounds = 0;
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
      car.sensorDistances[5],
      car.sensorDistances[6],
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
    const nextSpeed = Math.max(
      1.1,
      Math.min(4.8, car.speed * 0.86 + (1.2 + throttleNorm * 3.6) * 0.14)
    );
    const nextHeading = car.heading + steer * 0.12;
    const nx = car.x + Math.cos(nextHeading) * nextSpeed;
    const ny = car.y + Math.sin(nextHeading) * nextSpeed;

    const info = closestTrackInfo(track, nx, ny);
    const crashed = info.dist > track.halfWidth - 3.5;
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

  private pushSampleWithMirror(feat: Float32Array, steer: number, throttle: number): void {
    const clampedSteer = Math.max(-1, Math.min(1, steer));
    const clampedThrottle = Math.max(-1, Math.min(1, throttle));

    // Muestra original
    this.replayInputs.set(feat, this.replayWriteIdx * 8);
    this.replayTargets[this.replayWriteIdx * 2] = clampedSteer;
    this.replayTargets[this.replayWriteIdx * 2 + 1] = clampedThrottle;
    this.replayWriteIdx = (this.replayWriteIdx + 1) % this.maxReplay;
    if (this.replayCount < this.maxReplay) this.replayCount++;

    // Muestra espejo izquierda/derecha para garantizar simetría en curvas en ambos sentidos
    const offM = this.replayWriteIdx * 8;
    this.replayInputs[offM] = feat[6];
    this.replayInputs[offM + 1] = feat[5];
    this.replayInputs[offM + 2] = feat[4];
    this.replayInputs[offM + 3] = feat[3];
    this.replayInputs[offM + 4] = feat[2];
    this.replayInputs[offM + 5] = feat[1];
    this.replayInputs[offM + 6] = feat[0];
    this.replayInputs[offM + 7] = feat[7];
    this.replayTargets[this.replayWriteIdx * 2] = -clampedSteer;
    this.replayTargets[this.replayWriteIdx * 2 + 1] = clampedThrottle;
    this.replayWriteIdx = (this.replayWriteIdx + 1) % this.maxReplay;
    if (this.replayCount < this.maxReplay) this.replayCount++;
  }

  recordHumanSample(car: CarState, steer: number, throttle: number): void {
    this.pushSampleWithMirror(this.encodeCarState(car), steer, throttle);
  }

  trainFromReplay(epochs = 22): NetworkStats | null {
    if (this.replayCount < 8) return null;
    this.engine.loadContinuousBatch(
      this.replayInputs.subarray(0, this.replayCount * 8),
      this.replayTargets.subarray(0, this.replayCount * 2),
      this.replayCount
    );
    const lr = 0.012 / (1 + 0.14 * this.trainRounds);
    return this.engine.trainMiniBatch(epochs, Math.min(32, this.replayCount), lr, 1e-4);
  }

  private computeSafeCorrection(
    track: TrackDefinition,
    car: CarState
  ): { steer: number; throttle: number } {
    const [dL72, dL45, dL20, dC, dR20, dR45, dR72] = car.sensorDistances;
    const asymNear = dR20 - dL20;
    const asymMid = dR45 - dL45;
    const asymWide = dR72 - dL72;
    const info = closestTrackInfo(track, car.x, car.y);
    const centerPull = -(info.lateralSigned / track.halfWidth) * 0.38;
    const rawSteer = asymNear * 1.45 + asymMid * 1.15 + asymWide * 0.55 + centerPull;
    const steer = Math.max(-1, Math.min(1, rawSteer));
    const throttle = Math.max(
      -0.4,
      Math.min(1.0, dC * 1.55 - Math.abs(steer) * 0.75 - (dC < 0.35 ? 0.35 : 0))
    );
    return { steer, throttle };
  }

  /**
   * Entrena una política universal egocéntrica recorriendo circuitos aleatorios procedurales
   * en ambos sentidos para conducir sin reentrenar sobre pistas nuevas nunca vistas.
   */
  trainAutonomousEpisodes(
    currentTrack: TrackDefinition,
    episodes = 16
  ): {
    episodesTotal: number;
    maxProgressPct: number;
    zeroShotProgressPct: number;
    lapsCompleted: number;
    loss: number;
    telemetry: NetworkStats['telemetry'] | null;
  } {
    let bestProgress = 0;
    let maxLaps = 0;
    const rng = createRng(5500 + this.totalEpisodes);

    for (let ep = 0; ep < episodes; ep++) {
      // Alternar entre pistas aleatorias procedurales inéditas y la pista visible en ambos sentidos
      const epTrack =
        ep % 5 === 0
          ? currentTrack
          : buildTrackDefinition(
              'random',
              100 + this.trainRounds * 60 + ep * 17,
              ep % 2 === 1
            );

      const wp = epTrack.waypoints[Math.floor(rng() * epTrack.waypoints.length)];
      const startX = wp.x + (rng() - 0.5) * 14;
      const startY = wp.y + (rng() - 0.5) * 14;
      const startH = Math.atan2(wp.ty, wp.tx) + (rng() - 0.5) * 0.45;
      const initSensors = castTrackSensors(epTrack, startX, startY, startH);
      let car: CarState = {
        x: startX,
        y: startY,
        heading: startH,
        speed: 1.8 + rng() * 2.0,
        crashed: false,
        progressIdx: 0,
        laps: 0,
        steps: 0,
        sensorDistances: initSensors.distances,
        sensorEndpoints: initSensors.endpoints,
      };

      for (let step = 0; step < 120; step++) {
        const feat = this.encodeCarState(car);
        const policy = this.predictControl(car);
        const safe = this.computeSafeCorrection(epTrack, car);

        const minRay = Math.min(...car.sensorDistances);
        this.pushSampleWithMirror(feat, safe.steer, safe.throttle);
        if (minRay < 0.28) {
          this.pushSampleWithMirror(feat, safe.steer, safe.throttle);
        }

        const guideWeight = Math.max(0.1, 0.65 - this.totalEpisodes * 0.015);
        const execSteer = policy.steer * (1 - guideWeight) + safe.steer * guideWeight;
        const execThrottle = policy.throttle * (1 - guideWeight) + safe.throttle * guideWeight;
        car = this.stepPhysics(epTrack, car, execSteer, execThrottle);

        const totalProg =
          ((car.laps * epTrack.waypoints.length + car.progressIdx) / epTrack.waypoints.length) *
          100;
        if (totalProg > bestProgress) bestProgress = totalProg;
        if (car.laps > maxLaps) maxLaps = car.laps;
        if (car.crashed) break;
      }
      this.totalEpisodes++;
    }

    const trainStats = this.trainFromReplay(24);
    this.trainRounds++;

    // Evaluar 100% política WASM pura tanto en pista actual como en circuito aleatorio inédito (Zero-Shot)
    const pureCurrent = this.evaluatePurePolicy(currentTrack, 320);
    const unseenTrack = buildTrackDefinition('random', 9991, true);
    const pureZeroShot = this.evaluatePurePolicy(unseenTrack, 320);

    return {
      episodesTotal: this.totalEpisodes,
      maxProgressPct: Math.max(bestProgress, pureCurrent.progressPct),
      zeroShotProgressPct: pureZeroShot.progressPct,
      lapsCompleted: Math.max(maxLaps, pureCurrent.laps, pureZeroShot.laps),
      loss: trainStats?.loss ?? 0,
      telemetry: trainStats?.telemetry ?? null,
    };
  }

  evaluatePurePolicy(
    track: TrackDefinition,
    maxSteps = 320
  ): { progressPct: number; laps: number; crashed: boolean } {
    let car = this.createInitialCar(track);
    let maxProg = 0;
    for (let s = 0; s < maxSteps; s++) {
      const ctrl = this.predictControl(car);
      car = this.stepPhysics(track, car, ctrl.steer, ctrl.throttle);
      const p =
        ((car.laps * track.waypoints.length + car.progressIdx) / track.waypoints.length) * 100;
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
