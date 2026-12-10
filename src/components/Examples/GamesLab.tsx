import {
  createEffect,
  createMemo,
  createSignal,
  For,
  onCleanup,
  Show,
  untrack,
  type Component,
} from 'solid-js';
import { ArenaAIEngine } from '../../engine/aiEngine';
import {
  buildTrackDefinition,
  checkMichiState,
  judgeRps,
  MichiLearningAgent,
  RPS_LABELS,
  RpsLearningAgent,
  TrackDrivingAgent,
  type CarState,
  type MichiCell,
  type MichiEvalStats,
  type RpsBotStyle,
  type RpsMove,
  type TrackId,
} from '../../engine/gamesRl';
import {
  MicroQaAgent,
  type BpeMergeRule,
  type QaPrediction,
} from '../../engine/microLlm';
import { updateTelemetrySnapshot } from '../../state/engineStore';
import { LossChart, type LossPoint } from '../MetricsChart/LossChart';
import styles from '../../styles/GamesLab.module.css';

interface GamesLabProps {
  engine: ArenaAIEngine;
}

type GameMode = 'michi' | 'rps' | 'racing' | 'micro_llm';

const SENSOR_NAMES = [
  'Izq -72°',
  'Izq -45°',
  'Izq -20°',
  'Centro 0°',
  'Der +20°',
  'Der +45°',
  'Der +72°',
];

const QUICK_QA_PROMPTS = [
  '¿Quién eres y qué motor usas?',
  '¿Cómo evitas fugas en el Scratchpad?',
  '¿Para qué sirve Ensemble-SINDy?',
  '¿Cómo maneja en cualquier pista?',
];

export const GamesLab: Component<GamesLabProps> = (props) => {
  const [gameMode, setGameMode] = createSignal<GameMode>('michi');

  // --- Agentes WASM ---
  const michiAgent = new MichiLearningAgent(props.engine);
  const rpsAgent = new RpsLearningAgent(props.engine);
  const trackAgent = new TrackDrivingAgent(props.engine);
  const qaAgent = new MicroQaAgent(props.engine);

  // =========================================================================
  // 1. ESTADO MICHI
  // =========================================================================
  const [michiBoard, setMichiBoard] = createSignal<MichiCell[]>([0, 0, 0, 0, 0, 0, 0, 0, 0]);
  const [michiHumanFirst, setMichiHumanFirst] = createSignal<boolean>(true);
  const [michiShowQ, setMichiShowQ] = createSignal<boolean>(true);
  const [michiQPreview, setMichiQPreview] = createSignal<number[]>([0, 0, 0, 0, 0, 0, 0, 0, 0]);
  const [michiEval, setMichiEval] = createSignal<MichiEvalStats>({
    episodes: 0,
    loss: 0.25,
    winRatePct: 0,
    nonLossRatePct: 0,
    tacticalWinPct: 0,
    blockPct: 0,
  });
  const [michiHistory, setMichiHistory] = createSignal<LossPoint[]>([]);
  const [michiScore, setMichiScore] = createSignal({ human: 0, ai: 0, draw: 0 });
  const [michiBusy, setMichiBusy] = createSignal(false);

  const michiResult = createMemo(() => checkMichiState(michiBoard()));

  const refreshMichiQ = (board: ReadonlyArray<MichiCell>): void => {
    const { qValues } = michiAgent.chooseMove(board, 1);
    setMichiQPreview(qValues);
  };

  const resetMichiBoard = (aiGoesFirst = !michiHumanFirst()): void => {
    const empty: MichiCell[] = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    if (aiGoesFirst) {
      const { move } = michiAgent.chooseMove(empty, 1);
      if (move >= 0) empty[move] = 1;
    }
    setMichiBoard(empty);
    refreshMichiQ(empty);
  };

  const initMichiMode = (): void => {
    const st = michiAgent.resetModel(91);
    setMichiEval(st);
    setMichiHistory([{ step: 0, loss: st.nonLossRatePct }]);
    setMichiScore({ human: 0, ai: 0, draw: 0 });
    updateTelemetrySnapshot(props.engine.getTelemetry());
    resetMichiBoard(false);
  };

  const handleMichiTrain = (episodes: number): void => {
    setMichiBusy(true);
    queueMicrotask(() => {
      try {
        const res = michiAgent.trainEpisodes(episodes);
        setMichiEval(res.evalStats);
        setMichiHistory((prev) => [
          ...prev.slice(-40),
          { step: res.evalStats.episodes, loss: res.evalStats.nonLossRatePct },
        ]);
        updateTelemetrySnapshot(res.trainStats.telemetry);
        refreshMichiQ(michiBoard());
      } finally {
        setMichiBusy(false);
      }
    });
  };

  const handleMichiCellClick = (idx: number): void => {
    const cur = [...michiBoard()] as MichiCell[];
    if (cur[idx] !== 0) return;
    const stateBefore = checkMichiState(cur);
    if (stateBefore.winner !== null || stateBefore.isDraw) return;

    cur[idx] = -1;
    const afterHuman = checkMichiState(cur);
    if (afterHuman.winner === -1) {
      setMichiBoard(cur);
      setMichiScore((s) => ({ ...s, human: s.human + 1 }));
      return;
    }
    if (afterHuman.isDraw) {
      setMichiBoard(cur);
      setMichiScore((s) => ({ ...s, draw: s.draw + 1 }));
      return;
    }

    const { move } = michiAgent.chooseMove(cur, 1);
    if (move >= 0) {
      cur[move] = 1;
    }
    const afterAi = checkMichiState(cur);
    setMichiBoard(cur);
    if (afterAi.winner === 1) {
      setMichiScore((s) => ({ ...s, ai: s.ai + 1 }));
    } else if (afterAi.isDraw) {
      setMichiScore((s) => ({ ...s, draw: s.draw + 1 }));
    }
    refreshMichiQ(cur);
    updateTelemetrySnapshot(props.engine.getTelemetry());
  };

  // =========================================================================
  // 2. ESTADO PIEDRA, PAPEL O TIJERA
  // =========================================================================
  const [rpsHumanMove, setRpsHumanMove] = createSignal<RpsMove | null>(null);
  const [rpsAiMove, setRpsAiMove] = createSignal<RpsMove | null>(null);
  const [rpsVerdict, setRpsVerdict] = createSignal<string>('Elige tu jugada para empezar');
  const [rpsProbs, setRpsProbs] = createSignal<[number, number, number]>([0.33, 0.33, 0.34]);
  const [rpsScore, setRpsScore] = createSignal({ ai: 0, human: 0, draw: 0, rounds: 0 });
  const [rpsBotStyle, setRpsBotStyle] = createSignal<RpsBotStyle>('wsls');
  const [rpsCurve, setRpsCurve] = createSignal<LossPoint[]>([]);

  const initRpsMode = (): void => {
    rpsAgent.resetModel(77);
    const pred = rpsAgent.predictAndChoose();
    setRpsProbs(pred.predictedHumanProbs);
    setRpsHumanMove(null);
    setRpsAiMove(null);
    setRpsVerdict('Red lista en WASM: aprende tu secuencia jugada a jugada');
    setRpsScore({ ai: 0, human: 0, draw: 0, rounds: 0 });
    setRpsCurve([]);
    updateTelemetrySnapshot(props.engine.getTelemetry());
  };

  const handleRpsPlay = (humanMove: RpsMove): void => {
    const { aiMove } = rpsAgent.predictAndChoose();
    const res = judgeRps(humanMove, aiMove);
    const stats = rpsAgent.observeAndLearn(humanMove, aiMove, 6);
    const nextPred = rpsAgent.predictAndChoose();

    setRpsHumanMove(humanMove);
    setRpsAiMove(aiMove);
    setRpsProbs(nextPred.predictedHumanProbs);
    setRpsVerdict(
      res === 'ai'
        ? 'Gana ArenaWASM (predijo tu patrón)'
        : res === 'human'
          ? 'Ganaste la ronda (la red se reajusta)'
          : 'Empate técnico'
    );

    setRpsScore((prev) => {
      const next = {
        ai: prev.ai + (res === 'ai' ? 1 : 0),
        human: prev.human + (res === 'human' ? 1 : 0),
        draw: prev.draw + (res === 'draw' ? 1 : 0),
        rounds: prev.rounds + 1,
      };
      const decisive = Math.max(1, next.ai + next.human);
      const rate = (next.ai / decisive) * 100;
      setRpsCurve((c) => [...c.slice(-40), { step: next.rounds, loss: rate }]);
      return next;
    });
    updateTelemetrySnapshot(stats.telemetry);
  };

  const handleRpsSimulateBot = (): void => {
    const sim = rpsAgent.simulatePatternBot(rpsBotStyle(), 60);
    setRpsScore((prev) => ({
      ai: prev.ai + sim.aiWins,
      human: prev.human + sim.humanWins,
      draw: prev.draw + sim.draws,
      rounds: prev.rounds + 60,
    }));
    const startRound = rpsScore().rounds;
    const pts = sim.winRateCurve.map((val, idx) => ({
      step: startRound + (idx + 1) * 5,
      loss: val,
    }));
    setRpsCurve((prev) => [...prev.slice(-30), ...pts]);
    const pred = rpsAgent.predictAndChoose();
    setRpsProbs(pred.predictedHumanProbs);
    setRpsVerdict(
      `Simulación 60 rondas: IA ${sim.aiWins}G · Bot ${sim.humanWins}G · ${sim.draws}E`
    );
    if (sim.lastStats) updateTelemetrySnapshot(sim.lastStats.telemetry);
  };

  // =========================================================================
  // 3. ESTADO PISTA DE CARRERAS AUTÓNOMA
  // =========================================================================
  const [trackId, setTrackId] = createSignal<TrackId>('oval');
  const [trackSeed, setTrackSeed] = createSignal<number>(42);
  const trackDef = createMemo(() => buildTrackDefinition(trackId(), trackSeed()));
  const [car, setCar] = createSignal<CarState>(trackAgent.createInitialCar(trackDef()));
  const [driveMode, setDriveMode] = createSignal<'auto' | 'manual'>('auto');
  const [driveRunning, setDriveRunning] = createSignal<boolean>(true);
  const [raceStats, setRaceStats] = createSignal({
    episodes: 0,
    replaySamples: 0,
    maxProgressPct: 0,
    zeroShotPct: 0,
    lapsEval: 0,
    loss: 0,
  });
  const [raceHistory, setRaceHistory] = createSignal<LossPoint[]>([]);
  const [lastControl, setLastControl] = createSignal<{ steer: number; throttle: number }>({
    steer: 0,
    throttle: 0,
  });

  // Estado de entrada manual (teclado o botones táctiles)
  const [keysHeld, setKeysHeld] = createSignal({
    left: false,
    right: false,
    up: false,
    down: false,
  });

  const initRacingMode = (): void => {
    const tr = buildTrackDefinition(untrack(trackId), untrack(trackSeed));
    trackAgent.resetModel(307);
    setCar(trackAgent.createInitialCar(tr));
    setRaceStats({
      episodes: 0,
      replaySamples: 0,
      maxProgressPct: 0,
      zeroShotPct: 0,
      lapsEval: 0,
      loss: 0,
    });
    setRaceHistory([]);
    updateTelemetrySnapshot(props.engine.getTelemetry());
  };

  const handleTrainDriver = (episodes: number): void => {
    const tr = trackDef();
    const res = trackAgent.trainAutonomousEpisodes(tr, episodes);
    setRaceStats({
      episodes: res.episodesTotal,
      replaySamples: trackAgent.getReplaySize(),
      maxProgressPct: res.maxProgressPct,
      zeroShotPct: res.zeroShotProgressPct,
      lapsEval: res.lapsCompleted,
      loss: res.loss,
    });
    setRaceHistory((prev) => [
      ...prev.slice(-30),
      { step: res.episodesTotal, loss: Math.min(200, res.zeroShotProgressPct) },
    ]);
    setCar(trackAgent.createInitialCar(tr));
    setDriveMode('auto');
    setDriveRunning(true);
    if (res.telemetry) updateTelemetrySnapshot(res.telemetry);
  };

  const handleTrainFromHuman = (): void => {
    const st = trackAgent.trainFromReplay(20);
    if (!st) return;
    const pure = trackAgent.evaluatePurePolicy(trackDef());
    const zeroShot = trackAgent.evaluatePurePolicy(buildTrackDefinition('random', 9991, true));
    setRaceStats((prev) => ({
      ...prev,
      replaySamples: trackAgent.getReplaySize(),
      maxProgressPct: Math.max(prev.maxProgressPct, pure.progressPct),
      zeroShotPct: Math.max(prev.zeroShotPct, zeroShot.progressPct),
      lapsEval: Math.max(prev.lapsEval, pure.laps),
      loss: st.loss,
    }));
    setDriveMode('auto');
    setCar(trackAgent.createInitialCar(trackDef()));
    setDriveRunning(true);
    updateTelemetrySnapshot(st.telemetry);
  };

  const handleNewRandomTrack = (): void => {
    const nextSeed = trackSeed() + 1;
    const nextTrack = buildTrackDefinition('random', nextSeed);
    setTrackId('random');
    setTrackSeed(nextSeed);
    setCar(trackAgent.createInitialCar(nextTrack));
    setDriveRunning(true);
  };

  // =========================================================================
  // 4. ESTADO MICRO-IA (TOKENIZADOR BPE + Q&A NEURONAL WASM)
  // =========================================================================
  const [qaPrompt, setQaPrompt] = createSignal<string>('¿Cómo evitas fugas de memoria en arena.ts?');
  const [qaPrediction, setQaPrediction] = createSignal<QaPrediction | null>(null);
  const [qaStatus, setQaStatus] = createSignal(qaAgent.getStatus());
  const [qaTopMerges, setQaTopMerges] = createSignal<BpeMergeRule[]>([]);
  const [qaHistory, setQaHistory] = createSignal<LossPoint[]>([]);
  const [newQaTopic, setNewQaTopic] = createSignal('');
  const [newQaQuestion, setNewQaQuestion] = createSignal('');
  const [newQaAnswer, setNewQaAnswer] = createSignal('');
  const [qaFeedback, setQaFeedback] = createSignal('');
  const [qaCorpusVer, setQaCorpusVer] = createSignal(0);

  const qaCorpusList = createMemo(() => {
    qaCorpusVer();
    return qaAgent.getCorpus();
  });

  const initMicroLlmMode = (): void => {
    qaAgent.resetAll();
    setQaTopMerges([]);
    setQaStatus(qaAgent.getStatus());
    setQaPrediction(qaAgent.ask(untrack(qaPrompt)));
    setQaHistory([]);
    setQaFeedback('');
    setQaCorpusVer((v) => v + 1);
    updateTelemetrySnapshot(props.engine.getTelemetry());
  };

  const handleLearnBpe = (): void => {
    const res = qaAgent.learnTokenizer(88);
    setQaTopMerges(res.topMerges);
    setQaStatus(qaAgent.getStatus());
    setQaPrediction(qaAgent.ask(qaPrompt()));
    setQaFeedback(`Tokenizador entrenado: ${res.mergeCount} reglas BPE (${res.vocabSize} tokens).`);
  };

  const handleTrainQa = (): void => {
    if (!qaAgent.getStatus().tokenizerReady) {
      const bpe = qaAgent.learnTokenizer(88);
      setQaTopMerges(bpe.topMerges);
    }
    const st = qaAgent.trainQaModel(50);
    setQaStatus(qaAgent.getStatus());
    setQaPrediction(qaAgent.ask(qaPrompt()));
    setQaHistory((prev) => [
      ...prev.slice(-24),
      { step: prev.length + 1, loss: Number(st.loss.toFixed(4)) },
    ]);
    setQaFeedback(
      `Red Q&A entrenada en WASM: precisión ${(st.accuracy * 100).toFixed(0)}% (Loss ${st.loss.toFixed(3)}).`
    );
    updateTelemetrySnapshot(st.telemetry);
  };

  const handleAskQa = (overridePrompt?: string): void => {
    const q = (overridePrompt ?? qaPrompt()).trim();
    if (!q) return;
    if (overridePrompt) setQaPrompt(overridePrompt);
    const pred = qaAgent.ask(q);
    setQaPrediction(pred);
    updateTelemetrySnapshot(props.engine.getTelemetry());
  };

  const handleAddCustomQa = (e: Event): void => {
    e.preventDefault();
    const ok = qaAgent.addCustomQa(newQaQuestion(), newQaAnswer(), newQaTopic());
    if (!ok) {
      setQaFeedback('Completa pregunta y respuesta para añadir un nuevo par al corpus.');
      return;
    }
    setNewQaTopic('');
    setNewQaQuestion('');
    setNewQaAnswer('');
    setQaCorpusVer((v) => v + 1);
    setQaStatus(qaAgent.getStatus());
    setQaFeedback('Nuevo ejemplo añadido. Pulsa «1. Aprender BPE» y «2. Entrenar Red Q&A» para asimilarlo.');
  };

  // Inicializar modelo correspondiente en WASM únicamente cuando cambia la pestaña activa
  createEffect(() => {
    const mode = gameMode();
    untrack(() => {
      if (mode === 'michi') {
        initMichiMode();
      } else if (mode === 'rps') {
        initRpsMode();
      } else if (mode === 'racing') {
        initRacingMode();
      } else {
        initMicroLlmMode();
      }
    });
  });

  // Bucle de física 30 FPS para el circuito solo cuando la pestaña Pista está activa y en marcha
  createEffect(() => {
    if (gameMode() !== 'racing' || !driveRunning()) return;

    const timer = window.setInterval(() => {
      const tr = trackDef();
      const cur = car();
      if (cur.crashed) {
        // Reiniciar suavemente tras choque breve en demo autónoma
        if (driveMode() === 'auto') {
          setCar(trackAgent.createInitialCar(tr));
        }
        return;
      }

      let steer = 0;
      let throttle = 0.2;

      if (driveMode() === 'auto') {
        const pred = trackAgent.predictControl(cur);
        steer = pred.steer;
        throttle = pred.throttle;
      } else {
        const k = keysHeld();
        steer = (k.right ? 0.85 : 0) - (k.left ? 0.85 : 0);
        throttle = k.up ? 0.9 : k.down ? -0.8 : 0.25;
        trackAgent.recordHumanSample(cur, steer, throttle);
        if (cur.steps % 6 === 0) {
          setRaceStats((s) => ({ ...s, replaySamples: trackAgent.getReplaySize() }));
        }
      }

      setLastControl({ steer, throttle });
      setCar(trackAgent.stepPhysics(tr, cur, steer, throttle));
    }, 34);

    const onKeyDown = (e: KeyboardEvent): void => {
      if (gameMode() !== 'racing' || driveMode() !== 'manual') return;
      if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) {
        e.preventDefault();
      }
      setKeysHeld((k) => ({
        left: k.left || e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A',
        right: k.right || e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D',
        up: k.up || e.key === 'ArrowUp' || e.key === 'w' || e.key === 'W',
        down: k.down || e.key === 'ArrowDown' || e.key === 's' || e.key === 'S',
      }));
    };

    const onKeyUp = (e: KeyboardEvent): void => {
      setKeysHeld((k) => ({
        left: e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A' ? false : k.left,
        right: e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D' ? false : k.right,
        up: e.key === 'ArrowUp' || e.key === 'w' || e.key === 'W' ? false : k.up,
        down: e.key === 'ArrowDown' || e.key === 's' || e.key === 'S' ? false : k.down,
      }));
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    onCleanup(() => {
      window.clearInterval(timer);
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    });
  });

  // Geometría SVG de la pista
  const trackCenterPath = createMemo(() => {
    const pts = trackDef().waypoints;
    if (pts.length === 0) return '';
    return pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ') + ' Z';
  });

  const carPolygon = createMemo(() => {
    const c = car();
    const cos = Math.cos(c.heading);
    const sin = Math.sin(c.heading);
    const pts: Array<[number, number]> = [
      [11, 0],
      [-8, -6.5],
      [-5, 0],
      [-8, 6.5],
    ];
    return pts
      .map(([lx, ly]) => `${(c.x + lx * cos - ly * sin).toFixed(1)},${(c.y + lx * sin + ly * cos).toFixed(1)}`)
      .join(' ');
  });

  return (
    <section class={styles.wrapper}>
      <div class={styles.toolbar}>
        <div class={styles.segmented} role="tablist" aria-label="Entornos de aprendizaje RL">
          <button
            type="button"
            role="tab"
            aria-selected={gameMode() === 'michi'}
            class={`${styles.segBtn} ${gameMode() === 'michi' ? styles.segBtnActive : ''}`}
            onClick={() => setGameMode('michi')}
          >
            1. Michi (Q-Learning)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={gameMode() === 'rps'}
            class={`${styles.segBtn} ${gameMode() === 'rps' ? styles.segBtnActive : ''}`}
            onClick={() => setGameMode('rps')}
          >
            2. Piedra, Papel o Tijera
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={gameMode() === 'racing'}
            class={`${styles.segBtn} ${gameMode() === 'racing' ? styles.segBtnActive : ''}`}
            onClick={() => setGameMode('racing')}
          >
            3. Piloto Universal LiDAR
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={gameMode() === 'micro_llm'}
            class={`${styles.segBtn} ${gameMode() === 'micro_llm' ? styles.segBtnActive : ''}`}
            onClick={() => setGameMode('micro_llm')}
          >
            4. Micro-IA (BPE + Q&A)
          </button>
        </div>

        <Show when={gameMode() === 'michi'}>
          <div class={styles.toolbarRight}>
            <div class={styles.inlineMetrics}>
              <span class="tabular">Partidas RL: {michiEval().episodes}</span>
              <span aria-hidden="true">·</span>
              <span class="tabular">No-derrotas: {michiEval().nonLossRatePct.toFixed(0)}%</span>
            </div>
            <button
              type="button"
              class={styles.btnPrimary}
              disabled={michiBusy()}
              onClick={() => handleMichiTrain(160)}
            >
              {michiBusy() ? 'Entrenando...' : 'Entrenar Self-Play (+160)'}
            </button>
            <button type="button" class={styles.btnSecondary} onClick={initMichiMode}>
              Reiniciar Red
            </button>
          </div>
        </Show>

        <Show when={gameMode() === 'rps'}>
          <div class={styles.toolbarRight}>
            <div class={styles.inlineMetrics}>
              <span class="tabular">Rondas: {rpsScore().rounds}</span>
              <span aria-hidden="true">·</span>
              <span class="tabular">
                Efectividad IA:{' '}
                {rpsScore().ai + rpsScore().human > 0
                  ? ((rpsScore().ai / (rpsScore().ai + rpsScore().human)) * 100).toFixed(0)
                  : '—'}
                %
              </span>
            </div>
            <button type="button" class={styles.btnSecondary} onClick={initRpsMode}>
              Reiniciar Memoria
            </button>
          </div>
        </Show>

        <Show when={gameMode() === 'racing'}>
          <div class={styles.toolbarRight}>
            <div class={styles.inlineMetrics}>
              <span class="tabular">Episodios: {raceStats().episodes}</span>
              <span aria-hidden="true">·</span>
              <span class="tabular">Zero-Shot inédita: {raceStats().zeroShotPct.toFixed(0)}%</span>
            </div>
            <button
              type="button"
              class={styles.btnPrimary}
              onClick={() => handleTrainDriver(16)}
            >
              Entrenar Piloto Universal (+16 ep.)
            </button>
            <button type="button" class={styles.btnSecondary} onClick={initRacingMode}>
              Reiniciar Piloto
            </button>
          </div>
        </Show>

        <Show when={gameMode() === 'micro_llm'}>
          <div class={styles.toolbarRight}>
            <div class={styles.inlineMetrics}>
              <span class="tabular">
                Vocab BPE: {qaStatus().vocabSize} · Reglas: {qaStatus().mergeCount}
              </span>
              <span aria-hidden="true">·</span>
              <span class="tabular">
                Precisión:{' '}
                {qaStatus().modelReady ? `${(qaStatus().accuracy * 100).toFixed(0)}%` : '—'}
              </span>
            </div>
            <button type="button" class={styles.btnSecondary} onClick={handleLearnBpe}>
              1. Aprender BPE
            </button>
            <button type="button" class={styles.btnPrimary} onClick={handleTrainQa}>
              2. Entrenar Red Q&A
            </button>
            <button type="button" class={styles.btnSecondary} onClick={initMicroLlmMode}>
              Reiniciar Micro-IA
            </button>
          </div>
        </Show>
      </div>

      {/* ================================================================= */}
      {/* MODO 1: MICHI (TIC-TAC-TOE) Q-LEARNING                            */}
      {/* ================================================================= */}
      <Show when={gameMode() === 'michi'}>
        <div class={styles.twoCol}>
          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Tablero de Michi contra Red Q-WASM</h2>
                <p class={styles.cardDesc}>
                  Red [27→96→64→9] entrenada con Bellman Minimax-TD y Replay Priorizado. Prioriza
                  rematar (+1.00) sobre defender (≤+0.65).
                </p>
              </div>
              <label class={styles.checkboxRow}>
                <input
                  type="checkbox"
                  checked={michiShowQ()}
                  onChange={(e) => setMichiShowQ(e.currentTarget.checked)}
                />
                <span>Ver valor Q</span>
              </label>
            </div>

            <div class={styles.michiLayout}>
              <div class={styles.michiGrid} role="grid" aria-label="Tablero 3 por 3 de Michi">
                <For each={michiBoard()}>
                  {(cell, idx) => {
                    const isWinCell = () => michiResult().line?.includes(idx()) ?? false;
                    const qVal = () => michiQPreview()[idx()] ?? 0;
                    const disabled = () =>
                      cell !== 0 || michiResult().winner !== null || michiResult().isDraw;
                    return (
                      <button
                        type="button"
                        class={`${styles.michiCell} ${isWinCell() ? styles.michiCellWin : ''}`}
                        disabled={disabled()}
                        onClick={() => handleMichiCellClick(idx())}
                        aria-label={`Casilla ${idx() + 1}`}
                      >
                        <Show when={cell === -1}>
                          <span class={styles.markX}>X</span>
                        </Show>
                        <Show when={cell === 1}>
                          <span class={styles.markO}>O</span>
                        </Show>
                        <Show when={cell === 0 && michiShowQ()}>
                          <span class={`${styles.cellQ} tabular`}>
                            Q {qVal() >= 0 ? `+${qVal().toFixed(2)}` : qVal().toFixed(2)}
                          </span>
                        </Show>
                      </button>
                    );
                  }}
                </For>
              </div>

              <div class={styles.statusBar}>
                <span>
                  {michiResult().winner === 1
                    ? 'Ganó la Red WASM (O)'
                    : michiResult().winner === -1
                      ? 'Ganaste tú (X)'
                      : michiResult().isDraw
                        ? 'Empate en el tablero'
                        : 'Tu turno (juegas con X)'}
                </span>
                <div class={styles.botRow}>
                  <button
                    type="button"
                    class={styles.btnSecondary}
                    onClick={() => {
                      const nextFirst = !michiHumanFirst();
                      setMichiHumanFirst(nextFirst);
                      resetMichiBoard(!nextFirst);
                    }}
                  >
                    {michiHumanFirst() ? 'Turno inicial: Tú' : 'Turno inicial: IA'}
                  </button>
                  <button
                    type="button"
                    class={styles.btnPrimary}
                    onClick={() => resetMichiBoard(!michiHumanFirst())}
                  >
                    Nueva Partida
                  </button>
                </div>
              </div>
            </div>
          </div>

          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Progreso de Aprendizaje Q-Network</h2>
                <p class={styles.cardDesc}>
                  Evaluación sin asistencia frente a jugador aleatorio y marcador de tus partidas
                </p>
              </div>
            </div>

            <div class={styles.statGrid}>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Victorias / No-derrota (Azar)</span>
                <div class={`${styles.statNum} tabular`}>
                  {michiEval().winRatePct.toFixed(0)}% / {michiEval().nonLossRatePct.toFixed(0)}%
                </div>
              </div>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Remate 1-mov / Bloqueo</span>
                <div class={`${styles.statNum} tabular`}>
                  {michiEval().tacticalWinPct.toFixed(0)}% / {michiEval().blockPct.toFixed(0)}%
                </div>
              </div>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Duelo humano (X / E / O)</span>
                <div class={`${styles.statNum} tabular`}>
                  {michiScore().human} / {michiScore().draw} / {michiScore().ai}
                </div>
              </div>
            </div>

            <LossChart
              history={michiHistory()}
              label="Tasa de No-Derrota (%) durante entrenamiento Self-Play"
            />
          </div>
        </div>
      </Show>

      {/* ================================================================= */}
      {/* MODO 2: PIEDRA, PAPEL O TIJERA                                    */}
      {/* ================================================================= */}
      <Show when={gameMode() === 'rps'}>
        <div class={styles.twoCol}>
          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Duelo Adaptativo: Piedra, Papel o Tijera</h2>
                <p class={styles.cardDesc}>
                  Red clasificadora [12→24→16→3] que aprende en tiempo real tus hábitos secuenciales
                  tras cada ronda.
                </p>
              </div>
            </div>

            <div class={styles.rpsChoices}>
              <For each={[0, 1, 2] as RpsMove[]}>
                {(mv) => (
                  <button
                    type="button"
                    class={styles.rpsBtn}
                    onClick={() => handleRpsPlay(mv)}
                  >
                    <span>{RPS_LABELS[mv]}</span>
                  </button>
                )}
              </For>
            </div>

            <div class={styles.rpsArena}>
              <div class={styles.rpsSide}>
                <span class={styles.rpsSideLbl}>Tu jugada</span>
                <span class={styles.rpsMove}>
                  {rpsHumanMove() !== null ? RPS_LABELS[rpsHumanMove()!] : '—'}
                </span>
              </div>
              <div class={styles.rpsVerdict}>{rpsVerdict()}</div>
              <div class={styles.rpsSide}>
                <span class={styles.rpsSideLbl}>ArenaWASM jugó</span>
                <span class={styles.rpsMove}>
                  {rpsAiMove() !== null ? RPS_LABELS[rpsAiMove()!] : '—'}
                </span>
              </div>
            </div>

            <div class={styles.probRow}>
              <span class={styles.statLbl}>
                Predicción de tu próxima jugada (antes de que lances):
              </span>
              <For each={[0, 1, 2]}>
                {(i) => {
                  const p = () => rpsProbs()[i] ?? 0.33;
                  return (
                    <div class={styles.probItem}>
                      <span>{RPS_LABELS[i]}</span>
                      <div class={styles.probTrack}>
                        <div class={styles.probFill} style={{ width: `${Math.round(p() * 100)}%` }} />
                      </div>
                      <span class="tabular">{(p() * 100).toFixed(0)}%</span>
                    </div>
                  );
                }}
              </For>
            </div>

            <div class={styles.botRow}>
              <select
                class={styles.select}
                aria-label="Perfil de bot rival para entrenar"
                value={rpsBotStyle()}
                onChange={(e) => setRpsBotStyle(e.currentTarget.value as RpsBotStyle)}
              >
                <option value="wsls">Bot psicológico (Repite si gana / Cambia si pierde)</option>
                <option value="cycle">Bot cíclico (Piedra → Papel → Tijera)</option>
                <option value="biased">Bot sesgado (65% Piedra)</option>
              </select>
              <button type="button" class={styles.btnPrimary} onClick={handleRpsSimulateBot}>
                Simular 60 rondas y aprender
              </button>
            </div>
          </div>

          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Marcador y Curva de Adaptación</h2>
                <p class={styles.cardDesc}>
                  Porcentaje de victorias de la red WASM excluyendo empates conforme detecta el patrón
                </p>
              </div>
            </div>

            <div class={styles.statGrid}>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Victorias WASM</span>
                <div class={`${styles.statNum} tabular`}>{rpsScore().ai}</div>
              </div>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Empates</span>
                <div class={`${styles.statNum} tabular`}>{rpsScore().draw}</div>
              </div>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Victorias Rival</span>
                <div class={`${styles.statNum} tabular`}>{rpsScore().human}</div>
              </div>
            </div>

            <LossChart
              history={rpsCurve()}
              label="Tasa de Victoria IA (%) — Base azar = 50%"
            />
          </div>
        </div>
      </Show>

      {/* ================================================================= */}
      {/* MODO 3: PISTA DE CARRERAS AUTÓNOMA                                */}
      {/* ================================================================= */}
      <Show when={gameMode() === 'racing'}>
        <div class={styles.twoCol}>
          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>
                  {trackDef().label} — 7 Sensores LiDAR (Generalización Aleatoria)
                </h2>
                <p class={styles.cardDesc}>
                  Red [8→40→24→2] entrenada con aumento espejo sobre circuitos procedurales para
                  conducir cualquier pista aleatoria sin reentrenar.
                </p>
              </div>
              <div class={styles.botRow}>
                <select
                  class={styles.select}
                  aria-label="Circuito de pruebas"
                  value={trackId()}
                  onChange={(e) => {
                    const next = e.currentTarget.value as TrackId;
                    setTrackId(next);
                    setCar(trackAgent.createInitialCar(buildTrackDefinition(next, trackSeed())));
                  }}
                >
                  <option value="oval">Óvalo de Velocidad</option>
                  <option value="chicane">Circuito Técnico S-Chicane</option>
                  <option value="random">Pista Aleatoria (Sin reentrenar)</option>
                </select>
                <button
                  type="button"
                  class={styles.btnSecondary}
                  onClick={handleNewRandomTrack}
                >
                  Nueva Pista Aleatoria
                </button>
              </div>
            </div>

            <svg
              class={styles.trackSvg}
              viewBox="0 0 640 380"
              role="img"
              aria-label="Pista de carreras con vehículo autónomo"
            >
              {/* Bordes exteriores claros y asfalto */}
              <path
                d={trackCenterPath()}
                fill="none"
                stroke="#e2e8f0"
                stroke-width={trackDef().halfWidth * 2 + 8}
                stroke-linejoin="round"
              />
              <path
                d={trackCenterPath()}
                fill="none"
                stroke="#334155"
                stroke-width={trackDef().halfWidth * 2}
                stroke-linejoin="round"
              />
              <path
                d={trackCenterPath()}
                fill="none"
                stroke="#64748b"
                stroke-width="2"
                stroke-dasharray="10 10"
              />
              {/* Línea de meta */}
              <line
                x1={trackDef().startX - trackDef().halfWidth}
                y1={trackDef().startY}
                x2={trackDef().startX + trackDef().halfWidth}
                y2={trackDef().startY}
                stroke="#f8fafc"
                stroke-width="4"
                stroke-dasharray="6 4"
              />

              {/* 5 Rayos LiDAR */}
              <For each={car().sensorEndpoints}>
                {(pt, i) => {
                  const dist = () => car().sensorDistances[i()] ?? 1;
                  const rayColor = () =>
                    dist() < 0.25 ? '#ef4444' : dist() < 0.55 ? '#f59e0b' : '#38bdf8';
                  return (
                    <>
                      <line
                        x1={car().x}
                        y1={car().y}
                        x2={pt.x}
                        y2={pt.y}
                        stroke={rayColor()}
                        stroke-width="1.6"
                        stroke-opacity="0.85"
                      />
                      <circle cx={pt.x} cy={pt.y} r="3" fill={rayColor()} />
                    </>
                  );
                }}
              </For>

              {/* Vehículo */}
              <polygon
                points={carPolygon()}
                fill={car().crashed ? '#ef4444' : '#0ea5e9'}
                stroke="#ffffff"
                stroke-width="1.5"
              />
            </svg>

            <div class={styles.driveControlsRow}>
              <div class={styles.segmented}>
                <button
                  type="button"
                  class={`${styles.segBtn} ${driveMode() === 'auto' ? styles.segBtnActive : ''}`}
                  onClick={() => setDriveMode('auto')}
                >
                  Piloto Autónomo WASM
                </button>
                <button
                  type="button"
                  class={`${styles.segBtn} ${driveMode() === 'manual' ? styles.segBtnActive : ''}`}
                  onClick={() => setDriveMode('manual')}
                >
                  Conducir Manual (Enseñar)
                </button>
              </div>

              <div class={styles.botRow}>
                <button
                  type="button"
                  class={styles.btnSecondary}
                  onClick={() => setDriveRunning((r) => !r)}
                >
                  {driveRunning() ? 'Pausar' : 'Reanudar'}
                </button>
                <button
                  type="button"
                  class={styles.btnSecondary}
                  onClick={() => {
                    setCar(trackAgent.createInitialCar(trackDef()));
                    setDriveRunning(true);
                  }}
                >
                  Ubicar en Meta
                </button>
              </div>
            </div>

            <Show when={driveMode() === 'manual'}>
              <div class={styles.touchPad}>
                <button
                  type="button"
                  class={`${styles.pedalBtn} ${keysHeld().left ? styles.pedalBtnActive : ''}`}
                  onPointerDown={() => setKeysHeld((k) => ({ ...k, left: true }))}
                  onPointerUp={() => setKeysHeld((k) => ({ ...k, left: false }))}
                  onPointerLeave={() => setKeysHeld((k) => ({ ...k, left: false }))}
                >
                  Izquierda (A / ←)
                </button>
                <button
                  type="button"
                  class={`${styles.pedalBtn} ${keysHeld().up ? styles.pedalBtnActive : ''}`}
                  onPointerDown={() => setKeysHeld((k) => ({ ...k, up: true }))}
                  onPointerUp={() => setKeysHeld((k) => ({ ...k, up: false }))}
                  onPointerLeave={() => setKeysHeld((k) => ({ ...k, up: false }))}
                >
                  Acelerar (W / ↑)
                </button>
                <button
                  type="button"
                  class={`${styles.pedalBtn} ${keysHeld().down ? styles.pedalBtnActive : ''}`}
                  onPointerDown={() => setKeysHeld((k) => ({ ...k, down: true }))}
                  onPointerUp={() => setKeysHeld((k) => ({ ...k, down: false }))}
                  onPointerLeave={() => setKeysHeld((k) => ({ ...k, down: false }))}
                >
                  Frenar (S / ↓)
                </button>
                <button
                  type="button"
                  class={`${styles.pedalBtn} ${keysHeld().right ? styles.pedalBtnActive : ''}`}
                  onPointerDown={() => setKeysHeld((k) => ({ ...k, right: true }))}
                  onPointerUp={() => setKeysHeld((k) => ({ ...k, right: false }))}
                  onPointerLeave={() => setKeysHeld((k) => ({ ...k, right: false }))}
                >
                  Derecha (D / →)
                </button>
              </div>
              <button
                type="button"
                class={styles.btnPrimary}
                disabled={raceStats().replaySamples < 8}
                onClick={handleTrainFromHuman}
              >
                Aprender de mi conducción ({raceStats().replaySamples} muestras grabadas)
              </button>
            </Show>
          </div>

          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Telemetría del Vehículo y 7 Sensores LiDAR</h2>
                <p class={styles.cardDesc}>
                  Lecturas egocéntricas de 8 dimensiones (7 haces LiDAR + velocidad) enviadas a la
                  red WASM sin coordenadas del mapa
                </p>
              </div>
            </div>

            <div class={styles.statGrid}>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Vueltas / Estado</span>
                <div class={`${styles.statNum} tabular`}>
                  {car().laps} · {car().crashed ? 'Choque' : 'En pista'}
                </div>
              </div>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Velocidad</span>
                <div class={`${styles.statNum} tabular`}>{(car().speed * 32).toFixed(0)} km/h</div>
              </div>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Giro / Gas</span>
                <div class={`${styles.statNum} tabular`}>
                  {lastControl().steer.toFixed(2)} / {lastControl().throttle.toFixed(2)}
                </div>
              </div>
            </div>

            <div class={styles.sensorGrid}>
              <For each={car().sensorDistances}>
                {(d, i) => (
                  <div class={styles.sensorItem}>
                    <span>{SENSOR_NAMES[i()]}</span>
                    <div class={styles.probTrack}>
                      <div class={styles.probFill} style={{ width: `${Math.round(d * 100)}%` }} />
                    </div>
                    <span class="tabular">{(d * 100).toFixed(0)}%</span>
                  </div>
                )}
              </For>
            </div>

            <LossChart
              history={raceHistory()}
              label="Avance Zero-Shot en Pista Inédita (%) por Episodios"
            />
          </div>
        </div>
      </Show>

      {/* ================================================================= */}
      {/* MODO 4: MICRO-IA (TOKENIZADOR BPE + Q&A NEURONAL WASM)            */}
      {/* ================================================================= */}
      <Show when={gameMode() === 'micro_llm'}>
        <div class={styles.twoCol}>
          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Micro-IA: Tokenizador BPE + Respuestas en WASM</h2>
                <p class={styles.cardDesc}>
                  1) Aprende fusiones de subpalabras (Byte-Pair Encoding) del corpus; 2) Entrena la
                  red neuronal [64→96→48→{qaStatus().qaCount}] para responder preguntas simples y
                  paráfrasis inéditas.
                </p>
              </div>
            </div>

            <form
              class={styles.qaPromptForm}
              onSubmit={(e) => {
                e.preventDefault();
                handleAskQa();
              }}
            >
              <input
                type="text"
                class={styles.qaInput}
                value={qaPrompt()}
                onInput={(e) => {
                  const v = e.currentTarget.value;
                  setQaPrompt(v);
                  setQaPrediction(qaAgent.ask(v));
                }}
                placeholder="Escribe una pregunta simple en español..."
                aria-label="Pregunta para la Micro-IA"
              />
              <button type="submit" class={styles.btnPrimary}>
                Preguntar
              </button>
            </form>

            <div class={styles.qaQuickGrid}>
              <For each={QUICK_QA_PROMPTS}>
                {(qp) => (
                  <button
                    type="button"
                    class={styles.qaQuickBtn}
                    onClick={() => handleAskQa(qp)}
                  >
                    {qp}
                  </button>
                )}
              </For>
            </div>

            <Show when={qaPrediction()}>
              {(pred) => (
                <>
                  <div class={styles.qaAnswerBox}>
                    <div class={styles.qaAnswerHead}>
                      <span class={styles.qaTopicTag}>{pred().topic}</span>
                      <span class={`${styles.qaConfidence} tabular`}>
                        Confianza WASM: {(pred().confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <p class={styles.qaAnswerText}>{pred().answer}</p>
                    <div class={styles.qaAltRow}>
                      <span>Alternativas:</span>
                      <For each={pred().alternatives}>
                        {(alt) => (
                          <span class="tabular">
                            {alt.topic} ({(alt.confidence * 100).toFixed(0)}%)
                          </span>
                        )}
                      </For>
                    </div>
                  </div>

                  <div class={styles.tokenSection}>
                    <div class={styles.qaAnswerHead}>
                      <span class={styles.statLbl}>
                        Tokenización BPE en vivo ({pred().tokenization.tokens.length} tokens ·
                        compresión {pred().tokenization.compressionRatio.toFixed(2)}×)
                      </span>
                    </div>
                    <div class={styles.tokenStream}>
                      <For each={pred().tokenization.tokens}>
                        {(tok, idx) => (
                          <span class={styles.tokenBox}>
                            <span>{tok}</span>
                            <span class={`${styles.tokenId} tabular`}>
                              #{pred().tokenization.ids[idx()]}
                            </span>
                          </span>
                        )}
                      </For>
                    </div>
                  </div>
                </>
              )}
            </Show>

            <Show when={qaTopMerges().length > 0}>
              <div class={styles.tokenSection}>
                <span class={styles.statLbl}>
                  Primeras fusiones BPE aprendidas (par más frecuente → subpalabra):
                </span>
                <div class={styles.mergeGrid}>
                  <For each={qaTopMerges()}>
                    {(m) => (
                      <div class={styles.mergeItem}>
                        <span>
                          {m.left}+{m.right}→{m.merged}
                        </span>
                        <span class="tabular">×{m.freq}</span>
                      </div>
                    )}
                  </For>
                </div>
              </div>
            </Show>
          </div>

          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Corpus, Vocabulario BPE y Enseñanza</h2>
                <p class={styles.cardDesc}>
                  {qaFeedback() ||
                    'Entrena el tokenizador y añade tus propios pares pregunta/respuesta para ampliar la Micro-IA.'}
                </p>
              </div>
            </div>

            <div class={styles.statGrid}>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Vocabulario BPE</span>
                <div class={`${styles.statNum} tabular`}>{qaStatus().vocabSize} tokens</div>
              </div>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Temas / Intenciones</span>
                <div class={`${styles.statNum} tabular`}>{qaStatus().qaCount} Q&A</div>
              </div>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Pérdida / Precisión</span>
                <div class={`${styles.statNum} tabular`}>
                  {qaStatus().modelReady
                    ? `${qaStatus().loss.toFixed(3)} · ${(qaStatus().accuracy * 100).toFixed(0)}%`
                    : 'Sin entrenar'}
                </div>
              </div>
            </div>

            <form class={styles.qaTeachForm} onSubmit={handleAddCustomQa}>
              <input
                type="text"
                class={styles.qaInput}
                value={newQaTopic()}
                onInput={(e) => setNewQaTopic(e.currentTarget.value)}
                placeholder="Tema corto (ej. Horario)"
                aria-label="Tema de la nueva pregunta"
              />
              <input
                type="text"
                class={styles.qaInput}
                value={newQaQuestion()}
                onInput={(e) => setNewQaQuestion(e.currentTarget.value)}
                placeholder="Pregunta ejemplo..."
                aria-label="Pregunta de ejemplo"
              />
              <input
                type="text"
                class={`${styles.qaInput} ${styles.qaTeachFull}`}
                value={newQaAnswer()}
                onInput={(e) => setNewQaAnswer(e.currentTarget.value)}
                placeholder="Respuesta que debe entregar la Micro-IA..."
                aria-label="Respuesta esperada"
              />
              <button type="submit" class={`${styles.btnSecondary} ${styles.qaTeachFull}`}>
                Añadir par Q&A al corpus local
              </button>
            </form>

            <div class={styles.qaCorpusList}>
              <For each={qaCorpusList()}>
                {(item) => (
                  <div class={styles.qaCorpusItem}>
                    <div class={styles.qaCorpusTop}>
                      <span>{item.topic}</span>
                      <span class="tabular">{item.prompts.length} ej.</span>
                    </div>
                    <div class={styles.qaCorpusPrompt}>{item.prompts.join(' · ')}</div>
                  </div>
                )}
              </For>
            </div>

            <LossChart
              history={qaHistory()}
              label="Pérdida Cross-Entropy de la Red Q&A por ronda de entrenamiento"
            />
          </div>
        </div>
      </Show>
    </section>
  );
};
