import { createEffect, createSignal, onCleanup, onMount, type Component } from 'solid-js';
import { ArenaAIEngine } from '../../engine/aiEngine';
import { generateClassificationDataset } from '../../engine/datasets';
import {
  ActivationKind,
  type ClassificationPreset,
  TaskKind,
} from '../../engine/types';
import { updateTelemetrySnapshot } from '../../state/engineStore';
import { LossChart, type LossPoint } from '../MetricsChart/LossChart';
import styles from '../../styles/ClassificationLab.module.css';

interface ClassificationLabProps {
  engine: ArenaAIEngine;
}

const TOPOLOGIES: Record<string, number[]> = {
  compact: [2, 16, 16, 2],
  balanced: [2, 24, 24, 2],
  deep: [2, 24, 24, 16, 2],
};

const ACTIVATIONS: ReadonlyArray<{ id: ActivationKind; label: string }> = [
  { id: ActivationKind.Tanh, label: 'Tanh' },
  { id: ActivationKind.SiLU, label: 'SiLU / Swish' },
  { id: ActivationKind.ReLU, label: 'LeakyReLU' },
  { id: ActivationKind.Sigmoid, label: 'Sigmoid' },
];

const GRID_RES = 44;

export const ClassificationLab: Component<ClassificationLabProps> = (props) => {
  const [preset, setPreset] = createSignal<ClassificationPreset>('spiral');
  const [topoKey, setTopoKey] = createSignal<string>('balanced');
  const [activation, setActivation] = createSignal<ActivationKind>(ActivationKind.Tanh);
  const [learningRate, setLearningRate] = createSignal<number>(0.025);
  const [running, setRunning] = createSignal<boolean>(false);

  const [step, setStep] = createSignal<number>(0);
  const [loss, setLoss] = createSignal<number>(0);
  const [accuracy, setAccuracy] = createSignal<number>(0);
  const [totalParams, setTotalParams] = createSignal<number>(0);
  const [history, setHistory] = createSignal<LossPoint[]>([]);

  let canvasRef: HTMLCanvasElement | undefined;
  let rafId = 0;
  let dataset = generateClassificationDataset('spiral');

  const renderCanvas = (): void => {
    const canvas = canvasRef;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    const gridProbs = props.engine.predictGrid2D(-1.15, 1.15, -1.15, 1.15, GRID_RES);

    const cellW = w / GRID_RES;
    const cellH = h / GRID_RES;

    for (let row = 0; row < GRID_RES; row++) {
      // Invertir eje Y para coordenadas cartesianas estándar
      const yPixel = h - (row + 1) * cellH;
      for (let col = 0; col < GRID_RES; col++) {
        const p1 = gridProbs[row * GRID_RES + col];
        const p0 = 1 - p1;
        // Mezcla sobria azul cobalto (clase 1) vs ámbar cálido (clase 0) sobre lienzo claro
        const r = Math.round(248 * 0.45 + (p0 * 245 + p1 * 14) * 0.55);
        const g = Math.round(250 * 0.45 + (p0 * 158 + p1 * 165) * 0.55);
        const b = Math.round(252 * 0.45 + (p0 * 11 + p1 * 233) * 0.55);
        ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
        ctx.fillRect(col * cellW, yPixel, cellW + 0.6, cellH + 0.6);
      }
    }

    // Ejes de referencia sutiles
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.12)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    // Dibujar muestras del dataset
    for (let i = 0; i < dataset.samples; i++) {
      const x = dataset.inputs[i * 2];
      const y = dataset.inputs[i * 2 + 1];
      const cls = dataset.labels[i];

      const px = ((x + 1.15) / 2.3) * w;
      const py = h - ((y + 1.15) / 2.3) * h;

      ctx.beginPath();
      ctx.arc(px, py, 4, 0, Math.PI * 2);
      ctx.fillStyle = cls === 1 ? '#0369a1' : '#b45309';
      ctx.fill();
      ctx.lineWidth = 1.25;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
    }
  };

  const resetModel = (): void => {
    setRunning(false);
    cancelAnimationFrame(rafId);

    dataset = generateClassificationDataset(preset());
    const topology = TOPOLOGIES[topoKey()] ?? TOPOLOGIES.balanced;
    const params = props.engine.buildModel(
      topology,
      activation(),
      TaskKind.Classification,
      2026
    );
    props.engine.loadClassificationBatch(dataset.inputs, dataset.labels, dataset.samples);

    const stats = props.engine.trainEpochs(1, learningRate());
    setTotalParams(params);
    setStep(stats.step);
    setLoss(stats.loss);
    setAccuracy(stats.accuracy);
    setHistory([{ step: stats.step, loss: stats.loss }]);
    updateTelemetrySnapshot(stats.telemetry);
    renderCanvas();
  };

  const stepEpochs = (count: number): void => {
    const stats = props.engine.trainEpochs(count, learningRate());
    setStep(stats.step);
    setLoss(stats.loss);
    setAccuracy(stats.accuracy);
    setHistory((prev) => [...prev.slice(-119), { step: stats.step, loss: stats.loss }]);
    updateTelemetrySnapshot(stats.telemetry);
    renderCanvas();
  };

  createEffect(() => {
    // Reactivar reinicio determinista cuando cambian dataset, topología o activación
    preset();
    topoKey();
    activation();
    resetModel();
  });

  const loop = (): void => {
    if (!running()) return;
    stepEpochs(8);
    rafId = requestAnimationFrame(loop);
  };

  const toggleRun = (): void => {
    const next = !running();
    setRunning(next);
    if (next) {
      rafId = requestAnimationFrame(loop);
    } else {
      cancelAnimationFrame(rafId);
    }
  };

  onMount(() => {
    renderCanvas();
  });

  onCleanup(() => {
    cancelAnimationFrame(rafId);
  });

  return (
    <section class={styles.layout}>
      <div class={styles.canvasCard}>
        <div class={styles.cardHeader}>
          <div>
            <h2 class={styles.cardTitle}>Frontera de Decisión en Memoria Compartida</h2>
            <p class={styles.cardDesc}>{dataset.description}</p>
          </div>
          <div class={styles.legend}>
            <span class={styles.legendItem}>
              <span class={styles.swatchZero} aria-hidden="true" />
              Clase 0
            </span>
            <span class={styles.legendItem}>
              <span class={styles.swatchOne} aria-hidden="true" />
              Clase 1
            </span>
          </div>
        </div>

        <div class={styles.canvasFrame}>
          <canvas
            ref={canvasRef}
            width={520}
            height={420}
            class={styles.canvas}
            aria-label="Mapa de frontera de decisión 2D calculado en WebAssembly"
          />
        </div>
      </div>

      <div class={styles.controlsColumn}>
        <div class={styles.metricsStrip}>
          <div class={styles.metricCell}>
            <span class={styles.metricLabel}>Épocas</span>
            <span class={`${styles.metricValue} tabular`}>{step()}</span>
          </div>
          <div class={styles.metricCell}>
            <span class={styles.metricLabel}>Cross-Entropy</span>
            <span class={`${styles.metricValue} tabular`}>{loss().toFixed(4)}</span>
          </div>
          <div class={styles.metricCell}>
            <span class={styles.metricLabel}>Precisión</span>
            <span class={`${styles.metricValue} tabular`}>{(accuracy() * 100).toFixed(1)}%</span>
          </div>
          <div class={styles.metricCell}>
            <span class={styles.metricLabel}>Parámetros</span>
            <span class={`${styles.metricValue} tabular`}>{totalParams()}</span>
          </div>
        </div>

        <div class={styles.controlGroup}>
          <div class={styles.field}>
            <label class={styles.fieldLabel} for="cls-preset">Conjunto de datos</label>
            <div class={styles.segmented} id="cls-preset" role="group" aria-label="Conjunto de datos">
              <button
                type="button"
                class={`${styles.segBtn} ${preset() === 'spiral' ? styles.segBtnActive : ''}`}
                onClick={() => setPreset('spiral')}
              >
                Espiral
              </button>
              <button
                type="button"
                class={`${styles.segBtn} ${preset() === 'xor' ? styles.segBtnActive : ''}`}
                onClick={() => setPreset('xor')}
              >
                XOR
              </button>
              <button
                type="button"
                class={`${styles.segBtn} ${preset() === 'circles' ? styles.segBtnActive : ''}`}
                onClick={() => setPreset('circles')}
              >
                Anillos
              </button>
            </div>
          </div>

          <div class={styles.rowTwo}>
            <div class={styles.field}>
              <label class={styles.fieldLabel} for="cls-topo">Topología MLP</label>
              <select
                id="cls-topo"
                class={styles.select}
                value={topoKey()}
                onChange={(e) => setTopoKey(e.currentTarget.value)}
              >
                <option value="compact">2 → 16 → 16 → 2</option>
                <option value="balanced">2 → 24 → 24 → 2</option>
                <option value="deep">2 → 24 → 24 → 16 → 2</option>
              </select>
            </div>

            <div class={styles.field}>
              <label class={styles.fieldLabel} for="cls-act">Activación</label>
              <select
                id="cls-act"
                class={styles.select}
                value={String(activation())}
                onChange={(e) => setActivation(Number(e.currentTarget.value) as ActivationKind)}
              >
                {ACTIVATIONS.map((act) => (
                  <option value={String(act.id)}>{act.label}</option>
                ))}
              </select>
            </div>
          </div>

          <div class={styles.field}>
            <div class={styles.sliderHead}>
              <label class={styles.fieldLabel} for="cls-lr">Tasa de aprendizaje (Adam)</label>
              <span class={`${styles.sliderVal} tabular`}>{learningRate().toFixed(3)}</span>
            </div>
            <input
              id="cls-lr"
              type="range"
              min="0.005"
              max="0.06"
              step="0.005"
              value={learningRate()}
              onInput={(e) => setLearningRate(Number(e.currentTarget.value))}
              class={styles.slider}
            />
          </div>

          <div class={styles.buttonRow}>
            <button
              type="button"
              class={running() ? styles.btnWarn : styles.btnPrimary}
              onClick={toggleRun}
            >
              {running() ? 'Pausar' : 'Iniciar entrenamiento'}
            </button>
            <button
              type="button"
              class={styles.btnSecondary}
              onClick={() => stepEpochs(10)}
              disabled={running()}
            >
              +10 pasos
            </button>
            <button type="button" class={styles.btnSecondary} onClick={resetModel}>
              Reiniciar
            </button>
          </div>
        </div>

        <div class={styles.chartBox}>
          <LossChart history={history()} label="Convergencia Cross-Entropy" />
        </div>
      </div>
    </section>
  );
};
