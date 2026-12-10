import { createEffect, createMemo, createSignal, For, onCleanup, type Component } from 'solid-js';
import { ArenaAIEngine } from '../../engine/aiEngine';
import { generateRegressionDataset } from '../../engine/datasets';
import { ActivationKind, type RegressionPreset, TaskKind } from '../../engine/types';
import { updateTelemetrySnapshot } from '../../state/engineStore';
import { LossChart, type LossPoint } from '../MetricsChart/LossChart';
import styles from '../../styles/RegressionLab.module.css';

interface RegressionLabProps {
  engine: ArenaAIEngine;
}

export const RegressionLab: Component<RegressionLabProps> = (props) => {
  const [preset, setPreset] = createSignal<RegressionPreset>('wave');
  const [activation, setActivation] = createSignal<ActivationKind>(ActivationKind.Tanh);
  const [learningRate, setLearningRate] = createSignal<number>(0.015);
  const [running, setRunning] = createSignal<boolean>(false);

  const [step, setStep] = createSignal<number>(0);
  const [mse, setMse] = createSignal<number>(0);
  const [params, setParams] = createSignal<number>(0);
  const [predictions, setPredictions] = createSignal<number[]>([]);
  const [history, setHistory] = createSignal<LossPoint[]>([]);

  let dataset = generateRegressionDataset('wave');
  let rafId = 0;

  const svgWidth = 560;
  const svgHeight = 310;
  const padX = 40;
  const padY = 24;

  const mapX = (x: number): number => padX + ((x + 1) / 2) * (svgWidth - padX * 2);
  const mapY = (y: number): number => padY + ((1.15 - y) / 2.3) * (svgHeight - padY * 2);

  const refreshPredictions = (): void => {
    const out = props.engine.predictBatch(dataset.inputs, dataset.samples, 1);
    const copy: number[] = new Array(dataset.samples);
    for (let i = 0; i < dataset.samples; i++) {
      copy[i] = out[i];
    }
    setPredictions(copy);
  };

  const resetModel = (): void => {
    setRunning(false);
    cancelAnimationFrame(rafId);

    dataset = generateRegressionDataset(preset());
    const count = props.engine.buildModel([1, 28, 28, 1], activation(), TaskKind.Regression, 99);
    props.engine.loadContinuousBatch(dataset.inputs, dataset.targets, dataset.samples);

    const stats = props.engine.trainEpochs(1, learningRate());
    setParams(count);
    setStep(stats.step);
    setMse(stats.loss);
    setHistory([{ step: stats.step, loss: stats.loss }]);
    updateTelemetrySnapshot(stats.telemetry);
    refreshPredictions();
  };

  const stepEpochs = (count: number): void => {
    const stats = props.engine.trainEpochs(count, learningRate());
    setStep(stats.step);
    setMse(stats.loss);
    setHistory((prev) => [...prev.slice(-119), { step: stats.step, loss: stats.loss }]);
    updateTelemetrySnapshot(stats.telemetry);
    refreshPredictions();
  };

  createEffect(() => {
    preset();
    activation();
    resetModel();
  });

  const loop = (): void => {
    if (!running()) return;
    stepEpochs(12);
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

  onCleanup(() => cancelAnimationFrame(rafId));

  const targetPath = createMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i < dataset.samples; i++) {
      pts.push(`${mapX(dataset.inputs[i]).toFixed(1)},${mapY(dataset.targets[i]).toFixed(1)}`);
    }
    return pts.join(' ');
  });

  const predPath = createMemo(() => {
    const pred = predictions();
    if (pred.length !== dataset.samples) return '';
    const pts: string[] = [];
    for (let i = 0; i < dataset.samples; i++) {
      const clampedY = Math.max(-1.15, Math.min(1.15, pred[i]));
      pts.push(`${mapX(dataset.inputs[i]).toFixed(1)},${mapY(clampedY).toFixed(1)}`);
    }
    return pts.join(' ');
  });

  const sampleDots = createMemo(() => {
    const out: Array<{ cx: number; cy: number }> = [];
    for (let i = 0; i < dataset.samples; i += 3) {
      out.push({
        cx: mapX(dataset.inputs[i]),
        cy: mapY(dataset.targets[i]),
      });
    }
    return out;
  });

  return (
    <section class={styles.layout}>
      <div class={styles.plotCard}>
        <div class={styles.cardHeader}>
          <div>
            <h2 class={styles.cardTitle}>Aproximación Continua de Funciones</h2>
            <p class={`${styles.formula} tabular`}>{dataset.formula}</p>
          </div>
          <div class={styles.legend}>
            <span class={styles.legendItem}>
              <span class={styles.lineTarget} aria-hidden="true" />
              Objetivo real
            </span>
            <span class={styles.legendItem}>
              <span class={styles.linePred} aria-hidden="true" />
              Red WASM
            </span>
          </div>
        </div>

        <svg
          class={styles.svg}
          viewBox={`0 0 ${svgWidth} ${svgHeight}`}
          role="img"
          aria-label="Comparativa entre función objetivo y aproximación neuronal"
        >
          <line
            x1={padX}
            y1={mapY(0)}
            x2={svgWidth - padX}
            y2={mapY(0)}
            stroke="var(--border-strong)"
            stroke-width="1"
          />
          <line
            x1={mapX(0)}
            y1={padY}
            x2={mapX(0)}
            y2={svgHeight - padY}
            stroke="var(--border-strong)"
            stroke-width="1"
          />
          <polyline
            fill="none"
            stroke="#94a3b8"
            stroke-width="2"
            stroke-dasharray="5 4"
            points={targetPath()}
          />
          <polyline
            fill="none"
            stroke="var(--accent-primary)"
            stroke-width="2.5"
            stroke-linejoin="round"
            points={predPath()}
          />
          <For each={sampleDots()}>
            {(dot) => (
              <circle cx={dot.cx} cy={dot.cy} r="2.8" fill="#475569" opacity="0.6" />
            )}
          </For>
        </svg>
      </div>

      <div class={styles.controlsCard}>
        <div class={styles.metricsStrip}>
          <div class={styles.metricCell}>
            <span class={styles.metricLabel}>Épocas</span>
            <span class={`${styles.metricValue} tabular`}>{step()}</span>
          </div>
          <div class={styles.metricCell}>
            <span class={styles.metricLabel}>Error MSE</span>
            <span class={`${styles.metricValue} tabular`}>{mse().toFixed(5)}</span>
          </div>
          <div class={styles.metricCell}>
            <span class={styles.metricLabel}>Parámetros</span>
            <span class={`${styles.metricValue} tabular`}>{params()}</span>
          </div>
        </div>

        <div class={styles.controlGroup}>
          <div class={styles.field}>
            <label class={styles.fieldLabel} for="reg-fn">Señal objetivo</label>
            <div class={styles.segmented} id="reg-fn">
              <button
                type="button"
                class={`${styles.segBtn} ${preset() === 'wave' ? styles.segBtnActive : ''}`}
                onClick={() => setPreset('wave')}
              >
                Armónica
              </button>
              <button
                type="button"
                class={`${styles.segBtn} ${preset() === 'step' ? styles.segBtnActive : ''}`}
                onClick={() => setPreset('step')}
              >
                Escalón
              </button>
              <button
                type="button"
                class={`${styles.segBtn} ${preset() === 'damped' ? styles.segBtnActive : ''}`}
                onClick={() => setPreset('damped')}
              >
                Amortiguada
              </button>
            </div>
          </div>

          <div class={styles.field}>
            <label class={styles.fieldLabel} for="reg-act">Activación oculta (1 → 28 → 28 → 1)</label>
            <select
              id="reg-act"
              class={styles.select}
              value={String(activation())}
              onChange={(e) => setActivation(Number(e.currentTarget.value) as ActivationKind)}
            >
              <option value={String(ActivationKind.Tanh)}>Tanh (recomendada)</option>
              <option value={String(ActivationKind.SiLU)}>SiLU / Swish</option>
              <option value={String(ActivationKind.ReLU)}>LeakyReLU</option>
              <option value={String(ActivationKind.Sigmoid)}>Sigmoid</option>
            </select>
          </div>

          <div class={styles.field}>
            <div class={styles.sliderHead}>
              <label class={styles.fieldLabel} for="reg-lr">Tasa de aprendizaje (Adam)</label>
              <span class={`${styles.sliderVal} tabular`}>{learningRate().toFixed(3)}</span>
            </div>
            <input
              id="reg-lr"
              type="range"
              min="0.005"
              max="0.04"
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
              {running() ? 'Pausar' : 'Entrenar señal'}
            </button>
            <button
              type="button"
              class={styles.btnSecondary}
              onClick={() => stepEpochs(20)}
              disabled={running()}
            >
              +20 pasos
            </button>
            <button type="button" class={styles.btnSecondary} onClick={resetModel}>
              Reiniciar
            </button>
          </div>
        </div>

        <div class={styles.chartBox}>
          <LossChart history={history()} label="Evolución del Error Cuadrático Medio (MSE)" />
        </div>
      </div>
    </section>
  );
};
