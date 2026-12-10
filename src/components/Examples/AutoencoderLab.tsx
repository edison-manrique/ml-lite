import { createSignal, For, onCleanup, onMount, Show, type Component } from 'solid-js';
import { ArenaAIEngine } from '../../engine/aiEngine';
import { generateAutoencoderDataset } from '../../engine/datasets';
import { ActivationKind, TaskKind } from '../../engine/types';
import {
  benchmarkReport,
  setBenchmarkReport,
  updateTelemetrySnapshot,
} from '../../state/engineStore';
import styles from '../../styles/AutoencoderLab.module.css';

interface AutoencoderLabProps {
  engine: ArenaAIEngine;
}

interface LatentPoint {
  name: string;
  z1: number;
  z2: number;
}

export const AutoencoderLab: Component<AutoencoderLabProps> = (props) => {
  const dataset = generateAutoencoderDataset();

  const [step, setStep] = createSignal<number>(0);
  const [mse, setMse] = createSignal<number>(0);
  const [running, setRunning] = createSignal<boolean>(false);
  const [selectedIdx, setSelectedIdx] = createSignal<number>(0);
  const [reconstructed, setReconstructed] = createSignal<number[]>([]);
  const [latentPoints, setLatentPoints] = createSignal<LatentPoint[]>([]);

  let rafId = 0;

  const refreshOutputs = (): void => {
    const out = props.engine.predictBatch(dataset.inputs, dataset.samples, dataset.dim);
    const copy = new Array<number>(dataset.samples * dataset.dim);
    for (let i = 0; i < copy.length; i++) {
      copy[i] = out[i];
    }
    setReconstructed(copy);

    // Extraer coordenadas del cuello de botella 2D (capa 2: 8 -> 12 -> 2)
    const encoded = props.engine.encodeToLayer(dataset.inputs, dataset.samples, 2);
    const pts: LatentPoint[] = [];
    for (let i = 0; i < dataset.samples; i++) {
      pts.push({
        name: dataset.names[i],
        z1: encoded.data[i * 2],
        z2: encoded.data[i * 2 + 1],
      });
    }
    setLatentPoints(pts);
  };

  const resetAutoencoder = (): void => {
    setRunning(false);
    cancelAnimationFrame(rafId);

    props.engine.buildModel([8, 12, 2, 12, 8], ActivationKind.Tanh, TaskKind.Autoencoder, 77);
    props.engine.loadContinuousBatch(dataset.inputs, dataset.inputs, dataset.samples);

    const stats = props.engine.trainEpochs(1, 0.02);
    setStep(stats.step);
    setMse(stats.loss);
    updateTelemetrySnapshot(stats.telemetry);
    refreshOutputs();
  };

  const stepTrain = (count: number): void => {
    const stats = props.engine.trainEpochs(count, 0.02);
    setStep(stats.step);
    setMse(stats.loss);
    updateTelemetrySnapshot(stats.telemetry);
    refreshOutputs();
  };

  const loop = (): void => {
    if (!running()) return;
    stepTrain(15);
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

  const runBenchmarkHere = (): void => {
    setRunning(false);
    cancelAnimationFrame(rafId);
    const report = props.engine.runZeroAllocBenchmark(10000, dataset.samples, 0.02);
    setBenchmarkReport(report);
    const stats = props.engine.getStats();
    setStep(stats.step);
    setMse(stats.loss);
    updateTelemetrySnapshot(stats.telemetry);
    refreshOutputs();
  };

  onMount(() => {
    resetAutoencoder();
  });

  onCleanup(() => cancelAnimationFrame(rafId));

  const selectedOriginal = (): number[] => {
    const idx = selectedIdx();
    const out: number[] = [];
    for (let j = 0; j < dataset.dim; j++) {
      out.push(dataset.inputs[idx * dataset.dim + j]);
    }
    return out;
  };

  const selectedDecoded = (): number[] => {
    const idx = selectedIdx();
    const rec = reconstructed();
    if (rec.length === 0) return new Array(dataset.dim).fill(0);
    const out: number[] = [];
    for (let j = 0; j < dataset.dim; j++) {
      out.push(rec[idx * dataset.dim + j]);
    }
    return out;
  };

  return (
    <section class={styles.wrapper}>
      <div class={styles.twoCol}>
        <div class={styles.card}>
          <div class={styles.cardHead}>
            <div>
              <h2 class={styles.cardTitle}>Autoencoder 8D → 2D → 8D</h2>
              <p class={styles.cardSub}>
                Compresión de patrones de 8 canales a espacio latente 2D y reconstrucción Zero-Alloc
              </p>
            </div>
            <div class={styles.headStats}>
              <span class="tabular">Épocas: {step()}</span>
              <span aria-hidden="true">·</span>
              <span class="tabular">MSE: {mse().toFixed(5)}</span>
            </div>
          </div>

          <div class={styles.patternList} role="listbox" aria-label="Patrones de entrada">
            <For each={dataset.names}>
              {(name, i) => (
                <button
                  type="button"
                  class={`${styles.patternBtn} ${selectedIdx() === i() ? styles.patternBtnActive : ''}`}
                  onClick={() => setSelectedIdx(i())}
                >
                  {name}
                </button>
              )}
            </For>
          </div>

          <div class={styles.barsCompare}>
            <div class={styles.barColumn}>
              <h3 class={styles.colLabel}>Vector Original (8D)</h3>
              <div class={styles.barsGrid}>
                <For each={selectedOriginal()}>
                  {(val, idx) => (
                    <div class={styles.barItem}>
                      <div class={styles.barTrack}>
                        <div
                          class={styles.barFillOrig}
                          style={{ height: `${Math.max(2, Math.min(100, val * 100))}%` }}
                        />
                      </div>
                      <span class={`${styles.barVal} tabular`}>{val.toFixed(2)}</span>
                      <span class={styles.barIdx}>c{idx()}</span>
                    </div>
                  )}
                </For>
              </div>
            </div>

            <div class={styles.barColumn}>
              <h3 class={styles.colLabel}>Reconstrucción WASM (8D)</h3>
              <div class={styles.barsGrid}>
                <For each={selectedDecoded()}>
                  {(val, idx) => (
                    <div class={styles.barItem}>
                      <div class={styles.barTrack}>
                        <div
                          class={styles.barFillRecon}
                          style={{
                            height: `${Math.max(2, Math.min(100, Math.max(0, val) * 100))}%`,
                          }}
                        />
                      </div>
                      <span class={`${styles.barVal} tabular`}>{val.toFixed(2)}</span>
                      <span class={styles.barIdx}>r{idx()}</span>
                    </div>
                  )}
                </For>
              </div>
            </div>
          </div>

          <div class={styles.actionsRow}>
            <button
              type="button"
              class={running() ? styles.btnWarn : styles.btnPrimary}
              onClick={toggleRun}
            >
              {running() ? 'Pausar' : 'Entrenar Autoencoder'}
            </button>
            <button
              type="button"
              class={styles.btnSecondary}
              onClick={() => stepTrain(50)}
              disabled={running()}
            >
              +50 épocas
            </button>
            <button type="button" class={styles.btnSecondary} onClick={resetAutoencoder}>
              Reiniciar
            </button>
          </div>
        </div>

        <div class={styles.card}>
          <div class={styles.cardHead}>
            <div>
              <h2 class={styles.cardTitle}>Proyección Latente 2D (Cuello de Botella)</h2>
              <p class={styles.cardSub}>
                Activaciones directas de la capa oculta 2 sin asignar memoria adicional
              </p>
            </div>
          </div>

          <svg class={styles.latentSvg} viewBox="0 0 380 260" role="img" aria-label="Mapa latente 2D">
            <line x1="190" y1="16" x2="190" y2="244" stroke="var(--border-hairline)" stroke-width="1" />
            <line x1="20" y1="130" x2="360" y2="130" stroke="var(--border-hairline)" stroke-width="1" />
            <For each={latentPoints()}>
              {(pt, idx) => {
                const cx = 190 + pt.z1 * 140;
                const cy = 130 - pt.z2 * 96;
                const isSelected = selectedIdx() === idx();
                return (
                  <g onClick={() => setSelectedIdx(idx())} style={{ cursor: 'pointer' }}>
                    <circle
                      cx={cx}
                      cy={cy}
                      r={isSelected ? 6.5 : 4.5}
                      fill={isSelected ? 'var(--accent-primary)' : '#475569'}
                      stroke="#ffffff"
                      stroke-width="1.5"
                    />
                    <text
                      x={cx + 8}
                      y={cy + 4}
                      class={isSelected ? styles.latentLabelActive : styles.latentLabel}
                    >
                      {pt.name}
                    </text>
                  </g>
                );
              }}
            </For>
          </svg>

          <div class={styles.benchmarkSection}>
            <div class={styles.benchHeader}>
              <div>
                <h3 class={styles.benchTitle}>Auditoría de Rendimiento Zero-Alloc</h3>
                <p class={styles.benchSub}>
                  Ejecuta 10,000 iteraciones completas de entrenamiento dentro de WASM
                </p>
              </div>
              <button type="button" class={styles.btnSecondary} onClick={runBenchmarkHere}>
                Medir 10,000 pasos
              </button>
            </div>

            <Show
              when={benchmarkReport()}
              fallback={
                <p class={styles.benchPlaceholder}>
                  Pulsa "Medir 10,000 pasos" o "Ejecutar Benchmark" en la barra superior para auditar
                  el throughput real y verificar 0 bytes filtrados.
                </p>
              }
            >
              {(rep) => (
                <div class={styles.benchGrid}>
                  <div class={styles.benchItem}>
                    <span class={styles.benchKey}>Tiempo total</span>
                    <span class={`${styles.benchVal} tabular`}>{rep().elapsedMs.toFixed(2)} ms</span>
                  </div>
                  <div class={styles.benchItem}>
                    <span class={styles.benchKey}>Pasos / segundo</span>
                    <span class={`${styles.benchVal} tabular`}>
                      {Math.round(rep().stepsPerSecond).toLocaleString('es-ES')}
                    </span>
                  </div>
                  <div class={styles.benchItem}>
                    <span class={styles.benchKey}>Delta Arena Persistente</span>
                    <span class={`${styles.benchVal} tabular`}>
                      {rep().persistentBytesAfter - rep().persistentBytesBefore} B
                    </span>
                  </div>
                  <div class={styles.benchItem}>
                    <span class={styles.benchKey}>Estado Zero-Alloc</span>
                    <span
                      class={`${styles.benchVal} ${
                        rep().zeroAllocVerified ? styles.statusNominal : styles.statusError
                      }`}
                    >
                      {rep().zeroAllocVerified
                        ? 'Verificado (0 B retenidos)'
                        : `Fuga: ${rep().scratchBytesAfter} B`}
                    </span>
                  </div>
                </div>
              )}
            </Show>
          </div>
        </div>
      </div>
    </section>
  );
};
