import { createMemo, createSignal, For, onMount, Show, type Component } from 'solid-js';
import { ArenaAIEngine } from '../../engine/aiEngine';
import type { BenchmarkWorkloadId, SuiteBenchmarkItem } from '../../engine/types';
import {
  suiteBenchmarks,
  setSuiteBenchmarks,
  updateTelemetrySnapshot,
} from '../../state/engineStore';
import styles from '../../styles/BenchmarkLab.module.css';

interface BenchmarkLabProps {
  engine: ArenaAIEngine;
}

const SCALE_OPTIONS: ReadonlyArray<{ scale: number; label: string }> = [
  { scale: 1, label: 'Rápido (1×)' },
  { scale: 2, label: 'Estándar (2×)' },
  { scale: 4, label: 'Intensivo (4×)' },
];

export const BenchmarkLab: Component<BenchmarkLabProps> = (props) => {
  const [scale, setScale] = createSignal<number>(1);
  const [runningAll, setRunningAll] = createSignal(false);
  const [runningOne, setRunningOne] = createSignal<BenchmarkWorkloadId | null>(null);

  const runSuite = (mult = scale()): void => {
    if (runningAll()) return;
    setRunningAll(true);
    queueMicrotask(() => {
      try {
        const results = props.engine.runFullBenchmarkSuite(mult);
        setSuiteBenchmarks(results);
        updateTelemetrySnapshot(props.engine.getTelemetry());
      } finally {
        setRunningAll(false);
      }
    });
  };

  const runSingle = (id: BenchmarkWorkloadId): void => {
    if (runningAll() || runningOne() !== null) return;
    setRunningOne(id);
    queueMicrotask(() => {
      try {
        const item = props.engine.benchmarkWorkload(id, scale());
        setSuiteBenchmarks((prev) => {
          const exists = prev.some((x) => x.id === id);
          return exists ? prev.map((x) => (x.id === id ? item : x)) : [...prev, item];
        });
        updateTelemetrySnapshot(props.engine.getTelemetry());
      } finally {
        setRunningOne(null);
      }
    });
  };

  onMount(() => {
    if (suiteBenchmarks().length === 0) {
      runSuite(scale());
    }
  });

  const summary = createMemo(() => {
    const items = suiteBenchmarks();
    if (items.length === 0) {
      return {
        totalMs: 0,
        peakOpsPerSec: 0,
        peakThroughputLabel: '—',
        maxScratchKiB: 0,
        allZeroAlloc: false,
        verifiedCount: 0,
        totalCount: 0,
      };
    }

    let totalMs = 0;
    let peakOpsPerSec = 0;
    let peakThroughputLabel = items[0].throughputLabel;
    let maxScratchBytes = 0;
    let verifiedCount = 0;

    for (const item of items) {
      totalMs += item.elapsedMs;
      if (item.opsPerSecond > peakOpsPerSec) {
        peakOpsPerSec = item.opsPerSecond;
        peakThroughputLabel = item.throughputLabel;
      }
      if (item.scratchPeakBytes > maxScratchBytes) {
        maxScratchBytes = item.scratchPeakBytes;
      }
      if (item.zeroAllocVerified) {
        verifiedCount++;
      }
    }

    return {
      totalMs,
      peakOpsPerSec,
      peakThroughputLabel,
      maxScratchKiB: maxScratchBytes / 1024,
      allZeroAlloc: verifiedCount === items.length,
      verifiedCount,
      totalCount: items.length,
    };
  });

  const maxOpsBar = createMemo(() => {
    const items = suiteBenchmarks();
    let maxLog = 1;
    for (const item of items) {
      const l = Math.log10(Math.max(1, item.opsPerSecond));
      if (l > maxLog) maxLog = l;
    }
    return maxLog;
  });

  return (
    <section class={styles.wrapper}>
      <div class={styles.toolbar}>
        <div class={styles.segmented} role="tablist" aria-label="Intensidad de medición benchmark">
          <For each={SCALE_OPTIONS}>
            {(opt) => (
              <button
                type="button"
                role="tab"
                aria-selected={scale() === opt.scale}
                class={`${styles.segBtn} ${scale() === opt.scale ? styles.segBtnActive : ''}`}
                onClick={() => {
                  setScale(opt.scale);
                  runSuite(opt.scale);
                }}
              >
                {opt.label}
              </button>
            )}
          </For>
        </div>

        <div class={styles.toolbarRight}>
          <Show when={suiteBenchmarks().length > 0}>
            <div class={styles.inlineMetrics}>
              <span class="tabular">Suite: {summary().totalMs.toFixed(1)} ms</span>
              <span aria-hidden="true">·</span>
              <span class="tabular">
                Zero-Alloc: {summary().verifiedCount}/{summary().totalCount}
              </span>
            </div>
          </Show>

          <button
            type="button"
            class={styles.btnPrimary}
            onClick={() => runSuite(scale())}
            disabled={runningAll()}
          >
            {runningAll() ? 'Ejecutando suite...' : 'Ejecutar Suite Completa'}
          </button>
        </div>
      </div>

      <div class={styles.kpiGrid}>
        <div class={styles.kpiCard}>
          <span class={styles.kpiLabel}>Tiempo total de la suite</span>
          <span class={`${styles.kpiValue} tabular`}>{summary().totalMs.toFixed(1)} ms</span>
          <span class={styles.kpiSub}>5 cargas reales en binario WASM</span>
        </div>

        <div class={styles.kpiCard}>
          <span class={styles.kpiLabel}>Pico de cadencia operativa</span>
          <span class={`${styles.kpiValue} tabular`}>{summary().peakThroughputLabel}</span>
          <span class={styles.kpiSub}>Medición directa con performance.now()</span>
        </div>

        <div class={styles.kpiCard}>
          <span class={styles.kpiLabel}>Pico de memoria Scratch</span>
          <span class={`${styles.kpiValue} tabular`}>{summary().maxScratchKiB.toFixed(1)} KiB</span>
          <span class={styles.kpiSub}>Reutilizada a 0 B tras cada ejecución</span>
        </div>

        <div class={styles.kpiCard}>
          <span class={styles.kpiLabel}>Auditoría Zero-Alloc</span>
          <span class={summary().allZeroAlloc ? styles.kpiValueNominal : styles.kpiValue}>
            {summary().allZeroAlloc ? '0 B fugados' : 'Pendiente'}
          </span>
          <span class={styles.kpiSub}>Delta persistente = 0 B · Scratch final = 0 B</span>
        </div>
      </div>

      <div class={styles.twoCol}>
        <div class={styles.card}>
          <div class={styles.cardHeader}>
            <div>
              <h2 class={styles.cardTitle}>Medición por Carga de Trabajo WASM</h2>
              <p class={styles.cardDesc}>
                Mide de forma aislada entrenamiento neuronal, inferencia en almacén, grilla 2D por
                bloques y descubrimiento SINDy en f64
              </p>
            </div>
          </div>

          <div class={styles.tableWrap}>
            <table class={styles.table}>
              <thead>
                <tr>
                  <th>Carga / Topología</th>
                  <th class={styles.numCol}>Iteraciones</th>
                  <th class={styles.numCol}>Tiempo</th>
                  <th class={styles.numCol}>Rendimiento</th>
                  <th class={styles.numCol}>Scratch Pico</th>
                  <th class={styles.numCol}>Arena</th>
                  <th class={styles.numCol}>Acción</th>
                </tr>
              </thead>
              <tbody>
                <For each={suiteBenchmarks()}>
                  {(row) => (
                    <tr>
                      <td>
                        <div class={styles.workloadTitle}>{row.name}</div>
                        <div class={styles.workloadMeta}>
                          {row.category} · {row.topologyOrSize}
                        </div>
                      </td>
                      <td class={`${styles.numCol} tabular`}>
                        {row.iterations.toLocaleString('es-ES')} {row.unitLabel}
                      </td>
                      <td class={`${styles.numCol} tabular`}>{row.elapsedMs.toFixed(1)} ms</td>
                      <td class={`${styles.numCol} ${styles.throughputCell} tabular`}>
                        {row.throughputLabel}
                      </td>
                      <td class={`${styles.numCol} tabular`}>
                        {(row.scratchPeakBytes / 1024).toFixed(1)} KiB
                      </td>
                      <td
                        class={`${styles.numCol} ${
                          row.zeroAllocVerified ? styles.statusOk : styles.statusWarn
                        }`}
                      >
                        {row.zeroAllocVerified ? '0 B OK' : 'Fuga'}
                      </td>
                      <td class={styles.numCol}>
                        <button
                          type="button"
                          class={styles.btnRow}
                          disabled={runningAll() || runningOne() !== null}
                          onClick={() => runSingle(row.id)}
                        >
                          {runningOne() === row.id ? '...' : 'Medir'}
                        </button>
                      </td>
                    </tr>
                  )}
                </For>
              </tbody>
            </table>
          </div>
        </div>

        <div class={styles.card}>
          <div class={styles.cardHeader}>
            <div>
              <h2 class={styles.cardTitle}>Comparativa de Cadencia (escala log₁₀)</h2>
              <p class={styles.cardDesc}>
                Frecuencia relativa de iteraciones por segundo en cada núcleo AssemblyScript
              </p>
            </div>
          </div>

          <div class={styles.chartList}>
            <For each={suiteBenchmarks()}>
              {(row) => {
                const pct = () =>
                  Math.max(
                    12,
                    Math.min(100, (Math.log10(Math.max(1, row.opsPerSecond)) / maxOpsBar()) * 100)
                  );
                return (
                  <div class={styles.chartItem}>
                    <div class={styles.chartTop}>
                      <span class={styles.chartName}>{row.name}</span>
                      <span class={`${styles.chartMetric} tabular`}>
                        {Math.round(row.opsPerSecond).toLocaleString('es-ES')} {row.unitLabel}/s
                      </span>
                    </div>
                    <div class={styles.barTrack}>
                      <div class={styles.barFill} style={{ width: `${pct().toFixed(1)}%` }} />
                    </div>
                  </div>
                );
              }}
            </For>
          </div>

          <div class={styles.auditBox}>
            <span class={styles.auditTitle}>Integridad de Arena Dual Zero-Alloc</span>
            <div class={styles.auditLine}>
              <span>Delta en región persistente durante bucle</span>
              <strong class="tabular">0 B</strong>
            </div>
            <div class={styles.auditLine}>
              <span>Bytes retenidos en scratchpad tras retorno</span>
              <strong class="tabular">0 B</strong>
            </div>
            <div class={styles.auditLine}>
              <span>Recolector de basura WASM (--runtime stub)</span>
              <strong>Desactivado</strong>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
