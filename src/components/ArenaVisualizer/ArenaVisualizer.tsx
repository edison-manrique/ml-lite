import { createMemo, Show, type Component } from 'solid-js';
import type { ArenaTelemetry } from '../../engine/types';
import styles from '../../styles/ArenaVisualizer.module.css';

interface ArenaVisualizerProps {
  telemetry: ArenaTelemetry | null;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

function formatHex(addr: number): string {
  return `0x${addr.toString(16).toUpperCase().padStart(6, '0')}`;
}

export const ArenaVisualizer: Component<ArenaVisualizerProps> = (props) => {
  const persistentPct = createMemo(() => {
    const t = props.telemetry;
    if (!t || t.persistentCapacityBytes === 0) return 0;
    return Math.min(100, (t.persistentUsedBytes / t.persistentCapacityBytes) * 100);
  });

  const scratchPeakPct = createMemo(() => {
    const t = props.telemetry;
    if (!t || t.scratchCapacityBytes === 0) return 0;
    return Math.min(100, (t.scratchPeakBytes / t.scratchCapacityBytes) * 100);
  });

  return (
    <section class={styles.panel} aria-label="Estado de la memoria lineal WASM">
      <div class={styles.headerRow}>
        <div>
          <h2 class={styles.title}>Mapa de Memoria Lineal Zero-Alloc</h2>
          <p class={styles.subtitle}>
            Asignación bump-pointer alineada a 16 bytes compilada con runtime stub sin Garbage Collector
          </p>
        </div>
        <Show when={props.telemetry}>
          {(t) => (
            <div class={styles.metaInline}>
              <span>Memoria lineal: {formatBytes(t().totalLinearBytes)}</span>
              <span aria-hidden="true">·</span>
              <span>Scratch activo tras retorno: {t().scratchUsedBytes} B</span>
            </div>
          )}
        </Show>
      </div>

      <Show
        when={props.telemetry}
        fallback={<div class={styles.emptyState}>Inicializando memoria lineal WebAssembly...</div>}
      >
        {(t) => (
          <div class={styles.grid}>
            <div class={styles.regionBlock}>
              <div class={styles.regionTop}>
                <span class={styles.regionName}>01. Arena Persistente (Pesos, Adam y Buffers I/O)</span>
                <span class={`${styles.regionAddress} tabular`}>
                  {formatHex(t().persistentBase)}
                </span>
              </div>
              <div class={styles.barTrack}>
                <div
                  class={styles.barFillPersistent}
                  style={{ width: `${Math.max(1.5, persistentPct())}%` }}
                />
              </div>
              <div class={styles.metricsRow}>
                <span class="tabular">
                  Usado: {formatBytes(t().persistentUsedBytes)} / {formatBytes(t().persistentCapacityBytes)}
                </span>
                <span class="tabular">Bloques reservados: {t().persistentAllocs}</span>
              </div>
            </div>

            <div class={styles.regionBlock}>
              <div class={styles.regionTop}>
                <span class={styles.regionName}>02. Arena Scratchpad (Activaciones y Gradientes O(1))</span>
                <span class={`${styles.regionAddress} tabular`}>
                  {formatHex(t().scratchBase)}
                </span>
              </div>
              <div class={styles.barTrack}>
                <div
                  class={styles.barFillScratchPeak}
                  style={{ width: `${Math.max(1.5, scratchPeakPct())}%` }}
                />
              </div>
              <div class={styles.metricsRow}>
                <span class="tabular">
                  Pico máximo: {formatBytes(t().scratchPeakBytes)} · Retenido: {t().scratchUsedBytes} B
                </span>
                <span class="tabular">Reutilizaciones: {t().scratchAllocs.toLocaleString('es-ES')}</span>
              </div>
            </div>
          </div>
        )}
      </Show>
    </section>
  );
};
