import { createEffect, createMemo, createSignal, For, Show, type Component } from 'solid-js';
import { ArenaAIEngine } from '../../engine/aiEngine';
import { computeSignalStd, createSindyDataset } from '../../engine/sindyDatasets';
import type { SindyDiscoveryResult, SindySystemPreset } from '../../engine/types';
import { updateTelemetrySnapshot } from '../../state/engineStore';
import {
  downloadTextFile,
  parseSindyTimeSeriesCsv,
  serializeCsv,
  type ImportedSindySeries,
} from '../../utils/csvTools';
import styles from '../../styles/SindyLab.module.css';

interface SindyLabProps {
  engine: ArenaAIEngine;
}

type SindyCategory = 'warehouse' | 'scientific';

interface ActiveSindySeries {
  isCustom: boolean;
  label: string;
  domainNote: string;
  trueEquations: string[];
  varNames: string[];
  dim: number;
  samples: number;
  dt: number;
  signalStd: number;
  trajectory: Float32Array;
  scaleFactors: number[];
}

const PRESETS: ReadonlyArray<{
  id: SindySystemPreset;
  category: SindyCategory;
  label: string;
}> = [
  { id: 'warehouse_inventory', category: 'warehouse', label: 'Efecto Látigo Stock' },
  { id: 'warehouse_cold_chain', category: 'warehouse', label: 'Cámara de Frío' },
  { id: 'warehouse_agv_congestion', category: 'warehouse', label: 'Congestión AGV/Sorter' },
  { id: 'damped_oscillator', category: 'scientific', label: 'Oscilador Amortiguado' },
  { id: 'lotka_volterra', category: 'scientific', label: 'Lotka–Volterra' },
  { id: 'van_der_pol', category: 'scientific', label: 'Van der Pol' },
  { id: 'lorenz', category: 'scientific', label: 'Lorenz 3D' },
];

export const SindyLab: Component<SindyLabProps> = (props) => {
  const [category, setCategory] = createSignal<SindyCategory>('warehouse');
  const [preset, setPreset] = createSignal<SindySystemPreset>('warehouse_inventory');
  const [polyOrder, setPolyOrder] = createSignal<number>(2);
  const [includeTrig, setIncludeTrig] = createSignal<boolean>(false);
  const [threshold, setThreshold] = createSignal<number>(0.12);
  const [noisePct, setNoisePct] = createSignal<number>(0);
  const [smoothPasses, setSmoothPasses] = createSignal<number>(0);
  const [minInclusionProb, setMinInclusionProb] = createSignal<number>(0);
  const [result, setResult] = createSignal<SindyDiscoveryResult | null>(null);
  const [importedSeries, setImportedSeries] = createSignal<
    (ImportedSindySeries & { fileName: string }) | null
  >(null);
  const [csvError, setCsvError] = createSignal<string | null>(null);
  const [csvNotice, setCsvNotice] = createSignal<string | null>(null);

  let sindyFileInput: HTMLInputElement | undefined;

  const visiblePresets = createMemo(() =>
    PRESETS.filter((item) => item.category === category())
  );

  const cleanDataset = createMemo(() => createSindyDataset(preset(), 0));
  const noiseStd = createMemo(() => (noisePct() / 100) * cleanDataset().signalStd);
  const presetDataset = createMemo(() => createSindyDataset(preset(), noiseStd()));

  const activeSeries = createMemo<ActiveSindySeries>(() => {
    const custom = importedSeries();
    if (custom) {
      const scaleNote = custom.wasScaled
        ? ` Escalado automático aplicado (${custom.varNames
            .map((n, i) => `${n}/=${custom.scaleFactors[i].toFixed(2)}`)
            .join(', ')}) para estabilidad numérica.`
        : '';
      return {
        isCustom: true,
        label: `Serie CSV: ${custom.fileName}`,
        domainNote: `${custom.samples} muestras · ${custom.dim} variables (${custom.varNames.join(
          ', '
        )}) · Δt = ${custom.dt.toFixed(4)}s.${scaleNote}`,
        trueEquations: [],
        varNames: custom.varNames,
        dim: custom.dim,
        samples: custom.samples,
        dt: custom.dt,
        signalStd: computeSignalStd(custom.trajectory),
        trajectory: custom.trajectory,
        scaleFactors: custom.scaleFactors,
      };
    }

    const ds = presetDataset();
    return {
      isCustom: false,
      label: ds.label,
      domainNote: ds.domainNote,
      trueEquations: ds.trueEquations,
      varNames: ds.varNames,
      dim: ds.dim,
      samples: ds.samples,
      dt: ds.dt,
      signalStd: ds.signalStd,
      trajectory: ds.trajectory,
      scaleFactors: new Array<number>(ds.dim).fill(1),
    };
  });

  const applyRecommendedPreset = (nextPreset: SindySystemPreset): void => {
    const ds = createSindyDataset(nextPreset, 0);
    setImportedSeries(null);
    setCsvError(null);
    setCsvNotice(null);
    setCategory(ds.category);
    setPreset(nextPreset);
    setPolyOrder(ds.recommendedPolyOrder);
    setThreshold(ds.recommendedThreshold);
    setIncludeTrig(false);
  };

  const selectCategory = (nextCat: SindyCategory): void => {
    if (category() === nextCat && !importedSeries()) return;
    setCategory(nextCat);
    const first = PRESETS.find((item) => item.category === nextCat);
    if (first) {
      applyRecommendedPreset(first.id);
    }
  };

  createEffect(() => {
    const ds = activeSeries();
    const res = props.engine.runSindyDiscovery({
      trajectory: ds.trajectory,
      samples: ds.samples,
      dim: ds.dim,
      dt: ds.dt,
      varNames: ds.varNames,
      polyOrder: polyOrder(),
      includeTrig: includeTrig(),
      threshold: threshold(),
      ridgeAlpha: 1e-4,
      stlsqIters: 10,
      smoothPasses: smoothPasses(),
      minInclusionProb: minInclusionProb(),
    });
    setResult(res);
    updateTelemetrySnapshot(res.telemetry);
  });

  const rk4NrmsePct = createMemo<number | null>(() => {
    const res = result();
    const ds = activeSeries();
    if (!res) return null;
    let sumSq = 0;
    let validCount = 0;
    const total = ds.samples * ds.dim;
    for (let i = 0; i < total; i++) {
      const obs = ds.trajectory[i];
      const sim = res.simulatedTrajectory[i];
      if (!Number.isFinite(sim) || Math.abs(sim) > 1e4) {
        return 999.9;
      }
      const d = sim - obs;
      sumSq += d * d;
      validCount++;
    }
    if (validCount === 0) return null;
    const rmse = Math.sqrt(sumSq / validCount);
    const denom = Math.max(1e-5, ds.signalStd);
    return Math.min(999.9, (rmse / denom) * 100);
  });

  const handleCsvImport = async (file: File | undefined): Promise<void> => {
    if (!file) return;
    setCsvError(null);
    setCsvNotice(null);
    try {
      const text = await file.text();
      const parsed = parseSindyTimeSeriesCsv(text);
      setImportedSeries({ ...parsed, fileName: file.name });
      setPolyOrder(2);
      setThreshold(0.1);
      setSmoothPasses(2);
      setMinInclusionProb(0.6);
      setCsvNotice(
        `Serie "${file.name}" cargada: ${parsed.samples} puntos, Δt=${parsed.dt.toFixed(4)}s.`
      );
    } catch (err) {
      setCsvError(err instanceof Error ? err.message : 'Error al procesar CSV temporal.');
    }
  };

  const downloadSindyTemplate = (): void => {
    const ds = activeSeries();
    const headers = ['t', ...ds.varNames];
    const rows: Array<Array<string | number>> = [];
    for (let i = 0; i < ds.samples; i++) {
      const row: Array<string | number> = [Number((i * ds.dt).toFixed(4))];
      for (let d = 0; d < ds.dim; d++) {
        row.push(Number((ds.trajectory[i * ds.dim + d] * ds.scaleFactors[d]).toFixed(5)));
      }
      rows.push(row);
    }
    const csv = serializeCsv(headers, rows);
    downloadTextFile('plantilla_sindy_serie_temporal.csv', csv, 'text/csv;charset=utf-8');
  };

  const exportSindyCurveCsv = (): void => {
    const ds = activeSeries();
    const res = result();
    if (!res) return;
    const headers = [
      't',
      ...ds.varNames.map((v) => `${v}_obs`),
      ...ds.varNames.map((v) => `${v}_rk4`),
    ];
    const rows: Array<Array<string | number>> = [];
    for (let i = 0; i < ds.samples; i++) {
      const row: Array<string | number> = [Number((i * ds.dt).toFixed(4))];
      for (let d = 0; d < ds.dim; d++) {
        row.push(Number((ds.trajectory[i * ds.dim + d] * ds.scaleFactors[d]).toFixed(5)));
      }
      for (let d = 0; d < ds.dim; d++) {
        const sim = res.simulatedTrajectory[i * ds.dim + d];
        row.push(Number.isFinite(sim) ? Number((sim * ds.scaleFactors[d]).toFixed(5)) : 'NaN');
      }
      rows.push(row);
    }
    downloadTextFile('trayectoria_sindy_rk4.csv', serializeCsv(headers, rows), 'text/csv;charset=utf-8');
  };

  const exportSindyJson = (): void => {
    const ds = activeSeries();
    const res = result();
    if (!res) return;
    const payload = {
      sistema: ds.label,
      dt: ds.dt,
      muestras: ds.samples,
      variables: ds.varNames,
      factoresEscala: ds.scaleFactors,
      ecuaciones: res.equations,
      r2Medio: res.meanR2,
      r2PorVariable: res.r2PerVar,
      nrmseRk4Pct: rk4NrmsePct(),
      terminosActivos: res.activeTerms,
      terminosBiblioteca: res.termLabels,
      matrizXi: Array.from(res.xiMatrix),
      probabilidadInclusion: Array.from(res.inclusionProbs),
    };
    downloadTextFile(
      'modelo_sindy_descubierto.json',
      JSON.stringify(payload, null, 2),
      'application/json;charset=utf-8'
    );
  };

  // Coordenadas SVG para Retrato de Fase (variables 0 y 1)
  const phasePaths = createMemo(() => {
    const ds = activeSeries();
    const res = result();
    if (!res) return { obsPath: '', simPath: '' };

    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;

    for (let i = 0; i < ds.samples; i++) {
      const ox = ds.trajectory[i * ds.dim];
      const oy = ds.trajectory[i * ds.dim + 1];
      if (ox < minX) minX = ox;
      if (ox > maxX) maxX = ox;
      if (oy < minY) minY = oy;
      if (oy > maxY) maxY = oy;
    }

    const spanX = Math.max(0.5, maxX - minX);
    const spanY = Math.max(0.5, maxY - minY);
    minX -= spanX * 0.1;
    maxX += spanX * 0.1;
    minY -= spanY * 0.1;
    maxY += spanY * 0.1;

    const w = 360;
    const h = 250;
    const pad = 22;

    const toPt = (x: number, y: number): string => {
      const cx = pad + ((x - minX) / (maxX - minX)) * (w - pad * 2);
      const cy = h - pad - ((y - minY) / (maxY - minY)) * (h - pad * 2);
      return `${Math.max(-50, Math.min(w + 50, cx)).toFixed(1)},${Math.max(-50, Math.min(h + 50, cy)).toFixed(1)}`;
    };

    const obsPts: string[] = [];
    const simPts: string[] = [];
    for (let i = 0; i < ds.samples; i++) {
      obsPts.push(toPt(ds.trajectory[i * ds.dim], ds.trajectory[i * ds.dim + 1]));
      const sx = res.simulatedTrajectory[i * ds.dim];
      const sy = res.simulatedTrajectory[i * ds.dim + 1];
      if (Number.isFinite(sx) && Number.isFinite(sy) && Math.abs(sx) < 500 && Math.abs(sy) < 500) {
        simPts.push(toPt(sx, sy));
      }
    }
    return { obsPath: obsPts.join(' '), simPath: simPts.join(' ') };
  });

  // Coordenadas SVG para Serie Temporal x0(t)
  const timePaths = createMemo(() => {
    const ds = activeSeries();
    const res = result();
    if (!res) return { obsPath: '', simPath: '' };

    let minV = Number.POSITIVE_INFINITY;
    let maxV = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < ds.samples; i++) {
      const v = ds.trajectory[i * ds.dim];
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const span = Math.max(0.5, maxV - minV);
    minV -= span * 0.1;
    maxV += span * 0.1;

    const w = 360;
    const h = 150;
    const pad = 20;

    const obsPts: string[] = [];
    const simPts: string[] = [];
    for (let i = 0; i < ds.samples; i++) {
      const cx = pad + (i / (ds.samples - 1)) * (w - pad * 2);
      const oy = h - pad - ((ds.trajectory[i * ds.dim] - minV) / (maxV - minV)) * (h - pad * 2);
      obsPts.push(`${cx.toFixed(1)},${oy.toFixed(1)}`);

      const sv = res.simulatedTrajectory[i * ds.dim];
      if (Number.isFinite(sv) && Math.abs(sv) < 500) {
        const sy = h - pad - ((sv - minV) / (maxV - minV)) * (h - pad * 2);
        simPts.push(`${cx.toFixed(1)},${Math.max(-30, Math.min(h + 30, sy)).toFixed(1)}`);
      }
    }
    return { obsPath: obsPts.join(' '), simPath: simPts.join(' ') };
  });

  return (
    <section class={styles.wrapper}>
      <div class={styles.toolbar}>
        <div class={styles.toolbarLeft}>
          <div class={styles.segmented} role="tablist" aria-label="Dominio de aplicación SINDy">
            <button
              type="button"
              role="tab"
              aria-selected={!activeSeries().isCustom && category() === 'warehouse'}
              class={`${styles.segBtn} ${!activeSeries().isCustom && category() === 'warehouse' ? styles.segBtnActive : ''}`}
              onClick={() => selectCategory('warehouse')}
            >
              Almacén (3)
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={!activeSeries().isCustom && category() === 'scientific'}
              class={`${styles.segBtn} ${!activeSeries().isCustom && category() === 'scientific' ? styles.segBtnActive : ''}`}
              onClick={() => selectCategory('scientific')}
            >
              Científico (4)
            </button>
          </div>

          <div class={styles.segmented} role="tablist" aria-label="Sistemas dinámicos SINDy">
            <For each={visiblePresets()}>
              {(item) => (
                <button
                  type="button"
                  role="tab"
                  aria-selected={!activeSeries().isCustom && preset() === item.id}
                  class={`${styles.segBtn} ${!activeSeries().isCustom && preset() === item.id ? styles.segBtnActive : ''}`}
                  onClick={() => applyRecommendedPreset(item.id)}
                >
                  {item.label}
                </button>
              )}
            </For>
          </div>
        </div>

        <Show when={result()}>
          {(res) => (
            <div class={styles.inlineMetrics}>
              <span class="tabular">R² medio: {res().meanR2.toFixed(5)}</span>
              <Show when={rk4NrmsePct() !== null}>
                <span aria-hidden="true">·</span>
                <span class="tabular">NRMSE RK4: {rk4NrmsePct()!.toFixed(2)}%</span>
              </Show>
              <span aria-hidden="true">·</span>
              <span class="tabular">
                Términos: {res().activeTerms}/{res().librarySize * res().dim}
              </span>
              <span aria-hidden="true">·</span>
              <span class="tabular">Scratch: {res().telemetry.scratchUsedBytes} B</span>
            </div>
          )}
        </Show>
      </div>

      <div class={styles.csvBar}>
        <div class={styles.csvActions}>
          <input
            ref={(el) => (sindyFileInput = el)}
            type="file"
            accept=".csv,text/csv"
            class={styles.hiddenFile}
            onChange={(e) => {
              const file = e.currentTarget.files?.[0];
              void handleCsvImport(file);
              e.currentTarget.value = '';
            }}
          />
          <button
            type="button"
            class={styles.btnGhost}
            onClick={() => sindyFileInput?.click()}
          >
            Importar Serie CSV
          </button>
          <button type="button" class={styles.btnGhost} onClick={downloadSindyTemplate}>
            Plantilla CSV
          </button>
          <button type="button" class={styles.btnGhost} onClick={exportSindyCurveCsv}>
            Exportar Curva CSV
          </button>
          <button type="button" class={styles.btnGhost} onClick={exportSindyJson}>
            Exportar Modelo JSON
          </button>
          <Show when={importedSeries()}>
            <button
              type="button"
              class={styles.btnGhost}
              onClick={() => applyRecommendedPreset(preset())}
            >
              Volver a Presets
            </button>
          </Show>
        </div>

        <Show when={csvNotice()}>{(msg) => <span class={styles.csvNotice}>{msg()}</span>}</Show>
      </div>

      <Show when={csvError()}>{(msg) => <div class={styles.csvError}>{msg()}</div>}</Show>

      <div class={styles.domainBanner}>
        <strong>{activeSeries().label}:</strong> {activeSeries().domainNote}
      </div>

      <div class={styles.twoCol}>
        <div class={styles.card}>
          <div class={styles.cardHeader}>
            <div>
              <h2 class={styles.cardTitle}>
                Retrato de Fase y Validación RK4 ({activeSeries().varNames[0]},{' '}
                {activeSeries().varNames[1]})
              </h2>
              <p class={styles.cardDesc}>
                Comparativa entre la trayectoria observada y la EDO simbólica integrada con RK4 en
                WASM
              </p>
            </div>
            <div class={styles.legend}>
              <span class={styles.legendItem}>
                <span class={styles.lineObs} aria-hidden="true" />
                Observado
              </span>
              <span class={styles.legendItem}>
                <span class={styles.lineSim} aria-hidden="true" />
                SINDy RK4
              </span>
            </div>
          </div>

          <svg class={styles.svgPhase} viewBox="0 0 360 250" role="img" aria-label="Retrato de fase">
            <polyline
              fill="none"
              stroke="#94a3b8"
              stroke-width="2"
              stroke-dasharray="4 3"
              points={phasePaths().obsPath}
            />
            <polyline
              fill="none"
              stroke="var(--accent-primary)"
              stroke-width="2.2"
              points={phasePaths().simPath}
            />
          </svg>

          <div class={styles.timeSubBlock}>
            <span class={styles.subLabel}>
              Evolución temporal {activeSeries().varNames[0]}(t) · Δt = {activeSeries().dt.toFixed(3)}s
            </span>
            <svg class={styles.svgTime} viewBox="0 0 360 150" role="img" aria-label="Serie temporal">
              <polyline
                fill="none"
                stroke="#94a3b8"
                stroke-width="1.8"
                stroke-dasharray="4 3"
                points={timePaths().obsPath}
              />
              <polyline
                fill="none"
                stroke="var(--accent-primary)"
                stroke-width="2"
                points={timePaths().simPath}
              />
            </svg>
          </div>

          <div class={styles.controlsGrid}>
            <div class={styles.field}>
              <label class={styles.fieldLabel} for="sindy-deg">
                Grado polinómico Θ(X)
              </label>
              <select
                id="sindy-deg"
                class={styles.select}
                value={String(polyOrder())}
                onChange={(e) => setPolyOrder(Number(e.currentTarget.value))}
              >
                <option value="1">Grado 1 (Lineal)</option>
                <option value="2">Grado 2 (Cuadrático)</option>
                <option value="3">Grado 3 (Cúbico)</option>
              </select>
            </div>

            <div class={styles.field}>
              <label class={styles.fieldLabel} for="sindy-smooth">
                Filtro Weak-SINDy + SG
              </label>
              <select
                id="sindy-smooth"
                class={styles.select}
                value={String(smoothPasses())}
                onChange={(e) => {
                  const val = Number(e.currentTarget.value);
                  setSmoothPasses(val);
                  if (val === 0) {
                    setMinInclusionProb(0);
                  } else if (val >= 2 && minInclusionProb() === 0) {
                    setMinInclusionProb(0.6);
                  }
                }}
              >
                <option value="0">0 — Exacto (Dif. finitas 4.º orden)</option>
                <option value="1">1 — Ligero (Weak-SINDy + SG w=3)</option>
                <option value="2">2 — Medio (Weak-SINDy + SG w=5)</option>
                <option value="3">3 — Alto 10–14% ruido (Weak-SINDy + SG w=6)</option>
                <option value="4">4 — Extremo 15–20% ruido (Ensemble + SG w=7)</option>
              </select>
            </div>

            <label class={styles.sliderField}>
              <div class={styles.sliderTop}>
                <span>Umbral dispersidad τ (STLSQ)</span>
                <span class="tabular">{threshold().toFixed(2)}</span>
              </div>
              <input
                type="range"
                min="0.02"
                max="0.60"
                step="0.01"
                value={threshold()}
                onInput={(e) => setThreshold(Number(e.currentTarget.value))}
              />
            </label>

            <label class={styles.sliderField}>
              <div class={styles.sliderTop}>
                <span>Poda Ensemble E-SINDy (mín. P)</span>
                <span class="tabular">{Math.round(minInclusionProb() * 100)}%</span>
              </div>
              <input
                type="range"
                min="0"
                max="0.85"
                step="0.05"
                value={minInclusionProb()}
                onInput={(e) => setMinInclusionProb(Number(e.currentTarget.value))}
              />
            </label>

            <label class={styles.sliderField}>
              <div class={styles.sliderTop}>
                <span>
                  {activeSeries().isCustom
                    ? 'Ruido sintético (desactivado en CSV)'
                    : 'Ruido de medición (% señal)'}
                </span>
                <span class="tabular">
                  {activeSeries().isCustom
                    ? 'Datos reales'
                    : `${noisePct()}% (σ=${noiseStd().toFixed(3)})`}
                </span>
              </div>
              <input
                type="range"
                min="0"
                max="20"
                step="1"
                disabled={activeSeries().isCustom}
                value={activeSeries().isCustom ? 0 : noisePct()}
                onInput={(e) => {
                  const pct = Number(e.currentTarget.value);
                  setNoisePct(pct);
                  if (pct === 0) {
                    setSmoothPasses(0);
                    setMinInclusionProb(0);
                  } else if (pct <= 4) {
                    setSmoothPasses(2);
                    setMinInclusionProb(0.55);
                  } else if (pct <= 11) {
                    setSmoothPasses(3);
                    setMinInclusionProb(0.6);
                  } else {
                    setSmoothPasses(4);
                    setMinInclusionProb(0.65);
                  }
                }}
              />
            </label>
          </div>

          <label class={styles.checkboxRow}>
            <input
              type="checkbox"
              checked={includeTrig()}
              onChange={(e) => setIncludeTrig(e.currentTarget.checked)}
            />
            <span>Añadir términos trigonométricos sin(x), cos(x) a la biblioteca</span>
          </label>
        </div>

        <div class={styles.card}>
          <div class={styles.cardHeader}>
            <div>
              <h2 class={styles.cardTitle}>Ecuaciones Descubiertas (STLSQ en f64)</h2>
              <p class={styles.cardDesc}>
                Identificación simbólica de la dinámica y matriz dispersa de coeficientes Ξ
              </p>
            </div>
          </div>

          <Show when={result()}>
            {(res) => (
              <>
                <div class={styles.eqCompare}>
                  <Show when={activeSeries().trueEquations.length > 0}>
                    <div class={styles.eqBlock}>
                      <span class={styles.eqKicker}>Modelo teórico real</span>
                      <For each={activeSeries().trueEquations}>
                        {(eq) => <div class={`${styles.eqLine} tabular`}>{eq}</div>}
                      </For>
                    </div>
                  </Show>

                  <div class={styles.eqBlockDiscovered}>
                    <span class={styles.eqKicker}>Descubierto por ArenaWASM SINDy</span>
                    <For each={res().equations}>
                      {(eq, idx) => (
                        <div class={styles.eqRow}>
                          <span class={`${styles.eqLineDisc} tabular`}>{eq}</span>
                          <span class={`${styles.r2Tag} tabular`}>
                            R² {(res().r2PerVar[idx()] ?? 0).toFixed(4)}
                          </span>
                        </div>
                      )}
                    </For>
                  </div>
                </div>

                <div class={styles.tableWrap}>
                  <table class={styles.table}>
                    <thead>
                      <tr>
                        <th>Término Θ(X)</th>
                        <For each={activeSeries().varNames}>
                          {(v) => <th class={styles.numCol}>d{v}/dt (P incl.)</th>}
                        </For>
                      </tr>
                    </thead>
                    <tbody>
                      <For each={res().termLabels}>
                        {(term, rowIdx) => {
                          const vals = () => {
                            const list: Array<{ coef: number; prob: number }> = [];
                            for (let d = 0; d < res().dim; d++) {
                              const idx = rowIdx() * res().dim + d;
                              list.push({
                                coef: res().xiMatrix[idx],
                                prob: res().inclusionProbs[idx] ?? 0,
                              });
                            }
                            return list;
                          };
                          const hasNonZero = () => vals().some((v) => Math.abs(v.coef) > 1e-6);
                          return (
                            <tr class={hasNonZero() ? styles.activeRow : styles.zeroRow}>
                              <td class="tabular">{term}</td>
                              <For each={vals()}>
                                {(cell) => (
                                  <td
                                    class={`${styles.numCol} tabular ${
                                      Math.abs(cell.coef) > 1e-6
                                        ? styles.coefActive
                                        : styles.coefZero
                                    }`}
                                  >
                                    {Math.abs(cell.coef) > 1e-6
                                      ? `${cell.coef.toFixed(4)} (${Math.round(cell.prob * 100)}%)`
                                      : cell.prob > 0.01
                                        ? `0 (${Math.round(cell.prob * 100)}%)`
                                        : '0'}
                                  </td>
                                )}
                              </For>
                            </tr>
                          );
                        }}
                      </For>
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </Show>
        </div>
      </div>
    </section>
  );
};
