import { createEffect, createMemo, createSignal, For, Show, type Component } from 'solid-js';
import { ArenaAIEngine } from '../../engine/aiEngine';
import {
  createDemandForecastDataset,
  createSlottingDataset,
  createWarehouseAuditDataset,
  denormalizeDemandTarget,
  normalizeAuditVector,
  normalizeDemandFeatures,
  normalizeSlottingFeatures,
  type AuditOperationRecord,
  type DemandSkuRecord,
  type SkuSlottingRecord,
} from '../../engine/logisticsDatasets';
import { ActivationKind, TaskKind } from '../../engine/types';
import { updateTelemetrySnapshot } from '../../state/engineStore';
import {
  downloadTextFile,
  parseAuditCsv,
  parseDemandCsv,
  parseSlottingCsv,
  serializeCsv,
} from '../../utils/csvTools';
import { LossChart, type LossPoint } from '../MetricsChart/LossChart';
import styles from '../../styles/LogisticsLab.module.css';

interface LogisticsLabProps {
  engine: ArenaAIEngine;
}

type LogisticsUseCase = 'slotting' | 'demand' | 'audit';

const ZONE_LABELS = ['Zona A · Picking Rápido', 'Zona B · Estantería Media', 'Zona C · Reserva Alta'];
const ZONE_SHORT = ['Zona A', 'Zona B', 'Zona C'];
const MAX_TABLE_RENDER = 150;

export const LogisticsLab: Component<LogisticsLabProps> = (props) => {
  const [useCase, setUseCase] = createSignal<LogisticsUseCase>('slotting');
  const [epochs, setEpochs] = createSignal<number>(0);
  const [loss, setLoss] = createSignal<number>(0);
  const [metricVal, setMetricVal] = createSignal<number>(0);
  const [history, setHistory] = createSignal<LossPoint[]>([]);
  const [csvError, setCsvError] = createSignal<string | null>(null);
  const [csvNotice, setCsvNotice] = createSignal<string | null>(null);

  // --- Estado Caso 1: Slotting ABC ---
  const slottingDs = createSlottingDataset();
  const [slottingRows, setSlottingRows] = createSignal<SkuSlottingRecord[]>(slottingDs.previewRows);
  const [customSlottingFile, setCustomSlottingFile] = createSignal<string | null>(null);
  const [simPicks, setSimPicks] = createSignal<number>(165);
  const [simWeight, setSimWeight] = createSignal<number>(3.4);
  const [simVolume, setSimVolume] = createSignal<number>(9.5);
  const [simCoPick, setSimCoPick] = createSignal<number>(78);
  const [simCv, setSimCv] = createSignal<number>(0.22);
  const [slottingRowsPred, setSlottingRowsPred] = createSignal<
    Array<{ predictedZone: number; confidence: number }>
  >([]);
  const [simZoneResult, setSimZoneResult] = createSignal<{
    zone: number;
    probs: [number, number, number];
  }>({ zone: 0, probs: [0.9, 0.08, 0.02] });

  // --- Estado Caso 2: Predicción de Demanda ---
  const demandDs = createDemandForecastDataset();
  const [demandCatalog, setDemandCatalog] = createSignal<DemandSkuRecord[]>(demandDs.catalogSkus);
  const [customDemandFile, setCustomDemandFile] = createSignal<string | null>(null);
  const [simLastWeek, setSimLastWeek] = createSignal<number>(210);
  const [simTrend, setSimTrend] = createSignal<number>(22);
  const [simSeason, setSimSeason] = createSignal<number>(1.3);
  const [simLeadTime, setSimLeadTime] = createSignal<number>(6);
  const [simTransit, setSimTransit] = createSignal<number>(40);
  const [simStock, setSimStock] = createSignal<number>(150);
  const [demandRowsPred, setDemandRowsPred] = createSignal<number[]>([]);
  const [simDemandPred, setSimDemandPred] = createSignal<number>(0);

  // --- Estado Caso 3: Auditoría de Báscula / Picking ---
  const auditDs = createWarehouseAuditDataset();
  const [auditRecords, setAuditRecords] = createSignal<AuditOperationRecord[]>(auditDs.auditRecords);
  const [customAuditFile, setCustomAuditFile] = createSignal<string | null>(null);
  const [auditThreshold, setAuditThreshold] = createSignal<number>(0.06);
  const [auditErrors, setAuditErrors] = createSignal<number[]>([]);
  const [scanDeclaredKg, setScanDeclaredKg] = createSignal<number>(15.0);
  const [scanScaleKg, setScanScaleKg] = createSignal<number>(9.8);
  const [scanVolumeDm3, setScanVolumeDm3] = createSignal<number>(29.0);
  const [scanPickSec, setScanPickSec] = createSignal<number>(28);
  const [scanUnits, setScanUnits] = createSignal<number>(6);
  const [scanErrorVal, setScanErrorVal] = createSignal<number>(0);

  let slottingFileInput: HTMLInputElement | undefined;
  let demandFileInput: HTMLInputElement | undefined;
  let auditFileInput: HTMLInputElement | undefined;

  const selectUseCase = (next: LogisticsUseCase): void => {
    setCsvError(null);
    setCsvNotice(null);
    setUseCase(next);
  };

  const evalSlotting = (): void => {
    const rowsData = slottingRows();
    const count = rowsData.length;
    const batchIn = new Float32Array(count * slottingDs.featureDim);
    for (let i = 0; i < count; i++) {
      const r = rowsData[i];
      const norm = normalizeSlottingFeatures(
        r.picksPerDay,
        r.weightKg,
        r.volumeDm3,
        r.coPickPct,
        r.demandCv
      );
      for (let f = 0; f < 5; f++) batchIn[i * 5 + f] = norm[f];
    }

    const probs = props.engine.predictBatch(batchIn, count, 3);
    const rows: Array<{ predictedZone: number; confidence: number }> = [];
    for (let i = 0; i < count; i++) {
      const p0 = probs[i * 3];
      const p1 = probs[i * 3 + 1];
      const p2 = probs[i * 3 + 2];
      let best = 0;
      let bestP = p0;
      if (p1 > bestP) {
        best = 1;
        bestP = p1;
      }
      if (p2 > bestP) {
        best = 2;
        bestP = p2;
      }
      rows.push({ predictedZone: best, confidence: bestP });
    }
    setSlottingRowsPred(rows);

    const norm = normalizeSlottingFeatures(
      simPicks(),
      simWeight(),
      simVolume(),
      simCoPick(),
      simCv()
    );
    const singleIn = new Float32Array(norm);
    const singleOut = props.engine.predictBatch(singleIn, 1, 3);
    const p: [number, number, number] = [singleOut[0], singleOut[1], singleOut[2]];
    let z = 0;
    if (p[1] > p[z]) z = 1;
    if (p[2] > p[z]) z = 2;
    setSimZoneResult({ zone: z, probs: p });
  };

  const evalDemand = (): void => {
    const skus = demandCatalog();
    const batch = new Float32Array(skus.length * demandDs.featureDim);
    skus.forEach((s, idx) => {
      const norm = normalizeDemandFeatures(
        s.lastWeekUnits,
        s.trendPct,
        s.seasonality,
        s.leadTimeDays,
        s.inTransitUnits
      );
      for (let f = 0; f < 5; f++) batch[idx * 5 + f] = norm[f];
    });
    const preds = props.engine.predictBatch(batch, skus.length, 1);
    const list: number[] = [];
    for (let i = 0; i < skus.length; i++) {
      list.push(Math.round(denormalizeDemandTarget(preds[i])));
    }
    setDemandRowsPred(list);

    const simNorm = new Float32Array(
      normalizeDemandFeatures(
        simLastWeek(),
        simTrend(),
        simSeason(),
        simLeadTime(),
        simTransit()
      )
    );
    const singlePred = props.engine.predictBatch(simNorm, 1, 1);
    setSimDemandPred(Math.round(denormalizeDemandTarget(singlePred[0])));
  };

  const evalAudit = (): void => {
    const recs = auditRecords();
    const batch = new Float32Array(recs.length * auditDs.featureDim);
    for (let i = 0; i < recs.length; i++) {
      const r = recs[i];
      const v = normalizeAuditVector(
        r.declaredKg,
        r.scaleKg,
        r.volumeDm3,
        r.pickSeconds,
        r.unitsPerLine
      );
      for (let f = 0; f < 5; f++) batch[i * 5 + f] = v[f];
    }

    const errs = props.engine.evaluateSampleErrors(batch, recs.length);
    const list: number[] = [];
    for (let i = 0; i < recs.length; i++) {
      list.push(errs[i]);
    }
    setAuditErrors(list);

    const vec = new Float32Array(
      normalizeAuditVector(
        scanDeclaredKg(),
        scanScaleKg(),
        scanVolumeDm3(),
        scanPickSec(),
        scanUnits()
      )
    );
    const singleErr = props.engine.evaluateSampleErrors(vec, 1);
    setScanErrorVal(singleErr[0]);
  };

  const initAndTrainCurrentCase = (): void => {
    const mode = useCase();
    if (mode === 'slotting') {
      props.engine.buildModel([5, 24, 16, 3], ActivationKind.SiLU, TaskKind.Classification, 404);
      props.engine.loadClassificationBatch(slottingDs.inputs, slottingDs.labels, slottingDs.samples);
      const stats = props.engine.trainMiniBatch(16, 24, 0.014, 1e-4);
      setEpochs(16);
      setLoss(stats.loss);
      setMetricVal(stats.accuracy);
      setHistory([{ step: 16, loss: stats.loss }]);
      updateTelemetrySnapshot(stats.telemetry);
      evalSlotting();
    } else if (mode === 'demand') {
      props.engine.buildModel([5, 28, 16, 1], ActivationKind.Tanh, TaskKind.Regression, 505);
      props.engine.loadContinuousBatch(demandDs.inputs, demandDs.targets, demandDs.samples);
      const stats = props.engine.trainMiniBatch(18, 22, 0.012, 1e-4);
      setEpochs(18);
      setLoss(stats.loss);
      setMetricVal(stats.accuracy);
      setHistory([{ step: 18, loss: stats.loss }]);
      updateTelemetrySnapshot(stats.telemetry);
      evalDemand();
    } else {
      props.engine.buildModel([5, 10, 2, 10, 5], ActivationKind.Tanh, TaskKind.Autoencoder, 606);
      props.engine.loadContinuousBatch(
        auditDs.nominalInputs,
        auditDs.nominalInputs,
        auditDs.nominalSamples
      );
      const stats = props.engine.trainMiniBatch(24, 20, 0.018, 1e-5);
      setEpochs(24);
      setLoss(stats.loss);
      setMetricVal(stats.accuracy);
      setHistory([{ step: 24, loss: stats.loss }]);
      updateTelemetrySnapshot(stats.telemetry);
      evalAudit();
    }
  };

  const trainMoreEpochs = (count: number): void => {
    const mode = useCase();
    const mb = mode === 'slotting' ? 24 : mode === 'demand' ? 22 : 20;
    const lr = mode === 'slotting' ? 0.012 : mode === 'demand' ? 0.01 : 0.015;
    const stats = props.engine.trainMiniBatch(count, mb, lr, 1e-4);
    const nextEp = epochs() + count;
    setEpochs(nextEp);
    setLoss(stats.loss);
    setMetricVal(stats.accuracy);
    setHistory((prev) => [...prev.slice(-90), { step: nextEp, loss: stats.loss }]);
    updateTelemetrySnapshot(stats.telemetry);

    if (mode === 'slotting') evalSlotting();
    else if (mode === 'demand') evalDemand();
    else evalAudit();
  };

  createEffect(() => {
    useCase();
    initAndTrainCurrentCase();
  });

  createEffect(() => {
    if (useCase() !== 'slotting') return;
    simPicks();
    simWeight();
    simVolume();
    simCoPick();
    simCv();
    evalSlotting();
  });

  createEffect(() => {
    if (useCase() !== 'demand') return;
    simLastWeek();
    simTrend();
    simSeason();
    simLeadTime();
    simTransit();
    simStock();
    evalDemand();
  });

  createEffect(() => {
    if (useCase() !== 'audit') return;
    scanDeclaredKg();
    scanScaleKg();
    scanVolumeDm3();
    scanPickSec();
    scanUnits();
    evalAudit();
  });

  // --- Resúmenes KPI en tiempo real por lote ---
  const slottingSummary = createMemo(() => {
    const preds = slottingRowsPred();
    let a = 0;
    let b = 0;
    let c = 0;
    for (let i = 0; i < preds.length; i++) {
      if (preds[i].predictedZone === 0) a++;
      else if (preds[i].predictedZone === 1) b++;
      else c++;
    }
    return { total: preds.length, a, b, c };
  });

  const demandCalculations = createMemo(() => {
    const skus = demandCatalog();
    const preds = demandRowsPred();
    let atRisk = 0;
    let totalOrderUnits = 0;
    const items = skus.map((item, idx) => {
      const pred7d = preds[idx] ?? 0;
      const rop = Math.round((pred7d / 7) * item.leadTimeDays * 1.35 + 12);
      const pos = item.currentStock + item.inTransitUnits;
      const risk = pos < rop;
      const orderQty = risk ? Math.max(0, rop + Math.round(pred7d * 0.5) - pos) : 0;
      if (risk) atRisk++;
      totalOrderUnits += orderQty;
      return { pred7d, rop, pos, risk, orderQty };
    });
    return { items, atRisk, totalOrderUnits, total: skus.length };
  });

  const auditSummary = createMemo(() => {
    const errs = auditErrors();
    const th = auditThreshold();
    let flagged = 0;
    for (let i = 0; i < errs.length; i++) {
      if (errs[i] > th) flagged++;
    }
    return { total: errs.length, flagged, nominal: errs.length - flagged };
  });

  const simRopRecommendation = createMemo(() => {
    const weekDemand = simDemandPred();
    const dailyDemand = weekDemand / 7;
    const safetyStock = Math.round(dailyDemand * simLeadTime() * 0.35 + 12);
    const rop = Math.round(dailyDemand * simLeadTime() + safetyStock);
    const projectedPosition = simStock() + simTransit();
    const orderQty = Math.max(0, rop + Math.round(weekDemand * 0.5) - projectedPosition);
    const status =
      projectedPosition < rop * 0.85
        ? 'Riesgo de rotura'
        : projectedPosition < rop
          ? 'Reponer pronto'
          : 'Cobertura nominal';
    return { weekDemand, safetyStock, rop, orderQty, status };
  });

  // --- Handlers CSV Reales ---
  const handleSlottingUpload = async (file: File | undefined): Promise<void> => {
    if (!file) return;
    setCsvError(null);
    setCsvNotice(null);
    try {
      const text = await file.text();
      const parsed = parseSlottingCsv(text);
      setSlottingRows(parsed);
      setCustomSlottingFile(file.name);
      evalSlotting();
      setCsvNotice(`CSV "${file.name}" procesado en WASM (${parsed.length} SKUs).`);
    } catch (err) {
      setCsvError(err instanceof Error ? err.message : 'Error al importar CSV de Slotting.');
    }
  };

  const handleDemandUpload = async (file: File | undefined): Promise<void> => {
    if (!file) return;
    setCsvError(null);
    setCsvNotice(null);
    try {
      const text = await file.text();
      const parsed = parseDemandCsv(text);
      setDemandCatalog(parsed);
      setCustomDemandFile(file.name);
      evalDemand();
      setCsvNotice(`CSV "${file.name}" evaluado (${parsed.length} materiales).`);
    } catch (err) {
      setCsvError(err instanceof Error ? err.message : 'Error al importar CSV de Demanda.');
    }
  };

  const handleAuditUpload = async (file: File | undefined): Promise<void> => {
    if (!file) return;
    setCsvError(null);
    setCsvNotice(null);
    try {
      const text = await file.text();
      const parsed = parseAuditCsv(text);
      setAuditRecords(parsed);
      setCustomAuditFile(file.name);
      evalAudit();
      setCsvNotice(`CSV "${file.name}" auditado por Autoencoder (${parsed.length} lecturas).`);
    } catch (err) {
      setCsvError(err instanceof Error ? err.message : 'Error al importar CSV de Auditoría.');
    }
  };

  const downloadSlottingTemplate = (): void => {
    const csv = serializeCsv(
      ['sku', 'nombre', 'picks_dia', 'peso_kg', 'volumen_dm3', 'co_picking', 'cv_demanda'],
      slottingDs.previewRows.slice(0, 5).map((r) => [
        r.sku,
        r.name,
        r.picksPerDay,
        r.weightKg,
        r.volumeDm3,
        r.coPickPct,
        r.demandCv,
      ])
    );
    downloadTextFile('plantilla_slotting_almacen.csv', csv, 'text/csv;charset=utf-8');
  };

  const exportSlottingPlan = (): void => {
    const rowsData = slottingRows();
    const preds = slottingRowsPred();
    const csv = serializeCsv(
      ['SKU', 'Articulo', 'Picks_dia', 'Peso_kg', 'Volumen_dm3', 'Zona_WASM', 'Confianza_pct'],
      rowsData.map((r, i) => {
        const p = preds[i];
        return [
          r.sku,
          r.name,
          r.picksPerDay,
          r.weightKg,
          r.volumeDm3,
          p ? ZONE_SHORT[p.predictedZone] : '—',
          p ? (p.confidence * 100).toFixed(1) : '0.0',
        ];
      })
    );
    downloadTextFile('plan_slotting_wasm.csv', csv, 'text/csv;charset=utf-8');
  };

  const downloadDemandTemplate = (): void => {
    const csv = serializeCsv(
      [
        'sku',
        'nombre',
        'venta_sem_pasada',
        'tendencia_pct',
        'estacionalidad',
        'lead_time_dias',
        'en_transito',
        'stock_actual',
      ],
      demandDs.catalogSkus.map((s) => [
        s.sku,
        s.name,
        s.lastWeekUnits,
        s.trendPct,
        s.seasonality,
        s.leadTimeDays,
        s.inTransitUnits,
        s.currentStock,
      ])
    );
    downloadTextFile('plantilla_demanda_rop.csv', csv, 'text/csv;charset=utf-8');
  };

  const exportDemandPlan = (): void => {
    const skus = demandCatalog();
    const calc = demandCalculations().items;
    const csv = serializeCsv(
      [
        'SKU',
        'Material',
        'Stock_Actual',
        'En_Transito',
        'Posicion_Stock',
        'Demanda_7d_WASM',
        'Punto_Reorden_ROP',
        'Pedido_Sugerido',
        'Estado',
      ],
      skus.map((s, i) => {
        const c = calc[i];
        return [
          s.sku,
          s.name,
          s.currentStock,
          s.inTransitUnits,
          c.pos,
          c.pred7d,
          c.rop,
          c.orderQty,
          c.risk ? 'Emitir pedido' : 'Nominal',
        ];
      })
    );
    downloadTextFile('plan_reposicion_rop_wasm.csv', csv, 'text/csv;charset=utf-8');
  };

  const downloadAuditTemplate = (): void => {
    const csv = serializeCsv(
      [
        'op_id',
        'sku',
        'detalle',
        'peso_wms_kg',
        'peso_bascula_kg',
        'volumen_dm3',
        'tiempo_seg',
        'unidades',
      ],
      auditDs.auditRecords.map((r) => [
        r.opId,
        r.sku,
        r.description,
        r.declaredKg,
        r.scaleKg,
        r.volumeDm3,
        r.pickSeconds,
        r.unitsPerLine,
      ])
    );
    downloadTextFile('plantilla_auditoria_bascula.csv', csv, 'text/csv;charset=utf-8');
  };

  const exportAuditReport = (): void => {
    const recs = auditRecords();
    const errs = auditErrors();
    const th = auditThreshold();
    const csv = serializeCsv(
      ['Operacion', 'SKU', 'Detalle', 'Peso_WMS_kg', 'Peso_Bascula_kg', 'Error_MSE', 'Dictamen'],
      recs.map((r, i) => {
        const e = errs[i] ?? 0;
        return [
          r.opId,
          r.sku,
          r.description,
          r.declaredKg.toFixed(2),
          r.scaleKg.toFixed(2),
          e.toFixed(5),
          e > th ? 'Anomalia (Retener)' : 'Nominal',
        ];
      })
    );
    downloadTextFile('reporte_auditoria_bascula_wasm.csv', csv, 'text/csv;charset=utf-8');
  };

  return (
    <section class={styles.wrapper}>
      <div class={styles.toolbar}>
        <div class={styles.segmented} role="tablist" aria-label="Casos de uso logísticos">
          <button
            type="button"
            role="tab"
            aria-selected={useCase() === 'slotting'}
            class={`${styles.segBtn} ${useCase() === 'slotting' ? styles.segBtnActive : ''}`}
            onClick={() => selectUseCase('slotting')}
          >
            1. Slotting ABC de Almacén
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={useCase() === 'demand'}
            class={`${styles.segBtn} ${useCase() === 'demand' ? styles.segBtnActive : ''}`}
            onClick={() => selectUseCase('demand')}
          >
            2. Demanda y Punto de Reorden
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={useCase() === 'audit'}
            class={`${styles.segBtn} ${useCase() === 'audit' ? styles.segBtnActive : ''}`}
            onClick={() => selectUseCase('audit')}
          >
            3. Auditoría de Báscula y Picking
          </button>
        </div>

        <div class={styles.toolbarRight}>
          <div class={styles.inlineMetrics}>
            <span class="tabular">Épocas: {epochs()}</span>
            <span aria-hidden="true">·</span>
            <span class="tabular">Pérdida: {loss().toFixed(4)}</span>
            <Show when={useCase() === 'slotting'}>
              <span aria-hidden="true">·</span>
              <span class="tabular">Precisión: {(metricVal() * 100).toFixed(1)}%</span>
            </Show>
          </div>
          <button type="button" class={styles.btnPrimary} onClick={() => trainMoreEpochs(25)}>
            +25 épocas Mini-Batch
          </button>
          <button type="button" class={styles.btnSecondary} onClick={initAndTrainCurrentCase}>
            Reiniciar
          </button>
        </div>
      </div>

      {/* CASO 1: SLOTTING ABC */}
      <Show when={useCase() === 'slotting'}>
        <div class={styles.twoCol}>
          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Asignación Automática de Ubicaciones (SiLU + AdamW)</h2>
                <p class={styles.cardDesc}>
                  Clasifica tu catálogo WMS/ERP real por rotación, ergonomía y afinidad multipedido
                  100% en WebAssembly.
                </p>
              </div>
            </div>

            <div class={styles.csvBar}>
              <div class={styles.csvActions}>
                <input
                  ref={(el) => (slottingFileInput = el)}
                  type="file"
                  accept=".csv,text/csv"
                  class={styles.hiddenFile}
                  onChange={(e) => {
                    const file = e.currentTarget.files?.[0];
                    void handleSlottingUpload(file);
                    e.currentTarget.value = '';
                  }}
                />
                <button
                  type="button"
                  class={styles.btnGhost}
                  onClick={() => slottingFileInput?.click()}
                >
                  Cargar CSV real
                </button>
                <button type="button" class={styles.btnGhost} onClick={downloadSlottingTemplate}>
                  Plantilla CSV
                </button>
                <button type="button" class={styles.btnGhost} onClick={exportSlottingPlan}>
                  Exportar Plan CSV
                </button>
                <Show when={customSlottingFile()}>
                  <button
                    type="button"
                    class={styles.btnGhost}
                    onClick={() => {
                      setSlottingRows(slottingDs.previewRows);
                      setCustomSlottingFile(null);
                      setCsvError(null);
                      setCsvNotice('Catálogo de ejemplo restaurado.');
                      evalSlotting();
                    }}
                  >
                    Restaurar muestra
                  </button>
                </Show>
              </div>

              <div class={styles.summaryStrip}>
                <span class={`${styles.summaryPill} tabular`}>
                  Zona A: {slottingSummary().a}
                </span>
                <span class={`${styles.summaryPill} tabular`}>
                  Zona B: {slottingSummary().b}
                </span>
                <span class={`${styles.summaryPill} tabular`}>
                  Zona C: {slottingSummary().c}
                </span>
              </div>
            </div>

            <Show when={csvError()}>{(msg) => <div class={styles.csvError}>{msg()}</div>}</Show>
            <Show when={csvNotice()}>{(msg) => <div class={styles.csvNotice}>{msg()}</div>}</Show>

            <div class={styles.tableWrap}>
              <table class={styles.table}>
                <thead>
                  <tr>
                    <th>SKU</th>
                    <th>Artículo</th>
                    <th class={styles.numCol}>Picks/día</th>
                    <th class={styles.numCol}>Peso</th>
                    <th>Zona Predicha</th>
                    <th class={styles.numCol}>Confianza</th>
                  </tr>
                </thead>
                <tbody>
                  <For each={slottingRows().slice(0, MAX_TABLE_RENDER)}>
                    {(row, idx) => {
                      const pred = () => slottingRowsPred()[idx()];
                      return (
                        <tr>
                          <td class="tabular">{row.sku}</td>
                          <td>{row.name}</td>
                          <td class={`${styles.numCol} tabular`}>{row.picksPerDay}</td>
                          <td class={`${styles.numCol} tabular`}>{row.weightKg} kg</td>
                          <td>
                            <Show when={pred()}>
                              {(p) => (
                                <span
                                  class={
                                    p().predictedZone === 0
                                      ? styles.zoneA
                                      : p().predictedZone === 1
                                        ? styles.zoneB
                                        : styles.zoneC
                                  }
                                >
                                  {ZONE_SHORT[p().predictedZone]}
                                </span>
                              )}
                            </Show>
                          </td>
                          <td class={`${styles.numCol} tabular`}>
                            {pred() ? `${(pred()!.confidence * 100).toFixed(1)}%` : '—'}
                          </td>
                        </tr>
                      );
                    }}
                  </For>
                </tbody>
              </table>
            </div>
            <Show when={slottingRows().length > MAX_TABLE_RENDER}>
              <p class={styles.cardDesc}>
                Mostrando las primeras {MAX_TABLE_RENDER} filas de {slottingRows().length} SKUs
                evaluados (Exportar Plan CSV incluye el lote completo).
              </p>
            </Show>
          </div>

          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Simulador de Nuevo SKU Entrante</h2>
                <p class={styles.cardDesc}>
                  Inferencia instantánea en WASM sobre parámetros físicos y de demanda
                </p>
              </div>
            </div>

            <div class={styles.simResultBox}>
              <span class={styles.simKicker}>Ubicación recomendada por el modelo</span>
              <div class={styles.simHeadline}>{ZONE_LABELS[simZoneResult().zone]}</div>
              <div class={styles.probRow}>
                <For each={simZoneResult().probs}>
                  {(p, i) => (
                    <div class={styles.probItem}>
                      <span class={styles.probLabel}>{ZONE_SHORT[i()]}</span>
                      <div class={styles.probTrack}>
                        <div
                          class={styles.probFill}
                          style={{ width: `${Math.round(p * 100)}%` }}
                        />
                      </div>
                      <span class={`${styles.probPct} tabular`}>{(p * 100).toFixed(0)}%</span>
                    </div>
                  )}
                </For>
              </div>
            </div>

            <div class={styles.slidersGrid}>
              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Rotación (picks/día)</span>
                  <span class="tabular">{simPicks()}</span>
                </div>
                <input
                  type="range"
                  min="2"
                  max="235"
                  value={simPicks()}
                  onInput={(e) => setSimPicks(Number(e.currentTarget.value))}
                />
              </label>

              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Peso por caja (kg)</span>
                  <span class="tabular">{simWeight().toFixed(1)} kg</span>
                </div>
                <input
                  type="range"
                  min="0.5"
                  max="36"
                  step="0.5"
                  value={simWeight()}
                  onInput={(e) => setSimWeight(Number(e.currentTarget.value))}
                />
              </label>

              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Volumen (dm³)</span>
                  <span class="tabular">{simVolume().toFixed(1)} dm³</span>
                </div>
                <input
                  type="range"
                  min="2"
                  max="80"
                  step="1"
                  value={simVolume()}
                  onInput={(e) => setSimVolume(Number(e.currentTarget.value))}
                />
              </label>

              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Co-ocurrencia en pedidos</span>
                  <span class="tabular">{simCoPick()}%</span>
                </div>
                <input
                  type="range"
                  min="5"
                  max="98"
                  value={simCoPick()}
                  onInput={(e) => setSimCoPick(Number(e.currentTarget.value))}
                />
              </label>

              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Variabilidad demanda (CV)</span>
                  <span class="tabular">{simCv().toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min="0.08"
                  max="1.4"
                  step="0.02"
                  value={simCv()}
                  onInput={(e) => setSimCv(Number(e.currentTarget.value))}
                />
              </label>
            </div>

            <LossChart history={history()} label="Convergencia Slotting Mini-Batch" />
          </div>
        </div>
      </Show>

      {/* CASO 2: DEMANDA Y PUNTO DE REORDEN */}
      <Show when={useCase() === 'demand'}>
        <div class={styles.twoCol}>
          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Planificación de Reposición a 7 Días</h2>
                <p class={styles.cardDesc}>
                  Pronóstico de demanda semanal en WASM, punto de reorden (ROP) y volumen sugerido
                  de compra
                </p>
              </div>
            </div>

            <div class={styles.csvBar}>
              <div class={styles.csvActions}>
                <input
                  ref={(el) => (demandFileInput = el)}
                  type="file"
                  accept=".csv,text/csv"
                  class={styles.hiddenFile}
                  onChange={(e) => {
                    const file = e.currentTarget.files?.[0];
                    void handleDemandUpload(file);
                    e.currentTarget.value = '';
                  }}
                />
                <button
                  type="button"
                  class={styles.btnGhost}
                  onClick={() => demandFileInput?.click()}
                >
                  Cargar CSV real
                </button>
                <button type="button" class={styles.btnGhost} onClick={downloadDemandTemplate}>
                  Plantilla CSV
                </button>
                <button type="button" class={styles.btnGhost} onClick={exportDemandPlan}>
                  Exportar Reposición CSV
                </button>
                <Show when={customDemandFile()}>
                  <button
                    type="button"
                    class={styles.btnGhost}
                    onClick={() => {
                      setDemandCatalog(demandDs.catalogSkus);
                      setCustomDemandFile(null);
                      setCsvError(null);
                      setCsvNotice('Catálogo de demanda restaurado.');
                      evalDemand();
                    }}
                  >
                    Restaurar muestra
                  </button>
                </Show>
              </div>

              <div class={styles.summaryStrip}>
                <span class={`${styles.summaryPill} tabular`}>
                  SKUs bajo ROP: {demandCalculations().atRisk} / {demandCalculations().total}
                </span>
                <span class={`${styles.summaryPill} tabular`}>
                  Compra total: {demandCalculations().totalOrderUnits.toLocaleString('es-ES')} uds
                </span>
              </div>
            </div>

            <Show when={csvError()}>{(msg) => <div class={styles.csvError}>{msg()}</div>}</Show>
            <Show when={csvNotice()}>{(msg) => <div class={styles.csvNotice}>{msg()}</div>}</Show>

            <div class={styles.tableWrap}>
              <table class={styles.table}>
                <thead>
                  <tr>
                    <th>SKU</th>
                    <th>Material</th>
                    <th class={styles.numCol}>Stock+Tráns.</th>
                    <th class={styles.numCol}>Dem. 7d</th>
                    <th class={styles.numCol}>ROP</th>
                    <th class={styles.numCol}>Pedido Sug.</th>
                    <th>Estado</th>
                  </tr>
                </thead>
                <tbody>
                  <For each={demandCatalog().slice(0, MAX_TABLE_RENDER)}>
                    {(item, idx) => {
                      const calc = () => demandCalculations().items[idx()];
                      return (
                        <tr>
                          <td class="tabular">{item.sku}</td>
                          <td>{item.name}</td>
                          <td class={`${styles.numCol} tabular`}>{calc()?.pos ?? 0} uds</td>
                          <td class={`${styles.numCol} tabular`}>{calc()?.pred7d ?? 0} uds</td>
                          <td class={`${styles.numCol} tabular`}>{calc()?.rop ?? 0} uds</td>
                          <td class={`${styles.numCol} tabular`}>
                            {calc() && calc().orderQty > 0 ? `${calc().orderQty} uds` : '0'}
                          </td>
                          <td>
                            <span class={calc()?.risk ? styles.statusDanger : styles.statusOk}>
                              {calc()?.risk ? 'Emitir pedido' : 'Nominal'}
                            </span>
                          </td>
                        </tr>
                      );
                    }}
                  </For>
                </tbody>
              </table>
            </div>
            <Show when={demandCatalog().length > MAX_TABLE_RENDER}>
              <p class={styles.cardDesc}>
                Mostrando {MAX_TABLE_RENDER} de {demandCatalog().length} materiales (Exportar
                Reposición CSV incluye todo el lote).
              </p>
            </Show>
          </div>

          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Calculadora Predictiva de Compra</h2>
                <p class={styles.cardDesc}>
                  Ajusta tendencia, estacionalidad y lead time del proveedor
                </p>
              </div>
            </div>

            <div class={styles.simResultBox}>
              <span class={styles.simKicker}>Proyección próxima semana y sugerencia</span>
              <div class={styles.demandStatsRow}>
                <div>
                  <span class={styles.miniLbl}>Demanda 7d</span>
                  <div class={`${styles.miniNum} tabular`}>{simRopRecommendation().weekDemand} uds</div>
                </div>
                <div>
                  <span class={styles.miniLbl}>Punto Reorden</span>
                  <div class={`${styles.miniNum} tabular`}>{simRopRecommendation().rop} uds</div>
                </div>
                <div>
                  <span class={styles.miniLbl}>Pedido sugerido</span>
                  <div class={`${styles.miniNum} tabular`}>{simRopRecommendation().orderQty} uds</div>
                </div>
                <div>
                  <span class={styles.miniLbl}>Diagnóstico</span>
                  <div class={styles.miniStatus}>{simRopRecommendation().status}</div>
                </div>
              </div>
            </div>

            <div class={styles.slidersGrid}>
              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Consumo semana anterior</span>
                  <span class="tabular">{simLastWeek()} uds</span>
                </div>
                <input
                  type="range"
                  min="30"
                  max="280"
                  value={simLastWeek()}
                  onInput={(e) => setSimLastWeek(Number(e.currentTarget.value))}
                />
              </label>

              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Tendencia 4 semanas</span>
                  <span class="tabular">{simTrend()}%</span>
                </div>
                <input
                  type="range"
                  min="-25"
                  max="40"
                  value={simTrend()}
                  onInput={(e) => setSimTrend(Number(e.currentTarget.value))}
                />
              </label>

              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Factor estacionalidad</span>
                  <span class="tabular">×{simSeason().toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min="0.7"
                  max="1.6"
                  step="0.05"
                  value={simSeason()}
                  onInput={(e) => setSimSeason(Number(e.currentTarget.value))}
                />
              </label>

              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Lead time proveedor</span>
                  <span class="tabular">{simLeadTime()} días</span>
                </div>
                <input
                  type="range"
                  min="2"
                  max="15"
                  value={simLeadTime()}
                  onInput={(e) => setSimLeadTime(Number(e.currentTarget.value))}
                />
              </label>

              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Stock actual en estantería</span>
                  <span class="tabular">{simStock()} uds</span>
                </div>
                <input
                  type="range"
                  min="10"
                  max="350"
                  value={simStock()}
                  onInput={(e) => setSimStock(Number(e.currentTarget.value))}
                />
              </label>

              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>En tránsito</span>
                  <span class="tabular">{simTransit()} uds</span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="180"
                  value={simTransit()}
                  onInput={(e) => setSimTransit(Number(e.currentTarget.value))}
                />
              </label>
            </div>
          </div>
        </div>
      </Show>

      {/* CASO 3: AUDITORÍA DE BÁSCULA Y PICKING */}
      <Show when={useCase() === 'audit'}>
        <div class={styles.twoCol}>
          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Control de Anomalías en Muelle y Báscula</h2>
                <p class={styles.cardDesc}>
                  Autoencoder entrenado solo con lecturas nominales; el error MSE por fila detecta
                  faltantes o bultos erróneos.
                </p>
              </div>
              <div class={styles.thresholdWrap}>
                <label class={styles.thresholdLabel} for="audit-th">
                  Umbral MSE: <span class="tabular">{auditThreshold().toFixed(3)}</span>
                </label>
                <input
                  id="audit-th"
                  type="range"
                  min="0.015"
                  max="0.18"
                  step="0.005"
                  value={auditThreshold()}
                  onInput={(e) => setAuditThreshold(Number(e.currentTarget.value))}
                />
              </div>
            </div>

            <div class={styles.csvBar}>
              <div class={styles.csvActions}>
                <input
                  ref={(el) => (auditFileInput = el)}
                  type="file"
                  accept=".csv,text/csv"
                  class={styles.hiddenFile}
                  onChange={(e) => {
                    const file = e.currentTarget.files?.[0];
                    void handleAuditUpload(file);
                    e.currentTarget.value = '';
                  }}
                />
                <button
                  type="button"
                  class={styles.btnGhost}
                  onClick={() => auditFileInput?.click()}
                >
                  Cargar CSV real
                </button>
                <button type="button" class={styles.btnGhost} onClick={downloadAuditTemplate}>
                  Plantilla CSV
                </button>
                <button type="button" class={styles.btnGhost} onClick={exportAuditReport}>
                  Exportar Auditoría CSV
                </button>
                <Show when={customAuditFile()}>
                  <button
                    type="button"
                    class={styles.btnGhost}
                    onClick={() => {
                      setAuditRecords(auditDs.auditRecords);
                      setCustomAuditFile(null);
                      setCsvError(null);
                      setCsvNotice('Lecturas de muestra restauradas.');
                      evalAudit();
                    }}
                  >
                    Restaurar muestra
                  </button>
                </Show>
              </div>

              <div class={styles.summaryStrip}>
                <span class={`${styles.summaryPill} tabular`}>
                  Retenidos: {auditSummary().flagged}
                </span>
                <span class={`${styles.summaryPill} tabular`}>
                  Nominales: {auditSummary().nominal} / {auditSummary().total}
                </span>
              </div>
            </div>

            <Show when={csvError()}>{(msg) => <div class={styles.csvError}>{msg()}</div>}</Show>
            <Show when={csvNotice()}>{(msg) => <div class={styles.csvNotice}>{msg()}</div>}</Show>

            <div class={styles.tableWrap}>
              <table class={styles.table}>
                <thead>
                  <tr>
                    <th>Operación</th>
                    <th>Detalle</th>
                    <th class={styles.numCol}>Declarado / Báscula</th>
                    <th class={styles.numCol}>Error MSE</th>
                    <th>Dictamen WASM</th>
                  </tr>
                </thead>
                <tbody>
                  <For each={auditRecords().slice(0, MAX_TABLE_RENDER)}>
                    {(rec, idx) => {
                      const err = () => auditErrors()[idx()] ?? 0;
                      const flagged = () => err() > auditThreshold();
                      return (
                        <tr>
                          <td class="tabular">{rec.opId}</td>
                          <td>{rec.description}</td>
                          <td class={`${styles.numCol} tabular`}>
                            {rec.declaredKg.toFixed(1)} / {rec.scaleKg.toFixed(1)} kg
                          </td>
                          <td class={`${styles.numCol} tabular`}>{err().toFixed(4)}</td>
                          <td>
                            <span class={flagged() ? styles.statusDanger : styles.statusOk}>
                              {flagged() ? 'Anomalía (Retener)' : 'Nominal'}
                            </span>
                          </td>
                        </tr>
                      );
                    }}
                  </For>
                </tbody>
              </table>
            </div>
            <Show when={auditRecords().length > MAX_TABLE_RENDER}>
              <p class={styles.cardDesc}>
                Mostrando {MAX_TABLE_RENDER} de {auditRecords().length} operaciones (Exportar
                Auditoría CSV incluye todas).
              </p>
            </Show>
          </div>

          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Simulador de Lectura en Báscula de Salida</h2>
                <p class={styles.cardDesc}>
                  Introduce una desviación de peso o tiempo para probar el detector en tiempo real
                </p>
              </div>
            </div>

            <div class={styles.simResultBox}>
              <span class={styles.simKicker}>Error de reconstrucción Autoencoder</span>
              <div class={styles.auditReadout}>
                <span class={`${styles.auditScore} tabular`}>{scanErrorVal().toFixed(4)}</span>
                <span
                  class={
                    scanErrorVal() > auditThreshold() ? styles.statusDanger : styles.statusOk
                  }
                >
                  {scanErrorVal() > auditThreshold()
                    ? 'Anomalía detectada — Enviar a verificación manual'
                    : 'Lectura nominal — Liberar a despacho'}
                </span>
              </div>
            </div>

            <div class={styles.slidersGrid}>
              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Peso teórico WMS (kg)</span>
                  <span class="tabular">{scanDeclaredKg().toFixed(1)} kg</span>
                </div>
                <input
                  type="range"
                  min="4"
                  max="28"
                  step="0.5"
                  value={scanDeclaredKg()}
                  onInput={(e) => setScanDeclaredKg(Number(e.currentTarget.value))}
                />
              </label>

              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Peso medido en báscula (kg)</span>
                  <span class="tabular">{scanScaleKg().toFixed(1)} kg</span>
                </div>
                <input
                  type="range"
                  min="1"
                  max="32"
                  step="0.2"
                  value={scanScaleKg()}
                  onInput={(e) => setScanScaleKg(Number(e.currentTarget.value))}
                />
              </label>

              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Volumen cubicado (dm³)</span>
                  <span class="tabular">{scanVolumeDm3().toFixed(0)} dm³</span>
                </div>
                <input
                  type="range"
                  min="6"
                  max="60"
                  step="1"
                  value={scanVolumeDm3()}
                  onInput={(e) => setScanVolumeDm3(Number(e.currentTarget.value))}
                />
              </label>

              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Tiempo de picking (seg)</span>
                  <span class="tabular">{scanPickSec()} s</span>
                </div>
                <input
                  type="range"
                  min="12"
                  max="85"
                  value={scanPickSec()}
                  onInput={(e) => setScanPickSec(Number(e.currentTarget.value))}
                />
              </label>

              <label class={styles.sliderField}>
                <div class={styles.sliderTop}>
                  <span>Unidades por línea</span>
                  <span class="tabular">{scanUnits()} uds</span>
                </div>
                <input
                  type="range"
                  min="1"
                  max="12"
                  value={scanUnits()}
                  onInput={(e) => setScanUnits(Number(e.currentTarget.value))}
                />
              </label>
            </div>

            <LossChart history={history()} label="Error de Reconstrucción Nominal" />
          </div>
        </div>
      </Show>
    </section>
  );
};
