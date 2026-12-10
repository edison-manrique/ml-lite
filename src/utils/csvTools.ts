import type { AuditOperationRecord, DemandSkuRecord, SkuSlottingRecord } from '../engine/logisticsDatasets';

const MAX_BATCH_ROWS = 1024;
const MAX_SINDY_ROWS = 512;

export interface ParsedCsvTable {
  headers: string[];
  normalizedHeaders: string[];
  rows: string[][];
  delimiter: ',' | ';';
}

function normalizeHeader(h: string): string {
  return h
    .trim()
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_|_$/g, '');
}

function splitCsvLine(line: string, delimiter: ',' | ';'): string[] {
  const cells: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === delimiter && !inQuotes) {
      cells.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  cells.push(current.trim());
  return cells;
}

export function parseCsvTable(rawText: string): ParsedCsvTable {
  const cleaned = rawText.replace(/^\uFEFF/, '').trim();
  if (!cleaned) {
    throw new Error('El archivo CSV está vacío.');
  }

  const lines = cleaned
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('#'));

  if (lines.length < 2) {
    throw new Error('El CSV debe incluir al menos fila de cabecera y una fila de datos.');
  }

  const headerLine = lines[0];
  const commaCount = (headerLine.match(/,/g) ?? []).length;
  const semiCount = (headerLine.match(/;/g) ?? []).length;
  const delimiter: ',' | ';' = semiCount > commaCount ? ';' : ',';

  const headers = splitCsvLine(headerLine, delimiter);
  const normalizedHeaders = headers.map(normalizeHeader);
  const rows: string[][] = [];

  for (let i = 1; i < lines.length; i++) {
    const cells = splitCsvLine(lines[i], delimiter);
    if (cells.length >= 2) {
      rows.push(cells);
    }
  }

  if (rows.length === 0) {
    throw new Error('No se encontraron filas válidas en el CSV.');
  }

  return { headers, normalizedHeaders, rows, delimiter };
}

function parseNumericCell(raw: string | undefined, delimiter: ',' | ';', fallback = NaN): number {
  if (!raw) return fallback;
  const trimmed = raw.trim();
  if (!trimmed) return fallback;
  const normalized = delimiter === ';' ? trimmed.replace(',', '.') : trimmed;
  const val = Number(normalized);
  return Number.isFinite(val) ? val : fallback;
}

function findColumnIndex(normalizedHeaders: string[], aliases: readonly string[]): number {
  for (const alias of aliases) {
    const exact = normalizedHeaders.indexOf(alias);
    if (exact >= 0) return exact;
  }
  for (let i = 0; i < normalizedHeaders.length; i++) {
    const h = normalizedHeaders[i];
    if (aliases.some((a) => h.includes(a))) return i;
  }
  return -1;
}

export function serializeCsv(
  headers: readonly string[],
  rows: ReadonlyArray<ReadonlyArray<string | number>>
): string {
  const escapeCell = (val: string | number): string => {
    const str = String(val);
    if (str.includes(',') || str.includes('"') || str.includes('\n')) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  };

  const lines = [
    headers.map(escapeCell).join(','),
    ...rows.map((r) => r.map(escapeCell).join(',')),
  ];
  return '\uFEFF' + lines.join('\n');
}

export function downloadTextFile(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.style.display = 'none';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// --- Importadores de Dominio Logístico ---

export function parseSlottingCsv(rawText: string): SkuSlottingRecord[] {
  const table = parseCsvTable(rawText);
  const { normalizedHeaders, rows, delimiter } = table;

  const idxSku = findColumnIndex(normalizedHeaders, ['sku', 'codigo', 'id']);
  const idxName = findColumnIndex(normalizedHeaders, ['nombre', 'articulo', 'name', 'producto']);
  const idxPicks = findColumnIndex(normalizedHeaders, ['picks_dia', 'picks', 'rotacion']);
  const idxWeight = findColumnIndex(normalizedHeaders, ['peso_kg', 'peso', 'weight']);
  const idxVol = findColumnIndex(normalizedHeaders, ['volumen_dm3', 'volumen', 'volume']);
  const idxCo = findColumnIndex(normalizedHeaders, ['co_picking', 'copick', 'afinidad']);
  const idxCv = findColumnIndex(normalizedHeaders, ['cv_demanda', 'cv', 'variabilidad']);

  if (idxPicks < 0 || idxWeight < 0) {
    throw new Error(
      'Faltan columnas requeridas para Slotting (picks_dia, peso_kg). Descarga la plantilla CSV.'
    );
  }

  const out: SkuSlottingRecord[] = [];
  const limit = Math.min(rows.length, MAX_BATCH_ROWS);
  for (let i = 0; i < limit; i++) {
    const r = rows[i];
    const picks = parseNumericCell(r[idxPicks], delimiter);
    const weight = parseNumericCell(r[idxWeight], delimiter);
    if (!Number.isFinite(picks) || !Number.isFinite(weight)) continue;

    out.push({
      sku: idxSku >= 0 && r[idxSku] ? r[idxSku] : `IMP-${1001 + i}`,
      name: idxName >= 0 && r[idxName] ? r[idxName] : `SKU Importado ${i + 1}`,
      picksPerDay: Math.max(0, Math.round(picks)),
      weightKg: Math.max(0.1, Number(weight.toFixed(2))),
      volumeDm3: Math.max(0.5, Number(parseNumericCell(r[idxVol], delimiter, weight * 2.1).toFixed(1))),
      coPickPct: Math.max(0, Math.min(100, Math.round(parseNumericCell(r[idxCo], delimiter, 45)))),
      demandCv: Math.max(0.05, Number(parseNumericCell(r[idxCv], delimiter, 0.35).toFixed(2))),
      zone: 0,
    });
  }

  if (out.length === 0) {
    throw new Error('No se pudieron leer filas numéricas válidas para Slotting.');
  }
  return out;
}

export function parseDemandCsv(rawText: string): DemandSkuRecord[] {
  const table = parseCsvTable(rawText);
  const { normalizedHeaders, rows, delimiter } = table;

  const idxSku = findColumnIndex(normalizedHeaders, ['sku', 'codigo', 'id']);
  const idxName = findColumnIndex(normalizedHeaders, ['nombre', 'material', 'name', 'articulo']);
  const idxLast = findColumnIndex(normalizedHeaders, ['venta_sem_pasada', 'semana_pasada', 'consumo', 'demanda']);
  const idxTrend = findColumnIndex(normalizedHeaders, ['tendencia_pct', 'tendencia', 'trend']);
  const idxSeason = findColumnIndex(normalizedHeaders, ['estacionalidad', 'seasonality', 'factor']);
  const idxLead = findColumnIndex(normalizedHeaders, ['lead_time_dias', 'lead_time', 'plazo']);
  const idxTransit = findColumnIndex(normalizedHeaders, ['en_transito', 'transito', 'transit']);
  const idxStock = findColumnIndex(normalizedHeaders, ['stock_actual', 'stock', 'inventario']);

  if (idxLast < 0 || idxStock < 0) {
    throw new Error(
      'Faltan columnas requeridas para Demanda (venta_sem_pasada, stock_actual). Descarga la plantilla CSV.'
    );
  }

  const out: DemandSkuRecord[] = [];
  const limit = Math.min(rows.length, MAX_BATCH_ROWS);
  for (let i = 0; i < limit; i++) {
    const r = rows[i];
    const lastWeek = parseNumericCell(r[idxLast], delimiter);
    const stock = parseNumericCell(r[idxStock], delimiter);
    if (!Number.isFinite(lastWeek) || !Number.isFinite(stock)) continue;

    out.push({
      sku: idxSku >= 0 && r[idxSku] ? r[idxSku] : `MAT-${2001 + i}`,
      name: idxName >= 0 && r[idxName] ? r[idxName] : `Material ${i + 1}`,
      lastWeekUnits: Math.max(1, Math.round(lastWeek)),
      trendPct: Number(parseNumericCell(r[idxTrend], delimiter, 0).toFixed(1)),
      seasonality: Math.max(0.5, Number(parseNumericCell(r[idxSeason], delimiter, 1.0).toFixed(2))),
      leadTimeDays: Math.max(1, Math.round(parseNumericCell(r[idxLead], delimiter, 6))),
      inTransitUnits: Math.max(0, Math.round(parseNumericCell(r[idxTransit], delimiter, 0))),
      currentStock: Math.max(0, Math.round(stock)),
    });
  }

  if (out.length === 0) {
    throw new Error('No se pudieron leer filas numéricas válidas para Demanda.');
  }
  return out;
}

export function parseAuditCsv(rawText: string): AuditOperationRecord[] {
  const table = parseCsvTable(rawText);
  const { normalizedHeaders, rows, delimiter } = table;

  const idxOp = findColumnIndex(normalizedHeaders, ['op_id', 'operacion', 'id']);
  const idxSku = findColumnIndex(normalizedHeaders, ['sku', 'codigo']);
  const idxDesc = findColumnIndex(normalizedHeaders, ['detalle', 'descripcion', 'nota']);
  const idxDecl = findColumnIndex(normalizedHeaders, ['peso_wms_kg', 'declarado', 'peso_teorico']);
  const idxScale = findColumnIndex(normalizedHeaders, ['peso_bascula_kg', 'bascula', 'peso_real']);
  const idxVol = findColumnIndex(normalizedHeaders, ['volumen_dm3', 'volumen']);
  const idxTime = findColumnIndex(normalizedHeaders, ['tiempo_seg', 'tiempo', 'pick_seg']);
  const idxUnits = findColumnIndex(normalizedHeaders, ['unidades', 'bultos', 'units']);

  if (idxDecl < 0 || idxScale < 0) {
    throw new Error(
      'Faltan columnas requeridas para Auditoría (peso_wms_kg, peso_bascula_kg). Descarga la plantilla CSV.'
    );
  }

  const out: AuditOperationRecord[] = [];
  const limit = Math.min(rows.length, MAX_BATCH_ROWS);
  for (let i = 0; i < limit; i++) {
    const r = rows[i];
    const decl = parseNumericCell(r[idxDecl], delimiter);
    const scale = parseNumericCell(r[idxScale], delimiter);
    if (!Number.isFinite(decl) || !Number.isFinite(scale)) continue;

    out.push({
      opId: idxOp >= 0 && r[idxOp] ? r[idxOp] : `OP-${901 + i}`,
      sku: idxSku >= 0 && r[idxSku] ? r[idxSku] : `SKU-${100 + i}`,
      description: idxDesc >= 0 && r[idxDesc] ? r[idxDesc] : 'Lectura importada de báscula',
      declaredKg: Math.max(0.5, Number(decl.toFixed(2))),
      scaleKg: Math.max(0.1, Number(scale.toFixed(2))),
      volumeDm3: Math.max(1, Number(parseNumericCell(r[idxVol], delimiter, decl * 1.9).toFixed(1))),
      pickSeconds: Math.max(5, Math.round(parseNumericCell(r[idxTime], delimiter, 26))),
      unitsPerLine: Math.max(1, Math.round(parseNumericCell(r[idxUnits], delimiter, 5))),
      expectedAnomaly: false,
    });
  }

  if (out.length === 0) {
    throw new Error('No se pudieron leer filas válidas para Auditoría.');
  }
  return out;
}

// --- Importador de Serie Temporal SINDy ---

export interface ImportedSindySeries {
  samples: number;
  dim: number;
  dt: number;
  varNames: string[];
  trajectory: Float32Array;
  scaleFactors: number[];
  wasScaled: boolean;
}

export function parseSindyTimeSeriesCsv(rawText: string): ImportedSindySeries {
  const table = parseCsvTable(rawText);
  const { headers, normalizedHeaders, rows, delimiter } = table;

  const firstHeader = normalizedHeaders[0] ?? '';
  const hasTimeCol =
    firstHeader === 't' ||
    firstHeader === 'time' ||
    firstHeader === 'tiempo' ||
    firstHeader.startsWith('t_');

  const startCol = hasTimeCol ? 1 : 0;
  const availableStateCols = headers.length - startCol;
  if (availableStateCols < 2) {
    throw new Error(
      'La serie temporal CSV necesita al menos 2 variables de estado (ej. t, S, R o x, y, z).'
    );
  }

  const dim = Math.min(3, availableStateCols);
  const varNames: string[] = [];
  for (let d = 0; d < dim; d++) {
    const cleanName = (headers[startCol + d] ?? `x${d + 1}`).replace(/\s+/g, '');
    varNames.push(cleanName || `x${d + 1}`);
  }

  const limit = Math.min(rows.length, MAX_SINDY_ROWS);
  const parsedRows: number[][] = [];
  const timeValues: number[] = [];

  for (let i = 0; i < limit; i++) {
    const r = rows[i];
    if (hasTimeCol) {
      const tVal = parseNumericCell(r[0], delimiter);
      if (!Number.isFinite(tVal)) continue;
      timeValues.push(tVal);
    }
    const vals: number[] = [];
    let valid = true;
    for (let d = 0; d < dim; d++) {
      const v = parseNumericCell(r[startCol + d], delimiter);
      if (!Number.isFinite(v)) {
        valid = false;
        break;
      }
      vals.push(v);
    }
    if (valid) parsedRows.push(vals);
  }

  if (parsedRows.length < 24) {
    throw new Error('Se requieren al menos 24 muestras temporales válidas para descubrir EDO con SINDy.');
  }

  let dt = 0.03;
  if (hasTimeCol && timeValues.length >= 2) {
    const diffs: number[] = [];
    for (let i = 1; i < timeValues.length; i++) {
      const diff = timeValues[i] - timeValues[i - 1];
      if (diff > 1e-6) diffs.push(diff);
    }
    if (diffs.length > 0) {
      diffs.sort((a, b) => a - b);
      dt = diffs[Math.floor(diffs.length / 2)];
    }
  }

  const maxAbsPerDim = new Array<number>(dim).fill(0);
  for (let i = 0; i < parsedRows.length; i++) {
    for (let d = 0; d < dim; d++) {
      const a = Math.abs(parsedRows[i][d]);
      if (a > maxAbsPerDim[d]) maxAbsPerDim[d] = a;
    }
  }

  const maxGlobal = Math.max(...maxAbsPerDim);
  const wasScaled = maxGlobal > 18;
  const scaleFactors = maxAbsPerDim.map((m) => (wasScaled && m > 1e-3 ? m / 3.0 : 1.0));

  const trajectory = new Float32Array(parsedRows.length * dim);
  for (let i = 0; i < parsedRows.length; i++) {
    for (let d = 0; d < dim; d++) {
      trajectory[i * dim + d] = parsedRows[i][d] / scaleFactors[d];
    }
  }

  return {
    samples: parsedRows.length,
    dim,
    dt,
    varNames,
    trajectory,
    scaleFactors,
    wasScaled,
  };
}
