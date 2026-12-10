export interface SkuSlottingRecord {
  sku: string;
  name: string;
  picksPerDay: number;
  weightKg: number;
  volumeDm3: number;
  coPickPct: number;
  demandCv: number;
  zone: number; // 0 = Zona A, 1 = Zona B, 2 = Zona C
}

export interface SlottingDataset {
  samples: number;
  featureDim: number;
  inputs: Float32Array;
  labels: Int32Array;
  previewRows: SkuSlottingRecord[];
}

export interface DemandSkuRecord {
  sku: string;
  name: string;
  lastWeekUnits: number;
  trendPct: number;
  seasonality: number;
  leadTimeDays: number;
  inTransitUnits: number;
  currentStock: number;
}

export interface DemandDataset {
  samples: number;
  featureDim: number;
  inputs: Float32Array;
  targets: Float32Array;
  catalogSkus: DemandSkuRecord[];
}

export interface AuditOperationRecord {
  opId: string;
  sku: string;
  description: string;
  declaredKg: number;
  scaleKg: number;
  volumeDm3: number;
  pickSeconds: number;
  unitsPerLine: number;
  expectedAnomaly: boolean;
}

export interface WarehouseAuditDataset {
  nominalSamples: number;
  featureDim: number;
  nominalInputs: Float32Array;
  auditInputs: Float32Array;
  auditRecords: AuditOperationRecord[];
}

function seededPrng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) % 100000) / 100000;
  };
}

// --- 1. Slotting Inteligente de Almacén (Zona A / B / C) ---

export function normalizeSlottingFeatures(
  picksPerDay: number,
  weightKg: number,
  volumeDm3: number,
  coPickPct: number,
  demandCv: number
): [number, number, number, number, number] {
  return [
    (picksPerDay - 90) / 80,
    (weightKg - 14) / 12,
    (volumeDm3 - 30) / 25,
    (coPickPct - 50) / 30,
    (demandCv - 0.6) / 0.45,
  ];
}

export function createSlottingDataset(): SlottingDataset {
  const rand = seededPrng(8401);
  const samples = 240;
  const featureDim = 5;
  const inputs = new Float32Array(samples * featureDim);
  const labels = new Int32Array(samples);
  const previewRows: SkuSlottingRecord[] = [];

  const catalogNames = [
    'Tornillería M8 Caja',
    'Sensor Óptico Industrial',
    'Válvula Neumática 1/2',
    'Rodamiento 6204-2RS',
    'Filtro Hidráulico HF',
    'Cable Apantallado 50m',
    'Módulo PLC Compacto',
    'Embalaje Stretch 23µm',
    'Fuente Carril DIN 24V',
    'Correa Dentada HTD',
    'Bomba Centrífuga 1HP',
    'Caja Cartón Canal Doble',
  ];

  for (let i = 0; i < samples; i++) {
    const zone = i % 3;
    let picks = 0;
    let weight = 0;
    let volume = 0;
    let coPick = 0;
    let cv = 0;

    if (zone === 0) {
      // Zona A: Alta rotación, ergonómico (peso bajo/medio), alta afinidad en pedidos
      picks = 120 + rand() * 115;
      weight = 0.4 + rand() * 9.5;
      volume = 2 + rand() * 18;
      coPick = 58 + rand() * 40;
      cv = 0.08 + rand() * 0.35;
    } else if (zone === 1) {
      // Zona B: Rotación media, volumen/peso intermedio
      picks = 38 + rand() * 72;
      weight = 6 + rand() * 14;
      volume = 14 + rand() * 28;
      coPick = 28 + rand() * 42;
      cv = 0.25 + rand() * 0.55;
    } else {
      // Zona C: Baja rotación o carga pesada/voluminosa para pallet/reserva alta
      picks = 2 + rand() * 34;
      weight = 16 + rand() * 22;
      volume = 36 + rand() * 48;
      coPick = 4 + rand() * 26;
      cv = 0.5 + rand() * 0.9;
    }

    const norm = normalizeSlottingFeatures(picks, weight, volume, coPick, cv);
    for (let f = 0; f < featureDim; f++) {
      inputs[i * featureDim + f] = norm[f];
    }
    labels[i] = zone;

    if (i < 12) {
      previewRows.push({
        sku: `SKU-${(1040 + i).toString()}`,
        name: catalogNames[i % catalogNames.length],
        picksPerDay: Math.round(picks),
        weightKg: Number(weight.toFixed(1)),
        volumeDm3: Number(volume.toFixed(1)),
        coPickPct: Math.round(coPick),
        demandCv: Number(cv.toFixed(2)),
        zone,
      });
    }
  }

  return { samples, featureDim, inputs, labels, previewRows };
}

// --- 2. Predicción de Demanda 7 días y Punto de Reorden ---

export function normalizeDemandFeatures(
  lastWeekUnits: number,
  trendPct: number,
  seasonality: number,
  leadTimeDays: number,
  inTransitUnits: number
): [number, number, number, number, number] {
  return [
    (lastWeekUnits - 140) / 100,
    trendPct / 40,
    (seasonality - 1.0) / 0.5,
    (leadTimeDays - 7) / 6,
    (inTransitUnits - 80) / 80,
  ];
}

export function denormalizeDemandTarget(yNorm: number): number {
  return Math.max(0, yNorm * 140 + 160);
}

export function createDemandForecastDataset(): DemandDataset {
  const rand = seededPrng(9203);
  const samples = 220;
  const featureDim = 5;
  const inputs = new Float32Array(samples * featureDim);
  const targets = new Float32Array(samples);

  for (let i = 0; i < samples; i++) {
    const lastWeek = 25 + rand() * 255;
    const trendPct = -25 + rand() * 65;
    const seasonality = 0.7 + rand() * 0.9;
    const leadTimeDays = 2 + Math.floor(rand() * 14);
    const inTransit = rand() * 180;

    // Demanda física realista de almacén (efectos combinados + ruido logístico)
    const rawDemand =
      lastWeek * (1 + trendPct / 140) * (0.55 + 0.45 * seasonality) +
      (leadTimeDays > 9 ? 14 : 0) -
      inTransit * 0.04 +
      (rand() - 0.5) * 14;

    const norm = normalizeDemandFeatures(
      lastWeek,
      trendPct,
      seasonality,
      leadTimeDays,
      inTransit
    );
    for (let f = 0; f < featureDim; f++) {
      inputs[i * featureDim + f] = norm[f];
    }
    targets[i] = (Math.max(10, rawDemand) - 160) / 140;
  }

  const catalogSkus: DemandSkuRecord[] = [
    {
      sku: 'ALM-201',
      name: 'Caja Cartón 40×30×20',
      lastWeekUnits: 230,
      trendPct: 24,
      seasonality: 1.35,
      leadTimeDays: 5,
      inTransitUnits: 60,
      currentStock: 145,
    },
    {
      sku: 'ALM-204',
      name: 'Etiqueta Térmica 100×150',
      lastWeekUnits: 190,
      trendPct: 18,
      seasonality: 1.25,
      leadTimeDays: 7,
      inTransitUnits: 0,
      currentStock: 110,
    },
    {
      sku: 'ALM-209',
      name: 'Film Paletizar Manual',
      lastWeekUnits: 155,
      trendPct: -8,
      seasonality: 0.95,
      leadTimeDays: 4,
      inTransitUnits: 90,
      currentStock: 260,
    },
    {
      sku: 'ALM-215',
      name: 'Precinto Acrílico 48mm',
      lastWeekUnits: 265,
      trendPct: 30,
      seasonality: 1.45,
      leadTimeDays: 9,
      inTransitUnits: 50,
      currentStock: 180,
    },
    {
      sku: 'ALM-223',
      name: 'Guante Nitrilo Talla L',
      lastWeekUnits: 110,
      trendPct: 5,
      seasonality: 1.0,
      leadTimeDays: 6,
      inTransitUnits: 40,
      currentStock: 195,
    },
    {
      sku: 'ALM-238',
      name: 'Pallet Europeo EUR-1',
      lastWeekUnits: 85,
      trendPct: 12,
      seasonality: 1.15,
      leadTimeDays: 10,
      inTransitUnits: 20,
      currentStock: 75,
    },
  ];

  return { samples, featureDim, inputs, targets, catalogSkus };
}

// --- 3. Auditoría de Recepción y Picking (Autoencoder de Anomalías) ---

export function normalizeAuditVector(
  declaredKg: number,
  scaleKg: number,
  volumeDm3: number,
  pickSeconds: number,
  unitsPerLine: number
): [number, number, number, number, number] {
  const diffRatio = (scaleKg - declaredKg) / Math.max(1, declaredKg);
  return [
    Math.max(-1, Math.min(1, (declaredKg - 15) / 15)),
    Math.max(-1, Math.min(1, diffRatio * 3.0)),
    Math.max(-1, Math.min(1, (volumeDm3 - 30) / 30)),
    Math.max(-1, Math.min(1, (pickSeconds - 32) / 30)),
    Math.max(-1, Math.min(1, (unitsPerLine - 6) / 6)),
  ];
}

export function createWarehouseAuditDataset(): WarehouseAuditDataset {
  const rand = seededPrng(5117);
  const nominalSamples = 140;
  const featureDim = 5;
  const nominalInputs = new Float32Array(nominalSamples * featureDim);

  for (let i = 0; i < nominalSamples; i++) {
    const declaredKg = 4 + rand() * 22;
    // Báscula nominal dentro de ±2.5% de tolerancia
    const scaleKg = declaredKg * (1 + (rand() - 0.5) * 0.045);
    const volumeDm3 = declaredKg * 1.9 + (rand() - 0.5) * 4;
    const pickSeconds = 18 + declaredKg * 0.7 + (rand() - 0.5) * 6;
    const unitsPerLine = 2 + Math.round(rand() * 8);

    const v = normalizeAuditVector(declaredKg, scaleKg, volumeDm3, pickSeconds, unitsPerLine);
    for (let f = 0; f < featureDim; f++) {
      nominalInputs[i * featureDim + f] = v[f];
    }
  }

  const auditRecords: AuditOperationRecord[] = [
    {
      opId: 'REC-901',
      sku: 'SKU-1042',
      description: 'Recepción estándar proveedor Norte',
      declaredKg: 14.0,
      scaleKg: 14.1,
      volumeDm3: 27.0,
      pickSeconds: 27,
      unitsPerLine: 6,
      expectedAnomaly: false,
    },
    {
      opId: 'REC-902',
      sku: 'SKU-1088',
      description: 'Subpeso crítico (faltan piezas en caja)',
      declaredKg: 18.0,
      scaleKg: 11.4,
      volumeDm3: 34.0,
      pickSeconds: 31,
      unitsPerLine: 8,
      expectedAnomaly: true,
    },
    {
      opId: 'PCK-903',
      sku: 'SKU-1019',
      description: 'Picking zona A nominal',
      declaredKg: 7.5,
      scaleKg: 7.4,
      volumeDm3: 15.0,
      pickSeconds: 22,
      unitsPerLine: 4,
      expectedAnomaly: false,
    },
    {
      opId: 'PCK-904',
      sku: 'SKU-1120',
      description: 'Bulto duplicado / sobrepeso en báscula',
      declaredKg: 10.0,
      scaleKg: 15.8,
      volumeDm3: 19.0,
      pickSeconds: 26,
      unitsPerLine: 5,
      expectedAnomaly: true,
    },
    {
      opId: 'REC-905',
      sku: 'SKU-1055',
      description: 'Recepción paletizada nominal',
      declaredKg: 22.0,
      scaleKg: 21.8,
      volumeDm3: 41.0,
      pickSeconds: 34,
      unitsPerLine: 7,
      expectedAnomaly: false,
    },
    {
      opId: 'PCK-906',
      sku: 'SKU-1144',
      description: 'Demora anómala / error ubicación',
      declaredKg: 9.0,
      scaleKg: 9.1,
      volumeDm3: 49.0,
      pickSeconds: 78,
      unitsPerLine: 2,
      expectedAnomaly: true,
    },
    {
      opId: 'REC-907',
      sku: 'SKU-1071',
      description: 'Recepción directa muelle 3',
      declaredKg: 12.5,
      scaleKg: 12.6,
      volumeDm3: 24.0,
      pickSeconds: 25,
      unitsPerLine: 5,
      expectedAnomaly: false,
    },
    {
      opId: 'PCK-908',
      sku: 'SKU-1190',
      description: 'Caja vacía / lectura RFID sin contenido',
      declaredKg: 16.0,
      scaleKg: 2.1,
      volumeDm3: 30.0,
      pickSeconds: 29,
      unitsPerLine: 9,
      expectedAnomaly: true,
    },
  ];

  const auditInputs = new Float32Array(auditRecords.length * featureDim);
  auditRecords.forEach((rec, row) => {
    const v = normalizeAuditVector(
      rec.declaredKg,
      rec.scaleKg,
      rec.volumeDm3,
      rec.pickSeconds,
      rec.unitsPerLine
    );
    for (let f = 0; f < featureDim; f++) {
      auditInputs[row * featureDim + f] = v[f];
    }
  });

  return {
    nominalSamples,
    featureDim,
    nominalInputs,
    auditInputs,
    auditRecords,
  };
}
