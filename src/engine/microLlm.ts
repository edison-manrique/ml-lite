import { ArenaAIEngine } from './aiEngine';
import { ActivationKind, TaskKind, type NetworkStats, type WasmModelSnapshot } from './types';

// ============================================================================
// microLlm.ts — Micro-IA con Tokenizador BPE Aprendido + Clasificador Q&A WASM
// ============================================================================

export interface BpeMergeRule {
  left: string;
  right: string;
  merged: string;
  freq: number;
}

export interface BpeTokenization {
  tokens: string[];
  ids: number[];
  charsCount: number;
  compressionRatio: number;
}

export interface QaEntry {
  id: string;
  prompts: string[];
  answer: string;
  topic: string;
}

export interface QaPrediction {
  answer: string;
  topic: string;
  confidence: number;
  isTrained: boolean;
  tokenization: BpeTokenization;
  alternatives: Array<{ topic: string; confidence: number }>;
}

export interface MicroIaBundle {
  format: 'ml-lite-micro-ia-v1';
  savedAt: string;
  bpe: {
    merges: BpeMergeRule[];
    vocabEntries: Array<[string, number]>;
  };
  corpus: QaEntry[];
  learnedIds: string[];
  model: WasmModelSnapshot | null;
}

export interface KnowledgeItemView {
  entry: QaEntry;
  isLearned: boolean;
}

const STOPWORDS = new Set([
  'el',
  'la',
  'los',
  'las',
  'un',
  'una',
  'de',
  'del',
  'en',
  'y',
  'o',
  'a',
  'al',
  'que',
  'como',
  'cual',
  'donde',
  'cuando',
  'por',
  'para',
  'con',
  'sin',
  'se',
  'es',
  'son',
  'esta',
  'te',
  'tu',
  'su',
  'mi',
  'me',
  'hay',
  'mas',
]);

export function normalizeText(raw: string): string {
  return raw
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/([¿?¡!.,:;()])/g, ' $1 ')
    .trim();
}

function hashFnv1a(str: string, seed: number): number {
  let h = (2166136261 ^ seed) >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

export class MicroBpeTokenizer {
  private merges: BpeMergeRule[] = [];
  private vocab = new Map<string, number>([['<unk>', 0]]);

  reset(): void {
    this.merges = [];
    this.vocab = new Map<string, number>([['<unk>', 0]]);
  }

  fit(corpusTexts: ReadonlyArray<string>, targetMerges = 88): {
    vocabSize: number;
    mergeCount: number;
    topMerges: BpeMergeRule[];
  } {
    this.reset();
    const wordFreq = new Map<string, number>();

    for (let tIdx = 0; tIdx < corpusTexts.length; tIdx++) {
      const words = normalizeText(corpusTexts[tIdx]).split(/\s+/);
      for (let wIdx = 0; wIdx < words.length; wIdx++) {
        const w = words[wIdx];
        if (!w) continue;
        const seq = [...w, '</w>'];
        const key = seq.join(' ');
        wordFreq.set(key, (wordFreq.get(key) ?? 0) + 1);
        for (let c = 0; c < seq.length; c++) {
          if (!this.vocab.has(seq[c])) {
            this.vocab.set(seq[c], this.vocab.size);
          }
        }
      }
    }

    let wordEntries = Array.from(wordFreq.entries()).map(([k, freq]) => ({
      syms: k.split(' '),
      freq,
    }));

    for (let m = 0; m < targetMerges; m++) {
      const pairCounts = new Map<string, number>();
      for (let i = 0; i < wordEntries.length; i++) {
        const { syms, freq } = wordEntries[i];
        for (let j = 0; j < syms.length - 1; j++) {
          const pk = `${syms[j]}\t${syms[j + 1]}`;
          pairCounts.set(pk, (pairCounts.get(pk) ?? 0) + freq);
        }
      }

      let bestPair: string | null = null;
      let bestFreq = 1;
      for (const [pk, f] of pairCounts) {
        if (f > bestFreq) {
          bestFreq = f;
          bestPair = pk;
        }
      }
      if (!bestPair) break;

      const sep = bestPair.indexOf('\t');
      const left = bestPair.slice(0, sep);
      const right = bestPair.slice(sep + 1);
      const merged = left + right;
      this.merges.push({ left, right, merged, freq: bestFreq });
      if (!this.vocab.has(merged)) {
        this.vocab.set(merged, this.vocab.size);
      }

      wordEntries = wordEntries.map((entry) => {
        const out: string[] = [];
        const syms = entry.syms;
        for (let i = 0; i < syms.length; i++) {
          if (i < syms.length - 1 && syms[i] === left && syms[i + 1] === right) {
            out.push(merged);
            i++;
          } else {
            out.push(syms[i]);
          }
        }
        return { syms: out, freq: entry.freq };
      });
    }

    return {
      vocabSize: this.vocab.size,
      mergeCount: this.merges.length,
      topMerges: this.merges.slice(0, 14),
    };
  }

  tokenize(text: string): BpeTokenization {
    const cleanText = text.trim();
    const tokens: string[] = [];
    const words = normalizeText(cleanText).split(/\s+/);

    for (let wIdx = 0; wIdx < words.length; wIdx++) {
      const w = words[wIdx];
      if (!w) continue;
      let syms = [...w, '</w>'];
      for (let m = 0; m < this.merges.length; m++) {
        const rule = this.merges[m];
        const next: string[] = [];
        for (let i = 0; i < syms.length; i++) {
          if (i < syms.length - 1 && syms[i] === rule.left && syms[i + 1] === rule.right) {
            next.push(rule.merged);
            i++;
          } else {
            next.push(syms[i]);
          }
        }
        syms = next;
      }
      for (let i = 0; i < syms.length; i++) {
        tokens.push(syms[i]);
      }
    }

    const ids = tokens.map((t) => this.vocab.get(t) ?? 0);
    const charsCount = cleanText.length;
    const compressionRatio =
      tokens.length > 0 ? Math.max(1, charsCount) / tokens.length : 1;
    return { tokens, ids, charsCount, compressionRatio };
  }

  getVocabSize(): number {
    return this.vocab.size;
  }

  getMerges(): ReadonlyArray<BpeMergeRule> {
    return this.merges;
  }

  exportState(): { merges: BpeMergeRule[]; vocabEntries: Array<[string, number]> } {
    return {
      merges: this.merges.map((m) => ({ ...m })),
      vocabEntries: Array.from(this.vocab.entries()),
    };
  }

  importState(state: {
    merges: ReadonlyArray<BpeMergeRule>;
    vocabEntries: ReadonlyArray<[string, number]>;
  }): void {
    this.merges = state.merges.map((m) => ({
      left: String(m.left),
      right: String(m.right),
      merged: String(m.merged),
      freq: Number(m.freq) || 1,
    }));
    this.vocab = new Map<string, number>();
    for (let i = 0; i < state.vocabEntries.length; i++) {
      const pair = state.vocabEntries[i];
      if (Array.isArray(pair) && pair.length === 2) {
        this.vocab.set(String(pair[0]), Number(pair[1]));
      }
    }
    if (!this.vocab.has('<unk>')) {
      this.vocab.set('<unk>', 0);
    }
  }
}

export const DEFAULT_QA_CORPUS: ReadonlyArray<QaEntry> = [
  {
    id: 'saludo',
    topic: 'Saludo',
    prompts: ['hola', 'buenos dias', 'buenas tardes', 'hey que tal', 'saludos'],
    answer:
      '¡Hola! Soy la Micro-IA de ArenaWASM. Tokenizo tus preguntas con BPE y ejecuto la inferencia en memoria lineal WebAssembly.',
  },
  {
    id: 'identidad',
    topic: 'Identidad',
    prompts: [
      'quien eres',
      'que eres',
      'como te llamas',
      'cual es tu nombre',
      'presentate',
      'tu sistema',
    ],
    answer:
      'Soy ml-lite (ArenaWASM), un motor de IA Zero-Alloc compilado en AssemblyScript con frontend reactivo en SolidJS.',
  },
  {
    id: 'arena',
    topic: 'Arena Zero-Alloc',
    prompts: [
      'que es arena.ts',
      'asignador de memoria arena',
      'memoria zero alloc',
      'explica el asignador arena',
      'como gestionas la memoria',
    ],
    answer:
      'arena.ts divide la memoria lineal WASM en dos arenas alineadas a 16 bytes: 2 MiB Persistente para pesos y 4 MiB Scratchpad temporal.',
  },
  {
    id: 'scratchpad',
    topic: 'Cero Fugas',
    prompts: [
      'como evitas fugas de memoria',
      'scratchpad 0 bytes',
      'sin garbage collector',
      'por que 0 bytes retenidos',
    ],
    answer:
      'Cada paso de entrenamiento guarda un checkpoint con saveScratch() y libera todo al instante con restoreScratch(), dejando 0 B fugados.',
  },
  {
    id: 'bpe',
    topic: 'Tokenizador BPE',
    prompts: [
      'que es bpe o tokenizar',
      'como tokenizas palabras',
      'como aprendes a tokenizar',
      'subpalabras bpe texto',
    ],
    answer:
      'Mi tokenizador Byte-Pair Encoding parte de caracteres individuales y fusiona los pares frecuentes del corpus para representar raíces y subpalabras.',
  },
  {
    id: 'sindy',
    topic: 'Ensemble-SINDy',
    prompts: [
      'para que sirve sindy',
      'ecuaciones diferenciales ruido',
      'ensemble sindy espurios',
      'descubrir ecuaciones con mucho ruido',
    ],
    answer:
      'Ensemble-SINDy combina Weak-Form integral, filtro Savitzky-Golay y bagging por bloques para podar términos espurios hasta con 20% de ruido.',
  },
  {
    id: 'slotting',
    topic: 'Slotting ABC',
    prompts: [
      'que es slotting abc',
      'como organizas el almacen zona a',
      'donde guardo sku rotacion',
      'zonas a b c ubicacion',
    ],
    answer:
      'El módulo logístico clasifica cada SKU en Zona A, B o C según rotación, pickings diarios, volumen y peso usando AdamW Mini-Batch.',
  },
  {
    id: 'demanda',
    topic: 'Demanda y ROP',
    prompts: [
      'como predices demanda',
      'punto de reorden rop',
      'reposicion de inventario',
      'cuanto comprar stock',
    ],
    answer:
      'La red regresora estima las unidades esperadas a 7 días y calcula automáticamente el Punto de Reorden (ROP) y cantidad a pedir.',
  },
  {
    id: 'autoencoder',
    topic: 'Auditoría Báscula',
    prompts: [
      'como detectas anomalias en bascula',
      'autoencoder picking peso',
      'auditoria de muelle errores',
    ],
    answer:
      'Un Autoencoder [5→10→2→10→5] entrenado solo con despachos nominales marca anomalías cuando el error MSE de reconstrucción supera el umbral.',
  },
  {
    id: 'michi',
    topic: 'Michi RL',
    prompts: [
      'como aprende a jugar michi',
      'q learning tres en raya',
      'remate tablero michi',
    ],
    answer:
      'Michi usa una red [27→96→64→9] con simetría rotacional y respaldo Bellman Minimax-TD (γ=0.65) para priorizar el remate inmediato (+1.00).',
  },
  {
    id: 'pista',
    topic: 'Piloto Universal',
    prompts: [
      'como maneja en cualquier pista',
      'sensores lidar auto pista',
      'conduccion autonoma curvas aleatorias',
    ],
    answer:
      'El piloto usa 7 haces LiDAR egocéntricos [8→40→24→2], entrenamiento sobre pistas aleatorias y aumento espejo para conducir circuitos inéditos sin reentrenar.',
  },
  {
    id: 'adamw',
    topic: 'Optimizador AdamW',
    prompts: [
      'que optimizador usas',
      'adamw y silu activaciones',
      'como funciona adamw en tu motor',
      'entrenamiento mini batch',
    ],
    answer:
      'Entreno en AssemblyScript con kernels f32 desenrollados 4x, activaciones SiLU/Tanh/LeakyReLU y optimizador AdamW desacoplado en mini-batches.',
  },
];

export const WAREHOUSE_SUPPORT_CORPUS: ReadonlyArray<QaEntry> = [
  {
    id: 'recepcion',
    topic: 'Recepción de Muelle',
    prompts: ['como recibo mercaderia', 'protocolo descarga proveedor', 'control guias recepcion'],
    answer:
      'Verifica la guía de remisión contra la orden de compra, escanea el lote antes de ingresar a zona de staging y reporta mermas en báscula.',
  },
  {
    id: 'picking_rf',
    topic: 'Picking con Pistola RF',
    prompts: ['como hago picking', 'uso escaner rf pedido', 'error codigo barras picking'],
    answer:
      'Escanea primero la ubicación de pasillo, confirma el SKU y valida la cantidad solicitada antes de cerrar la caja en el carro.',
  },
  {
    id: 'cadena_frio',
    topic: 'Cámara de Frío',
    prompts: ['temperatura camara frio', 'puerta abierta frigorifico', 'alerta termica congelado'],
    answer:
      'Mantén el setpoint entre -2°C y +4°C en refrigerado; si la puerta queda abierta más de 3 minutos registra infiltración térmica y revisa el compresor.',
  },
  {
    id: 'slotting_abc_op',
    topic: 'Ubicación Zona A/B/C',
    prompts: ['donde coloco producto alta rotacion', 'criterio zona a b c', 'reubicar sku lento'],
    answer:
      'Los SKU de alta rotación diaria van a Zona A cerca del muelle a altura ergonómica; los de rotación media a Zona B y reserva estacional a Zona C.',
  },
  {
    id: 'seguridad_montacargas',
    topic: 'Seguridad de Pasillos',
    prompts: ['velocidad maxima montacargas', 'uso epp almacen', 'norma pasillo agv'],
    answer:
      'Circula a máximo 8 km/h en pasillos de picking, respeta los cruces peatonales señalizados y usa chaleco reflectante más calzado de seguridad.',
  },
  {
    id: 'inventario_ciclico',
    topic: 'Conteo Cíclico',
    prompts: ['cuando hacer conteo ciclico', 'diferencia stock sistema', 'ajuste inventario fisicamente'],
    answer:
      'Ejecuta conteos cíclicos semanales en Zona A y bloquea temporalmente la ubicación si la diferencia supera el 2% hasta recontar con supervisor.',
  },
  {
    id: 'despacho_bascula',
    topic: 'Control en Báscula',
    prompts: ['diferencia peso despacho', 'alerta bascula camion', 'verificacion peso pedido'],
    answer:
      'Si el peso medido en báscula difiere más de 3% del peso teórico declarado, retén el bulto para auditoría manual de unidades.',
  },
  {
    id: 'turno_soporte',
    topic: 'Soporte y Horarios',
    prompts: ['horario soporte almacen', 'quien autoriza merma', 'contacto supervisor turno'],
    answer:
      'El soporte operativo atiende en turnos de 06:00 a 22:00; las mermas y ajustes críticos requieren aprobación del jefe de turno en sistema.',
  },
];

function splitCsvLine(line: string, delimiter: string): string[] {
  const cells: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === delimiter && !inQuotes) {
      cells.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  cells.push(cur.trim());
  return cells;
}

export function parseTrainingListText(rawText: string, fileName = ''): QaEntry[] {
  const trimmed = rawText.replace(/^\uFEFF/, '').trim();
  if (!trimmed) {
    throw new Error('El archivo o texto de entrenamiento está vacío.');
  }

  if (trimmed.startsWith('{') || trimmed.startsWith('[') || fileName.toLowerCase().endsWith('.json')) {
    const parsed = JSON.parse(trimmed) as unknown;
    const arr = Array.isArray(parsed)
      ? parsed
      : parsed && typeof parsed === 'object' && Array.isArray((parsed as { corpus?: unknown[] }).corpus)
        ? (parsed as { corpus: unknown[] }).corpus
        : null;
    if (!arr) {
      throw new Error('El JSON debe ser un arreglo de objetos { topic, prompts, answer }.');
    }

    const entries: QaEntry[] = [];
    for (let i = 0; i < arr.length && entries.length < 32; i++) {
      const row = arr[i] as Record<string, unknown>;
      if (!row || typeof row !== 'object') continue;
      const rawAns = String(row.answer ?? row.respuesta ?? '').trim();
      const rawTopic = String(row.topic ?? row.tema ?? row.category ?? '').trim();
      const rawPrompts = Array.isArray(row.prompts)
        ? row.prompts.map((p) => String(p).trim()).filter(Boolean)
        : Array.isArray(row.preguntas)
          ? row.preguntas.map((p) => String(p).trim()).filter(Boolean)
          : String(row.question ?? row.pregunta ?? row.prompt ?? '')
              .split(/[|;]+/)
              .map((p) => p.trim())
              .filter(Boolean);

      if (!rawAns || rawPrompts.length === 0) continue;
      entries.push({
        id: String(row.id ?? `tema_${i + 1}_${rawTopic.toLowerCase().replace(/[^a-z0-9]+/g, '_')}`),
        topic: rawTopic || `Tema ${i + 1}`,
        prompts: rawPrompts,
        answer: rawAns,
      });
    }
    if (entries.length === 0) {
      throw new Error('No se encontraron pares válidos de preguntas y respuestas en el JSON.');
    }
    return entries;
  }

  // Formato CSV / TXT (tema,pregunta|variación,respuesta  ó  pregunta,respuesta)
  const lines = trimmed
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('#'));
  if (lines.length === 0) {
    throw new Error('No hay filas de entrenamiento válidas en el archivo.');
  }

  const headerProbe = lines[0];
  const delimiter = headerProbe.includes('\t')
    ? '\t'
    : headerProbe.split(';').length >= 2 && !headerProbe.includes(',')
      ? ';'
      : ',';

  const firstCells = splitCsvLine(lines[0], delimiter).map((c) => c.toLowerCase());
  const looksLikeHeader =
    firstCells.some((c) => c.includes('pregunta') || c.includes('question') || c.includes('prompt')) &&
    firstCells.some((c) => c.includes('respuesta') || c.includes('answer'));

  const startIdx = looksLikeHeader ? 1 : 0;
  const grouped = new Map<string, QaEntry>();

  for (let i = startIdx; i < lines.length; i++) {
    const cells = splitCsvLine(lines[i], delimiter);
    if (cells.length < 2) continue;

    let topic = '';
    let promptCol = '';
    let answer = '';
    if (cells.length >= 3) {
      topic = cells[0];
      promptCol = cells[1];
      answer = cells.slice(2).join(', ');
    } else {
      promptCol = cells[0];
      answer = cells[1];
      const firstWords = promptCol.split(/\s+/).slice(0, 3).join(' ');
      topic = firstWords || `Tema ${grouped.size + 1}`;
    }

    const prompts = promptCol
      .split(/[|;]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (!answer.trim() || prompts.length === 0) continue;

    const groupKey = `${topic.toLowerCase()}::${answer.trim().toLowerCase()}`;
    const existing = grouped.get(groupKey);
    if (existing) {
      for (let p = 0; p < prompts.length; p++) {
        if (!existing.prompts.includes(prompts[p])) {
          existing.prompts.push(prompts[p]);
        }
      }
    } else if (grouped.size < 32) {
      grouped.set(groupKey, {
        id: `imp_${grouped.size + 1}_${topic.toLowerCase().replace(/[^a-z0-9]+/g, '_').slice(0, 18)}`,
        topic: topic.trim() || `Tema ${grouped.size + 1}`,
        prompts,
        answer: answer.trim(),
      });
    }
  }

  const out = Array.from(grouped.values());
  if (out.length === 0) {
    throw new Error('Formato CSV no reconocido. Usa columnas: tema,pregunta,respuesta');
  }
  return out;
}

export function generateTrainingTemplateCsv(): string {
  return [
    'tema,preguntas,respuesta',
    'Horario,"cual es el horario de atencion|a que hora abren|horario laboral","Atendemos de lunes a sábado de 08:00 a 19:00 horas."',
    'Garantia,"como funciona la garantia|cuanto dura la garantia|devolucion por falla","Todos los equipos incluyen 12 meses de garantía directa con cambio en 48 horas."',
    'Envios,"cuanto tarda el envio|hacen envios a provincia|costo de despacho","Despachamos en 24 horas en ciudad y 48–72 horas a todo el país."',
  ].join('\n');
}

export function generateTrainingTemplateJson(): string {
  return JSON.stringify(
    [
      {
        topic: 'Horario',
        prompts: ['cual es el horario de atencion', 'a que hora abren', 'horario laboral'],
        answer: 'Atendemos de lunes a sábado de 08:00 a 19:00 horas.',
      },
      {
        topic: 'Garantia',
        prompts: ['como funciona la garantia', 'cuanto dura la garantia', 'devolucion por falla'],
        answer: 'Todos los equipos incluyen 12 meses de garantía directa con cambio en 48 horas.',
      },
      {
        topic: 'Envios',
        prompts: ['cuanto tarda el envio', 'hacen envios a provincia', 'costo de despacho'],
        answer: 'Despachamos en 24 horas en ciudad y 48–72 horas a todo el país.',
      },
    ],
    null,
    2
  );
}

export class MicroQaAgent {
  private readonly engine: ArenaAIEngine;
  readonly tokenizer = new MicroBpeTokenizer();
  private corpus: QaEntry[] = DEFAULT_QA_CORPUS.map((item) => ({
    ...item,
    prompts: [...item.prompts],
  }));
  private learnedIds = new Set<string>();
  private tokenizerReady = false;
  private modelReady = false;
  private lastLoss = 0;
  private lastAccuracy = 0;

  constructor(engine: ArenaAIEngine) {
    this.engine = engine;
  }

  resetAll(preset: 'default' | 'warehouse' = 'default'): void {
    const src = preset === 'warehouse' ? WAREHOUSE_SUPPORT_CORPUS : DEFAULT_QA_CORPUS;
    this.tokenizer.reset();
    this.corpus = src.map((item) => ({
      ...item,
      prompts: [...item.prompts],
    }));
    this.learnedIds.clear();
    this.tokenizerReady = false;
    this.modelReady = false;
    this.lastLoss = 0;
    this.lastAccuracy = 0;
    this.engine.buildModel(
      [64, 96, 48, this.corpus.length],
      ActivationKind.SiLU,
      TaskKind.Classification,
      202
    );
  }

  loadTrainingCorpus(entries: ReadonlyArray<QaEntry>, mode: 'replace' | 'merge' = 'replace'): number {
    const cloned = entries.slice(0, 32).map((e, idx) => ({
      id: e.id || `entry_${idx + 1}`,
      topic: e.topic,
      prompts: [...e.prompts],
      answer: e.answer,
    }));
    if (mode === 'replace') {
      this.corpus = cloned;
      this.learnedIds.clear();
      this.tokenizer.reset();
      this.tokenizerReady = false;
    } else {
      for (let i = 0; i < cloned.length && this.corpus.length < 32; i++) {
        const item = cloned[i];
        const existing = this.corpus.find(
          (c) => c.topic.toLowerCase() === item.topic.toLowerCase()
        );
        if (existing) {
          existing.answer = item.answer;
          for (let p = 0; p < item.prompts.length; p++) {
            if (!existing.prompts.includes(item.prompts[p])) {
              existing.prompts.push(item.prompts[p]);
            }
          }
          this.learnedIds.delete(existing.id);
        } else {
          this.corpus.push({
            ...item,
            id: `${item.id}_${this.corpus.length + 1}`,
          });
        }
      }
      this.tokenizerReady = false;
    }
    this.modelReady = false;
    this.lastLoss = 0;
    this.lastAccuracy = 0;
    this.engine.buildModel(
      [64, 96, 48, Math.max(2, this.corpus.length)],
      ActivationKind.SiLU,
      TaskKind.Classification,
      202
    );
    return this.corpus.length;
  }

  learnTokenizer(targetMerges = 88): {
    vocabSize: number;
    mergeCount: number;
    topMerges: BpeMergeRule[];
  } {
    const texts: string[] = [];
    for (let i = 0; i < this.corpus.length; i++) {
      texts.push(this.corpus[i].topic, ...this.corpus[i].prompts, this.corpus[i].answer);
    }
    const res = this.tokenizer.fit(texts, targetMerges);
    this.tokenizerReady = true;
    return res;
  }

  encodeText64(text: string): Float32Array {
    const { tokens } = this.tokenizer.tokenize(text);
    const vec = new Float32Array(64);
    const D = 62;

    const addFeature = (key: string, weight: number): void => {
      for (let k = 0; k < 2; k++) {
        const h = hashFnv1a(key, 101 + k * 977);
        vec[h % D] += (((h >>> 5) & 1) === 0 ? 1 : -1) * weight;
      }
    };

    for (let i = 0; i < tokens.length; i++) {
      const clean = tokens[i].replace('</w>', '');
      if (!clean || /^[¿?¡!.,:;()]$/.test(clean)) continue;
      const isStop = STOPWORDS.has(clean);
      const w = isStop ? 0.12 : clean.length >= 4 ? 1.55 : clean.length >= 2 ? 0.9 : 0.35;
      addFeature(`T:${tokens[i]}`, w);
    }

    const words = normalizeText(text).split(/\s+/);
    for (let wIdx = 0; wIdx < words.length; wIdx++) {
      const w = words[wIdx];
      if (!w || STOPWORDS.has(w) || /^[¿?¡!.,:;()]$/.test(w)) continue;
      const padded = `<${w}>`;
      for (let i = 0; i <= padded.length - 3; i++) {
        addFeature(`G:${padded.slice(i, i + 3)}`, 0.75);
      }
      if (w.length >= 4) {
        addFeature(`S:${w.slice(0, 4)}`, 1.25);
      }
    }

    let norm = 0;
    for (let i = 0; i < D; i++) norm += vec[i] * vec[i];
    norm = Math.sqrt(norm) || 1;
    for (let i = 0; i < D; i++) vec[i] /= norm;
    vec[62] = Math.min(1, tokens.length / 22);
    vec[63] = tokens.some((t) => t.includes('?')) ? 1 : 0;
    return vec;
  }

  private buildQaTrainingTensors(): {
    inputs: Float32Array;
    labels: Int32Array;
    total: number;
    numClasses: number;
  } {
    const numClasses = this.corpus.length;
    const samplesX: Float32Array[] = [];
    const labelsY: number[] = [];

    for (let c = 0; c < numClasses; c++) {
      const entry = this.corpus[c];
      for (let p = 0; p < entry.prompts.length; p++) {
        const prompt = entry.prompts[p];
        samplesX.push(this.encodeText64(prompt));
        labelsY.push(c);

        const contentWords = normalizeText(prompt)
          .split(/\s+/)
          .filter((w) => w.length > 2 && !STOPWORDS.has(w) && !/^[¿?¡!.,:;()]$/.test(w));
        for (let k = 0; k < contentWords.length; k++) {
          samplesX.push(this.encodeText64(contentWords[k]));
          labelsY.push(c);
        }
      }
    }

    const total = Math.min(samplesX.length, 1024);
    const inputs = new Float32Array(total * 64);
    const labels = new Int32Array(total);
    for (let i = 0; i < total; i++) {
      inputs.set(samplesX[i], i * 64);
      labels[i] = labelsY[i];
    }
    return { inputs, labels, total, numClasses };
  }

  trainQaModel(epochs = 50): NetworkStats {
    if (!this.tokenizerReady) {
      this.learnTokenizer(88);
    }

    const { inputs, labels, total, numClasses } = this.buildQaTrainingTensors();
    this.engine.buildModel([64, 96, 48, numClasses], ActivationKind.SiLU, TaskKind.Classification, 202);
    this.engine.loadClassificationBatch(inputs, labels, total);
    const stats = this.engine.trainMiniBatch(epochs, Math.min(16, total), 0.018, 1e-4);
    this.modelReady = true;
    this.lastLoss = stats.loss;
    this.lastAccuracy = stats.accuracy;
    this.learnedIds = new Set(this.corpus.map((c) => c.id));
    return stats;
  }

  async trainQaModelAsync(
    epochs = 50,
    onProgress?: (pct: number, stepLoss: number) => void
  ): Promise<NetworkStats> {
    if (!this.tokenizerReady) {
      this.learnTokenizer(88);
    }
    const { inputs, labels, total, numClasses } = this.buildQaTrainingTensors();
    this.engine.buildModel([64, 96, 48, numClasses], ActivationKind.SiLU, TaskKind.Classification, 202);
    this.engine.loadClassificationBatch(inputs, labels, total);

    const chunk = 10;
    let stats = this.engine.getStats();
    for (let done = 0; done < epochs; done += chunk) {
      const ep = Math.min(chunk, epochs - done);
      stats = this.engine.trainMiniBatch(ep, Math.min(16, total), 0.018, 1e-4);
      onProgress?.(Math.round(((done + ep) / epochs) * 100), stats.loss);
      await new Promise<void>((r) => window.setTimeout(r, 0));
    }
    this.modelReady = true;
    this.lastLoss = stats.loss;
    this.lastAccuracy = stats.accuracy;
    this.learnedIds = new Set(this.corpus.map((c) => c.id));
    return stats;
  }

  addCustomQa(question: string, answer: string, topic?: string): boolean {
    const qClean = question.trim();
    const aClean = answer.trim();
    if (!qClean || !aClean || this.corpus.length >= 32) {
      return false;
    }
    const prompts = qClean
      .split(/[|;]+/)
      .map((p) => p.trim())
      .filter(Boolean);
    if (prompts.length === 0) return false;

    this.corpus.push({
      id: `custom_${Date.now()}_${this.corpus.length + 1}`,
      topic: topic?.trim() || `Personalizado ${this.corpus.length + 1}`,
      prompts,
      answer: aClean,
    });
    this.tokenizerReady = false;
    this.modelReady = false;
    return true;
  }

  addPromptVariation(entryId: string, promptText: string): boolean {
    const q = promptText.trim();
    if (!q) return false;
    const item = this.corpus.find((c) => c.id === entryId);
    if (!item || item.prompts.includes(q)) return false;
    item.prompts.push(q);
    this.learnedIds.delete(entryId);
    this.tokenizerReady = false;
    this.modelReady = false;
    return true;
  }

  removeQaEntry(entryId: string): boolean {
    if (this.corpus.length <= 2) return false;
    const prevLen = this.corpus.length;
    this.corpus = this.corpus.filter((c) => c.id !== entryId);
    if (this.corpus.length === prevLen) return false;
    this.learnedIds.delete(entryId);
    this.modelReady = false;
    return true;
  }

  exportBundle(): MicroIaBundle {
    return {
      format: 'ml-lite-micro-ia-v1',
      savedAt: new Date().toISOString(),
      bpe: this.tokenizer.exportState(),
      corpus: this.corpus.map((e) => ({
        ...e,
        prompts: [...e.prompts],
      })),
      learnedIds: Array.from(this.learnedIds),
      model: this.modelReady ? this.engine.exportModelSnapshot() : null,
    };
  }

  importBundle(rawJson: string): {
    corpusCount: number;
    vocabSize: number;
    modelRestored: boolean;
  } {
    const parsed = JSON.parse(rawJson) as MicroIaBundle;
    if (!parsed || parsed.format !== 'ml-lite-micro-ia-v1' || !Array.isArray(parsed.corpus)) {
      throw new Error('Archivo de modelo Micro-IA incompatible (formato esperado: ml-lite-micro-ia-v1).');
    }
    if (parsed.corpus.length < 2) {
      throw new Error('El modelo importado debe contener al menos 2 temas en el corpus.');
    }

    this.corpus = parsed.corpus.slice(0, 32).map((e, i) => ({
      id: String(e.id || `imp_${i + 1}`),
      topic: String(e.topic || `Tema ${i + 1}`),
      prompts: Array.isArray(e.prompts) ? e.prompts.map((p) => String(p)) : [],
      answer: String(e.answer || ''),
    }));

    this.tokenizer.importState(parsed.bpe);
    this.tokenizerReady = this.tokenizer.getVocabSize() > 1;

    let modelRestored = false;
    if (parsed.model && parsed.model.topology[parsed.model.topology.length - 1] === this.corpus.length) {
      const stats = this.engine.importModelSnapshot(parsed.model);
      this.modelReady = true;
      this.lastLoss = stats.loss;
      this.lastAccuracy = stats.accuracy;
      this.learnedIds = new Set(
        Array.isArray(parsed.learnedIds) ? parsed.learnedIds : this.corpus.map((c) => c.id)
      );
      modelRestored = true;
    } else {
      this.modelReady = false;
      this.learnedIds.clear();
      this.lastLoss = 0;
      this.lastAccuracy = 0;
      this.engine.buildModel(
        [64, 96, 48, this.corpus.length],
        ActivationKind.SiLU,
        TaskKind.Classification,
        202
      );
    }

    return {
      corpusCount: this.corpus.length,
      vocabSize: this.tokenizer.getVocabSize(),
      modelRestored,
    };
  }

  ask(question: string): QaPrediction {
    const tokenization = this.tokenizer.tokenize(question);
    const numClasses = this.corpus.length;
    const vec = this.encodeText64(question);
    const probs = this.engine.predictBatch(vec, 1, numClasses);

    const ranked: Array<{ idx: number; prob: number }> = [];
    for (let i = 0; i < numClasses; i++) {
      ranked.push({ idx: i, prob: probs[i] ?? 0 });
    }
    ranked.sort((a, b) => b.prob - a.prob);

    const top = ranked[0];
    const entry = this.corpus[top.idx];

    let answerText = entry.answer;
    if (!this.modelReady) {
      answerText =
        'La red aún no ha sido entrenada: pulsa «1. Aprender BPE» y «2. Entrenar Red Q&A» o carga un modelo entrenado.';
    } else if (top.prob < 0.25) {
      answerText = `Confianza baja (${Math.round(top.prob * 100)}%). Tema más cercano: ${entry.topic}. Revisa la lista de conocimiento para ver qué puedes preguntar o añade esta frase.`;
    }

    return {
      answer: answerText,
      topic: entry.topic,
      confidence: top.prob,
      isTrained: this.modelReady,
      tokenization,
      alternatives: ranked.slice(0, 3).map((r) => ({
        topic: this.corpus[r.idx].topic,
        confidence: r.prob,
      })),
    };
  }

  getCorpus(): ReadonlyArray<QaEntry> {
    return this.corpus;
  }

  getKnowledgeItems(): KnowledgeItemView[] {
    return this.corpus.map((entry) => ({
      entry,
      isLearned: this.modelReady && this.learnedIds.has(entry.id),
    }));
  }

  getStatus(): {
    tokenizerReady: boolean;
    modelReady: boolean;
    vocabSize: number;
    mergeCount: number;
    qaCount: number;
    learnedCount: number;
    loss: number;
    accuracy: number;
  } {
    return {
      tokenizerReady: this.tokenizerReady,
      modelReady: this.modelReady,
      vocabSize: this.tokenizer.getVocabSize(),
      mergeCount: this.tokenizer.getMerges().length,
      qaCount: this.corpus.length,
      learnedCount: this.modelReady ? this.learnedIds.size : 0,
      loss: this.lastLoss,
      accuracy: this.lastAccuracy,
    };
  }
}
