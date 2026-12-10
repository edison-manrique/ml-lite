import { ArenaAIEngine } from './aiEngine';
import { ActivationKind, TaskKind, type NetworkStats } from './types';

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

export class MicroQaAgent {
  private readonly engine: ArenaAIEngine;
  readonly tokenizer = new MicroBpeTokenizer();
  private corpus: QaEntry[] = DEFAULT_QA_CORPUS.map((item) => ({
    ...item,
    prompts: [...item.prompts],
  }));
  private tokenizerReady = false;
  private modelReady = false;
  private lastLoss = 0;
  private lastAccuracy = 0;

  constructor(engine: ArenaAIEngine) {
    this.engine = engine;
  }

  resetAll(): void {
    this.tokenizer.reset();
    this.corpus = DEFAULT_QA_CORPUS.map((item) => ({
      ...item,
      prompts: [...item.prompts],
    }));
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

  learnTokenizer(targetMerges = 88): {
    vocabSize: number;
    mergeCount: number;
    topMerges: BpeMergeRule[];
  } {
    const texts: string[] = [];
    for (let i = 0; i < this.corpus.length; i++) {
      texts.push(...this.corpus[i].prompts, this.corpus[i].answer);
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

  trainQaModel(epochs = 50): NetworkStats {
    if (!this.tokenizerReady) {
      this.learnTokenizer(88);
    }

    const numClasses = this.corpus.length;
    this.engine.buildModel([64, 96, 48, numClasses], ActivationKind.SiLU, TaskKind.Classification, 202);

    const samplesX: Float32Array[] = [];
    const labelsY: number[] = [];

    for (let c = 0; c < numClasses; c++) {
      const entry = this.corpus[c];
      for (let p = 0; p < entry.prompts.length; p++) {
        const prompt = entry.prompts[p];
        samplesX.push(this.encodeText64(prompt));
        labelsY.push(c);

        // Aumentación por palabras clave significativas para robustez en paráfrasis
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
    const inArr = new Float32Array(total * 64);
    const lblArr = new Int32Array(total);
    for (let i = 0; i < total; i++) {
      inArr.set(samplesX[i], i * 64);
      lblArr[i] = labelsY[i];
    }

    this.engine.loadClassificationBatch(inArr, lblArr, total);
    const stats = this.engine.trainMiniBatch(epochs, Math.min(16, total), 0.018, 1e-4);
    this.modelReady = true;
    this.lastLoss = stats.loss;
    this.lastAccuracy = stats.accuracy;
    return stats;
  }

  addCustomQa(question: string, answer: string, topic?: string): boolean {
    const qClean = question.trim();
    const aClean = answer.trim();
    if (!qClean || !aClean || this.corpus.length >= 32) {
      return false;
    }
    this.corpus.push({
      id: `custom_${this.corpus.length + 1}`,
      topic: topic?.trim() || `Personalizado ${this.corpus.length + 1}`,
      prompts: [qClean],
      answer: aClean,
    });
    this.tokenizerReady = false;
    this.modelReady = false;
    return true;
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
        'La red aún no ha sido entrenada: pulsa «1. Aprender BPE» y «2. Entrenar Red Q&A» para que la Micro-IA aprenda a responder.';
    } else if (top.prob < 0.28) {
      answerText = `Confianza baja (${Math.round(top.prob * 100)}%). Tema más cercano: ${entry.topic}. Prueba añadir esta pregunta como ejemplo o reentrenar.`;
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

  getStatus(): {
    tokenizerReady: boolean;
    modelReady: boolean;
    vocabSize: number;
    mergeCount: number;
    qaCount: number;
    loss: number;
    accuracy: number;
  } {
    return {
      tokenizerReady: this.tokenizerReady,
      modelReady: this.modelReady,
      vocabSize: this.tokenizer.getVocabSize(),
      mergeCount: this.tokenizer.getMerges().length,
      qaCount: this.corpus.length,
      loss: this.lastLoss,
      accuracy: this.lastAccuracy,
    };
  }
}
