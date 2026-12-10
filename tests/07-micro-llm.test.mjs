import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ActivationKind,
  createWasmEngine,
  TaskKind,
} from './helpers/wasmHarness.mjs';

const STOPWORDS = new Set([
  'el', 'la', 'los', 'las', 'un', 'una', 'de', 'del', 'en', 'y', 'o', 'a', 'al',
  'que', 'como', 'cual', 'donde', 'cuando', 'por', 'para', 'con', 'sin', 'se',
  'es', 'son', 'esta', 'te', 'tu', 'su', 'mi', 'me', 'hay', 'mas',
]);

function normalizeText(raw) {
  return raw
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/([¿?¡!.,:;()])/g, ' $1 ')
    .trim();
}

function hashFnv1a(str, seed) {
  let h = (2166136261 ^ seed) >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

class MicroBpe {
  constructor() {
    this.merges = [];
    this.vocab = new Map([['<unk>', 0]]);
  }

  fit(texts, targetMerges = 88) {
    this.merges = [];
    this.vocab = new Map([['<unk>', 0]]);
    const wordFreq = new Map();
    for (const t of texts) {
      for (const w of normalizeText(t).split(/\s+/)) {
        if (!w) continue;
        const seq = [...w, '</w>'];
        const key = seq.join(' ');
        wordFreq.set(key, (wordFreq.get(key) ?? 0) + 1);
        for (const c of seq) if (!this.vocab.has(c)) this.vocab.set(c, this.vocab.size);
      }
    }
    let entries = Array.from(wordFreq.entries()).map(([k, freq]) => ({ syms: k.split(' '), freq }));
    for (let m = 0; m < targetMerges; m++) {
      const counts = new Map();
      for (const { syms, freq } of entries) {
        for (let i = 0; i < syms.length - 1; i++) {
          const pk = `${syms[i]}\t${syms[i + 1]}`;
          counts.set(pk, (counts.get(pk) ?? 0) + freq);
        }
      }
      let best = null;
      let bestF = 1;
      for (const [pk, f] of counts) {
        if (f > bestF) {
          bestF = f;
          best = pk;
        }
      }
      if (!best) break;
      const sep = best.indexOf('\t');
      const left = best.slice(0, sep);
      const right = best.slice(sep + 1);
      const merged = left + right;
      this.merges.push({ left, right, merged, freq: bestF });
      if (!this.vocab.has(merged)) this.vocab.set(merged, this.vocab.size);
      entries = entries.map((e) => {
        const out = [];
        for (let i = 0; i < e.syms.length; i++) {
          if (i < e.syms.length - 1 && e.syms[i] === left && e.syms[i + 1] === right) {
            out.push(merged);
            i++;
          } else {
            out.push(e.syms[i]);
          }
        }
        return { syms: out, freq: e.freq };
      });
    }
    return { vocabSize: this.vocab.size, mergeCount: this.merges.length };
  }

  tokenize(text) {
    const tokens = [];
    for (const w of normalizeText(text).split(/\s+/)) {
      if (!w) continue;
      let syms = [...w, '</w>'];
      for (const r of this.merges) {
        const next = [];
        for (let i = 0; i < syms.length; i++) {
          if (i < syms.length - 1 && syms[i] === r.left && syms[i + 1] === r.right) {
            next.push(r.merged);
            i++;
          } else {
            next.push(syms[i]);
          }
        }
        syms = next;
      }
      tokens.push(...syms);
    }
    return {
      tokens,
      compressionRatio: tokens.length > 0 ? Math.max(1, text.trim().length) / tokens.length : 1,
    };
  }
}

function encode64(bpe, text) {
  const { tokens } = bpe.tokenize(text);
  const vec = new Float32Array(64);
  const D = 62;
  const addF = (key, w) => {
    for (let k = 0; k < 2; k++) {
      const h = hashFnv1a(key, 101 + k * 977);
      vec[h % D] += (((h >>> 5) & 1) === 0 ? 1 : -1) * w;
    }
  };
  for (const t of tokens) {
    const clean = t.replace('</w>', '');
    if (!clean || /^[¿?¡!.,:;()]$/.test(clean)) continue;
    const w = STOPWORDS.has(clean) ? 0.12 : clean.length >= 4 ? 1.55 : clean.length >= 2 ? 0.9 : 0.35;
    addF(`T:${t}`, w);
  }
  for (const w of normalizeText(text).split(/\s+/)) {
    if (!w || STOPWORDS.has(w) || /^[¿?¡!.,:;()]$/.test(w)) continue;
    const padded = `<${w}>`;
    for (let i = 0; i <= padded.length - 3; i++) addF(`G:${padded.slice(i, i + 3)}`, 0.75);
    if (w.length >= 4) addF(`S:${w.slice(0, 4)}`, 1.25);
  }
  let n = 0;
  for (let i = 0; i < D; i++) n += vec[i] * vec[i];
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < D; i++) vec[i] /= n;
  vec[62] = Math.min(1, tokens.length / 22);
  vec[63] = tokens.some((t) => t.includes('?')) ? 1 : 0;
  return vec;
}

const CORPUS = [
  { topic: 'Saludo', prompts: ['hola', 'buenos dias', 'buenas tardes', 'hey que tal', 'saludos'], answer: 'Hola ArenaWASM' },
  { topic: 'Identidad', prompts: ['quien eres', 'que eres', 'como te llamas', 'cual es tu nombre', 'presentate', 'tu sistema'], answer: 'ml-lite ArenaWASM' },
  { topic: 'Arena', prompts: ['que es arena.ts', 'asignador de memoria arena', 'memoria zero alloc', 'explica el asignador arena', 'como gestionas la memoria'], answer: '2 MiB Persistente y 4 MiB Scratchpad' },
  { topic: 'Scratchpad', prompts: ['como evitas fugas de memoria', 'scratchpad 0 bytes', 'sin garbage collector', 'por que 0 bytes retenidos'], answer: 'saveScratch / restoreScratch' },
  { topic: 'BPE', prompts: ['que es bpe o tokenizar', 'como tokenizas palabras', 'como aprendes a tokenizar', 'subpalabras bpe texto'], answer: 'Fusión de pares frecuentes' },
  { topic: 'SINDy', prompts: ['para que sirve sindy', 'ecuaciones diferenciales ruido', 'ensemble sindy espurios', 'descubrir ecuaciones con mucho ruido'], answer: 'Weak-Form + Ensemble-SINDy' },
  { topic: 'Slotting', prompts: ['que es slotting abc', 'como organizas el almacen zona a', 'donde guardo sku rotacion', 'zonas a b c ubicacion'], answer: 'Zona A/B/C' },
  { topic: 'Demanda', prompts: ['como predices demanda', 'punto de reorden rop', 'reposicion de inventario', 'cuanto comprar stock'], answer: 'ROP y demanda 7d' },
  { topic: 'Autoencoder', prompts: ['como detectas anomalias en bascula', 'autoencoder picking peso', 'auditoria de muelle errores'], answer: 'Autoencoder MSE' },
  { topic: 'Michi', prompts: ['como aprende a jugar michi', 'q learning tres en raya', 'remate tablero michi'], answer: 'Michi Minimax-TD' },
  { topic: 'Pista', prompts: ['como maneja en cualquier pista', 'sensores lidar auto pista', 'conduccion autonoma curvas aleatorias'], answer: '7 LiDAR Zero-Shot' },
  { topic: 'AdamW', prompts: ['que optimizador usas', 'adamw y silu activaciones', 'como funciona adamw en tu motor', 'entrenamiento mini batch'], answer: 'AdamW 4x + SiLU' },
];

test('07 · Micro-IA WASM [64→96→48→N]: aprende tokenización BPE y responde paráfrasis inéditas', async () => {
  const engine = await createWasmEngine();
  const bpe = new MicroBpe();

  const fitTexts = CORPUS.flatMap((c) => [...c.prompts, c.answer]);
  const bpeInfo = bpe.fit(fitTexts, 88);
  assert.ok(bpeInfo.mergeCount >= 55, `Pocas fusiones BPE aprendidas: ${bpeInfo.mergeCount}`);
  assert.ok(bpeInfo.vocabSize >= 80, `Vocabulario BPE pequeño: ${bpeInfo.vocabSize}`);

  const tokCheck = bpe.tokenize('¿Cómo funciona el tokenizador y la memoria sin fugas?');
  assert.ok(tokCheck.compressionRatio >= 1.9, `Compresión BPE baja: ${tokCheck.compressionRatio.toFixed(2)}`);

  const samplesX = [];
  const labelsY = [];
  CORPUS.forEach((c, ci) => {
    for (const p of c.prompts) {
      samplesX.push(encode64(bpe, p));
      labelsY.push(ci);
      const cw = normalizeText(p)
        .split(/\s+/)
        .filter((w) => w.length > 2 && !STOPWORDS.has(w) && !/^[¿?¡!.,:;()]$/.test(w));
      for (const k of cw) {
        samplesX.push(encode64(bpe, k));
        labelsY.push(ci);
      }
    }
  });

  const inArr = new Float32Array(samplesX.length * 64);
  const lblArr = new Int32Array(samplesX.length);
  samplesX.forEach((v, i) => {
    inArr.set(v, i * 64);
    lblArr[i] = labelsY[i];
  });

  engine.buildModel([64, 96, 48, CORPUS.length], ActivationKind.SiLU, TaskKind.Classification, 202);
  engine.loadClassificationBatch(inArr, lblArr, samplesX.length);
  const stats = engine.trainMiniBatch(50, 16, 0.018, 1e-4);
  assert.equal(stats.telemetry.scratchUsedBytes, 0);
  assert.ok(stats.accuracy >= 0.9, `Precisión insuficiente sobre corpus: ${stats.accuracy}`);

  // 12 paráfrasis inéditas nunca vistas durante el entrenamiento
  const unseen = [
    ['holi buen dia', 0],
    ['dime tu nombre por favor', 1],
    ['explicame los 2 mib persistente del asignador', 2],
    ['como liberas temporalmente sin fugas', 3],
    ['fusion de subpalabras en el tokenizador', 4],
    ['como podas terminos espurios en sindy con ruido', 5],
    ['clasificar ubicacion de sku en almacen', 6],
    ['cuando debo reponer stock segun rop', 7],
    ['error de reconstruccion en auditoria de bascula', 8],
    ['tres en raya con q learning', 9],
    ['auto autonomo en pistas aleatorias con lidar', 10],
    ['activacion silu y optimizador adamw mini batch', 11],
  ];

  let hits = 0;
  for (const [q, expected] of unseen) {
    const probs = engine.predictBatch(encode64(bpe, q), 1, CORPUS.length);
    let best = 0;
    for (let i = 1; i < CORPUS.length; i++) if (probs[i] > probs[best]) best = i;
    if (best === expected) hits++;
  }
  const unseenAcc = (hits / unseen.length) * 100;
  assert.ok(unseenAcc >= 90, `Precisión en paráfrasis inéditas insuficiente: ${unseenAcc.toFixed(1)}%`);

  // Enseñanza de una nueva clase #13 y reentrenamiento en caliente
  const extended = [
    ...CORPUS,
    { topic: 'Licencia', prompts: ['que licencia usa ml-lite', 'codigo abierto licencia mit'], answer: 'MIT' },
  ];
  bpe.fit(extended.flatMap((c) => [...c.prompts, c.answer]), 88);
  const exX = [];
  const exY = [];
  extended.forEach((c, ci) => {
    for (const p of c.prompts) {
      exX.push(encode64(bpe, p));
      exY.push(ci);
    }
  });
  const exIn = new Float32Array(exX.length * 64);
  const exLbl = new Int32Array(exX.length);
  exX.forEach((v, i) => {
    exIn.set(v, i * 64);
    exLbl[i] = exY[i];
  });
  engine.buildModel([64, 96, 48, extended.length], ActivationKind.SiLU, TaskKind.Classification, 202);
  engine.loadClassificationBatch(exIn, exLbl, exX.length);
  const st2 = engine.trainMiniBatch(50, 16, 0.018, 1e-4);
  assert.equal(st2.telemetry.scratchUsedBytes, 0);
  const customProbs = engine.predictBatch(encode64(bpe, 'cual es la licencia de ml-lite'), 1, extended.length);
  let customBest = 0;
  for (let i = 1; i < extended.length; i++) if (customProbs[i] > customProbs[customBest]) customBest = i;
  assert.equal(customBest, extended.length - 1);
  assert.equal(engine.getTelemetry().scratchUsedBytes, 0);
});

test('07 · Micro-IA WASM: exportar e importar pesos y sesgos restaura inferencia exacta con 0 B scratch', async () => {
  const engine = await createWasmEngine();
  const bpe = new MicroBpe();
  bpe.fit(CORPUS.flatMap((c) => [...c.prompts, c.answer]), 88);

  const xs = [];
  const ys = [];
  CORPUS.forEach((c, ci) => {
    for (const p of c.prompts) {
      xs.push(encode64(bpe, p));
      ys.push(ci);
    }
  });

  const inArr = new Float32Array(xs.length * 64);
  const lblArr = new Int32Array(xs.length);
  xs.forEach((v, i) => {
    inArr.set(v, i * 64);
    lblArr[i] = ys[i];
  });

  engine.buildModel([64, 96, 48, CORPUS.length], ActivationKind.SiLU, TaskKind.Classification, 202);
  engine.loadClassificationBatch(inArr, lblArr, xs.length);
  const trained = engine.trainMiniBatch(42, 16, 0.018, 1e-4);
  assert.equal(trained.telemetry.scratchUsedBytes, 0);

  const probe = encode64(bpe, 'como evitas fugas de memoria sin garbage collector');
  const expectedProbs = new Float32Array(engine.predictBatch(probe, 1, CORPUS.length));

  // Exportar snapshot directamente desde punteros WASM
  const { exports } = engine;
  const numLayers = exports.getLayerCount();
  assert.equal(numLayers, 3);
  const topology = [exports.getLayerInDim(0)];
  const layers = [];
  const f32Before = engine.f32();
  for (let l = 0; l < numLayers; l++) {
    const inD = exports.getLayerInDim(l);
    const outD = exports.getLayerOutDim(l);
    topology.push(outD);
    const wPtr = exports.getLayerWPtr(l) >>> 2;
    const bPtr = exports.getLayerBPtr(l) >>> 2;
    layers.push({
      weights: Array.from(f32Before.subarray(wPtr, wPtr + inD * outD)),
      biases: Array.from(f32Before.subarray(bPtr, bPtr + outD)),
    });
  }
  const savedStep = exports.getStepCount();
  const savedLoss = exports.getLastLoss();
  const savedAcc = exports.getLastAccuracy();

  // Sobrescribir la instancia con otra red completamente distinta para demostrar restauración real
  engine.buildModel([2, 8, 2], ActivationKind.Tanh, TaskKind.Classification, 999);
  assert.equal(exports.getLayerCount(), 2);

  // Restaurar topología, pesos, sesgos y estadísticas en WASM
  engine.buildModel(topology, ActivationKind.SiLU, exports.getTaskKind(), 42);
  const f32After = engine.f32();
  for (let l = 0; l < layers.length; l++) {
    f32After.set(layers[l].weights, exports.getLayerWPtr(l) >>> 2);
    f32After.set(layers[l].biases, exports.getLayerBPtr(l) >>> 2);
  }
  exports.restoreTrainingStats(savedStep, savedLoss, savedAcc);

  assert.equal(exports.getStepCount(), savedStep);
  assert.ok(Math.abs(exports.getLastLoss() - savedLoss) < 1e-6);
  const restoredProbs = engine.predictBatch(probe, 1, CORPUS.length);
  for (let i = 0; i < CORPUS.length; i++) {
    assert.ok(
      Math.abs(restoredProbs[i] - expectedProbs[i]) < 1e-6,
      `Desviación en clase ${i} tras importar modelo: ${restoredProbs[i]} vs ${expectedProbs[i]}`
    );
  }
  assert.equal(engine.getTelemetry().scratchUsedBytes, 0);
});

