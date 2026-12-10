// ============================================================================
// nn.ts — Motor MLP Zero-Alloc Optimizado (Mini-Batch, AdamW, Detección Anomalías)
// ============================================================================

import {
  allocPersistentF32,
  allocPersistentI32,
  allocScratchF32,
  allocScratchI32,
  resetAllArenas,
  restoreScratch,
  saveScratch,
} from "./arena";
import { initLayerParams, nextU32, seedRng } from "./rng";
import {
  ACT_LINEAR,
  ACT_RELU,
  ACT_SILU,
  adamUpdate,
  addBiasInPlace,
  applyActivationBackward,
  applyActivationForward,
  computeRowMseErrors,
  crossEntropyLossAndGrad,
  matmul,
  matmulTransposedA,
  matmulTransposedB,
  mseLossAndGrad,
  softmaxRows,
  sumRowsInto,
} from "./tensor";

export const TASK_CLASSIFICATION: i32 = 0;
export const TASK_REGRESSION: i32 = 1;
export const TASK_AUTOENCODER: i32 = 2;

const MAX_LAYERS: i32 = 8;
const MAX_BATCH: i32 = 1024;
const MAX_IO_DIM: i32 = 64;
const MAX_GRID_CELLS: i32 = 4096; // hasta 64x64

// Tablas estáticas en segmento .data (0 bytes en el heap / sin StaticArray)
const LAYER_IN_DIM_PTR: usize = memory.data(32);
const LAYER_OUT_DIM_PTR: usize = memory.data(32);
const LAYER_ACT_KIND_PTR: usize = memory.data(32);

const LAYER_W_PTR: usize = memory.data(32);
const LAYER_B_PTR: usize = memory.data(32);
const LAYER_DW_PTR: usize = memory.data(32);
const LAYER_DB_PTR: usize = memory.data(32);
const LAYER_MW_PTR: usize = memory.data(32);
const LAYER_VW_PTR: usize = memory.data(32);
const LAYER_MB_PTR: usize = memory.data(32);
const LAYER_VB_PTR: usize = memory.data(32);

const TMP_SIZES_PTR: usize = memory.data(36);
const ACT_PTRS_TABLE: usize = memory.data(36);
const Z_PTRS_TABLE: usize = memory.data(36);

@inline
function getI32(base: usize, idx: i32): i32 {
  return load<i32>(base + (<usize>idx << 2));
}

@inline
function setI32(base: usize, idx: i32, val: i32): void {
  store<i32>(base + (<usize>idx << 2), val);
}

@inline
function getPtr(base: usize, idx: i32): usize {
  return load<usize>(base + (<usize>idx << 2));
}

@inline
function setPtr(base: usize, idx: i32, val: usize): void {
  store<usize>(base + (<usize>idx << 2), val);
}

// Punteros de staging compartidos con JavaScript (zero-copy TypedArray views)
let ioInputPtr: usize = 0;
let ioTargetF32Ptr: usize = 0;
let ioTargetI32Ptr: usize = 0;
let ioOutputPtr: usize = 0;
let ioGridOutputPtr: usize = 0;
let ioLayerSizesPtr: usize = 0;
let ioSampleErrorsPtr: usize = 0;

let numLayers: i32 = 0;
let currentTask: i32 = TASK_CLASSIFICATION;
let currentBatchSize: i32 = 0;
let stepCount: i32 = 0;
let totalParamsCount: i32 = 0;
let lastLoss: f32 = 0.0;
let lastAccuracy: f32 = 0.0;

/**
 * Reserva buffers de intercambio I/O en la Arena Persistente tras resetear.
 */
function ensureIOBuffers(): void {
  ioLayerSizesPtr = allocPersistentI32(MAX_LAYERS + 1);
  ioInputPtr = allocPersistentF32(MAX_BATCH * MAX_IO_DIM);
  ioTargetF32Ptr = allocPersistentF32(MAX_BATCH * MAX_IO_DIM);
  ioTargetI32Ptr = allocPersistentI32(MAX_BATCH);
  ioOutputPtr = allocPersistentF32(MAX_BATCH * MAX_IO_DIM);
  ioGridOutputPtr = allocPersistentF32(MAX_GRID_CELLS);
  ioSampleErrorsPtr = allocPersistentF32(MAX_BATCH);
}

/**
 * Construye la topología de la red en la Arena Persistente.
 */
export function buildNetwork(
  layerCountWithInput: i32,
  hiddenActKind: i32,
  taskKind: i32,
  seed: u32
): i32 {
  if (layerCountWithInput < 2 || layerCountWithInput > MAX_LAYERS + 1) {
    return -1;
  }

  for (let i: i32 = 0; i < layerCountWithInput; i++) {
    setI32(TMP_SIZES_PTR, i, load<i32>(ioLayerSizesPtr + (<usize>i << 2)));
  }

  resetAllArenas();
  ensureIOBuffers();
  seedRng(seed);

  numLayers = layerCountWithInput - 1;
  currentTask = taskKind;
  stepCount = 0;
  totalParamsCount = 0;
  lastLoss = 0.0;
  lastAccuracy = 0.0;
  currentBatchSize = 0;

  for (let l: i32 = 0; l < numLayers; l++) {
    const inD = getI32(TMP_SIZES_PTR, l);
    const outD = getI32(TMP_SIZES_PTR, l + 1);
    setI32(LAYER_IN_DIM_PTR, l, inD);
    setI32(LAYER_OUT_DIM_PTR, l, outD);

    const isLast = l == numLayers - 1;
    const act = isLast ? ACT_LINEAR : hiddenActKind;
    setI32(LAYER_ACT_KIND_PTR, l, act);

    const wCount = inD * outD;
    const wPtr = allocPersistentF32(wCount);
    const bPtr = allocPersistentF32(outD);

    initLayerParams(wPtr, bPtr, inD, outD, act, l == 0, isLast);

    setPtr(LAYER_W_PTR, l, wPtr);
    setPtr(LAYER_B_PTR, l, bPtr);
    setPtr(LAYER_DW_PTR, l, allocPersistentF32(wCount));
    setPtr(LAYER_DB_PTR, l, allocPersistentF32(outD));
    setPtr(LAYER_MW_PTR, l, allocPersistentF32(wCount));
    setPtr(LAYER_VW_PTR, l, allocPersistentF32(wCount));
    setPtr(LAYER_MB_PTR, l, allocPersistentF32(outD));
    setPtr(LAYER_VB_PTR, l, allocPersistentF32(outD));

    totalParamsCount += wCount + outD;
  }

  return totalParamsCount;
}

export function bootstrapBuffers(): void {
  if (ioLayerSizesPtr == 0) {
    resetAllArenas();
    ensureIOBuffers();
  }
}

export function setBatchSize(batchSize: i32): void {
  currentBatchSize = batchSize > MAX_BATCH ? MAX_BATCH : batchSize;
}

/**
 * Núcleo interno de entrenamiento sobre buffers específicos (permite full-batch o mini-batch Zero-Alloc).
 */
function trainBatchCore(
  inPtr: usize,
  tgtF32Ptr: usize,
  tgtI32Ptr: usize,
  bs: i32,
  learningRate: f32,
  weightDecay: f32,
  writeOutput: bool
): f32 {
  const mark = saveScratch();

  setPtr(ACT_PTRS_TABLE, 0, inPtr);

  // 1. Forward pass
  for (let l: i32 = 0; l < numLayers; l++) {
    const inD = getI32(LAYER_IN_DIM_PTR, l);
    const outD = getI32(LAYER_OUT_DIM_PTR, l);
    const len = bs * outD;

    const act = getI32(LAYER_ACT_KIND_PTR, l);
    const zPtr = allocScratchF32(len);
    matmul(getPtr(ACT_PTRS_TABLE, l), getPtr(LAYER_W_PTR, l), zPtr, bs, inD, outD);
    addBiasInPlace(zPtr, getPtr(LAYER_B_PTR, l), bs, outD);

    let aPtr: usize = zPtr;
    if (act != ACT_LINEAR) {
      aPtr = allocScratchF32(len);
      applyActivationForward(zPtr, aPtr, len, act);
    }
    setPtr(Z_PTRS_TABLE, l + 1, zPtr);
    setPtr(ACT_PTRS_TABLE, l + 1, aPtr);
  }

  const outDim = getI32(LAYER_OUT_DIM_PTR, numLayers - 1);
  const lastOutPtr = getPtr(ACT_PTRS_TABLE, numLayers);
  const gradStartPtr = allocScratchF32(bs * outDim);

  // 2. Loss & Accuracy
  let loss: f32 = 0.0;
  if (currentTask == TASK_CLASSIFICATION) {
    const probsPtr = allocScratchF32(bs * outDim);
    softmaxRows(lastOutPtr, probsPtr, bs, outDim);
    loss = crossEntropyLossAndGrad(probsPtr, tgtI32Ptr, gradStartPtr, bs, outDim);

    let correct: i32 = 0;
    for (let i: i32 = 0; i < bs; i++) {
      const rowOffset = <usize>(i * outDim) << 2;
      let bestCls: i32 = 0;
      let bestProb: f32 = load<f32>(probsPtr + rowOffset);
      for (let c: i32 = 1; c < outDim; c++) {
        const p = load<f32>(probsPtr + rowOffset + (<usize>c << 2));
        if (p > bestProb) {
          bestProb = p;
          bestCls = c;
        }
      }
      if (bestCls == load<i32>(tgtI32Ptr + (<usize>i << 2))) {
        correct += 1;
      }
    }
    lastAccuracy = <f32>correct / <f32>bs;
    if (writeOutput) {
      memory.copy(ioOutputPtr, probsPtr, (<usize>(bs * outDim)) << 2);
    }
  } else {
    loss = mseLossAndGrad(lastOutPtr, tgtF32Ptr, gradStartPtr, bs * outDim);
    lastAccuracy = 1.0 / (1.0 + loss);
    if (writeOutput) {
      memory.copy(ioOutputPtr, lastOutPtr, (<usize>(bs * outDim)) << 2);
    }
  }

  // 3. Backpropagation
  let currentGradPtr = gradStartPtr;
  for (let l: i32 = numLayers - 1; l >= 0; l--) {
    const inD = getI32(LAYER_IN_DIM_PTR, l);
    const outD = getI32(LAYER_OUT_DIM_PTR, l);
    const act = getI32(LAYER_ACT_KIND_PTR, l);
    let gradZPtr: usize = currentGradPtr;

    if (act != ACT_LINEAR) {
      gradZPtr = allocScratchF32(bs * outD);
      applyActivationBackward(
        currentGradPtr,
        getPtr(Z_PTRS_TABLE, l + 1),
        getPtr(ACT_PTRS_TABLE, l + 1),
        gradZPtr,
        bs * outD,
        act
      );
    }

    matmulTransposedA(
      getPtr(ACT_PTRS_TABLE, l),
      gradZPtr,
      getPtr(LAYER_DW_PTR, l),
      bs,
      inD,
      outD
    );
    sumRowsInto(gradZPtr, getPtr(LAYER_DB_PTR, l), bs, outD);

    if (l > 0) {
      const gradPrevPtr = allocScratchF32(bs * inD);
      matmulTransposedB(gradZPtr, getPtr(LAYER_W_PTR, l), gradPrevPtr, bs, outD, inD);
      currentGradPtr = gradPrevPtr;
    }
  }

  // 4. Actualización AdamW
  stepCount += 1;
  const beta1: f32 = 0.9;
  const beta2: f32 = 0.999;
  const eps: f32 = 1e-7;
  const tF: f32 = <f32>stepCount;
  const biasCorr1: f32 = 1.0 / (1.0 - Mathf.pow(beta1, tF));
  const biasCorr2: f32 = 1.0 / (1.0 - Mathf.pow(beta2, tF));

  for (let l: i32 = 0; l < numLayers; l++) {
    const wCount = getI32(LAYER_IN_DIM_PTR, l) * getI32(LAYER_OUT_DIM_PTR, l);
    const bCount = getI32(LAYER_OUT_DIM_PTR, l);

    adamUpdate(
      getPtr(LAYER_W_PTR, l),
      getPtr(LAYER_DW_PTR, l),
      getPtr(LAYER_MW_PTR, l),
      getPtr(LAYER_VW_PTR, l),
      wCount,
      learningRate,
      beta1,
      beta2,
      eps,
      biasCorr1,
      biasCorr2,
      weightDecay
    );

    adamUpdate(
      getPtr(LAYER_B_PTR, l),
      getPtr(LAYER_DB_PTR, l),
      getPtr(LAYER_MB_PTR, l),
      getPtr(LAYER_VB_PTR, l),
      bCount,
      learningRate,
      beta1,
      beta2,
      eps,
      biasCorr1,
      biasCorr2,
      0.0
    );
  }

  restoreScratch(mark);
  lastLoss = loss;
  return loss;
}

/**
 * Ejecuta un paso completo sobre el lote completo actual.
 */
export function trainStep(learningRate: f32): f32 {
  if (numLayers <= 0 || currentBatchSize <= 0) return 0.0;
  return trainBatchCore(
    ioInputPtr,
    ioTargetF32Ptr,
    ioTargetI32Ptr,
    currentBatchSize,
    learningRate,
    0.0,
    true
  );
}

/**
 * Ejecuta `iterations` pasos consecutivos full-batch en WASM.
 */
export function runTrainEpochs(iterations: i32, learningRate: f32): f32 {
  let loss: f32 = lastLoss;
  for (let i: i32 = 0; i < iterations; i++) {
    loss = trainStep(learningRate);
  }
  return loss;
}

/**
 * Entrenamiento Mini-Batch con barajado Fisher-Yates Zero-Alloc en Scratchpad.
 * Ideal para datasets reales de logística y almacén.
 */
export function trainMiniBatchEpochs(
  epochs: i32,
  miniBatchSize: i32,
  learningRate: f32,
  weightDecay: f32
): f32 {
  if (numLayers <= 0 || currentBatchSize <= 0) return 0.0;
  const n = currentBatchSize;
  const mb = miniBatchSize > n ? n : miniBatchSize < 1 ? 1 : miniBatchSize;
  const inDim = getI32(LAYER_IN_DIM_PTR, 0);
  const outDim = getI32(LAYER_OUT_DIM_PTR, numLayers - 1);

  const outerMark = saveScratch();
  const indicesPtr = allocScratchI32(n);
  const mbInPtr = allocScratchF32(mb * inDim);
  const mbTgtF32Ptr = allocScratchF32(mb * outDim);
  const mbTgtI32Ptr = allocScratchI32(mb);

  for (let i: i32 = 0; i < n; i++) {
    store<i32>(indicesPtr + (<usize>i << 2), i);
  }

  let epochLoss: f32 = lastLoss;
  const inRowBytes: usize = (<usize>inDim) << 2;
  const outRowBytes: usize = (<usize>outDim) << 2;

  for (let e: i32 = 0; e < epochs; e++) {
    // Barajado Fisher-Yates determinista
    for (let i: i32 = n - 1; i > 0; i--) {
      const j = <i32>(nextU32() % <u32>(i + 1));
      const aAddr = indicesPtr + (<usize>i << 2);
      const bAddr = indicesPtr + (<usize>j << 2);
      const tmp = load<i32>(aAddr);
      store<i32>(aAddr, load<i32>(bAddr));
      store<i32>(bAddr, tmp);
    }

    let lossAcc: f32 = 0.0;
    let batches: i32 = 0;

    for (let start: i32 = 0; start < n; start += mb) {
      const count = start + mb <= n ? mb : n - start;
      for (let k: i32 = 0; k < count; k++) {
        const srcIdx = load<i32>(indicesPtr + (<usize>(start + k) << 2));
        memory.copy(
          mbInPtr + (<usize>k) * inRowBytes,
          ioInputPtr + (<usize>srcIdx) * inRowBytes,
          inRowBytes
        );

        if (currentTask == TASK_CLASSIFICATION) {
          store<i32>(
            mbTgtI32Ptr + (<usize>k << 2),
            load<i32>(ioTargetI32Ptr + (<usize>srcIdx << 2))
          );
        } else {
          memory.copy(
            mbTgtF32Ptr + (<usize>k) * outRowBytes,
            ioTargetF32Ptr + (<usize>srcIdx) * outRowBytes,
            outRowBytes
          );
        }
      }

      lossAcc += trainBatchCore(
        mbInPtr,
        mbTgtF32Ptr,
        mbTgtI32Ptr,
        count,
        learningRate,
        weightDecay,
        false
      );
      batches += 1;
    }

    epochLoss = batches > 0 ? lossAcc / <f32>batches : 0.0;
  }

  // Evaluar precisión real sobre todo el dataset en inferencia limpia
  predictBatch(n);
  if (currentTask == TASK_CLASSIFICATION) {
    let correct: i32 = 0;
    for (let i: i32 = 0; i < n; i++) {
      const rowOffset = <usize>(i * outDim) << 2;
      let bestCls: i32 = 0;
      let bestProb: f32 = load<f32>(ioOutputPtr + rowOffset);
      for (let c: i32 = 1; c < outDim; c++) {
        const p = load<f32>(ioOutputPtr + rowOffset + (<usize>c << 2));
        if (p > bestProb) {
          bestProb = p;
          bestCls = c;
        }
      }
      if (bestCls == load<i32>(ioTargetI32Ptr + (<usize>i << 2))) {
        correct += 1;
      }
    }
    lastAccuracy = <f32>correct / <f32>n;
  } else {
    lastAccuracy = 1.0 / (1.0 + epochLoss);
  }

  lastLoss = epochLoss;
  restoreScratch(outerMark);
  return epochLoss;
}

/**
 * Inferencia pura Zero-Alloc sobre `count` muestras en `ioInputPtr`.
 */
export function predictBatch(count: i32): void {
  if (numLayers <= 0 || count <= 0) return;
  const n = count > MAX_BATCH ? MAX_BATCH : count;
  const mark = saveScratch();

  let currPtr = ioInputPtr;
  for (let l: i32 = 0; l < numLayers; l++) {
    const inD = getI32(LAYER_IN_DIM_PTR, l);
    const outD = getI32(LAYER_OUT_DIM_PTR, l);
    const act = getI32(LAYER_ACT_KIND_PTR, l);
    const len = n * outD;

    const zPtr = allocScratchF32(len);
    matmul(currPtr, getPtr(LAYER_W_PTR, l), zPtr, n, inD, outD);
    addBiasInPlace(zPtr, getPtr(LAYER_B_PTR, l), n, outD);

    if (act != ACT_LINEAR) {
      const aPtr = allocScratchF32(len);
      applyActivationForward(zPtr, aPtr, len, act);
      currPtr = aPtr;
    } else {
      currPtr = zPtr;
    }
  }

  const outDim = getI32(LAYER_OUT_DIM_PTR, numLayers - 1);
  if (currentTask == TASK_CLASSIFICATION) {
    softmaxRows(currPtr, ioOutputPtr, n, outDim);
  } else {
    memory.copy(ioOutputPtr, currPtr, (<usize>(n * outDim)) << 2);
  }

  restoreScratch(mark);
}

/**
 * Evalúa reconstrucción Autoencoder sobre `count` filas en `ioInputPtr` y escribe
 * el error MSE por muestra en `ioSampleErrorsPtr` (para detección de anomalías).
 */
export function evaluateReconstructionErrors(count: i32): void {
  if (numLayers <= 0 || count <= 0) return;
  const n = count > MAX_BATCH ? MAX_BATCH : count;
  predictBatch(n);
  const outDim = getI32(LAYER_OUT_DIM_PTR, numLayers - 1);
  computeRowMseErrors(ioOutputPtr, ioInputPtr, ioSampleErrorsPtr, n, outDim);
}

/**
 * Extrae activaciones intermedias hasta `layerOneBased` (ej. cuello de botella 2D).
 */
export function encodeBatchToLayer(count: i32, layerOneBased: i32): i32 {
  if (numLayers <= 0 || count <= 0) return 0;
  if (layerOneBased < 1 || layerOneBased > numLayers) return 0;

  const n = count > MAX_BATCH ? MAX_BATCH : count;
  const mark = saveScratch();

  let currPtr = ioInputPtr;
  for (let l: i32 = 0; l < layerOneBased; l++) {
    const inD = getI32(LAYER_IN_DIM_PTR, l);
    const outD = getI32(LAYER_OUT_DIM_PTR, l);
    const len = n * outD;

    const zPtr = allocScratchF32(len);
    matmul(currPtr, getPtr(LAYER_W_PTR, l), zPtr, n, inD, outD);
    addBiasInPlace(zPtr, getPtr(LAYER_B_PTR, l), n, outD);

    const aPtr = allocScratchF32(len);
    applyActivationForward(zPtr, aPtr, len, getI32(LAYER_ACT_KIND_PTR, l));
    currPtr = aPtr;
  }

  const latentDim = getI32(LAYER_OUT_DIM_PTR, layerOneBased - 1);
  memory.copy(ioOutputPtr, currPtr, (<usize>(n * latentDim)) << 2);
  restoreScratch(mark);
  return latentDim;
}

/**
 * Evalúa una grilla 2D [res x res] procesando bloques de hasta 16 filas por pasada
 * para minimizar despachos de matmul y checkpoints en el Scratchpad.
 */
export function predictGrid2D(
  xMin: f32,
  xMax: f32,
  yMin: f32,
  yMax: f32,
  resolution: i32
): void {
  if (numLayers <= 0 || getI32(LAYER_IN_DIM_PTR, 0) != 2 || resolution < 2) return;
  const res = resolution > 64 ? 64 : resolution;
  const mark = saveScratch();

  const maxChunkRows: i32 = MAX_BATCH / res;
  const rowsPerChunk: i32 = maxChunkRows > 16 ? 16 : maxChunkRows < 1 ? 1 : maxChunkRows;
  const maxChunkPts: i32 = rowsPerChunk * res;
  const chunkInPtr = allocScratchF32(maxChunkPts * 2);

  const dx: f32 = (xMax - xMin) / <f32>(res - 1);
  const dy: f32 = (yMax - yMin) / <f32>(res - 1);
  const outDim = getI32(LAYER_OUT_DIM_PTR, numLayers - 1);

  for (let rowStart: i32 = 0; rowStart < res; rowStart += rowsPerChunk) {
    const rowMark = saveScratch();
    const rowCount: i32 = rowStart + rowsPerChunk <= res ? rowsPerChunk : res - rowStart;
    const ptsCount: i32 = rowCount * res;

    for (let r: i32 = 0; r < rowCount; r++) {
      const yVal: f32 = yMin + <f32>(rowStart + r) * dy;
      const rowOff = r * res;
      for (let col: i32 = 0; col < res; col++) {
        const xVal: f32 = xMin + <f32>col * dx;
        const offset = <usize>((rowOff + col) * 2) << 2;
        store<f32>(chunkInPtr + offset, xVal);
        store<f32>(chunkInPtr + offset + 4, yVal);
      }
    }

    let currPtr = chunkInPtr;
    for (let l: i32 = 0; l < numLayers; l++) {
      const inD = getI32(LAYER_IN_DIM_PTR, l);
      const outD = getI32(LAYER_OUT_DIM_PTR, l);
      const act = getI32(LAYER_ACT_KIND_PTR, l);
      const len = ptsCount * outD;
      const zPtr = allocScratchF32(len);
      matmul(currPtr, getPtr(LAYER_W_PTR, l), zPtr, ptsCount, inD, outD);
      addBiasInPlace(zPtr, getPtr(LAYER_B_PTR, l), ptsCount, outD);
      if (act != ACT_LINEAR) {
        const aPtr = allocScratchF32(len);
        applyActivationForward(zPtr, aPtr, len, act);
        currPtr = aPtr;
      } else {
        currPtr = zPtr;
      }
    }

    const probsPtr = allocScratchF32(ptsCount * outDim);
    softmaxRows(currPtr, probsPtr, ptsCount, outDim);

    const outOffsetBase = <usize>(rowStart * res) << 2;
    for (let idx: i32 = 0; idx < ptsCount; idx++) {
      const p1 = load<f32>(probsPtr + (<usize>(idx * outDim + 1) << 2));
      store<f32>(ioGridOutputPtr + outOffsetBase + (<usize>idx << 2), p1);
    }

    restoreScratch(rowMark);
  }

  restoreScratch(mark);
}

// --- Getters de punteros Zero-Copy y estado ---

export function getLayerSizesBufferPtr(): usize {
  bootstrapBuffers();
  return ioLayerSizesPtr;
}

export function getInputBufferPtr(): usize {
  bootstrapBuffers();
  return ioInputPtr;
}

export function getTargetF32BufferPtr(): usize {
  bootstrapBuffers();
  return ioTargetF32Ptr;
}

export function getTargetI32BufferPtr(): usize {
  bootstrapBuffers();
  return ioTargetI32Ptr;
}

export function getOutputBufferPtr(): usize {
  bootstrapBuffers();
  return ioOutputPtr;
}

export function getGridOutputBufferPtr(): usize {
  bootstrapBuffers();
  return ioGridOutputPtr;
}

export function getSampleErrorsBufferPtr(): usize {
  bootstrapBuffers();
  return ioSampleErrorsPtr;
}

export function getStepCount(): i32 {
  return stepCount;
}

export function getTotalParams(): i32 {
  return totalParamsCount;
}

export function getLastLoss(): f32 {
  return lastLoss;
}

export function getLastAccuracy(): f32 {
  return lastAccuracy;
}

export function getLayerCount(): i32 {
  return numLayers;
}

export function getTaskKind(): i32 {
  return currentTask;
}

export function getLayerInDim(layerIdx: i32): i32 {
  if (layerIdx < 0 || layerIdx >= numLayers) return 0;
  return getI32(LAYER_IN_DIM_PTR, layerIdx);
}

export function getLayerOutDim(layerIdx: i32): i32 {
  if (layerIdx < 0 || layerIdx >= numLayers) return 0;
  return getI32(LAYER_OUT_DIM_PTR, layerIdx);
}

export function getLayerActKind(layerIdx: i32): i32 {
  if (layerIdx < 0 || layerIdx >= numLayers) return 0;
  return getI32(LAYER_ACT_KIND_PTR, layerIdx);
}

export function getLayerWPtr(layerIdx: i32): usize {
  if (layerIdx < 0 || layerIdx >= numLayers) return 0;
  return getPtr(LAYER_W_PTR, layerIdx);
}

export function getLayerBPtr(layerIdx: i32): usize {
  if (layerIdx < 0 || layerIdx >= numLayers) return 0;
  return getPtr(LAYER_B_PTR, layerIdx);
}

export function restoreTrainingStats(step: i32, loss: f32, accuracy: f32): void {
  stepCount = step >= 0 ? step : 0;
  lastLoss = loss;
  lastAccuracy = accuracy;
}

