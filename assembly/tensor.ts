// ============================================================================
// tensor.ts — Kernels numéricos f32 optimizados (4x unrolling, AdamW, SiLU, MSE)
// ============================================================================

export const ACT_LINEAR: i32 = 0;
export const ACT_RELU: i32 = 1;
export const ACT_TANH: i32 = 2;
export const ACT_SIGMOID: i32 = 3;
export const ACT_SILU: i32 = 4;

@inline
function clampExpArg(x: f32): f32 {
  return x > <f32>30.0 ? <f32>30.0 : x < <f32>-30.0 ? <f32>-30.0 : x;
}

/**
 * Multiplicación de matrices C = A * B  [m x k] * [k x n] -> [m x n]
 * Incluye ruta rápida 4x para producto vector-matriz/dot (n == 1)
 * y orden i-k-j con desenrollado 4x para matrices generales.
 */
export function matmul(
  aPtr: usize,
  bPtr: usize,
  outPtr: usize,
  m: i32,
  k: i32,
  n: i32
): void {
  if (n == 1) {
    const limitK = k - 3;
    for (let i: i32 = 0; i < m; i++) {
      const aRowBase = aPtr + (<usize>(i * k) << 2);
      let acc0: f32 = 0.0;
      let acc1: f32 = 0.0;
      let acc2: f32 = 0.0;
      let acc3: f32 = 0.0;
      let p: i32 = 0;
      while (p < limitK) {
        const off = <usize>p << 2;
        const a0 = aRowBase + off;
        const b0 = bPtr + off;
        acc0 += load<f32>(a0) * load<f32>(b0);
        acc1 += load<f32>(a0 + 4) * load<f32>(b0 + 4);
        acc2 += load<f32>(a0 + 8) * load<f32>(b0 + 8);
        acc3 += load<f32>(a0 + 12) * load<f32>(b0 + 12);
        p += 4;
      }
      let acc: f32 = (acc0 + acc1) + (acc2 + acc3);
      while (p < k) {
        const off = <usize>p << 2;
        acc += load<f32>(aRowBase + off) * load<f32>(bPtr + off);
        p += 1;
      }
      store<f32>(outPtr + (<usize>i << 2), acc);
    }
    return;
  }

  memory.fill(outPtr, 0, (<usize>(m * n)) << 2);

  for (let i: i32 = 0; i < m; i++) {
    const aRowBase = aPtr + (<usize>(i * k) << 2);
    const cRowBase = outPtr + (<usize>(i * n) << 2);
    for (let p: i32 = 0; p < k; p++) {
      const aVal = load<f32>(aRowBase + (<usize>p << 2));
      if (aVal == 0.0) continue;

      const bRowBase = bPtr + (<usize>(p * n) << 2);
      let j: i32 = 0;
      const limit = n - 3;

      while (j < limit) {
        const off0 = <usize>j << 2;
        const c0 = cRowBase + off0;
        const b0 = bRowBase + off0;

        store<f32>(c0, load<f32>(c0) + aVal * load<f32>(b0));
        store<f32>(c0 + 4, load<f32>(c0 + 4) + aVal * load<f32>(b0 + 4));
        store<f32>(c0 + 8, load<f32>(c0 + 8) + aVal * load<f32>(b0 + 8));
        store<f32>(c0 + 12, load<f32>(c0 + 12) + aVal * load<f32>(b0 + 12));
        j += 4;
      }

      while (j < n) {
        const off = <usize>j << 2;
        const cAddr = cRowBase + off;
        store<f32>(cAddr, load<f32>(cAddr) + aVal * load<f32>(bRowBase + off));
        j += 1;
      }
    }
  }
}

/**
 * Multiplicación C = A * B^T  [m x k] * [n x k]^T -> [m x n]
 * Desenrollado 4x de acumuladores independientes para romper dependencias de latencia.
 */
export function matmulTransposedB(
  aPtr: usize,
  bPtr: usize,
  outPtr: usize,
  m: i32,
  k: i32,
  n: i32
): void {
  const limit = k - 3;

  for (let i: i32 = 0; i < m; i++) {
    const aRowBase = aPtr + (<usize>(i * k) << 2);
    const cRowBase = outPtr + (<usize>(i * n) << 2);
    for (let j: i32 = 0; j < n; j++) {
      const bRowBase = bPtr + (<usize>(j * k) << 2);
      let acc0: f32 = 0.0;
      let acc1: f32 = 0.0;
      let acc2: f32 = 0.0;
      let acc3: f32 = 0.0;

      let p: i32 = 0;
      while (p < limit) {
        const off = <usize>p << 2;
        const a0 = aRowBase + off;
        const b0 = bRowBase + off;
        acc0 += load<f32>(a0) * load<f32>(b0);
        acc1 += load<f32>(a0 + 4) * load<f32>(b0 + 4);
        acc2 += load<f32>(a0 + 8) * load<f32>(b0 + 8);
        acc3 += load<f32>(a0 + 12) * load<f32>(b0 + 12);
        p += 4;
      }

      let acc: f32 = (acc0 + acc1) + (acc2 + acc3);
      while (p < k) {
        const off = <usize>p << 2;
        acc += load<f32>(aRowBase + off) * load<f32>(bRowBase + off);
        p += 1;
      }

      store<f32>(cRowBase + (<usize>j << 2), acc);
    }
  }
}

/**
 * Multiplicación C = A^T * B  [k x m]^T * [k x n] -> [m x n] con desenrollado 4x.
 */
export function matmulTransposedA(
  aPtr: usize,
  bPtr: usize,
  outPtr: usize,
  k: i32,
  m: i32,
  n: i32
): void {
  memory.fill(outPtr, 0, (<usize>(m * n)) << 2);
  const limit = n - 3;

  for (let p: i32 = 0; p < k; p++) {
    const aRowBase = aPtr + (<usize>(p * m) << 2);
    const bRowBase = bPtr + (<usize>(p * n) << 2);
    for (let i: i32 = 0; i < m; i++) {
      const aVal = load<f32>(aRowBase + (<usize>i << 2));
      if (aVal == 0.0) continue;
      const cRowBase = outPtr + (<usize>(i * n) << 2);

      let j: i32 = 0;
      while (j < limit) {
        const off = <usize>j << 2;
        const c0 = cRowBase + off;
        const b0 = bRowBase + off;
        store<f32>(c0, load<f32>(c0) + aVal * load<f32>(b0));
        store<f32>(c0 + 4, load<f32>(c0 + 4) + aVal * load<f32>(b0 + 4));
        store<f32>(c0 + 8, load<f32>(c0 + 8) + aVal * load<f32>(b0 + 8));
        store<f32>(c0 + 12, load<f32>(c0 + 12) + aVal * load<f32>(b0 + 12));
        j += 4;
      }

      while (j < n) {
        const off = <usize>j << 2;
        const cAddr = cRowBase + off;
        store<f32>(cAddr, load<f32>(cAddr) + aVal * load<f32>(bRowBase + off));
        j += 1;
      }
    }
  }
}

/**
 * Suma vector sesgo [1 x cols] a cada fila de [rows x cols] in-place (desenrollado 4x).
 */
export function addBiasInPlace(
  dataPtr: usize,
  biasPtr: usize,
  rows: i32,
  cols: i32
): void {
  if (cols == 1) {
    const b0 = load<f32>(biasPtr);
    for (let i: i32 = 0; i < rows; i++) {
      const addr = dataPtr + (<usize>i << 2);
      store<f32>(addr, load<f32>(addr) + b0);
    }
    return;
  }

  const limit = cols - 3;
  for (let i: i32 = 0; i < rows; i++) {
    const rowBase = dataPtr + (<usize>(i * cols) << 2);
    let j: i32 = 0;
    while (j < limit) {
      const off = <usize>j << 2;
      const d0 = rowBase + off;
      const b0 = biasPtr + off;
      store<f32>(d0, load<f32>(d0) + load<f32>(b0));
      store<f32>(d0 + 4, load<f32>(d0 + 4) + load<f32>(b0 + 4));
      store<f32>(d0 + 8, load<f32>(d0 + 8) + load<f32>(b0 + 8));
      store<f32>(d0 + 12, load<f32>(d0 + 12) + load<f32>(b0 + 12));
      j += 4;
    }
    while (j < cols) {
      const off = <usize>j << 2;
      const addr = rowBase + off;
      store<f32>(addr, load<f32>(addr) + load<f32>(biasPtr + off));
      j += 1;
    }
  }
}

/**
 * Reduce filas sumando gradientes en dBias [1 x cols] (desenrollado 4x).
 */
export function sumRowsInto(
  gradPtr: usize,
  biasGradPtr: usize,
  rows: i32,
  cols: i32
): void {
  if (cols == 1) {
    let acc: f32 = 0.0;
    for (let i: i32 = 0; i < rows; i++) {
      acc += load<f32>(gradPtr + (<usize>i << 2));
    }
    store<f32>(biasGradPtr, acc);
    return;
  }

  memory.fill(biasGradPtr, 0, (<usize>cols) << 2);
  const limit = cols - 3;
  for (let i: i32 = 0; i < rows; i++) {
    const rowBase = gradPtr + (<usize>(i * cols) << 2);
    let j: i32 = 0;
    while (j < limit) {
      const off = <usize>j << 2;
      const b0 = biasGradPtr + off;
      const g0 = rowBase + off;
      store<f32>(b0, load<f32>(b0) + load<f32>(g0));
      store<f32>(b0 + 4, load<f32>(b0 + 4) + load<f32>(g0 + 4));
      store<f32>(b0 + 8, load<f32>(b0 + 8) + load<f32>(g0 + 8));
      store<f32>(b0 + 12, load<f32>(b0 + 12) + load<f32>(g0 + 12));
      j += 4;
    }
    while (j < cols) {
      const off = <usize>j << 2;
      const bAddr = biasGradPtr + off;
      store<f32>(bAddr, load<f32>(bAddr) + load<f32>(rowBase + off));
      j += 1;
    }
  }
}

/**
 * Activaciones forward: inPtr -> outPtr (despacho por bloque fuera del bucle interno).
 */
export function applyActivationForward(
  inPtr: usize,
  outPtr: usize,
  len: i32,
  actKind: i32
): void {
  if (actKind == ACT_LINEAR) {
    if (inPtr != outPtr) {
      memory.copy(outPtr, inPtr, (<usize>len) << 2);
    }
    return;
  }

  if (actKind == ACT_RELU) {
    let i: i32 = 0;
    const limit = len - 3;
    while (i < limit) {
      const off = <usize>i << 2;
      const x0 = load<f32>(inPtr + off);
      const x1 = load<f32>(inPtr + off + 4);
      const x2 = load<f32>(inPtr + off + 8);
      const x3 = load<f32>(inPtr + off + 12);
      store<f32>(outPtr + off, x0 > 0.0 ? x0 : <f32>0.01 * x0);
      store<f32>(outPtr + off + 4, x1 > 0.0 ? x1 : <f32>0.01 * x1);
      store<f32>(outPtr + off + 8, x2 > 0.0 ? x2 : <f32>0.01 * x2);
      store<f32>(outPtr + off + 12, x3 > 0.0 ? x3 : <f32>0.01 * x3);
      i += 4;
    }
    while (i < len) {
      const off = <usize>i << 2;
      const x = load<f32>(inPtr + off);
      store<f32>(outPtr + off, x > 0.0 ? x : <f32>0.01 * x);
      i += 1;
    }
    return;
  }

  if (actKind == ACT_TANH) {
    for (let i: i32 = 0; i < len; i++) {
      const off = <usize>i << 2;
      store<f32>(outPtr + off, Mathf.tanh(load<f32>(inPtr + off)));
    }
    return;
  }

  if (actKind == ACT_SIGMOID) {
    for (let i: i32 = 0; i < len; i++) {
      const off = <usize>i << 2;
      const x = load<f32>(inPtr + off);
      store<f32>(outPtr + off, <f32>1.0 / (<f32>1.0 + Mathf.exp(clampExpArg(-x))));
    }
    return;
  }

  if (actKind == ACT_SILU) {
    for (let i: i32 = 0; i < len; i++) {
      const off = <usize>i << 2;
      const x = load<f32>(inPtr + off);
      const sig: f32 = <f32>1.0 / (<f32>1.0 + Mathf.exp(clampExpArg(-x)));
      store<f32>(outPtr + off, x * sig);
    }
  }
}

/**
 * Activación backward: gradZ = gradA * f'(Z / A), sin ramificaciones por elemento.
 */
export function applyActivationBackward(
  gradOutPtr: usize,
  zPtr: usize,
  actOutPtr: usize,
  gradInPtr: usize,
  len: i32,
  actKind: i32
): void {
  if (actKind == ACT_LINEAR) {
    if (gradOutPtr != gradInPtr) {
      memory.copy(gradInPtr, gradOutPtr, (<usize>len) << 2);
    }
    return;
  }

  if (actKind == ACT_RELU) {
    let i: i32 = 0;
    const limit = len - 3;
    while (i < limit) {
      const off = <usize>i << 2;
      const g0 = load<f32>(gradOutPtr + off);
      const g1 = load<f32>(gradOutPtr + off + 4);
      const g2 = load<f32>(gradOutPtr + off + 8);
      const g3 = load<f32>(gradOutPtr + off + 12);
      const a0 = load<f32>(actOutPtr + off);
      const a1 = load<f32>(actOutPtr + off + 4);
      const a2 = load<f32>(actOutPtr + off + 8);
      const a3 = load<f32>(actOutPtr + off + 12);
      store<f32>(gradInPtr + off, a0 > 0.0 ? g0 : g0 * <f32>0.01);
      store<f32>(gradInPtr + off + 4, a1 > 0.0 ? g1 : g1 * <f32>0.01);
      store<f32>(gradInPtr + off + 8, a2 > 0.0 ? g2 : g2 * <f32>0.01);
      store<f32>(gradInPtr + off + 12, a3 > 0.0 ? g3 : g3 * <f32>0.01);
      i += 4;
    }
    while (i < len) {
      const off = <usize>i << 2;
      const g = load<f32>(gradOutPtr + off);
      const a = load<f32>(actOutPtr + off);
      store<f32>(gradInPtr + off, a > 0.0 ? g : g * <f32>0.01);
      i += 1;
    }
    return;
  }

  if (actKind == ACT_TANH) {
    let i: i32 = 0;
    const limit = len - 3;
    while (i < limit) {
      const off = <usize>i << 2;
      const a0 = load<f32>(actOutPtr + off);
      const a1 = load<f32>(actOutPtr + off + 4);
      const a2 = load<f32>(actOutPtr + off + 8);
      const a3 = load<f32>(actOutPtr + off + 12);
      store<f32>(gradInPtr + off, load<f32>(gradOutPtr + off) * (<f32>1.0 - a0 * a0));
      store<f32>(gradInPtr + off + 4, load<f32>(gradOutPtr + off + 4) * (<f32>1.0 - a1 * a1));
      store<f32>(gradInPtr + off + 8, load<f32>(gradOutPtr + off + 8) * (<f32>1.0 - a2 * a2));
      store<f32>(gradInPtr + off + 12, load<f32>(gradOutPtr + off + 12) * (<f32>1.0 - a3 * a3));
      i += 4;
    }
    while (i < len) {
      const off = <usize>i << 2;
      const a = load<f32>(actOutPtr + off);
      store<f32>(gradInPtr + off, load<f32>(gradOutPtr + off) * (<f32>1.0 - a * a));
      i += 1;
    }
    return;
  }

  if (actKind == ACT_SIGMOID) {
    for (let i: i32 = 0; i < len; i++) {
      const off = <usize>i << 2;
      const a = load<f32>(actOutPtr + off);
      store<f32>(gradInPtr + off, load<f32>(gradOutPtr + off) * (a * (<f32>1.0 - a)));
    }
    return;
  }

  if (actKind == ACT_SILU) {
    for (let i: i32 = 0; i < len; i++) {
      const off = <usize>i << 2;
      const g = load<f32>(gradOutPtr + off);
      const a = load<f32>(actOutPtr + off);
      const x = load<f32>(zPtr + offsetOrZero(off));
      const sig: f32 = <f32>1.0 / (<f32>1.0 + Mathf.exp(clampExpArg(-x)));
      store<f32>(gradInPtr + off, g * (sig + a * (<f32>1.0 - sig)));
    }
  }
}

@inline
function offsetOrZero(off: usize): usize {
  return off;
}

/**
 * Softmax estable por filas: [rows x cols].
 */
export function softmaxRows(
  inPtr: usize,
  outPtr: usize,
  rows: i32,
  cols: i32
): void {
  for (let i: i32 = 0; i < rows; i++) {
    const rowBase = <usize>(i * cols) << 2;
    let maxVal: f32 = load<f32>(inPtr + rowBase);
    for (let j: i32 = 1; j < cols; j++) {
      const v = load<f32>(inPtr + rowBase + (<usize>j << 2));
      if (v > maxVal) maxVal = v;
    }

    let sumExp: f32 = 0.0;
    for (let j: i32 = 0; j < cols; j++) {
      const off = rowBase + (<usize>j << 2);
      const e = Mathf.exp(clampExpArg(load<f32>(inPtr + off) - maxVal));
      store<f32>(outPtr + off, e);
      sumExp += e;
    }

    const invSum: f32 = 1.0 / (sumExp > 1e-8 ? sumExp : 1e-8);
    for (let j: i32 = 0; j < cols; j++) {
      const addr = outPtr + rowBase + (<usize>j << 2);
      store<f32>(addr, load<f32>(addr) * invSum);
    }
  }
}

/**
 * Pérdida Cross-Entropy + gradiente fusionado (probs - one_hot) / rows.
 */
export function crossEntropyLossAndGrad(
  probsPtr: usize,
  targetsI32Ptr: usize,
  gradOutPtr: usize,
  rows: i32,
  cols: i32
): f32 {
  const invRows: f32 = 1.0 / <f32>rows;
  let totalLoss: f32 = 0.0;

  for (let i: i32 = 0; i < rows; i++) {
    const targetCls = load<i32>(targetsI32Ptr + (<usize>i << 2));
    const rowBase = <usize>(i * cols) << 2;
    for (let j: i32 = 0; j < cols; j++) {
      const off = rowBase + (<usize>j << 2);
      const p = load<f32>(probsPtr + off);
      if (j == targetCls) {
        const clamped = p > 1e-7 ? p : 1e-7;
        totalLoss -= Mathf.log(clamped);
        store<f32>(gradOutPtr + off, (p - 1.0) * invRows);
      } else {
        store<f32>(gradOutPtr + off, p * invRows);
      }
    }
  }

  return totalLoss * invRows;
}

/**
 * Pérdida MSE + gradiente 2 * (pred - target) / len con acumuladores 4x.
 */
export function mseLossAndGrad(
  predPtr: usize,
  targetPtr: usize,
  gradOutPtr: usize,
  len: i32
): f32 {
  const invLen: f32 = 1.0 / <f32>len;
  const scale: f32 = 2.0 * invLen;
  let sum0: f32 = 0.0;
  let sum1: f32 = 0.0;
  let sum2: f32 = 0.0;
  let sum3: f32 = 0.0;

  let i: i32 = 0;
  const limit = len - 3;
  while (i < limit) {
    const off = <usize>i << 2;
    const d0 = load<f32>(predPtr + off) - load<f32>(targetPtr + off);
    const d1 = load<f32>(predPtr + off + 4) - load<f32>(targetPtr + off + 4);
    const d2 = load<f32>(predPtr + off + 8) - load<f32>(targetPtr + off + 8);
    const d3 = load<f32>(predPtr + off + 12) - load<f32>(targetPtr + off + 12);

    sum0 += d0 * d0;
    sum1 += d1 * d1;
    sum2 += d2 * d2;
    sum3 += d3 * d3;

    store<f32>(gradOutPtr + off, d0 * scale);
    store<f32>(gradOutPtr + off + 4, d1 * scale);
    store<f32>(gradOutPtr + off + 8, d2 * scale);
    store<f32>(gradOutPtr + off + 12, d3 * scale);
    i += 4;
  }

  let sumSq: f32 = (sum0 + sum1) + (sum2 + sum3);
  while (i < len) {
    const off = <usize>i << 2;
    const diff = load<f32>(predPtr + off) - load<f32>(targetPtr + off);
    sumSq += diff * diff;
    store<f32>(gradOutPtr + off, diff * scale);
    i += 1;
  }

  return sumSq * invLen;
}

/**
 * Calcula MSE individual por fila para detección de anomalías (Autoencoder).
 */
export function computeRowMseErrors(
  predPtr: usize,
  targetPtr: usize,
  outErrorsPtr: usize,
  rows: i32,
  cols: i32
): void {
  const invCols: f32 = 1.0 / <f32>cols;
  const limit = cols - 3;

  for (let i: i32 = 0; i < rows; i++) {
    const rowBase = <usize>(i * cols) << 2;
    let sumSq: f32 = 0.0;
    let j: i32 = 0;
    while (j < limit) {
      const off = rowBase + (<usize>j << 2);
      const d0 = load<f32>(predPtr + off) - load<f32>(targetPtr + off);
      const d1 = load<f32>(predPtr + off + 4) - load<f32>(targetPtr + off + 4);
      const d2 = load<f32>(predPtr + off + 8) - load<f32>(targetPtr + off + 8);
      const d3 = load<f32>(predPtr + off + 12) - load<f32>(targetPtr + off + 12);
      sumSq += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
      j += 4;
    }
    while (j < cols) {
      const off = rowBase + (<usize>j << 2);
      const diff = load<f32>(predPtr + off) - load<f32>(targetPtr + off);
      sumSq += diff * diff;
      j += 1;
    }
    store<f32>(outErrorsPtr + (<usize>i << 2), sumSq * invCols);
  }
}

/**
 * Similitud coseno Zero-Alloc entre dos vectores f32 de longitud `len`.
 */
export function cosineSimilarity(aPtr: usize, bPtr: usize, len: i32): f32 {
  let dot: f32 = 0.0;
  let normA: f32 = 0.0;
  let normB: f32 = 0.0;
  for (let i: i32 = 0; i < len; i++) {
    const off = <usize>i << 2;
    const a = load<f32>(aPtr + off);
    const b = load<f32>(bPtr + off);
    dot += a * b;
    normA += a * a;
    normB += b * b;
  }
  const denom = Mathf.sqrt(normA) * Mathf.sqrt(normB);
  return denom > 1e-8 ? dot / denom : 0.0;
}

/**
 * Optimizador AdamW in-place con decaimiento de pesos desacoplado y desenrollado 4x.
 */
@inline
function clampGrad(g: f32): f32 {
  return g > <f32>5.0 ? <f32>5.0 : g < <f32>-5.0 ? <f32>-5.0 : g;
}

export function adamUpdate(
  paramPtr: usize,
  gradPtr: usize,
  mPtr: usize,
  vPtr: usize,
  len: i32,
  lr: f32,
  beta1: f32,
  beta2: f32,
  eps: f32,
  biasCorr1: f32,
  biasCorr2: f32,
  weightDecay: f32
): void {
  const oneMinusB1: f32 = <f32>1.0 - beta1;
  const oneMinusB2: f32 = <f32>1.0 - beta2;
  const decayFactor: f32 = <f32>1.0 - lr * weightDecay;
  const lrCorr: f32 = lr * biasCorr1;

  let i: i32 = 0;
  const limit = len - 3;
  while (i < limit) {
    const off = <usize>i << 2;

    const g0 = clampGrad(load<f32>(gradPtr + off));
    const g1 = clampGrad(load<f32>(gradPtr + off + 4));
    const g2 = clampGrad(load<f32>(gradPtr + off + 8));
    const g3 = clampGrad(load<f32>(gradPtr + off + 12));

    const m0 = beta1 * load<f32>(mPtr + off) + oneMinusB1 * g0;
    const m1 = beta1 * load<f32>(mPtr + off + 4) + oneMinusB1 * g1;
    const m2 = beta1 * load<f32>(mPtr + off + 8) + oneMinusB1 * g2;
    const m3 = beta1 * load<f32>(mPtr + off + 12) + oneMinusB1 * g3;

    const v0 = beta2 * load<f32>(vPtr + off) + oneMinusB2 * (g0 * g0);
    const v1 = beta2 * load<f32>(vPtr + off + 4) + oneMinusB2 * (g1 * g1);
    const v2 = beta2 * load<f32>(vPtr + off + 8) + oneMinusB2 * (g2 * g2);
    const v3 = beta2 * load<f32>(vPtr + off + 12) + oneMinusB2 * (g3 * g3);

    store<f32>(mPtr + off, m0);
    store<f32>(mPtr + off + 4, m1);
    store<f32>(mPtr + off + 8, m2);
    store<f32>(mPtr + off + 12, m3);

    store<f32>(vPtr + off, v0);
    store<f32>(vPtr + off + 4, v1);
    store<f32>(vPtr + off + 8, v2);
    store<f32>(vPtr + off + 12, v3);

    store<f32>(
      paramPtr + off,
      load<f32>(paramPtr + off) * decayFactor - (lrCorr * m0) / (Mathf.sqrt(v0 * biasCorr2) + eps)
    );
    store<f32>(
      paramPtr + off + 4,
      load<f32>(paramPtr + off + 4) * decayFactor - (lrCorr * m1) / (Mathf.sqrt(v1 * biasCorr2) + eps)
    );
    store<f32>(
      paramPtr + off + 8,
      load<f32>(paramPtr + off + 8) * decayFactor - (lrCorr * m2) / (Mathf.sqrt(v2 * biasCorr2) + eps)
    );
    store<f32>(
      paramPtr + off + 12,
      load<f32>(paramPtr + off + 12) * decayFactor - (lrCorr * m3) / (Mathf.sqrt(v3 * biasCorr2) + eps)
    );

    i += 4;
  }

  while (i < len) {
    const off = <usize>i << 2;
    const g = clampGrad(load<f32>(gradPtr + off));
    const mNext = beta1 * load<f32>(mPtr + off) + oneMinusB1 * g;
    const vNext = beta2 * load<f32>(vPtr + off) + oneMinusB2 * (g * g);
    store<f32>(mPtr + off, mNext);
    store<f32>(vPtr + off, vNext);
    const w = load<f32>(paramPtr + off) * decayFactor;
    store<f32>(paramPtr + off, w - (lrCorr * mNext) / (Mathf.sqrt(vNext * biasCorr2) + eps));
    i += 1;
  }
}
