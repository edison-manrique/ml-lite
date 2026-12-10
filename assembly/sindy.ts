// ============================================================================
// sindy.ts — Sparse Identification of Nonlinear Dynamics (SINDy) + RK4 Zero-Alloc
// ============================================================================
// Descubre ecuaciones diferenciales simbólicas \dot{X} = \Theta(X) \Xi a partir
// de trayectorias temporales X(t) usando:
//   1. Diferenciación finita de 4.º orden (opcionalmente suavizada)
//   2. Biblioteca polinómica (grado 1..3) + términos trigonométricos
//   3. Regresión dispersa STLSQ (Sequential Thresholded Least Squares) en f64
//   4. Integrador Runge-Kutta de 4.º orden (RK4) para validar trayectorias

import {
  allocPersistentF32,
  allocScratchF64,
  allocScratchI32,
  initArena,
  restoreScratch,
  saveScratch,
} from "./arena";

const MAX_SINDY_SAMPLES: i32 = 512;
const MAX_SINDY_VARS: i32 = 3;
const MAX_SINDY_TERMS: i32 = 20;

let sindyInited: bool = false;
let sindyTrajPtr: usize = 0; // [MAX_SINDY_SAMPLES x MAX_SINDY_VARS]
let sindySimPtr: usize = 0; // [MAX_SINDY_SAMPLES x MAX_SINDY_VARS]
let sindyXiPtr: usize = 0; // [MAX_SINDY_TERMS x MAX_SINDY_VARS]
let sindyR2Ptr: usize = 0; // [MAX_SINDY_VARS]
let sindyInclusionPtr: usize = 0; // [MAX_SINDY_TERMS x MAX_SINDY_VARS]
let sindyActiveTermsCount: i32 = 0;
let sindyLibrarySize: i32 = 0;
let sindyLastR2Mean: f32 = 0.0;
let sindyLastDerivMse: f32 = 0.0;
let sindyHasDenoisedX0: bool = false;

const TERM_VALS_PTR: usize = memory.data(160); // 20 * 8 bytes (f64)
const STATE_TMP_PTR: usize = memory.data(24); // 3 * 8 bytes (f64)
const SINDY_X0_PTR: usize = memory.data(24); // 3 * 8 bytes (f64)
const RK_K1_PTR: usize = memory.data(24);
const RK_K2_PTR: usize = memory.data(24);
const RK_K3_PTR: usize = memory.data(24);
const RK_K4_PTR: usize = memory.data(24);
const RK_ARG_PTR: usize = memory.data(24);

function ensureSindyBuffers(): void {
  if (sindyInited) return;
  initArena();
  sindyTrajPtr = allocPersistentF32(MAX_SINDY_SAMPLES * MAX_SINDY_VARS);
  sindySimPtr = allocPersistentF32(MAX_SINDY_SAMPLES * MAX_SINDY_VARS);
  sindyXiPtr = allocPersistentF32(MAX_SINDY_TERMS * MAX_SINDY_VARS);
  sindyR2Ptr = allocPersistentF32(MAX_SINDY_VARS);
  sindyInclusionPtr = allocPersistentF32(MAX_SINDY_TERMS * MAX_SINDY_VARS);
  sindyInited = true;
}

export function getSindyTrajectoryBufferPtr(): usize {
  ensureSindyBuffers();
  return sindyTrajPtr;
}

export function getSindySimulatedBufferPtr(): usize {
  ensureSindyBuffers();
  return sindySimPtr;
}

export function getSindyXiBufferPtr(): usize {
  ensureSindyBuffers();
  return sindyXiPtr;
}

export function getSindyR2BufferPtr(): usize {
  ensureSindyBuffers();
  return sindyR2Ptr;
}

export function getSindyInclusionBufferPtr(): usize {
  ensureSindyBuffers();
  return sindyInclusionPtr;
}

export function getSindyLibrarySize(): i32 {
  return sindyLibrarySize;
}

export function getSindyActiveTermsCount(): i32 {
  return sindyActiveTermsCount;
}

export function getSindyMeanR2(): f32 {
  return sindyLastR2Mean;
}

export function getSindyDerivMse(): f32 {
  return sindyLastDerivMse;
}

/**
 * Calcula número de términos P según dimensión d (2 o 3), grado polinómico (1..3)
 * y flag trigonométrico.
 */
export function computeLibrarySize(dim: i32, polyOrder: i32, includeTrig: bool): i32 {
  const deg = polyOrder < 1 ? 1 : polyOrder > 3 ? 3 : polyOrder;
  let count: i32 = 1 + dim; // 1 + x_i
  if (deg >= 2) {
    count += dim == 2 ? 3 : 6;
  }
  if (deg >= 3 && !(dim == 3 && includeTrig)) {
    count += dim == 2 ? 4 : 10;
  }
  if (includeTrig) {
    count += dim * 2; // sin(x_i), cos(x_i)
  }
  return count > MAX_SINDY_TERMS ? MAX_SINDY_TERMS : count;
}

/**
 * Evalúa una fila de la biblioteca \Theta(x) en f64 dentro de `outPtr`.
 */
@inline
function evalLibraryRow(
  xPtr: usize,
  dim: i32,
  polyOrder: i32,
  includeTrig: bool,
  outPtr: usize
): i32 {
  const deg = polyOrder < 1 ? 1 : polyOrder > 3 ? 3 : polyOrder;
  const x0: f64 = load<f64>(xPtr);
  const x1: f64 = load<f64>(xPtr + 8);
  const x2: f64 = dim > 2 ? load<f64>(xPtr + 16) : 0.0;

  let k: i32 = 0;
  store<f64>(outPtr + (<usize>k << 3), 1.0);
  k += 1;

  store<f64>(outPtr + (<usize>k << 3), x0);
  k += 1;
  store<f64>(outPtr + (<usize>k << 3), x1);
  k += 1;
  if (dim > 2) {
    store<f64>(outPtr + (<usize>k << 3), x2);
    k += 1;
  }

  if (deg >= 2) {
    if (dim == 2) {
      store<f64>(outPtr + (<usize>k << 3), x0 * x0);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x0 * x1);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x1 * x1);
      k += 1;
    } else {
      store<f64>(outPtr + (<usize>k << 3), x0 * x0);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x0 * x1);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x0 * x2);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x1 * x1);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x1 * x2);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x2 * x2);
      k += 1;
    }
  }

  if (deg >= 3 && !(dim == 3 && includeTrig)) {
    if (dim == 2) {
      store<f64>(outPtr + (<usize>k << 3), x0 * x0 * x0);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x0 * x0 * x1);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x0 * x1 * x1);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x1 * x1 * x1);
      k += 1;
    } else {
      store<f64>(outPtr + (<usize>k << 3), x0 * x0 * x0);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x0 * x0 * x1);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x0 * x0 * x2);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x0 * x1 * x1);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x0 * x1 * x2);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x0 * x2 * x2);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x1 * x1 * x1);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x1 * x1 * x2);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x1 * x2 * x2);
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), x2 * x2 * x2);
      k += 1;
    }
  }

  if (includeTrig) {
    store<f64>(outPtr + (<usize>k << 3), Math.sin(x0));
    k += 1;
    store<f64>(outPtr + (<usize>k << 3), Math.cos(x0));
    k += 1;
    store<f64>(outPtr + (<usize>k << 3), Math.sin(x1));
    k += 1;
    store<f64>(outPtr + (<usize>k << 3), Math.cos(x1));
    k += 1;
    if (dim > 2) {
      store<f64>(outPtr + (<usize>k << 3), Math.sin(x2));
      k += 1;
      store<f64>(outPtr + (<usize>k << 3), Math.cos(x2));
      k += 1;
    }
  }

  return k;
}

/**
 * Resuelve sistema lineal denso A * x = b de tamaño [m x m] en f64
 * mediante eliminación Gaussiana con pivoteo parcial (en Scratchpad).
 */
function solveLinearSystemF64(aPtr: usize, bPtr: usize, xOutPtr: usize, m: i32): bool {
  for (let col: i32 = 0; col < m; col++) {
    let pivotRow: i32 = col;
    let maxAbs: f64 = Math.abs(load<f64>(aPtr + (<usize>(col * m + col) << 3)));

    for (let r: i32 = col + 1; r < m; r++) {
      const val = Math.abs(load<f64>(aPtr + (<usize>(r * m + col) << 3)));
      if (val > maxAbs) {
        maxAbs = val;
        pivotRow = r;
      }
    }

    if (maxAbs < 1e-12) return false;

    if (pivotRow != col) {
      for (let j: i32 = col; j < m; j++) {
        const p1 = aPtr + (<usize>(col * m + j) << 3);
        const p2 = aPtr + (<usize>(pivotRow * m + j) << 3);
        const tmp = load<f64>(p1);
        store<f64>(p1, load<f64>(p2));
        store<f64>(p2, tmp);
      }
      const b1 = bPtr + (<usize>col << 3);
      const b2 = bPtr + (<usize>pivotRow << 3);
      const tmpB = load<f64>(b1);
      store<f64>(b1, load<f64>(b2));
      store<f64>(b2, tmpB);
    }

    const diag = load<f64>(aPtr + (<usize>(col * m + col) << 3));
    for (let r: i32 = col + 1; r < m; r++) {
      const factor = load<f64>(aPtr + (<usize>(r * m + col) << 3)) / diag;
      if (factor == 0.0) continue;
      for (let j: i32 = col; j < m; j++) {
        const dst = aPtr + (<usize>(r * m + j) << 3);
        const src = aPtr + (<usize>(col * m + j) << 3);
        store<f64>(dst, load<f64>(dst) - factor * load<f64>(src));
      }
      const bDst = bPtr + (<usize>r << 3);
      store<f64>(bDst, load<f64>(bDst) - factor * load<f64>(bPtr + (<usize>col << 3)));
    }
  }

  for (let i: i32 = m - 1; i >= 0; i--) {
    let sum: f64 = load<f64>(bPtr + (<usize>i << 3));
    for (let j: i32 = i + 1; j < m; j++) {
      sum -= load<f64>(aPtr + (<usize>(i * m + j) << 3)) * load<f64>(xOutPtr + (<usize>j << 3));
    }
    store<f64>(xOutPtr + (<usize>i << 3), sum / load<f64>(aPtr + (<usize>(i * m + i) << 3)));
  }

  return true;
}

/**
 * Filtro polinomial cuadrático/cúbico Savitzky-Golay en f64 sobre `xSrcPtr` -> `xDstPtr`.
 * Preserva picos y curvatura sin atenuar amplitud, con ajuste cuadrático en bordes.
 */
function applySavitzkyGolayF64(
  xSrcPtr: usize,
  xDstPtr: usize,
  n: i32,
  dim: i32,
  w: i32
): void {
  if (w < 2 || 2 * w + 1 > n) {
    memory.copy(xDstPtr, xSrcPtr, (<usize>(n * dim)) << 3);
    return;
  }

  let s0: f64 = 0.0;
  let s2: f64 = 0.0;
  let s4: f64 = 0.0;
  for (let k: i32 = -w; k <= w; k++) {
    const kf = <f64>k;
    const k2 = kf * kf;
    s0 += 1.0;
    s2 += k2;
    s4 += k2 * k2;
  }
  const det = s0 * s4 - s2 * s2;
  const winLen = 2 * w + 1;
  const weightsPtr = allocScratchF64(winLen);
  for (let k: i32 = -w; k <= w; k++) {
    const kf = <f64>k;
    store<f64>(weightsPtr + (<usize>(k + w) << 3), (s4 - s2 * kf * kf) / det);
  }

  for (let i: i32 = 0; i < n; i++) {
    if (i >= w && i < n - w) {
      for (let d: i32 = 0; d < dim; d++) {
        let sum: f64 = 0.0;
        for (let k: i32 = -w; k <= w; k++) {
          const wt = load<f64>(weightsPtr + (<usize>(k + w) << 3));
          const val = load<f64>(xSrcPtr + (<usize>((i + k) * dim + d) << 3));
          sum += wt * val;
        }
        store<f64>(xDstPtr + (<usize>(i * dim + d) << 3), sum);
      }
    } else {
      const center = i < w ? w : n - 1 - w;
      const tau = <f64>(i - center);
      const tau2 = tau * tau;
      for (let d: i32 = 0; d < dim; d++) {
        let sum0: f64 = 0.0;
        let sum1: f64 = 0.0;
        let sum2: f64 = 0.0;
        for (let k: i32 = -w; k <= w; k++) {
          const kf = <f64>k;
          const v = load<f64>(xSrcPtr + (<usize>((center + k) * dim + d) << 3));
          sum0 += v;
          sum1 += kf * v;
          sum2 += kf * kf * v;
        }
        const a0 = (s4 * sum0 - s2 * sum2) / det;
        const a1 = sum1 / s2;
        const a2 = (-s2 * sum0 + s0 * sum2) / det;
        store<f64>(xDstPtr + (<usize>(i * dim + d) << 3), a0 + a1 * tau + a2 * tau2);
      }
    }
  }
}

/**
 * Resuelve sistema reducido sobre el subconjunto `activeIndicesPtr[0..count-1]`
 * usando la matriz Gram `gramPtr` y `rhsPtr`, evaluando SSR directo sobre `thetaPtr` y `dXPtr`.
 * Retorna `ssr` (>= 0) o `-1.0` si falla la factorización.
 */
function solveSubsetAndEvalSsr(
  gramPtr: usize,
  rhsPtr: usize,
  thetaPtr: usize,
  dXPtr: usize,
  subAPtr: usize,
  subBPtr: usize,
  subXPtr: usize,
  activeIndicesPtr: usize,
  activeCount: i32,
  m: i32,
  p: i32,
  dim: i32,
  d: i32,
  ridgeVal: f64
): f64 {
  if (activeCount <= 0) {
    let ssTot: f64 = 0.0;
    for (let r: i32 = 0; r < m; r++) {
      const y = load<f64>(dXPtr + (<usize>(r * dim + d) << 3));
      ssTot += y * y;
    }
    return ssTot;
  }

  for (let i: i32 = 0; i < activeCount; i++) {
    const rowK = load<i32>(activeIndicesPtr + (<usize>i << 2));
    for (let j: i32 = 0; j < activeCount; j++) {
      const colK = load<i32>(activeIndicesPtr + (<usize>j << 2));
      let val = load<f64>(gramPtr + (<usize>(rowK * p + colK) << 3));
      if (i == j) val += ridgeVal;
      store<f64>(subAPtr + (<usize>(i * activeCount + j) << 3), val);
    }
    store<f64>(subBPtr + (<usize>i << 3), load<f64>(rhsPtr + (<usize>(rowK * dim + d) << 3)));
  }

  if (!solveLinearSystemF64(subAPtr, subBPtr, subXPtr, activeCount)) {
    return -1.0;
  }

  let ssr: f64 = 0.0;
  for (let r: i32 = 0; r < m; r++) {
    const tRow = thetaPtr + (<usize>(r * p) << 3);
    let pred: f64 = 0.0;
    for (let i: i32 = 0; i < activeCount; i++) {
      const origK = load<i32>(activeIndicesPtr + (<usize>i << 2));
      pred += load<f64>(tRow + (<usize>origK << 3)) * load<f64>(subXPtr + (<usize>i << 3));
    }
    const err = load<f64>(dXPtr + (<usize>(r * dim + d) << 3)) - pred;
    ssr += err * err;
  }
  return ssr;
}

/**
 * Ejecuta SINDy con soporte completo para eliminación de términos espurios en ruido alto:
 *   - `smoothPasses == 0`: Diferenciación finita de 4.º orden + STLSQ exacto.
 *   - `smoothPasses >= 1`: Savitzky-Golay + Weak-Form Integral SINDy (\phi=(1-u^2)^4).
 *   - `minInclusionProb > 0`: Ensemble-SINDy (Leave-2-Blocks-Out Gram Bagging sobre 10 bloques
 *     temporales en f64) que descarta términos con probabilidad de inclusión < `minInclusionProb`,
 *     seguido de poda estadística BIC y reajuste OLS limpio.
 * Cero asignaciones en heap; todo el cálculo temporal ocurre en Scratchpad.
 */
export function fitSindyEnsembleModel(
  samples: i32,
  dim: i32,
  dt: f32,
  polyOrder: i32,
  includeTrig: bool,
  threshold: f32,
  ridgeAlpha: f32,
  stlsqIters: i32,
  smoothPasses: i32,
  minInclusionProb: f32
): i32 {
  ensureSindyBuffers();
  if (samples < 8 || dim < 2 || dim > MAX_SINDY_VARS || dt <= 0.0) {
    return -1;
  }

  const n = samples > MAX_SINDY_SAMPLES ? MAX_SINDY_SAMPLES : samples;
  const p = computeLibrarySize(dim, polyOrder, includeTrig);
  sindyLibrarySize = p;

  const mark = saveScratch();

  const xRawPtr = allocScratchF64(n * dim);
  const xBufPtr = allocScratchF64(n * dim);
  for (let i: i32 = 0; i < n * dim; i++) {
    store<f64>(xRawPtr + (<usize>i << 3), <f64>load<f32>(sindyTrajPtr + (<usize>i << 2)));
  }

  let useWeakForm: bool = false;
  let hUse: i32 = 0;
  let stride: i32 = 1;

  if (smoothPasses > 0 && n >= 20) {
    const wTarget: i32 =
      smoothPasses == 1 ? 3 : smoothPasses == 2 ? 5 : smoothPasses == 3 ? 6 : 7;
    const hTarget: i32 =
      smoothPasses == 1 ? 7 : smoothPasses == 2 ? 10 : smoothPasses == 3 ? 13 : 15;
    const wMax: i32 = (n - 4) / 4;
    const wUse: i32 = wTarget < wMax ? wTarget : wMax;
    const hMax: i32 = (n - 8) / 3;
    hUse = hTarget < hMax ? hTarget : hMax;

    applySavitzkyGolayF64(xRawPtr, xBufPtr, n, dim, wUse);
    if (hUse >= 4) {
      useWeakForm = true;
      stride = hUse >= 12 ? 2 : 1;
    }
  } else {
    memory.copy(xBufPtr, xRawPtr, (<usize>(n * dim)) << 3);
  }

  // Guardar estado inicial suavizado para que RK4 no arranque desplazado por un pico de ruido
  for (let d: i32 = 0; d < dim; d++) {
    store<f64>(SINDY_X0_PTR + (<usize>d << 3), load<f64>(xBufPtr + (<usize>d << 3)));
  }
  sindyHasDenoisedX0 = true;

  let m: i32 = 0;
  if (useWeakForm) {
    m = (n - 2 * hUse - 1) / stride + 1;
    if (m < p + 2) {
      stride = 1;
      m = n - 2 * hUse;
    }
  } else {
    m = n - 4;
  }

  const thetaPtr = allocScratchF64(m * p);
  const dXPtr = allocScratchF64(m * dim);

  if (useWeakForm) {
    memory.fill(thetaPtr, 0, (<usize>(m * p)) << 3);
    memory.fill(dXPtr, 0, (<usize>(m * dim)) << 3);
    const hF64: f64 = <f64>hUse;
    const dt64: f64 = <f64>dt;

    const fullThetaPtr = allocScratchF64(n * p);
    for (let i: i32 = 0; i < n; i++) {
      for (let d: i32 = 0; d < dim; d++) {
        store<f64>(STATE_TMP_PTR + (<usize>d << 3), load<f64>(xBufPtr + (<usize>(i * dim + d) << 3)));
      }
      evalLibraryRow(STATE_TMP_PTR, dim, polyOrder, includeTrig, fullThetaPtr + (<usize>(i * p) << 3));
    }

    for (let r: i32 = 0; r < m; r++) {
      const center = hUse + r * stride;
      const wRow = thetaPtr + (<usize>(r * p) << 3);
      const bRow = dXPtr + (<usize>(r * dim) << 3);

      for (let k: i32 = -hUse + 1; k <= hUse - 1; k++) {
        const u = (<f64>k) / hF64;
        const oneMinusU2 = 1.0 - u * u;
        const t2 = oneMinusU2 * oneMinusU2;
        const t3 = t2 * oneMinusU2;
        const phi = t2 * t2; // (1 - u^2)^4
        const dphi = -8.0 * u * t3; // d(phi)/du
        const rhsScale = phi * dt64;
        const lhsScale = -dphi / hF64;

        const idx = center + k;
        const xBase = xBufPtr + (<usize>(idx * dim) << 3);
        for (let d: i32 = 0; d < dim; d++) {
          const bAddr = bRow + (<usize>d << 3);
          store<f64>(bAddr, load<f64>(bAddr) + lhsScale * load<f64>(xBase + (<usize>d << 3)));
        }

        const ftRow = fullThetaPtr + (<usize>(idx * p) << 3);
        for (let q: i32 = 0; q < p; q++) {
          const wAddr = wRow + (<usize>q << 3);
          store<f64>(wAddr, load<f64>(wAddr) + rhsScale * load<f64>(ftRow + (<usize>q << 3)));
        }
      }
    }
  } else {
    const inv12Dt: f64 = 1.0 / (12.0 * <f64>dt);
    for (let r: i32 = 0; r < m; r++) {
      const i = r + 2;
      for (let d: i32 = 0; d < dim; d++) {
        const xm2 = load<f64>(xBufPtr + (<usize>((i - 2) * dim + d) << 3));
        const xm1 = load<f64>(xBufPtr + (<usize>((i - 1) * dim + d) << 3));
        const xp1 = load<f64>(xBufPtr + (<usize>((i + 1) * dim + d) << 3));
        const xp2 = load<f64>(xBufPtr + (<usize>((i + 2) * dim + d) << 3));
        const deriv = (-xp2 + 8.0 * xp1 - 8.0 * xm1 + xm2) * inv12Dt;
        store<f64>(dXPtr + (<usize>(r * dim + d) << 3), deriv);
        store<f64>(STATE_TMP_PTR + (<usize>d << 3), load<f64>(xBufPtr + (<usize>(i * dim + d) << 3)));
      }
      evalLibraryRow(STATE_TMP_PTR, dim, polyOrder, includeTrig, thetaPtr + (<usize>(r * p) << 3));
    }
  }

  // Matrices Gram y RHS por bloques temporales para Ensemble-SINDy O(m*p^2) en una sola pasada
  const minProbF64: f64 = <f64>minInclusionProb;
  const numBlocks: i32 = minProbF64 > 0.0 && m >= 40 ? 10 : minProbF64 > 0.0 && m >= 20 ? 5 : 1;
  const blkGramPtr = allocScratchF64(numBlocks * p * p);
  const blkRhsPtr = allocScratchF64(numBlocks * p * dim);
  memory.fill(blkGramPtr, 0, (<usize>(numBlocks * p * p)) << 3);
  memory.fill(blkRhsPtr, 0, (<usize>(numBlocks * p * dim)) << 3);

  const pp: i32 = p * p;
  const pd: i32 = p * dim;

  for (let r: i32 = 0; r < m; r++) {
    const blk: i32 = numBlocks > 1 ? (r * numBlocks) / m : 0;
    const gBase = blkGramPtr + (<usize>(blk * pp) << 3);
    const bBase = blkRhsPtr + (<usize>(blk * pd) << 3);
    const tRow = thetaPtr + (<usize>(r * p) << 3);
    const dRow = dXPtr + (<usize>(r * dim) << 3);

    for (let a: i32 = 0; a < p; a++) {
      const ta = load<f64>(tRow + (<usize>a << 3));
      if (ta == 0.0) continue;

      for (let b: i32 = a; b < p; b++) {
        const gAddr = gBase + (<usize>(a * p + b) << 3);
        store<f64>(gAddr, load<f64>(gAddr) + ta * load<f64>(tRow + (<usize>b << 3)));
      }
      for (let d: i32 = 0; d < dim; d++) {
        const bAddr = bBase + (<usize>(a * dim + d) << 3);
        store<f64>(bAddr, load<f64>(bAddr) + ta * load<f64>(dRow + (<usize>d << 3)));
      }
    }
  }

  // Simetría de bloques y suma hacia Gram total / RHS total
  const gramPtr = allocScratchF64(pp);
  const rhsPtr = allocScratchF64(pd);
  memory.fill(gramPtr, 0, (<usize>pp) << 3);
  memory.fill(rhsPtr, 0, (<usize>pd) << 3);

  for (let blk: i32 = 0; blk < numBlocks; blk++) {
    const gBase = blkGramPtr + (<usize>(blk * pp) << 3);
    const bBase = blkRhsPtr + (<usize>(blk * pd) << 3);
    for (let a: i32 = 0; a < p; a++) {
      for (let b: i32 = a + 1; b < p; b++) {
        store<f64>(
          gBase + (<usize>(b * p + a) << 3),
          load<f64>(gBase + (<usize>(a * p + b) << 3))
        );
      }
    }
    for (let idx: i32 = 0; idx < pp; idx++) {
      const dst = gramPtr + (<usize>idx << 3);
      store<f64>(dst, load<f64>(dst) + load<f64>(gBase + (<usize>idx << 3)));
    }
    for (let idx: i32 = 0; idx < pd; idx++) {
      const dst = rhsPtr + (<usize>idx << 3);
      store<f64>(dst, load<f64>(dst) + load<f64>(bBase + (<usize>idx << 3)));
    }
  }

  // Matrices de trabajo para STLSQ, bagging de bloques y poda BIC
  const bagGramPtr = allocScratchF64(pp);
  const bagRhsPtr = allocScratchF64(pd);
  const subAPtr = allocScratchF64(pp);
  const subBPtr = allocScratchF64(p);
  const subXPtr = allocScratchF64(p);
  const activeMaskPtr = allocScratchI32(p);
  const activeIndicesPtr = allocScratchI32(p);
  const trialIndicesPtr = allocScratchI32(p);
  const xiColPtr = allocScratchF64(p);
  const inclCountPtr = allocScratchI32(p);
  const fullMaskPtr = allocScratchI32(p);

  memory.fill(sindyXiPtr, 0, (<usize>(MAX_SINDY_TERMS * MAX_SINDY_VARS)) << 2);
  memory.fill(sindyInclusionPtr, 0, (<usize>(MAX_SINDY_TERMS * MAX_SINDY_VARS)) << 2);

  let activeTotal: i32 = 0;
  let totalR2: f64 = 0.0;
  let totalDerivSqErr: f64 = 0.0;
  const threshF64: f64 = <f64>threshold;
  const ridgeF64: f64 = <f64>ridgeAlpha;
  const iters: i32 = stlsqIters < 1 ? 1 : stlsqIters;

  // Pares deterministas de bloques omitidos para 15 bolsas de 80% (con numBlocks == 10)
  const numBags: i32 = numBlocks == 10 ? 15 : numBlocks == 5 ? 5 : 0;

  for (let d: i32 = 0; d < dim; d++) {
    // 1) STLSQ completo base sobre G total
    for (let k: i32 = 0; k < p; k++) {
      store<i32>(activeMaskPtr + (<usize>k << 2), 1);
      store<f64>(xiColPtr + (<usize>k << 3), 0.0);
    }

    for (let iter: i32 = 0; iter < iters; iter++) {
      let activeCount: i32 = 0;
      for (let k: i32 = 0; k < p; k++) {
        if (load<i32>(activeMaskPtr + (<usize>k << 2)) != 0) {
          store<i32>(activeIndicesPtr + (<usize>activeCount << 2), k);
          activeCount += 1;
        }
      }
      if (activeCount == 0) break;

      for (let i: i32 = 0; i < activeCount; i++) {
        const rowK = load<i32>(activeIndicesPtr + (<usize>i << 2));
        for (let j: i32 = 0; j < activeCount; j++) {
          const colK = load<i32>(activeIndicesPtr + (<usize>j << 2));
          let val = load<f64>(gramPtr + (<usize>(rowK * p + colK) << 3));
          if (i == j) val += ridgeF64;
          store<f64>(subAPtr + (<usize>(i * activeCount + j) << 3), val);
        }
        store<f64>(subBPtr + (<usize>i << 3), load<f64>(rhsPtr + (<usize>(rowK * dim + d) << 3)));
      }

      if (!solveLinearSystemF64(subAPtr, subBPtr, subXPtr, activeCount)) break;

      memory.fill(xiColPtr, 0, (<usize>p) << 3);
      let changed: bool = false;
      for (let i: i32 = 0; i < activeCount; i++) {
        const origK = load<i32>(activeIndicesPtr + (<usize>i << 2));
        const coef = load<f64>(subXPtr + (<usize>i << 3));
        if (Math.abs(coef) < threshF64) {
          store<i32>(activeMaskPtr + (<usize>origK << 2), 0);
          changed = true;
        } else {
          store<f64>(xiColPtr + (<usize>origK << 3), coef);
        }
      }
      if (!changed) break;
    }

    // Respaldar soporte y coeficientes base
    memory.copy(fullMaskPtr, activeMaskPtr, (<usize>p) << 2);

    // 2) Ensemble-SINDy (Leave-K-Blocks-Out Bagging) para filtrar términos espurios en ruido alto
    if (numBags > 0) {
      memory.fill(inclCountPtr, 0, (<usize>p) << 2);

      for (let bag: i32 = 0; bag < numBags; bag++) {
        const dropA: i32 = numBlocks == 10 ? (bag < 5 ? bag : (bag - 5) % 10) : bag;
        const dropB: i32 =
          numBlocks == 10 ? (bag < 5 ? bag + 5 : (dropA + (bag < 13 ? 2 : 4)) % 10) : -1;

        const gDropA = blkGramPtr + (<usize>(dropA * pp) << 3);
        const bDropA = blkRhsPtr + (<usize>(dropA * pd) << 3);
        const gDropB = dropB >= 0 ? blkGramPtr + (<usize>(dropB * pp) << 3) : 0;
        const bDropB = dropB >= 0 ? blkRhsPtr + (<usize>(dropB * pd) << 3) : 0;

        for (let idx: i32 = 0; idx < pp; idx++) {
          let v = load<f64>(gramPtr + (<usize>idx << 3)) - load<f64>(gDropA + (<usize>idx << 3));
          if (dropB >= 0) v -= load<f64>(gDropB + (<usize>idx << 3));
          store<f64>(bagGramPtr + (<usize>idx << 3), v);
        }
        for (let a: i32 = 0; a < p; a++) {
          const off = <usize>(a * dim + d) << 3;
          let rv = load<f64>(rhsPtr + off) - load<f64>(bDropA + off);
          if (dropB >= 0) rv -= load<f64>(bDropB + off);
          store<f64>(bagRhsPtr + off, rv);
        }

        for (let k: i32 = 0; k < p; k++) {
          store<i32>(activeMaskPtr + (<usize>k << 2), 1);
        }

        for (let iter: i32 = 0; iter < iters; iter++) {
          let activeCount: i32 = 0;
          for (let k: i32 = 0; k < p; k++) {
            if (load<i32>(activeMaskPtr + (<usize>k << 2)) != 0) {
              store<i32>(activeIndicesPtr + (<usize>activeCount << 2), k);
              activeCount += 1;
            }
          }
          if (activeCount == 0) break;

          for (let i: i32 = 0; i < activeCount; i++) {
            const rowK = load<i32>(activeIndicesPtr + (<usize>i << 2));
            for (let j: i32 = 0; j < activeCount; j++) {
              const colK = load<i32>(activeIndicesPtr + (<usize>j << 2));
              let val = load<f64>(bagGramPtr + (<usize>(rowK * p + colK) << 3));
              if (i == j) val += ridgeF64;
              store<f64>(subAPtr + (<usize>(i * activeCount + j) << 3), val);
            }
            store<f64>(subBPtr + (<usize>i << 3), load<f64>(bagRhsPtr + (<usize>(rowK * dim + d) << 3)));
          }

          if (!solveLinearSystemF64(subAPtr, subBPtr, subXPtr, activeCount)) break;

          let changed: bool = false;
          for (let i: i32 = 0; i < activeCount; i++) {
            const origK = load<i32>(activeIndicesPtr + (<usize>i << 2));
            const coef = load<f64>(subXPtr + (<usize>i << 3));
            if (Math.abs(coef) < threshF64) {
              store<i32>(activeMaskPtr + (<usize>origK << 2), 0);
              changed = true;
            }
          }
          if (!changed) break;
        }

        for (let k: i32 = 0; k < p; k++) {
          if (load<i32>(activeMaskPtr + (<usize>k << 2)) != 0) {
            const cAddr = inclCountPtr + (<usize>k << 2);
            store<i32>(cAddr, load<i32>(cAddr) + 1);
          }
        }
      }

      const invBags: f64 = 1.0 / <f64>numBags;
      let survivors: i32 = 0;
      let bestFallbackK: i32 = -1;
      let bestFallbackScore: f64 = -1.0;

      for (let k: i32 = 0; k < p; k++) {
        const prob: f64 = (<f64>load<i32>(inclCountPtr + (<usize>k << 2))) * invBags;
        store<f32>(sindyInclusionPtr + (<usize>(k * dim + d) << 2), <f32>prob);
        const keep: bool = prob >= minProbF64 && load<i32>(fullMaskPtr + (<usize>k << 2)) != 0;
        store<i32>(activeMaskPtr + (<usize>k << 2), keep ? 1 : 0);
        if (keep) survivors += 1;

        const score = prob + 0.01 * Math.abs(load<f64>(xiColPtr + (<usize>k << 3)));
        if (load<i32>(fullMaskPtr + (<usize>k << 2)) != 0 && score > bestFallbackScore) {
          bestFallbackScore = score;
          bestFallbackK = k;
        }
      }

      if (survivors == 0 && bestFallbackK >= 0) {
        store<i32>(activeMaskPtr + (<usize>bestFallbackK << 2), 1);
      }
    } else {
      for (let k: i32 = 0; k < p; k++) {
        const isAct = load<i32>(fullMaskPtr + (<usize>k << 2)) != 0;
        store<f32>(sindyInclusionPtr + (<usize>(k * dim + d) << 2), isAct ? 1.0 : 0.0);
        store<i32>(activeMaskPtr + (<usize>k << 2), isAct ? 1 : 0);
      }
    }

    // Construir lista final de índices activos tras Ensemble-SINDy
    let finalActive: i32 = 0;
    for (let k: i32 = 0; k < p; k++) {
      if (load<i32>(activeMaskPtr + (<usize>k << 2)) != 0) {
        store<i32>(activeIndicesPtr + (<usize>finalActive << 2), k);
        finalActive += 1;
      }
    }

    // 3) Poda estadística BIC en modo Weak-Form para descartar términos residuales redundantes
    if (useWeakForm && finalActive > 1) {
      const mEffDiv = (<f64>hUse) * 0.5;
      const mEffRaw = (<f64>m) / (mEffDiv > 2.0 ? mEffDiv : 2.0);
      const mEff = mEffRaw > 8.0 ? mEffRaw : 8.0;
      const logMEff = Math.log(mEff);
      const invM: f64 = 1.0 / <f64>m;

      while (finalActive > 1) {
        const curSsr = solveSubsetAndEvalSsr(
          gramPtr,
          rhsPtr,
          thetaPtr,
          dXPtr,
          subAPtr,
          subBPtr,
          subXPtr,
          activeIndicesPtr,
          finalActive,
          m,
          p,
          dim,
          d,
          1e-8
        );
        if (curSsr < 0.0) break;

        const curMse = curSsr * invM;
        let bestBic = mEff * Math.log(curMse > 1e-12 ? curMse : 1e-12) + (<f64>finalActive) * logMEff;
        let bestDropPos: i32 = -1;

        for (let pos: i32 = 0; pos < finalActive; pos++) {
          let tLen: i32 = 0;
          for (let j: i32 = 0; j < finalActive; j++) {
            if (j != pos) {
              store<i32>(trialIndicesPtr + (<usize>tLen << 2), load<i32>(activeIndicesPtr + (<usize>j << 2)));
              tLen += 1;
            }
          }
          const trialSsr = solveSubsetAndEvalSsr(
            gramPtr,
            rhsPtr,
            thetaPtr,
            dXPtr,
            subAPtr,
            subBPtr,
            subXPtr,
            trialIndicesPtr,
            tLen,
            m,
            p,
            dim,
            d,
            1e-8
          );
          if (trialSsr >= 0.0) {
            const trialMse = trialSsr * invM;
            const trialBic =
              mEff * Math.log(trialMse > 1e-12 ? trialMse : 1e-12) + (<f64>tLen) * logMEff;
            if (trialBic < bestBic) {
              bestBic = trialBic;
              bestDropPos = pos;
            }
          }
        }

        if (bestDropPos >= 0) {
          for (let j: i32 = bestDropPos; j < finalActive - 1; j++) {
            store<i32>(
              activeIndicesPtr + (<usize>j << 2),
              load<i32>(activeIndicesPtr + (<usize>(j + 1) << 2))
            );
          }
          finalActive -= 1;
        } else {
          break;
        }
      }
    }

    // Reajuste final sin sesgo ridge fuerte sobre el soporte activo depurado
    memory.fill(xiColPtr, 0, (<usize>p) << 3);
    if (finalActive > 0) {
      const ssr = solveSubsetAndEvalSsr(
        gramPtr,
        rhsPtr,
        thetaPtr,
        dXPtr,
        subAPtr,
        subBPtr,
        subXPtr,
        activeIndicesPtr,
        finalActive,
        m,
        p,
        dim,
        d,
        1e-8
      );
      if (ssr >= 0.0) {
        for (let i: i32 = 0; i < finalActive; i++) {
          const origK = load<i32>(activeIndicesPtr + (<usize>i << 2));
          store<f64>(xiColPtr + (<usize>origK << 3), load<f64>(subXPtr + (<usize>i << 3)));
        }
      }
    }

    // Guardar en matriz persistente Xi [p x dim] y calcular R^2
    for (let k: i32 = 0; k < p; k++) {
      const val = load<f64>(xiColPtr + (<usize>k << 3));
      store<f32>(sindyXiPtr + (<usize>(k * dim + d) << 2), <f32>val);
      if (Math.abs(val) > 0.0) activeTotal += 1;
    }

    let meanY: f64 = 0.0;
    for (let r: i32 = 0; r < m; r++) {
      meanY += load<f64>(dXPtr + (<usize>(r * dim + d) << 3));
    }
    meanY /= <f64>m;

    let ssRes: f64 = 0.0;
    let ssTot: f64 = 0.0;
    for (let r: i32 = 0; r < m; r++) {
      const tRow = thetaPtr + (<usize>(r * p) << 3);
      let pred: f64 = 0.0;
      for (let k: i32 = 0; k < p; k++) {
        pred += load<f64>(tRow + (<usize>k << 3)) * load<f64>(xiColPtr + (<usize>k << 3));
      }
      const target = load<f64>(dXPtr + (<usize>(r * dim + d) << 3));
      const err = target - pred;
      const dev = target - meanY;
      ssRes += err * err;
      ssTot += dev * dev;
    }

    const r2: f64 = ssTot > 1e-12 ? 1.0 - ssRes / ssTot : 1.0;
    store<f32>(sindyR2Ptr + (<usize>d << 2), <f32>r2);
    totalR2 += r2;
    totalDerivSqErr += ssRes / <f64>m;
  }

  sindyActiveTermsCount = activeTotal;
  sindyLastR2Mean = <f32>(totalR2 / <f64>dim);
  sindyLastDerivMse = <f32>(totalDerivSqErr / <f64>dim);

  restoreScratch(mark);
  return activeTotal;
}

/**
 * Wrapper retrocompatible: activa automáticamente Ensemble-SINDy (umbral 60%) cuando `smoothPasses >= 2`.
 */
export function fitSindyModel(
  samples: i32,
  dim: i32,
  dt: f32,
  polyOrder: i32,
  includeTrig: bool,
  threshold: f32,
  ridgeAlpha: f32,
  stlsqIters: i32,
  smoothPasses: i32
): i32 {
  const autoMinProb: f32 = smoothPasses >= 2 ? 0.6 : 0.0;
  return fitSindyEnsembleModel(
    samples,
    dim,
    dt,
    polyOrder,
    includeTrig,
    threshold,
    ridgeAlpha,
    stlsqIters,
    smoothPasses,
    autoMinProb
  );
}

@inline
function evalDiscoveredRhs(
  statePtr: usize,
  dim: i32,
  polyOrder: i32,
  includeTrig: bool,
  p: i32,
  outRhsPtr: usize
): void {
  evalLibraryRow(statePtr, dim, polyOrder, includeTrig, TERM_VALS_PTR);
  for (let d: i32 = 0; d < dim; d++) {
    let acc: f64 = 0.0;
    for (let k: i32 = 0; k < p; k++) {
      const coef = <f64>load<f32>(sindyXiPtr + (<usize>(k * dim + d) << 2));
      if (coef != 0.0) {
        acc += load<f64>(TERM_VALS_PTR + (<usize>k << 3)) * coef;
      }
    }
    store<f64>(outRhsPtr + (<usize>d << 3), acc);
  }
}

/**
 * Integra la EDO descubierta en `sindyXiPtr` mediante RK4 de 4.º orden
 * desde el primer punto de `sindyTrajPtr`, escribiendo `samples` puntos en `sindySimPtr`.
 */
export function simulateSindyRK4(
  samples: i32,
  dim: i32,
  dt: f32,
  polyOrder: i32,
  includeTrig: bool
): void {
  ensureSindyBuffers();
  if (samples < 2 || dim < 2 || dim > MAX_SINDY_VARS) return;

  const n = samples > MAX_SINDY_SAMPLES ? MAX_SINDY_SAMPLES : samples;
  const p = sindyLibrarySize > 0 ? sindyLibrarySize : computeLibrarySize(dim, polyOrder, includeTrig);
  const dt64: f64 = <f64>dt;
  const halfDt: f64 = 0.5 * dt64;
  const sixthDt: f64 = dt64 / 6.0;

  for (let d: i32 = 0; d < dim; d++) {
    const v0: f64 = sindyHasDenoisedX0
      ? load<f64>(SINDY_X0_PTR + (<usize>d << 3))
      : <f64>load<f32>(sindyTrajPtr + (<usize>d << 2));
    store<f32>(sindySimPtr + (<usize>d << 2), <f32>v0);
    store<f64>(STATE_TMP_PTR + (<usize>d << 3), v0);
  }

  for (let i: i32 = 1; i < n; i++) {
    evalDiscoveredRhs(STATE_TMP_PTR, dim, polyOrder, includeTrig, p, RK_K1_PTR);

    for (let d: i32 = 0; d < dim; d++) {
      const off = <usize>d << 3;
      store<f64>(RK_ARG_PTR + off, load<f64>(STATE_TMP_PTR + off) + halfDt * load<f64>(RK_K1_PTR + off));
    }
    evalDiscoveredRhs(RK_ARG_PTR, dim, polyOrder, includeTrig, p, RK_K2_PTR);

    for (let d: i32 = 0; d < dim; d++) {
      const off = <usize>d << 3;
      store<f64>(RK_ARG_PTR + off, load<f64>(STATE_TMP_PTR + off) + halfDt * load<f64>(RK_K2_PTR + off));
    }
    evalDiscoveredRhs(RK_ARG_PTR, dim, polyOrder, includeTrig, p, RK_K3_PTR);

    for (let d: i32 = 0; d < dim; d++) {
      const off = <usize>d << 3;
      store<f64>(RK_ARG_PTR + off, load<f64>(STATE_TMP_PTR + off) + dt64 * load<f64>(RK_K3_PTR + off));
    }
    evalDiscoveredRhs(RK_ARG_PTR, dim, polyOrder, includeTrig, p, RK_K4_PTR);

    for (let d: i32 = 0; d < dim; d++) {
      const off = <usize>d << 3;
      let nextVal =
        load<f64>(STATE_TMP_PTR + off) +
        sixthDt *
          (load<f64>(RK_K1_PTR + off) +
            2.0 * load<f64>(RK_K2_PTR + off) +
            2.0 * load<f64>(RK_K3_PTR + off) +
            load<f64>(RK_K4_PTR + off));

      if (!isFinite(nextVal) || nextVal > 1e4) nextVal = 1e4;
      else if (nextVal < -1e4) nextVal = -1e4;

      store<f64>(STATE_TMP_PTR + off, nextVal);
      store<f32>(sindySimPtr + (<usize>(i * dim + d) << 2), <f32>nextVal);
    }
  }
}
