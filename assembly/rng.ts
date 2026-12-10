// ============================================================================
// rng.ts — PRNG determinista XorShift32, Box-Muller e inicialización adaptada
// ============================================================================

let rngState: u32 = 0x12345678;

export function seedRng(seed: u32): void {
  rngState = seed == 0 ? 0x9E3779B9 : seed;
}

@inline
export function nextU32(): u32 {
  let x = rngState;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  rngState = x;
  return x;
}

@inline
export function nextF32(): f32 {
  return (<f32>(nextU32() >>> 8) + 1.0) / 16777217.0;
}

@inline
export function nextNormalF32(): f32 {
  const u1 = nextF32();
  const u2 = nextF32();
  const mag = Mathf.sqrt(-2.0 * Mathf.log(u1));
  return mag * Mathf.cos(6.28318530718 * u2);
}

/**
 * Inicialización calibrada por función de activación y capa:
 * - ReLU / SiLU: He normal
 * - Tanh: Glorot con ganancia 5/3 (y mayor ancho de banda en entradas 1D/2D)
 * - Sigmoid: ganancia 2.2x para evitar saturación y gradientes desvanecidos
 * - Sesgos iniciales distribuidos en la primera capa oculta para romper simetría
 */
export function initLayerParams(
  wPtr: usize,
  bPtr: usize,
  fanIn: i32,
  fanOut: i32,
  actKind: i32,
  isFirstLayer: bool,
  isLastLayer: bool
): void {
  const count = fanIn * fanOut;
  let std: f32 = Mathf.sqrt(2.0 / <f32>(fanIn + fanOut));

  if (!isLastLayer) {
    if (actKind == 1 || actKind == 4) {
      // ACT_RELU o ACT_SILU
      std = Mathf.sqrt(2.0 / <f32>fanIn);
    } else if (actKind == 2) {
      // ACT_TANH (ganancia 5/3)
      std = <f32>1.6667 * Mathf.sqrt(2.0 / <f32>(fanIn + fanOut));
    } else if (actKind == 3) {
      // ACT_SIGMOID
      std = <f32>2.4 * Mathf.sqrt(2.0 / <f32>(fanIn + fanOut));
    }

    // Para entradas de baja dimensión (ej. 1D regresión de señales, 2D espiral),
    // aumentar diversidad espectral inicial evita puntos silla simétricos.
    if (isFirstLayer && fanIn <= 2) {
      const minBand: f32 = actKind == 3 ? <f32>1.8 : <f32>1.15;
      if (std < minBand) std = minBand;
    }
  }

  for (let i: i32 = 0; i < count; i++) {
    store<f32>(wPtr + (<usize>i << 2), nextNormalF32() * std);
  }

  if (!isLastLayer && isFirstLayer && fanIn <= 2) {
    for (let j: i32 = 0; j < fanOut; j++) {
      // Distribución uniforme en [-0.75, +0.75] para diversificar puntos de inflexión
      const b = (nextF32() - <f32>0.5) * <f32>1.5;
      store<f32>(bPtr + (<usize>j << 2), b);
    }
  } else {
    memory.fill(bPtr, 0, (<usize>fanOut) << 2);
  }
}
