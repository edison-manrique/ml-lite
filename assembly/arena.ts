// ============================================================================
// arena.ts — Zero-Alloc Dual-Region Bump-Pointer Arena on WASM Linear Memory
// ============================================================================
// Diseñado para compilación con `--runtime stub` (sin Garbage Collector).
// Toda la memoria se gestiona mediante punteros `usize` alineados a 16 bytes:
//   [Static Data] -> [Persistent Arena (Pesos, Adam, I/O)] -> [Scratchpad Arena]
// El Scratchpad usa checkpoints O(1) (`saveScratch` / `restoreScratch`) para
// garantizar 0 bytes asignados en el heap por cada iteración de entrenamiento.

const ALIGNMENT: usize = 16;
const PERSISTENT_CAPACITY: usize = 2 * 1024 * 1024; // 2 MiB para modelos, AdamW y buffers I/O

@inline
function alignUp(value: usize): usize {
  return (value + (ALIGNMENT - 1)) & ~(ALIGNMENT - 1);
}

// Estado estático del asignador (cero objetos en el heap)
let initialized: bool = false;
let persistentBase: usize = 0;
let persistentPtr: usize = 0;
let persistentLimit: usize = 0;
let persistentAllocs: u32 = 0;

let scratchBase: usize = 0;
let scratchPtr: usize = 0;
let scratchLimit: usize = 0;
let scratchPeak: usize = 0;
let scratchAllocs: u64 = 0;

/**
 * Inicializa las regiones de memoria lineal a partir de `__heap_base`.
 * Garantiza páginas suficientes vía `memory.grow` sólo una vez al inicio.
 */
export function initArena(): void {
  if (initialized) return;

  persistentBase = alignUp(__heap_base);
  persistentPtr = persistentBase;
  persistentLimit = persistentBase + PERSISTENT_CAPACITY;

  scratchBase = alignUp(persistentLimit);
  scratchPtr = scratchBase;

  const minTotalBytes: usize = scratchBase + 4 * 1024 * 1024; // 4 MiB de scratchpad
  let currentBytes: usize = (<usize>memory.size()) << 16;
  if (currentBytes < minTotalBytes) {
    const neededPages: i32 = <i32>((minTotalBytes - currentBytes + 65535) >> 16);
    memory.grow(neededPages);
    currentBytes = (<usize>memory.size()) << 16;
  }

  scratchLimit = currentBytes;
  scratchPeak = scratchBase;
  initialized = true;
}

/**
 * Reinicia ambas arenas (útil al reconstruir una nueva red neuronal).
 */
export function resetAllArenas(): void {
  initArena();
  persistentPtr = persistentBase;
  persistentAllocs = 0;
  scratchPtr = scratchBase;
  scratchPeak = scratchBase;
  scratchAllocs = 0;
}

/**
 * Asigna `bytes` en la Arena Persistente (pesos, sesgos, momentos Adam, buffers I/O).
 */
@inline
export function allocPersistentBytes(bytes: usize): usize {
  initArena();
  const alignedPtr = alignUp(persistentPtr);
  const nextPtr = alignedPtr + alignUp(bytes);
  if (nextPtr > persistentLimit) {
    abort("PersistentArena OOM");
  }
  persistentPtr = nextPtr;
  persistentAllocs += 1;
  return alignedPtr;
}

@inline
export function allocPersistentF32(count: i32): usize {
  const ptr = allocPersistentBytes((<usize>count) << 2);
  memory.fill(ptr, 0, (<usize>count) << 2);
  return ptr;
}

@inline
export function allocPersistentI32(count: i32): usize {
  const ptr = allocPersistentBytes((<usize>count) << 2);
  memory.fill(ptr, 0, (<usize>count) << 2);
  return ptr;
}

/**
 * Guarda el puntero actual del Scratchpad en un registro `usize` (O(1)).
 */
@inline
export function saveScratch(): usize {
  return scratchPtr;
}

/**
 * Restaura el Scratchpad a un checkpoint previo (O(1), sin fragmentación).
 */
@inline
export function restoreScratch(marker: usize): void {
  if (marker >= scratchBase && marker <= scratchLimit) {
    scratchPtr = marker;
  }
}

/**
 * Reinicia por completo el Scratchpad al inicio de un paso.
 */
@inline
export function resetScratch(): void {
  initArena();
  scratchPtr = scratchBase;
}

/**
 * Asigna `count` floats f32 en el Scratchpad en tiempo O(1) (bump pointer).
 */
@inline
export function allocScratchF32(count: i32): usize {
  const bytes: usize = (<usize>count) << 2;
  const alignedPtr = alignUp(scratchPtr);
  const nextPtr = alignedPtr + alignUp(bytes);
  if (nextPtr > scratchLimit) {
    abort("ScratchArena OOM");
  }
  scratchPtr = nextPtr;
  if (nextPtr > scratchPeak) {
    scratchPeak = nextPtr;
  }
  scratchAllocs += 1;
  return alignedPtr;
}

/**
 * Asigna `count` floats f32 inicializados a cero en el Scratchpad.
 */
@inline
export function allocScratchZeroF32(count: i32): usize {
  const ptr = allocScratchF32(count);
  memory.fill(ptr, 0, (<usize>count) << 2);
  return ptr;
}

@inline
export function allocScratchI32(count: i32): usize {
  return allocScratchF32(count);
}

@inline
export function allocScratchF64(count: i32): usize {
  const bytes: usize = (<usize>count) << 3;
  const alignedPtr = alignUp(scratchPtr);
  const nextPtr = alignedPtr + alignUp(bytes);
  if (nextPtr > scratchLimit) {
    abort("ScratchArena OOM");
  }
  scratchPtr = nextPtr;
  if (nextPtr > scratchPeak) {
    scratchPeak = nextPtr;
  }
  scratchAllocs += 1;
  return alignedPtr;
}

// --- Telemetría real de memoria lineal ---

export function getPersistentBase(): usize {
  initArena();
  return persistentBase;
}

export function getPersistentUsedBytes(): usize {
  initArena();
  return persistentPtr - persistentBase;
}

export function getPersistentCapacityBytes(): usize {
  initArena();
  return PERSISTENT_CAPACITY;
}

export function getScratchBase(): usize {
  initArena();
  return scratchBase;
}

export function getScratchUsedBytes(): usize {
  initArena();
  return scratchPtr - scratchBase;
}

export function getScratchPeakBytes(): usize {
  initArena();
  return scratchPeak - scratchBase;
}

export function getScratchCapacityBytes(): usize {
  initArena();
  return scratchLimit - scratchBase;
}

export function getTotalLinearBytes(): usize {
  initArena();
  return (<usize>memory.size()) << 16;
}

export function getPersistentAllocCount(): u32 {
  return persistentAllocs;
}

export function getScratchAllocCount(): u32 {
  return <u32>scratchAllocs;
}
