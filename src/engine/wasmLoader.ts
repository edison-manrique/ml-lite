import type { WasmEngineExports } from './types';

export interface WasmInstanceHandle {
  exports: WasmEngineExports;
  f32View(): Float32Array;
  i32View(): Int32Array;
}

let cachedHandlePromise: Promise<WasmInstanceHandle> | null = null;

function createImports(getMemory: () => WebAssembly.Memory | null): WebAssembly.Imports {
  return {
    env: {
      abort(msgPtr: number, filePtr: number, line: number, col: number): never {
        const mem = getMemory();
        let detail = `line ${line}:${col}`;
        if (mem && msgPtr > 0) {
          const u16 = new Uint16Array(mem.buffer);
          const idx = msgPtr >>> 1;
          const lenBytes = u16[idx - 2] ?? 0;
          const chars: string[] = [];
          const count = Math.min(lenBytes >>> 1, 128);
          for (let i = 0; i < count; i++) {
            chars.push(String.fromCharCode(u16[idx + i]));
          }
          if (chars.length > 0) {
            detail = `${chars.join('')} (${filePtr}:${line}:${col})`;
          }
        }
        throw new Error(`ArenaWASM Abort: ${detail}`);
      },
    },
  };
}

const DEFAULT_WASM_URL = `${import.meta.env.BASE_URL}ai-engine.wasm`;

/**
 * Carga e instancia `public/ai-engine.wasm` una sola vez y mantiene vistas
 * TypedArray sin copias sobre la memoria lineal WebAssembly.
 */
export function loadWasmEngine(wasmUrl = DEFAULT_WASM_URL): Promise<WasmInstanceHandle> {
  if (cachedHandlePromise) {
    return cachedHandlePromise;
  }

  cachedHandlePromise = (async () => {
    let memRef: WebAssembly.Memory | null = null;
    const imports = createImports(() => memRef);

    let instantiated: WebAssembly.WebAssemblyInstantiatedSource;
    if (typeof WebAssembly.instantiateStreaming === 'function') {
      try {
        instantiated = await WebAssembly.instantiateStreaming(fetch(wasmUrl), imports);
      } catch {
        const res = await fetch(wasmUrl);
        if (!res.ok) {
          throw new Error(`No se pudo cargar ${wasmUrl} (${res.status})`);
        }
        const bytes = await res.arrayBuffer();
        instantiated = await WebAssembly.instantiate(bytes, imports);
      }
    } else {
      const res = await fetch(wasmUrl);
      if (!res.ok) {
        throw new Error(`No se pudo cargar ${wasmUrl} (${res.status})`);
      }
      const bytes = await res.arrayBuffer();
      instantiated = await WebAssembly.instantiate(bytes, imports);
    }

    const exports = instantiated.instance.exports as WasmEngineExports;
    memRef = exports.memory;
    exports.initArena();
    exports.bootstrapBuffers();

    let lastBuffer: ArrayBuffer | null = null;
    let cachedF32 = new Float32Array(exports.memory.buffer);
    let cachedI32 = new Int32Array(exports.memory.buffer);
    lastBuffer = exports.memory.buffer;

    const refreshIfGrown = (): void => {
      if (exports.memory.buffer !== lastBuffer) {
        lastBuffer = exports.memory.buffer;
        cachedF32 = new Float32Array(lastBuffer);
        cachedI32 = new Int32Array(lastBuffer);
      }
    };

    return {
      exports,
      f32View(): Float32Array {
        refreshIfGrown();
        return cachedF32;
      },
      i32View(): Int32Array {
        refreshIfGrown();
        return cachedI32;
      },
    };
  })();

  return cachedHandlePromise;
}
