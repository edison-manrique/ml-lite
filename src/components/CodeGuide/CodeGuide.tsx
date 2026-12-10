import { createSignal, type Component } from 'solid-js';
import styles from '../../styles/CodeGuide.module.css';

type CodeSection = 'arena' | 'engine' | 'sindy' | 'logistics' | 'solid';

const SNIPPETS: Record<CodeSection, { title: string; path: string; code: string }> = {
  arena: {
    title: '01. Arena Zero-Alloc en AssemblyScript',
    path: 'assembly/arena.ts',
    code: `// Asignador bump-pointer sin Garbage Collector (--runtime stub)
const ALIGNMENT: usize = 16;

export function saveScratch(): usize {
  return scratchPtr;
}

export function restoreScratch(marker: usize): void {
  if (marker >= scratchBase && marker <= scratchLimit) {
    scratchPtr = marker; // Liberación O(1) de todas las activaciones
  }
}

export function allocScratchF32(count: i32): usize {
  const bytes: usize = (<usize>count) << 2;
  const alignedPtr = (scratchPtr + 15) & ~15;
  const nextPtr = alignedPtr + ((bytes + 15) & ~15);
  if (nextPtr > scratchLimit) abort("ScratchArena OOM");
  scratchPtr = nextPtr;
  return alignedPtr;
}`,
  },
  engine: {
    title: '02. Paso Forward/Backward sin asignaciones',
    path: 'assembly/nn.ts',
    code: `export function trainStep(learningRate: f32): f32 {
  const mark = saveScratch(); // Checkpoint en registro CPU

  // Todas las matrices Z, A, dZ y dA viven en el Scratchpad
  for (let l: i32 = 0; l < numLayers; l++) {
    const zPtr = allocScratchF32(bs * outD);
    matmul(actPtrs[l], layerWPtr[l], zPtr, bs, inD, outD);
    addBiasInPlace(zPtr, layerBPtr[l], bs, outD);
  }

  // Retropropagación + actualización Adam in-place en Arena Persistente
  // ...
  restoreScratch(mark); // 0 bytes retenidos al retornar
  return loss;
}`,
  },
  sindy: {
    title: '03. Descubrimiento SINDy (STLSQ f64) + RK4 Zero-Alloc',
    path: 'assembly/sindy.ts',
    code: `export function fitSindyModel(
  samples: i32, dim: i32, dt: f32,
  polyOrder: i32, includeTrig: bool, threshold: f32, ...
): i32 {
  const mark = saveScratch();
  // Derivadas de 4º orden + Biblioteca Θ(X) + STLSQ en doble precisión
  const xSmoothPtr = allocScratchF64(samples * dim);
  const thetaPtr   = allocScratchF64(rows * libSize);
  const ataPtr     = allocScratchF64(libSize * libSize);

  // Eliminación Gauss-Jordan con pivoteo parcial y umbralado secuencial
  // ...
  restoreScratch(mark); // 0 bytes retenidos al finalizar
  return activeTerms;
}`,
  },
  logistics: {
    title: '03. Slotting y Auditoría de Almacén en Tiempo Real',
    path: 'src/components/Examples/LogisticsLab.tsx',
    code: `// Clasificación ABC de SKU (5 variables -> Zona A / B / C) con SiLU + AdamW
engine.buildModel([5, 24, 16, 3], ActivationKind.SiLU, TaskKind.Classification);
engine.loadClassificationBatch(slottingDs.inputs, slottingDs.labels, 240);

// Mini-batch con barajado Fisher-Yates Zero-Alloc en Scratchpad
engine.trainMiniBatch(16, 24, 0.014, 1e-4);

// Auditoría de báscula en muelle (MSE por muestra sin copias)
const errors = engine.evaluateSampleErrors(auditBatch, 8);
if (errors[0] > 0.06) flagAnomaly('Discrepancia de peso/picking');`,
  },
  solid: {
    title: '04. Puente Zero-Copy en TypeScript & SolidJS',
    path: 'src/engine/aiEngine.ts',
    code: `const engine = await ArenaAIEngine.create('/ai-engine.wasm');

// Configurar topología [2 -> 24 -> 24 -> 2] en memoria persistente
engine.buildModel([2, 24, 24, 2], ActivationKind.Tanh, TaskKind.Classification);

// Copiar lote una sola vez al buffer de staging WASM
engine.loadClassificationBatch(inputs, labels, samples);

// Ejecutar 100 épocas dentro de WASM sin cruzar la frontera JS
const stats = engine.trainEpochs(100, 0.025);

// Vista Float32Array directa sobre memory.buffer (sin serialización)
const grid = engine.predictGrid2D(-1.15, 1.15, -1.15, 1.15, 44);`,
  },
};

export const CodeGuide: Component = () => {
  const [selected, setSelected] = createSignal<CodeSection>('arena');

  return (
    <section class={styles.wrapper}>
      <div class={styles.card}>
        <div class={styles.header}>
          <div>
            <h2 class={styles.title}>Arquitectura Modular & Ejemplos de Integración</h2>
            <p class={styles.subtitle}>
              Separación estricta entre kernels numéricos WASM, puente TypedArray y señales granulares de SolidJS
            </p>
          </div>
          <div class={styles.tabs} role="tablist" aria-label="Módulos de código">
            <button
              type="button"
              role="tab"
              aria-selected={selected() === 'arena'}
              class={`${styles.tabBtn} ${selected() === 'arena' ? styles.tabBtnActive : ''}`}
              onClick={() => setSelected('arena')}
            >
              arena.ts
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={selected() === 'engine'}
              class={`${styles.tabBtn} ${selected() === 'engine' ? styles.tabBtnActive : ''}`}
              onClick={() => setSelected('engine')}
            >
              nn.ts
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={selected() === 'sindy'}
              class={`${styles.tabBtn} ${selected() === 'sindy' ? styles.tabBtnActive : ''}`}
              onClick={() => setSelected('sindy')}
            >
              sindy.ts
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={selected() === 'logistics'}
              class={`${styles.tabBtn} ${selected() === 'logistics' ? styles.tabBtnActive : ''}`}
              onClick={() => setSelected('logistics')}
            >
              Logística
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={selected() === 'solid'}
              class={`${styles.tabBtn} ${selected() === 'solid' ? styles.tabBtnActive : ''}`}
              onClick={() => setSelected('solid')}
            >
              SolidJS + TS
            </button>
          </div>
        </div>

        <div class={styles.codeBlockWrap}>
          <div class={styles.codeMeta}>
            <span class={styles.codeTitle}>{SNIPPETS[selected()].title}</span>
            <span class={`${styles.codePath} tabular`}>{SNIPPETS[selected()].path}</span>
          </div>
          <pre class={styles.pre}>
            <code>{SNIPPETS[selected()].code}</code>
          </pre>
        </div>

        <div class={styles.specTableWrap}>
          <h3 class={styles.tableHeading}>Estructura Modular del Proyecto</h3>
          <table class={styles.table}>
            <thead>
              <tr>
                <th>Módulo</th>
                <th>Responsabilidad</th>
                <th>Garantía de Rendimiento</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td class="tabular">assembly/arena.ts</td>
                <td>Asignador dual Persistente / Scratchpad sobre memoria lineal</td>
                <td>Alineación 16 B · Checkpoints O(1) · Sin GC</td>
              </tr>
              <tr>
                <td class="tabular">assembly/tensor.ts</td>
                <td>Multiplicación 4x unrolled, SiLU, AdamW y error MSE por fila</td>
                <td>Cero buffers temporales en heap</td>
              </tr>
              <tr>
                <td class="tabular">assembly/sindy.ts</td>
                <td>Derivadas 4º orden, matriz Θ(X), STLSQ f64 y simulador RK4</td>
                <td>Resolución Gauss-Jordan en Scratchpad f64</td>
              </tr>
              <tr>
                <td class="tabular">src/engine/wasmLoader.ts</td>
                <td>Instanciación streaming y caché de vistas Float32Array / Int32Array</td>
                <td>Lectura directa sobre memory.buffer</td>
              </tr>
              <tr>
                <td class="tabular">src/state/engineStore.ts</td>
                <td>Estado reactivo fino con señales de SolidJS</td>
                <td>Sin Virtual DOM ni re-renderizados completos</td>
              </tr>
              <tr>
                <td class="tabular">src/styles/**/*.css</td>
                <td>Estilos encapsulados con cero librerías externas</td>
                <td>Bundle mínimo sin runtime CSS-in-JS</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
};
