# ArenaWASM — Motor de IA Zero-Alloc en AssemblyScript & SolidJS

Motor de redes neuronales en **AssemblyScript** compilado a **WebAssembly** con asignador de memoria lineal **Zero-Alloc** (`assembly/arena.ts` bajo `--runtime stub`, sin Garbage Collector) y frontend modular de alto rendimiento en **SolidJS** (`.tsx`, `.ts` y `*.module.css`), sin React ni librerías externas de interfaz.

---

## Características principales

- **Arena Dual Zero-Alloc (`assembly/arena.ts`)**:
  - **Arena Persistente (2 MiB)**: almacena pesos, sesgos, momentos del optimizador AdamW y buffers de intercambio I/O alineados a 16 bytes.
  - **Arena Scratchpad (4 MiB)**: reserva activaciones, gradientes e índices de mini-batch mediante puntero incremental (*bump-pointer*) $O(1)$ con checkpoints `saveScratch()` / `restoreScratch()`, devolviendo **0 bytes retenidos** tras cada iteración.
- **Kernels ML optimizados (`assembly/tensor.ts`, `assembly/nn.ts`)**:
  - Multiplicación matricial `i-k-j` y transpuestas fusionadas (`matmulTransposedA`, `matmulTransposedB`) con **desenrollado 4x**.
  - Activaciones `Tanh`, `LeakyReLU`, `Sigmoid` y `SiLU / Swish` con ramificación fuera del bucle y desenrollado `4x`, además de omisión directa (*zero-copy*) cuando la capa de salida es lineal (`ACT_LINEAR`).
  - Optimizador **AdamW** in-place **desenrollado 4x** con constantes precalculadas, decaimiento de pesos desacoplado y recorte de gradiente.
  - Entrenamiento **Mini-Batch** con barajado determinista Fisher-Yates en Scratchpad (`trainMiniBatchEpochs`).
  - Cálculo de error MSE por muestra (`evaluateReconstructionErrors`) para detección de anomalías en lotes de hasta **1,024 operaciones**.
  - **Inicialización calibrada por activación (`assembly/rng.ts`)**: ganancia Glorot ajustada (`1.67×` en Tanh, `2.4×` en Sigmoid) y ruptura de simetría espectral en la primera capa oculta para garantizar convergencia en espirales y regresión amortiguada.
- **ML Científico Ensemble-SINDy + Weak-Form + RK4 (`assembly/sindy.ts`)**:
  - Descubrimiento disperso de ecuaciones diferenciales ordinarias ($\dot{X} = \Theta(X)\Xi$) mediante **STLSQ** (*Sequential Thresholded Least Squares*) + **Weak-Form Integral SINDy** + **Ensemble Bagging** (Leave-2-Blocks-Out en matriz de Gram, probabilidades de inclusión $P_{\text{incl}}$ para podar términos espurios) + suavizado Savitzky-Golay `f64` (hasta `w=7`) y poda BIC para tolerar hasta **15–20% de ruido experimental**.
  - Biblioteca polinomial (grados 1–3), términos trigonométricos (`sin`, `cos`), integrador **Runge-Kutta de 4º orden (RK4)**, métrica **NRMSE RK4 %** e importación/exportación **CSV / JSON**.
- **Frontend modular en SolidJS puro**:
  - Reactividad granular basada en señales (`createSignal`, `createMemo`, `createEffect`) sin Virtual DOM.
  - Lectura directa sobre `memory.buffer` mediante vistas `Float32Array` / `Int32Array` sin copias ni serialización JSON.
  - Diseño adaptable *mobile-first* con barra inferior ergonómica para pulgar en pantallas táctiles ($\ge 44\text{px}$).

---

## Casos de uso incluidos

### 1. Logística y Almacén (`LogisticsLab`) — Listo para CSV Real
1. **Slotting ABC Inteligente**: clasifica SKUs entrantes o catálogos completos importados desde CSV (hasta 1,024 SKUs) en **Zona A**, **Zona B** o **Zona C**, mostrando resumen por zonas y exportación del plan asignado a CSV.
2. **Predicción de Demanda 7d y Punto de Reorden (ROP)**: estima demanda semanal, ROP y cantidad exacta de compra por SKU, con importación de inventario real, conteo de SKUs bajo riesgo y exportación de órdenes de reposición CSV.
3. **Auditoría de Báscula y Picking (Detección de Anomalías)**: Autoencoder `[5 → 10 → 2 → 10 → 5]` entrenado solo con lecturas nominales para auditar lotes reales CSV de muelle/báscula y exportar el reporte MSE.

### 2. Juegos y Conducción Universal (`GamesLab`)
- Tres entornos interactivos donde el motor WASM aprende desde cero mediante mini-batches y *Experience Replay* sin asignar memoria fuera de la Arena:
  1. **Michi (Tic-Tac-Toe)**: Red **Q-Network `[27 → 96 → 64 → 9]`** (`SiLU`) con aumento rotacional $D_4$, deduplicación de estados posteriores, respaldo Bellman Minimax-TD ($\gamma = 0.65$) y entrenamiento **asíncrono por bloques** para no congelar la interfaz mientras prioriza el remate inmediato (+1.00) sobre defender.
  2. **Piedra, Papel o Tijera**: Predictor secuencial **`[12 → 24 → 16 → 3]`** que observa el historial reciente para anticipar y contraatacar al jugador humano o bots con patrones (*Cíclico*, *Win-Stay Lose-Shift*, *Sesgado*).
  3. **Piloto Universal LiDAR en Pistas Aleatorias**: Agente **`[8 → 40 → 24 → 2]`** conectado a **7 haces LiDAR egocéntricos** y velocidad, entrenado con circuitos aleatorios procedurales y aumento espejo izquierda/derecha para generalizar *Zero-Shot* a cualquier pista nueva sin reentrenar.

### 3. Micro-IA Tokenizada BPE + Q&A (`MicroLlmLab`)
- Página dedicada para entrenar un micro-modelo conversacional local en WebAssembly (`[64 → 96 → 48 → N]`):
  - **Tokenización BPE (*Byte-Pair Encoding*)**: aprende fusiones de subpalabras en vivo, muestra los IDs tokenizados de cada pregunta y su ratio de compresión.
  - **Cargar Lista de Entrenamiento**: importación de listas **CSV / TSV / TXT / JSON** (con plantillas descargables y modo reemplazo o combinación), además de corpus preconfigurados (*Sistema ArenaWASM* y *Soporte de Almacén*).
  - **Descargar y Cargar Modelo Completo (`.json`)**: exporta e importa directamente los pesos/sesgos WASM, vocabulario y fusiones BPE junto con el corpus aprendido para reutilizar modelos sin reentrenar.
  - **Lista de Conocimiento y Aprendizaje**: panel buscable que indica por cada tema su estado (*Aprendido* / *Pendiente*), **qué sabe** exactamente y preguntas clicables de **qué le puedes preguntar**, permitiendo añadir nuevas variaciones o enseñar temas nuevos.

### 4. Científico ML y Almacén — Ensemble-SINDy (`SindyLab`)
- Descubrimiento simbólico de dinámicas reales de almacén, sistemas clásicos o **series temporales importadas por CSV** (con probabilidades de inclusión $P(\text{incl.})$ para eliminar espurios con hasta **20% de ruido**, plantilla descargable, curvas RK4 a CSV y ecuaciones en JSON):
  - **Almacén y Logística**:
    - **Efecto Látigo (Stock vs Reposición)** (`S, R`, acoplamiento no lineal $-0.28\cdot S\cdot R$)
    - **Cámara de Frío (Térmica y Compresor)** (`T, P`, infiltración en muelle y acoplamiento $T\cdot P$)
    - **Congestión Sorter / Pasillo AGV** (`q, v`, saturación cúbica $-0.90\cdot q^2\cdot v$)
  - **Científico Clásico**:
    - **Oscilador Armónico Amortiguado**, **Lotka–Volterra**, **Van der Pol** (orden 3) y **Atractor Caótico de Lorenz** (3D)

### 5. Benchmark de Rendimiento y Zero-Alloc (`BenchmarkLab`)
- Suite interactiva con medición real (`performance.now()`) en intensidades `1×`, `2×` y `4×` para medir de forma global o individual los 5 núcleos WASM: **MLP Full-Batch**, **Slotting Logístico Mini-Batch**, **Auditoría Autoencoder**, **Frontera 2D por Bloques (44×44)** y **SINDy 3D STLSQ + RK4**, auditando en vivo `0 B` fugados en Arena Persistente y Scratchpad.

### 6. Laboratorios de Redes Neuronales
- **Clasificación No Lineal 2D**: fronteras de decisión en tiempo real (Espiral Doble, XOR, Anillos Concéntricos) renderizadas desde WASM.
- **Regresión Continua**: aproximación de señales (`Onda Armónica`, `Escalón Suavizado`, `Oscilación Amortiguada`).
- **Autoencoder 8D → 2D → 8D**: proyección latente 2D y verificación de reconstrucción sin fugas de memoria.

---

## Estructura del proyecto

```text
├── assembly/                  # Código fuente AssemblyScript (compilado a WASM)
│   ├── arena.ts               # Asignador bump-pointer dual Persistente / Scratchpad (f32 + f64)
│   ├── rng.ts                 # PRNG XorShift32 e inicialización calibrada por activación
│   ├── tensor.ts              # Kernels f32 4x unrolled, SiLU, Softmax, MSE, AdamW
│   ├── nn.ts                  # Motor MLP, Mini-Batch, Grid 2D y errores por muestra
│   ├── sindy.ts               # Descubrimiento Ensemble-SINDy + Weak-Form + RK4 (f64)
│   ├── index.ts               # Exportaciones públicas del módulo WASM
│   └── tsconfig.json
├── public/
│   ├── ai-engine.wasm         # Binario WebAssembly compilado (--optimizeLevel 3)
│   ├── favicon.svg
│   └── robots.txt
├── src/
│   ├── engine/                # Puente TypeScript Zero-Copy, datasets, RL (gamesRl.ts) y Micro-IA (microLlm.ts)
│   ├── state/
│   │   └── engineStore.ts     # Estado reactivo con señales de SolidJS
│   ├── utils/
│   │   └── seo.ts             # Sincronización dinámica de meta tags y canonical
│   ├── components/            # Componentes TSX modulares sin CSS disperso
│   ├── styles/                # Todos los estilos globales, tokens y *.module.css
│   └── App.tsx
├── tests/                     # Suite ordenada de pruebas automatizadas (node --test)
│   ├── helpers/wasmHarness.mjs
│   ├── 01-arena.test.mjs      # Invariantes Zero-Alloc en MLP y SINDy
│   ├── 02-tensor-ml.test.mjs  # Kernels tensor, Grid 2D, Clasificación, Regresión y AE
│   ├── 03-logistics.test.mjs  # Casos reales de almacén (Slotting, Demanda, Auditoría)
│   ├── 04-sindy.test.mjs      # SINDy + RK4, Weak-Form y Ensemble-SINDy contra 18% de ruido
│   ├── 05-benchmark.test.mjs  # Pruebas de estrés y rendimiento Zero-Alloc
│   ├── 06-games-rl.test.mjs   # Michi Minimax-TD, Piedra-Papel-Tijera y Piloto LiDAR Zero-Shot
│   └── 07-micro-llm.test.mjs  # Tokenizador BPE y clasificador Q&A neuronal WASM en 64D
├── index.html                 # SEO, OpenGraph, Twitter Cards y JSON-LD Schema.org
├── package.json
└── vite.config.ts
```

---

## Instalación y scripts

```bash
# Instalar dependencias
npm install

# Compilar únicamente el motor AssemblyScript a public/ai-engine.wasm
npm run asbuild

# Compilar WASM y ejecutar toda la suite de pruebas (Arena, ML, Logística y SINDy)
npm test

# Compilar WASM y arrancar servidor de desarrollo en el puerto 3000
npm run dev

# Compilar WASM y generar bundle de producción en dist/
npm run build

# Verificar tipos TypeScript del frontend
npm run lint
```

## Despliegue en GitHub Pages (`ml-lite`)

El repositorio incluye el flujo `.github/workflows/deploy.yml`, que valida tipos (`npm run lint`), compila AssemblyScript y ejecuta las pruebas (`npm test`), construye el sitio con `VITE_BASE_PATH=/ml-lite/` (`npm run build`) y publica `./dist` en GitHub Pages al hacer `push` en `main` o `master` (o de forma manual con *Run workflow*). En GitHub, activa **Settings → Pages → Source: GitHub Actions**.

---

## Ejemplo rápido de uso en TypeScript

```ts
import { ArenaAIEngine } from './src/engine/aiEngine';
import { ActivationKind, TaskKind } from './src/engine/types';

const engine = await ArenaAIEngine.create('/ai-engine.wasm');

// Construir MLP en la Arena Persistente (5 entradas -> 24 -> 16 -> 3 zonas)
engine.buildModel([5, 24, 16, 3], ActivationKind.SiLU, TaskKind.Classification);

// Cargar lote en buffers de staging sin copias repetidas
engine.loadClassificationBatch(inputs, labels, sampleCount);

// Entrenar 20 épocas en mini-batches de 24 muestras con AdamW (weightDecay = 1e-4)
const stats = engine.trainMiniBatch(20, 24, 0.014, 1e-4);

console.log({
  loss: stats.loss,
  accuracy: stats.accuracy,
  scratchRetainedBytes: stats.telemetry.scratchUsedBytes, // Siempre 0 B
});
```
