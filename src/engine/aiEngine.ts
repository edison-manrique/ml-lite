import { generateClassificationDataset } from './datasets';
import { createSlottingDataset, createWarehouseAuditDataset } from './logisticsDatasets';
import { createSindyDataset, getSindyLibraryLabels } from './sindyDatasets';
import {
  ActivationKind,
  type ArenaTelemetry,
  type BenchmarkReport,
  type BenchmarkWorkloadId,
  type NetworkStats,
  type SindyDiscoveryResult,
  type SuiteBenchmarkItem,
  TaskKind,
  type WasmModelSnapshot,
} from './types';
import { loadWasmEngine, type WasmInstanceHandle } from './wasmLoader';

/**
 * Controlador de alto nivel sobre la memoria lineal del motor AssemblyScript.
 * Todas las operaciones de entrenamiento e inferencia escriben directamente en
 * los buffers de staging sin asignar objetos intermedios.
 */
export class ArenaAIEngine {
  private readonly handle: WasmInstanceHandle;

  private constructor(handle: WasmInstanceHandle) {
    this.handle = handle;
  }

  static async create(wasmUrl?: string): Promise<ArenaAIEngine> {
    const handle = await loadWasmEngine(wasmUrl);
    return new ArenaAIEngine(handle);
  }

  buildModel(
    topology: readonly number[],
    activation: ActivationKind,
    task: TaskKind,
    seed = 42
  ): number {
    const { exports } = this.handle;
    const ptr = exports.getLayerSizesBufferPtr();
    const i32 = this.handle.i32View();
    const baseIdx = ptr >>> 2;

    for (let i = 0; i < topology.length; i++) {
      i32[baseIdx + i] = topology[i];
    }

    const params = exports.buildNetwork(topology.length, activation, task, seed);
    if (params < 0) {
      throw new Error(`Topología inválida: [${topology.join(', ')}]`);
    }
    return params;
  }

  loadClassificationBatch(inputs: Float32Array, labels: Int32Array, batchSize: number): void {
    const { exports } = this.handle;
    const f32 = this.handle.f32View();
    const i32 = this.handle.i32View();

    const inBase = exports.getInputBufferPtr() >>> 2;
    const lblBase = exports.getTargetI32BufferPtr() >>> 2;

    f32.set(inputs, inBase);
    i32.set(labels, lblBase);
    exports.setBatchSize(batchSize);
  }

  loadContinuousBatch(inputs: Float32Array, targets: Float32Array, batchSize: number): void {
    const { exports } = this.handle;
    const f32 = this.handle.f32View();

    const inBase = exports.getInputBufferPtr() >>> 2;
    const tgtBase = exports.getTargetF32BufferPtr() >>> 2;

    f32.set(inputs, inBase);
    f32.set(targets, tgtBase);
    exports.setBatchSize(batchSize);
  }

  trainEpochs(epochs: number, learningRate: number): NetworkStats {
    const { exports } = this.handle;
    const loss = exports.runTrainEpochs(epochs, learningRate);
    return {
      step: exports.getStepCount(),
      loss,
      accuracy: exports.getLastAccuracy(),
      totalParams: exports.getTotalParams(),
      telemetry: this.getTelemetry(),
    };
  }

  trainMiniBatch(
    epochs: number,
    miniBatchSize: number,
    learningRate: number,
    weightDecay = 1e-4
  ): NetworkStats {
    const { exports } = this.handle;
    const loss = exports.trainMiniBatchEpochs(epochs, miniBatchSize, learningRate, weightDecay);
    return {
      step: exports.getStepCount(),
      loss,
      accuracy: exports.getLastAccuracy(),
      totalParams: exports.getTotalParams(),
      telemetry: this.getTelemetry(),
    };
  }

  predictBatch(inputs: Float32Array, count: number, outputDim: number): Float32Array {
    const { exports } = this.handle;
    const f32 = this.handle.f32View();
    const inBase = exports.getInputBufferPtr() >>> 2;
    f32.set(inputs, inBase);
    exports.predictBatch(count);

    const outBase = exports.getOutputBufferPtr() >>> 2;
    return this.handle.f32View().subarray(outBase, outBase + count * outputDim);
  }

  evaluateSampleErrors(inputs: Float32Array, count: number): Float32Array {
    const { exports } = this.handle;
    const f32 = this.handle.f32View();
    const inBase = exports.getInputBufferPtr() >>> 2;
    f32.set(inputs, inBase);
    exports.evaluateReconstructionErrors(count);

    const errBase = exports.getSampleErrorsBufferPtr() >>> 2;
    return this.handle.f32View().subarray(errBase, errBase + count);
  }

  encodeToLayer(
    inputs: Float32Array,
    count: number,
    layerOneBased: number
  ): { data: Float32Array; latentDim: number } {
    const { exports } = this.handle;
    const f32 = this.handle.f32View();
    const inBase = exports.getInputBufferPtr() >>> 2;
    f32.set(inputs, inBase);

    const latentDim = exports.encodeBatchToLayer(count, layerOneBased);
    const outBase = exports.getOutputBufferPtr() >>> 2;
    return {
      data: this.handle.f32View().subarray(outBase, outBase + count * latentDim),
      latentDim,
    };
  }

  predictGrid2D(
    xMin: number,
    xMax: number,
    yMin: number,
    yMax: number,
    resolution: number
  ): Float32Array {
    const { exports } = this.handle;
    exports.predictGrid2D(xMin, xMax, yMin, yMax, resolution);
    const gridBase = exports.getGridOutputBufferPtr() >>> 2;
    return this.handle.f32View().subarray(gridBase, gridBase + resolution * resolution);
  }

  getTelemetry(): ArenaTelemetry {
    const { exports } = this.handle;
    return {
      persistentBase: exports.getPersistentBase(),
      persistentUsedBytes: exports.getPersistentUsedBytes(),
      persistentCapacityBytes: exports.getPersistentCapacityBytes(),
      persistentAllocs: exports.getPersistentAllocCount(),
      scratchBase: exports.getScratchBase(),
      scratchUsedBytes: exports.getScratchUsedBytes(),
      scratchPeakBytes: exports.getScratchPeakBytes(),
      scratchCapacityBytes: exports.getScratchCapacityBytes(),
      scratchAllocs: exports.getScratchAllocCount(),
      totalLinearBytes: exports.getTotalLinearBytes(),
    };
  }

  getStats(): NetworkStats {
    const { exports } = this.handle;
    return {
      step: exports.getStepCount(),
      loss: exports.getLastLoss(),
      accuracy: exports.getLastAccuracy(),
      totalParams: exports.getTotalParams(),
      telemetry: this.getTelemetry(),
    };
  }

  exportModelSnapshot(): WasmModelSnapshot | null {
    const { exports } = this.handle;
    const numLayers = exports.getLayerCount();
    if (numLayers <= 0) return null;

    const f32 = this.handle.f32View();
    const topology: number[] = [exports.getLayerInDim(0)];
    const hiddenAct =
      numLayers > 1 ? (exports.getLayerActKind(0) as ActivationKind) : ActivationKind.Linear;
    const layers: Array<{ weights: number[]; biases: number[] }> = [];

    for (let l = 0; l < numLayers; l++) {
      const inD = exports.getLayerInDim(l);
      const outD = exports.getLayerOutDim(l);
      topology.push(outD);
      const wIdx = exports.getLayerWPtr(l) >>> 2;
      const bIdx = exports.getLayerBPtr(l) >>> 2;
      const wSlice = f32.subarray(wIdx, wIdx + inD * outD);
      const bSlice = f32.subarray(bIdx, bIdx + outD);
      layers.push({
        weights: Array.from(wSlice),
        biases: Array.from(bSlice),
      });
    }

    return {
      topology,
      activation: hiddenAct,
      task: exports.getTaskKind() as TaskKind,
      step: exports.getStepCount(),
      loss: exports.getLastLoss(),
      accuracy: exports.getLastAccuracy(),
      layers,
    };
  }

  importModelSnapshot(snapshot: WasmModelSnapshot): NetworkStats {
    if (!snapshot || !Array.isArray(snapshot.topology) || snapshot.topology.length < 2) {
      throw new Error('Snapshot de modelo WASM inválido');
    }
    const numLayers = snapshot.topology.length - 1;
    if (!Array.isArray(snapshot.layers) || snapshot.layers.length !== numLayers) {
      throw new Error('Cantidad de capas incompatible en snapshot');
    }

    this.buildModel(snapshot.topology, snapshot.activation, snapshot.task, 42);
    const { exports } = this.handle;
    const f32 = this.handle.f32View();

    for (let l = 0; l < numLayers; l++) {
      const inD = exports.getLayerInDim(l);
      const outD = exports.getLayerOutDim(l);
      const expectedW = inD * outD;
      const layerData = snapshot.layers[l];
      if (
        !layerData ||
        layerData.weights.length !== expectedW ||
        layerData.biases.length !== outD
      ) {
        throw new Error(`Dimensiones inválidas en capa ${l + 1}`);
      }
      const wIdx = exports.getLayerWPtr(l) >>> 2;
      const bIdx = exports.getLayerBPtr(l) >>> 2;
      f32.set(layerData.weights, wIdx);
      f32.set(layerData.biases, bIdx);
    }

    exports.restoreTrainingStats(snapshot.step ?? 0, snapshot.loss ?? 0, snapshot.accuracy ?? 0);
    return this.getStats();
  }

  runZeroAllocBenchmark(iterations: number, batchSize: number, learningRate: number): BenchmarkReport {
    const { exports } = this.handle;
    const persistentBefore = exports.getPersistentUsedBytes();
    const scratchAllocsBefore = exports.getScratchAllocCount();

    const t0 = performance.now();
    exports.runTrainEpochs(iterations, learningRate);
    const elapsedMs = Math.max(0.01, performance.now() - t0);

    const persistentAfter = exports.getPersistentUsedBytes();
    const scratchAfter = exports.getScratchUsedBytes();
    const scratchAllocsAfter = exports.getScratchAllocCount();

    return {
      iterations,
      batchSize,
      totalSamplesProcessed: iterations * batchSize,
      elapsedMs,
      stepsPerSecond: (iterations / elapsedMs) * 1000,
      samplesPerSecond: ((iterations * batchSize) / elapsedMs) * 1000,
      persistentBytesBefore: persistentBefore,
      persistentBytesAfter: persistentAfter,
      scratchBytesAfter: scratchAfter,
      scratchAllocsExecuted: Math.max(0, scratchAllocsAfter - scratchAllocsBefore),
      zeroAllocVerified: persistentBefore === persistentAfter && scratchAfter === 0,
    };
  }

  benchmarkWorkload(id: BenchmarkWorkloadId, scale = 1): SuiteBenchmarkItem {
    const { exports } = this.handle;
    const mult = Math.max(1, scale);

    if (id === 'mlp_classification') {
      const ds = generateClassificationDataset('spiral');
      this.buildModel([2, 24, 24, 2], ActivationKind.Tanh, TaskKind.Classification, 42);
      this.loadClassificationBatch(ds.inputs, ds.labels, ds.samples);
      const iters = 2500 * mult;
      const pBefore = exports.getPersistentUsedBytes();
      const t0 = performance.now();
      exports.runTrainEpochs(iters, 0.025);
      const elapsedMs = Math.max(0.01, performance.now() - t0);
      const tel = this.getTelemetry();
      const stepsPerSec = (iters / elapsedMs) * 1000;
      const samplesPerSec = stepsPerSec * ds.samples;
      return {
        id,
        name: 'MLP Espiral Full-Batch',
        category: 'Red Neuronal',
        topologyOrSize: `[2→24→24→2] · ${ds.samples} pts`,
        iterations: iters,
        unitLabel: 'pasos',
        elapsedMs,
        opsPerSecond: stepsPerSec,
        throughputLabel: `${Math.round(samplesPerSec).toLocaleString('es-ES')} muestras/s`,
        scratchPeakBytes: tel.scratchPeakBytes,
        scratchAfterBytes: tel.scratchUsedBytes,
        persistentDeltaBytes: tel.persistentUsedBytes - pBefore,
        zeroAllocVerified: tel.scratchUsedBytes === 0 && tel.persistentUsedBytes === pBefore,
      };
    }

    if (id === 'mlp_logistics_mb') {
      const ds = createSlottingDataset();
      this.buildModel([5, 24, 16, 3], ActivationKind.SiLU, TaskKind.Classification, 42);
      this.loadClassificationBatch(ds.inputs, ds.labels, ds.samples);
      const epochs = 30 * mult;
      const pBefore = exports.getPersistentUsedBytes();
      const t0 = performance.now();
      exports.trainMiniBatchEpochs(epochs, 24, 0.014, 1e-4);
      const elapsedMs = Math.max(0.01, performance.now() - t0);
      const tel = this.getTelemetry();
      const epochsPerSec = (epochs / elapsedMs) * 1000;
      const skusPerSec = epochsPerSec * ds.samples;
      return {
        id,
        name: 'Logística Slotting Mini-Batch',
        category: 'Almacén ML',
        topologyOrSize: `[5→24→16→3] SiLU · ${ds.samples} SKUs`,
        iterations: epochs,
        unitLabel: 'épocas',
        elapsedMs,
        opsPerSecond: epochsPerSec,
        throughputLabel: `${Math.round(skusPerSec).toLocaleString('es-ES')} SKUs/s`,
        scratchPeakBytes: tel.scratchPeakBytes,
        scratchAfterBytes: tel.scratchUsedBytes,
        persistentDeltaBytes: tel.persistentUsedBytes - pBefore,
        zeroAllocVerified: tel.scratchUsedBytes === 0 && tel.persistentUsedBytes === pBefore,
      };
    }

    if (id === 'autoencoder_audit') {
      const ds = createWarehouseAuditDataset();
      this.buildModel([5, 10, 2, 10, 5], ActivationKind.SiLU, TaskKind.Autoencoder, 42);
      this.loadContinuousBatch(ds.nominalInputs, ds.nominalInputs, ds.nominalSamples);
      exports.trainMiniBatchEpochs(40, 20, 0.014, 1e-5);
      const f32 = this.handle.f32View();
      f32.set(ds.nominalInputs, exports.getInputBufferPtr() >>> 2);

      const passes = 600 * mult;
      const pBefore = exports.getPersistentUsedBytes();
      const t0 = performance.now();
      for (let i = 0; i < passes; i++) {
        exports.evaluateReconstructionErrors(ds.nominalSamples);
      }
      const elapsedMs = Math.max(0.01, performance.now() - t0);
      const tel = this.getTelemetry();
      const opsPerSec = (passes / elapsedMs) * 1000;
      const auditsPerSec = opsPerSec * ds.nominalSamples;
      return {
        id,
        name: 'Auditoría Báscula Autoencoder',
        category: 'Detección Anomalías',
        topologyOrSize: `[5→10→2→10→5] · ${ds.nominalSamples} ops`,
        iterations: passes,
        unitLabel: 'lotes MSE',
        elapsedMs,
        opsPerSecond: opsPerSec,
        throughputLabel: `${Math.round(auditsPerSec).toLocaleString('es-ES')} ops/s`,
        scratchPeakBytes: tel.scratchPeakBytes,
        scratchAfterBytes: tel.scratchUsedBytes,
        persistentDeltaBytes: tel.persistentUsedBytes - pBefore,
        zeroAllocVerified: tel.scratchUsedBytes === 0 && tel.persistentUsedBytes === pBefore,
      };
    }

    if (id === 'grid_inference') {
      const ds = generateClassificationDataset('xor');
      this.buildModel([2, 24, 24, 2], ActivationKind.Tanh, TaskKind.Classification, 42);
      this.loadClassificationBatch(ds.inputs, ds.labels, ds.samples);
      exports.runTrainEpochs(100, 0.025);

      const frames = 160 * mult;
      const res = 44;
      const pBefore = exports.getPersistentUsedBytes();
      const t0 = performance.now();
      for (let i = 0; i < frames; i++) {
        exports.predictGrid2D(-1.15, 1.15, -1.15, 1.15, res);
      }
      const elapsedMs = Math.max(0.01, performance.now() - t0);
      const tel = this.getTelemetry();
      const fps = (frames / elapsedMs) * 1000;
      return {
        id,
        name: 'Frontera 2D por Bloques (44×44)',
        category: 'Inferencia Espacial',
        topologyOrSize: `1,936 pts/frame · bloques 16×`,
        iterations: frames,
        unitLabel: 'frames',
        elapsedMs,
        opsPerSecond: fps,
        throughputLabel: `${Math.round(fps).toLocaleString('es-ES')} FPS`,
        scratchPeakBytes: tel.scratchPeakBytes,
        scratchAfterBytes: tel.scratchUsedBytes,
        persistentDeltaBytes: tel.persistentUsedBytes - pBefore,
        zeroAllocVerified: tel.scratchUsedBytes === 0 && tel.persistentUsedBytes === pBefore,
      };
    }

    // sindy_3d_rk4
    const ds = createSindyDataset('lorenz', 0);
    const f32 = this.handle.f32View();
    f32.set(ds.trajectory, exports.getSindyTrajectoryBufferPtr() >>> 2);
    // Pre-calentar buffers persistentes de SINDy antes de medir delta persistente
    exports.fitSindyModel(ds.samples, ds.dim, ds.dt, 2, false, 0.25, 1e-4, 10, 0);

    const cycles = 40 * mult;
    const pBefore = exports.getPersistentUsedBytes();
    const t0 = performance.now();
    for (let i = 0; i < cycles; i++) {
      exports.fitSindyModel(ds.samples, ds.dim, ds.dt, 2, false, 0.25, 1e-4, 10, 0);
      exports.simulateSindyRK4(ds.samples, ds.dim, ds.dt, 2, false);
    }
    const elapsedMs = Math.max(0.01, performance.now() - t0);
    const tel = this.getTelemetry();
    const cyclesPerSec = (cycles / elapsedMs) * 1000;
    return {
      id,
      name: 'SINDy 3D STLSQ f64 + RK4',
      category: 'ML Científico',
      topologyOrSize: `Lorenz 3D · ${ds.samples} pts`,
      iterations: cycles,
      unitLabel: 'descubrimientos',
      elapsedMs,
      opsPerSecond: cyclesPerSec,
      throughputLabel: `${Math.round(cyclesPerSec).toLocaleString('es-ES')} Hz`,
      scratchPeakBytes: tel.scratchPeakBytes,
      scratchAfterBytes: tel.scratchUsedBytes,
      persistentDeltaBytes: tel.persistentUsedBytes - pBefore,
      zeroAllocVerified: tel.scratchUsedBytes === 0 && tel.persistentUsedBytes === pBefore,
    };
  }

  runFullBenchmarkSuite(scale = 1): SuiteBenchmarkItem[] {
    const order: BenchmarkWorkloadId[] = [
      'mlp_classification',
      'mlp_logistics_mb',
      'autoencoder_audit',
      'grid_inference',
      'sindy_3d_rk4',
    ];
    return order.map((id) => this.benchmarkWorkload(id, scale));
  }

  runSindyDiscovery(params: {
    trajectory: Float32Array;
    samples: number;
    dim: number;
    dt: number;
    varNames: string[];
    polyOrder: number;
    includeTrig: boolean;
    threshold: number;
    ridgeAlpha?: number;
    stlsqIters?: number;
    smoothPasses?: number;
    minInclusionProb?: number;
  }): SindyDiscoveryResult {
    const { exports } = this.handle;
    const f32 = this.handle.f32View();

    const trajBase = exports.getSindyTrajectoryBufferPtr() >>> 2;
    f32.set(params.trajectory, trajBase);

    const smooth = params.smoothPasses ?? 0;
    const minProb = params.minInclusionProb ?? (smooth >= 2 ? 0.6 : 0.0);

    const activeTerms = exports.fitSindyEnsembleModel(
      params.samples,
      params.dim,
      params.dt,
      params.polyOrder,
      params.includeTrig,
      params.threshold,
      params.ridgeAlpha ?? 1e-4,
      params.stlsqIters ?? 10,
      smooth,
      minProb
    );

    if (activeTerms < 0) {
      throw new Error('Parámetros SINDy inválidos');
    }

    exports.simulateSindyRK4(
      params.samples,
      params.dim,
      params.dt,
      params.polyOrder,
      params.includeTrig
    );

    const libSize = exports.getSindyLibrarySize();
    const viewF32 = this.handle.f32View();
    const xiBase = exports.getSindyXiBufferPtr() >>> 2;
    const inclBase = exports.getSindyInclusionBufferPtr() >>> 2;
    const simBase = exports.getSindySimulatedBufferPtr() >>> 2;
    const r2Base = exports.getSindyR2BufferPtr() >>> 2;

    const xiMatrix = new Float32Array(
      viewF32.subarray(xiBase, xiBase + libSize * params.dim)
    );
    const inclusionProbs = new Float32Array(
      viewF32.subarray(inclBase, inclBase + libSize * params.dim)
    );
    const simulatedTrajectory = new Float32Array(
      viewF32.subarray(simBase, simBase + params.samples * params.dim)
    );
    const r2PerVar: number[] = [];
    for (let d = 0; d < params.dim; d++) {
      r2PerVar.push(viewF32[r2Base + d]);
    }

    const termLabels = getSindyLibraryLabels(
      params.dim,
      params.polyOrder,
      params.includeTrig,
      params.varNames
    );

    const equations: string[] = [];
    for (let d = 0; d < params.dim; d++) {
      const vName = params.varNames[d] ?? `x${d}`;
      const parts: string[] = [];
      for (let k = 0; k < libSize; k++) {
        const coef = xiMatrix[k * params.dim + d];
        if (Math.abs(coef) > 1e-6) {
          const sign = coef >= 0 ? (parts.length === 0 ? '' : ' + ') : parts.length === 0 ? '-' : ' - ';
          const absStr = Math.abs(coef).toFixed(3);
          const lbl = termLabels[k];
          parts.push(lbl === '1' ? `${sign}${absStr}` : `${sign}${absStr}·${lbl}`);
        }
      }
      equations.push(`d${vName}/dt = ${parts.length > 0 ? parts.join('') : '0.000'}`);
    }

    return {
      dim: params.dim,
      samples: params.samples,
      librarySize: libSize,
      activeTerms,
      meanR2: exports.getSindyMeanR2(),
      derivMse: exports.getSindyDerivMse(),
      r2PerVar,
      termLabels,
      xiMatrix,
      inclusionProbs,
      simulatedTrajectory,
      equations,
      telemetry: this.getTelemetry(),
    };
  }
}
