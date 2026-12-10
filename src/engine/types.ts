export const enum ActivationKind {
  Linear = 0,
  ReLU = 1,
  Tanh = 2,
  Sigmoid = 3,
  SiLU = 4,
}

export const enum TaskKind {
  Classification = 0,
  Regression = 1,
  Autoencoder = 2,
}

export type ClassificationPreset = 'spiral' | 'xor' | 'circles';
export type RegressionPreset = 'wave' | 'step' | 'damped';

export interface ArenaTelemetry {
  persistentBase: number;
  persistentUsedBytes: number;
  persistentCapacityBytes: number;
  persistentAllocs: number;
  scratchBase: number;
  scratchUsedBytes: number;
  scratchPeakBytes: number;
  scratchCapacityBytes: number;
  scratchAllocs: number;
  totalLinearBytes: number;
}

export interface NetworkStats {
  step: number;
  loss: number;
  accuracy: number;
  totalParams: number;
  telemetry: ArenaTelemetry;
}

export interface BenchmarkReport {
  iterations: number;
  batchSize: number;
  totalSamplesProcessed: number;
  elapsedMs: number;
  stepsPerSecond: number;
  samplesPerSecond: number;
  persistentBytesBefore: number;
  persistentBytesAfter: number;
  scratchBytesAfter: number;
  scratchAllocsExecuted: number;
  zeroAllocVerified: boolean;
}

export interface ClassificationDataset {
  id: ClassificationPreset;
  label: string;
  description: string;
  samples: number;
  inputs: Float32Array;
  labels: Int32Array;
}

export interface RegressionDataset {
  id: RegressionPreset;
  label: string;
  formula: string;
  samples: number;
  inputs: Float32Array;
  targets: Float32Array;
}

export interface AutoencoderDataset {
  names: string[];
  samples: number;
  dim: number;
  inputs: Float32Array;
}

export type SindySystemPreset =
  | 'warehouse_inventory'
  | 'warehouse_cold_chain'
  | 'warehouse_agv_congestion'
  | 'damped_oscillator'
  | 'lotka_volterra'
  | 'van_der_pol'
  | 'lorenz';

export type BenchmarkWorkloadId =
  | 'mlp_classification'
  | 'mlp_logistics_mb'
  | 'autoencoder_audit'
  | 'grid_inference'
  | 'sindy_3d_rk4';

export interface SuiteBenchmarkItem {
  id: BenchmarkWorkloadId;
  name: string;
  category: string;
  topologyOrSize: string;
  iterations: number;
  unitLabel: string;
  elapsedMs: number;
  opsPerSecond: number;
  throughputLabel: string;
  scratchPeakBytes: number;
  scratchAfterBytes: number;
  persistentDeltaBytes: number;
  zeroAllocVerified: boolean;
}

export interface SindyDiscoveryResult {
  dim: number;
  samples: number;
  librarySize: number;
  activeTerms: number;
  meanR2: number;
  derivMse: number;
  r2PerVar: number[];
  termLabels: string[];
  xiMatrix: Float32Array; // [librarySize x dim]
  inclusionProbs: Float32Array; // [librarySize x dim]
  simulatedTrajectory: Float32Array; // [samples x dim]
  equations: string[];
  telemetry: ArenaTelemetry;
}

export interface WasmModelSnapshot {
  topology: number[];
  activation: ActivationKind;
  task: TaskKind;
  step: number;
  loss: number;
  accuracy: number;
  layers: Array<{
    weights: number[];
    biases: number[];
  }>;
}

export interface WasmEngineExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  initArena(): void;
  resetScratch(): void;
  getPersistentBase(): number;
  getPersistentUsedBytes(): number;
  getPersistentCapacityBytes(): number;
  getPersistentAllocCount(): number;
  getScratchBase(): number;
  getScratchUsedBytes(): number;
  getScratchPeakBytes(): number;
  getScratchCapacityBytes(): number;
  getScratchAllocCount(): number;
  getTotalLinearBytes(): number;
  bootstrapBuffers(): void;
  buildNetwork(
    layerCountWithInput: number,
    hiddenActKind: number,
    taskKind: number,
    seed: number
  ): number;
  setBatchSize(batchSize: number): void;
  trainStep(learningRate: number): number;
  runTrainEpochs(iterations: number, learningRate: number): number;
  trainMiniBatchEpochs(
    epochs: number,
    miniBatchSize: number,
    learningRate: number,
    weightDecay: number
  ): number;
  predictBatch(count: number): void;
  evaluateReconstructionErrors(count: number): void;
  encodeBatchToLayer(count: number, layerOneBased: number): number;
  predictGrid2D(
    xMin: number,
    xMax: number,
    yMin: number,
    yMax: number,
    resolution: number
  ): void;
  getLayerSizesBufferPtr(): number;
  getInputBufferPtr(): number;
  getTargetF32BufferPtr(): number;
  getTargetI32BufferPtr(): number;
  getOutputBufferPtr(): number;
  getGridOutputBufferPtr(): number;
  getSampleErrorsBufferPtr(): number;
  getStepCount(): number;
  getTotalParams(): number;
  getLastLoss(): number;
  getLastAccuracy(): number;
  getLayerCount(): number;
  getTaskKind(): number;
  getLayerInDim(layerIdx: number): number;
  getLayerOutDim(layerIdx: number): number;
  getLayerActKind(layerIdx: number): number;
  getLayerWPtr(layerIdx: number): number;
  getLayerBPtr(layerIdx: number): number;
  restoreTrainingStats(step: number, loss: number, accuracy: number): void;
  computeLibrarySize(dim: number, polyOrder: number, includeTrig: boolean): number;
  fitSindyModel(
    samples: number,
    dim: number,
    dt: number,
    polyOrder: number,
    includeTrig: boolean,
    threshold: number,
    ridgeAlpha: number,
    stlsqIters: number,
    smoothPasses: number
  ): number;
  fitSindyEnsembleModel(
    samples: number,
    dim: number,
    dt: number,
    polyOrder: number,
    includeTrig: boolean,
    threshold: number,
    ridgeAlpha: number,
    stlsqIters: number,
    smoothPasses: number,
    minInclusionProb: number
  ): number;
  simulateSindyRK4(
    samples: number,
    dim: number,
    dt: number,
    polyOrder: number,
    includeTrig: boolean
  ): void;
  getSindyTrajectoryBufferPtr(): number;
  getSindySimulatedBufferPtr(): number;
  getSindyXiBufferPtr(): number;
  getSindyInclusionBufferPtr(): number;
  getSindyR2BufferPtr(): number;
  getSindyLibrarySize(): number;
  getSindyActiveTermsCount(): number;
  getSindyMeanR2(): number;
  getSindyDerivMse(): number;
}
