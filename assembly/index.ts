// ============================================================================
// index.ts — Punto de entrada exportado del módulo WebAssembly
// ============================================================================

export {
  getPersistentAllocCount,
  getPersistentBase,
  getPersistentCapacityBytes,
  getPersistentUsedBytes,
  getScratchAllocCount,
  getScratchBase,
  getScratchCapacityBytes,
  getScratchPeakBytes,
  getScratchUsedBytes,
  getTotalLinearBytes,
  initArena,
  resetScratch,
} from "./arena";

export {
  bootstrapBuffers,
  buildNetwork,
  encodeBatchToLayer,
  evaluateReconstructionErrors,
  getGridOutputBufferPtr,
  getInputBufferPtr,
  getLastAccuracy,
  getLastLoss,
  getLayerActKind,
  getLayerBPtr,
  getLayerCount,
  getLayerInDim,
  getLayerOutDim,
  getLayerSizesBufferPtr,
  getLayerWPtr,
  getOutputBufferPtr,
  getSampleErrorsBufferPtr,
  getStepCount,
  getTargetF32BufferPtr,
  getTargetI32BufferPtr,
  getTaskKind,
  getTotalParams,
  predictBatch,
  predictGrid2D,
  restoreTrainingStats,
  runTrainEpochs,
  setBatchSize,
  TASK_AUTOENCODER,
  TASK_CLASSIFICATION,
  TASK_REGRESSION,
  trainMiniBatchEpochs,
  trainStep,
} from "./nn";

export {
  computeLibrarySize,
  fitSindyEnsembleModel,
  fitSindyModel,
  getSindyActiveTermsCount,
  getSindyDerivMse,
  getSindyInclusionBufferPtr,
  getSindyLibrarySize,
  getSindyMeanR2,
  getSindyR2BufferPtr,
  getSindySimulatedBufferPtr,
  getSindyTrajectoryBufferPtr,
  getSindyXiBufferPtr,
  simulateSindyRK4,
} from "./sindy";

export {
  ACT_LINEAR,
  ACT_RELU,
  ACT_SIGMOID,
  ACT_SILU,
  ACT_TANH,
  cosineSimilarity,
} from "./tensor";
