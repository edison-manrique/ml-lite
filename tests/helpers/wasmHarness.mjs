import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WASM_PATH = path.resolve(__dirname, '../../public/ai-engine.wasm');

export const ActivationKind = Object.freeze({
  Linear: 0,
  ReLU: 1,
  LeakyReLU: 1,
  Tanh: 2,
  Sigmoid: 3,
  SiLU: 4,
});

export const TaskKind = Object.freeze({
  Classification: 0,
  Regression: 1,
  Autoencoder: 2,
});

export async function createWasmEngine() {
  const bytes = await fs.readFile(WASM_PATH);
  let memory = null;

  const { instance } = await WebAssembly.instantiate(bytes, {
    env: {
      abort(msgPtr, filePtr, line, col) {
        throw new Error(`WASM abort en línea ${line}:${col} (msgPtr=${msgPtr}, filePtr=${filePtr})`);
      },
    },
  });

  const exports = instance.exports;
  memory = exports.memory;
  exports.initArena();
  exports.bootstrapBuffers();

  const f32 = () => new Float32Array(memory.buffer);
  const i32 = () => new Int32Array(memory.buffer);

  return {
    exports,
    f32,
    i32,

    buildModel(topology, activation, task, seed = 42) {
      const ptr = exports.getLayerSizesBufferPtr() >>> 2;
      const intView = i32();
      for (let k = 0; k < topology.length; k++) {
        intView[ptr + k] = topology[k];
      }
      return exports.buildNetwork(topology.length, activation, task, seed);
    },

    loadClassificationBatch(inputs, labels, batchSize) {
      f32().set(inputs, exports.getInputBufferPtr() >>> 2);
      i32().set(labels, exports.getTargetI32BufferPtr() >>> 2);
      exports.setBatchSize(batchSize);
    },

    loadContinuousBatch(inputs, targets, batchSize) {
      f32().set(inputs, exports.getInputBufferPtr() >>> 2);
      f32().set(targets, exports.getTargetF32BufferPtr() >>> 2);
      exports.setBatchSize(batchSize);
    },

    trainEpochs(epochs, lr) {
      const loss = exports.runTrainEpochs(epochs, lr);
      return {
        loss,
        accuracy: exports.getLastAccuracy(),
        step: exports.getStepCount(),
        telemetry: this.getTelemetry(),
      };
    },

    trainMiniBatch(epochs, miniBatchSize, lr, weightDecay = 1e-4) {
      const loss = exports.trainMiniBatchEpochs(epochs, miniBatchSize, lr, weightDecay);
      return {
        loss,
        accuracy: exports.getLastAccuracy(),
        step: exports.getStepCount(),
        telemetry: this.getTelemetry(),
      };
    },

    predictBatch(inputs, count, outputDim) {
      f32().set(inputs, exports.getInputBufferPtr() >>> 2);
      exports.predictBatch(count);
      const base = exports.getOutputBufferPtr() >>> 2;
      return new Float32Array(f32().subarray(base, base + count * outputDim));
    },

    evaluateSampleErrors(inputs, count) {
      f32().set(inputs, exports.getInputBufferPtr() >>> 2);
      exports.evaluateReconstructionErrors(count);
      const base = exports.getSampleErrorsBufferPtr() >>> 2;
      return new Float32Array(f32().subarray(base, base + count));
    },

    fitAndSimulateSindy({
      trajectory,
      samples,
      dim,
      dt,
      polyOrder,
      includeTrig,
      threshold,
      ridgeAlpha = 1e-4,
      stlsqIters = 10,
      smoothPasses = 0,
      minInclusionProb,
    }) {
      f32().set(trajectory, exports.getSindyTrajectoryBufferPtr() >>> 2);
      const minProb = minInclusionProb ?? (smoothPasses >= 2 ? 0.6 : 0.0);
      const activeTerms = exports.fitSindyEnsembleModel(
        samples,
        dim,
        dt,
        polyOrder,
        includeTrig ? 1 : 0,
        threshold,
        ridgeAlpha,
        stlsqIters,
        smoothPasses,
        minProb
      );
      if (activeTerms < 0) {
        return { activeTerms, telemetry: this.getTelemetry() };
      }

      const simOk = exports.simulateSindyRK4(samples, dim, dt, polyOrder, includeTrig ? 1 : 0);
      const libSize = exports.getSindyLibrarySize();
      const view = f32();
      const xiPtr = exports.getSindyXiBufferPtr() >>> 2;
      const inclPtr = exports.getSindyInclusionBufferPtr() >>> 2;
      const simPtr = exports.getSindySimulatedBufferPtr() >>> 2;
      const r2Ptr = exports.getSindyR2BufferPtr() >>> 2;

      return {
        activeTerms,
        simOk,
        libSize,
        meanR2: exports.getSindyMeanR2(),
        derivMse: exports.getSindyDerivMse(),
        r2PerVar: Array.from(view.subarray(r2Ptr, r2Ptr + dim)),
        xi: new Float32Array(view.subarray(xiPtr, xiPtr + libSize * dim)),
        inclusionProbs: new Float32Array(view.subarray(inclPtr, inclPtr + libSize * dim)),
        simulated: new Float32Array(view.subarray(simPtr, simPtr + samples * dim)),
        telemetry: this.getTelemetry(),
      };
    },

    getTelemetry() {
      return {
        persistentUsedBytes: exports.getPersistentUsedBytes(),
        persistentCapacityBytes: exports.getPersistentCapacityBytes(),
        persistentAllocs: exports.getPersistentAllocCount(),
        scratchUsedBytes: exports.getScratchUsedBytes(),
        scratchPeakBytes: exports.getScratchPeakBytes(),
        scratchCapacityBytes: exports.getScratchCapacityBytes(),
        scratchAllocs: exports.getScratchAllocCount(),
      };
    },
  };
}

export function seededPrng(seed) {
  let s = seed >>> 0;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) % 100000) / 100000;
  };
}

export function integrateRK4Trajectory(x0, samples, dt, rhs, noiseStd = 0, seed = 101) {
  const dim = x0.length;
  const out = new Float32Array(samples * dim);
  const rand = seededPrng(seed);
  const boxMuller = () => {
    const u1 = Math.max(1e-6, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  let state = [...x0];
  for (let i = 0; i < samples; i++) {
    for (let d = 0; d < dim; d++) {
      out[i * dim + d] = state[d] + (noiseStd > 0 ? boxMuller() * noiseStd : 0);
    }
    const k1 = rhs(state);
    const k2 = rhs(state.map((v, d) => v + 0.5 * dt * k1[d]));
    const k3 = rhs(state.map((v, d) => v + 0.5 * dt * k2[d]));
    const k4 = rhs(state.map((v, d) => v + dt * k3[d]));
    state = state.map((v, d) => v + (dt / 6) * (k1[d] + 2 * k2[d] + 2 * k3[d] + k4[d]));
  }
  return out;
}
