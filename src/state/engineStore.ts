import { createSignal } from 'solid-js';
import { ArenaAIEngine } from '../engine/aiEngine';
import type { ArenaTelemetry, BenchmarkReport, SuiteBenchmarkItem } from '../engine/types';

export type ActiveTab =
  | 'logistics'
  | 'scientific'
  | 'games'
  | 'microllm'
  | 'classification'
  | 'regression'
  | 'autoencoder'
  | 'benchmark'
  | 'architecture';

const [activeTab, setActiveTab] = createSignal<ActiveTab>('logistics');
const [engineInstance, setEngineInstance] = createSignal<ArenaAIEngine | null>(null);
const [engineError, setEngineError] = createSignal<string | null>(null);
const [telemetry, setTelemetry] = createSignal<ArenaTelemetry | null>(null);
const [benchmarkReport, setBenchmarkReport] = createSignal<BenchmarkReport | null>(null);
const [suiteBenchmarks, setSuiteBenchmarks] = createSignal<SuiteBenchmarkItem[]>([]);

let initStarted = false;

export function initializeEngineStore(): void {
  if (initStarted) return;
  initStarted = true;

  ArenaAIEngine.create()
    .then((engine) => {
      setEngineInstance(engine);
      setTelemetry(engine.getTelemetry());
    })
    .catch((err: unknown) => {
      const msg = err instanceof Error ? err.message : 'Error al inicializar módulo WebAssembly';
      setEngineError(msg);
    });
}

export function updateTelemetrySnapshot(next: ArenaTelemetry): void {
  setTelemetry(next);
}

export {
  activeTab,
  setActiveTab,
  engineInstance,
  engineError,
  telemetry,
  benchmarkReport,
  setBenchmarkReport,
  suiteBenchmarks,
  setSuiteBenchmarks,
};
