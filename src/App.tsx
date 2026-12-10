import { createEffect, createSignal, Match, onMount, Show, Switch, type Component } from 'solid-js';
import { ArenaVisualizer } from './components/ArenaVisualizer/ArenaVisualizer';
import { CodeGuide } from './components/CodeGuide/CodeGuide';
import { AutoencoderLab } from './components/Examples/AutoencoderLab';
import { BenchmarkLab } from './components/Examples/BenchmarkLab';
import { ClassificationLab } from './components/Examples/ClassificationLab';
import { GamesLab } from './components/Examples/GamesLab';
import { LogisticsLab } from './components/Examples/LogisticsLab';
import { MicroLlmLab } from './components/Examples/MicroLlmLab';
import { RegressionLab } from './components/Examples/RegressionLab';
import { SindyLab } from './components/Examples/SindyLab';
import { Header } from './components/Header/Header';
import { MobileNav } from './components/MobileNav/MobileNav';
import { syncPageSeo } from './utils/seo';
import {
  activeTab,
  engineError,
  engineInstance,
  initializeEngineStore,
  setActiveTab,
  setSuiteBenchmarks,
  telemetry,
  updateTelemetrySnapshot,
} from './state/engineStore';
import styles from './styles/App.module.css';

export const App: Component = () => {
  const [benchmarkRunning, setBenchmarkRunning] = createSignal(false);

  onMount(() => {
    initializeEngineStore();
  });

  createEffect(() => {
    syncPageSeo(activeTab());
  });

  const handleGlobalBenchmark = (): void => {
    const engine = engineInstance();
    if (!engine || benchmarkRunning()) return;

    setBenchmarkRunning(true);
    queueMicrotask(() => {
      try {
        const results = engine.runFullBenchmarkSuite(1);
        setSuiteBenchmarks(results);
        updateTelemetrySnapshot(engine.getTelemetry());
        setActiveTab('benchmark');
      } finally {
        setBenchmarkRunning(false);
      }
    });
  };

  return (
    <div id="top" class={styles.shell}>
      <Header
        onRunBenchmark={handleGlobalBenchmark}
        benchmarkRunning={benchmarkRunning()}
      />

      <main class={styles.main}>
        <section class={styles.intro}>
          <h1 class={styles.headline}>
            Motor de Inteligencia Artificial Zero-Alloc en AssemblyScript
          </h1>
          <p class={styles.lead}>
            Ejecución neuronal sobre memoria lineal WebAssembly con asignador dual bump-pointer{' '}
            <code class={styles.inlineCode}>arena.ts</code>, puente sin copias en TypeScript y
            componentes reactivos modulares en SolidJS.
          </p>
        </section>

        <ArenaVisualizer telemetry={telemetry()} />

        <Show when={engineError()}>
          {(err) => (
            <div class={styles.errorBanner} role="alert">
              Error cargando módulo WebAssembly: {err()}
            </div>
          )}
        </Show>

        <Show
          when={engineInstance()}
          fallback={
            <Show when={!engineError()}>
              <div class={styles.loadingBox}>
                Instanciando binario WebAssembly y asignando regiones de memoria...
              </div>
            </Show>
          }
        >
          {(engine) => (
            <Switch>
              <Match when={activeTab() === 'logistics'}>
                <LogisticsLab engine={engine()} />
              </Match>
              <Match when={activeTab() === 'scientific'}>
                <SindyLab engine={engine()} />
              </Match>
              <Match when={activeTab() === 'games'}>
                <GamesLab engine={engine()} />
              </Match>
              <Match when={activeTab() === 'microllm'}>
                <MicroLlmLab engine={engine()} />
              </Match>
              <Match when={activeTab() === 'benchmark'}>
                <BenchmarkLab engine={engine()} />
              </Match>
              <Match when={activeTab() === 'classification'}>
                <ClassificationLab engine={engine()} />
              </Match>
              <Match when={activeTab() === 'regression'}>
                <RegressionLab engine={engine()} />
              </Match>
              <Match when={activeTab() === 'autoencoder'}>
                <AutoencoderLab engine={engine()} />
              </Match>
              <Match when={activeTab() === 'architecture'}>
                <CodeGuide />
              </Match>
            </Switch>
          )}
        </Show>
      </main>

      <footer class={styles.footer}>
        <span>ArenaWASM</span>
        <span aria-hidden="true">·</span>
        <span>AssemblyScript Stub Runtime + SolidJS TSX + CSS Modules</span>
      </footer>

      <MobileNav />
    </div>
  );
};

export default App;
