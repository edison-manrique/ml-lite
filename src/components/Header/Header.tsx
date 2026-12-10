import type { Component } from 'solid-js';
import { activeTab, setActiveTab, type ActiveTab } from '../../state/engineStore';
import styles from '../../styles/Header.module.css';

interface HeaderProps {
  onRunBenchmark: () => void;
  benchmarkRunning: boolean;
}

const NAV_ITEMS: ReadonlyArray<{ id: ActiveTab; label: string }> = [
  { id: 'logistics', label: 'Logística' },
  { id: 'scientific', label: 'SINDy' },
  { id: 'games', label: 'Juegos IA' },
  { id: 'microllm', label: 'Micro-IA' },
  { id: 'benchmark', label: 'Benchmark' },
  { id: 'classification', label: 'Clasificación' },
  { id: 'regression', label: 'Regresión' },
  { id: 'autoencoder', label: 'Autoencoder' },
  { id: 'architecture', label: 'Arquitectura' },
];

export const Header: Component<HeaderProps> = (props) => {
  return (
    <header class={styles.header}>
      <div class={styles.inner}>
        <a
          href="#top"
          class={styles.brand}
          onClick={(e) => {
            e.preventDefault();
            setActiveTab('logistics');
          }}
        >
          ArenaWASM
        </a>

        <nav class={styles.nav} aria-label="Ejemplos y arquitectura">
          {NAV_ITEMS.map((item) => (
            <button
              type="button"
              class={`${styles.navLink} ${activeTab() === item.id ? styles.navLinkActive : ''}`}
              onClick={() => setActiveTab(item.id)}
              aria-current={activeTab() === item.id ? 'page' : undefined}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div class={styles.actions}>
          <button
            type="button"
            class={`${styles.primaryCta} ${
              activeTab() === 'benchmark' ? styles.primaryCtaActive : ''
            }`}
            onClick={() => props.onRunBenchmark()}
            disabled={props.benchmarkRunning}
          >
            {props.benchmarkRunning ? 'Midiendo...' : 'Ejecutar Benchmark'}
          </button>
        </div>
      </div>
    </header>
  );
};
