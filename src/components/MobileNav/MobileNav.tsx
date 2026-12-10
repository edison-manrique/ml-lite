import type { Component } from 'solid-js';
import { activeTab, setActiveTab, type ActiveTab } from '../../state/engineStore';
import styles from '../../styles/MobileNav.module.css';

interface NavTabDef {
  id: ActiveTab;
  label: string;
  renderIcon: () => Element;
}

const MOBILE_TABS: ReadonlyArray<{ id: ActiveTab; label: string }> = [
  { id: 'logistics', label: 'Logística' },
  { id: 'scientific', label: 'SINDy' },
  { id: 'games', label: 'Juegos' },
  { id: 'microllm', label: 'Micro-IA' },
  { id: 'classification', label: 'Clasif.' },
  { id: 'regression', label: 'Regresión' },
  { id: 'autoencoder', label: 'Autoenc.' },
  { id: 'architecture', label: 'Código' },
];

const TabIcon: Component<{ id: ActiveTab }> = (props) => {
  switch (props.id) {
    case 'logistics':
      return (
        <svg class={styles.icon} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true">
          <path d="M3 9l9-5 9 5v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V9z" />
          <path d="M9 21V12h6v9" />
        </svg>
      );
    case 'scientific':
      return (
        <svg class={styles.icon} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true">
          <circle cx="12" cy="12" r="3" />
          <ellipse cx="12" cy="12" rx="9" ry="4" transform="rotate(35 12 12)" />
          <ellipse cx="12" cy="12" rx="9" ry="4" transform="rotate(-35 12 12)" />
        </svg>
      );
    case 'games':
      return (
        <svg class={styles.icon} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true">
          <rect x="3" y="6" width="18" height="12" rx="4" />
          <path d="M8 12h4M10 10v4M15.5 11h.01M17.5 13h.01" />
        </svg>
      );
    case 'microllm':
      return (
        <svg class={styles.icon} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true">
          <path d="M4 6a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H9l-5 4V6z" />
          <path d="M8 9h8M8 13h5" />
        </svg>
      );
    case 'classification':
      return (
        <svg class={styles.icon} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true">
          <circle cx="8" cy="8" r="3" />
          <circle cx="16" cy="16" r="3" />
          <path d="M4 20L20 4" />
        </svg>
      );
    case 'regression':
      return (
        <svg class={styles.icon} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true">
          <path d="M3 17c3-7 6-10 9-4s6 3 9-6" />
          <path d="M3 20h18" />
        </svg>
      );
    case 'autoencoder':
      return (
        <svg class={styles.icon} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true">
          <path d="M4 5v14M12 9v6M20 5v14" />
          <path d="M4 7l8 3 8-3M4 17l8-3 8 3" />
        </svg>
      );
    case 'architecture':
      return (
        <svg class={styles.icon} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true">
          <path d="M8 9l-4 3 4 3M16 9l4 3-4 3M13 7l-2 10" />
        </svg>
      );
    case 'benchmark':
      return (
        <svg class={styles.icon} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true">
          <path d="M4 18V10M10 18V6M16 18v-5M22 18H2" />
        </svg>
      );
  }
};

export const MobileNav: Component = () => {
  return (
    <nav class={styles.bottomBar} aria-label="Navegación móvil">
      {MOBILE_TABS.map((item) => {
        const isActive = () => activeTab() === item.id;
        return (
          <button
            type="button"
            class={`${styles.tabItem} ${isActive() ? styles.tabItemActive : ''}`}
            onClick={() => setActiveTab(item.id)}
            aria-current={isActive() ? 'page' : undefined}
          >
            <TabIcon id={item.id} />
            <span class={styles.tabLabel}>{item.label}</span>
          </button>
        );
      })}
    </nav>
  );
};
