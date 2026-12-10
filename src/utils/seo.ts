import type { ActiveTab } from '../state/engineStore';

const TAB_SEO: Record<ActiveTab, { title: string; description: string }> = {
  logistics: {
    title: 'ArenaWASM – IA para Logística de Almacén, Slotting y Demanda',
    description:
      'Aplica redes neuronales Zero-Alloc en WebAssembly al slotting ABC, pronóstico de reposición y auditoría de báscula en almacén.',
  },
  scientific: {
    title: 'ArenaWASM – ML Científico con Ensemble-SINDy e Integrador RK4',
    description:
      'Descubre ecuaciones diferenciales simbólicas desde datos con Weak-SINDy y Ensemble Bagging frente a ruido alto en WASM.',
  },
  games: {
    title: 'ArenaWASM – Juegos y Conducción Autónoma RL en WebAssembly',
    description:
      'Entrena redes neuronales en tiempo real para jugar Michi, Piedra-Papel-Tijera y conducir en circuito con sensores LiDAR en WASM.',
  },
  microllm: {
    title: 'ArenaWASM – Micro-IA Tokenizada BPE y Base de Conocimiento WASM',
    description:
      'Entrena un tokenizador Byte-Pair Encoding y red Q&A en WebAssembly, importa listas CSV/JSON, exporta/carga modelos entrenados e inspecciona el conocimiento aprendido.',
  },
  classification: {
    title: 'ArenaWASM – Clasificación No Lineal 2D en WebAssembly',
    description:
      'Visualiza fronteras de decisión en tiempo real sobre memoria compartida WASM con SolidJS y kernels AssemblyScript.',
  },
  regression: {
    title: 'ArenaWASM – Regresión Continua y Aproximación de Señales',
    description:
      'Entrena modelos de regresión con AdamW, SiLU y Tanh directamente en memoria lineal sin Garbage Collector.',
  },
  autoencoder: {
    title: 'ArenaWASM – Autoencoder 8D→2D y Proyección Latente',
    description:
      'Comprime vectores en espacio latente 2D y reconstruye patrones sintéticos en WebAssembly sin copias.',
  },
  benchmark: {
    title: 'ArenaWASM – Benchmark y Medición Zero-Alloc Multi-Kernel',
    description:
      'Mide latencia, throughput en muestras/s, FPS de grilla y descubrimientos SINDy verificando 0 bytes retenidos en Arena.',
  },
  architecture: {
    title: 'ArenaWASM – Arquitectura arena.ts Zero-Alloc y Módulos SolidJS',
    description:
      'Explora el diseño del asignador bump-pointer en AssemblyScript, puente TypedArray sin copias y módulos CSS.',
  },
};

function upsertMeta(attr: 'name' | 'property', key: string, content: string): void {
  let el = document.head.querySelector(`meta[${attr}="${key}"]`) as HTMLMetaElement | null;
  if (!el) {
    el = document.createElement('meta');
    el.setAttribute(attr, key);
    document.head.appendChild(el);
  }
  el.setAttribute('content', content);
}

export function syncPageSeo(tab: ActiveTab): void {
  const meta = TAB_SEO[tab];
  document.title = meta.title;
  upsertMeta('name', 'description', meta.description);
  upsertMeta('property', 'og:title', meta.title);
  upsertMeta('property', 'og:description', meta.description);
  upsertMeta('name', 'twitter:title', meta.title);
  upsertMeta('name', 'twitter:description', meta.description);

  const canonicalUrl = `${window.location.origin}${window.location.pathname}`;
  let canonical = document.head.querySelector('link[rel="canonical"]') as HTMLLinkElement | null;
  if (!canonical) {
    canonical = document.createElement('link');
    canonical.setAttribute('rel', 'canonical');
    document.head.appendChild(canonical);
  }
  canonical.setAttribute('href', canonicalUrl);
  upsertMeta('property', 'og:url', canonicalUrl);
}
