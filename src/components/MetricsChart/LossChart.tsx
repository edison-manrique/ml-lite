import { createMemo, Show, type Component } from 'solid-js';
import styles from '../../styles/LossChart.module.css';

export interface LossPoint {
  step: number;
  loss: number;
}

interface LossChartProps {
  history: readonly LossPoint[];
  label: string;
}

export const LossChart: Component<LossChartProps> = (props) => {
  const width = 460;
  const height = 150;
  const padX = 36;
  const padY = 16;

  const chartBounds = createMemo(() => {
    const pts = props.history;
    if (pts.length === 0) {
      return { minLoss: 0, maxLoss: 1, minStep: 0, maxStep: 1 };
    }
    let maxL = 0.05;
    let minL = Number.POSITIVE_INFINITY;
    for (const p of pts) {
      if (p.loss > maxL) maxL = p.loss;
      if (p.loss < minL) minL = p.loss;
    }
    if (!Number.isFinite(minL)) minL = 0;
    const span = Math.max(0.01, maxL - minL);
    return {
      minLoss: Math.max(0, minL - span * 0.08),
      maxLoss: maxL + span * 0.08,
      minStep: pts[0].step,
      maxStep: Math.max(pts[0].step + 1, pts[pts.length - 1].step),
    };
  });

  const polylinePoints = createMemo(() => {
    const pts = props.history;
    if (pts.length < 2) return '';
    const b = chartBounds();
    const innerW = width - padX * 2;
    const innerH = height - padY * 2;

    return pts
      .map((p) => {
        const nx = (p.step - b.minStep) / (b.maxStep - b.minStep);
        const ny = (p.loss - b.minLoss) / (b.maxLoss - b.minLoss);
        const cx = padX + nx * innerW;
        const cy = padY + (1 - ny) * innerH;
        return `${cx.toFixed(1)},${cy.toFixed(1)}`;
      })
      .join(' ');
  });

  return (
    <div class={styles.wrapper}>
      <div class={styles.captionRow}>
        <span class={styles.label}>{props.label}</span>
        <Show when={props.history.length > 0}>
          <span class={`${styles.latestValue} tabular`}>
            {props.history[props.history.length - 1].loss.toFixed(5)}
          </span>
        </Show>
      </div>

      <Show
        when={props.history.length >= 2}
        fallback={<div class={styles.empty}>Ejecuta pasos de entrenamiento para trazar la convergencia.</div>}
      >
        <svg
          class={styles.svg}
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label="Curva de pérdida durante entrenamiento"
        >
          <line
            x1={padX}
            y1={padY}
            x2={padX}
            y2={height - padY}
            stroke="var(--border-strong)"
            stroke-width="1"
          />
          <line
            x1={padX}
            y1={height - padY}
            x2={width - padX}
            y2={height - padY}
            stroke="var(--border-strong)"
            stroke-width="1"
          />
          <line
            x1={padX}
            y1={height / 2}
            x2={width - padX}
            y2={height / 2}
            stroke="var(--border-hairline)"
            stroke-dasharray="4 4"
            stroke-width="1"
          />
          <polyline
            fill="none"
            stroke="var(--accent-primary)"
            stroke-width="2"
            stroke-linejoin="round"
            stroke-linecap="round"
            points={polylinePoints()}
          />
          <text x={padX - 6} y={padY + 4} text-anchor="end" class={styles.axisText}>
            {chartBounds().maxLoss.toFixed(2)}
          </text>
          <text x={padX - 6} y={height - padY} text-anchor="end" class={styles.axisText}>
            {chartBounds().minLoss.toFixed(2)}
          </text>
        </svg>
      </Show>
    </div>
  );
};
