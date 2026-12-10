import { createMemo, createSignal, For, onMount, Show, type Component } from 'solid-js';
import { ArenaAIEngine } from '../../engine/aiEngine';
import {
  generateTrainingTemplateCsv,
  generateTrainingTemplateJson,
  MicroQaAgent,
  parseTrainingListText,
  type BpeMergeRule,
  type QaPrediction,
} from '../../engine/microLlm';
import { updateTelemetrySnapshot } from '../../state/engineStore';
import { downloadTextFile } from '../../utils/csvTools';
import { LossChart, type LossPoint } from '../MetricsChart/LossChart';
import styles from '../../styles/MicroLlmLab.module.css';

interface MicroLlmLabProps {
  engine: ArenaAIEngine;
}

export const MicroLlmLab: Component<MicroLlmLabProps> = (props) => {
  const qaAgent = new MicroQaAgent(props.engine);

  const [preset, setPreset] = createSignal<'default' | 'warehouse'>('default');
  const [qaPrompt, setQaPrompt] = createSignal<string>(
    '¿Cómo evitas fugas de memoria en arena.ts?'
  );
  const [qaPrediction, setQaPrediction] = createSignal<QaPrediction | null>(null);
  const [qaStatus, setQaStatus] = createSignal(qaAgent.getStatus());
  const [qaTopMerges, setQaTopMerges] = createSignal<BpeMergeRule[]>([]);
  const [qaHistory, setQaHistory] = createSignal<LossPoint[]>([]);
  const [trainingBusy, setTrainingBusy] = createSignal(false);
  const [trainProgress, setTrainProgress] = createSignal(0);

  // Lista de conocimiento & aprendizaje
  const [knowledgeFilter, setKnowledgeFilter] = createSignal('');
  const [importMode, setImportMode] = createSignal<'replace' | 'merge'>('replace');
  const [newTopic, setNewTopic] = createSignal('');
  const [newQuestions, setNewQuestions] = createSignal('');
  const [newAnswer, setNewAnswer] = createSignal('');
  const [variationDrafts, setVariationDrafts] = createSignal<Record<string, string>>({});
  const [corpusRev, setCorpusRev] = createSignal(0);
  const [notice, setNotice] = createSignal<string>('');
  const [errorMsg, setErrorMsg] = createSignal<string>('');

  let listFileInput: HTMLInputElement | undefined;
  let modelFileInput: HTMLInputElement | undefined;

  const refreshState = (promptText = qaPrompt()): void => {
    setQaStatus(qaAgent.getStatus());
    setQaTopMerges([...qaAgent.tokenizer.getMerges().slice(0, 14)]);
    setQaPrediction(qaAgent.ask(promptText));
    setCorpusRev((r) => r + 1);
    updateTelemetrySnapshot(props.engine.getTelemetry());
  };

  onMount(() => {
    qaAgent.resetAll('default');
    refreshState(qaPrompt());
  });

  const knowledgeItems = createMemo(() => {
    corpusRev();
    const q = knowledgeFilter().trim().toLowerCase();
    const all = qaAgent.getKnowledgeItems();
    if (!q) return all;
    return all.filter(
      (item) =>
        item.entry.topic.toLowerCase().includes(q) ||
        item.entry.answer.toLowerCase().includes(q) ||
        item.entry.prompts.some((p) => p.toLowerCase().includes(q))
    );
  });

  const handlePresetChange = (next: 'default' | 'warehouse'): void => {
    setPreset(next);
    setErrorMsg('');
    qaAgent.resetAll(next);
    const defaultQuestion =
      next === 'warehouse'
        ? '¿A qué temperatura debe estar la cámara de frío?'
        : '¿Cómo evitas fugas de memoria en arena.ts?';
    setQaPrompt(defaultQuestion);
    setQaHistory([]);
    setNotice(
      next === 'warehouse'
        ? 'Corpus cargado: Soporte Operativo de Almacén (8 temas). Pulsa «1. Aprender BPE» y «2. Entrenar Red Q&A».'
        : 'Corpus cargado: ArenaWASM (12 temas). Pulsa «1. Aprender BPE» y «2. Entrenar Red Q&A».'
    );
    refreshState(defaultQuestion);
  };

  const handleLearnBpe = (): void => {
    setErrorMsg('');
    const res = qaAgent.learnTokenizer(88);
    setNotice(
      `Tokenizador BPE entrenado: ${res.mergeCount} reglas de fusión y vocabulario de ${res.vocabSize} tokens.`
    );
    refreshState();
  };

  const handleTrainQa = async (): Promise<void> => {
    if (trainingBusy()) return;
    setErrorMsg('');
    setTrainingBusy(true);
    setTrainProgress(5);
    try {
      if (!qaAgent.getStatus().tokenizerReady) {
        qaAgent.learnTokenizer(88);
      }
      const stats = await qaAgent.trainQaModelAsync(50, (pct) => setTrainProgress(pct));
      setQaHistory((prev) => [
        ...prev.slice(-24),
        { step: prev.length + 1, loss: Number(stats.loss.toFixed(4)) },
      ]);
      setNotice(
        `Red Q&A entrenada en WASM: precisión ${(stats.accuracy * 100).toFixed(0)}% · Loss ${stats.loss.toFixed(3)}. Ya puedes descargar el modelo entrenado.`
      );
      refreshState();
    } finally {
      setTrainingBusy(false);
    }
  };

  const handleAsk = (overridePrompt?: string): void => {
    const q = (overridePrompt ?? qaPrompt()).trim();
    if (!q) return;
    if (overridePrompt) setQaPrompt(overridePrompt);
    setQaPrediction(qaAgent.ask(q));
    updateTelemetrySnapshot(props.engine.getTelemetry());
  };

  const handleAddCustom = (e: Event): void => {
    e.preventDefault();
    setErrorMsg('');
    const ok = qaAgent.addCustomQa(newQuestions(), newAnswer(), newTopic());
    if (!ok) {
      setErrorMsg(
        'Completa preguntas y respuesta (máximo 32 temas en la red). Puedes separar varias preguntas con |.'
      );
      return;
    }
    setNewTopic('');
    setNewQuestions('');
    setNewAnswer('');
    setNotice(
      'Nuevo conocimiento añadido como Pendiente de entrenar. Pulsa «1. Aprender BPE» y «2. Entrenar Red Q&A».'
    );
    refreshState();
  };

  const handleUploadTrainingList = async (e: Event): Promise<void> => {
    const input = e.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    setErrorMsg('');
    try {
      const text = await file.text();
      const entries = parseTrainingListText(text, file.name);
      const totalCount = qaAgent.loadTrainingCorpus(entries, importMode());
      const firstPrompt = entries[0]?.prompts[0] ?? qaPrompt();
      setQaPrompt(firstPrompt);
      setQaHistory([]);
      setNotice(
        `Lista "${file.name}" cargada (${entries.length} temas importados · ${totalCount} temas totales). Pulsa «1. Aprender BPE» y «2. Entrenar Red Q&A».`
      );
      refreshState(firstPrompt);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'No se pudo leer la lista de entrenamiento.');
    } finally {
      input.value = '';
    }
  };

  const handleDownloadModel = (): void => {
    setErrorMsg('');
    const bundle = qaAgent.exportBundle();
    const stamp = new Date().toISOString().slice(0, 10);
    downloadTextFile(
      JSON.stringify(bundle, null, 2),
      `modelo-micro-ia-bpe-${stamp}.json`,
      'application/json'
    );
    setNotice(
      bundle.model
        ? `Modelo completo descargado (${bundle.corpus.length} temas, ${bundle.bpe.vocabEntries.length} tokens BPE y pesos WASM entrenados).`
        : `Vocabulario BPE y lista de conocimiento descargados (sin pesos entrenados aún).`
    );
  };

  const handleUploadModel = async (e: Event): Promise<void> => {
    const input = e.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    setErrorMsg('');
    try {
      const text = await file.text();
      const res = qaAgent.importBundle(text);
      const firstPrompt = qaAgent.getCorpus()[0]?.prompts[0] ?? qaPrompt();
      setQaPrompt(firstPrompt);
      setQaHistory([]);
      setNotice(
        res.modelRestored
          ? `Modelo "${file.name}" restaurado directamente en WASM (${res.corpusCount} temas · ${res.vocabSize} tokens BPE). Listo para preguntar.`
          : `Corpus y BPE cargados (${res.corpusCount} temas), sin pesos entrenados: pulsa «2. Entrenar Red Q&A».`
      );
      refreshState(firstPrompt);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Error cargando el archivo de modelo.');
    } finally {
      input.value = '';
    }
  };

  const handleAddVariation = (entryId: string): void => {
    const draft = variationDrafts()[entryId] ?? '';
    if (!qaAgent.addPromptVariation(entryId, draft)) return;
    setVariationDrafts((prev) => ({ ...prev, [entryId]: '' }));
    setNotice('Nueva pregunta añadida al tema. Reentrena para consolidarla en los pesos WASM.');
    refreshState();
  };

  const handleRemoveEntry = (entryId: string): void => {
    if (!qaAgent.removeQaEntry(entryId)) {
      setErrorMsg('Debe haber al menos 2 temas en la base de conocimiento.');
      return;
    }
    setNotice('Tema eliminado de la lista. Reentrena la red para ajustar las clases.');
    refreshState();
  };

  return (
    <section class={styles.wrapper}>
      {/* Barra superior de acciones y estado del modelo */}
      <div class={styles.toolbar}>
        <div class={styles.toolbarMetrics}>
          <span class="tabular">
            Vocab BPE: {qaStatus().vocabSize} · Reglas: {qaStatus().mergeCount}
          </span>
          <span aria-hidden="true">·</span>
          <span class="tabular">
            Conocimiento aprendido: {qaStatus().learnedCount}/{qaStatus().qaCount} temas
          </span>
          <span aria-hidden="true">·</span>
          <span class="tabular">
            {qaStatus().modelReady
              ? `Precisión: ${(qaStatus().accuracy * 100).toFixed(0)}% · Loss ${qaStatus().loss.toFixed(3)}`
              : 'Modelo sin entrenar'}
          </span>
        </div>

        <div class={styles.toolbarActions}>
          <select
            class={styles.select}
            aria-label="Lista base de conocimiento"
            value={preset()}
            onChange={(e) => handlePresetChange(e.currentTarget.value as 'default' | 'warehouse')}
          >
            <option value="default">Base ArenaWASM (12 temas)</option>
            <option value="warehouse">Base Soporte Almacén (8 temas)</option>
          </select>

          <button type="button" class={styles.btnSecondary} onClick={handleLearnBpe}>
            1. Aprender BPE
          </button>

          <button
            type="button"
            class={styles.btnPrimary}
            disabled={trainingBusy()}
            onClick={() => void handleTrainQa()}
          >
            {trainingBusy() ? `Entrenando ${trainProgress()}%...` : '2. Entrenar Red Q&A'}
          </button>

          <button type="button" class={styles.btnSecondary} onClick={handleDownloadModel}>
            Descargar Modelo
          </button>

          <button
            type="button"
            class={styles.btnSecondary}
            onClick={() => modelFileInput?.click()}
          >
            Cargar Modelo
          </button>
          <input
            ref={modelFileInput}
            type="file"
            accept=".json"
            class={styles.hiddenFile}
            onChange={(e) => void handleUploadModel(e)}
          />
        </div>
      </div>

      <Show when={errorMsg()}>
        <div class={`${styles.feedbackBar} ${styles.feedbackError}`} role="alert">
          {errorMsg()}
        </div>
      </Show>

      <Show when={!errorMsg() && notice()}>
        <div class={styles.feedbackBar}>{notice()}</div>
      </Show>

      <div class={styles.twoCol}>
        {/* Columna izquierda: Prueba interactiva, tokenización BPE y métricas */}
        <div class={styles.colStack}>
          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Consultar a la Micro-IA Tokenizada</h2>
                <p class={styles.cardDesc}>
                  Tokeniza texto con reglas BPE aprendidas del corpus e infiere la respuesta sobre
                  la red neuronal [64→96→48→{qaStatus().qaCount}] en WASM.
                </p>
              </div>
            </div>

            <form
              class={styles.promptForm}
              onSubmit={(e) => {
                e.preventDefault();
                handleAsk();
              }}
            >
              <input
                type="text"
                class={styles.input}
                value={qaPrompt()}
                onInput={(e) => {
                  const v = e.currentTarget.value;
                  setQaPrompt(v);
                  setQaPrediction(qaAgent.ask(v));
                }}
                placeholder="Escribe una pregunta o elige una de la lista de conocimiento..."
                aria-label="Pregunta para la Micro-IA"
              />
              <button type="submit" class={styles.btnPrimary}>
                Preguntar
              </button>
            </form>

            <Show when={qaPrediction()}>
              {(pred) => (
                <>
                  <div class={styles.answerPanel}>
                    <div class={styles.answerMeta}>
                      <span class={styles.answerTopic}>Tema detectado: {pred().topic}</span>
                      <span class="tabular">
                        Confianza WASM: {(pred().confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <p class={styles.answerText}>{pred().answer}</p>
                    <div class={styles.altRow}>
                      <span>Otras coincidencias:</span>
                      <For each={pred().alternatives}>
                        {(alt) => (
                          <span class="tabular">
                            {alt.topic} ({(alt.confidence * 100).toFixed(0)}%)
                          </span>
                        )}
                      </For>
                    </div>
                  </div>

                  <div class={styles.subSection}>
                    <span class={styles.statLbl}>
                      Tokenización BPE en vivo ({pred().tokenization.tokens.length} tokens ·
                      compresión {pred().tokenization.compressionRatio.toFixed(2)}×)
                    </span>
                    <div class={styles.tokenStream}>
                      <For each={pred().tokenization.tokens}>
                        {(tok, idx) => (
                          <span class={styles.tokenBox}>
                            <span>{tok}</span>
                            <span class={`${styles.tokenId} tabular`}>
                              #{pred().tokenization.ids[idx()]}
                            </span>
                          </span>
                        )}
                      </For>
                    </div>
                  </div>
                </>
              )}
            </Show>

            <Show when={qaTopMerges().length > 0}>
              <div class={styles.subSection}>
                <span class={styles.statLbl}>
                  Fusiones BPE aprendidas del corpus (par frecuente → subpalabra):
                </span>
                <div class={styles.mergeGrid}>
                  <For each={qaTopMerges()}>
                    {(m) => (
                      <div class={styles.mergeItem}>
                        <span>
                          {m.left}+{m.right}→{m.merged}
                        </span>
                        <span class="tabular">×{m.freq}</span>
                      </div>
                    )}
                  </For>
                </div>
              </div>
            </Show>
          </div>

          <div class={styles.card}>
            <div class={styles.statGrid}>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Vocabulario BPE</span>
                <div class={`${styles.statNum} tabular`}>{qaStatus().vocabSize} tokens</div>
              </div>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Temas aprendidos</span>
                <div class={`${styles.statNum} tabular`}>
                  {qaStatus().learnedCount} / {qaStatus().qaCount}
                </div>
              </div>
              <div class={styles.statItem}>
                <span class={styles.statLbl}>Precisión / Loss</span>
                <div class={`${styles.statNum} tabular`}>
                  {qaStatus().modelReady
                    ? `${(qaStatus().accuracy * 100).toFixed(0)}% · ${qaStatus().loss.toFixed(3)}`
                    : 'Sin entrenar'}
                </div>
              </div>
            </div>

            <LossChart
              history={qaHistory()}
              label="Pérdida Cross-Entropy de la Red Q&A por ciclo de entrenamiento"
            />
          </div>
        </div>

        {/* Columna derecha: Cargar lista de entrenamiento + Lista de conocimiento aprendido */}
        <div class={styles.colStack}>
          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>Cargar Lista de Entrenamiento (CSV / JSON)</h2>
                <p class={styles.cardDesc}>
                  Importa tus propias listas de preguntas y respuestas o descarga una plantilla lista
                  para editar (hasta 32 temas por modelo).
                </p>
              </div>
            </div>

            <div class={styles.rowActions}>
              <select
                class={styles.select}
                aria-label="Modo de importación de lista"
                value={importMode()}
                onChange={(e) => setImportMode(e.currentTarget.value as 'replace' | 'merge')}
              >
                <option value="replace">Reemplazar lista actual</option>
                <option value="merge">Combinar con lista actual</option>
              </select>

              <button
                type="button"
                class={styles.btnPrimary}
                onClick={() => listFileInput?.click()}
              >
                Subir Lista (.csv / .json)
              </button>
              <input
                ref={listFileInput}
                type="file"
                accept=".csv,.json,.txt"
                class={styles.hiddenFile}
                onChange={(e) => void handleUploadTrainingList(e)}
              />

              <button
                type="button"
                class={styles.btnSecondary}
                onClick={() =>
                  downloadTextFile(
                    generateTrainingTemplateCsv(),
                    'plantilla-entrenamiento-micro-ia.csv',
                    'text/csv'
                  )
                }
              >
                Plantilla CSV
              </button>

              <button
                type="button"
                class={styles.btnSecondary}
                onClick={() =>
                  downloadTextFile(
                    generateTrainingTemplateJson(),
                    'plantilla-entrenamiento-micro-ia.json',
                    'application/json'
                  )
                }
              >
                Plantilla JSON
              </button>
            </div>

            <form class={styles.teachForm} onSubmit={handleAddCustom}>
              <input
                type="text"
                class={styles.input}
                value={newTopic()}
                onInput={(e) => setNewTopic(e.currentTarget.value)}
                placeholder="Tema (ej. Devoluciones)"
                aria-label="Tema del nuevo conocimiento"
              />
              <input
                type="text"
                class={styles.input}
                value={newQuestions()}
                onInput={(e) => setNewQuestions(e.currentTarget.value)}
                placeholder="Preguntas separadas por | ..."
                aria-label="Preguntas ejemplo"
              />
              <input
                type="text"
                class={`${styles.input} ${styles.fullSpan}`}
                value={newAnswer()}
                onInput={(e) => setNewAnswer(e.currentTarget.value)}
                placeholder="Qué debe responder la Micro-IA sobre este tema..."
                aria-label="Respuesta esperada"
              />
              <button type="submit" class={`${styles.btnSecondary} ${styles.fullSpan}`}>
                Añadir tema a la lista de aprendizaje
              </button>
            </form>
          </div>

          <div class={styles.card}>
            <div class={styles.cardHeader}>
              <div>
                <h2 class={styles.cardTitle}>
                  Lista de Conocimiento y Aprendizaje ({knowledgeItems().length} temas)
                </h2>
                <p class={styles.cardDesc}>
                  Consulta qué sabe actualmente la IA y haz clic en cualquier pregunta sugerida para
                  probar su respuesta al instante.
                </p>
              </div>
              <input
                type="search"
                class={styles.input}
                value={knowledgeFilter()}
                onInput={(e) => setKnowledgeFilter(e.currentTarget.value)}
                placeholder="Buscar tema, respuesta o pregunta..."
                aria-label="Filtrar lista de conocimiento"
              />
            </div>

            <div class={styles.knowledgeList}>
              <For each={knowledgeItems()}>
                {(item) => (
                  <article class={styles.knowledgeRow}>
                    <div class={styles.knowledgeHead}>
                      <span class={styles.knowledgeTitle}>{item.entry.topic}</span>
                      <div class={styles.knowledgeMeta}>
                        <span class={item.isLearned ? styles.statusLearned : styles.statusPending}>
                          {item.isLearned ? 'Aprendido en red' : 'Pendiente de entrenar'}
                        </span>
                        <span aria-hidden="true">·</span>
                        <span class="tabular">{item.entry.prompts.length} preguntas</span>
                        <button
                          type="button"
                          class={styles.miniBtn}
                          onClick={() => handleRemoveEntry(item.entry.id)}
                          aria-label={`Eliminar tema ${item.entry.topic}`}
                        >
                          Quitar
                        </button>
                      </div>
                    </div>

                    <p class={styles.knowledgeAnswer}>
                      <strong>Qué sabe:</strong> {item.entry.answer}
                    </p>

                    <div class={styles.promptsRow}>
                      <span class={styles.statLbl}>Qué puedes preguntar:</span>
                      <For each={item.entry.prompts}>
                        {(prompt) => (
                          <button
                            type="button"
                            class={styles.promptChipBtn}
                            onClick={() => handleAsk(prompt)}
                          >
                            {prompt}
                          </button>
                        )}
                      </For>
                    </div>

                    <form
                      class={styles.inlineMiniForm}
                      onSubmit={(e) => {
                        e.preventDefault();
                        handleAddVariation(item.entry.id);
                      }}
                    >
                      <input
                        type="text"
                        class={styles.miniInput}
                        value={variationDrafts()[item.entry.id] ?? ''}
                        onInput={(e) =>
                          setVariationDrafts((prev) => ({
                            ...prev,
                            [item.entry.id]: e.currentTarget.value,
                          }))
                        }
                        placeholder="Agregar otra forma de preguntar este tema..."
                        aria-label={`Agregar pregunta para ${item.entry.topic}`}
                      />
                      <button type="submit" class={styles.miniBtn}>
                        + Pregunta
                      </button>
                    </form>
                  </article>
                )}
              </For>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
