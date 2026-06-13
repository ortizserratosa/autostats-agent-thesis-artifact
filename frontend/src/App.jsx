import { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';

import {
  describeAnswerValidation,
  describeExecution,
  describeValidator,
  fallbackText,
  formatLatency,
  formatMetricValue,
  formatTokenUsage,
} from './presentation.js';

const API_BASE = import.meta.env.VITE_API_BASE ?? '';
const DEFAULT_TARGET = 'target';
const DEFAULT_QUESTION = 'Recommend the most appropriate predictive workflow for this dataset, explain why it fits, and tell me how to run it in Python or R.';
const INITIAL_MESSAGES = [
  {
    role: 'assistant',
    content:
      'Upload a tabular dataset, name the target column, and ask your question in plain language. I will return a natural-language recommendation first and keep the technical artifacts available for inspection.',
  },
];

const ARTIFACT_LABELS = {
  recommendation_json: 'Recommendation JSON',
  recommendation_markdown: 'Recommendation markdown',
  natural_language_answer: 'Natural-language answer',
  metadata: 'Answer metadata',
  validator_report: 'Validator report',
  evidence: 'Evidence summary',
  diagnostics: 'Diagnostics summary',
};

function MessageBubble({ message }) {
  return (
    <article className={`message ${message.role}`}>
      <div className="message-meta">{message.role === 'assistant' ? 'AutoStats-Agent' : 'You'}</div>
      <div className="message-body">
        {message.role === 'assistant' ? <ReactMarkdown>{message.content}</ReactMarkdown> : <p>{message.content}</p>}
      </div>
    </article>
  );
}

function DetailBlock({ title, children }) {
  return (
    <section className="detail-block">
      <h3>{title}</h3>
      {children}
    </section>
  );
}

function JsonPanel({ value }) {
  return <pre>{JSON.stringify(value, null, 2)}</pre>;
}

function artifactHref(path) {
  return `${API_BASE}/api/artifact?path=${encodeURIComponent(path)}`;
}

export default function App() {
  const [messages, setMessages] = useState(INITIAL_MESSAGES);
  const [datasetFile, setDatasetFile] = useState(null);
  const [target, setTarget] = useState(DEFAULT_TARGET);
  const [question, setQuestion] = useState(DEFAULT_QUESTION);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [errorMessage, setErrorMessage] = useState('');
  const [lastResponse, setLastResponse] = useState(null);
  const endOfMessagesRef = useRef(null);

  useEffect(() => {
    endOfMessagesRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, isSubmitting]);

  async function handleSubmit(event) {
    event.preventDefault();
    if (!datasetFile) {
      setErrorMessage('Select a CSV or Parquet dataset before sending a request.');
      return;
    }
    if (!target.trim()) {
      setErrorMessage('Provide the target column name.');
      return;
    }
    if (!question.trim()) {
      setErrorMessage('Ask a question so the backend can run the workflow.');
      return;
    }

    const userMessage = { role: 'user', content: question.trim() };
    const formData = new FormData();
    formData.append('dataset_file', datasetFile);
    formData.append('target', target.trim());
    formData.append('question', question.trim());
    formData.append('target_coverage', '0.9');
    formData.append('llm_provider', 'ollama');
    formData.append('retrieval_backend', 'chroma');

    setMessages((current) => [...current, userMessage]);
    setErrorMessage('');
    setIsSubmitting(true);

    try {
      const response = await fetch(`${API_BASE}/api/recommend`, {
        method: 'POST',
        body: formData,
      });
      const payload = await response.json().catch(() => ({ detail: 'The backend returned a non-JSON response.' }));
      if (!response.ok) {
        throw new Error(payload.detail || 'The backend request failed.');
      }
      setLastResponse(payload);
      setMessages((current) => [...current, { role: 'assistant', content: payload.answer_markdown }]);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'The backend request failed.';
      setErrorMessage(message);
    } finally {
      setIsSubmitting(false);
    }
  }

  const diagnostics = lastResponse?.diagnostics_summary ?? {};
  const execution = lastResponse?.execution ?? {};
  const metadata = lastResponse?.metadata ?? {};
  const recommendation = lastResponse?.recommendation ?? {};
  const validator = lastResponse?.validator ?? {};
  const artifactEntries = Object.entries(lastResponse?.artifact_paths ?? {});
  const answerValidation = describeAnswerValidation(metadata);
  const executionDetails = describeExecution(execution);
  const validatorStatus = describeValidator(validator);

  return (
    <div className="shell">
      <header className="app-header">
        <div>
          <p className="eyebrow">AutoStats-Agent</p>
          <h1>Model recommendation workbench</h1>
        </div>
        <p>
          Upload a tabular dataset, ask in plain language, and inspect the evidence, diagnostics, and artifacts from the same run.
        </p>
      </header>

      <main className="layout">
        <section className="chat-panel card">
          <div className="section-topline">
            <span>Conversation</span>
            <span className="status-pill">{datasetFile ? datasetFile.name : 'No dataset selected yet'}</span>
          </div>

          <div className="messages">
            {messages.map((message, index) => (
              <MessageBubble key={`${message.role}-${index}`} message={message} />
            ))}
            {isSubmitting ? (
              <article className="message assistant loading">
                <div className="message-meta">AutoStats-Agent</div>
                <div className="message-body">
                  <p>Running the workflow and drafting the recommendation...</p>
                </div>
              </article>
            ) : null}
            <div ref={endOfMessagesRef} />
          </div>

          <form className="composer" onSubmit={handleSubmit}>
            <label className="field file-field">
              <span>Dataset</span>
              <input
                type="file"
                accept=".csv,.parquet"
                onChange={(event) => setDatasetFile(event.target.files?.[0] ?? null)}
                disabled={isSubmitting}
              />
            </label>

            <div className="field-row">
              <label className="field compact-field">
                <span>Target column</span>
                <input value={target} onChange={(event) => setTarget(event.target.value)} disabled={isSubmitting} />
              </label>
              <div className="runtime-note">
                <strong>Runtime</strong>
                <p>Local LLM answer, vector retrieval, validator gate, and downloadable reports.</p>
              </div>
            </div>

            <label className="field">
              <span>Question</span>
              <textarea rows="4" value={question} onChange={(event) => setQuestion(event.target.value)} disabled={isSubmitting} />
            </label>

            {errorMessage ? <div className="error-banner">{errorMessage}</div> : null}

            <div className="composer-actions">
              <p>The visible response is natural-language-first. Technical details stay available in the side panel.</p>
              <button type="submit" disabled={isSubmitting}>
                {isSubmitting ? 'Analyzing…' : 'Send request'}
              </button>
            </div>
          </form>
        </section>

        <aside className="details-panel card">
          <div className="section-topline">
            <span>Technical details</span>
            <span className="status-pill alt">Validator {validatorStatus.toLowerCase()}</span>
          </div>

          {lastResponse ? (
            <>
              <DetailBlock title="Recommendation snapshot">
                <dl className="metric-grid">
                  <div>
                    <dt>Suggested family</dt>
                    <dd>{fallbackText(recommendation.primary_model_family)}</dd>
                  </div>
                  <div>
                    <dt>Primary methods</dt>
                    <dd>{fallbackText((recommendation.primary_methods ?? []).join(', '))}</dd>
                  </div>
                  <div>
                    <dt>Workflow ready</dt>
                    <dd>{diagnostics.workflow_ready ? 'Yes' : 'No'}</dd>
                  </div>
                  <div>
                    <dt>Target</dt>
                    <dd>{fallbackText(diagnostics.target)}</dd>
                  </div>
                </dl>
              </DetailBlock>

              <DetailBlock title="Answer and runtime">
                <dl className="metric-grid compact">
                  <div>
                    <dt>Validator</dt>
                    <dd>{validatorStatus}</dd>
                  </div>
                  <div>
                    <dt>Answer source</dt>
                    <dd>{answerValidation.sourceLabel}</dd>
                  </div>
                  <div>
                    <dt>Answer validation</dt>
                    <dd>{answerValidation.validationLabel}</dd>
                  </div>
                  <div>
                    <dt>LLM model</dt>
                    <dd>{fallbackText(metadata.llm_model_used)}</dd>
                  </div>
                  <div>
                    <dt>LLM repair attempts</dt>
                    <dd>{answerValidation.attemptLabel}</dd>
                  </div>
                  <div>
                    <dt>Answer latency</dt>
                    <dd>{formatLatency(metadata.latency_seconds)}</dd>
                  </div>
                  <div>
                    <dt>Token usage</dt>
                    <dd>{formatTokenUsage(metadata.token_usage, metadata.token_usage_unavailable_reason)}</dd>
                  </div>
                  <div>
                    <dt>Retrieval</dt>
                    <dd>{fallbackText(metadata.retrieval_backend_used)}</dd>
                  </div>
                </dl>
                {metadata.user_visible_message ? <p className="detail-note">{metadata.user_visible_message}</p> : null}
                {metadata.retrieval_fallback_used ? (
                  <p className="detail-note">Retrieval used the fallback path: {fallbackText(metadata.retrieval_fallback_reason)}</p>
                ) : null}
              </DetailBlock>

              <DetailBlock title="Execution">
                <dl className="metric-grid compact">
                  <div>
                    <dt>Execution status</dt>
                    <dd>{executionDetails.statusLabel}</dd>
                  </div>
                  <div>
                    <dt>Selected executor model</dt>
                    <dd>{executionDetails.selectedModelLabel}</dd>
                  </div>
                </dl>
                {execution.selected_executor_reason ? <p className="detail-note">{execution.selected_executor_reason}</p> : null}
                {executionDetails.metricsAvailable ? (
                  <dl className="metric-grid execution-metrics">
                    <div>
                      <dt>Test RMSE</dt>
                      <dd>{formatMetricValue(execution.test_rmse)}</dd>
                    </div>
                    <div>
                      <dt>Test R²</dt>
                      <dd>{formatMetricValue(execution.test_r2)}</dd>
                    </div>
                    <div>
                      <dt>Target coverage</dt>
                      <dd>{formatMetricValue(execution.target_coverage)}</dd>
                    </div>
                    <div>
                      <dt>Empirical coverage</dt>
                      <dd>{formatMetricValue(execution.empirical_coverage)}</dd>
                    </div>
                    <div>
                      <dt>Average interval width</dt>
                      <dd>{formatMetricValue(execution.average_interval_width)}</dd>
                    </div>
                  </dl>
                ) : (
                  <div className="metric-note">
                    <p>{executionDetails.metricsMessage}</p>
                    <p>Reason: {executionDetails.metricsReason}</p>
                  </div>
                )}
              </DetailBlock>

              <DetailBlock title="Artifacts">
                {artifactEntries.length ? (
                  <div className="artifact-list">
                    {artifactEntries.map(([key, path]) => (
                      <a key={key} href={artifactHref(path)} target="_blank" rel="noreferrer" className="artifact-link">
                        {ARTIFACT_LABELS[key] || key}
                      </a>
                    ))}
                  </div>
                ) : (
                  <p>No artifact files were returned for this run.</p>
                )}
              </DetailBlock>

              <details className="expander">
                <summary>Evidence sources</summary>
                <JsonPanel value={lastResponse.evidence_sources} />
              </details>

              <details className="expander">
                <summary>Diagnostics JSON</summary>
                <JsonPanel value={diagnostics} />
              </details>

              <details className="expander">
                <summary>Validator JSON</summary>
                <JsonPanel value={validator} />
              </details>
            </>
          ) : (
            <div className="empty-state">
              <p>The first completed request will populate metrics, evidence, and artifact download links here.</p>
            </div>
          )}
        </aside>
      </main>
    </div>
  );
}
