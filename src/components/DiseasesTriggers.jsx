import { useMemo, useState } from "react";
import { ArrowRight, Search, Sparkles, TrendingDown, TrendingUp, Zap } from "lucide-react";
import { diseases, triggerWatchlist } from "../data/clinicalData.js";

function TrendBadge({ trend }) {
  if (trend === "Rising this week") {
    return <span className="trend-badge trend-rising"><TrendingUp /> Rising</span>;
  }
  if (trend === "Falling") {
    return <span className="trend-badge trend-falling"><TrendingDown /> Falling</span>;
  }
  if (trend === "Rejected trap") {
    return <span className="trend-badge trend-rejected">Rejected trap</span>;
  }
  return <span className="trend-badge trend-stable">Stable</span>;
}

export default function DiseasesTriggers({ onOpenPatient }) {
  const [selectedId, setSelectedId] = useState(diseases[0].id);
  const [query, setQuery] = useState("");
  const [activeTrigger, setActiveTrigger] = useState("All triggers");

  const triggers = useMemo(
    () => ["All triggers", ...new Set(diseases.flatMap((disease) => disease.triggers))],
    [],
  );

  const filteredDiseases = diseases.filter((disease) => {
    const searchable = `${disease.id} ${disease.name} ${disease.category} ${disease.summary} ${disease.triggers.join(" ")}`.toLowerCase();
    const matchesQuery = searchable.includes(query.toLowerCase().trim());
    const matchesTrigger = activeTrigger === "All triggers" || disease.triggers.includes(activeTrigger);
    return matchesQuery && matchesTrigger;
  });

  const selected = filteredDiseases.find((disease) => disease.id === selectedId) ?? filteredDiseases[0] ?? diseases[0];

  return (
    <div className="page-wrap">
      <div className="title-row">
        <div>
          <div className="eyebrow">KNOWLEDGE BASE</div>
          <h1 className="page-title">Diseases &amp; Triggers</h1>
          <p className="page-subtitle">Recurring patterns from Marek&apos;s timeline, ranked by supporting evidence.</p>
        </div>
        <span className="count-label">{diseases.length} tracked conditions</span>
      </div>

      <div className="stats-grid stats-grid-3">
        <div className="card stat-card">
          <span className="stat-label">Active hypotheses</span>
          <div className="stat-value">3</div>
          <span className="stat-meta stat-meta-blue">Reflux, dehydration, sleep debt</span>
        </div>
        <div className="card stat-card">
          <span className="stat-label">Trigger signals</span>
          <div className="stat-value">4</div>
          <span className="stat-meta stat-meta-warn">2 rising this week</span>
        </div>
        <div className="card stat-card">
          <span className="stat-label">Rejected anchors</span>
          <div className="stat-value">1</div>
          <span className="stat-meta">Viral pharyngitis · 8%</span>
        </div>
      </div>

      <div className="input-wrap module-search">
        <Search aria-hidden="true" />
        <input
          className="filter-input"
          type="search"
          placeholder="Search diseases, triggers or evidence"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          aria-label="Search diseases and triggers"
        />
      </div>

      <div className="chip-row trigger-filter" role="group" aria-label="Filter by trigger">
        {triggers.map((trigger) => (
          <button
            type="button"
            key={trigger}
            className={`chip ${activeTrigger === trigger ? "active" : ""}`}
            aria-pressed={activeTrigger === trigger}
            onClick={() => setActiveTrigger(trigger)}
          >
            {trigger}
          </button>
        ))}
      </div>

      <div className="module-grid">
        <section>
          <h2 className="section-heading">
            Condition library
            <span className="muted">{filteredDiseases.length} shown</span>
          </h2>
          <div className="disease-list">
            {filteredDiseases.length ? filteredDiseases.map((disease) => (
              <button
                type="button"
                key={disease.id}
                className={`card disease-item ${selected.id === disease.id ? "selected" : ""}`}
                onClick={() => setSelectedId(disease.id)}
              >
                <span className="disease-top">
                  <span>
                    <span className="disease-category">{disease.category}</span>
                    <span className="disease-name">{disease.name}</span>
                  </span>
                  <span className={`disease-score ${disease.score >= 60 ? "primary" : ""}`}>{disease.score}%</span>
                </span>
                <span className="mini-progress">
                  <span className={`mini-progress-fill ${disease.score >= 60 ? "primary" : ""}`} style={{ width: `${disease.score}%` }} />
                </span>
                <span className="disease-bottom">
                  <TrendBadge trend={disease.trend} />
                  <span className="disease-updated">{disease.updated}</span>
                </span>
              </button>
            )) : <div className="card empty-state">No conditions match this filter.</div>}
          </div>
        </section>

        <aside className="analysis-stack">
          <article className="card detail-card">
            <div className="detail-head">
              <div>
                <span className="eyebrow">{selected.category}</span>
                <h2 className="detail-title">{selected.name}</h2>
              </div>
              <div className="detail-score">
                <strong>{selected.score}%</strong>
                <span>likelihood</span>
              </div>
            </div>
            <div className="mini-progress detail-progress">
              <span className={`mini-progress-fill ${selected.score >= 60 ? "primary" : ""}`} style={{ width: `${selected.score}%` }} />
            </div>
            <p className="detail-summary">{selected.summary}</p>
            <div className="detail-section-title">Common triggers</div>
            <div className="chip-row">
              {selected.triggers.map((trigger) => <span className="chip chip-static" key={trigger}>{trigger}</span>)}
            </div>
            <div className="detail-section-title">Supporting evidence</div>
            <div className="evidence-mini-list">
              {selected.evidence.map((item) => (
                <div className="evidence-mini-row" key={item.label}>
                  <span>{item.label}</span>
                  <strong>{item.detail}</strong>
                </div>
              ))}
            </div>
            <div className="detail-actions">
              <button type="button" className="primary-button" onClick={() => onOpenPatient(selected.linkedPatientId)}>
                Open {selected.linkedPatientName}&apos;s record <ArrowRight />
              </button>
            </div>
          </article>

          <article className="card watchlist-card">
            <h2 className="section-heading"><Zap /> Trigger watchlist</h2>
            {triggerWatchlist.map((item) => (
              <div className="watchlist-row" key={item.label}>
                <div>
                  <div className="watchlist-label">{item.label}</div>
                  <div className="watchlist-note">{item.note}</div>
                </div>
                <span className="watchlist-count">{item.cases} {item.cases === 1 ? "case" : "cases"}</span>
              </div>
            ))}
            <p className="watchlist-footer"><Sparkles /> Triggers are refreshed after each analyzed visit.</p>
          </article>
        </aside>
      </div>
    </div>
  );
}
