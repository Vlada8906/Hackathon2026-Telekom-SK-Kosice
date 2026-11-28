import { useMemo, useState } from "react";
import { ArrowRight, FlaskConical, Search, Sparkles, TriangleAlert } from "lucide-react";
import { aiCases } from "../data/clinicalData.js";

const caseFilters = ["All cases", "Needs review", "Monitoring", "Resolved"];

function caseStatusClass(status) {
  if (status === "Resolved") return "status-stable";
  if (status === "Needs review") return "status-review";
  return "status-upcoming";
}

export default function AICases({ onOpenPatient, onStartVisit }) {
  const [filter, setFilter] = useState("All cases");
  const [query, setQuery] = useState("");
  const [selectedId, setSelectedId] = useState(aiCases[0].id);

  const filteredCases = useMemo(() => aiCases.filter((item) => {
    const searchable = `${item.patient} ${item.title} ${item.summary} ${item.tags.join(" ")}`.toLowerCase();
    const matchesQuery = searchable.includes(query.toLowerCase().trim());
    const matchesFilter =
      filter === "All cases" ||
      (filter === "Needs review" && item.status === "Needs review") ||
      (filter === "Monitoring" && item.status === "Monitoring") ||
      (filter === "Resolved" && item.status === "Resolved");
    return matchesQuery && matchesFilter;
  }), [filter, query]);

  const selected = filteredCases.find((item) => item.id === selectedId) ?? filteredCases[0] ?? null;

  return (
    <div className="page-wrap">
      <div className="title-row">
        <div>
          <div className="eyebrow">DECISION SUPPORT</div>
          <h1 className="page-title">AI Cases</h1>
          <p className="page-subtitle">Saved reasoning traces, rejected traps and open contradictions.</p>
        </div>
        <span className="count-label">{aiCases.filter((item) => item.status === "Needs review").length} need review</span>
      </div>

      <div className="stats-grid stats-grid-4">
        <div className="card stat-card">
          <span className="stat-label">Open cases</span>
          <div className="stat-value">4</div>
          <span className="stat-meta">Across 4 patients</span>
        </div>
        <div className="card stat-card">
          <span className="stat-label">Traps caught</span>
          <div className="stat-value">4</div>
          <span className="stat-meta stat-meta-blue">1 this week</span>
        </div>
        <div className="card stat-card">
          <span className="stat-label">Contradictions</span>
          <div className="stat-value">4</div>
          <span className="stat-meta stat-meta-warn">2 unresolved</span>
        </div>
        <div className="card stat-card">
          <span className="stat-label">Avg. confidence</span>
          <div className="stat-value">68%</div>
          <span className="stat-meta">Illustrative scores</span>
        </div>
      </div>

      <div className="toolbar-row">
        <div className="chip-row" role="group" aria-label="Filter AI cases">
          {caseFilters.map((item) => (
            <button
              type="button"
              key={item}
              className={`chip ${filter === item ? "active" : ""}`}
              aria-pressed={filter === item}
              onClick={() => setFilter(item)}
            >
              {item}
            </button>
          ))}
        </div>
        <label className="input-wrap toolbar-search">
          <Search aria-hidden="true" />
          <input
            className="filter-input"
            type="search"
            placeholder="Search cases or patients"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            aria-label="Search AI cases"
          />
        </label>
      </div>

      <div className="module-grid module-grid-wide">
        <section>
          <h2 className="section-heading">Case archive <span className="muted">{filteredCases.length} shown</span></h2>
          <div className="case-list">
            {filteredCases.length ? filteredCases.map((item) => (
              <button
                type="button"
                key={item.id}
                className={`card case-item ${selected.id === item.id ? "selected" : ""}`}
                onClick={() => setSelectedId(item.id)}
              >
                <span className="case-item-top">
                  <span className="case-patient">{item.patient} · {item.age}y</span>
                  <span className={`status-pill ${caseStatusClass(item.status)}`}>{item.status}</span>
                </span>
                <span className="case-title">{item.title}</span>
                <span className="case-summary">{item.summary}</span>
                <span className="case-item-bottom">
                  <span className="case-tags">
                    {item.tags.map((tag) => <span className="tag" key={tag}>{tag}</span>)}
                  </span>
                  <span className="case-confidence">{item.confidence}%</span>
                </span>
                <span className="case-meta">{item.date} · {item.created}</span>
              </button>
            )) : <div className="card empty-state">No cases match this filter.</div>}
          </div>
        </section>

        <aside className="analysis-stack">
          {selected ? (
            <article className="card case-detail">
              <div className="detail-head">
                <div>
                  <span className="eyebrow">{selected.date} · {selected.patient}</span>
                  <h2 className="detail-title">{selected.title}</h2>
                </div>
                <span className={`status-pill ${caseStatusClass(selected.status)}`}>{selected.status}</span>
              </div>
              <p className="detail-summary">{selected.summary}</p>

              <div className="case-alert trap-mini">
                <div className="case-alert-head"><TriangleAlert /> Obvious trap</div>
                <strong>{selected.trapTitle}</strong>
                <p>{selected.trapReason}</p>
              </div>
              <div className="case-alert contradiction-mini">
                <div className="case-alert-head"><FlaskConical /> Data contradiction</div>
                <p>{selected.contradiction}</p>
              </div>

              <div className="detail-section-title">Working hypotheses</div>
              <div className="evidence-mini-list">
                {selected.hypotheses.map((hypothesis, index) => (
                  <div className="case-hypothesis" key={hypothesis.title}>
                    <div className="case-hypothesis-top">
                      <strong>{hypothesis.title}</strong>
                      <span className={index === 0 ? "primary-score" : ""}>{hypothesis.score}%</span>
                    </div>
                    <div className="mini-progress">
                      <span className={`mini-progress-fill ${index === 0 ? "primary" : ""}`} style={{ width: `${hypothesis.score}%` }} />
                    </div>
                    <p>{hypothesis.summary}</p>
                  </div>
                ))}
              </div>

              <div className="next-step">
                <Sparkles />
                <div><strong>Suggested next step</strong><p>{selected.nextStep}</p></div>
              </div>

              <div className="detail-actions">
                <button type="button" className="secondary-button" onClick={() => onOpenPatient(selected.patientId)}>
                  Open record <ArrowRight />
                </button>
                <button type="button" className="primary-button" onClick={() => onStartVisit(selected.patientId)}>
                  Start new visit
                </button>
              </div>
            </article>
          ) : (
            <div className="card empty-state">Select a case to inspect the reasoning trace.</div>
          )}
        </aside>
      </div>

      <p className="module-footnote">Sample cases · illustrative scores · for clinician review, not a diagnosis.</p>
    </div>
  );
}
