import { useMemo, useState } from "react";
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  Beaker,
  CalendarDays,
  Check,
  ChevronDown,
  ClipboardList,
  Plus,
  Search,
  Sparkles,
  Users,
} from "lucide-react";
import { analyzeVisit, fetchClarifyingQuestions, getStarterQuestions } from "./services/aiService.js";
import AICases from "./components/AICases.jsx";
import DiseasesTriggers from "./components/DiseasesTriggers.jsx";
import LabsWearables from "./components/LabsWearables.jsx";
import TodaysVisits from "./components/TodaysVisits.jsx";
import { patientRecords } from "./data/clinicalData.js";

const patients = [
  { id: "marek", name: "Marek", age: 28, status: "Review" },
  { id: "anika", name: "Anika", age: 34, status: "Stable" },
  { id: "tomasz", name: "Tomasz", age: 46, status: "Stable" },
  { id: "ewa", name: "Ewa", age: 61, status: "Stable" },
];

const defaultAnswers = { q1: "Yes", q2: "Yes", q3: "No" };
const currentVisit = { iso: "2026-11-18", label: "Nov 18, 2026" };
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

const fallbackRecord = { vitals: "No vitals recorded", defaultSymptoms: "", lifestyle: [], visits: [] };

function formatDate(iso) {
  const [year, month, day] = iso.split("-");
  return `${MONTHS[Number(month) - 1]} ${day}, ${year}`;
}

function formatMonth(iso) {
  const [year, month] = iso.split("-");
  return `${MONTHS[Number(month) - 1]} ${year}`;
}

const navItems = [
  { id: "patients", label: "Patients", Icon: Users, count: String(patients.length) },
  { id: "diseases", label: "Diseases & Triggers", Icon: Activity },
  { id: "visits", label: "Today's Visits", Icon: CalendarDays },
  { id: "cases", label: "AI Cases", Icon: Sparkles },
  { id: "labs", label: "Labs & Wearables", Icon: Beaker },
];

function App() {
  const [screen, setScreen] = useState("patients");
  const [patientId, setPatientId] = useState("marek");
  const [query, setQuery] = useState("");
  const [selectedMonth, setSelectedMonth] = useState("all");
  const [symptoms, setSymptoms] = useState(patientRecords.marek.defaultSymptoms);
  const [questions, setQuestions] = useState(() => getStarterQuestions("marek"));
  const [answers, setAnswers] = useState(defaultAnswers);
  const [analysis, setAnalysis] = useState(null);
  const [selectedHypothesis, setSelectedHypothesis] = useState(null);
  const [savedVisits, setSavedVisits] = useState({});
  const [completedVisitIds, setCompletedVisitIds] = useState([]);
  const [savedVisit, setSavedVisit] = useState(false);
  const [loadingQuestions, setLoadingQuestions] = useState(false);
  const [loadingAnalysis, setLoadingAnalysis] = useState(false);
  const [error, setError] = useState("");

  const patient = patients.find((item) => item.id === patientId) ?? patients[0];
  const record = patientRecords[patient.id] ?? fallbackRecord;
  const activeNav = ["patients", "record", "newVisit", "analysis"].includes(screen) ? "patients" : screen;

  const visits = useMemo(() => {
    const merged = [...(savedVisits[patient.id] ?? []), ...record.visits].map((visit) => ({
      ...visit,
      date: formatDate(visit.iso),
      month: formatMonth(visit.iso),
    }));
    return merged.sort((a, b) => b.iso.localeCompare(a.iso));
  }, [record.visits, savedVisits, patient.id]);

  const months = useMemo(() => [...new Set(visits.map((visit) => visit.month))], [visits]);

  const filteredVisits = visits.filter((visit) => {
    const matchesQuery = `${visit.title} ${visit.description}`.toLowerCase().includes(query.toLowerCase().trim());
    const matchesMonth = selectedMonth === "all" || visit.month === selectedMonth;
    return matchesQuery && matchesMonth;
  });

  function openPatient(selectedPatient) {
    const id = typeof selectedPatient === "string" ? selectedPatient : selectedPatient.id;
    setPatientId(id);
    setQuery("");
    setSelectedMonth("all");
    setSymptoms(patientRecords[id]?.defaultSymptoms ?? "");
    setAnalysis(null);
    setError("");
    setSavedVisit(false);
    setScreen("record");
  }

  function openNewVisit(selectedPatientId = patientId) {
    const id = patients.some((item) => item.id === selectedPatientId) ? selectedPatientId : patientId;
    setPatientId(id);
    setError("");
    setSavedVisit(false);
    setSymptoms(patientRecords[id]?.defaultSymptoms ?? "");
    setQuestions(getStarterQuestions(id));
    setAnswers(defaultAnswers);
    setScreen("newVisit");
  }

  function startVisitForPatient(selectedPatientId) {
    openNewVisit(selectedPatientId);
  }

  async function generateQuestions() {
    setLoadingQuestions(true);
    setError("");
    try {
      const generated = await fetchClarifyingQuestions({
        patient: { id: patient.id, name: patient.name, age: patient.age },
        symptoms,
      });
      setQuestions(generated);
      setAnswers((current) =>
        Object.fromEntries(generated.map((question) => [question.id, current[question.id] ?? null])),
      );
    } catch (requestError) {
      setError(requestError.message || "Unable to generate questions.");
    } finally {
      setLoadingQuestions(false);
    }
  }

  async function runAnalysis() {
    setLoadingAnalysis(true);
    setError("");
    try {
      const result = await analyzeVisit({
        patient: { id: patient.id, name: patient.name, age: patient.age },
        symptoms,
        answers,
      });
      setAnalysis(result);
      setSelectedHypothesis(result.hypotheses[0]?.id ?? null);
      setScreen("analysis");
    } catch (requestError) {
      setError(requestError.message || "Unable to analyze this visit.");
    } finally {
      setLoadingAnalysis(false);
    }
  }

  function saveVisitAndReturn() {
    if (!savedVisit) {
      const description = symptoms.trim();
      const newVisit = {
        id: `visit-${Date.now()}`,
        iso: currentVisit.iso,
        title: "New symptom review",
        description: description || "No symptoms recorded",
      };
      setSavedVisits((current) => {
        const existing = current[patient.id] ?? [];
        const duplicate = existing.some(
          (visit) => visit.iso === newVisit.iso && visit.description === newVisit.description,
        );
        return duplicate ? current : { ...current, [patient.id]: [newVisit, ...existing] };
      });
      setSavedVisit(true);
    }
    setQuery("");
    setSelectedMonth("all");
    setScreen("record");
  }

  function goToPatients() {
    setScreen("patients");
  }

  function renderSidebar() {
    return (
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark">+</span>
          <span>Dr.House</span>
        </div>
        <div className="nav-caption">CLINICAL WORKSPACE</div>
        <nav className="nav-list" aria-label="Clinical workspace">
          {navItems.map(({ id, label, Icon, count }) => (
            <button
              className={`nav-item ${activeNav === id ? "active" : ""}`}
              key={id}
              type="button"
              onClick={() => {
                setScreen(id);
              }}
            >
              <Icon aria-hidden="true" />
              <span>{label}</span>
              {count && <span className="nav-count">{count}</span>}
            </button>
          ))}
        </nav>
        <div className="profile">
          <div className="avatar">SC</div>
          <div>
            <div className="profile-name">Dr. Sarah Chen</div>
            <div className="profile-role">Internal Medicine</div>
          </div>
        </div>
      </aside>
    );
  }

  function renderPatients() {
    const featuredId = patients.find((item) => item.status === "Review")?.id;
    return (
      <div className="page-wrap">
        <div className="title-row">
          <div>
            <div className="eyebrow">WORKSPACE</div>
            <h1 className="page-title">Patients</h1>
          </div>
          <span className="count-label">{patients.length} patients</span>
        </div>
        <section className="card patients-table" aria-label="Patients">
          <div className="table-head">
            <span>Name</span><span>Age</span><span>Status</span><span />
          </div>
          {patients.map((item) => (
            <button
              type="button"
              key={item.id}
              className={`patient-row ${item.id === featuredId ? "featured" : ""}`}
              onClick={() => openPatient(item)}
            >
              <span className="patient-name">{item.name}</span>
              <span>{item.age}</span>
              <span className={`status-pill ${item.status === "Review" ? "status-review" : "status-stable"}`}>{item.status}</span>
              <span className="row-arrow">{item.id === featuredId ? "→" : ""}</span>
            </button>
          ))}
        </section>
      </div>
    );
  }

  function renderRecord() {
    return (
      <div className="page-wrap">
        <button className="back-link" type="button" onClick={goToPatients}>
          <ArrowLeft /> Patients
        </button>
        <header className="patient-heading">
          <div>
            <h1>{patient.name}<span className="patient-age">{patient.age} years</span></h1>
            <div className="vitals">{record.vitals}</div>
          </div>
          <button type="button" className="primary-button" onClick={() => openNewVisit()}>
            <Plus /> Add Visit
          </button>
        </header>
        <div className="filter-grid">
          <label className="input-wrap">
            <Search aria-hidden="true" />
            <input
              className="filter-input"
              type="search"
              placeholder="Search visits by keyword"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              aria-label="Search visits by keyword"
            />
          </label>
          <label className="input-wrap">
            <CalendarDays aria-hidden="true" />
            <select
              className="filter-select"
              value={selectedMonth}
              onChange={(event) => setSelectedMonth(event.target.value)}
              aria-label="Filter visits by date"
            >
              <option value="all">All dates</option>
              {months.map((month) => (
                <option key={month} value={month}>{month}</option>
              ))}
            </select>
            <ChevronDown style={{ right: 12, left: "auto", width: 14 }} aria-hidden="true" />
          </label>
        </div>
        <div className="record-grid">
          <section>
            <h2 className="section-heading">Past visits <span className="muted">{filteredVisits.length} {filteredVisits.length === 1 ? "visit" : "visits"}</span></h2>
            <div className="visit-list">
              {filteredVisits.length ? filteredVisits.map((visit) => (
                <article className="card visit-card" key={visit.id}>
                  <div className="visit-date">{visit.date}</div>
                  <div className="visit-title">{visit.title}</div>
                  <div className="visit-description">{visit.description}</div>
                </article>
              )              ) : <div className="card empty-state">{query.trim() || selectedMonth !== "all" ? "No visits match your filters." : "No visits recorded yet."}</div>}            </div>
          </section>
          <aside className="card lifestyle-card">
            <h2 className="section-heading">Lifestyle / Apple Watch</h2>
            {record.lifestyle.map((row) => (
              <div className="lifestyle-row" key={row.label}>
                <span>{row.label}</span>
                <strong className={row.flag ? `value-${row.flag}` : undefined}>{row.value}</strong>
              </div>
            ))}
          </aside>
        </div>
      </div>
    );
  }

  function renderNewVisit() {
    return (
      <div className="page-wrap">
        <button className="back-link" type="button" onClick={() => setScreen("record")}>
          <ArrowLeft /> Medical record
        </button>
        <div className="title-row">
          <div>
            <div className="eyebrow">NEW ENCOUNTER</div>
            <h1 className="page-title">New visit</h1>
            <p className="page-subtitle">{patient.name} · {patient.age} years</p>
          </div>
          <span className="count-label">{currentVisit.label}</span>
        </div>
        <section className="card form-card">
          <h2 className="block-title">Symptoms</h2>
          <p className="field-hint">Describe the symptoms and context for this visit.</p>
          <textarea
            className="symptoms-area"
            value={symptoms}
            onChange={(event) => setSymptoms(event.target.value)}
            placeholder="Describe the patient's symptoms"
            aria-label="Symptoms"
          />
          <button type="button" className="secondary-button" style={{ marginTop: 11 }} onClick={generateQuestions} disabled={loadingQuestions}>
            {loadingQuestions ? <span className="spinner" /> : <Sparkles />}
            {loadingQuestions ? "Generating questions..." : "Generate AI questions"}
          </button>
          <div className="questions-heading">
            <h2 className="block-title">AI clarifying questions</h2>
            <span className="count-label">{questions.length} questions</span>
          </div>
          <div className="card questions-list">
            {questions.map((question, index) => (
              <div className="question-row" key={question.id}>
                <span className="question-number">{String(index + 1).padStart(2, "0")}</span>
                <span className="question-text">{question.text}</span>
                <div className="answer-toggle" role="group" aria-label={`Answer: ${question.text}`}>
                  {["Yes", "No"].map((answer) => (
                    <button
                      type="button"
                      key={answer}
                      className={answers[question.id] === answer ? "selected" : ""}
                      aria-pressed={answers[question.id] === answer}
                      onClick={() => setAnswers((current) => ({ ...current, [question.id]: answer }))}
                    >
                      {answer}
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>
          <div className="form-actions">
            <button type="button" className="secondary-button" onClick={() => setScreen("record")}>Cancel</button>
            <button type="button" className="primary-button" onClick={runAnalysis} disabled={loadingAnalysis}>
              {loadingAnalysis ? <span className="spinner" /> : null}
              {loadingAnalysis ? "Analyzing..." : <>Analyze <ArrowRight /></>}
            </button>
          </div>
          {error && <div className="button-error" role="alert">{error}</div>}
        </section>
      </div>
    );
  }

  function renderAnalysis() {
    if (!analysis) return null;
    return (
      <div className="page-wrap">
        <button className="back-link" type="button" onClick={() => setScreen("newVisit")}>
          <ArrowLeft /> New visit
        </button>
        <div className="title-row">
          <div>
            <div className="eyebrow">CLINICAL DECISION SUPPORT</div>
            <h1 className="page-title">Dr.House Analysis</h1>
            <p className="page-subtitle">{patient.name} · {patient.age} years</p>
          </div>
          <button type="button" className="secondary-button" onClick={saveVisitAndReturn}>
            {savedVisit ? <Check /> : <ClipboardList />}
            {savedVisit ? "Saved to record" : "Medical record"}
          </button>
        </div>
        <div className="analysis-grid">
          <section>
            <h2 className="section-heading">Evidence <span className="muted">{analysis.evidence.length} items</span></h2>
            <div className="evidence-list">
              {analysis.evidence.map((item) => {
                const isRelated = item.related_hypotheses.includes(selectedHypothesis);
                const highlight = isRelated && item.type === "supports"
                  ? "highlight-support"
                  : isRelated && item.type === "contradiction" ? "highlight-contradiction" : "";
                const badgeClass = item.type === "supports" ? "badge-supports" : item.type === "contradiction" ? "badge-contradiction" : "badge-noise";
                const badgeText = item.type === "supports" ? "Supports" : item.type === "contradiction" ? "Contradiction" : "Noise";
                return (
                  <article className={`card evidence-card ${highlight}`} key={item.id}>
                    <div className="evidence-top">
                      <span className="evidence-source">{item.source}</span>
                      <span className={`evidence-badge ${badgeClass}`}>{badgeText}</span>
                    </div>
                    <div className="evidence-text">{item.text}</div>
                  </article>
                );
              })}
            </div>
          </section>
          <section className="analysis-stack">
            <article className="alert-card trap-card">
              <div className="alert-title">Obvious Trap</div>
              <div className="alert-subtitle">{analysis.obvious_trap.title}</div>
              <div className="alert-copy">{analysis.obvious_trap.reason}</div>
            </article>
            <article className="alert-card contradiction-card">
              <div className="alert-title">Data Contradiction</div>
              <div className="alert-copy">{analysis.data_contradiction.summary}</div>
            </article>
            <div className="hypotheses-header">
              <h2 className="section-heading">Hypotheses</h2>
              <span className="muted">Illustrative scores</span>
            </div>
            {analysis.hypotheses.map((hypothesis, index) => (
              <article
                className={`hypothesis-card ${index === 0 ? "primary-hypothesis" : ""} ${selectedHypothesis === hypothesis.id ? "selected" : ""}`}
                key={hypothesis.id}
                onClick={() => setSelectedHypothesis(hypothesis.id)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") setSelectedHypothesis(hypothesis.id);
                }}
                role="button"
                tabIndex={0}
                aria-pressed={selectedHypothesis === hypothesis.id}
              >
                <div className="hypothesis-top">
                  <span className="hypothesis-title">{hypothesis.title}</span>
                  <span className="hypothesis-score">{hypothesis.score}%</span>
                </div>
                <div className="hypothesis-summary">{hypothesis.summary}</div>
                <div className="progress-track" aria-label={`${hypothesis.score}% likelihood`}>
                  <div className={`progress-fill ${index === 0 ? "primary" : ""}`} style={{ width: `${hypothesis.score}%` }} />
                </div>
                {hypothesis.reasoning_steps?.length > 0 && (
                  <details className="reasoning" onClick={(event) => event.stopPropagation()}>
                    <summary>View reasoning steps</summary>
                    <ol>{hypothesis.reasoning_steps.map((step, stepIndex) => <li key={`${hypothesis.id}-${stepIndex}`}>{step}</li>)}</ol>
                  </details>
                )}
              </article>
            ))}
            <div className="disclaimer">
              <span>Sample case · illustrative scores</span>
              <span>For clinician review · not a diagnosis</span>
            </div>
          </section>
        </div>
      </div>
    );
  }

  function renderModule() {
    if (activeNav === "diseases") {
      return <DiseasesTriggers onOpenPatient={openPatient} />;
    }
    if (activeNav === "visits") {
      return (
        <TodaysVisits
          onStartVisit={startVisitForPatient}
          onOpenPatient={openPatient}
          completedIds={completedVisitIds}
          onCompleteVisit={setCompletedVisitIds}
        />
      );
    }
    if (activeNav === "cases") {
      return <AICases onOpenPatient={openPatient} onStartVisit={startVisitForPatient} />;
    }
    return <LabsWearables />;
  }

  const content = screen === "patients"
    ? renderPatients()
    : screen === "record"
      ? renderRecord()
      : screen === "newVisit"
        ? renderNewVisit()
        : screen === "analysis"
          ? renderAnalysis()
          : renderModule();

  return (
    <div className="app-shell">
      {renderSidebar()}
      <main className="main-area">{content}</main>
    </div>
  );
}

export default App;
