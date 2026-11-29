import { useCallback, useEffect, useMemo, useRef, useState } from "react";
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
import { analyzeVisit, fetchClarifyingQuestions } from "./services/aiService.js";
import AddPatientModal from "./components/AddPatientModal.jsx";
import AICases from "./components/AICases.jsx";
import DiseasesTriggers from "./components/DiseasesTriggers.jsx";
import LabsWearables from "./components/LabsWearables.jsx";
import TodaysVisits from "./components/TodaysVisits.jsx";
import { patientRecords } from "./data/clinicalData.js";

const BASE_PATIENTS = [
  { id: "marek", name: "Marek", age: 28, status: "Review" },
  { id: "anika", name: "Anika", age: 34, status: "Stable" },
  { id: "tomasz", name: "Tomasz", age: 46, status: "Stable" },
  { id: "ewa", name: "Ewa", age: 61, status: "Stable" },
];

const STORAGE_KEY = "drhouse.workspace.v1";
const DEMO_SYMPTOMS = patientRecords.marek.defaultSymptoms;
const currentVisit = { iso: "2026-11-18", label: "Nov 18, 2026" };
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

const fallbackRecord = { vitals: "No vitals recorded", defaultSymptoms: "", lifestyle: [], visits: [] };

function formatDate(iso) {
  const [year, month, day] = String(iso || "").split("-");
  if (!year || !month || !day) return iso || "";
  return `${MONTHS[Number(month) - 1] ?? month} ${day}, ${year}`;
}

function formatMonth(iso) {
  const [year, month] = String(iso || "").split("-");
  if (!year || !month) return iso || "";
  return `${MONTHS[Number(month) - 1] ?? month} ${year}`;
}

function buildDefaultRecords() {
  return Object.fromEntries(
    BASE_PATIENTS.map((patient) => [patient.id, patientRecords[patient.id] ?? fallbackRecord]),
  );
}

function emptyWorkspace() {
  return { patients: BASE_PATIENTS, records: buildDefaultRecords(), customIds: [] };
}

function loadWorkspace() {
  const base = emptyWorkspace();
  if (typeof window === "undefined") return base;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return base;
    const stored = JSON.parse(raw);
    if (!stored || !Array.isArray(stored.patients) || !stored.records) return base;

    const patients = [
      ...BASE_PATIENTS.map((patient) => {
        const override = stored.patients.find((item) => item?.id === patient.id);
        return override ? { ...patient, ...override, id: patient.id } : patient;
      }),
      ...stored.patients.filter(
        (item) => item?.id && !BASE_PATIENTS.some((base_) => base_.id === item.id),
      ),
    ];

    const records = { ...base.records };
    Object.entries(stored.records).forEach(([id, record]) => {
      const fallback = base.records[id] ?? fallbackRecord;
      if (!record || typeof record !== "object") return;
      records[id] = {
        vitals: typeof record.vitals === "string" ? record.vitals : fallback.vitals,
        defaultSymptoms: typeof record.defaultSymptoms === "string" ? record.defaultSymptoms : "",
        lifestyle: Array.isArray(record.lifestyle) ? record.lifestyle : fallback.lifestyle,
        visits: Array.isArray(record.visits) ? record.visits : fallback.visits,
        vitalsMap: record.vitalsMap && typeof record.vitalsMap === "object" ? record.vitalsMap : undefined,
      };
    });

    const customIds = patients
      .filter((patient) => !BASE_PATIENTS.some((base_) => base_.id === patient.id))
      .map((patient) => patient.id);

    return { patients, records, customIds };
  } catch {
    return base;
  }
}

function persistWorkspace(workspace) {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(workspace));
  } catch {
    /* storage can be full or blocked - the session still works in memory */
  }
}

function vitalsToMap(record) {
  if (record?.vitalsMap && Object.keys(record.vitalsMap).length) return record.vitalsMap;
  const text = record?.vitals || "";
  const map = {};
  const bp = /BP\s*([0-9]{2,3}\s*\/\s*[0-9]{2,3})/i.exec(text);
  if (bp) map.BP = bp[1].replace(/\s+/g, "");
  const hr = /HR\s*([0-9]{2,3}\s*bpm)/i.exec(text);
  if (hr) map.HR = hr[1].replace(/\s+/g, " ");
  const temp = /([0-9]{2}[.,][0-9])\s*°?\s*C/.exec(text);
  if (temp) map.Temp = `${temp[1].replace(",", ".")} °C`;
  const spo2 = /SpO[2₂]\s*([0-9]{2,3}\s*%)/i.exec(text);
  if (spo2) map.SpO2 = spo2[1].replace(/\s+/g, "");
  return map;
}

function lifestyleToMap(record) {
  const map = {};
  (record?.lifestyle ?? []).forEach((row) => {
    if (row?.label) map[row.label] = row.value ?? "";
  });
  return map;
}

function slugify(value) {
  const base = String(value || "")
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return base || "patient";
}

const navItems = [
  { id: "patients", label: "Patients", Icon: Users },
  { id: "diseases", label: "Diseases & Triggers", Icon: Activity },
  { id: "visits", label: "Today's Visits", Icon: CalendarDays },
  { id: "cases", label: "AI Cases", Icon: Sparkles },
  { id: "labs", label: "Labs & Wearables", Icon: Beaker },
];

function App() {
  const [workspace, setWorkspace] = useState(loadWorkspace);
  const [screen, setScreen] = useState("patients");
  const [patientId, setPatientId] = useState("marek");
  const [query, setQuery] = useState("");
  const [selectedMonth, setSelectedMonth] = useState("all");
  const [symptoms, setSymptoms] = useState("");
  const [questions, setQuestions] = useState([]);
  const [answers, setAnswers] = useState({});
  const [analysis, setAnalysis] = useState(null);
  const [selectedHypothesis, setSelectedHypothesis] = useState(null);
  const [completedVisitIds, setCompletedVisitIds] = useState([]);
  const [savedVisit, setSavedVisit] = useState(false);
  const [loadingQuestions, setLoadingQuestions] = useState(false);
  const [loadingAnalysis, setLoadingAnalysis] = useState(false);
  const [error, setError] = useState("");
  const [isAddPatientOpen, setAddPatientOpen] = useState(false);

  const { patients, records } = workspace;
  const patient = patients.find((item) => item.id === patientId) ?? patients[0];
  const record = records[patient?.id] ?? fallbackRecord;
  const activeNav = ["patients", "record", "newVisit", "analysis"].includes(screen) ? "patients" : screen;

  const requestSeq = useRef(0);
  const autoTriggeredFor = useRef("");
  const abortRef = useRef(null);

  useEffect(() => {
    persistWorkspace(workspace);
  }, [workspace]);

  const visits = useMemo(() => {
    const merged = (record.visits ?? []).map((visit) => ({
      ...visit,
      date: formatDate(visit.iso),
      month: formatMonth(visit.iso),
    }));
    return merged.sort((a, b) => String(b.iso).localeCompare(String(a.iso)));
  }, [record.visits]);

  const months = useMemo(() => [...new Set(visits.map((visit) => visit.month))], [visits]);

  const filteredVisits = visits.filter((visit) => {
    const matchesQuery = `${visit.title} ${visit.description}`.toLowerCase().includes(query.toLowerCase().trim());
    const matchesMonth = selectedMonth === "all" || visit.month === selectedMonth;
    return matchesQuery && matchesMonth;
  });

  const answeredCount = questions.filter(
    (question) => answers[question.id] === "Yes" || answers[question.id] === "No",
  ).length;
  const allAnswered = questions.length > 0 && answeredCount === questions.length;

  const pastVisitsPayload = useMemo(
    () =>
      visits.slice(0, 8).map((visit) => ({
        date: visit.iso,
        title: visit.title,
        notes: visit.description,
      })),
    [visits],
  );

  const patientPayload = useMemo(
    () => ({
      id: patient?.id,
      name: patient?.name ?? "",
      age: patient?.age ?? null,
      status: patient?.status,
      vitals: vitalsToMap(record),
      lifestyle: lifestyleToMap(record),
    }),
    [patient, record],
  );

  const answersPayload = useMemo(
    () =>
      questions.map((question) => ({
        id: question.id,
        question: question.text,
        answer: answers[question.id] ?? null,
      })),
    [questions, answers],
  );

  const updateRecord = useCallback((id, updater) => {
    setWorkspace((current) => {
      const previous = current.records[id] ?? fallbackRecord;
      return { ...current, records: { ...current.records, [id]: updater(previous) } };
    });
  }, []);

  function resetVisitState(nextSymptoms = "") {
    abortRef.current?.abort();
    requestSeq.current += 1;
    autoTriggeredFor.current = "";
    setSymptoms(nextSymptoms);
    setQuestions([]);
    setAnswers({});
    setAnalysis(null);
    setSelectedHypothesis(null);
    setSavedVisit(false);
    setError("");
    setLoadingQuestions(false);
    setLoadingAnalysis(false);
  }

  function openPatient(selectedPatient) {
    const id = typeof selectedPatient === "string" ? selectedPatient : selectedPatient?.id;
    if (!id) return;
    setPatientId(id);
    setQuery("");
    setSelectedMonth("all");
    resetVisitState(records[id]?.defaultSymptoms ?? "");
    setScreen("record");
  }

  function openNewVisit(selectedPatientId = patientId) {
    const id = patients.some((item) => item.id === selectedPatientId) ? selectedPatientId : patientId;
    setPatientId(id);
    resetVisitState("");
    setScreen("newVisit");
  }

  function startVisitForPatient(selectedPatientId) {
    openNewVisit(selectedPatientId);
  }

  const generateQuestions = useCallback(
    async ({ auto = false } = {}) => {
      const text = symptoms.trim();
      if (text.length < (auto ? 16 : 3)) {
        if (!auto) setError("Describe the symptoms first, then generate questions.");
        return;
      }

      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      const seq = requestSeq.current + 1;
      requestSeq.current = seq;

      setLoadingQuestions(true);
      setError("");
      try {
        const generated = await fetchClarifyingQuestions({
          patient: { id: patient?.id, name: patient?.name, age: patient?.age, vitals: patientPayload.vitals, lifestyle: patientPayload.lifestyle },
          past_visits: pastVisitsPayload,
          symptoms: text,
          signal: controller.signal,
        });
        if (seq !== requestSeq.current) return;
        autoTriggeredFor.current = text;
        setQuestions(generated);
        setAnswers(Object.fromEntries(generated.map((question) => [question.id, null])));
        setAnalysis(null);
      } catch (requestError) {
        if (seq !== requestSeq.current || requestError.name === "AbortError") return;
        autoTriggeredFor.current = text;
        setError(requestError.message || "Unable to generate questions.");
      } finally {
        if (seq === requestSeq.current) setLoadingQuestions(false);
      }
    },
    [symptoms, patient, patientPayload, pastVisitsPayload],
  );

  useEffect(() => {
    if (screen !== "newVisit") return undefined;
    const text = symptoms.trim();
    if (text.length <= 15 || text === autoTriggeredFor.current || loadingQuestions) return undefined;
    const timer = window.setTimeout(() => {
      generateQuestions({ auto: true });
    }, 1200);
    return () => window.clearTimeout(timer);
  }, [symptoms, screen, loadingQuestions, generateQuestions]);

  async function runAnalysis() {
    if (!allAnswered) {
      setError("Answer all AI questions to run analysis.");
      return;
    }
    setLoadingAnalysis(true);
    setError("");
    try {
      const result = await analyzeVisit({
        patient: patientPayload,
        past_visits: pastVisitsPayload,
        symptoms,
        answers: answersPayload,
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

  function saveVisitToRecord() {
    if (!analysis) return;
    if (!savedVisit) {
      const primary = analysis.hypotheses[0];
      const note = symptoms.trim() || "No symptoms recorded";
      const newVisit = {
        id: `visit-${Date.now()}`,
        iso: currentVisit.iso,
        title: primary ? `AI review · ${primary.title}` : "AI-assisted review",
        description: primary
          ? `${note} · ${primary.title} ${primary.score}%`
          : note,
      };
      updateRecord(patient.id, (previous) => ({
        ...previous,
        visits: [newVisit, ...(previous.visits ?? [])],
        defaultSymptoms: symptoms.trim() || previous.defaultSymptoms,
      }));
      setWorkspace((current) => ({
        ...current,
        patients: current.patients.map((item) =>
          item.id === patient.id
            ? { ...item, status: primary && primary.score >= 60 ? "Review" : "Stable" }
            : item,
        ),
      }));
      setSavedVisit(true);
    }
  }

  function addPatient(draft) {
    const id = `${slugify(draft.name)}-${Date.now().toString(36).slice(-4)}`;
    const newPatient = {
      id,
      name: draft.name,
      age: draft.age,
      status: draft.status,
    };
    const newRecord = {
      vitals: draft.vitals,
      vitalsMap: draft.vitalsMap,
      defaultSymptoms: "",
      lifestyle: draft.lifestyle,
      visits: draft.visits,
    };
    setWorkspace((current) => ({
      patients: [...current.patients, newPatient],
      records: { ...current.records, [id]: newRecord },
      customIds: [...(current.customIds ?? []), id],
    }));
    setAddPatientOpen(false);
    setPatientId(id);
    setQuery("");
    setSelectedMonth("all");
    resetVisitState("");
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
          {navItems.map(({ id, label, Icon }) => (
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
              {id === "patients" && <span className="nav-count">{patients.length}</span>}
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
          <div className="title-actions">
            <span className="count-label">{patients.length} patients</span>
            <button type="button" className="primary-button" onClick={() => setAddPatientOpen(true)}>
              <Plus /> Add Patient
            </button>
          </div>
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
        {isAddPatientOpen && (
          <AddPatientModal onClose={() => setAddPatientOpen(false)} onSave={addPatient} />
        )}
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
            <h2 className="section-heading">
              Past visits <span className="muted">{filteredVisits.length} {filteredVisits.length === 1 ? "visit" : "visits"}</span>
            </h2>
            <div className="visit-list">
              {filteredVisits.length ? (
                filteredVisits.map((visit) => (
                  <article className="card visit-card" key={visit.id}>
                    <div className="visit-date">{visit.date}</div>
                    <div className="visit-title">{visit.title}</div>
                    <div className="visit-description">{visit.description}</div>
                  </article>
                ))
              ) : (
                <div className="card empty-state">
                  {query.trim() || selectedMonth !== "all"
                    ? "No visits match your filters."
                    : "No visits recorded yet."}
                </div>
              )}
            </div>
          </section>
          <aside className="card lifestyle-card">
            <h2 className="section-heading">Lifestyle / Apple Watch</h2>
            {record.lifestyle.length ? (
              record.lifestyle.map((row) => (
                <div className="lifestyle-row" key={row.label}>
                  <span>{row.label}</span>
                  <strong className={row.flag ? `value-${row.flag}` : undefined}>{row.value}</strong>
                </div>
              ))
            ) : (
              <div className="lifestyle-row"><span>No wearable data recorded</span></div>
            )}
          </aside>
        </div>
      </div>
    );
  }

  function renderNewVisit() {
    const analyzeHint = allAnswered ? undefined : "Answer all AI questions to run analysis";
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
          <div className="inline-actions">
            <button
              type="button"
              className="secondary-button"
              onClick={() => generateQuestions()}
              disabled={loadingQuestions}
            >
              {loadingQuestions ? <span className="spinner" /> : <Sparkles />}
              {loadingQuestions ? "Generating questions..." : "Generate AI questions"}
            </button>
            {patient.id === "marek" && (
              <button
                type="button"
                className="text-button"
                onClick={() => setSymptoms(DEMO_SYMPTOMS)}
              >
                Fill demo symptoms
              </button>
            )}
          </div>

          <div className="questions-heading">
            <h2 className="block-title">AI clarifying questions</h2>
            <span className="count-label">
              {questions.length ? `Answered ${answeredCount} / ${questions.length}` : "No questions yet"}
            </span>
          </div>

          {loadingQuestions && (
            <div className="card loading-card" role="status">
              <span className="spinner" />
              <span>Generating clarifying questions based on symptoms &amp; history...</span>
            </div>
          )}

          {!loadingQuestions && questions.length === 0 && (
            <div className="card empty-state">
              Describe the symptoms and Dr.House will ask the clarifying questions for this visit.
            </div>
          )}

          {!loadingQuestions && questions.length > 0 && (
            <div className="card questions-list">
              {questions.map((question, index) => {
                const currentAnswer = answers[question.id] ?? null;
                return (
                  <div className="question-row" key={question.id}>
                    <span className="question-number">{String(index + 1).padStart(2, "0")}</span>
                    <span className="question-text">{question.text}</span>
                    <div className="answer-toggle" role="group" aria-label={`Answer: ${question.text}`}>
                      {["Yes", "No"].map((answer) => (
                        <button
                          type="button"
                          key={answer}
                          className={currentAnswer === answer ? "selected" : ""}
                          aria-pressed={currentAnswer === answer}
                          onClick={() => setAnswers((current) => ({ ...current, [question.id]: answer }))}
                        >
                          {answer}
                        </button>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {loadingAnalysis && (
            <div className="card loading-card" role="status" style={{ marginTop: 22 }}>
              <span className="spinner" />
              <span>Dr.House is analyzing symptoms, history &amp; answers...</span>
            </div>
          )}

          <div className="form-actions">
            <button type="button" className="secondary-button" onClick={() => setScreen("record")}>Cancel</button>
            <button
              type="button"
              className="primary-button"
              onClick={runAnalysis}
              disabled={!allAnswered || loadingAnalysis}
              aria-busy={loadingAnalysis ? "true" : "false"}
              title={analyzeHint}
            >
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
    const contradiction = analysis.data_contradiction.summary?.trim();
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
          <div className="title-actions">
            <button
              type="button"
              className="primary-button"
              onClick={saveVisitToRecord}
              disabled={savedVisit}
            >
              {savedVisit ? <Check /> : <ClipboardList />}
              {savedVisit ? "Visit saved" : "Save visit to record"}
            </button>
            <button type="button" className="secondary-button" onClick={() => setScreen("record")}>
              Medical record
            </button>
          </div>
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
            {contradiction && (
              <article className="alert-card contradiction-card">
                <div className="alert-title">Data Contradiction</div>
                <div className="alert-copy">{contradiction}</div>
              </article>
            )}
            <div className="hypotheses-header">
              <h2 className="section-heading">Hypotheses</h2>
              <span className="muted">Scores normalized to 100%</span>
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
              <span>Generated from record, wearables and doctor answers</span>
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
