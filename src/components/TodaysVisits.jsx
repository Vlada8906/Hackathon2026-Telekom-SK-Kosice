import { useMemo, useState } from "react";
import { CalendarDays, Check, Clock, Play, Search, UserRound } from "lucide-react";
import { todaysVisits } from "../data/clinicalData.js";

const filters = ["All", "Upcoming", "Due now", "Completed"];

function visitStatusClass(status) {
  if (status === "Completed") return "status-stable";
  if (status === "Due now") return "status-review";
  return "status-upcoming";
}

export default function TodaysVisits({ onStartVisit, onOpenPatient, completedIds, onCompleteVisit }) {
  const [filter, setFilter] = useState("All");
  const [query, setQuery] = useState("");
  const [localCompletedIds, setLocalCompletedIds] = useState(
    todaysVisits.filter((visit) => visit.status === "Completed").map((visit) => visit.id),
  );

  const completedIds_ = completedIds ?? localCompletedIds;
  const markComplete = onCompleteVisit ?? setLocalCompletedIds;

  const visits = useMemo(() => todaysVisits.map((visit) => ({
    ...visit,
    status: completedIds_.includes(visit.id) ? "Completed" : visit.status,
  })), [completedIds_]);

  const visibleVisits = visits.filter((visit) => {
    const searchable = `${visit.patient} ${visit.reason} ${visit.note} ${visit.prep}`.toLowerCase();
    const matchesQuery = searchable.includes(query.toLowerCase().trim());
    const matchesFilter = filter === "All" || visit.status === filter;
    return matchesQuery && matchesFilter;
  });

  const completed = visits.filter((visit) => visit.status === "Completed").length;
  const remaining = visits.length - completed;
  const nextVisit = visits.find((visit) => visit.status !== "Completed");

  function completeVisit(visit) {
    markComplete((current) => (current.includes(visit.id) ? current : [...current, visit.id]));
  }

  return (
    <div className="page-wrap">
      <div className="title-row">
        <div>
          <div className="eyebrow">SCHEDULE</div>
          <h1 className="page-title">Today&apos;s Visits</h1>
          <p className="page-subtitle">Thursday, Nov 18, 2026 · Internal Medicine clinic</p>
        </div>
        <span className="count-label">{remaining} remaining · {completed} done</span>
      </div>

      <div className="stats-grid stats-grid-3">
        <div className="card stat-card">
          <span className="stat-label">Next appointment</span>
          <div className="stat-value">{nextVisit?.time ?? "—"}</div>
          <span className="stat-meta stat-meta-blue">
            {nextVisit ? `${nextVisit.patient} · ${nextVisit.reason.toLowerCase()}` : "All visits completed"}
          </span>
        </div>
        <div className="card stat-card">
          <span className="stat-label">Prepared visits</span>
          <div className="stat-value">{visits.filter((visit) => visit.prepReady).length}/{visits.length}</div>
          <span className="stat-meta">Records and AI context preloaded</span>
        </div>
        <div className="card stat-card">
          <span className="stat-label">Clinic load</span>
          <div className="stat-value">3h 20m</div>
          <span className="stat-meta stat-meta-warn">No overbooked slots</span>
        </div>
      </div>

      <div className="toolbar-row">
        <div className="chip-row" role="group" aria-label="Filter visits by status">
          {filters.map((item) => (
            <button
              type="button"
              key={item}
              className={`chip ${filter === item ? "active" : ""}`}
              aria-pressed={filter === item}
              onClick={() => setFilter(item)}
            >
              {item}
              {item === "All" && <span className="chip-count">{visits.length}</span>}
            </button>
          ))}
        </div>
        <label className="input-wrap toolbar-search">
          <Search aria-hidden="true" />
          <input
            className="filter-input"
            type="search"
            placeholder="Search patient or reason"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            aria-label="Search today's visits"
          />
        </label>
      </div>

      <section className="card schedule-card">
        <div className="schedule-head">
          <span>Time</span><span>Patient</span><span>Reason</span><span>Prep</span><span>Status</span><span />
        </div>
        {visibleVisits.length ? visibleVisits.map((visit) => (
          <div className={`schedule-row ${visit.status === "Due now" ? "due-now" : ""}`} key={visit.id}>
            <div className="schedule-time">
              <Clock />
              <div>
                <strong>{visit.time}</strong>
                <span>{visit.duration} min</span>
              </div>
            </div>
            <button type="button" className="schedule-patient" onClick={() => onOpenPatient(visit.patientId)}>
              <UserRound />
              <span>
                <strong>{visit.patient}</strong>
                <span>{visit.age} years</span>
              </span>
            </button>
            <div className="schedule-reason">
              <strong>{visit.reason}</strong>
              <span>{visit.note}</span>
            </div>
            <div className="schedule-prep">
              {visit.prepReady ? <Check /> : <CalendarDays />}
              <span>{visit.prep}</span>
            </div>
            <div>
              <span className={`status-pill ${visitStatusClass(visit.status)}`}>{visit.status}</span>
            </div>
            <div className="schedule-actions">
              {visit.status === "Completed" ? (
                <span className="schedule-done">Finished</span>
              ) : (
                <>
                  <button type="button" className="secondary-button compact-button" onClick={() => completeVisit(visit)}>
                    <Check /> Done
                  </button>
                  <button type="button" className="primary-button compact-button" onClick={() => onStartVisit(visit.patientId)}>
                    <Play /> Start
                  </button>
                </>
              )}
            </div>
          </div>
        )) : (
          <div className="empty-state">No visits match this filter.</div>
        )}
      </section>

      <p className="module-footnote"><CalendarDays /> Times are local clinic time. Starting a visit opens a new AI-assisted encounter for that patient.</p>
    </div>
  );
}
