import { useEffect, useMemo, useState } from "react";
import { Plus, Trash2, X } from "lucide-react";

const DEFAULT_VITALS = {
  BP: "120/80",
  HR: "74 bpm",
  Temp: "36.6 °C",
  SpO2: "98%",
};

const DEFAULT_LIFESTYLE = [
  { label: "Sleep · Apple Watch", value: "7h 10m" },
  { label: "Sleep · self-report", value: "7h 30m" },
  { label: "Stress", value: "Moderate" },
  { label: "Coffee", value: "2 cups / day" },
  { label: "Water", value: "1.6 L / day" },
];

const VITAL_FIELDS = [
  { key: "BP", label: "BP", placeholder: "120/80" },
  { key: "HR", label: "HR", placeholder: "74 bpm" },
  { key: "Temp", label: "Temp", placeholder: "36.6 °C" },
  { key: "SpO2", label: "SpO₂", placeholder: "98%" },
];

function todayIso() {
  return new Date().toISOString().slice(0, 10);
}

function formatVitals(vitalsMap) {
  const order = ["BP", "HR", "Temp", "SpO2"];
  const labels = { BP: "BP", HR: "HR", Temp: "", SpO2: "SpO₂" };
  return order
    .map((key) => {
      const value = String(vitalsMap[key] ?? "").trim();
      if (!value) return "";
      if (key === "Temp") return value;
      return `${labels[key]} ${value}`.trim();
    })
    .filter(Boolean)
    .join(" · ");
}

export default function AddPatientModal({ onClose, onSave }) {
  const [name, setName] = useState("");
  const [age, setAge] = useState("");
  const [status, setStatus] = useState("Review");
  const [vitals, setVitals] = useState(DEFAULT_VITALS);
  const [lifestyle, setLifestyle] = useState(DEFAULT_LIFESTYLE);
  const [pastVisits, setPastVisits] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    function onKeyDown(event) {
      if (event.key === "Escape") onClose();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  const canSubmit = useMemo(
    () => name.trim().length > 0 && Number(age) > 0 && Number(age) < 130,
    [name, age],
  );

  function updateLifestyle(index, value) {
    setLifestyle((current) => current.map((row, rowIndex) => (rowIndex === index ? { ...row, value } : row)));
  }

  function addPastVisit() {
    setPastVisits((current) => [...current, { id: `pv-${Date.now()}`, date: todayIso(), title: "", notes: "" }]);
  }

  function updatePastVisit(id, patch) {
    setPastVisits((current) => current.map((visit) => (visit.id === id ? { ...visit, ...patch } : visit)));
  }

  function removePastVisit(id) {
    setPastVisits((current) => current.filter((visit) => visit.id !== id));
  }

  function handleSubmit(event) {
    event.preventDefault();
    if (!canSubmit) {
      setError("Name and a valid age are required.");
      return;
    }

    const visits = pastVisits
      .filter((visit) => visit.title.trim() || visit.notes.trim())
      .map((visit) => ({
        id: visit.id,
        iso: visit.date || todayIso(),
        title: visit.title.trim() || "Past visit",
        description: visit.notes.trim() || "No notes recorded",
      }));

    onSave({
      name: name.trim(),
      age: Number(age),
      status,
      vitals: formatVitals(vitals) || "No vitals recorded",
      vitalsMap: { ...vitals },
      lifestyle: lifestyle.map((row) => ({
        label: row.label,
        value: row.value.trim() || "—",
        flag: row.label === "Stress" && /high/i.test(row.value) ? "warn" : undefined,
      })),
      visits,
    });
  }

  return (
    <div className="modal-overlay" role="presentation" onMouseDown={(event) => {
      if (event.target === event.currentTarget) onClose();
    }}>
      <div className="modal-panel" role="dialog" aria-modal="true" aria-labelledby="add-patient-title">
        <header className="modal-head">
          <div>
            <div className="eyebrow">NEW PATIENT</div>
            <h2 className="modal-title" id="add-patient-title">Add patient</h2>
            <p className="field-hint" style={{ margin: "6px 0 0" }}>
              Baseline vitals, wearable data and past visits give Dr.House the context it needs.
            </p>
          </div>
          <button type="button" className="icon-button" onClick={onClose} aria-label="Close">
            <X />
          </button>
        </header>

        <form onSubmit={handleSubmit}>
          <div className="modal-body">
            <div className="field-grid field-grid-3">
              <label className="field">
                <span className="field-label">Name</span>
                <input
                  className="filter-input"
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  placeholder="Patient name"
                  autoFocus
                  required
                />
              </label>
              <label className="field">
                <span className="field-label">Age</span>
                <input
                  className="filter-input"
                  type="number"
                  min="1"
                  max="129"
                  value={age}
                  onChange={(event) => setAge(event.target.value)}
                  placeholder="34"
                  required
                />
              </label>
              <label className="field">
                <span className="field-label">Status</span>
                <select
                  className="filter-select"
                  value={status}
                  onChange={(event) => setStatus(event.target.value)}
                  style={{ paddingLeft: 12 }}
                >
                  <option value="Review">Review</option>
                  <option value="Stable">Stable</option>
                </select>
              </label>
            </div>

            <h3 className="modal-section-title">Vitals</h3>
            <div className="field-grid field-grid-4">
              {VITAL_FIELDS.map((field) => (
                <label className="field" key={field.key}>
                  <span className="field-label">{field.label}</span>
                  <input
                    className="filter-input"
                    value={vitals[field.key]}
                    placeholder={field.placeholder}
                    onChange={(event) => setVitals((current) => ({ ...current, [field.key]: event.target.value }))}
                  />
                </label>
              ))}
            </div>

            <h3 className="modal-section-title">Lifestyle / Apple Watch</h3>
            <div className="field-grid field-grid-2">
              {lifestyle.map((row, index) => (
                <label className="field" key={row.label}>
                  <span className="field-label">{row.label}</span>
                  <input
                    className="filter-input"
                    value={row.value}
                    onChange={(event) => updateLifestyle(index, event.target.value)}
                    placeholder="Value"
                  />
                </label>
              ))}
            </div>

            <div className="modal-section-head">
              <h3 className="modal-section-title" style={{ margin: 0 }}>Past visits <span className="muted">optional</span></h3>
              <button type="button" className="text-button" onClick={addPastVisit}>
                <Plus /> Add past visit row
              </button>
            </div>

            {pastVisits.length === 0 && (
              <p className="field-hint" style={{ margin: "6px 0 0" }}>
                Add earlier visits so the first AI session already has the patient's history.
              </p>
            )}

            <div className="past-visit-form">
              {pastVisits.map((visit) => (
                <div className="past-visit-row" key={visit.id}>
                  <label className="field">
                    <span className="field-label">Date</span>
                    <input
                      className="filter-input"
                      type="date"
                      value={visit.date}
                      onChange={(event) => updatePastVisit(visit.id, { date: event.target.value })}
                    />
                  </label>
                  <label className="field">
                    <span className="field-label">Title</span>
                    <input
                      className="filter-input"
                      value={visit.title}
                      onChange={(event) => updatePastVisit(visit.id, { title: event.target.value })}
                      placeholder="Visit title"
                    />
                  </label>
                  <label className="field">
                    <span className="field-label">Notes</span>
                    <input
                      className="filter-input"
                      value={visit.notes}
                      onChange={(event) => updatePastVisit(visit.id, { notes: event.target.value })}
                      placeholder="Key findings"
                    />
                  </label>
                  <button
                    type="button"
                    className="icon-button"
                    onClick={() => removePastVisit(visit.id)}
                    aria-label="Remove past visit"
                  >
                    <Trash2 />
                  </button>
                </div>
              ))}
            </div>

            {error && <div className="button-error" role="alert">{error}</div>}
          </div>

          <footer className="modal-foot">
            <button type="button" className="secondary-button" onClick={onClose}>Cancel</button>
            <button type="submit" className="primary-button" disabled={!canSubmit}>
              <Plus /> Add patient
            </button>
          </footer>
        </form>
      </div>
    </div>
  );
}
