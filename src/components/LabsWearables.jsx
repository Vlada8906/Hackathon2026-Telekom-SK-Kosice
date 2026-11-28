import { useState } from "react";
import { Activity, BatteryCharging, Droplets, Heart, Moon, RefreshCw, Watch, Wind } from "lucide-react";
import {
  clinicalFlags,
  connectedDevices,
  labResults,
  sleepSeries,
  wearableMetrics,
} from "../data/clinicalData.js";

const metricIcons = {
  "resting-hr": Heart,
  hrv: Activity,
  sleep: Moon,
  spo2: Wind,
};

export default function LabsWearables() {
  const [range, setRange] = useState("7d");
  const [labFilter, setLabFilter] = useState("All results");
  const [syncing, setSyncing] = useState(false);
  const [lastSync, setLastSync] = useState("4 min ago");

  const series = sleepSeries[range];
  const maxSleep = Math.max(...series.values, 8);

  const visibleLabs = labResults.filter((result) => {
    if (labFilter === "All results") return true;
    if (labFilter === "Needs review") return result.status === "Review";
    return result.status === "Optimal";
  });

  function syncDevices() {
    setSyncing(true);
    window.setTimeout(() => {
      setSyncing(false);
      setLastSync("Just now");
    }, 700);
  }

  return (
    <div className="page-wrap">
      <div className="title-row">
        <div>
          <div className="eyebrow">OBSERVATIONS</div>
          <h1 className="page-title">Labs &amp; Wearables</h1>
          <p className="page-subtitle">Marek&apos;s measured signals and the contradictions they expose.</p>
        </div>
        <button type="button" className="secondary-button" onClick={syncDevices} disabled={syncing}>
          <RefreshCw className={syncing ? "spin-icon" : ""} />
          {syncing ? "Syncing..." : "Sync devices"}
        </button>
      </div>

      <div className="metric-grid">
        {wearableMetrics.map((metric) => {
          const Icon = metricIcons[metric.id];
          return (
            <article className={`card metric-card metric-${metric.tone}`} key={metric.id}>
              <div className="metric-top">
                <span className="metric-label">{metric.label}</span>
                <span className="metric-icon"><Icon /></span>
              </div>
              <div className="metric-value">{metric.value}<span>{metric.unit}</span></div>
              <div className="metric-delta">{metric.delta}</div>
            </article>
          );
        })}
      </div>

      <div className="module-grid">
        <section className="analysis-stack">
          <article className="card chart-card">
            <div className="chart-head">
              <div>
                <h2 className="section-heading">Sleep duration</h2>
                <p className="chart-average">{series.average} nightly average <span>{series.change}</span></p>
              </div>
              <div className="chip-row">
                {["7d", "30d"].map((option) => (
                  <button
                    type="button"
                    key={option}
                    className={`chip chip-small ${range === option ? "active" : ""}`}
                    aria-pressed={range === option}
                    onClick={() => setRange(option)}
                  >
                    {option === "7d" ? "7 days" : "30 days"}
                  </button>
                ))}
              </div>
            </div>
            <div className="sleep-chart" role="img" aria-label={`Sleep duration chart, ${series.average} average`}>
              {series.values.map((value, index) => (
                <div className="sleep-column" key={`${series.labels[index]}-${value}`}>
                  <span className="sleep-value">{value}h</span>
                  <div className="sleep-bar-track">
                    <div
                      className={`sleep-bar ${value < 5 ? "low" : value < 6.5 ? "mid" : ""}`}
                      style={{ height: `${(value / maxSleep) * 100}%` }}
                    />
                  </div>
                  <span className="sleep-label">{series.labels[index]}</span>
                </div>
              ))}
              <div className="target-line" style={{ bottom: `${(7 / maxSleep) * 100}%` }}>
                <span>7h target</span>
              </div>
            </div>
            <div className="chart-note">
              <Moon /> Watch measures 4h 40m while Marek reports 7h — the largest data contradiction in this case.
            </div>
          </article>

          <article className="card lab-card">
            <div className="lab-head">
              <div>
                <h2 className="section-heading">Lab results</h2>
                <p className="chart-average">Panel collected Nov 14, 2026 <span>· 1 flagged</span></p>
              </div>
              <div className="chip-row">
                {["All results", "Needs review", "Optimal"].map((option) => (
                  <button
                    type="button"
                    key={option}
                    className={`chip chip-small ${labFilter === option ? "active" : ""}`}
                    aria-pressed={labFilter === option}
                    onClick={() => setLabFilter(option)}
                  >
                    {option}
                  </button>
                ))}
              </div>
            </div>
            <div className="lab-table">
              <div className="lab-row lab-row-head">
                <span>Test</span><span>Result</span><span>Reference</span><span>Status</span>
              </div>
              {visibleLabs.length ? visibleLabs.map((result) => (
                <div className="lab-row" key={result.id}>
                  <div className="lab-test">
                    <strong>{result.test}</strong>
                    <span>{result.note}</span>
                  </div>
                  <div className="lab-result">
                    <strong className={result.status === "Review" ? "lab-alert" : ""}>{result.result}</strong>
                    <span>{result.unit}</span>
                  </div>
                  <span className="lab-reference">{result.reference}</span>
                  <span className={`status-pill ${result.status === "Review" ? "status-review" : "status-stable"}`}>{result.status}</span>
                </div>
              )) : <div className="empty-state">No results in this filter.</div>}
            </div>
          </article>
        </section>

        <aside className="analysis-stack">
          <article className="card detail-card">
            <h2 className="section-heading">Clinical flags <span className="muted">Marek</span></h2>
            <div className="flag-list">
              {clinicalFlags.map((flag) => (
                <div className="flag-row" key={flag.label}>
                  <span className={`flag-dot flag-${flag.tone}`} />
                  <div>
                    <strong>{flag.label}</strong>
                    <span>{flag.detail}</span>
                  </div>
                </div>
              ))}
            </div>
            <div className="contradiction-inline">
              <BatteryCharging />
              <div>
                <strong>Wearable vs self-report</strong>
                <p>Sleep and hydration are clinician-reported; Watch values differ materially.</p>
              </div>
            </div>
          </article>

          <article className="card watchlist-card">
            <h2 className="section-heading">
              Connected devices
              <span className="muted">Synced {lastSync}</span>
            </h2>
            {connectedDevices.map((device) => (
              <div className="device-row" key={device.id}>
                <span className="device-icon"><Watch /></span>
                <div className="device-info">
                  <strong>{device.name}</strong>
                  <span>{device.detail} · {device.lastSync}</span>
                </div>
                <span className={`status-pill ${device.status === "Syncing" ? "status-review" : "status-stable"}`}>{device.status}</span>
              </div>
            ))}
          </article>

          <article className="card watchlist-card">
            <h2 className="section-heading"><Droplets /> Hydration check</h2>
            <div className="hydration-value">0.9 L<span>/ 1.5 L target</span></div>
            <div className="progress-track hydration-track">
              <div className="progress-fill" style={{ width: "60%" }} />
            </div>
            <p className="chart-note hydration-note">Self-reported intake is below the target associated with Marek&apos;s morning headache pattern.</p>
          </article>
        </aside>
      </div>

      <p className="module-footnote">Wearable values are illustrative demo data and require clinician verification.</p>
    </div>
  );
}
