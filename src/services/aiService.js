export const USE_MOCK_API = false;
export const API_BASE_URL = "http://127.0.0.1:8000";

const REQUEST_TIMEOUT_MS = 90000;

const wait = (milliseconds) => new Promise((resolve) => window.setTimeout(resolve, milliseconds));

function networkError(error) {
  if (error?.name === "AbortError") {
    const abort = new Error(
      `Dr.House backend did not respond within ${Math.round(REQUEST_TIMEOUT_MS / 1000)} seconds. Check that uvicorn is running on ${API_BASE_URL}.`,
    );
    abort.name = "AbortError";
    return abort;
  }
  return new Error(
    `Cannot reach the Dr.House backend at ${API_BASE_URL}. Start it with "uvicorn app:app --port 8000" and retry.`,
  );
}

async function postJson(path, payload, externalSignal) {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  const forwardAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) controller.abort();
    else externalSignal.addEventListener("abort", forwardAbort, { once: true });
  }
  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
  } catch (error) {
    throw networkError(error);
  } finally {
    window.clearTimeout(timer);
    externalSignal?.removeEventListener("abort", forwardAbort);
  }

  if (!response.ok) {
    let detail = "";
    try {
      const body = await response.json();
      detail = body?.detail ? ` ${JSON.stringify(body.detail)}` : "";
    } catch {
      detail = "";
    }
    throw new Error(`Dr.House backend returned ${response.status} ${response.statusText}.${detail}`);
  }

  try {
    return await response.json();
  } catch {
    throw new Error("Dr.House backend returned an invalid JSON payload.");
  }
}

function isQuestionList(value) {
  return (
    Array.isArray(value) &&
    value.length > 0 &&
    value.every(
      (question) =>
        question && typeof question.id === "string" && typeof question.text === "string" && question.text.trim(),
    )
  );
}

function validateAnalysis(data) {
  const valid =
    data &&
    data.obvious_trap &&
    typeof data.obvious_trap.title === "string" &&
    typeof data.obvious_trap.reason === "string" &&
    data.data_contradiction &&
    typeof data.data_contradiction.summary === "string" &&
    Array.isArray(data.evidence) &&
    data.evidence.every(
      (item) =>
        item &&
        typeof item.id === "string" &&
        typeof item.source === "string" &&
        typeof item.text === "string" &&
        ["supports", "contradiction", "noise"].includes(item.type) &&
        Array.isArray(item.related_hypotheses),
    ) &&
    Array.isArray(data.hypotheses) &&
    data.hypotheses.length > 0 &&
    data.hypotheses.every(
      (item) =>
        item &&
        typeof item.id === "string" &&
        typeof item.title === "string" &&
        Number.isFinite(Number(item.score)) &&
        typeof item.summary === "string" &&
        (item.reasoning_steps === undefined ||
          (Array.isArray(item.reasoning_steps) &&
            item.reasoning_steps.every((step) => typeof step === "string"))),
    );

  if (!valid) {
    throw new Error("Clinical analysis response does not match the required response contract.");
  }

  return {
    ...data,
    hypotheses: [...data.hypotheses]
      .map((hypothesis) => ({ ...hypothesis, score: Number(hypothesis.score) }))
      .sort((a, b) => b.score - a.score),
  };
}

/* -------------------------------------------------------------------------- */
/* Offline demo fallback (only used when USE_MOCK_API is switched back to true) */
/* -------------------------------------------------------------------------- */

function mockQuestions({ symptoms }) {
  const text = (symptoms || "").toLowerCase();
  const questions = [];
  if (/throat|reflux|tickle|cough/.test(text)) {
    questions.push("Does the throat or cough complaint appear mainly in the morning or after late meals?");
  }
  if (/headache|dizz|fatigue|tired/.test(text)) {
    questions.push("Is the headache or fatigue worst right after waking up?");
  }
  if (/palpitation|heart|chest/.test(text)) {
    questions.push("Do the palpitations start after coffee, stress or standing up quickly?");
  }
  questions.push("Has the measured wearable sleep matched what the patient reports this week?");
  questions.push("Is there any fever, night sweats or unintentional weight loss the patient has not reported?");
  return questions.slice(0, 4).map((question, index) => ({ id: `q${index + 1}`, text: question }));
}

function mockAnalysis({ patient, symptoms, answers = [] }) {
  const yes = answers.filter((answer) => answer.answer === "Yes").length;
  const total = Math.max(1, answers.length);
  const primary = Math.min(88, 55 + Math.round((yes / total) * 30));
  const secondary = Math.max(8, Math.round((100 - primary) * 0.6));
  return {
    obvious_trap: {
      title: "Viral upper airway infection rejected",
      reason: "The wearable data and the visit history point to a recurring trigger rather than an acute infection.",
    },
    data_contradiction: { summary: "" },
    evidence: [
      {
        id: "e1",
        source: "Symptoms",
        text: symptoms || "No symptoms recorded",
        type: "supports",
        related_hypotheses: ["h1"],
      },
      {
        id: "e2",
        source: "Lifestyle / Apple Watch",
        text: `Wearable context recorded for ${patient?.name ?? "the patient"}`,
        type: "supports",
        related_hypotheses: ["h1"],
      },
    ],
    hypotheses: [
      {
        id: "h1",
        title: "Lifestyle-triggered symptom pattern",
        score: primary,
        summary: `${yes}/${total} clarifying answers support a reversible trigger.`,
        reasoning_steps: ["Symptoms recur in a stable pattern.", "Wearable data shows a reversible trigger."],
      },
      {
        id: "h2",
        title: "Surface diagnosis",
        score: 100 - primary,
        summary: "Partially supported by the symptom text only.",
        reasoning_steps: ["First-pass reading of the symptoms."],
      },
    ],
  };
}

/* -------------------------------------------------------------------------- */
/* Public API                                                                  */
/* -------------------------------------------------------------------------- */

export async function fetchClarifyingQuestions({ patient, past_visits: pastVisits = [], symptoms, signal }) {
  if (!symptoms?.trim()) {
    throw new Error("Describe the symptoms before generating questions.");
  }

  if (USE_MOCK_API) {
    await wait(600);
    return mockQuestions({ symptoms });
  }

  const response = await postJson(
    "/api/questions",
    {
      patient: patient ?? {},
      past_visits: pastVisits,
      symptoms: symptoms.trim(),
    },
    signal,
  );
  const questions = response?.questions ?? response;
  if (!isQuestionList(questions)) {
    throw new Error("Questions response must contain a questions array with id and text fields.");
  }
  return questions;
}

export async function analyzeVisit({ patient, past_visits: pastVisits = [], symptoms, answers }) {
  if (!symptoms?.trim()) {
    throw new Error("Describe the symptoms before running the analysis.");
  }

  if (USE_MOCK_API) {
    await wait(700);
    return validateAnalysis(mockAnalysis({ patient, symptoms, answers: Object.values(answers ?? {}) }));
  }

  return validateAnalysis(
    await postJson("/api/analyze", {
      patient: patient ?? {},
      past_visits: pastVisits,
      symptoms: symptoms.trim(),
      answers: answers ?? [],
    }),
  );
}

export async function fetchHealth() {
  try {
    const response = await fetch(`${API_BASE_URL}/health`, { signal: AbortSignal.timeout?.(4000) });
    if (!response.ok) return null;
    return await response.json();
  } catch {
    return null;
  }
}
