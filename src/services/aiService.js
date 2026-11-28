export const USE_MOCK_API = true;
export const API_BASE_URL = "http://localhost:8000";

const initialQuestions = [
  { id: "q1", text: "Reflux symptoms returning after late meals?" },
  { id: "q2", text: "Still drinking less than 1 L of water a day?" },
  { id: "q3", text: "Fever or chills despite a normal temperature?" },
];

const patientQuestions = {
  marek: initialQuestions,
  anika: [
    { id: "q1", text: "Fatigue still started right after the March viral illness?" },
    { id: "q2", text: "Any bleeding, heavy periods or dietary restriction since then?" },
    { id: "q3", text: "Fever, night sweats or unintentional weight loss?" },
  ],
  tomasz: [
    { id: "q1", text: "Home blood pressure still above 130/80 in the morning?" },
    { id: "q2", text: "Loud snoring or witnessed breathing pauses during sleep?" },
    { id: "q3", text: "Any chest pain, visual disturbance or focal weakness?" },
  ],
  ewa: [
    { id: "q1", text: "Dizziness started after the new antihypertensive dose?" },
    { id: "q2", text: "Symptoms worse on standing up quickly or after meals?" },
    { id: "q3", text: "Any falls, syncope or palpitations in the last two weeks?" },
  ],
};

export function getStarterQuestions(patientId = "marek") {
  return (patientQuestions[patientId] ?? initialQuestions).map((question) => ({ ...question }));
}

const wait = (milliseconds) => new Promise((resolve) => window.setTimeout(resolve, milliseconds));

async function postJson(path, payload) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch (error) {
    throw new Error(`Could not connect to the clinical analysis service: ${error.message}`);
  }

  if (!response.ok) {
    throw new Error(`Clinical analysis service returned ${response.status} ${response.statusText}.`);
  }

  try {
    return await response.json();
  } catch {
    throw new Error("Clinical analysis service returned invalid JSON.");
  }
}

function isQuestionList(value) {
  return Array.isArray(value) && value.every(
    (question) => question && typeof question.id === "string" && typeof question.text === "string",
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
    data.evidence.every((item) =>
      item &&
      typeof item.id === "string" &&
      typeof item.source === "string" &&
      typeof item.text === "string" &&
      ["supports", "contradiction", "noise"].includes(item.type) &&
      Array.isArray(item.related_hypotheses),
    ) &&
    Array.isArray(data.hypotheses) &&
    data.hypotheses.every((item) =>
      item &&
      typeof item.id === "string" &&
      typeof item.title === "string" &&
      typeof item.score === "number" &&
      typeof item.summary === "string" &&
      (item.reasoning_steps === undefined ||
        (Array.isArray(item.reasoning_steps) && item.reasoning_steps.every((step) => typeof step === "string"))),
    );

  if (!valid) {
    throw new Error("Clinical analysis response does not match the required response contract.");
  }
  return data;
}

const mockCases = {
  marek: {
    trap: {
      title: "Viral infection rejected",
      reason: "Morning pattern + reflux history outweigh a viral anchor.",
    },
    contradiction: "Self-report 7h sleep vs Watch 4h 40m",
    evidence: [
      { id: "e1", source: "Record · Oct 12", text: "Reflux + morning throat tickle", type: "supports", related_hypotheses: ["h1", "h2"] },
      { id: "e2", source: "Lifestyle", text: "Water intake <1 L / day", type: "supports", related_hypotheses: ["h1"] },
      { id: "e3", source: "Symptoms", text: "Headache · non-specific", type: "noise", related_hypotheses: ["h1", "h2", "h3"] },
      { id: "e4", source: "Sleep history", text: "7h reported · Watch 4h 40m", type: "contradiction", related_hypotheses: ["h1", "h2", "h3"] },
    ],
    hypotheses: [
      {
        title: "Reflux + Dehydration",
        base: 78,
        summary: "Reflux history + low fluid intake.",
        reasoning_steps: [
          "No fever (36.7 °C) reduces likelihood of acute viral infection.",
          "History of Oct 12 reflux matches morning throat tickle.",
          "Low fluid intake (<1 L/day) + 4h 40m sleep explain headache and drowsiness.",
        ],
      },
      {
        title: "Allergy",
        base: 14,
        summary: "Morning tickle; limited supporting evidence.",
        reasoning_steps: [
          "A morning throat tickle can occur with allergies.",
          "The available history contains stronger evidence for reflux.",
        ],
      },
      {
        title: "Viral",
        base: 8,
        summary: "Low likelihood; normal temperature.",
        reasoning_steps: [
          "Normal temperature and the recurring morning pattern weaken an acute viral explanation.",
        ],
      },
    ],
    modifiers: { q1No: -14, q2No: -14, q3Yes: -24, secondaryQ1No: 8, secondaryQ3Yes: -2 },
  },
  anika: {
    trap: {
      title: "Anemia treated without workup",
      reason: "Ferritin is normal and there was no response to supplementation.",
    },
    contradiction: "Self-reported 9h sleep vs Watch 6h 10m",
    evidence: [
      { id: "e1", source: "Record · Nov 14", text: "Fatigue after a viral illness", type: "supports", related_hypotheses: ["h1"] },
      { id: "e2", source: "Labs", text: "Ferritin 68 ng/mL · TSH 2.1 mIU/L", type: "supports", related_hypotheses: ["h1"] },
      { id: "e3", source: "Symptoms", text: "Poor concentration · non-specific", type: "noise", related_hypotheses: ["h1", "h2", "h3"] },
      { id: "e4", source: "Sleep history", text: "9h reported · Watch 6h 10m", type: "contradiction", related_hypotheses: ["h1", "h2", "h3"] },
    ],
    hypotheses: [
      {
        title: "Post-viral fatigue",
        base: 64,
        summary: "Temporal link to a recent infection.",
        reasoning_steps: [
          "Fatigue started after the March viral pharyngitis.",
          "Iron and thyroid panels are within reference range.",
          "Watch sleep is shorter than reported, which amplifies perceived fatigue.",
        ],
      },
      {
        title: "Iron deficiency",
        base: 21,
        summary: "Ferritin 68 ng/mL; no support.",
        reasoning_steps: ["Ferritin is normal, so iron deficiency is unlikely."],
      },
      {
        title: "Thyroid dysfunction",
        base: 15,
        summary: "TSH within reference range.",
        reasoning_steps: ["TSH 2.1 mIU/L sits mid-range."],
      },
    ],
    modifiers: { q1No: -10, q2No: -4, q3Yes: -16, secondaryQ1No: 6, secondaryQ3Yes: -3 },
  },
  tomasz: {
    trap: {
      title: "White-coat hypertension",
      reason: "Home readings remain elevated across the full two-week log.",
    },
    contradiction: "Clinic BP 148/92 vs home 132/84",
    evidence: [
      { id: "e1", source: "Record · Nov 12", text: "Home BP log above target", type: "supports", related_hypotheses: ["h1", "h2"] },
      { id: "e2", source: "Lifestyle", text: "3 cups of coffee · 5h 50m sleep", type: "supports", related_hypotheses: ["h1", "h2"] },
      { id: "e3", source: "Symptoms", text: "Morning headaches · non-specific", type: "noise", related_hypotheses: ["h1", "h2", "h3"] },
      { id: "e4", source: "Sleep history", text: "Self-report 7h 30m · Watch 5h 50m", type: "contradiction", related_hypotheses: ["h1", "h2", "h3"] },
    ],
    hypotheses: [
      {
        title: "Uncontrolled hypertension",
        base: 59,
        summary: "Persistent morning elevation.",
        reasoning_steps: [
          "Twelve days of home readings remain above target.",
          "Morning headaches fit sustained nocturnal elevation.",
        ],
      },
      {
        title: "Sleep apnea",
        base: 27,
        summary: "Snoring and short sleep reported.",
        reasoning_steps: ["Snoring plus measured 5h 50m sleep keeps apnea on the list."],
      },
      {
        title: "White-coat effect",
        base: 14,
        summary: "Home log does not support it.",
        reasoning_steps: ["Home readings are close to clinic readings, weakening a white-coat explanation."],
      },
    ],
    modifiers: { q1No: -12, q2No: -6, q3Yes: -14, secondaryQ1No: 7, secondaryQ3Yes: -4 },
  },
  ewa: {
    trap: {
      title: "Benign positional vertigo",
      reason: "Dizziness began after the medication change, not with head movement.",
    },
    contradiction: "Pharmacy fill Nov 06 vs reported start Oct 30",
    evidence: [
      { id: "e1", source: "Record · Nov 08", text: "Dizziness after antihypertensive change", type: "supports", related_hypotheses: ["h1", "h2"] },
      { id: "e2", source: "Observations", text: "Standing BP drop of 22 mmHg", type: "supports", related_hypotheses: ["h1"] },
      { id: "e3", source: "Symptoms", text: "Dry mouth · non-specific", type: "noise", related_hypotheses: ["h1", "h2", "h3"] },
      { id: "e4", source: "Medication history", text: "Pharmacy fill Nov 06 · reported start Oct 30", type: "contradiction", related_hypotheses: ["h1", "h2", "h3"] },
    ],
    hypotheses: [
      {
        title: "Orthostatic hypotension",
        base: 71,
        summary: "Standing BP drop of 22 mmHg.",
        reasoning_steps: [
          "Symptom onset follows a new antihypertensive.",
          "Sitting-to-standing systolic drop is 22 mmHg.",
        ],
      },
      {
        title: "Medication interaction",
        base: 19,
        summary: "Two agents affect blood pressure.",
        reasoning_steps: ["Two antihypertensive agents overlap in the current list."],
      },
      {
        title: "Vestibular cause",
        base: 10,
        summary: "No positional trigger described.",
        reasoning_steps: ["Dizziness is not linked to head movement."],
      },
    ],
    modifiers: { q1No: -11, q2No: -5, q3Yes: -15, secondaryQ1No: 6, secondaryQ3Yes: -3 },
  },
};

function makeMockAnalysis(answers = {}, patientId = "marek") {
  const mockCase = mockCases[patientId] ?? mockCases.marek;
  const { modifiers } = mockCase;

  const primaryRaw = Math.max(
    5,
    mockCase.hypotheses[0].base
      + (answers.q1 === "No" ? modifiers.q1No : 0)
      + (answers.q2 === "No" ? modifiers.q2No : 0)
      + (answers.q3 === "Yes" ? modifiers.q3Yes : 0),
  );
  const secondaryRaw = Math.max(
    3,
    mockCase.hypotheses[1].base
      + (answers.q1 === "No" ? modifiers.secondaryQ1No : 0)
      + (answers.q3 === "Yes" ? modifiers.secondaryQ3Yes : 0),
  );
  const tertiaryRaw = Math.max(3, 100 - primaryRaw - secondaryRaw);
  const total = primaryRaw + secondaryRaw + tertiaryRaw;
  const primaryScore = Math.round((primaryRaw / total) * 100);
  const secondaryScore = Math.round((secondaryRaw / total) * 100);
  const tertiaryScore = 100 - primaryScore - secondaryScore;

  const scores = [primaryScore, secondaryScore, tertiaryScore];

  return {
    obvious_trap: { ...mockCase.trap },
    data_contradiction: { summary: mockCase.contradiction },
    evidence: mockCase.evidence.map((item) => ({ ...item, related_hypotheses: [...item.related_hypotheses] })),
    hypotheses: mockCase.hypotheses.map((hypothesis, index) => ({
      id: `h${index + 1}`,
      title: hypothesis.title,
      score: scores[index],
      summary: hypothesis.summary,
      reasoning_steps: [...hypothesis.reasoning_steps],
    })),
  };
}

export async function fetchClarifyingQuestions({ patient, symptoms }) {
  if (USE_MOCK_API) {
    await wait(600 + Math.floor(Math.random() * 301));
    if (!patient || !symptoms?.trim()) {
      throw new Error("Add patient details and symptoms before generating questions.");
    }
    const clinicQuestions = patientQuestions[patient.id];
    if (clinicQuestions) return clinicQuestions.map((question) => ({ ...question }));
    return initialQuestions.map((question) => ({ ...question }));
  }

  const response = await postJson("/api/questions", { patient, symptoms });
  const questions = response?.questions ?? response;
  if (!isQuestionList(questions)) {
    throw new Error("Questions response must contain a questions array with id and text fields.");
  }
  return questions;
}

export async function analyzeVisit({ patient, symptoms, answers }) {
  if (USE_MOCK_API) {
    await wait(600 + Math.floor(Math.random() * 301));
    if (!patient || !symptoms?.trim()) {
      throw new Error("Add patient details and symptoms before analyzing this visit.");
    }
    return validateAnalysis(makeMockAnalysis(answers, patient?.id));
  }

  return validateAnalysis(await postJson("/api/analyze", { patient, symptoms, answers }));
}
