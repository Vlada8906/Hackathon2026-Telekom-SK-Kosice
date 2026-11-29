# Dr. House — Clinical Co-Pilot

**Hackathon 2026 — Telekom SK Košice**  
**Challenge: AI in Education — Raising the Bar**

Dr. House is an AI-powered clinical reasoning workspace designed to help medical students and healthcare professionals challenge initial diagnostic assumptions, identify contradictory evidence, and explore alternative hypotheses before drawing conclusions.

> **Educational and research prototype.** Not a clinically validated diagnostic tool or a substitute for professional medical judgment.

## The Problem

Clinical reasoning can be affected by diagnostic anchoring: an initial, seemingly obvious explanation may receive too much attention while other relevant evidence is overlooked. Medical history, lifestyle, environmental exposure, and wearable data may contain important clues that are difficult to connect manually.

## Our Solution

Dr. House brings patient records, previous visits, vital signs, lifestyle information, and AI-assisted reasoning into a single workspace. It generates targeted clarifying questions and presents alternative hypotheses alongside supporting and conflicting evidence.

### Educational Value

The platform encourages active learning rather than simply presenting a final answer. Learners can practice clinical reasoning, recognize cognitive biases, evaluate evidence, and understand why additional information may change an initial hypothesis.

## Key Features

### 1. Patient Management

- Browse patients, review past visits, and inspect vital signs (BP, HR, temperature, SpO₂).
- Review lifestyle and wearable metrics, including sleep, stress, caffeine intake, and hydration.
- Add patients using **+ Add Patient**, with optional historical visits.
- Persist patient data in the browser using `localStorage`.

### 2. Context-Aware Clarifying Questions

- Submit a description of the patient's current symptoms.
- Combine the current complaint with previous visits, vital signs, lifestyle context, and the clinical knowledge base.
- Generate focused **Yes / No** questions through `POST /api/questions`.
- Require answers to the generated questions before running the final analysis.

### 3. Multi-Factor AI Analysis

- Combine the local model and knowledge base with LLM-assisted reasoning through `POST /api/analyze`.
- **Obvious Trap:** identify a plausible initial hypothesis that may be challenged by additional evidence.
- **Data Contradiction:** highlight inconsistencies between self-reported information, wearable data, medical history, and answers.
- **Evidence:** distinguish supporting, contradictory, and potentially irrelevant information.
- **Ranked Hypotheses:** display relative scores and explanatory reasoning steps.
- Save the visit to the patient's record.

The displayed scores are model outputs, not clinically validated or calibrated probabilities of disease.

## How It Works

```mermaid
flowchart TD
    A[Patient record and current symptoms] --> B[Context-aware clarifying questions]
    B --> C[User answers]
    C --> D[Multi-factor AI analysis]
    E[Local model and clinical knowledge base] --> B
    E --> D
    F[Perun LLM or configured fallback] --> B
    F --> D
    D --> G[Hypotheses, evidence and contradictions]
    G --> H[Review reasoning and save visit]
```

An offline rule-based mode is also available for running the prototype without an external LLM provider.

## Technology Stack

| Layer | Technologies |
| --- | --- |
| Frontend | React, Vite, Tailwind CSS |
| Backend | Python, FastAPI, Uvicorn, Pydantic |
| Data and machine learning | scikit-learn, pandas |
| LLM integration | Perun API (`deepseek-v4.1-flash`), OpenAI Python SDK, optional fallback provider |
| Knowledge base | Local clinical knowledge base (`ddxkb.pkl`) |
| Configuration | `python-dotenv`, environment variables |
| Local persistence | Browser `localStorage` |

## Project Structure

```text
.
├── src/                     # React + Vite + Tailwind frontend
├── ai_model/
│   ├── app.py               # FastAPI backend
│   ├── src/                 # Model and data processing modules
│   ├── data/                # Sample and demonstration clinical cases
│   ├── artifacts/
│   │   └── kb/
│   │       └── ddxkb.pkl    # Clinical knowledge base
│   ├── requirements.txt     # Python dependencies
│   └── .env.example         # Environment configuration template
├── package.json             # Frontend dependencies and scripts
└── README.md
```

## Getting Started

> **Setup note:** The following commands are based on the supplied project structure and standard FastAPI/Vite defaults. Confirm the startup commands, supported runtime versions, ports, environment variables, and artifact availability against the final submission before relying on them.

### Prerequisites

- Git, or a downloaded copy of the repository.
- Python (the project is described as Python 3.9 compatible; check the final requirements).
- Node.js and npm (use a version compatible with the project's Vite dependency).
- A Perun API key for online AI functionality, or offline mode for a local demonstration.
- Required local model/knowledge-base artifacts, including `ai_model/artifacts/kb/ddxkb.pkl`.

### 1. Obtain the project

```bash
git clone https://github.com/Vlada8906/Hackathon2026-Telekom-SK-Kosice.git
cd Hackathon2026-Telekom-SK-Kosice
```

Use the team's final submission branch if the completed application is not on the default branch.

### 2. Set up the backend

From the repository root:

```bash
cd ai_model
python -m venv .venv
```

Activate the virtual environment.

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Install the backend dependencies:

```bash
python -m pip install -r requirements.txt
```

Create a local `.env` file from `.env.example` if one does not already exist.

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**

```bash
cp .env.example .env
```

Open `.env` and configure the provider credentials and settings specified in the template. Never commit real API keys or the populated `.env` file.

Start the backend from the `ai_model` directory:

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Keep this terminal running. The usual FastAPI documentation URL is <http://127.0.0.1:8000/docs>, if enabled.

### 3. Set up and start the frontend

Open a second terminal in the repository root (the directory containing `package.json`).

```bash
npm install
npm run dev
```

Open the URL displayed by Vite in the terminal. The usual default is <http://localhost:5173>.

Keep both terminals running. Ensure the frontend API configuration or development proxy points to the actual backend address.

### 4. Offline mode (optional)

To demonstrate the application without an external LLM provider, set the following value in the backend `.env` file:

```dotenv
DRHOUSE_OFFLINE=1
```

Restart the backend. Offline mode uses deterministic rule-based logic rather than live LLM reasoning. The required local artifacts must still be available.

### Stopping the application

Press `Ctrl+C` in each terminal running a development server.

## Demo Walkthrough

1. Open the **Patients** page and select a demonstration patient, or add a fictional patient.
2. Review vital signs, medical history, past visits, and lifestyle or wearable information.
3. Start a new visit and describe the current symptoms.
4. Answer all AI-generated clarifying questions.
5. Run the analysis and inspect the **Obvious Trap**, **Data Contradiction**, **Evidence**, and **Ranked Hypotheses** sections.
6. Open **View reasoning steps** to examine the explanation and discuss alternative hypotheses.
7. Save the visit to the patient record.

Use fictional or appropriately de-identified demonstration cases only.

## API Overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| POST | `/api/questions` | Generate context-aware Yes / No clarifying questions. |
| POST | `/api/analyze` | Analyze the supplied context and answers; return hypotheses and evidence. |

Consult the backend's OpenAPI documentation, if enabled, for the actual request and response schemas.

## Data and Knowledge Base

The prototype uses a local clinical knowledge base (`ai_model/artifacts/kb/ddxkb.pkl`) and sample clinical cases. The AI-assisted analysis combines available patient context with the local model/knowledge base and the configured LLM or offline reasoning mode.

Dataset provenance, source licenses, and redistribution permissions should be verified before sharing or reusing medical datasets or derived artifacts. Synthetic scenarios are educational examples and must not be treated as clinically validated records.

Only load the bundled knowledge-base artifact from a trusted source. Python pickle files from untrusted sources can execute arbitrary code when loaded.

## Troubleshooting

| Issue | What to check |
| --- | --- |
| Frontend cannot connect to the backend | Confirm both servers are running and the frontend API address/proxy matches the backend port. |
| LLM request fails | Check the API credentials and provider configuration; try the offline mode for the demo. |
| Knowledge base cannot be loaded | Check that the required artifact exists at the location expected by the backend. |
| Python or Node dependency errors | Verify runtime compatibility and install dependencies in the correct directory. |
| Port already in use | Stop the conflicting process or use a free port and update the matching API configuration. |

## Limitations and Responsible Use

- Dr. House is a hackathon prototype for medical education and research, not a clinically validated medical device.
- AI-generated hypotheses and explanations may be incomplete or incorrect and require independent review.
- Relative hypothesis scores do not represent calibrated clinical probabilities or demonstrated diagnostic accuracy.
- Synthetic cases and rule-based offline outputs may not reflect the complexity of real clinical practice.
- Browser `localStorage` is not an appropriate secure medical-record storage system. Do not enter identifiable or sensitive real patient information.
- No clinical validation, regulatory approval, or production-grade privacy and security guarantees are claimed.

## Future Improvements

- Evaluate reasoning quality and calibration on independent, clinically reviewed datasets.
- Improve evidence retrieval, source attribution, and uncertainty communication.
- Expand educational case coverage and feedback for learners.
- Develop secure storage, access control, and audit logging for any future controlled research deployment.

---

Developed during **Hackathon 2026 — Telekom SK Košice**, under the challenge **AI in Education: Raising the Bar**.
