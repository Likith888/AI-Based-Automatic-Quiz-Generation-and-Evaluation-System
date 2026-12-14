---
title: AI Quiz Generator and Evaluator
sdk: gradio
app_file: app.py
python_version: "3.10"
---

# AI-Based Automatic Quiz Generation and Evaluation System Using LLMs

A modern, lightweight, CPU-only web application built with **Python**, **Gradio**, **PyMuPDF**, and the **Google Gemini API** (pretrained **Gemini Flash-Lite** LLM). Designed for VS Code compatibility and structured for a 4-member **B.Tech Microproject**.

---

## Key Features

- **4 Interactive Quiz Modes**:
  - **MCQs**: 4-option multiple-choice questions with exact Python answer matching (`1 mark` each).
  - **True or False**: Clear declarative statements with instant Python matching (`1 mark` each).
  - **Short Answers**: Open-ended questions evaluated semantically by **Gemini Flash-Lite** against predefined rubric criteria with **partial marks** and constructive feedback (`2 marks` each).
  - **Mixed Mode**: Combines all three formats with **Auto** or **Custom** question-type distribution.
- **PDF Ingestion & Preprocessing**: Upload multi-page PDFs (extracted via **PyMuPDF**) or paste study text manually, plus built-in sample notes. Cleans PDF ligatures, hyphenated line breaks, control characters, and extra whitespace.
- **Modern Glassmorphic Gradio UI**:
  - Gradient backgrounds, frosted-glass cards, smooth CSS transitions, rounded controls, and **Dark / Light Mode** toggle.
  - **Live Quiz HUD**: Real-time progress bar, clickable `Q1..QN` question navigator pills, `Previous`/`Next`/`Clear` controls, and a **live quiz timer** (`gr.Timer`) supporting stopwatch mode or countdown with auto-submit.
- **Performance Dashboard & Export**:
  - KPI glass cards (`Total Score`, `Percentage`, `Correct`, `Partial`, `Incorrect`, `Unanswered`).
  - Interactive **Plotly** charts (Response Distribution donut + Question-Type / Topic stacked bar chart).
  - Filterable detailed review displaying predefined evaluation criteria, AI semantic feedback, and explanations.
  - **Retake Quiz** (with optional shuffling) and **Download Results (CSV)** via `gr.DownloadButton`.
- **Secure & Hardware-Free**: Loads `GEMINI_API_KEY` from `.env` via `python-dotenv`; requires no GPU, no custom training dataset, and no local model fine-tuning.

---

## Folder Structure

```text
Microproject 1/
├── .env.example                    # Template for GEMINI_API_KEY and GEMINI_MODEL
├── .gitignore                      # Git ignore rules (.env, caches, venv)
├── .vscode/
│   ├── launch.json                 # VS Code F5 debug config (runs app.py)
│   └── settings.json               # VS Code Python & pytest settings
├── app.py                          # Main Gradio Blocks application & event wiring
├── requirements.txt                # Project Python dependencies (Gradio, PyMuPDF, GenAI, Plotly)
├── README.md                       # Setup, usage, and testing instructions
├── docs/
│   └── PROJECT_DOCUMENTATION.md    # Technical report & 4-member B.Tech division guide
├── sample_data/
│   ├── sample_study_material.txt   # Built-in AI, ML & OS notes for instant testing
│   └── generate_sample_pdf.py      # Script to generate sample_study_material.pdf
├── src/
│   ├── __init__.py
│   ├── config.py                   # Env loading, quiz modes, timer options & constants
│   ├── pdf_processor.py            # PyMuPDF extraction & text preprocessing
│   ├── llm_quiz_generator.py       # Prompt engineering, structured JSON & AI short-answer grading
│   ├── quiz_evaluator.py           # Hybrid evaluation engine (Python + AI) & CSV export
│   └── ui_components.py            # Custom CSS, dark/light theme, glass HTML cards & Plotly charts
└── tests/
    ├── __init__.py
    ├── test_pdf_processor.py       # Unit tests for PyMuPDF extraction & cleaning
    ├── test_llm_quiz_generator.py  # Unit tests for 4 modes, distribution, JSON & AI grading mocks
    └── test_quiz_evaluator.py      # Unit tests for hybrid scoring, partial marks & CSV export
```

---

## Installation & Setup (VS Code Friendly)

### 1. Prerequisites
- Python **3.10+**
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)
- VS Code (recommended)

### 2. Create and Activate a Virtual Environment

Open the [Microproject 1](file:///c:/Users/LENOVO/OneDrive/Desktop/winter%20term/Microproject%201) folder in VS Code and open a PowerShell terminal (`Ctrl + ~`):

```powershell
cd "c:\Users\LENOVO\OneDrive\Desktop\winter term\Microproject 1"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

*(If you previously installed the earlier Streamlit requirements into `.venv`, running `pip install -r requirements.txt` will install `gradio` cleanly into the same environment.)*

### 3. Configure `.env`
Open `.env` and set your Gemini API key:
```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 4. (Optional) Generate Sample PDF
```powershell
python sample_data/generate_sample_pdf.py
```

---

## Deploy from GitHub to Hugging Face Spaces

The GitHub Actions workflow deploys the `main` branch to a Hugging Face Gradio
Space. The current workflow creates a private Space if one does not exist.

1. For `smartquizai.com`, create the Space first as **Protected** with the
   Gradio SDK. Hugging Face requires a PRO, Team, or Enterprise plan for
   protected Spaces and custom domains. Private Spaces cannot use custom
   domains. The deployment workflow preserves an existing Space's visibility.
2. In GitHub, open **Settings → Secrets and variables → Actions**:
   - Add the repository variable `HF_SPACE` with the Space ID, for example
     `Likith888/ai-quiz-generator-evaluator`.
   - Add the repository secret `HF_TOKEN` using a Hugging Face access token
     that has write permission.
3. In Hugging Face, set `GEMINI_API_KEY` in the Space's **Settings → Variables
   and secrets**. Optionally set `GEMINI_MODEL` to override the default.
4. Add `smartquizai.com` in the Space's **Settings → Custom Domain**, then
   configure the DNS records Hugging Face displays for your DNS provider.
5. Push to `main` or run the **Deploy to Hugging Face Space** workflow manually.

`.env` is excluded from deployment; never put API keys in GitHub source files
or commit history.

---

## Running the Application

### Option A: Terminal
```powershell
python app.py
```
Gradio will launch at `http://127.0.0.1:7860` and automatically open in your browser.

### Option B: VS Code (`F5`)
1. Select the `.venv` Python interpreter (`Ctrl + Shift + P` → **Python: Select Interpreter**).
2. Press **F5** (uses `.vscode/launch.json` → `Run Gradio Quiz App`).

---

## Testing Procedures

### 1. Automated Unit Tests (No API Key Required)
```powershell
pytest -v
```
Tests validate PyMuPDF extraction, text preprocessing, all 4 quiz modes, Mixed Mode auto/custom distribution, Pydantic JSON validation, mocked Gemini generation, mocked AI semantic grading with partial marks, hybrid Python scoring, retake logic, and CSV export.

### 2. End-to-End Manual Testing Checklist
1. **PDF & Text Ingestion**: Load `sample_data/sample_study_material.pdf` (or built-in sample notes) and verify word count, page count, and cleaned preview.
2. **Mixed Mode Distribution**: Select **Mixed Mode** → **Custom**, verify live mix calculation and mismatch warning when counts do not equal total questions.
3. **Interactive Quiz & Timer**: Generate a Mixed Mode quiz, navigate with `Q1..QN` pills and `Previous`/`Next`, test **Dark / Light** toggle, and watch the live progress bar and timer update.
4. **Hybrid Evaluation**: Answer MCQs/True-False, write a partial short answer, leave one question blank, and click **Submit & Evaluate**. Confirm partial marks, AI feedback, predefined rubric criteria, Plotly charts, retake, and CSV download all work properly.

---

## Further Documentation
See [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md) for the complete architecture, prompt engineering, hybrid grading design, and 4-member B.Tech team division.
