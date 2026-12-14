# Technical Project Documentation (B.Tech Microproject)

**Project Title:** AI-Based Automatic Quiz Generation and Evaluation System Using Large Language Models (LLMs)

---

## 1. Abstract
This system automates educational assessment creation and grading from PDF study documents or lecture notes using a pretrained **Google Gemini Flash-Lite** LLM (`gemini-3.5-flash-lite`), **PyMuPDF**, and a glassmorphic **Gradio** web interface. It supports four assessment formats (**MCQs**, **True or False**, **Short Answers**, and **Mixed Mode** with automatic or custom question-type distribution), enforces structured JSON outputs via **Pydantic**, and uses a hybrid evaluation pipeline combining deterministic Python matching for objective items with AI-based semantic partial-credit grading for short answers.

---

## 2. System Architecture & Data Flow

```mermaid
flowchart LR
    A["Study Material\n(PDF / Manual Text / Sample)"] --> B["PyMuPDF & Text Preprocessor\n(src/pdf_processor.py)"]
    B --> C["Prompt Engineering & Mixed Distribution\n(src/llm_quiz_generator.py)"]
    C --> D["Pretrained Gemini Flash-Lite\n(Structured JSON Quiz)"]
    D --> E["Gradio Interactive Quiz UI\n(Timer, Progress, Q1..QN Nav, Dark/Light)"]
    E --> F1["Python Exact Matcher\n(MCQs & True/False)"]
    E --> F2["Gemini Semantic Grader\n(Short Answers + Partial Marks)"]
    F1 --> G["Performance Dashboard\n(KPIs, Plotly Charts, Feedback & CSV)"]
    F2 --> G
```

---

## 3. Core Modules

| Module | File | Responsibilities |
| :--- | :--- | :--- |
| **Config** | `src/config.py` | Secure `.env` loading (`GEMINI_API_KEY`), quiz modes, difficulty rubrics, timer presets, and validation constants. |
| **PDF Processor** | `src/pdf_processor.py` | Multi-page PyMuPDF text extraction, encrypted/corrupted/scanned PDF handling, ligature/hyphenation/whitespace cleaning. |
| **LLM Generator & Semantic Grader** | `src/llm_quiz_generator.py` | Mixed-mode distribution (`Auto` / `Custom`), prompt engineering, Pydantic schema enforcement (`GeneratedQuiz`, `ShortAnswerEvaluationBatch`). |
| **Hybrid Evaluator** | `src/quiz_evaluator.py` | Deterministic matching for `mcq`/`true_false`, batched AI semantic evaluation for `short_answer`, partial-mark aggregation, retake prep, CSV export. |
| **UI Components** | `src/ui_components.py` | Glassmorphism CSS, Dark/Light mode styling, HUD progress/timer HTML, Plotly donut/stacked bar charts, review cards. |
| **Gradio App** | `app.py` | 3-stage `gr.Blocks` workflow, `gr.State` management, `gr.Timer` clock & auto-submit, `Q1..QN` navigation, `gr.DownloadButton`. |

---

## 4. Hybrid Evaluation Logic

1. **MCQs (`1.0` mark) & True/False (`1.0` mark)**:
   - Evaluated locally in Python via case- and whitespace-normalized exact matching against `correct_answer`.
2. **Short Answers (`2.0` marks)**:
   - Blank responses are immediately recorded as `Unanswered` (`0.0` marks) without calling the API.
   - Non-empty responses are sent in a single batched structured JSON request to Gemini Flash-Lite (`evaluate_short_answers_with_ai`), which compares each student response against the question's predefined `evaluation_criteria` and reference `correct_answer`, awarding partial marks in `0.5` increments (`0.0`, `0.5`, `1.0`, `1.5`, `2.0`) alongside matched/missed criteria and constructive feedback.

---

## 5. Suggested 4-Member B.Tech Microproject Division

| Team Member | Assigned Area | Key Files Owned |
| :--- | :--- | :--- |
| **Member 1** | Gradio Frontend, Glassmorphism CSS, Dark/Light Theme & Timer UX | `app.py`, `src/ui_components.py` |
| **Member 2** | PDF Ingestion & Text Preprocessing Pipeline | `src/pdf_processor.py`, `sample_data/generate_sample_pdf.py`, `tests/test_pdf_processor.py` |
| **Member 3** | Prompt Engineering, 4-Mode JSON Schemas & AI Semantic Grading | `src/llm_quiz_generator.py`, `src/config.py`, `tests/test_llm_quiz_generator.py` |
| **Member 4** | Hybrid Evaluation Engine, Plotly Analytics, CSV Export & Documentation | `src/quiz_evaluator.py`, `tests/test_quiz_evaluator.py`, `README.md`, `docs/PROJECT_DOCUMENTATION.md` |
