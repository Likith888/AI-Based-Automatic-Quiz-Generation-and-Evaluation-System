"""Application configuration, constants, quiz modes, and secure environment loading."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

APP_TITLE = "AI-Based Automatic Quiz Generation and Evaluation System"
APP_SHORT_TITLE = "AI Quiz Generator & Evaluator"
APP_SUBTITLE = (
    "Powered by Pretrained Google Gemini Flash-Lite LLM, PyMuPDF & Gradio — "
    "Supporting MCQs, True/False, Short Answers & Mixed Mode with AI Semantic Grading."
)

# Pretrained Gemini Flash-Lite models (CPU-friendly API inference, no GPU required)
DEFAULT_MODEL = "gemini-3.5-flash-lite"
AVAILABLE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemini-2.5-flash-lite",
]

# Difficulty rubrics
DIFFICULTY_DESCRIPTIONS: dict[str, str] = {
    "Easy": (
        "Focus on foundational definitions, direct facts, key terminology, and "
        "straightforward recall explicitly stated in the study material."
    ),
    "Medium": (
        "Focus on conceptual understanding, cause-and-effect relationships, "
        "comparisons between concepts, and practical application of the material."
    ),
    "Hard": (
        "Focus on deep analytical reasoning, multi-concept synthesis, subtle "
        "distinctions, edge cases, and inferential questions grounded in the text."
    ),
}
DIFFICULTY_LEVELS = tuple(DIFFICULTY_DESCRIPTIONS.keys())

# Quiz Modes and Question Types
QUIZ_MODES = ("MCQs", "True or False", "Short Answers", "Mixed Mode")
QUESTION_TYPES = ("mcq", "true_false", "short_answer")
QUESTION_TYPE_LABELS: dict[str, str] = {
    "mcq": "Multiple Choice",
    "true_false": "True or False",
    "short_answer": "Short Answer",
}
DEFAULT_MARKS_BY_TYPE: dict[str, float] = {
    "mcq": 1.0,
    "true_false": 1.0,
    "short_answer": 2.0,
}

# Quiz limits and timer options
MIN_QUESTIONS = 1
MAX_QUESTIONS = 50
DEFAULT_QUESTIONS = 6

TIMER_OPTIONS: dict[str, int] = {
    "No Time Limit (Stopwatch)": 0,
    "Auto (1 min / question)": -1,
    "5 Minutes": 300,
    "10 Minutes": 600,
    "15 Minutes": 900,
    "20 Minutes": 1200,
    "30 Minutes": 1800,
    "45 Minutes": 2700,
    "60 Minutes": 3600,
}

# Text and PDF validation limits
MAX_PDF_SIZE_MB = 50
MIN_TEXT_LENGTH = 100
MIN_WORD_COUNT = 20
MAX_CONTEXT_CHARS = 80000


def get_api_key(session_override: str | None = None) -> str:
    """Resolve Gemini API key from session input or environment variables."""
    if session_override and session_override.strip():
        return session_override.strip()

    env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    env_key = env_key.strip()
    if env_key == "your_gemini_api_key_here":
        return ""
    return env_key


def has_env_api_key() -> bool:
    """Return True if a non-placeholder API key is configured in environment variables."""
    return bool(get_api_key(session_override=None))


def get_model_name(selected_model: str | None = None) -> str:
    """Resolve the Gemini Flash-Lite model identifier."""
    if selected_model and selected_model.strip():
        return selected_model.strip()
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    return env_model or DEFAULT_MODEL
