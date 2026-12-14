"""Prompt engineering, Gemini Flash-Lite structured quiz generation, and AI semantic grading."""

from __future__ import annotations

import json
import re
import time
from typing import Literal

from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field, model_validator

from src.config import (
    AVAILABLE_MODELS,
    DEFAULT_MARKS_BY_TYPE,
    DEFAULT_MODEL,
    DIFFICULTY_DESCRIPTIONS,
    DIFFICULTY_LEVELS,
    MAX_QUESTIONS,
    MIN_QUESTIONS,
    QUIZ_MODES,
)

QuestionType = Literal["mcq", "true_false", "short_answer"]


class QuizGenerationError(Exception):
    """Raised when LLM quiz generation, grading, or structured JSON validation fails."""


class QuizQuestion(BaseModel):
    """Schema for a single generated question (MCQ, True/False, or Short Answer)."""

    id: int = Field(description="1-based sequential question number.")
    question_type: QuestionType = Field(
        description="Question format: 'mcq', 'true_false', or 'short_answer'."
    )
    topic: str = Field(
        description="Short 2-4 word topic or concept tag derived from the study material."
    )
    question: str = Field(
        description="Question stem (or clear declarative statement for true_false)."
    )
    options: list[str] = Field(
        default_factory=list,
        description=(
            "Exactly 4 distinct options for 'mcq', ['True', 'False'] for 'true_false', "
            "or empty list [] for 'short_answer'."
        ),
    )
    correct_answer: str = Field(
        description=(
            "Exact matching option for 'mcq', 'True'/'False' for 'true_false', or concise "
            "model reference answer for 'short_answer'."
        )
    )
    evaluation_criteria: list[str] = Field(
        default_factory=list,
        description=(
            "2 to 4 key grading points/rubric criteria for 'short_answer' questions; "
            "empty list [] for 'mcq' and 'true_false'."
        ),
    )
    max_marks: float = Field(
        default=1.0,
        description="1.0 for mcq/true_false, 2.0 for short_answer.",
    )
    explanation: str = Field(
        description=(
            "Detailed explanation referencing the study material, clarifying why the "
            "answer is correct."
        )
    )

    @model_validator(mode="after")
    def validate_and_normalize(self) -> "QuizQuestion":
        """Normalize fields and enforce per-type structural invariants."""
        self.topic = self.topic.strip() or "General"
        self.question = self.question.strip()
        self.explanation = self.explanation.strip()
        self.correct_answer = self.correct_answer.strip()

        if not self.question:
            raise ValueError("Question text cannot be empty.")

        if self.question_type == "mcq":
            self.options = [_strip_option_prefix(opt) for opt in self.options if opt and opt.strip()]
            if len(self.options) != 4:
                raise ValueError("MCQ questions must contain exactly 4 non-empty options.")
            if len({opt.casefold() for opt in self.options}) != 4:
                raise ValueError("All 4 MCQ options must be distinct.")
            resolved = _resolve_mcq_answer(self.correct_answer, self.options)
            if resolved is None:
                raise ValueError(
                    f"MCQ correct_answer '{self.correct_answer}' does not match any of the 4 options."
                )
            self.correct_answer = resolved
            self.evaluation_criteria = []
            self.max_marks = DEFAULT_MARKS_BY_TYPE["mcq"]

        elif self.question_type == "true_false":
            self.options = ["True", "False"]
            normalized_tf = _normalize_true_false(self.correct_answer)
            if normalized_tf is None:
                raise ValueError(
                    f"True/False correct_answer '{self.correct_answer}' must be 'True' or 'False'."
                )
            self.correct_answer = normalized_tf
            self.evaluation_criteria = []
            self.max_marks = DEFAULT_MARKS_BY_TYPE["true_false"]

        elif self.question_type == "short_answer":
            self.options = []
            if not self.correct_answer:
                raise ValueError("Short answer questions must include a reference correct_answer.")
            cleaned_criteria = [c.strip() for c in self.evaluation_criteria if c and c.strip()]
            if not cleaned_criteria:
                cleaned_criteria = [
                    f"Accurately states the core concept: {self.correct_answer}"
                ]
            self.evaluation_criteria = cleaned_criteria
            self.max_marks = DEFAULT_MARKS_BY_TYPE["short_answer"]

        return self


class GeneratedQuiz(BaseModel):
    """Top-level structured JSON payload returned by the Gemini Flash-Lite LLM."""

    quiz_title: str = Field(description="Concise descriptive title for the generated quiz.")
    quiz_mode: str = Field(
        default="MCQs",
        description="Quiz mode ('MCQs', 'True or False', 'Short Answers', or 'Mixed Mode').",
    )
    difficulty: Literal["Easy", "Medium", "Hard"] = Field(
        description="Target difficulty level requested by the user."
    )
    questions: list[QuizQuestion] = Field(
        min_length=1,
        description="List of generated questions.",
    )

    @model_validator(mode="after")
    def reindex_questions(self) -> "GeneratedQuiz":
        """Ensure sequential 1-based question IDs."""
        self.quiz_title = self.quiz_title.strip() or "AI-Generated Study Quiz"
        self.quiz_mode = self.quiz_mode.strip() or "MCQs"
        for idx, question in enumerate(self.questions, start=1):
            question.id = idx
        return self


class ShortAnswerGrade(BaseModel):
    """AI semantic grading result for a single short-answer response."""

    question_id: int = Field(description="1-based ID of the graded question.")
    marks_awarded: float = Field(
        description="Marks awarded between 0.0 and max_marks (supports partial marks in 0.5 steps)."
    )
    status: Literal["Correct", "Partial", "Incorrect"] = Field(
        description="Grading classification based on criteria coverage."
    )
    feedback: str = Field(
        description="Constructive, specific feedback comparing the student's answer to the criteria."
    )
    matched_criteria: list[str] = Field(
        default_factory=list,
        description="Key rubric criteria satisfied by the student's response.",
    )
    missed_criteria: list[str] = Field(
        default_factory=list,
        description="Key rubric criteria missing or inaccurate in the student's response.",
    )


class ShortAnswerEvaluationBatch(BaseModel):
    """Batched semantic evaluation response from Gemini Flash-Lite."""

    results: list[ShortAnswerGrade] = Field(
        description="Evaluation entries matching the submitted short-answer question IDs."
    )


def _strip_option_prefix(option_text: str) -> str:
    """Remove accidental prefixes like 'A) ', 'B. ', '(C) ' from MCQ options."""
    cleaned = option_text.strip()
    return re.sub(r"^\(?[A-Da-d][\)\.\:\-]\s+", "", cleaned).strip()


def _resolve_mcq_answer(raw_answer: str, options: list[str]) -> str | None:
    """Resolve an MCQ correct_answer string to an exact option string."""
    candidate = raw_answer.strip()
    if not candidate:
        return None

    for option in options:
        if candidate == option or candidate.casefold() == option.casefold():
            return option

    stripped = _strip_option_prefix(candidate)
    for option in options:
        if stripped.casefold() == option.casefold():
            return option

    letter_match = re.fullmatch(r"(?:option\s*)?([A-Da-d])[\)\.\:]?", candidate, re.IGNORECASE)
    if letter_match:
        idx = ord(letter_match.group(1).upper()) - ord("A")
        if 0 <= idx < len(options):
            return options[idx]

    return None


def _normalize_true_false(raw_answer: str) -> str | None:
    """Normalize True/False strings to 'True' or 'False'."""
    token = raw_answer.strip().casefold()
    if token in {"true", "t", "yes", "correct"}:
        return "True"
    if token in {"false", "f", "no", "incorrect"}:
        return "False"
    return None


def resolve_question_distribution(
    quiz_mode: str,
    num_questions: int,
    mixed_strategy: str = "Auto",
    custom_mcq: int = 0,
    custom_tf: int = 0,
    custom_short: int = 0,
) -> dict[QuestionType, int]:
    """Compute and validate exact counts per question type for the chosen quiz mode."""
    if quiz_mode not in QUIZ_MODES:
        raise QuizGenerationError(
            f"Invalid quiz mode '{quiz_mode}'. Choose from: {', '.join(QUIZ_MODES)}."
        )
    if not (MIN_QUESTIONS <= num_questions <= MAX_QUESTIONS):
        raise QuizGenerationError(
            f"Number of questions must be between {MIN_QUESTIONS} and {MAX_QUESTIONS}."
        )

    if quiz_mode == "MCQs":
        return {"mcq": num_questions, "true_false": 0, "short_answer": 0}
    if quiz_mode == "True or False":
        return {"mcq": 0, "true_false": num_questions, "short_answer": 0}
    if quiz_mode == "Short Answers":
        return {"mcq": 0, "true_false": 0, "short_answer": num_questions}

    # Mixed Mode
    if mixed_strategy == "Custom":
        counts = [int(custom_mcq), int(custom_tf), int(custom_short)]
        if any(c < 0 for c in counts):
            raise QuizGenerationError("Custom question counts cannot be negative.")
        total_custom = sum(counts)
        if total_custom != num_questions:
            raise QuizGenerationError(
                f"Custom Mixed Mode counts ({custom_mcq} MCQs + {custom_tf} True/False + "
                f"{custom_short} Short Answers = {total_custom}) must equal the total "
                f"number of questions ({num_questions})."
            )
        if sum(1 for c in counts if c > 0) < 2 and num_questions >= 2:
            raise QuizGenerationError(
                "Mixed Mode requires at least two different question types when generating 2 or more questions."
            )
        return {
            "mcq": counts[0],
            "true_false": counts[1],
            "short_answer": counts[2],
        }

    # Auto distribution across all 3 types cleanly
    if num_questions == 1:
        return {"mcq": 1, "true_false": 0, "short_answer": 0}
    if num_questions == 2:
        return {"mcq": 1, "true_false": 1, "short_answer": 0}

    base, remainder = divmod(num_questions, 3)
    mcq_count = base + (1 if remainder >= 1 else 0)
    tf_count = base + (1 if remainder >= 2 else 0)
    short_count = base
    return {
        "mcq": mcq_count,
        "true_false": tf_count,
        "short_answer": short_count,
    }


def build_quiz_prompts(
    study_text: str,
    num_questions: int,
    difficulty: str,
    quiz_mode: str = "MCQs",
    distribution: dict[QuestionType, int] | None = None,
) -> tuple[str, str]:
    """Construct engineered system instruction and user prompt for multi-mode quiz generation."""
    if difficulty not in DIFFICULTY_LEVELS:
        raise QuizGenerationError(
            f"Invalid difficulty '{difficulty}'. Choose one of {', '.join(DIFFICULTY_LEVELS)}."
        )
    if not (MIN_QUESTIONS <= num_questions <= MAX_QUESTIONS):
        raise QuizGenerationError(
            f"Number of questions must be between {MIN_QUESTIONS} and {MAX_QUESTIONS}."
        )
    if not study_text or not study_text.strip():
        raise QuizGenerationError("Study material cannot be empty.")

    effective_dist = distribution or resolve_question_distribution(quiz_mode, num_questions)
    difficulty_guideline = DIFFICULTY_DESCRIPTIONS[difficulty]

    dist_lines = []
    if effective_dist["mcq"] > 0:
        dist_lines.append(f"- {effective_dist['mcq']} 'mcq' (Multiple Choice) question(s)")
    if effective_dist["true_false"] > 0:
        dist_lines.append(f"- {effective_dist['true_false']} 'true_false' (True or False) statement(s)")
    if effective_dist["short_answer"] > 0:
        dist_lines.append(f"- {effective_dist['short_answer']} 'short_answer' (Short Answer) question(s)")
    dist_block = "\n".join(dist_lines)

    system_instruction = (
        "You are an expert university examiner and instructional designer. "
        "Create accurate, context-grounded assessment questions strictly from the provided "
        "study material.\n\n"
        "STRICT RULES:\n"
        "1. Context Grounding: Every question, option, answer, rubric criterion, and explanation "
        "MUST be derived strictly from the supplied study material. Never hallucinate outside facts.\n"
        "2. Difficulty Calibration: Strictly adhere to the requested difficulty rubric.\n"
        "3. Format Rules by question_type:\n"
        "   - 'mcq': Provide exactly 4 distinct plausible options without 'A)' prefixes; "
        "correct_answer must exactly match one option; evaluation_criteria must be []; max_marks = 1.0.\n"
        "   - 'true_false': Write a clear, unambiguous declarative statement (avoid trick double negatives); "
        "options must be ['True', 'False']; correct_answer must be 'True' or 'False'; "
        "evaluation_criteria must be []; max_marks = 1.0.\n"
        "   - 'short_answer': Ask a focused open-ended question answerable in 1-3 sentences; "
        "options must be []; correct_answer must be a concise model reference answer; "
        "evaluation_criteria must contain 2-4 specific, gradable rubric checkpoints; max_marks = 2.0.\n"
        "4. Output Format: Return ONLY valid JSON matching the required schema."
    )

    user_prompt = (
        f"Generate a '{quiz_mode}' quiz with exactly {num_questions} total questions at "
        f"'{difficulty}' difficulty based exclusively on the study material below.\n\n"
        f"Exact Question Distribution:\n{dist_block}\n\n"
        f"Difficulty Rubric ({difficulty}):\n- {difficulty_guideline}\n\n"
        f"Return JSON with fields: quiz_title, quiz_mode ('{quiz_mode}'), difficulty ('{difficulty}'), "
        f"and questions (list of {num_questions} objects with id, question_type, topic, question, "
        f"options, correct_answer, evaluation_criteria, max_marks, explanation).\n\n"
        f"--- STUDY MATERIAL START ---\n"
        f"{study_text.strip()}\n"
        f"--- STUDY MATERIAL END ---"
    )

    return system_instruction, user_prompt


def parse_quiz_response(
    raw_json_text: str | None = None,
    parsed_payload: GeneratedQuiz | dict | None = None,
) -> GeneratedQuiz:
    """Validate and parse Gemini's structured JSON output into GeneratedQuiz."""
    if isinstance(parsed_payload, GeneratedQuiz):
        return parsed_payload
    if isinstance(parsed_payload, dict):
        return GeneratedQuiz.model_validate(parsed_payload)

    if not raw_json_text or not raw_json_text.strip():
        raise QuizGenerationError("The LLM returned an empty response. Please try again.")

    cleaned_json = raw_json_text.strip()
    cleaned_json = re.sub(r"^```(?:json)?\s*", "", cleaned_json, flags=re.IGNORECASE)
    cleaned_json = re.sub(r"\s*```$", "", cleaned_json).strip()

    try:
        data = json.loads(cleaned_json)
        return GeneratedQuiz.model_validate(data)
    except Exception as exc:
        raise QuizGenerationError(
            "The LLM response could not be parsed into the expected structured JSON quiz format."
        ) from exc


def _is_transient_api_error(status_code: int | None, message: str) -> bool:
    """Return True if an API error is transient or worth trying a fallback Flash-Lite model."""
    if status_code in (404, 429, 500, 502, 503, 504):
        return True
    lowered = message.lower()
    return any(
        token in lowered
        for token in (
            "unavailable",
            "high demand",
            "overloaded",
            "resource_exhausted",
            "try again later",
            "not found",
        )
    )


def _call_gemini_structured(
    api_key: str,
    model_name: str,
    system_instruction: str,
    user_prompt: str,
    schema: type[BaseModel],
    temperature: float = 0.3,
):
    """Invoke Gemini Flash-Lite with retries and Flash-Lite model fallback on 503/429 spikes."""
    if not api_key or not api_key.strip():
        raise QuizGenerationError(
            "Gemini API key is missing. Add GEMINI_API_KEY to your .env file or enter it in Settings."
        )

    client = genai.Client(api_key=api_key.strip())
    candidate_models = [model_name] + [m for m in AVAILABLE_MODELS if m != model_name]
    last_error_msg = ""

    for candidate_model in candidate_models:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=candidate_model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                        response_mime_type="application/json",
                        response_schema=schema,
                    ),
                )
            except APIError as exc:
                status_code = getattr(exc, "code", None)
                message = str(exc)
                last_error_msg = message

                if status_code in (401, 403) or "API_KEY_INVALID" in message or "API key" in message:
                    raise QuizGenerationError(
                        "Invalid or unauthorized Gemini API key. Please check your GEMINI_API_KEY."
                    ) from exc

                if _is_transient_api_error(status_code, message):
                    if attempt == 0 and status_code != 404:
                        time.sleep(1.2)
                        continue
                    # Move on to next fallback Flash-Lite model
                    break

                raise QuizGenerationError(f"Gemini API error: {message}") from exc
            except Exception as exc:
                last_error_msg = str(exc)
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                break

    raise QuizGenerationError(
        f"Gemini Flash-Lite models are temporarily unavailable due to high demand ({last_error_msg}). "
        "Please try again in a moment."
    )


def generate_quiz(
    study_text: str,
    num_questions: int,
    difficulty: str,
    api_key: str,
    model_name: str = DEFAULT_MODEL,
    quiz_mode: str = "MCQs",
    mixed_strategy: str = "Auto",
    custom_mcq: int = 0,
    custom_tf: int = 0,
    custom_short: int = 0,
) -> GeneratedQuiz:
    """Call Google Gemini Flash-Lite API to generate a structured multi-mode quiz."""
    distribution = resolve_question_distribution(
        quiz_mode=quiz_mode,
        num_questions=num_questions,
        mixed_strategy=mixed_strategy,
        custom_mcq=custom_mcq,
        custom_tf=custom_tf,
        custom_short=custom_short,
    )

    system_instruction, user_prompt = build_quiz_prompts(
        study_text=study_text,
        num_questions=num_questions,
        difficulty=difficulty,
        quiz_mode=quiz_mode,
        distribution=distribution,
    )

    response = _call_gemini_structured(
        api_key=api_key,
        model_name=model_name,
        system_instruction=system_instruction,
        user_prompt=user_prompt,
        schema=GeneratedQuiz,
        temperature=0.3,
    )

    quiz = parse_quiz_response(
        raw_json_text=getattr(response, "text", None),
        parsed_payload=getattr(response, "parsed", None),
    )
    quiz.quiz_mode = quiz_mode

    if len(quiz.questions) > num_questions:
        quiz.questions = quiz.questions[:num_questions]
        quiz.reindex_questions()

    return quiz


def evaluate_short_answers_with_ai(
    items: list[dict[str, object]],
    api_key: str,
    model_name: str = DEFAULT_MODEL,
) -> dict[int, ShortAnswerGrade]:
    """Semantically evaluate short-answer responses against predefined criteria using Gemini.

    Args:
        items: List of dicts containing question_id, question, correct_answer,
            evaluation_criteria, max_marks, and user_answer.
        api_key: Google Gemini API key.
        model_name: Pretrained Gemini Flash-Lite model ID.

    Returns:
        Mapping of question_id -> normalized ShortAnswerGrade.
    """
    if not items:
        return {}

    system_instruction = (
        "You are a fair, rigorous academic grader evaluating short-answer student responses "
        "against predefined evaluation criteria and reference answers.\n\n"
        "GRADING RULES:\n"
        "1. Semantic Evaluation: Reward accurate conceptual understanding even if the wording "
        "differs from the reference answer.\n"
        "2. Partial Credit: Award partial marks (in 0.5 increments, e.g., 0.0, 0.5, 1.0, 1.5, 2.0) "
        "proportional to how many evaluation_criteria points are accurately covered.\n"
        "3. Status Mapping: Use 'Correct' if full marks are earned, 'Partial' if 0 < marks < max_marks, "
        "and 'Incorrect' if 0 marks are earned.\n"
        "4. Feedback: Provide concise, constructive feedback naming what was right and what was missing."
    )

    serialized_items = json.dumps(items, indent=2, ensure_ascii=False)
    user_prompt = (
        "Evaluate each student short-answer response below against its evaluation_criteria and "
        "reference correct_answer. Return JSON matching ShortAnswerEvaluationBatch.\n\n"
        f"Submissions:\n{serialized_items}"
    )

    response = _call_gemini_structured(
        api_key=api_key,
        model_name=model_name,
        system_instruction=system_instruction,
        user_prompt=user_prompt,
        schema=ShortAnswerEvaluationBatch,
        temperature=0.1,
    )

    parsed_batch = getattr(response, "parsed", None)
    if isinstance(parsed_batch, dict):
        parsed_batch = ShortAnswerEvaluationBatch.model_validate(parsed_batch)
    elif not isinstance(parsed_batch, ShortAnswerEvaluationBatch):
        raw_text = getattr(response, "text", "") or ""
        cleaned_json = re.sub(r"^```(?:json)?\s*", "", raw_text.strip(), flags=re.IGNORECASE)
        cleaned_json = re.sub(r"\s*```$", "", cleaned_json).strip()
        try:
            parsed_batch = ShortAnswerEvaluationBatch.model_validate_json(cleaned_json)
        except Exception as exc:
            raise QuizGenerationError(
                "AI semantic evaluation returned an invalid JSON format."
            ) from exc

    max_marks_by_id = {int(item["question_id"]): float(item["max_marks"]) for item in items}
    graded: dict[int, ShortAnswerGrade] = {}

    for entry in parsed_batch.results:
        qid = int(entry.question_id)
        max_m = max_marks_by_id.get(qid, 2.0)
        # Clamp to [0, max_m] and round to nearest 0.5
        clamped = max(0.0, min(max_m, round(float(entry.marks_awarded) * 2.0) / 2.0))
        if clamped >= max_m:
            status: Literal["Correct", "Partial", "Incorrect"] = "Correct"
        elif clamped > 0.0:
            status = "Partial"
        else:
            status = "Incorrect"

        graded[qid] = ShortAnswerGrade(
            question_id=qid,
            marks_awarded=clamped,
            status=status,
            feedback=entry.feedback.strip() or "Evaluated against predefined criteria.",
            matched_criteria=[c.strip() for c in entry.matched_criteria if c and c.strip()],
            missed_criteria=[c.strip() for c in entry.missed_criteria if c and c.strip()],
        )

    return graded
