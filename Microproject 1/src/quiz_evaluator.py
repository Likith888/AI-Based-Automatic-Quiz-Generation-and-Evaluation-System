"""Hybrid quiz evaluation engine: Python matching for MCQ/True-False + AI semantic grading for Short Answers."""

from __future__ import annotations

import csv
import io
import random
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal

from src.config import DEFAULT_MODEL, QUESTION_TYPE_LABELS
from src.llm_quiz_generator import (
    GeneratedQuiz,
    QuestionType,
    QuizGenerationError,
    QuizQuestion,
    ShortAnswerGrade,
    evaluate_short_answers_with_ai,
)

EvaluationStatus = Literal["Correct", "Partial", "Incorrect", "Unanswered"]
AIGraderFn = Callable[[list[dict[str, object]], str, str], dict[int, ShortAnswerGrade]]


@dataclass(frozen=True)
class QuestionEvaluation:
    """Evaluation outcome for a single question across any quiz mode."""

    question_id: int
    question_type: QuestionType
    topic: str
    question: str
    options: list[str]
    user_answer: str | None
    correct_answer: str
    evaluation_criteria: list[str]
    marks_awarded: float
    max_marks: float
    status: EvaluationStatus
    is_correct: bool
    explanation: str
    ai_feedback: str = ""
    matched_criteria: list[str] = field(default_factory=list)
    missed_criteria: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class QuizEvaluationReport:
    """Aggregated performance report for a submitted quiz attempt."""

    quiz_title: str
    quiz_mode: str
    difficulty: str
    evaluated_at: str
    time_taken_seconds: int
    total_questions: int
    correct_count: int
    partial_count: int
    incorrect_count: int
    unanswered_count: int
    score: float
    max_score: float
    percentage: float
    accuracy_attempted: float
    grade_label: str
    question_results: list[QuestionEvaluation]
    topic_breakdown: dict[str, dict[str, int | float]]
    type_breakdown: dict[str, dict[str, int | float]]
    fallback_used: bool = False
    evaluation_notice: str = ""


def normalize_answer(answer: str | None) -> str:
    """Normalize an answer string for reliable Python-based comparison."""
    if answer is None:
        return ""
    return " ".join(answer.strip().split()).casefold()


def compute_grade_label(percentage: float) -> str:
    """Map percentage score to a qualitative performance grade."""
    if percentage >= 85.0:
        return "Excellent"
    if percentage >= 70.0:
        return "Good"
    if percentage >= 50.0:
        return "Fair"
    return "Needs Review"


def format_duration(seconds: int) -> str:
    """Format elapsed/remaining seconds as MM:SS."""
    clamped = max(0, int(seconds))
    mins, secs = divmod(clamped, 60)
    return f"{mins:02d}:{secs:02d}"


def _format_marks(value: float) -> str:
    """Format float marks cleanly (e.g., 2 -> '2', 1.5 -> '1.5')."""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.1f}"


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was",
    "were", "which", "with", "when", "where", "who", "will", "this", "these",
}


def _extract_key_terms(text: str) -> set[str]:
    """Extract normalized non-stopword tokens for local fallback matching."""
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    return {tok for tok in tokens if len(tok) > 2 and tok not in _STOPWORDS}


def _fallback_grade_short_answers(
    items: list[dict[str, object]],
) -> dict[int, ShortAnswerGrade]:
    """Deterministic local criteria-overlap grader used if Gemini API is unavailable."""
    graded: dict[int, ShortAnswerGrade] = {}
    for item in items:
        qid = int(item["question_id"])
        max_m = float(item["max_marks"])
        user_text = str(item["user_answer"])
        ref_text = str(item["correct_answer"])
        criteria = [str(c) for c in (item.get("evaluation_criteria") or [])]

        user_terms = _extract_key_terms(user_text)
        matched: list[str] = []
        missed: list[str] = []

        if criteria:
            for criterion in criteria:
                crit_terms = _extract_key_terms(criterion)
                if not crit_terms:
                    continue
                overlap = len(user_terms & crit_terms) / len(crit_terms)
                if overlap >= 0.35:
                    matched.append(criterion)
                else:
                    missed.append(criterion)
            ratio = len(matched) / len(criteria)
        else:
            ref_terms = _extract_key_terms(ref_text)
            ratio = (len(user_terms & ref_terms) / len(ref_terms)) if ref_terms else 0.0

        # Also boost if strong overlap with reference answer directly
        ref_terms = _extract_key_terms(ref_text)
        if ref_terms:
            ref_overlap = len(user_terms & ref_terms) / len(ref_terms)
            ratio = max(ratio, ref_overlap)

        raw_marks = ratio * max_m
        marks_awarded = max(0.0, min(max_m, round(raw_marks * 2.0) / 2.0))
        if marks_awarded >= max_m:
            status: Literal["Correct", "Partial", "Incorrect"] = "Correct"
        elif marks_awarded > 0.0:
            status = "Partial"
        else:
            status = "Incorrect"

        graded[qid] = ShortAnswerGrade(
            question_id=qid,
            marks_awarded=marks_awarded,
            status=status,
            feedback=(
                "Evaluated using local criteria-overlap fallback while Gemini API was temporarily unavailable. "
                f"Matched {len(matched)} of {len(criteria) or 1} key rubric point(s)."
            ),
            matched_criteria=matched,
            missed_criteria=missed,
        )
    return graded


def evaluate_quiz(
    quiz: GeneratedQuiz,
    user_answers: dict[int, str | None],
    api_key: str = "",
    model_name: str = DEFAULT_MODEL,
    time_taken_seconds: int = 0,
    ai_grader: AIGraderFn | None = None,
    allow_local_fallback: bool = True,
) -> QuizEvaluationReport:
    """Evaluate all quiz responses using Python matching + AI semantic short-answer grading.

    Args:
        quiz: GeneratedQuiz instance.
        user_answers: Mapping of 1-based question ID -> user response (or None/empty).
        api_key: Gemini API key required if there are attempted short-answer questions.
        model_name: Pretrained Gemini Flash-Lite model ID.
        time_taken_seconds: Total time taken by the user in seconds.
        ai_grader: Optional custom semantic grading callable (used for testing).

    Returns:
        QuizEvaluationReport with scores, partial marks, breakdowns, and feedback.
    """
    if not quiz.questions:
        raise ValueError("Cannot evaluate an empty quiz.")

    # Collect attempted short-answer questions for a single batched semantic evaluation call
    short_answer_payload: list[dict[str, object]] = []
    for question in quiz.questions:
        if question.question_type == "short_answer":
            raw_ans = user_answers.get(question.id)
            clean_ans = raw_ans.strip() if isinstance(raw_ans, str) else ""
            if clean_ans:
                short_answer_payload.append(
                    {
                        "question_id": question.id,
                        "question": question.question,
                        "correct_answer": question.correct_answer,
                        "evaluation_criteria": question.evaluation_criteria,
                        "max_marks": question.max_marks,
                        "user_answer": clean_ans,
                    }
                )

    ai_grades: dict[int, ShortAnswerGrade] = {}
    fallback_used = False
    evaluation_notice = ""
    if short_answer_payload:
        grader_fn = ai_grader or evaluate_short_answers_with_ai
        try:
            ai_grades = grader_fn(short_answer_payload, api_key, model_name)
        except QuizGenerationError as exc:
            if not allow_local_fallback:
                raise
            ai_grades = _fallback_grade_short_answers(short_answer_payload)
            fallback_used = True
            evaluation_notice = (
                f"Gemini semantic grading was temporarily unavailable ({exc}). "
                "Short answers were evaluated using local criteria-overlap fallback."
            )

    question_results: list[QuestionEvaluation] = []
    topic_breakdown: dict[str, dict[str, int | float]] = {}
    type_breakdown: dict[str, dict[str, int | float]] = {}

    correct_count = 0
    partial_count = 0
    incorrect_count = 0
    unanswered_count = 0
    total_score = 0.0
    max_score = 0.0

    for question in quiz.questions:
        raw_selected = user_answers.get(question.id)
        selected_clean = (
            raw_selected.strip()
            if isinstance(raw_selected, str) and raw_selected.strip()
            else None
        )

        max_m = float(question.max_marks)
        max_score += max_m

        topic_stats = topic_breakdown.setdefault(
            question.topic,
            {
                "correct": 0,
                "partial": 0,
                "incorrect": 0,
                "unanswered": 0,
                "total": 0,
                "marks": 0.0,
                "max_marks": 0.0,
            },
        )
        topic_stats["total"] += 1
        topic_stats["max_marks"] = float(topic_stats["max_marks"]) + max_m

        type_label = QUESTION_TYPE_LABELS.get(question.question_type, question.question_type)
        type_stats = type_breakdown.setdefault(
            type_label,
            {
                "correct": 0,
                "partial": 0,
                "incorrect": 0,
                "unanswered": 0,
                "total": 0,
                "marks": 0.0,
                "max_marks": 0.0,
            },
        )
        type_stats["total"] += 1
        type_stats["max_marks"] = float(type_stats["max_marks"]) + max_m

        ai_feedback = ""
        matched_criteria: list[str] = []
        missed_criteria: list[str] = []

        if selected_clean is None:
            status: EvaluationStatus = "Unanswered"
            marks_awarded = 0.0
            is_correct = False
            unanswered_count += 1
            topic_stats["unanswered"] += 1
            type_stats["unanswered"] += 1
            if question.question_type == "short_answer":
                ai_feedback = "No response submitted."

        elif question.question_type in ("mcq", "true_false"):
            if normalize_answer(selected_clean) == normalize_answer(question.correct_answer):
                status = "Correct"
                marks_awarded = max_m
                is_correct = True
                correct_count += 1
                topic_stats["correct"] += 1
                type_stats["correct"] += 1
            else:
                status = "Incorrect"
                marks_awarded = 0.0
                is_correct = False
                incorrect_count += 1
                topic_stats["incorrect"] += 1
                type_stats["incorrect"] += 1

        else:
            # Short Answer graded semantically via Gemini Flash-Lite
            grade = ai_grades.get(question.id)
            if grade is None:
                # Defensive fallback if a question ID was omitted by the LLM batch
                is_exact = normalize_answer(selected_clean) == normalize_answer(
                    question.correct_answer
                )
                marks_awarded = max_m if is_exact else 0.0
                status = "Correct" if is_exact else "Incorrect"
                ai_feedback = (
                    "Exact match with reference answer."
                    if is_exact
                    else "Semantic grading was unavailable for this item; compared against reference answer."
                )
            else:
                marks_awarded = grade.marks_awarded
                status = grade.status
                ai_feedback = grade.feedback
                matched_criteria = list(grade.matched_criteria)
                missed_criteria = list(grade.missed_criteria)

            is_correct = status == "Correct"
            if status == "Correct":
                correct_count += 1
                topic_stats["correct"] += 1
                type_stats["correct"] += 1
            elif status == "Partial":
                partial_count += 1
                topic_stats["partial"] += 1
                type_stats["partial"] += 1
            else:
                incorrect_count += 1
                topic_stats["incorrect"] += 1
                type_stats["incorrect"] += 1

        total_score += marks_awarded
        topic_stats["marks"] = float(topic_stats["marks"]) + marks_awarded
        type_stats["marks"] = float(type_stats["marks"]) + marks_awarded

        question_results.append(
            QuestionEvaluation(
                question_id=question.id,
                question_type=question.question_type,
                topic=question.topic,
                question=question.question,
                options=list(question.options),
                user_answer=selected_clean,
                correct_answer=question.correct_answer,
                evaluation_criteria=list(question.evaluation_criteria),
                marks_awarded=marks_awarded,
                max_marks=max_m,
                status=status,
                is_correct=is_correct,
                explanation=question.explanation,
                ai_feedback=ai_feedback,
                matched_criteria=matched_criteria,
                missed_criteria=missed_criteria,
            )
        )

    total_questions = len(quiz.questions)
    attempted_marks = sum(
        item.max_marks for item in question_results if item.status != "Unanswered"
    )
    percentage = round((total_score / max_score) * 100.0, 2) if max_score > 0 else 0.0
    accuracy_attempted = (
        round((total_score / attempted_marks) * 100.0, 2) if attempted_marks > 0 else 0.0
    )

    return QuizEvaluationReport(
        quiz_title=quiz.quiz_title,
        quiz_mode=quiz.quiz_mode,
        difficulty=quiz.difficulty,
        evaluated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        time_taken_seconds=max(0, int(time_taken_seconds)),
        total_questions=total_questions,
        correct_count=correct_count,
        partial_count=partial_count,
        incorrect_count=incorrect_count,
        unanswered_count=unanswered_count,
        score=round(total_score, 2),
        max_score=round(max_score, 2),
        percentage=percentage,
        accuracy_attempted=accuracy_attempted,
        grade_label=compute_grade_label(percentage),
        question_results=question_results,
        topic_breakdown=topic_breakdown,
        type_breakdown=type_breakdown,
        fallback_used=fallback_used,
        evaluation_notice=evaluation_notice,
    )


def prepare_retake_quiz(
    quiz: GeneratedQuiz,
    shuffle_questions: bool = False,
    shuffle_options: bool = False,
) -> GeneratedQuiz:
    """Create a fresh copy of the quiz for retaking, optionally shuffling questions/MCQ options."""
    cloned_questions: list[QuizQuestion] = []
    for q in quiz.questions:
        opts = list(q.options)
        if shuffle_options and q.question_type == "mcq":
            random.shuffle(opts)
        cloned_questions.append(
            QuizQuestion(
                id=q.id,
                question_type=q.question_type,
                topic=q.topic,
                question=q.question,
                options=opts,
                correct_answer=q.correct_answer,
                evaluation_criteria=list(q.evaluation_criteria),
                max_marks=q.max_marks,
                explanation=q.explanation,
            )
        )

    if shuffle_questions:
        random.shuffle(cloned_questions)

    return GeneratedQuiz(
        quiz_title=quiz.quiz_title,
        quiz_mode=quiz.quiz_mode,
        difficulty=quiz.difficulty,
        questions=cloned_questions,
    )


def export_results_to_csv(report: QuizEvaluationReport) -> bytes:
    """Serialize the QuizEvaluationReport into UTF-8 BOM CSV bytes."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)

    writer.writerow(["Quiz Title", report.quiz_title])
    writer.writerow(["Quiz Mode", report.quiz_mode])
    writer.writerow(["Difficulty", report.difficulty])
    writer.writerow(["Evaluated At", report.evaluated_at])
    writer.writerow(["Time Taken", format_duration(report.time_taken_seconds)])
    writer.writerow(["Score", f"{_format_marks(report.score)}/{_format_marks(report.max_score)}"])
    writer.writerow(["Percentage", f"{report.percentage:.2f}%"])
    writer.writerow(["Attempted Accuracy", f"{report.accuracy_attempted:.2f}%"])
    writer.writerow(["Performance Grade", report.grade_label])
    writer.writerow(["Correct", report.correct_count])
    writer.writerow(["Partial Credit", report.partial_count])
    writer.writerow(["Incorrect", report.incorrect_count])
    writer.writerow(["Unanswered", report.unanswered_count])
    writer.writerow([])

    writer.writerow(
        [
            "Question No.",
            "Type",
            "Topic",
            "Question",
            "User Answer",
            "Correct / Reference Answer",
            "Marks Awarded",
            "Max Marks",
            "Status",
            "AI Feedback",
            "Explanation",
        ]
    )
    for item in report.question_results:
        writer.writerow(
            [
                item.question_id,
                QUESTION_TYPE_LABELS.get(item.question_type, item.question_type),
                item.topic,
                item.question,
                item.user_answer if item.user_answer is not None else "Unanswered",
                item.correct_answer,
                _format_marks(item.marks_awarded),
                _format_marks(item.max_marks),
                item.status,
                item.ai_feedback,
                item.explanation,
            ]
        )

    return buffer.getvalue().encode("utf-8-sig")


def save_results_csv_file(report: QuizEvaluationReport) -> str:
    """Write the evaluation CSV to a temporary file and return its path for Gradio DownloadButton."""
    safe_title = "_".join(report.quiz_title.lower().split())[:36] or "quiz_results"
    safe_title = "".join(ch for ch in safe_title if ch.isalnum() or ch == "_")
    out_dir = Path(tempfile.gettempdir()) / "ai_quiz_exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    file_path = out_dir / f"{safe_title}_results.csv"
    file_path.write_bytes(export_results_to_csv(report))
    return str(file_path)
