"""Unit tests for hybrid quiz evaluation, partial marks, retake preparation, and CSV export."""

from __future__ import annotations

import csv
import io

from src.llm_quiz_generator import GeneratedQuiz, QuizGenerationError, ShortAnswerGrade
from src.quiz_evaluator import evaluate_quiz, export_results_to_csv, prepare_retake_quiz


def _sample_mixed_quiz() -> GeneratedQuiz:
    return GeneratedQuiz(
        quiz_title="ML & OS Mixed Review",
        quiz_mode="Mixed Mode",
        difficulty="Medium",
        questions=[
            {
                "id": 1,
                "question_type": "mcq",
                "topic": "ML Metrics",
                "question": "Which metric is the harmonic mean of precision and recall?",
                "options": ["Accuracy", "F1-score", "MSE", "ROC-AUC"],
                "correct_answer": "F1-score",
                "explanation": "F1-score balances precision and recall via their harmonic mean.",
            },
            {
                "id": 2,
                "question_type": "true_false",
                "topic": "Deadlocks",
                "question": "All four Coffman conditions must hold simultaneously for a deadlock.",
                "options": ["True", "False"],
                "correct_answer": "True",
                "explanation": "Deadlocks require Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait.",
            },
            {
                "id": 3,
                "question_type": "short_answer",
                "topic": "Overfitting",
                "question": "What is overfitting and name one technique to prevent it?",
                "options": [],
                "correct_answer": "Overfitting occurs when a model memorizes training noise; L2 regularization or dropout helps prevent it.",
                "evaluation_criteria": [
                    "Defines overfitting as memorizing training noise / poor test generalization",
                    "Names a valid regularization technique such as L1/L2, dropout, or early stopping",
                ],
                "explanation": "Regularization constrains model complexity to improve generalization.",
            },
            {
                "id": 4,
                "question_type": "mcq",
                "topic": "OS Scheduling",
                "question": "Which scheduling algorithm suffers from the convoy effect?",
                "options": ["FCFS", "Round Robin", "SRTF", "Multilevel Queue"],
                "correct_answer": "FCFS",
                "explanation": "In FCFS, one long CPU burst delays shorter waiting processes.",
            },
        ],
    )


def test_evaluate_mixed_quiz_with_partial_marks_and_unanswered() -> None:
    quiz = _sample_mixed_quiz()
    user_answers = {
        1: "  f1-score ",  # MCQ Correct -> 1.0/1.0
        2: "False",        # True/False Incorrect -> 0.0/1.0
        3: "Overfitting happens when a model memorizes training noise.",  # Short Answer Partial -> 1.0/2.0
        4: None,           # MCQ Unanswered -> 0.0/1.0
    }

    def fake_ai_grader(items, api_key, model_name):
        assert len(items) == 1
        assert items[0]["question_id"] == 3
        return {
            3: ShortAnswerGrade(
                question_id=3,
                marks_awarded=1.0,
                status="Partial",
                feedback="Good definition of overfitting; missing a prevention technique.",
                matched_criteria=["Defines overfitting"],
                missed_criteria=["Names a regularization technique"],
            )
        }

    report = evaluate_quiz(
        quiz=quiz,
        user_answers=user_answers,
        time_taken_seconds=95,
        ai_grader=fake_ai_grader,
    )

    assert report.total_questions == 4
    assert report.correct_count == 1
    assert report.partial_count == 1
    assert report.incorrect_count == 1
    assert report.unanswered_count == 1
    assert report.score == 2.0
    assert report.max_score == 5.0
    assert report.percentage == 40.0
    assert report.time_taken_seconds == 95
    assert report.grade_label == "Needs Review"
    assert report.type_breakdown["Short Answer"]["partial"] == 1


def test_prepare_retake_quiz_preserves_types_and_criteria() -> None:
    quiz = _sample_mixed_quiz()
    retake = prepare_retake_quiz(quiz, shuffle_questions=True, shuffle_options=True)
    assert len(retake.questions) == len(quiz.questions)
    assert [q.id for q in retake.questions] == [1, 2, 3, 4]
    for q in retake.questions:
        if q.question_type == "mcq":
            assert q.correct_answer in q.options
        elif q.question_type == "true_false":
            assert q.options == ["True", "False"]
        else:
            assert len(q.evaluation_criteria) >= 1


def test_export_results_to_csv_includes_partial_marks_and_feedback() -> None:
    quiz = _sample_mixed_quiz()

    def fake_ai_grader(items, api_key, model_name):
        return {
            3: ShortAnswerGrade(
                question_id=3,
                marks_awarded=1.5,
                status="Partial",
                feedback="Strong explanation, slight omission on dropout.",
            )
        }

    report = evaluate_quiz(
        quiz,
        {1: "F1-score", 2: "True", 3: "Overfitting memorizes noise; use L2.", 4: None},
        time_taken_seconds=120,
        ai_grader=fake_ai_grader,
    )
    csv_bytes = export_results_to_csv(report)
    decoded = csv_bytes.decode("utf-8-sig")

    rows = list(csv.reader(io.StringIO(decoded)))
    flat_text = "\n".join(",".join(r) for r in rows)
    assert "ML & OS Mixed Review" in flat_text
    assert "3.5/5" in flat_text
    assert "70.00%" in flat_text
    assert "02:00" in flat_text
    assert "Strong explanation, slight omission on dropout." in flat_text
    assert "Unanswered" in flat_text


def test_evaluate_quiz_falls_back_cleanly_on_ai_error() -> None:
    quiz = _sample_mixed_quiz()

    def failing_ai_grader(items, api_key, model_name):
        raise QuizGenerationError("503 UNAVAILABLE")

    report = evaluate_quiz(
        quiz,
        {
            1: "F1-score",
            2: "True",
            3: "Overfitting memorizes training noise and causes poor test generalization; use dropout.",
            4: "FCFS",
        },
        ai_grader=failing_ai_grader,
    )

    assert report.fallback_used is True
    assert "503 UNAVAILABLE" in report.evaluation_notice
    short_result = report.question_results[2]
    assert short_result.marks_awarded > 0.0
    assert "fallback" in short_result.ai_feedback.lower()
