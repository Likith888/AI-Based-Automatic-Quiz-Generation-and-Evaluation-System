"""Unit tests for prompt engineering, 4 quiz modes, JSON validation, and Gemini client integration."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.llm_quiz_generator import (
    GeneratedQuiz,
    QuizGenerationError,
    ShortAnswerEvaluationBatch,
    ShortAnswerGrade,
    build_quiz_prompts,
    evaluate_short_answers_with_ai,
    generate_quiz,
    parse_quiz_response,
    resolve_question_distribution,
)


def test_resolve_question_distribution_auto_and_custom() -> None:
    auto_dist = resolve_question_distribution("Mixed Mode", 7, mixed_strategy="Auto")
    assert sum(auto_dist.values()) == 7
    assert auto_dist == {"mcq": 3, "true_false": 2, "short_answer": 2}

    custom_dist = resolve_question_distribution(
        "Mixed Mode",
        6,
        mixed_strategy="Custom",
        custom_mcq=3,
        custom_tf=2,
        custom_short=1,
    )
    assert custom_dist == {"mcq": 3, "true_false": 2, "short_answer": 1}

    with pytest.raises(QuizGenerationError, match="must equal"):
        resolve_question_distribution(
            "Mixed Mode",
            5,
            mixed_strategy="Custom",
            custom_mcq=2,
            custom_tf=2,
            custom_short=2,
        )


def test_build_quiz_prompts_validates_inputs_and_modes() -> None:
    system_prompt, user_prompt = build_quiz_prompts(
        study_text="Self-attention connects all positions in a sequence.",
        num_questions=5,
        difficulty="Hard",
        quiz_mode="Mixed Mode",
    )
    assert "question_type" in system_prompt
    assert "Hard" in user_prompt
    assert "'Mixed Mode' quiz with exactly 5 total questions" in user_prompt

    with pytest.raises(QuizGenerationError, match="Invalid difficulty"):
        build_quiz_prompts("Valid study text here.", 5, "Impossible")

    with pytest.raises(QuizGenerationError, match="Number of questions"):
        build_quiz_prompts("Valid study text here.", 0, "Easy")


def test_parse_quiz_response_supports_mcq_tf_and_short_answer() -> None:
    payload = {
        "quiz_title": "Mixed AI & OS Quiz",
        "quiz_mode": "Mixed Mode",
        "difficulty": "Medium",
        "questions": [
            {
                "id": 99,
                "question_type": "mcq",
                "topic": "Attention",
                "question": "Which mechanism lets Transformers attend to all tokens simultaneously?",
                "options": [
                    "A) Self-attention",
                    "B) Backpropagation",
                    "C) Pooling",
                    "D) Tokenization",
                ],
                "correct_answer": "A",
                "explanation": "Self-attention weighs all token pairs in parallel.",
            },
            {
                "id": 100,
                "question_type": "true_false",
                "topic": "Deadlocks",
                "question": "Breaking any one of Coffman's four conditions prevents a deadlock.",
                "options": ["Yes", "No"],
                "correct_answer": "true",
                "explanation": "All four Coffman conditions must hold simultaneously for a deadlock.",
            },
            {
                "id": 101,
                "question_type": "short_answer",
                "topic": "Evaluation Metrics",
                "question": "Explain why F1-score is useful for imbalanced datasets.",
                "options": [],
                "correct_answer": "F1-score is the harmonic mean of precision and recall, balancing both false positives and false negatives.",
                "evaluation_criteria": [
                    "Mentions harmonic mean of precision and recall",
                    "Explains balancing false positives and false negatives",
                ],
                "explanation": "F1-score prevents high accuracy on majority classes from hiding poor minority recall.",
            },
        ],
    }
    raw_fenced = f"```json\n{json.dumps(payload)}\n```"
    quiz = parse_quiz_response(raw_json_text=raw_fenced)
    assert isinstance(quiz, GeneratedQuiz)
    assert [q.id for q in quiz.questions] == [1, 2, 3]
    assert quiz.questions[0].correct_answer == "Self-attention"
    assert quiz.questions[1].options == ["True", "False"]
    assert quiz.questions[1].correct_answer == "True"
    assert quiz.questions[2].max_marks == 2.0
    assert len(quiz.questions[2].evaluation_criteria) == 2


def test_parse_quiz_response_rejects_invalid_json() -> None:
    with pytest.raises(QuizGenerationError, match="structured JSON"):
        parse_quiz_response(raw_json_text="{invalid json")


def test_generate_quiz_requires_api_key() -> None:
    with pytest.raises(QuizGenerationError, match="API key is missing"):
        generate_quiz(
            study_text="Valid study material text.",
            num_questions=3,
            difficulty="Easy",
            api_key="",
        )


def test_generate_quiz_with_mocked_gemini_client() -> None:
    mock_quiz = GeneratedQuiz(
        quiz_title="OS Scheduling",
        quiz_mode="True or False",
        difficulty="Easy",
        questions=[
            {
                "id": 1,
                "question_type": "true_false",
                "topic": "Scheduling",
                "question": "Round Robin scheduling assigns a fixed time quantum to each process.",
                "options": ["True", "False"],
                "correct_answer": "True",
                "explanation": "Round Robin cycles through ready processes with a fixed time quantum.",
            }
        ],
    )

    mock_response = SimpleNamespace(parsed=mock_quiz, text=mock_quiz.model_dump_json())
    mock_client_instance = MagicMock()
    mock_client_instance.models.generate_content.return_value = mock_response

    with patch("src.llm_quiz_generator.genai.Client", return_value=mock_client_instance):
        result = generate_quiz(
            study_text="Round Robin assigns a fixed time quantum to each process.",
            num_questions=1,
            difficulty="Easy",
            api_key="test-fake-key",
            model_name="gemini-3.5-flash-lite",
            quiz_mode="True or False",
        )

    assert result.quiz_title == "OS Scheduling"
    assert result.questions[0].question_type == "true_false"
    assert result.questions[0].correct_answer == "True"


def test_evaluate_short_answers_with_ai_clamps_partial_marks() -> None:
    mock_batch = ShortAnswerEvaluationBatch(
        results=[
            ShortAnswerGrade(
                question_id=1,
                marks_awarded=1.4,  # Rounded to nearest 0.5 -> 1.5
                status="Partial",
                feedback="Covered harmonic mean; missed imbalanced dataset explanation.",
                matched_criteria=["Harmonic mean of precision and recall"],
                missed_criteria=["Imbalanced dataset justification"],
            )
        ]
    )
    mock_response = SimpleNamespace(parsed=mock_batch, text=mock_batch.model_dump_json())
    mock_client_instance = MagicMock()
    mock_client_instance.models.generate_content.return_value = mock_response

    items = [
        {
            "question_id": 1,
            "question": "Why use F1-score?",
            "correct_answer": "Harmonic mean of precision and recall for imbalanced data.",
            "evaluation_criteria": ["Harmonic mean", "Imbalanced data"],
            "max_marks": 2.0,
            "user_answer": "It is the harmonic mean of precision and recall.",
        }
    ]

    with patch("src.llm_quiz_generator.genai.Client", return_value=mock_client_instance):
        graded = evaluate_short_answers_with_ai(items, api_key="fake-key")

    assert graded[1].marks_awarded == 1.5
    assert graded[1].status == "Partial"
