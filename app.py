"""Gradio web application for the AI-Based Automatic Quiz Generation and Evaluation System."""

from __future__ import annotations

import inspect
import os
from pathlib import Path

import gradio as gr

from src.config import (
    APP_SHORT_TITLE,
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    DEFAULT_QUESTIONS,
    DIFFICULTY_DESCRIPTIONS,
    DIFFICULTY_LEVELS,
    MAX_PDF_SIZE_MB,
    MAX_QUESTIONS,
    MIN_QUESTIONS,
    QUIZ_MODES,
    TIMER_OPTIONS,
    get_api_key,
    get_model_name,
    has_env_api_key,
)
from src.llm_quiz_generator import GeneratedQuiz, QuizGenerationError, generate_quiz
from src.pdf_processor import ExtractionResult, PDFProcessingError, process_study_material
from src.quiz_evaluator import (
    QuizEvaluationReport,
    evaluate_quiz,
    prepare_retake_quiz,
    save_results_csv_file,
)
from src.ui_components import (
    CUSTOM_CSS,
    THEME_TOGGLE_JS,
    build_breakdown_donut_chart,
    build_dashboard_summary_html,
    build_extraction_metrics_html,
    build_hero_html,
    build_mixed_preview_html,
    build_performance_bar_chart,
    build_question_header_html,
    build_quiz_hud_html,
    build_review_cards_html,
    build_section_header_html,
    build_short_answer_tip_html,
    build_status_banner_html,
    build_summary_dataframe,
)

SAMPLE_TEXT_PATH = Path(__file__).resolve().parent / "sample_data" / "sample_study_material.txt"


def _load_sample_text() -> str:
    """Return built-in sample study material text."""
    if SAMPLE_TEXT_PATH.exists():
        return SAMPLE_TEXT_PATH.read_text(encoding="utf-8")
    return ""


def _save_current_widget_answer(
    quiz: GeneratedQuiz | None,
    current_idx: int,
    answers: dict[int, str | None],
    radio_val: str | None,
    short_val: str | None,
) -> dict[int, str | None]:
    """Persist the currently displayed question's response into answers dict."""
    updated = dict(answers or {})
    if quiz is None or not (0 <= current_idx < len(quiz.questions)):
        return updated

    question = quiz.questions[current_idx]
    if question.question_type in ("mcq", "true_false"):
        updated[question.id] = radio_val if radio_val else None
    else:
        clean_short = short_val.strip() if isinstance(short_val, str) else ""
        updated[question.id] = clean_short if clean_short else None
    return updated


def _render_question_controls(
    quiz: GeneratedQuiz,
    idx: int,
    answers: dict[int, str | None],
):
    """Build Gradio updates for the active question card, inputs, and navigator buttons."""
    total = len(quiz.questions)
    idx = max(0, min(idx, total - 1))
    question = quiz.questions[idx]
    saved_val = (answers or {}).get(question.id)

    q_header_html = build_question_header_html(question, total)

    if question.question_type in ("mcq", "true_false"):
        radio_update = gr.update(
            choices=question.options,
            value=saved_val if saved_val in question.options else None,
            visible=True,
            label="Select your answer",
        )
        short_update = gr.update(value="", visible=False)
        criteria_note_update = gr.update(value="", visible=False)
    else:
        radio_update = gr.update(choices=[], value=None, visible=False)
        short_update = gr.update(
            value=saved_val or "",
            visible=True,
            label=f"Your Short Answer (Max {question.max_marks:g} marks — graded by AI against criteria)",
        )
        criteria_note_update = gr.update(
            value=build_short_answer_tip_html(question.max_marks),
            visible=True,
        )

    prev_update = gr.update(interactive=(idx > 0))
    next_update = gr.update(interactive=(idx < total - 1))

    nav_updates = []
    for i in range(MAX_QUESTIONS):
        if i < total:
            q_obj = quiz.questions[i]
            has_ans = isinstance(answers.get(q_obj.id), str) and bool(answers[q_obj.id].strip())
            if i == idx:
                variant = "primary"
                label = f"● Q{i + 1}"
            elif has_ans:
                variant = "secondary"
                label = f"✓ Q{i + 1}"
            else:
                variant = "secondary"
                label = f"Q{i + 1}"
            nav_updates.append(gr.update(value=label, variant=variant, visible=True))
        else:
            nav_updates.append(gr.update(visible=False))

    return (
        idx,
        q_header_html,
        radio_update,
        short_update,
        criteria_note_update,
        prev_update,
        next_update,
        *nav_updates,
    )


def build_demo() -> tuple[gr.Blocks, gr.themes.Base]:
    """Construct the complete Gradio Blocks UI and wire all interactive events."""
    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.sky,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
    ).set(
        body_background_fill="transparent",
        body_background_fill_dark="transparent",
        block_background_fill="rgba(255, 255, 255, 0.76)",
        block_background_fill_dark="rgba(15, 23, 42, 0.72)",
        block_border_color="rgba(15, 23, 42, 0.08)",
        block_border_color_dark="rgba(148, 163, 184, 0.16)",
        block_label_background_fill="rgba(238, 242, 255, 0.85)",
        block_label_background_fill_dark="rgba(49, 46, 129, 0.45)",
        block_label_text_color="#4338ca",
        block_label_text_color_dark="#c7d2fe",
        input_background_fill="rgba(255, 255, 255, 0.96)",
        input_background_fill_dark="rgba(15, 23, 42, 0.88)",
        input_border_color="rgba(148, 163, 184, 0.28)",
        input_border_color_dark="rgba(148, 163, 184, 0.2)",
        button_primary_background_fill="linear-gradient(135deg, #4f46e5 0%, #6366f1 55%, #0284c7 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #4f46e5 0%, #6366f1 55%, #0284c7 100%)",
        button_primary_text_color="#ffffff",
        button_secondary_background_fill="rgba(255, 255, 255, 0.92)",
        button_secondary_background_fill_dark="rgba(30, 41, 59, 0.85)",
        button_secondary_text_color="#0f172a",
        button_secondary_text_color_dark="#f1f5f9",
    )

    blocks_kwargs: dict[str, object] = {"title": APP_SHORT_TITLE}
    if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["theme"] = theme
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        # Session State
        extraction_state = gr.State(None)
        quiz_state = gr.State(None)
        answers_state = gr.State({})
        current_idx_state = gr.State(0)
        elapsed_sec_state = gr.State(0)
        time_limit_sec_state = gr.State(0)
        report_state = gr.State(None)
        dark_mode_state = gr.State(False)
        quiz_active_state = gr.State(False)
        active_stage_state = gr.State("setup")

        # Invisible 1-second timer for live quiz clock
        quiz_timer = gr.Timer(value=1.0, active=False)

        # Top Bar: Studio Header + Stepper + Dark/Light Mode & Reset Controls
        with gr.Row(elem_classes=["topbar-row"]):
            with gr.Column(scale=10):
                hero_html = gr.HTML(build_hero_html(has_env_api_key(), active_stage="setup"))
            with gr.Column(scale=2, min_width=155, elem_classes=["topbar-actions"]):
                theme_toggle_btn = gr.Button(
                    "🌓 Dark / Light",
                    variant="secondary",
                    size="sm",
                    elem_classes=["utility-btn"],
                )
                reset_all_btn = gr.Button(
                    "↺ Reset All",
                    variant="secondary",
                    size="sm",
                    elem_classes=["utility-btn"],
                )

        # =====================================================================
        # VIEW 1: STUDY MATERIAL INPUT & QUIZ CONFIGURATION
        # =====================================================================
        with gr.Column(visible=True) as setup_view:
            with gr.Row(equal_height=False):
                # Left Column: Study Material Ingestion & Preprocessing
                with gr.Column(scale=7, elem_classes=["glass-panel"]):
                    gr.HTML(
                        build_section_header_html(
                            "01",
                            "Study Material Input & Preprocessing",
                            "Upload a PDF, paste lecture notes, or load built-in sample content.",
                        )
                    )
                    with gr.Tabs(elem_classes=["premium-tabs"]):
                        with gr.Tab("📄 Upload PDF"):
                            pdf_input = gr.File(
                                label=f"Upload Text-Based PDF (Max {MAX_PDF_SIZE_MB} MB)",
                                file_types=[".pdf"],
                                type="filepath",
                                elem_classes=["file-dropzone"],
                            )
                            extract_pdf_btn = gr.Button(
                                "Extract & Preprocess PDF",
                                variant="secondary",
                            )

                        with gr.Tab("✍️ Enter Text"):
                            manual_title_input = gr.Textbox(
                                label="Topic / Material Title (optional)",
                                placeholder="e.g., Operating Systems - Deadlocks & Scheduling",
                            )
                            manual_text_input = gr.Textbox(
                                label="Study Notes",
                                lines=8,
                                placeholder="Paste lecture notes, textbook excerpts, or revision summaries (min 100 chars)...",
                            )
                            process_manual_btn = gr.Button(
                                "Process Manual Text",
                                variant="secondary",
                            )

                        with gr.Tab("📚 Sample Study Material"):
                            sample_preview_box = gr.Textbox(
                                label="Built-In Sample Notes (AI, LLMs & Operating Systems)",
                                value=_load_sample_text(),
                                lines=8,
                                interactive=False,
                            )
                            load_sample_btn = gr.Button(
                                "Load & Preprocess Sample Material",
                                variant="secondary",
                            )

                    extraction_status_md = gr.HTML("")
                    extraction_metrics_html = gr.HTML("")
                    with gr.Accordion(
                        "Preview Preprocessed Text Sent to Gemini",
                        open=False,
                        elem_classes=["premium-accordion"],
                    ):
                        cleaned_preview_box = gr.Textbox(
                            label="Cleaned Study Context",
                            lines=7,
                            interactive=False,
                        )

                # Right Column: Quiz Mode, Difficulty, Mixed Distribution & API Config
                with gr.Column(scale=5, elem_classes=["glass-panel"]):
                    gr.HTML(
                        build_section_header_html(
                            "02",
                            "Assessment Configuration",
                            "Choose question format, cognitive difficulty, and timer settings.",
                        )
                    )

                    quiz_mode_input = gr.Radio(
                        label="Quiz Mode",
                        choices=list(QUIZ_MODES),
                        value="Mixed Mode",
                        elem_classes=["segmented-radio"],
                    )

                    difficulty_input = gr.Radio(
                        label="Difficulty Level",
                        choices=list(DIFFICULTY_LEVELS),
                        value="Medium",
                        info=DIFFICULTY_DESCRIPTIONS["Medium"],
                        elem_classes=["segmented-radio"],
                    )

                    num_questions_input = gr.Slider(
                        label="Number of Questions",
                        minimum=MIN_QUESTIONS,
                        maximum=MAX_QUESTIONS,
                        value=DEFAULT_QUESTIONS,
                        step=1,
                    )

                    # Dynamic Mixed Mode Distribution Controls
                    with gr.Group(visible=True) as mixed_group:
                        mixed_strategy_input = gr.Radio(
                            label="Mixed Mode Distribution",
                            choices=["Auto", "Custom"],
                            value="Auto",
                            elem_classes=["segmented-radio"],
                        )
                        with gr.Row(visible=False) as custom_dist_row:
                            custom_mcq_input = gr.Number(
                                label="MCQs",
                                value=2,
                                minimum=0,
                                maximum=MAX_QUESTIONS,
                                precision=0,
                            )
                            custom_tf_input = gr.Number(
                                label="True/False",
                                value=2,
                                minimum=0,
                                maximum=MAX_QUESTIONS,
                                precision=0,
                            )
                            custom_short_input = gr.Number(
                                label="Short Ans",
                                value=2,
                                minimum=0,
                                maximum=MAX_QUESTIONS,
                                precision=0,
                            )

                    mixed_preview_html = gr.HTML(
                        build_mixed_preview_html("Mixed Mode", DEFAULT_QUESTIONS, "Auto", 2, 2, 2)
                    )

                    timer_choice_input = gr.Dropdown(
                        label="Quiz Timer",
                        choices=list(TIMER_OPTIONS.keys()),
                        value="Auto (1 min / question)",
                    )

                    with gr.Accordion(
                        "🔑 API Key & Model Settings",
                        open=not has_env_api_key(),
                        elem_classes=["premium-accordion"],
                    ):
                        api_key_override_input = gr.Textbox(
                            label="Gemini API Key (optional if set in .env)",
                            type="password",
                            placeholder="Leave blank to use GEMINI_API_KEY from .env",
                        )
                        model_input = gr.Dropdown(
                            label="Pretrained Gemini Flash-Lite Model",
                            choices=AVAILABLE_MODELS,
                            value=get_model_name(),
                            info="Lightweight CPU-friendly API model — no GPU required.",
                        )

                    generate_error_md = gr.HTML("")
                    generate_quiz_btn = gr.Button(
                        "✨ Generate AI Quiz",
                        variant="primary",
                        size="lg",
                        elem_classes=["cta-btn"],
                    )

        # =====================================================================
        # VIEW 2: INTERACTIVE QUIZ INTERFACE
        # =====================================================================
        with gr.Column(visible=False) as quiz_view:
            quiz_hud_html = gr.HTML("")

            with gr.Column(elem_classes=["glass-panel"]):
                question_header_html = gr.HTML("")
                radio_answer_input = gr.Radio(
                    label="Select your answer",
                    choices=[],
                    value=None,
                    visible=False,
                    elem_classes=["quiz-option-radio"],
                )
                short_answer_input = gr.Textbox(
                    label="Your Short Answer",
                    lines=4,
                    placeholder="Type a clear, concise answer grounded in your study material...",
                    visible=False,
                )
                short_criteria_hint_html = gr.HTML("", visible=False)

                with gr.Row():
                    prev_btn = gr.Button("⬅️ Previous", variant="secondary")
                    clear_q_btn = gr.Button("🧹 Clear Answer", variant="secondary")
                    next_btn = gr.Button("Next ➡️", variant="secondary")
                    submit_quiz_btn = gr.Button(
                        "✅ Submit & Evaluate",
                        variant="primary",
                        elem_classes=["cta-btn"],
                    )

                gr.HTML(
                    "<div class='nav-section-head'>"
                    "<span style='font-size:0.86rem; font-weight:700; color:var(--text-primary);'>Question Navigator</span>"
                    "<span class='nav-legend'>"
                    "<span>● Current</span>"
                    "<span>✓ Answered</span>"
                    "<span>○ Pending</span>"
                    "</span>"
                    "</div>"
                )
                with gr.Row(elem_classes=["nav-grid"]):
                    nav_buttons = [
                        gr.Button(
                            f"Q{i + 1}",
                            visible=False,
                            size="sm",
                            elem_classes=["nav-pill-btn"],
                        )
                        for i in range(MAX_QUESTIONS)
                    ]

                with gr.Row():
                    back_to_setup_btn = gr.Button(
                        "↩️ Back to Study Material",
                        variant="secondary",
                        size="sm",
                    )

        # =====================================================================
        # VIEW 3: PERFORMANCE DASHBOARD & ANALYTICS
        # =====================================================================
        with gr.Column(visible=False) as results_view:
            dashboard_summary_html = gr.HTML("")

            with gr.Row():
                with gr.Column(scale=1, elem_classes=["glass-panel"]):
                    donut_plot = gr.Plot(label="Response Distribution")
                with gr.Column(scale=1, elem_classes=["glass-panel"]):
                    bar_plot = gr.Plot(label="Performance Breakdown")

            with gr.Column(elem_classes=["glass-panel"]):
                with gr.Row(equal_height=True):
                    retake_btn = gr.Button(
                        "🔄 Retake This Quiz",
                        variant="primary",
                        elem_classes=["cta-btn"],
                    )
                    new_quiz_btn = gr.Button("📝 Generate New Quiz", variant="secondary")
                    download_csv_btn = gr.DownloadButton(
                        "📥 Download Results (CSV)",
                        variant="secondary",
                    )
                with gr.Row():
                    shuffle_retake_chk = gr.Checkbox(
                        label="Shuffle questions & MCQ options on retake",
                        value=True,
                    )

            with gr.Accordion(
                "📊 Question-by-Question Summary Table",
                open=False,
                elem_classes=["premium-accordion"],
            ):
                summary_df = gr.DataFrame(interactive=False, wrap=True)

            with gr.Column(elem_classes=["glass-panel"]):
                gr.HTML(
                    build_section_header_html(
                        "03",
                        "Detailed Review, Criteria & Explanations",
                        "Filter questions by outcome and inspect AI semantic feedback.",
                    )
                )
                review_filter_radio = gr.Radio(
                    label="Filter Results",
                    choices=["All", "Correct", "Partial", "Incorrect", "Unanswered"],
                    value="All",
                    elem_classes=["segmented-radio"],
                )
                review_cards_html = gr.HTML("")

        # =====================================================================
        # EVENT HANDLERS
        # =====================================================================

        def _toggle_theme(is_dark: bool, report: QuizEvaluationReport | None):
            new_dark = not bool(is_dark)
            if report is not None:
                return (
                    new_dark,
                    build_breakdown_donut_chart(report, dark_mode=new_dark),
                    build_performance_bar_chart(report, dark_mode=new_dark),
                )
            return new_dark, gr.update(), gr.update()

        theme_toggle_btn.click(
            fn=_toggle_theme,
            inputs=[dark_mode_state, report_state],
            outputs=[dark_mode_state, donut_plot, bar_plot],
            js=THEME_TOGGLE_JS,
        )

        def _refresh_hero(api_override: str, active_stage: str):
            return build_hero_html(bool(get_api_key(api_override)), active_stage=active_stage or "setup")

        api_key_override_input.change(
            fn=_refresh_hero,
            inputs=[api_key_override_input, active_stage_state],
            outputs=[hero_html],
        )

        def _on_difficulty_change(difficulty: str):
            return gr.update(info=DIFFICULTY_DESCRIPTIONS.get(difficulty, ""))

        difficulty_input.change(
            fn=_on_difficulty_change,
            inputs=[difficulty_input],
            outputs=[difficulty_input],
        )

        def _on_mode_or_dist_change(
            quiz_mode: str,
            num_questions: int,
            mixed_strategy: str,
            custom_mcq: int,
            custom_tf: int,
            custom_short: int,
        ):
            is_mixed = quiz_mode == "Mixed Mode"
            is_custom = is_mixed and mixed_strategy == "Custom"
            preview = build_mixed_preview_html(
                quiz_mode=quiz_mode,
                num_questions=num_questions,
                mixed_strategy=mixed_strategy,
                custom_mcq=custom_mcq,
                custom_tf=custom_tf,
                custom_short=custom_short,
            )
            return (
                gr.update(visible=is_mixed),
                gr.update(visible=is_custom),
                preview,
            )

        for trigger_comp in (
            quiz_mode_input,
            num_questions_input,
            mixed_strategy_input,
            custom_mcq_input,
            custom_tf_input,
            custom_short_input,
        ):
            trigger_comp.change(
                fn=_on_mode_or_dist_change,
                inputs=[
                    quiz_mode_input,
                    num_questions_input,
                    mixed_strategy_input,
                    custom_mcq_input,
                    custom_tf_input,
                    custom_short_input,
                ],
                outputs=[mixed_group, custom_dist_row, mixed_preview_html],
            )

        def _process_pdf(pdf_path: str | None):
            if not pdf_path:
                return (
                    None,
                    build_status_banner_html("warning", "Please upload a PDF file first."),
                    "",
                    "",
                )
            try:
                path_obj = Path(pdf_path)
                result = process_study_material(
                    pdf_bytes=path_obj.read_bytes(),
                    source_name=path_obj.name,
                    source_type="PDF",
                )
                return (
                    result,
                    build_status_banner_html(
                        "success",
                        f"Extracted and preprocessed {path_obj.name} successfully.",
                    ),
                    build_extraction_metrics_html(result),
                    result.cleaned_text,
                )
            except PDFProcessingError as exc:
                return None, build_status_banner_html("error", str(exc)), "", ""
            except Exception as exc:
                return None, build_status_banner_html("error", f"Failed to read PDF: {exc}"), "", ""

        extract_pdf_btn.click(
            fn=_process_pdf,
            inputs=[pdf_input],
            outputs=[
                extraction_state,
                extraction_status_md,
                extraction_metrics_html,
                cleaned_preview_box,
            ],
        )

        def _process_manual(title: str, raw_text: str):
            try:
                result = process_study_material(
                    raw_text=raw_text,
                    source_name=(title or "").strip() or "Manual Study Notes",
                    source_type="Manual Text",
                )
                return (
                    result,
                    build_status_banner_html(
                        "success",
                        "Study text preprocessed and validated successfully.",
                    ),
                    build_extraction_metrics_html(result),
                    result.cleaned_text,
                )
            except PDFProcessingError as exc:
                return None, build_status_banner_html("error", str(exc)), "", ""

        process_manual_btn.click(
            fn=_process_manual,
            inputs=[manual_title_input, manual_text_input],
            outputs=[
                extraction_state,
                extraction_status_md,
                extraction_metrics_html,
                cleaned_preview_box,
            ],
        )

        def _process_sample():
            sample_text = _load_sample_text()
            try:
                result = process_study_material(
                    raw_text=sample_text,
                    source_name="Sample: AI, LLMs & Operating Systems Notes",
                    source_type="Sample Material",
                )
                return (
                    result,
                    build_status_banner_html(
                        "success",
                        "Sample study material loaded and preprocessed.",
                    ),
                    build_extraction_metrics_html(result),
                    result.cleaned_text,
                )
            except PDFProcessingError as exc:
                return None, build_status_banner_html("error", str(exc)), "", ""

        load_sample_btn.click(
            fn=_process_sample,
            inputs=[],
            outputs=[
                extraction_state,
                extraction_status_md,
                extraction_metrics_html,
                cleaned_preview_box,
            ],
        )

        question_render_outputs = [
            current_idx_state,
            question_header_html,
            radio_answer_input,
            short_answer_input,
            short_criteria_hint_html,
            prev_btn,
            next_btn,
            *nav_buttons,
        ]

        def _start_quiz(
            extraction: ExtractionResult | None,
            quiz_mode: str,
            difficulty: str,
            num_questions: int,
            mixed_strategy: str,
            custom_mcq: int,
            custom_tf: int,
            custom_short: int,
            timer_choice: str,
            api_override: str,
            model_name: str,
        ):
            if extraction is None:
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    build_status_banner_html(
                        "warning",
                        "Please upload & extract a PDF or process study text before generating a quiz.",
                    ),
                    None,
                    {},
                    0,
                    0,
                    False,
                    gr.Timer(active=False),
                    "",
                    0,
                    "",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    *[gr.update() for _ in range(MAX_QUESTIONS)],
                )

            api_key = get_api_key(api_override)
            if not api_key:
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    build_status_banner_html(
                        "warning",
                        "Gemini API key is missing. Add GEMINI_API_KEY to .env or enter it in API Settings.",
                    ),
                    None,
                    {},
                    0,
                    0,
                    False,
                    gr.Timer(active=False),
                    "",
                    0,
                    "",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    *[gr.update() for _ in range(MAX_QUESTIONS)],
                )

            try:
                quiz = generate_quiz(
                    study_text=extraction.cleaned_text,
                    num_questions=int(num_questions),
                    difficulty=difficulty,
                    api_key=api_key,
                    model_name=model_name or DEFAULT_MODEL,
                    quiz_mode=quiz_mode,
                    mixed_strategy=mixed_strategy,
                    custom_mcq=int(custom_mcq),
                    custom_tf=int(custom_tf),
                    custom_short=int(custom_short),
                )
            except QuizGenerationError as exc:
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    build_status_banner_html("error", str(exc)),
                    None,
                    {},
                    0,
                    0,
                    False,
                    gr.Timer(active=False),
                    "",
                    0,
                    "",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    *[gr.update() for _ in range(MAX_QUESTIONS)],
                )

            timer_setting = TIMER_OPTIONS.get(timer_choice, 0)
            time_limit_sec = len(quiz.questions) * 60 if timer_setting == -1 else timer_setting
            empty_answers: dict[int, str | None] = {}
            hud = build_quiz_hud_html(quiz, empty_answers, 0, 0, time_limit_sec)
            rendered = _render_question_controls(quiz, 0, empty_answers)

            return (
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                "quiz",
                build_hero_html(True, active_stage="quiz"),
                "",
                quiz,
                empty_answers,
                0,
                time_limit_sec,
                True,
                gr.Timer(active=True),
                hud,
                *rendered,
            )

        generate_quiz_btn.click(
            fn=_start_quiz,
            inputs=[
                extraction_state,
                quiz_mode_input,
                difficulty_input,
                num_questions_input,
                mixed_strategy_input,
                custom_mcq_input,
                custom_tf_input,
                custom_short_input,
                timer_choice_input,
                api_key_override_input,
                model_input,
            ],
            outputs=[
                setup_view,
                quiz_view,
                results_view,
                active_stage_state,
                hero_html,
                generate_error_md,
                quiz_state,
                answers_state,
                elapsed_sec_state,
                time_limit_sec_state,
                quiz_active_state,
                quiz_timer,
                quiz_hud_html,
                *question_render_outputs,
            ],
        )

        # Live answer tracking on user input
        def _on_user_answer_input(
            quiz: GeneratedQuiz | None,
            current_idx: int,
            answers: dict[int, str | None],
            radio_val: str | None,
            short_val: str | None,
            elapsed_sec: int,
            time_limit_sec: int,
        ):
            if quiz is None:
                return answers, ""
            updated_answers = _save_current_widget_answer(
                quiz, current_idx, answers, radio_val, short_val
            )
            hud = build_quiz_hud_html(
                quiz, updated_answers, current_idx, elapsed_sec, time_limit_sec
            )
            return updated_answers, hud

        for ans_comp in (radio_answer_input, short_answer_input):
            ans_comp.input(
                fn=_on_user_answer_input,
                inputs=[
                    quiz_state,
                    current_idx_state,
                    answers_state,
                    radio_answer_input,
                    short_answer_input,
                    elapsed_sec_state,
                    time_limit_sec_state,
                ],
                outputs=[answers_state, quiz_hud_html],
            )

        # Question navigation helpers
        def _navigate_to(
            target_idx: int,
            quiz: GeneratedQuiz | None,
            current_idx: int,
            answers: dict[int, str | None],
            radio_val: str | None,
            short_val: str | None,
            elapsed_sec: int,
            time_limit_sec: int,
        ):
            if quiz is None:
                return (
                    answers,
                    "",
                    current_idx,
                    "",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    *[gr.update() for _ in range(MAX_QUESTIONS)],
                )
            updated_answers = _save_current_widget_answer(
                quiz, current_idx, answers, radio_val, short_val
            )
            clamped_idx = max(0, min(target_idx, len(quiz.questions) - 1))
            hud = build_quiz_hud_html(
                quiz, updated_answers, clamped_idx, elapsed_sec, time_limit_sec
            )
            rendered = _render_question_controls(quiz, clamped_idx, updated_answers)
            return updated_answers, hud, *rendered

        prev_btn.click(
            fn=lambda quiz, idx, ans, rv, sv, el, tl: _navigate_to(
                idx - 1, quiz, idx, ans, rv, sv, el, tl
            ),
            inputs=[
                quiz_state,
                current_idx_state,
                answers_state,
                radio_answer_input,
                short_answer_input,
                elapsed_sec_state,
                time_limit_sec_state,
            ],
            outputs=[answers_state, quiz_hud_html, *question_render_outputs],
        )

        next_btn.click(
            fn=lambda quiz, idx, ans, rv, sv, el, tl: _navigate_to(
                idx + 1, quiz, idx, ans, rv, sv, el, tl
            ),
            inputs=[
                quiz_state,
                current_idx_state,
                answers_state,
                radio_answer_input,
                short_answer_input,
                elapsed_sec_state,
                time_limit_sec_state,
            ],
            outputs=[answers_state, quiz_hud_html, *question_render_outputs],
        )

        def _make_jump_handler(target_i: int):
            return lambda quiz, idx, ans, rv, sv, el, tl: _navigate_to(
                target_i, quiz, idx, ans, rv, sv, el, tl
            )

        for i, nav_btn in enumerate(nav_buttons):
            nav_btn.click(
                fn=_make_jump_handler(i),
                inputs=[
                    quiz_state,
                    current_idx_state,
                    answers_state,
                    radio_answer_input,
                    short_answer_input,
                    elapsed_sec_state,
                    time_limit_sec_state,
                ],
                outputs=[answers_state, quiz_hud_html, *question_render_outputs],
            )

        def _clear_current_answer(
            quiz: GeneratedQuiz | None,
            current_idx: int,
            answers: dict[int, str | None],
            elapsed_sec: int,
            time_limit_sec: int,
        ):
            if quiz is None:
                return (
                    answers,
                    "",
                    current_idx,
                    "",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    *[gr.update() for _ in range(MAX_QUESTIONS)],
                )
            updated = dict(answers or {})
            q_id = quiz.questions[current_idx].id
            updated[q_id] = None
            hud = build_quiz_hud_html(quiz, updated, current_idx, elapsed_sec, time_limit_sec)
            rendered = _render_question_controls(quiz, current_idx, updated)
            return updated, hud, *rendered

        clear_q_btn.click(
            fn=_clear_current_answer,
            inputs=[
                quiz_state,
                current_idx_state,
                answers_state,
                elapsed_sec_state,
                time_limit_sec_state,
            ],
            outputs=[answers_state, quiz_hud_html, *question_render_outputs],
        )

        # Shared evaluation & dashboard rendering helper
        def _finalize_and_evaluate(
            quiz: GeneratedQuiz | None,
            current_idx: int,
            answers: dict[int, str | None],
            radio_val: str | None,
            short_val: str | None,
            elapsed_sec: int,
            api_override: str,
            model_name: str,
            dark_mode: bool,
        ):
            if quiz is None:
                return (
                    gr.update(visible=True),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    "setup",
                    build_hero_html(bool(get_api_key(api_override)), active_stage="setup"),
                    False,
                    gr.Timer(active=False),
                    None,
                    "",
                    None,
                    None,
                    None,
                    None,
                    "All",
                    "",
                )

            final_answers = _save_current_widget_answer(
                quiz, current_idx, answers, radio_val, short_val
            )
            api_key = get_api_key(api_override)

            try:
                report = evaluate_quiz(
                    quiz=quiz,
                    user_answers=final_answers,
                    api_key=api_key,
                    model_name=model_name or DEFAULT_MODEL,
                    time_taken_seconds=elapsed_sec,
                )
            except QuizGenerationError as exc:
                gr.Warning(f"AI semantic evaluation issue: {exc}")
                return (
                    gr.update(visible=False),
                    gr.update(visible=True),
                    gr.update(visible=False),
                    gr.update(),
                    gr.update(),
                    True,
                    gr.Timer(active=True),
                    None,
                    "",
                    None,
                    None,
                    None,
                    None,
                    "All",
                    "",
                )

            if report.fallback_used and report.evaluation_notice:
                gr.Info(report.evaluation_notice)

            csv_path = save_results_csv_file(report)
            return (
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=True),
                "results",
                build_hero_html(bool(api_key), active_stage="results"),
                False,
                gr.Timer(active=False),
                report,
                build_dashboard_summary_html(report),
                build_breakdown_donut_chart(report, dark_mode=dark_mode),
                build_performance_bar_chart(report, dark_mode=dark_mode),
                build_summary_dataframe(report),
                csv_path,
                "All",
                build_review_cards_html(report, "All"),
            )

        submit_outputs = [
            setup_view,
            quiz_view,
            results_view,
            active_stage_state,
            hero_html,
            quiz_active_state,
            quiz_timer,
            report_state,
            dashboard_summary_html,
            donut_plot,
            bar_plot,
            summary_df,
            download_csv_btn,
            review_filter_radio,
            review_cards_html,
        ]

        submit_quiz_btn.click(
            fn=_finalize_and_evaluate,
            inputs=[
                quiz_state,
                current_idx_state,
                answers_state,
                radio_answer_input,
                short_answer_input,
                elapsed_sec_state,
                api_key_override_input,
                model_input,
                dark_mode_state,
            ],
            outputs=submit_outputs,
        )

        # Live 1-second timer tick + auto-submit on countdown expiry
        def _on_timer_tick(
            quiz: GeneratedQuiz | None,
            quiz_active: bool,
            current_idx: int,
            answers: dict[int, str | None],
            radio_val: str | None,
            short_val: str | None,
            elapsed_sec: int,
            time_limit_sec: int,
            api_override: str,
            model_name: str,
            dark_mode: bool,
        ):
            if not quiz_active or quiz is None:
                return (
                    elapsed_sec,
                    gr.update(),
                    *[gr.update() for _ in submit_outputs],
                )

            new_elapsed = elapsed_sec + 1
            if time_limit_sec > 0 and new_elapsed == time_limit_sec:
                gr.Info("Time's up! Submitting your quiz for evaluation.")
                eval_outputs = _finalize_and_evaluate(
                    quiz,
                    current_idx,
                    answers,
                    radio_val,
                    short_val,
                    time_limit_sec,
                    api_override,
                    model_name,
                    dark_mode,
                )
                return (new_elapsed, "", *eval_outputs)

            updated_answers = _save_current_widget_answer(
                quiz, current_idx, answers, radio_val, short_val
            )
            hud = build_quiz_hud_html(
                quiz, updated_answers, current_idx, new_elapsed, time_limit_sec
            )
            return (
                new_elapsed,
                hud,
                *[gr.update() for _ in submit_outputs],
            )

        quiz_timer.tick(
            fn=_on_timer_tick,
            inputs=[
                quiz_state,
                quiz_active_state,
                current_idx_state,
                answers_state,
                radio_answer_input,
                short_answer_input,
                elapsed_sec_state,
                time_limit_sec_state,
                api_key_override_input,
                model_input,
                dark_mode_state,
            ],
            outputs=[elapsed_sec_state, quiz_hud_html, *submit_outputs],
        )

        # Filter detailed review cards
        review_filter_radio.change(
            fn=lambda report, status: (
                build_review_cards_html(report, status) if report is not None else ""
            ),
            inputs=[report_state, review_filter_radio],
            outputs=[review_cards_html],
        )

        # Retake Quiz
        def _retake_quiz(
            quiz: GeneratedQuiz | None,
            shuffle: bool,
            time_limit_sec: int,
            api_override: str,
        ):
            api_ready = bool(get_api_key(api_override))
            if quiz is None:
                return (
                    gr.update(visible=True),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    "setup",
                    build_hero_html(api_ready, active_stage="setup"),
                    None,
                    {},
                    0,
                    False,
                    gr.Timer(active=False),
                    "",
                    *[gr.update() for _ in question_render_outputs],
                )
            retake_obj = prepare_retake_quiz(
                quiz, shuffle_questions=shuffle, shuffle_options=shuffle
            )
            fresh_answers: dict[int, str | None] = {}
            hud = build_quiz_hud_html(retake_obj, fresh_answers, 0, 0, time_limit_sec)
            rendered = _render_question_controls(retake_obj, 0, fresh_answers)
            return (
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                "quiz",
                build_hero_html(api_ready, active_stage="quiz"),
                retake_obj,
                fresh_answers,
                0,
                True,
                gr.Timer(active=True),
                hud,
                *rendered,
            )

        retake_btn.click(
            fn=_retake_quiz,
            inputs=[quiz_state, shuffle_retake_chk, time_limit_sec_state, api_key_override_input],
            outputs=[
                setup_view,
                quiz_view,
                results_view,
                active_stage_state,
                hero_html,
                quiz_state,
                answers_state,
                elapsed_sec_state,
                quiz_active_state,
                quiz_timer,
                quiz_hud_html,
                *question_render_outputs,
            ],
        )

        # Return to setup keeping extracted study material
        def _back_to_setup(api_override: str):
            return (
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                "setup",
                build_hero_html(bool(get_api_key(api_override)), active_stage="setup"),
                False,
                gr.Timer(active=False),
            )

        for back_comp in (back_to_setup_btn, new_quiz_btn):
            back_comp.click(
                fn=_back_to_setup,
                inputs=[api_key_override_input],
                outputs=[
                    setup_view,
                    quiz_view,
                    results_view,
                    active_stage_state,
                    hero_html,
                    quiz_active_state,
                    quiz_timer,
                ],
            )

        # Full reset
        def _reset_all(api_override: str):
            return (
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                "setup",
                build_hero_html(bool(get_api_key(api_override)), active_stage="setup"),
                None,
                None,
                {},
                0,
                0,
                None,
                False,
                gr.Timer(active=False),
                "",
                "",
                "",
                "",
            )

        reset_all_btn.click(
            fn=_reset_all,
            inputs=[api_key_override_input],
            outputs=[
                setup_view,
                quiz_view,
                results_view,
                active_stage_state,
                hero_html,
                extraction_state,
                quiz_state,
                answers_state,
                current_idx_state,
                elapsed_sec_state,
                report_state,
                quiz_active_state,
                quiz_timer,
                extraction_status_md,
                extraction_metrics_html,
                cleaned_preview_box,
                generate_error_md,
            ],
        )

    return demo, theme


def main() -> None:
    """Launch the Gradio web application."""
    demo, theme = build_demo()
    is_space = bool(os.getenv("SPACE_ID"))
    launch_kwargs: dict[str, object] = {
        "server_name": os.getenv(
            "GRADIO_SERVER_NAME", "0.0.0.0" if is_space else "127.0.0.1"
        ),
        "inbrowser": not is_space,
    }
    launch_params = inspect.signature(demo.launch).parameters
    if "max_file_size" in launch_params:
        launch_kwargs["max_file_size"] = f"{MAX_PDF_SIZE_MB}mb"
    if "theme" in launch_params and "theme" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["theme"] = theme
    if "css" in launch_params and "css" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["css"] = CUSTOM_CSS

    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
