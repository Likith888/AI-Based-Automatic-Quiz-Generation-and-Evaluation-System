"""Gradio custom CSS, studio glassmorphism HTML components, dark/light theme support, and Plotly charts."""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go

from src.config import APP_SUBTITLE, APP_TITLE, QUESTION_TYPE_LABELS
from src.llm_quiz_generator import (
    GeneratedQuiz,
    QuizGenerationError,
    QuizQuestion,
    resolve_question_distribution,
)
from src.pdf_processor import ExtractionResult
from src.quiz_evaluator import QuizEvaluationReport, format_duration

THEME_TOGGLE_JS = """
() => {
    const isDark = !document.body.classList.contains("dark");
    document.body.classList.toggle("dark", isDark);
    document.documentElement.classList.toggle("dark", isDark);
    document.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
}
"""

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
    --app-bg:
        radial-gradient(900px circle at 6% -5%, rgba(99, 102, 241, 0.16) 0%, transparent 55%),
        radial-gradient(850px circle at 96% 4%, rgba(14, 165, 233, 0.14) 0%, transparent 52%),
        radial-gradient(700px circle at 50% 100%, rgba(139, 92, 246, 0.08) 0%, transparent 60%),
        linear-gradient(180deg, #f8fafc 0%, #f1f5f9 55%, #eef2ff 100%);
    --glass-bg: rgba(255, 255, 255, 0.82);
    --glass-bg-strong: rgba(255, 255, 255, 0.94);
    --surface-muted: rgba(241, 245, 249, 0.88);
    --surface-input: rgba(255, 255, 255, 0.96);
    --glass-border: rgba(15, 23, 42, 0.09);
    --border-strong: rgba(99, 102, 241, 0.28);
    --glass-highlight: inset 0 1px 0 rgba(255, 255, 255, 0.85);
    --text-primary: #0f172a;
    --text-secondary: #475569;
    --text-muted: #64748b;
    --card-shadow:
        0 1px 2px rgba(15, 23, 42, 0.04),
        0 14px 36px -14px rgba(15, 23, 42, 0.12);
    --card-shadow-hover:
        0 4px 10px rgba(15, 23, 42, 0.06),
        0 20px 44px -14px rgba(79, 70, 229, 0.16);
    --pill-bg: rgba(79, 70, 229, 0.09);
    --pill-text: #4338ca;
    --track-bg: #e2e8f0;
    --info-box-bg: rgba(248, 250, 252, 0.9);
    --accent-primary: #4f46e5;
    --accent-secondary: #0284c7;
    --option-hover-bg: rgba(238, 242, 255, 0.65);
    --option-selected-bg: rgba(79, 70, 229, 0.08);
}

:root.dark, body.dark, .dark {
    --app-bg:
        radial-gradient(950px circle at 8% -5%, rgba(79, 70, 229, 0.24) 0%, transparent 55%),
        radial-gradient(850px circle at 92% 8%, rgba(14, 165, 233, 0.18) 0%, transparent 52%),
        radial-gradient(750px circle at 50% 100%, rgba(124, 58, 237, 0.12) 0%, transparent 60%),
        linear-gradient(180deg, #060913 0%, #0b1120 52%, #0f172a 100%);
    --glass-bg: rgba(15, 23, 42, 0.72);
    --glass-bg-strong: rgba(22, 31, 50, 0.88);
    --surface-muted: rgba(30, 41, 59, 0.78);
    --surface-input: rgba(15, 23, 42, 0.85);
    --glass-border: rgba(148, 163, 184, 0.15);
    --border-strong: rgba(129, 140, 248, 0.36);
    --glass-highlight: inset 0 1px 0 rgba(255, 255, 255, 0.06);
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
    --card-shadow:
        0 1px 2px rgba(0, 0, 0, 0.35),
        0 18px 42px -14px rgba(0, 0, 0, 0.62);
    --card-shadow-hover:
        0 8px 18px rgba(0, 0, 0, 0.45),
        0 24px 48px -14px rgba(79, 70, 229, 0.26);
    --pill-bg: rgba(99, 102, 241, 0.2);
    --pill-text: #c7d2fe;
    --track-bg: rgba(51, 65, 85, 0.85);
    --info-box-bg: rgba(30, 41, 59, 0.68);
    --accent-primary: #818cf8;
    --accent-secondary: #38bdf8;
    --option-hover-bg: rgba(51, 65, 85, 0.55);
    --option-selected-bg: rgba(99, 102, 241, 0.18);
}

html, body {
    min-height: 100vh;
}

body, .gradio-container {
    background: var(--app-bg) !important;
    background-attachment: fixed !important;
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
    color: var(--text-primary) !important;
    transition: background 0.35s ease, color 0.25s ease;
}

.gradio-container {
    max-width: 1260px !important;
    margin: 0 auto !important;
    padding: 1.35rem 1.5rem 3rem 1.5rem !important;
}

@keyframes fadeInSlide {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes pulseUrgent {
    0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.35); }
    50% { box-shadow: 0 0 0 6px rgba(239, 68, 68, 0); }
}

@keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.65; transform: scale(0.86); }
}

/* ============================================================================
   TOP STUDIO SHELL & HERO BANNER
============================================================================ */
.topbar-row {
    align-items: stretch !important;
    gap: 0.85rem !important;
    margin-bottom: 0.9rem !important;
}

.topbar-actions {
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    gap: 0.5rem !important;
}

.studio-header {
    background: linear-gradient(135deg, #1e1b4b 0%, #3730a3 36%, #4f46e5 70%, #0284c7 100%);
    color: #ffffff;
    border-radius: 22px;
    padding: 1.25rem 1.55rem;
    border: 1px solid rgba(255, 255, 255, 0.16);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.22),
        0 20px 44px -16px rgba(49, 46, 129, 0.52);
    position: relative;
    overflow: hidden;
    animation: fadeInSlide 0.35s ease-out;
}

.studio-header.compact {
    padding: 0.9rem 1.35rem;
}

.studio-header::before {
    content: "";
    position: absolute;
    width: 340px;
    height: 340px;
    right: -85px;
    top: -130px;
    background: radial-gradient(circle, rgba(56, 189, 248, 0.32) 0%, transparent 68%);
    pointer-events: none;
}

.studio-header::after {
    content: "";
    position: absolute;
    width: 240px;
    height: 240px;
    left: -60px;
    bottom: -120px;
    background: radial-gradient(circle, rgba(167, 139, 250, 0.22) 0%, transparent 70%);
    pointer-events: none;
}

.studio-topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.85rem;
    position: relative;
    z-index: 1;
}

.brand-cluster {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.brand-mark {
    width: 38px;
    height: 38px;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.24);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.24);
}

.brand-name {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 0.98rem;
    font-weight: 800;
    letter-spacing: -0.01em;
    color: #ffffff;
    line-height: 1.15;
}

.brand-sub {
    font-size: 0.74rem;
    color: rgba(226, 232, 240, 0.85);
    font-weight: 500;
}

.stepper-pills {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.35rem;
    background: rgba(15, 23, 42, 0.26);
    border: 1px solid rgba(255, 255, 255, 0.14);
    padding: 0.28rem;
    border-radius: 999px;
    backdrop-filter: blur(8px);
}

.step-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.26rem 0.72rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    color: rgba(226, 232, 240, 0.78);
    transition: all 0.2s ease;
}

.step-chip.active {
    background: #ffffff;
    color: #312e81;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.24);
}

.step-chip.done {
    color: #bbf7d0;
}

.step-num {
    width: 17px;
    height: 17px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.68rem;
    font-weight: 700;
    background: rgba(255, 255, 255, 0.16);
}

.step-chip.active .step-num {
    background: #4f46e5;
    color: #ffffff;
}

.step-chip.done .step-num {
    background: rgba(34, 197, 94, 0.28);
    color: #86efac;
}

.api-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    padding: 0.3rem 0.78rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: rgba(15, 23, 42, 0.28);
    border: 1px solid rgba(255, 255, 255, 0.18);
    color: #ffffff;
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 999px;
    display: inline-block;
}

.status-dot.ready {
    background: #34d399;
    box-shadow: 0 0 8px rgba(52, 211, 153, 0.9);
    animation: pulseDot 2.2s infinite ease-in-out;
}

.status-dot.missing {
    background: #fbbf24;
    box-shadow: 0 0 8px rgba(251, 191, 36, 0.85);
}

.hero-main {
    margin-top: 1.05rem;
    padding-top: 0.95rem;
    border-top: 1px solid rgba(255, 255, 255, 0.14);
    position: relative;
    z-index: 1;
}

.hero-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.68rem;
    font-weight: 800;
    line-height: 1.22;
    letter-spacing: -0.02em;
    margin: 0 0 0.42rem 0;
    color: #ffffff;
}

.hero-subtitle {
    font-size: 0.93rem;
    line-height: 1.55;
    color: rgba(241, 245, 249, 0.9);
    margin: 0 0 0.8rem 0;
    max-width: 820px;
}

.hero-feature-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.48rem;
}

.hero-feature-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.2);
    padding: 0.22rem 0.68rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    color: rgba(255, 255, 255, 0.94);
}

/* ============================================================================
   GLASS PANELS & SECTION HEADERS
============================================================================ */
.glass-panel {
    background: var(--glass-bg) !important;
    backdrop-filter: blur(20px) saturate(150%) !important;
    -webkit-backdrop-filter: blur(20px) saturate(150%) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 20px !important;
    box-shadow: var(--glass-highlight), var(--card-shadow) !important;
    padding: 1.35rem !important;
    animation: fadeInSlide 0.32s ease-out;
}

.glass-panel > .block,
.glass-panel .form {
    background: transparent !important;
    border-color: var(--glass-border) !important;
}

.section-head {
    display: flex;
    align-items: flex-start;
    gap: 0.78rem;
    margin-bottom: 0.45rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--glass-border);
}

.section-badge {
    width: 32px;
    height: 32px;
    border-radius: 10px;
    background: linear-gradient(135deg, #4f46e5, #0ea5e9);
    color: #ffffff;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 6px 14px -4px rgba(79, 70, 229, 0.45);
}

.section-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.06rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.25;
    margin: 0;
}

.section-desc {
    font-size: 0.82rem;
    color: var(--text-muted);
    margin: 0.18rem 0 0 0;
    line-height: 1.4;
}

/* ============================================================================
   NATIVE GRADIO WIDGET REFINEMENTS
============================================================================ */
.premium-tabs .tab-nav {
    background: var(--surface-muted) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 13px !important;
    padding: 4px !important;
    gap: 4px !important;
    margin-bottom: 0.75rem !important;
}

.premium-tabs .tab-nav button {
    border: none !important;
    border-radius: 9px !important;
    padding: 0.5rem 0.9rem !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    color: var(--text-secondary) !important;
    background: transparent !important;
    transition: all 0.18s ease !important;
}

.premium-tabs .tab-nav button:hover {
    color: var(--text-primary) !important;
}

.premium-tabs .tab-nav button.selected {
    background: var(--glass-bg-strong) !important;
    color: var(--accent-primary) !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08) !important;
}

.premium-tabs .tabitem {
    border: none !important;
    padding: 0.25rem 0 0 0 !important;
    background: transparent !important;
}

.gradio-container input[type="text"],
.gradio-container input[type="password"],
.gradio-container input[type="number"],
.gradio-container textarea,
.gradio-container select {
    background: var(--surface-input) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease !important;
}

.gradio-container input:focus,
.gradio-container textarea:focus,
.gradio-container select:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.16) !important;
    outline: none !important;
}

.file-dropzone {
    border-radius: 14px !important;
    background: var(--surface-muted) !important;
    border: 1.5px dashed var(--border-strong) !important;
    transition: border-color 0.2s ease, background 0.2s ease !important;
}

.file-dropzone:hover {
    border-color: #6366f1 !important;
    background: var(--option-hover-bg) !important;
}

.premium-accordion {
    background: var(--surface-muted) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 14px !important;
    overflow: hidden !important;
}

/* Segmented Radio Chips (Quiz Mode, Difficulty, Mixed Strategy, Review Filter) */
.segmented-radio {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}

.segmented-radio .wrap {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 0.45rem !important;
}

.segmented-radio .wrap label {
    background: var(--glass-bg-strong) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 10px !important;
    padding: 0.48rem 0.85rem !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    color: var(--text-secondary) !important;
    cursor: pointer !important;
    transition: all 0.16s ease !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
}

.segmented-radio .wrap label:hover {
    border-color: #6366f1 !important;
    color: var(--text-primary) !important;
    transform: translateY(-1px);
}

.segmented-radio .wrap label.selected,
.segmented-radio .wrap label:has(input:checked) {
    background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%) !important;
    border-color: transparent !important;
    color: #ffffff !important;
    box-shadow: 0 6px 16px -4px rgba(79, 70, 229, 0.42) !important;
}

.segmented-radio .wrap label.selected span,
.segmented-radio .wrap label:has(input:checked) span {
    color: #ffffff !important;
}

/* Interactive Quiz Answer Option Cards */
.quiz-option-radio {
    background: transparent !important;
    border: none !important;
    padding: 0.25rem 0 !important;
}

.quiz-option-radio .wrap {
    display: flex !important;
    flex-direction: column !important;
    gap: 0.68rem !important;
}

.quiz-option-radio .wrap label {
    width: 100% !important;
    background: var(--glass-bg-strong) !important;
    border: 1.5px solid var(--glass-border) !important;
    border-radius: 14px !important;
    padding: 0.92rem 1.15rem !important;
    font-size: 0.96rem !important;
    font-weight: 500 !important;
    color: var(--text-primary) !important;
    cursor: pointer !important;
    transition: all 0.18s ease !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04) !important;
}

.quiz-option-radio .wrap label:hover {
    border-color: #6366f1 !important;
    background: var(--option-hover-bg) !important;
    transform: translateY(-1px);
}

.quiz-option-radio .wrap label.selected,
.quiz-option-radio .wrap label:has(input:checked) {
    border-color: #4f46e5 !important;
    background: var(--option-selected-bg) !important;
    box-shadow: 0 0 0 1px rgba(79, 70, 229, 0.35), 0 8px 20px -8px rgba(79, 70, 229, 0.28) !important;
    font-weight: 600 !important;
}

/* ============================================================================
   BUTTONS & NAVIGATION PILLS
============================================================================ */
button.primary,
.cta-btn button {
    background: linear-gradient(135deg, #4f46e5 0%, #6366f1 55%, #0284c7 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 0.01em !important;
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.22),
        0 10px 22px -8px rgba(79, 70, 229, 0.48) !important;
    transition: transform 0.16s ease, box-shadow 0.2s ease, filter 0.18s ease !important;
}

button.primary:hover,
.cta-btn button:hover {
    transform: translateY(-1px) !important;
    filter: brightness(1.05) !important;
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.28),
        0 14px 26px -8px rgba(79, 70, 229, 0.56) !important;
}

button.secondary {
    background: var(--glass-bg-strong) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05) !important;
    transition: all 0.16s ease !important;
}

button.secondary:hover {
    border-color: var(--border-strong) !important;
    background: var(--option-hover-bg) !important;
    transform: translateY(-1px) !important;
}

.utility-btn button {
    border-radius: 12px !important;
    font-size: 0.82rem !important;
    padding: 0.55rem 0.85rem !important;
    height: 100% !important;
}

.nav-section-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-top: 0.85rem;
    padding-top: 0.85rem;
    border-top: 1px solid var(--glass-border);
}

.nav-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    font-size: 0.75rem;
    color: var(--text-muted);
    font-weight: 600;
}

.nav-grid {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 0.42rem !important;
    margin-top: 0.35rem !important;
}

.nav-pill-btn {
    flex: 0 0 auto !important;
    min-width: 56px !important;
    width: auto !important;
}

.nav-pill-btn button {
    font-family: 'JetBrains Mono', monospace !important;
    border-radius: 10px !important;
    min-width: 54px !important;
    padding: 0.38rem 0.65rem !important;
    font-size: 0.78rem !important;
    font-weight: 700 !important;
}

/* ============================================================================
   STATUS BANNERS, KPI GRIDS & BLUEPRINT CARDS
============================================================================ */
.status-banner {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    border-radius: 12px;
    padding: 0.7rem 0.95rem;
    font-size: 0.87rem;
    font-weight: 600;
    border: 1px solid var(--glass-border);
    margin: 0.35rem 0;
    animation: fadeInSlide 0.22s ease-out;
}

.status-success {
    background: rgba(16, 185, 129, 0.12);
    border-color: rgba(16, 185, 129, 0.32);
    color: #047857;
}

.status-warning {
    background: rgba(245, 158, 11, 0.12);
    border-color: rgba(245, 158, 11, 0.34);
    color: #b45309;
}

.status-error {
    background: rgba(244, 63, 94, 0.12);
    border-color: rgba(244, 63, 94, 0.34);
    color: #be123c;
}

:root.dark .status-success, body.dark .status-success { color: #6ee7b7; }
:root.dark .status-warning, body.dark .status-warning { color: #fcd34d; }
:root.dark .status-error, body.dark .status-error { color: #fda4af; }

.metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 0.75rem;
    margin: 0.55rem 0;
}

.kpi-glass {
    background: var(--glass-bg-strong);
    backdrop-filter: blur(12px);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 0.9rem 1rem;
    box-shadow: var(--glass-highlight), 0 6px 18px -10px rgba(15, 23, 42, 0.16);
    text-align: left;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    position: relative;
    overflow: hidden;
}

.kpi-glass:hover {
    transform: translateY(-2px);
    box-shadow: var(--card-shadow-hover);
}

.kpi-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 0.3rem;
}

.kpi-value {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.52rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    color: var(--text-primary);
    line-height: 1.15;
}

.kpi-sub {
    font-size: 0.74rem;
    color: var(--text-muted);
    margin-top: 0.22rem;
}

.accent-indigo { border-top: 3px solid #6366f1; }
.accent-sky { border-top: 3px solid #0ea5e9; }
.accent-green { border-top: 3px solid #10b981; }
.accent-amber { border-top: 3px solid #f59e0b; }
.accent-red { border-top: 3px solid #f43f5e; }
.accent-slate { border-top: 3px solid #64748b; }

.blueprint-card {
    background: var(--info-box-bg);
    border: 1px solid var(--glass-border);
    border-left: 3px solid #6366f1;
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
    margin: 0.25rem 0;
}

.blueprint-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.42rem;
}

.bp-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    font-size: 0.77rem;
    font-weight: 600;
    background: var(--glass-bg-strong);
    border: 1px solid var(--glass-border);
    color: var(--text-primary);
}

.bp-total {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    font-weight: 700;
    padding: 0.26rem 0.68rem;
    border-radius: 999px;
    background: var(--pill-bg);
    color: var(--pill-text);
}

/* ============================================================================
   QUIZ HUD & QUESTION CARD
============================================================================ */
.hud-bar {
    background: var(--glass-bg-strong);
    backdrop-filter: blur(18px);
    border: 1px solid var(--glass-border);
    border-radius: 18px;
    padding: 1rem 1.3rem;
    box-shadow: var(--glass-highlight), var(--card-shadow);
    margin-bottom: 0.8rem;
}

.hud-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.85rem;
    margin-bottom: 0.75rem;
}

.hud-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.15rem;
    font-weight: 800;
    color: var(--text-primary);
    letter-spacing: -0.01em;
}

.hud-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin-top: 0.28rem;
    font-size: 0.83rem;
    color: var(--text-secondary);
}

.timer-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.42rem 0.95rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 0.88rem;
    background: var(--pill-bg);
    color: var(--pill-text);
    border: 1px solid rgba(99, 102, 241, 0.25);
}

.timer-urgent {
    background: rgba(244, 63, 94, 0.16);
    color: #f43f5e;
    border: 1px solid rgba(244, 63, 94, 0.4);
    animation: pulseUrgent 1.5s infinite;
}

.progress-track {
    width: 100%;
    height: 9px;
    background: var(--track-bg);
    border-radius: 999px;
    overflow: hidden;
}

.progress-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #4f46e5 0%, #6366f1 50%, #0ea5e9 100%);
    transition: width 0.35s cubic-bezier(0.22, 1, 0.36, 1);
}

.question-box {
    background: var(--glass-bg-strong);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    box-shadow: var(--glass-highlight), 0 6px 20px -12px rgba(15, 23, 42, 0.18);
    animation: fadeInSlide 0.24s ease-out;
    margin-bottom: 0.35rem;
}

.question-text {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.18rem;
    font-weight: 700;
    line-height: 1.52;
    color: var(--text-primary);
    margin-top: 0.65rem;
}

.pill-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    background: var(--pill-bg);
    color: var(--pill-text);
    font-size: 0.76rem;
    font-weight: 700;
    padding: 0.24rem 0.72rem;
    border-radius: 999px;
    border: 1px solid rgba(99, 102, 241, 0.14);
}

.type-pill-mcq { background: rgba(79, 70, 229, 0.12); color: #4338ca; }
.type-pill-tf { background: rgba(14, 165, 233, 0.12); color: #0369a1; }
.type-pill-short { background: rgba(168, 85, 247, 0.13); color: #7e22ce; }

:root.dark .type-pill-mcq, body.dark .type-pill-mcq { color: #c7d2fe; }
:root.dark .type-pill-tf, body.dark .type-pill-tf { color: #7dd3fc; }
:root.dark .type-pill-short, body.dark .type-pill-short { color: #e9d5ff; }

/* ============================================================================
   DASHBOARD SCORECARD & REVIEW CARDS
============================================================================ */
.scorecard-hero {
    border-radius: 20px;
    padding: 1.35rem 1.55rem;
    margin-bottom: 0.9rem;
    border: 1px solid var(--glass-border);
    box-shadow: var(--glass-highlight), var(--card-shadow);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    backdrop-filter: blur(16px);
}

.grade-excellent { background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(14, 165, 233, 0.08)); border-color: rgba(16, 185, 129, 0.32); }
.grade-good { background: linear-gradient(135deg, rgba(14, 165, 233, 0.14), rgba(99, 102, 241, 0.08)); border-color: rgba(14, 165, 233, 0.32); }
.grade-fair { background: linear-gradient(135deg, rgba(245, 158, 11, 0.15), rgba(249, 115, 22, 0.08)); border-color: rgba(245, 158, 11, 0.34); }
.grade-review { background: linear-gradient(135deg, rgba(244, 63, 94, 0.14), rgba(245, 158, 11, 0.06)); border-color: rgba(244, 63, 94, 0.32); }

.scorecard-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.25rem 0.72rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    background: var(--glass-bg-strong);
    border: 1px solid var(--glass-border);
    color: var(--text-primary);
    margin-bottom: 0.45rem;
}

.scorecard-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.28rem;
    font-weight: 800;
    color: var(--text-primary);
    margin: 0 0 0.25rem 0;
}

.scorecard-sub {
    font-size: 0.9rem;
    color: var(--text-secondary);
    line-height: 1.5;
}

.score-orb {
    min-width: 148px;
    background: var(--glass-bg-strong);
    border: 1px solid var(--glass-border);
    border-radius: 18px;
    padding: 0.85rem 1.15rem;
    text-align: center;
    box-shadow: var(--glass-highlight), 0 8px 20px -10px rgba(15, 23, 42, 0.2);
}

.score-orb-pct {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.9rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    background: linear-gradient(135deg, #4f46e5, #0ea5e9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
}

:root.dark .score-orb-pct, body.dark .score-orb-pct {
    background: linear-gradient(135deg, #a5b4fc, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.score-orb-label {
    font-size: 0.75rem;
    font-weight: 700;
    color: var(--text-muted);
    margin-top: 0.22rem;
}

.review-card {
    background: var(--glass-bg-strong);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 0.95rem;
    box-shadow: var(--glass-highlight), 0 8px 22px -12px rgba(15, 23, 42, 0.16);
}

.review-card.rc-correct { border-left: 4px solid #10b981; }
.review-card.rc-partial { border-left: 4px solid #f59e0b; }
.review-card.rc-incorrect { border-left: 4px solid #f43f5e; }
.review-card.rc-unanswered { border-left: 4px solid #64748b; }

.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    font-size: 0.76rem;
    font-weight: 700;
    padding: 0.24rem 0.72rem;
    border-radius: 999px;
}

.st-correct { background: rgba(16, 185, 129, 0.15); color: #059669; }
.st-partial { background: rgba(245, 158, 11, 0.18); color: #d97706; }
.st-incorrect { background: rgba(244, 63, 94, 0.15); color: #e11d48; }
.st-unanswered { background: rgba(100, 116, 139, 0.18); color: #64748b; }

:root.dark .st-correct, body.dark .st-correct { color: #6ee7b7; }
:root.dark .st-partial, body.dark .st-partial { color: #fcd34d; }
:root.dark .st-incorrect, body.dark .st-incorrect { color: #fda4af; }
:root.dark .st-unanswered, body.dark .st-unanswered { color: #cbd5e1; }

.answer-compare-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 0.75rem;
    margin: 0.6rem 0;
}

.answer-box {
    background: var(--surface-muted);
    border: 1px solid var(--glass-border);
    border-radius: 11px;
    padding: 0.68rem 0.88rem;
    font-size: 0.9rem;
    line-height: 1.48;
}

.answer-box-label {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted);
    margin-bottom: 0.22rem;
}

.criteria-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.45rem;
}

.crit-chip-hit {
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.14);
    color: #047857;
    border: 1px solid rgba(16, 185, 129, 0.28);
}

.crit-chip-miss {
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    background: rgba(245, 158, 11, 0.14);
    color: #b45309;
    border: 1px solid rgba(245, 158, 11, 0.28);
}

:root.dark .crit-chip-hit, body.dark .crit-chip-hit { color: #6ee7b7; }
:root.dark .crit-chip-miss, body.dark .crit-chip-miss { color: #fcd34d; }

.review-note {
    background: var(--info-box-bg);
    border: 1px solid var(--glass-border);
    border-left: 3px solid #6366f1;
    border-radius: 10px;
    padding: 0.68rem 0.92rem;
    margin-top: 0.55rem;
    font-size: 0.89rem;
    line-height: 1.52;
    color: var(--text-secondary);
}

.review-note b {
    color: var(--text-primary);
}
"""

_BRAND_SVG = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M12 3l1.9 4.6L18.5 9.5l-4.6 1.9L12 16l-1.9-4.6L5.5 9.5l4.6-1.9L12 3z"/>
  <path d="M5 17l.9 2.1L8 20l-2.1.9L5 23l-.9-2.1L2 20l2.1-.9L5 17z"/>
  <path d="M19 15l.7 1.6 1.6.7-1.6.7-.7 1.6-.7-1.6-1.6-.7 1.6-.7.7-1.6z"/>
</svg>
"""


def build_hero_html(api_ready: bool, active_stage: str = "setup") -> str:
    """Render the studio header bar, 3-step workflow stepper, and editorial hero banner."""
    stages = [
        ("setup", "1", "Material & Setup"),
        ("quiz", "2", "Interactive Quiz"),
        ("results", "3", "Analytics & Review"),
    ]
    stage_order = {"setup": 0, "quiz": 1, "results": 2}
    current_order = stage_order.get(active_stage, 0)

    stepper_items: list[str] = []
    for idx, (key, num, label) in enumerate(stages):
        if idx == current_order:
            cls = "step-chip active"
            num_txt = num
        elif idx < current_order:
            cls = "step-chip done"
            num_txt = "✓"
        else:
            cls = "step-chip"
            num_txt = num
        stepper_items.append(
            f"<span class='{cls}'><span class='step-num'>{num_txt}</span>{html.escape(label)}</span>"
        )

    api_dot_cls = "ready" if api_ready else "missing"
    api_label = "Gemini API Ready" if api_ready else "API Key Required"
    compact_cls = "" if active_stage == "setup" else " compact"

    hero_body = ""
    if active_stage == "setup":
        hero_body = f"""
        <div class="hero-main">
            <h1 class="hero-title">{html.escape(APP_TITLE)}</h1>
            <p class="hero-subtitle">{html.escape(APP_SUBTITLE)}</p>
            <div class="hero-feature-row">
                <span class="hero-feature-pill">📄 PyMuPDF Text Ingestion</span>
                <span class="hero-feature-pill">🎯 4 Adaptive Quiz Modes</span>
                <span class="hero-feature-pill">🧠 AI Semantic Partial Grading</span>
                <span class="hero-feature-pill">📊 Plotly Performance Analytics</span>
            </div>
        </div>
        """

    return f"""
    <div class="studio-header{compact_cls}">
        <div class="studio-topbar">
            <div class="brand-cluster">
                <div class="brand-mark">{_BRAND_SVG}</div>
                <div>
                    <div class="brand-name">QuizForge AI</div>
                    <div class="brand-sub">B.Tech Microproject • Gemini Flash-Lite</div>
                </div>
            </div>
            <div class="stepper-pills">{''.join(stepper_items)}</div>
            <div class="api-status-pill">
                <span class="status-dot {api_dot_cls}"></span>
                <span>{api_label}</span>
            </div>
        </div>
        {hero_body}
    </div>
    """


def build_section_header_html(step_num: str, title: str, subtitle: str) -> str:
    """Render a clean numbered section header inside a glass panel."""
    return f"""
    <div class="section-head">
        <div class="section-badge">{html.escape(step_num)}</div>
        <div>
            <div class="section-title">{html.escape(title)}</div>
            <p class="section-desc">{html.escape(subtitle)}</p>
        </div>
    </div>
    """


def build_status_banner_html(kind: str, message: str) -> str:
    """Render a styled status banner ('success', 'warning', or 'error')."""
    if not message:
        return ""
    icons = {
        "success": "✅",
        "warning": "⚠️",
        "error": "❌",
    }
    cls_map = {
        "success": "status-success",
        "warning": "status-warning",
        "error": "status-error",
    }
    icon = icons.get(kind, "ℹ️")
    cls = cls_map.get(kind, "status-warning")
    return f"""
    <div class="status-banner {cls}">
        <span>{icon}</span>
        <span>{html.escape(message)}</span>
    </div>
    """


def build_extraction_metrics_html(result: ExtractionResult) -> str:
    """Render glass KPI tiles summarizing extracted & preprocessed study text."""
    noise_diff = result.char_count_cleaned - result.char_count_raw
    trunc_note = (
        build_status_banner_html(
            "warning",
            "Content exceeded the prompt character budget and was cleanly trimmed at a sentence boundary.",
        )
        if result.truncated
        else ""
    )
    return f"""
    <div class="metric-grid">
        <div class="kpi-glass accent-indigo">
            <div class="kpi-label">Source Type</div>
            <div class="kpi-value" style="font-size:1.12rem;">{html.escape(result.source_type)}</div>
            <div class="kpi-sub">{html.escape(result.source_name[:28])}</div>
        </div>
        <div class="kpi-glass accent-sky">
            <div class="kpi-label">Pages</div>
            <div class="kpi-value">{result.page_count}</div>
            <div class="kpi-sub">Extracted via PyMuPDF</div>
        </div>
        <div class="kpi-glass accent-green">
            <div class="kpi-label">Words</div>
            <div class="kpi-value">{result.word_count:,}</div>
            <div class="kpi-sub">Validated study tokens</div>
        </div>
        <div class="kpi-glass accent-amber">
            <div class="kpi-label">Cleaned Chars</div>
            <div class="kpi-value">{result.char_count_cleaned:,}</div>
            <div class="kpi-sub">{noise_diff:+,} noise chars cleaned</div>
        </div>
    </div>
    {trunc_note}
    """


def build_mixed_preview_html(
    quiz_mode: str,
    num_questions: int,
    mixed_strategy: str,
    custom_mcq: int,
    custom_tf: int,
    custom_short: int,
) -> str:
    """Show live blueprint card for the selected quiz mode and mark allocation."""
    try:
        dist = resolve_question_distribution(
            quiz_mode=quiz_mode,
            num_questions=int(num_questions),
            mixed_strategy=mixed_strategy,
            custom_mcq=int(custom_mcq),
            custom_tf=int(custom_tf),
            custom_short=int(custom_short),
        )
        total_marks = dist["mcq"] * 1.0 + dist["true_false"] * 1.0 + dist["short_answer"] * 2.0
        return f"""
        <div class="blueprint-card">
            <div class="blueprint-chips">
                <span class="bp-chip">🟣 {dist['mcq']} MCQ <span style="opacity:0.65;">(1m)</span></span>
                <span class="bp-chip">🔵 {dist['true_false']} True/False <span style="opacity:0.65;">(1m)</span></span>
                <span class="bp-chip">🟠 {dist['short_answer']} Short Ans <span style="opacity:0.65;">(2m)</span></span>
            </div>
            <span class="bp-total">Max Score: {total_marks:g} Marks</span>
        </div>
        """
    except QuizGenerationError as exc:
        return build_status_banner_html("error", str(exc))


def build_quiz_hud_html(
    quiz: GeneratedQuiz,
    user_answers: dict[int, str | None],
    current_idx: int,
    elapsed_sec: int,
    time_limit_sec: int,
) -> str:
    """Render live progress bar, digital timer pill, and quiz metadata HUD."""
    total = len(quiz.questions)
    answered = sum(
        1
        for q in quiz.questions
        if isinstance(user_answers.get(q.id), str) and user_answers[q.id].strip()
    )
    pct = int((answered / total) * 100) if total else 0

    if time_limit_sec > 0:
        remaining = max(0, time_limit_sec - elapsed_sec)
        timer_text = f"⏱ {format_duration(remaining)} left"
        timer_cls = "timer-pill timer-urgent" if remaining <= 60 else "timer-pill"
    else:
        timer_text = f"⏱ {format_duration(elapsed_sec)} elapsed"
        timer_cls = "timer-pill"

    return f"""
    <div class="hud-bar">
        <div class="hud-top">
            <div>
                <div class="hud-title">{html.escape(quiz.quiz_title)}</div>
                <div class="hud-meta">
                    <span class="pill-badge">{html.escape(quiz.quiz_mode)}</span>
                    <span class="pill-badge">{html.escape(quiz.difficulty)}</span>
                    <span>Question <b>{current_idx + 1}</b> of <b>{total}</b> • <b>{answered}/{total}</b> answered ({pct}%)</span>
                </div>
            </div>
            <div class="{timer_cls}">{timer_text}</div>
        </div>
        <div class="progress-track">
            <div class="progress-fill" style="width: {pct}%;"></div>
        </div>
    </div>
    """


def build_question_header_html(question: QuizQuestion, total_questions: int) -> str:
    """Render styled card header for the currently active question."""
    type_label = QUESTION_TYPE_LABELS.get(question.question_type, question.question_type)
    type_cls_map = {
        "mcq": "type-pill-mcq",
        "true_false": "type-pill-tf",
        "short_answer": "type-pill-short",
    }
    type_cls = type_cls_map.get(question.question_type, "")
    marks_label = f"{question.max_marks:g} Mark{'s' if question.max_marks != 1 else ''}"
    return f"""
    <div class="question-box">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.5rem;">
            <div style="display:flex; flex-wrap:wrap; align-items:center; gap:0.45rem;">
                <span class="pill-badge">Question {question.id} / {total_questions}</span>
                <span class="pill-badge {type_cls}">{html.escape(type_label)}</span>
            </div>
            <div style="display:flex; flex-wrap:wrap; align-items:center; gap:0.45rem;">
                <span class="pill-badge">📚 {html.escape(question.topic)}</span>
                <span class="pill-badge">{marks_label}</span>
            </div>
        </div>
        <div class="question-text">{html.escape(question.question)}</div>
    </div>
    """


def build_short_answer_tip_html(max_marks: float) -> str:
    """Render concise grading hint for short-answer questions."""
    return (
        f"<div class='review-note' style='margin-top:0.35rem;'>"
        f"💡 <b>AI Rubric Tip:</b> Write a concise 1–3 sentence response covering key definitions "
        f"and concepts from your study material. Up to <b>{max_marks:g} marks</b> are awarded with partial credit."
        f"</div>"
    )


def build_dashboard_summary_html(report: QuizEvaluationReport) -> str:
    """Render the split performance scorecard banner and 6 glass KPI tiles."""
    if report.percentage >= 85:
        grade_cls = "grade-excellent"
        grade_msg = "Outstanding mastery across the material!"
    elif report.percentage >= 70:
        grade_cls = "grade-good"
        grade_msg = "Strong conceptual understanding!"
    elif report.percentage >= 50:
        grade_cls = "grade-fair"
        grade_msg = "Good effort — review the feedback below to strengthen weak areas."
    else:
        grade_cls = "grade-review"
        grade_msg = "Recommended to revisit the study material and retake the quiz."

    score_str = f"{report.score:g}/{report.max_score:g}"
    notice_html = (
        build_status_banner_html("warning", report.evaluation_notice)
        if report.fallback_used and report.evaluation_notice
        else ""
    )
    return f"""
    {notice_html}
    <div class="scorecard-hero {grade_cls}">
        <div style="flex:1; min-width:250px;">
            <div class="scorecard-badge">🏆 {html.escape(report.grade_label)}</div>
            <h2 class="scorecard-title">{html.escape(report.quiz_title)}</h2>
            <div class="scorecard-sub">
                {grade_msg}
            </div>
            <div style="display:flex; flex-wrap:wrap; gap:0.42rem; margin-top:0.65rem;">
                <span class="pill-badge">Mode: {html.escape(report.quiz_mode)}</span>
                <span class="pill-badge">Difficulty: {html.escape(report.difficulty)}</span>
                <span class="pill-badge">⏱ Time: {format_duration(report.time_taken_seconds)}</span>
                <span class="pill-badge">🎯 Attempted Accuracy: {report.accuracy_attempted:.1f}%</span>
            </div>
        </div>
        <div class="score-orb">
            <div class="score-orb-pct">{report.percentage:.1f}%</div>
            <div class="score-orb-label">{score_str} Marks</div>
        </div>
    </div>
    <div class="metric-grid">
        <div class="kpi-glass accent-indigo">
            <div class="kpi-label">Total Score</div>
            <div class="kpi-value">{score_str}</div>
        </div>
        <div class="kpi-glass accent-sky">
            <div class="kpi-label">Percentage</div>
            <div class="kpi-value">{report.percentage:.1f}%</div>
        </div>
        <div class="kpi-glass accent-green">
            <div class="kpi-label">Correct</div>
            <div class="kpi-value">{report.correct_count}</div>
        </div>
        <div class="kpi-glass accent-amber">
            <div class="kpi-label">Partial</div>
            <div class="kpi-value">{report.partial_count}</div>
        </div>
        <div class="kpi-glass accent-red">
            <div class="kpi-label">Incorrect</div>
            <div class="kpi-value">{report.incorrect_count}</div>
        </div>
        <div class="kpi-glass accent-slate">
            <div class="kpi-label">Unanswered</div>
            <div class="kpi-value">{report.unanswered_count}</div>
        </div>
    </div>
    """


def build_breakdown_donut_chart(
    report: QuizEvaluationReport,
    dark_mode: bool = False,
) -> go.Figure:
    """Create Plotly donut chart for Correct / Partial / Incorrect / Unanswered counts."""
    labels = ["Correct", "Partial", "Incorrect", "Unanswered"]
    values = [
        report.correct_count,
        report.partial_count,
        report.incorrect_count,
        report.unanswered_count,
    ]
    colors = ["#10b981", "#f59e0b", "#f43f5e", "#94a3b8"]
    ring_border = "#161f32" if dark_mode else "#ffffff"
    font_color = "#f8fafc" if dark_mode else "#0f172a"
    muted_color = "#94a3b8" if dark_mode else "#64748b"

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.64,
                marker={"colors": colors, "line": {"color": ring_border, "width": 2.5}},
                textinfo="value+percent",
                textposition="inside",
                hovertemplate="<b>%{label}</b><br>%{value} question(s) (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title={"text": "Response Distribution", "font": {"size": 15}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": font_color, "family": "Inter, sans-serif"},
        hoverlabel={
            "bgcolor": "#1e293b" if dark_mode else "#ffffff",
            "bordercolor": "#475569" if dark_mode else "#cbd5e1",
            "font": {"color": font_color},
        },
        annotations=[
            {
                "text": f"<b>{report.total_questions}</b><br><span style='font-size:11px;color:{muted_color};'>Questions</span>",
                "x": 0.5,
                "y": 0.5,
                "font": {"size": 20, "color": font_color},
                "showarrow": False,
            }
        ],
        margin=dict(t=50, b=24, l=15, r=15),
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5),
    )
    return fig


def build_performance_bar_chart(
    report: QuizEvaluationReport,
    dark_mode: bool = False,
) -> go.Figure:
    """Create Plotly stacked bar chart by Question Type (if multiple) or Topic."""
    source_dict = (
        report.type_breakdown
        if len(report.type_breakdown) > 1
        else report.topic_breakdown
    )
    title_text = (
        "Performance by Question Type"
        if len(report.type_breakdown) > 1
        else "Topic-Wise Performance"
    )

    categories = list(source_dict.keys())
    fig = go.Figure()
    series_spec = [
        ("Correct", "correct", "#10b981"),
        ("Partial", "partial", "#f59e0b"),
        ("Incorrect", "incorrect", "#f43f5e"),
        ("Unanswered", "unanswered", "#94a3b8"),
    ]
    for label, key, color in series_spec:
        fig.add_trace(
            go.Bar(
                name=label,
                x=categories,
                y=[source_dict[cat][key] for cat in categories],
                marker_color=color,
                hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y}}<extra></extra>",
            )
        )

    font_color = "#f8fafc" if dark_mode else "#0f172a"
    grid_color = "rgba(148, 163, 184, 0.18)"
    fig.update_layout(
        title={"text": title_text, "font": {"size": 15}},
        barmode="stack",
        bargap=0.36,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": font_color, "family": "Inter, sans-serif"},
        hoverlabel={
            "bgcolor": "#1e293b" if dark_mode else "#ffffff",
            "bordercolor": "#475569" if dark_mode else "#cbd5e1",
            "font": {"color": font_color},
        },
        margin=dict(t=50, b=32, l=22, r=15),
        height=340,
        yaxis=dict(
            title="Questions",
            dtick=1,
            gridcolor=grid_color,
            griddash="dot",
            zerolinecolor=grid_color,
        ),
        xaxis=dict(gridcolor="rgba(0,0,0,0)"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


def build_summary_dataframe(report: QuizEvaluationReport) -> pd.DataFrame:
    """Build tabular summary for Gradio DataFrame display."""
    rows = [
        {
            "Q#": item.question_id,
            "Type": QUESTION_TYPE_LABELS.get(item.question_type, item.question_type),
            "Topic": item.topic,
            "Your Answer": item.user_answer or "Unanswered",
            "Correct / Reference": item.correct_answer,
            "Marks": f"{item.marks_awarded:g}/{item.max_marks:g}",
            "Status": item.status,
        }
        for item in report.question_results
    ]
    return pd.DataFrame(rows)


def build_review_cards_html(
    report: QuizEvaluationReport,
    filter_status: str = "All",
) -> str:
    """Build filterable HTML cards with detailed explanations and AI short-answer feedback."""
    filtered = [
        item
        for item in report.question_results
        if filter_status == "All" or item.status == filter_status
    ]
    if not filtered:
        return (
            f"<div class='review-card' style='text-align:center; color:var(--text-secondary);'>"
            f"No questions match the <b>{html.escape(filter_status)}</b> filter."
            f"</div>"
        )

    status_styles = {
        "Correct": ("st-correct", "rc-correct", "✅ Correct"),
        "Partial": ("st-partial", "rc-partial", "🟡 Partial Credit"),
        "Incorrect": ("st-incorrect", "rc-incorrect", "❌ Incorrect"),
        "Unanswered": ("st-unanswered", "rc-unanswered", "⚪ Unanswered"),
    }

    cards: list[str] = []
    for item in filtered:
        badge_cls, card_cls, badge_text = status_styles[item.status]
        type_label = QUESTION_TYPE_LABELS.get(item.question_type, item.question_type)
        user_ans_html = (
            html.escape(item.user_answer)
            if item.user_answer
            else "<i style='color:var(--text-muted);'>Not answered</i>"
        )

        criteria_html = ""
        if item.question_type == "short_answer" and item.evaluation_criteria:
            crit_items = "".join(
                f"<li>{html.escape(c)}</li>" for c in item.evaluation_criteria
            )
            criteria_html = (
                f"<div class='review-note' style='border-left-color:#0ea5e9;'>"
                f"<b>Predefined Evaluation Criteria:</b>"
                f"<ul style='margin:0.3rem 0 0 1.2rem; padding:0;'>{crit_items}</ul>"
                f"</div>"
            )

        rubric_chips_html = ""
        if item.matched_criteria or item.missed_criteria:
            hits = "".join(
                f"<span class='crit-chip-hit'>✓ {html.escape(c)}</span>"
                for c in item.matched_criteria
            )
            misses = "".join(
                f"<span class='crit-chip-miss'>○ {html.escape(c)}</span>"
                for c in item.missed_criteria
            )
            rubric_chips_html = f"<div class='criteria-chips'>{hits}{misses}</div>"

        feedback_html = ""
        if item.ai_feedback:
            feedback_html = (
                f"<div class='review-note' style='border-left-color:#f59e0b;'>"
                f"<b>AI Semantic Feedback:</b> {html.escape(item.ai_feedback)}"
                f"{rubric_chips_html}"
                f"</div>"
            )

        cards.append(
            f"""
            <div class="review-card {card_cls}">
                <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.55rem;">
                    <span class="pill-badge">Q{item.question_id} • {html.escape(type_label)} • {html.escape(item.topic)}</span>
                    <div style="display:flex; align-items:center; gap:0.45rem;">
                        <span class="pill-badge">{item.marks_awarded:g} / {item.max_marks:g} marks</span>
                        <span class="status-badge {badge_cls}">{badge_text}</span>
                    </div>
                </div>
                <div style="font-family:'Plus Jakarta Sans','Inter',sans-serif; font-weight:700; font-size:1.03rem; line-height:1.45; margin-bottom:0.55rem; color:var(--text-primary);">
                    {html.escape(item.question)}
                </div>
                <div class="answer-compare-grid">
                    <div class="answer-box">
                        <div class="answer-box-label">Your Answer</div>
                        <div>{user_ans_html}</div>
                    </div>
                    <div class="answer-box">
                        <div class="answer-box-label">Correct / Reference Answer</div>
                        <div>{html.escape(item.correct_answer)}</div>
                    </div>
                </div>
                {criteria_html}
                {feedback_html}
                <div class="review-note">
                    <b>Explanation:</b> {html.escape(item.explanation)}
                </div>
            </div>
            """
        )

    return "".join(cards)
