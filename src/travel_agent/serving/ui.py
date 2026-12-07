"""Gradio chat UI, mounted on the FastAPI app (api.py) and calling the same ChatService in
process.

Layout: a header bar; on the left (about 65%) the chat (a welcome card while it is empty,
avatars, right-to-left display of Arabic text, example chips under the input, "New
conversation"); on the right the "How I answered" panel built from `summarize(trace)` (stage
chips with latency, language, intents, handler statuses, raw trace collapsed). On narrow
screens the panel moves below the chat. Theme and CSS use system fonts only (nothing is loaded
from the network) and work in light and dark mode.
"""

from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr
from fastapi import FastAPI

from travel_agent.pipeline.context import TurnResponse
from travel_agent.serving.service import ChatService
from travel_agent.serving.trace_view import summarize

STATIC = Path(__file__).parent / "static"
CSS_PATH = STATIC / "ui.css"
AVATARS = (str(STATIC / "user.svg"), str(STATIC / "assistant.svg"))

ARABIC = re.compile(r"[؀-ۿ]")

# 2 per language; covering a multi-intent query, a clarification and an off-topic message.
EXAMPLES = [
    "I need a flight from Paris to Lisbon on December 20 and a hotel there for 3 nights.",
    "Can you recommend a good laptop for programming?",
    "Je voudrais réserver un hôtel.",
    "Quel temps fera-t-il à Rome demain, et combien valent 100 euros en dinars tunisiens ?",
    "أريد حجز رحلة طيران إلى دبي.",
    "ما هي الأطباق التقليدية في مراكش وما أهم المعالم السياحية فيها؟",
]

SYSTEM_FONTS = [
    "system-ui",
    "-apple-system",
    "Segoe UI",
    "Roboto",
    "Noto Sans",
    "Noto Sans Arabic",
    "Tahoma",
    "sans-serif",
]
MONO_FONTS = ["ui-monospace", "SFMono-Regular", "Consolas", "Menlo", "monospace"]

STAGE_LABELS = {
    "language_id": "Language",
    "scope_gate": "Scope",
    "understanding": "Understanding",
    "normalization": "Normalize",
    "dialogue_state": "Dialogue",
    "routing": "Routing",
    "handlers": "Data",
    "generation": "Answer",
    "pipeline": "Pipeline",
}
LANGUAGE_NAMES = {"en": "English", "fr": "French", "ar": "Arabic"}
# handler status -> chip colour (missing slots = a question back to the user)
HANDLER_CHIPS = {
    "ok": "ok",
    "missing_slots": "clarification",
    "unsupported": "refusal",
    "unavailable": "error",
    "error": "error",
}

History = list[dict[str, str]]


def build_theme() -> gr.themes.Base:
    """Light theme with one deep-teal accent, slate neutrals, rounded corners, soft shadows."""
    return gr.themes.Base(
        primary_hue=gr.themes.colors.teal,
        secondary_hue=gr.themes.colors.teal,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg,
        font=SYSTEM_FONTS,
        font_mono=MONO_FONTS,
    ).set(
        body_background_fill="#f4f7f8",
        body_background_fill_dark="#0b1220",
        block_background_fill="#ffffff",
        block_background_fill_dark="#111827",
        block_border_color="#e2e8f0",
        block_border_color_dark="#273244",
        block_shadow="0 1px 2px rgb(15 23 42 / 0.06), 0 4px 14px rgb(15 23 42 / 0.06)",
        block_shadow_dark="0 1px 2px rgb(0 0 0 / 0.4)",
        color_accent="*primary_700",
        color_accent_soft="*primary_50",
        color_accent_soft_dark="*primary_900",
        button_primary_background_fill="*primary_700",
        button_primary_background_fill_hover="*primary_800",
        button_primary_background_fill_dark="*primary_700",
        button_primary_background_fill_hover_dark="*primary_600",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        input_border_color_focus="*primary_600",
        link_text_color="*primary_700",
        link_text_color_dark="*primary_300",
    )


# ---- static HTML ----------------------------------------------------------------------------

HEADER_HTML = """
<div id="dta-header" role="banner">
  <svg class="dta-mark" viewBox="0 0 64 64" aria-hidden="true">
    <circle cx="32" cy="32" r="30" fill="rgb(255 255 255 / 0.15)"/>
    <circle cx="32" cy="32" r="18" fill="none" stroke="#ccfbf1" stroke-width="3"/>
    <path d="M32 14 L37.5 32 L32 50 L26.5 32 Z" fill="#ffffff"/>
    <path d="M32 14 L37.5 32 L26.5 32 Z" fill="#5eead4"/>
  </svg>
  <div>
    <p class="dta-title">Demo Travel Agency</p>
    <p class="dta-tagline">Your travel assistant for flights, hotels, weather and trip
      planning (a fictional agency).</p>
  </div>
  <span class="dta-langs" lang="mul">EN · FR · <span lang="ar" dir="rtl">عربي</span></span>
</div>
"""

WELCOME_CARDS = [
    ("☀️", "Weather", "Current conditions and 5-day forecasts for our destinations."),
    ("💱", "Currency", "Live exchange rates and quick conversions."),
    ("✈️", "Flights & hotels", "Sample flight and hotel offers across 32 cities."),
    ("🧭", "Travel tips", "Local food, sights, visas, baggage and insurance."),
]


def welcome_html() -> str:
    cards = "".join(
        f'<div class="dta-card"><div class="dta-card-icon" aria-hidden="true">{icon}</div>'
        f'<p class="dta-card-title">{escape(title)}</p>'
        f'<p class="dta-card-text">{escape(text)}</p></div>'
        for icon, title, text in WELCOME_CARDS
    )
    return (
        '<div id="dta-welcome">'
        '<p class="dta-greeting">Hello! Ask me about your trip in English, French or Arabic.</p>'
        f'<div class="dta-cards">{cards}</div></div>'
    )


# ---- chat messages --------------------------------------------------------------------------


def rtl(text: str) -> str:
    """Right-to-left block; blank lines keep Markdown working inside the HTML block."""
    return f'<div dir="rtl" style="text-align: right">\n\n{text}\n\n</div>'


def display_user(message: str) -> str:
    return rtl(message) if ARABIC.search(message) else message


def display_reply(response: TurnResponse) -> str:
    return rtl(response.answer) if response.language == "ar" else response.answer


# ---- "How I answered" panel -----------------------------------------------------------------


def _chip(label: str, kind: str, extra: str = "") -> str:
    tail = f' <span class="dta-ms">{escape(extra)}</span>' if extra else ""
    return f'<span class="dta-chip {escape(kind)}">{escape(label)}{tail}</span>'


def _ms(value: Any) -> str:
    return f"{float(value):,.0f} ms" if isinstance(value, int | float) else ""


def render_panel(summary: dict[str, Any] | None) -> str:
    """HTML of the "How I answered" panel from `summarize(trace)` (every value escaped)."""
    head = '<div class="dta-panel"><h3>How I answered</h3>'
    if not summary:
        return (
            head + '<p class="dta-empty">Send a message to see each step of the answer.</p></div>'
        )
    parts = [head, f'<p class="dta-sub">Total {_ms(summary.get("total_latency_ms"))}</p>']

    parts.append('<p class="dta-section">Stages</p><div class="dta-chips">')
    for stage in summary.get("stages", []):
        label = STAGE_LABELS.get(stage["stage"], stage["stage"])
        parts.append(_chip(label, stage.get("chip", "ok"), _ms(stage.get("latency_ms"))))
    parts.append("</div>")

    facts: list[tuple[str, str]] = []
    if lang := summary.get("language"):
        name = LANGUAGE_NAMES.get(lang.get("lang", ""), lang.get("lang", "?"))
        conf = lang.get("confidence")
        detail = f" ({conf:.2f})" if isinstance(conf, int | float) else ""
        if lang.get("supported") is False:
            detail += f", detected {lang.get('detected', '?')} (not supported)"
        facts.append(("Language", escape(f"{name}{detail}")))
    if gate := summary.get("scope_gate"):
        verdict = "in scope" if gate.get("in_scope") else "off-topic"
        score, threshold = gate.get("score"), gate.get("threshold")
        numbers = (
            f" (score {score:.3f}, threshold {threshold:.3f})"
            if isinstance(score, int | float) and isinstance(threshold, int | float)
            else ""
        )
        facts.append(("Scope", escape(verdict + numbers)))
    if "intents" in summary:
        intents = summary["intents"]
        chips = "".join(_chip(i, "neutral") for i in intents) or "none"
        path = summary.get("understanding_path")
        facts.append(
            (
                "Intents",
                f'<span class="dta-chips">{chips}</span>'
                + (f" via {escape(path)}" if path else ""),
            )
        )
    if facts:
        parts.append('<p class="dta-section">Understanding</p><dl>')
        parts += [f"<dt>{label}</dt><dd>{value}</dd>" for label, value in facts]
        parts.append("</dl>")

    if handlers := summary.get("handlers"):
        parts.append('<p class="dta-section">Data sources</p><ul class="dta-handlers">')
        for row in handlers:
            status = row.get("status", "?")
            missing = row.get("missing_slots")
            label = f"{status}: {', '.join(missing)}" if missing else status
            badge = _chip(label, HANDLER_CHIPS.get(status, "error"), _ms(row.get("latency_ms")))
            parts.append(
                f"<li><span>{escape(row.get('subcategory', '?'))}"
                f'<br><span class="dta-source">{escape(row.get("source", ""))}</span></span>'
                f"{badge}</li>"
            )
        parts.append("</ul>")

    if errors := summary.get("errors"):
        parts.append('<p class="dta-section">Errors</p>')
        parts += [
            f'<p class="dta-error">{escape(e["stage"])}: {escape(str(e["error"]))}</p>'
            for e in errors
        ]
    parts.append("</div>")
    return "".join(parts)


# ---- app ------------------------------------------------------------------------------------


def build_ui(app: FastAPI) -> gr.Blocks:
    def service() -> ChatService:
        current: ChatService | None = app.state.service
        if current is None:
            raise gr.Error("The assistant is still loading, try again in a moment.")
        return current

    async def respond(message: str, history: History | None, session_id: str) -> tuple[Any, ...]:
        history = list(history or [])
        if not message.strip():
            return (gr.update(),) * 5
        response = await service().chat(session_id, message.strip())
        history += [
            {"role": "user", "content": display_user(message)},
            {"role": "assistant", "content": display_reply(response)},
        ]
        trace = [entry.model_dump(mode="json") for entry in response.trace]
        return (
            "",
            gr.update(value=history, visible=True),
            gr.update(visible=False),
            render_panel(summarize(response.trace)),
            trace,
        )

    def new_conversation(session_id: str) -> tuple[Any, ...]:
        if session_id:
            service().reset(session_id)
        return (
            ChatService.new_session(),
            gr.update(value=[], visible=False),
            gr.update(visible=True),
            render_panel(None),
            None,
        )

    with gr.Blocks(title="Demo Travel Agency") as demo:
        gr.HTML(HEADER_HTML)
        session = gr.State("")
        with gr.Row(elem_id="dta-layout", equal_height=False):
            with gr.Column(scale=13, min_width=420):
                welcome = gr.HTML(welcome_html())
                chatbot = gr.Chatbot(
                    elem_id="dta-chat",
                    show_label=False,
                    height=520,
                    avatar_images=AVATARS,
                    visible=False,
                    layout="bubble",
                )
                with gr.Row(equal_height=True):
                    box = gr.Textbox(
                        elem_id="dta-input",
                        placeholder=(
                            "Ask about flights, hotels, weather… (English, français, العربية)"
                        ),
                        show_label=False,
                        scale=6,
                        lines=1,
                        max_lines=4,
                        autofocus=True,
                    )
                    send = gr.Button("Send", variant="primary", scale=1, min_width=90)
                with gr.Row(elem_id="dta-chips"):
                    for text in EXAMPLES:
                        chip = gr.Button(text, size="sm", scale=0, min_width=0)
                        # fill the input in the browser (no server round trip)
                        chip.click(None, None, box, js=f"() => {json.dumps(text)}")
                new = gr.Button("New conversation", variant="secondary", size="sm")
            with gr.Column(scale=7, min_width=300, elem_id="dta-panel"):
                panel = gr.HTML(render_panel(None))
                with gr.Accordion("Raw trace", open=False):
                    raw = gr.JSON(show_label=False)

        outputs = [box, chatbot, welcome, panel, raw]
        # concurrency_limit=None: conversations run in parallel; the service locks each session.
        box.submit(respond, [box, chatbot, session], outputs, concurrency_limit=None)
        send.click(respond, [box, chatbot, session], outputs, concurrency_limit=None)
        new.click(new_conversation, [session], [session, chatbot, welcome, panel, raw])
        demo.load(ChatService.new_session, None, session)
    return demo


def mount_ui(app: FastAPI, path: str) -> FastAPI:
    """Mount the chat UI with its theme and CSS on the FastAPI app."""
    mounted: FastAPI = gr.mount_gradio_app(
        app, build_ui(app), path=path, theme=build_theme(), css_paths=[CSS_PATH]
    )
    return mounted
