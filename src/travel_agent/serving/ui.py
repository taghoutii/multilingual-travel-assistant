"""Gradio chat UI, mounted on the FastAPI app (api.py) and calling the same ChatService in
process.

Layout (styles in static/ui.css): a hero header (sun, wave, title); under it a sidebar ("New
conversation", 5 example rows that send their text when clicked, "I can help with" list) and
the chat card (placeholder while empty, no avatars, Arabic text right-to-left, composer with
input + Send). While a reply is pending the chat shows a typing indicator. Light mode only:
`/` redirects to `/ui?__theme=light`. The per-stage trace is printed by scripts/chat.py.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import gradio as gr
from fastapi import FastAPI

from travel_agent.pipeline.context import TurnResponse
from travel_agent.serving.service import ChatService

STATIC = Path(__file__).parent / "static"
CSS_PATH = STATIC / "ui.css"

ARABIC = re.compile(r"[؀-ۿ]")

# Multi-intent, two intents in French, a destination question in Arabic, a policy question,
# and a request that needs a clarification.
EXAMPLES = [
    "Flight Paris to Lisbon on Dec 20, hotel for 3 nights",
    "Quel temps fera-t-il à Rome demain, et combien valent 100 euros en dinars tunisiens ?",
    "ما هي الأطباق التقليدية في مراكش؟",
    "Do I need a visa for Istanbul?",
    "Je voudrais réserver un hôtel.",
]

PLACEHOLDER = "Where to next? Ask about flights, hotels, weather, currency or local tips."

HERO_HTML = (
    '<div class="sun"></div>'
    '<svg class="wave" viewBox="0 0 1200 46" preserveAspectRatio="none">'
    '<path d="M0,26 C150,4 300,42 450,24 C600,6 750,40 900,22 C1020,8 1110,28 1200,20 '
    'L1200,46 L0,46 Z" fill="#F3F8FD"/></svg>'
    "<h1>Travel Agency Assistant</h1>"
    "<p>Plan your next trip in English, French or Arabic.</p>"
)

HELP_HTML = (
    "<h2>I can help with</h2><ul>"
    "<li>Flights and hotels</li>"
    "<li>Weather and currency</li>"
    "<li>Visas, baggage and insurance</li>"
    "<li>Local food and sights</li>"
    "</ul>"
)

TYPING_HTML = '<div class="typing"><span></span><span></span><span></span></div>'

History = list[dict[str, str]]


def build_theme() -> gr.themes.Base:
    """Base theme with the design's fonts; colours, sizes and layout come from ui.css."""
    return gr.themes.Base(
        font=[
            gr.themes.GoogleFont("Bricolage Grotesque"),
            gr.themes.GoogleFont("IBM Plex Sans Arabic"),
            "system-ui",
            "sans-serif",
        ],
    )


# ---- chat messages --------------------------------------------------------------------------


def rtl(text: str) -> str:
    """Right-to-left block; blank lines keep Markdown working inside the HTML block."""
    return f'<div dir="rtl" class="rtl">\n\n{text}\n\n</div>'


def display_user(message: str) -> str:
    return rtl(message) if ARABIC.search(message) else message


def display_reply(response: TurnResponse) -> str:
    return rtl(response.answer) if response.language == "ar" else response.answer


# ---- app ------------------------------------------------------------------------------------


def build_ui(app: FastAPI) -> gr.Blocks:
    def service() -> ChatService:
        current: ChatService | None = app.state.service
        if current is None:
            raise gr.Error("The assistant is still loading, try again in a moment.")
        return current

    async def respond(
        message: str, history: History | None, session_id: str
    ) -> AsyncIterator[tuple[Any, Any]]:
        """Show the user message and a typing indicator, then replace it with the reply."""
        history = list(history or [])
        if not message.strip():
            yield gr.update(), gr.update()
            return
        history.append({"role": "user", "content": display_user(message)})
        yield "", [*history, {"role": "assistant", "content": TYPING_HTML}]
        response = await service().chat(session_id, message.strip())
        history.append({"role": "assistant", "content": display_reply(response)})
        yield "", history

    def new_conversation(session_id: str) -> tuple[str, History]:
        if session_id:
            service().reset(session_id)
        return ChatService.new_session(), []

    with gr.Blocks(title="Travel Agency Assistant") as demo:
        gr.HTML(HERO_HTML, elem_id="hero")
        session = gr.State("")
        with gr.Row(elem_id="app"):
            with gr.Column(elem_id="side", scale=0, min_width=300):
                new = gr.Button("New conversation", elem_id="new-chat")
                gr.Markdown("Try asking", elem_classes=["side-title"])
                asks = [
                    gr.Button(
                        text,
                        elem_classes=["ask", "rtl-btn"] if ARABIC.search(text) else ["ask"],
                    )
                    for text in EXAMPLES
                ]
                gr.HTML(HELP_HTML, elem_id="help")
            with gr.Column(elem_id="chat-col", scale=1):
                chatbot = gr.Chatbot(elem_id="chat", show_label=False, placeholder=PLACEHOLDER)
                with gr.Row(elem_id="composer"):
                    box = gr.Textbox(
                        elem_id="msg",
                        placeholder="Where are you going?",
                        show_label=False,
                        lines=1,
                        max_lines=4,
                        autofocus=True,
                        scale=6,
                    )
                    send = gr.Button("Send", elem_id="send", scale=1)

        # concurrency_limit=None: conversations run in parallel; the service locks each session.
        box.submit(respond, [box, chatbot, session], [box, chatbot], concurrency_limit=None)
        send.click(respond, [box, chatbot, session], [box, chatbot], concurrency_limit=None)
        for ask in asks:
            # the button's own label is its value: clicking it sends that text
            ask.click(respond, [ask, chatbot, session], [box, chatbot], concurrency_limit=None)
        new.click(new_conversation, [session], [session, chatbot])
        demo.load(ChatService.new_session, None, session)
    return demo


def mount_ui(app: FastAPI, path: str) -> FastAPI:
    """Mount the chat UI with its theme and CSS on the FastAPI app."""
    mounted: FastAPI = gr.mount_gradio_app(
        app, build_ui(app), path=path, theme=build_theme(), css_paths=[CSS_PATH]
    )
    return mounted
