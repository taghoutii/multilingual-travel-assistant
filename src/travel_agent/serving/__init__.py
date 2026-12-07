"""Serving: FastAPI /chat + /health and the Gradio chat UI (local demo)."""

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage telemetry from the demo
