"""Handlers (stage 7): one per data source; names match `handler` in taxonomy.yaml."""

from __future__ import annotations

from travel_agent.handlers.base import Handler


def default_handlers() -> dict[str, Handler]:
    from travel_agent.handlers.currency import CurrencyHandler
    from travel_agent.handlers.flights import FlightsHandler
    from travel_agent.handlers.hotels import HotelsHandler
    from travel_agent.handlers.llm_knowledge import KnowledgeHandler
    from travel_agent.handlers.policy import PolicyHandler
    from travel_agent.handlers.template import TemplateHandler
    from travel_agent.handlers.weather import WeatherHandler

    handlers: list[Handler] = [
        FlightsHandler(),
        HotelsHandler(),
        WeatherHandler(),
        CurrencyHandler(),
        PolicyHandler(),
        KnowledgeHandler(),
        TemplateHandler(),
    ]
    return {h.name: h for h in handlers}
