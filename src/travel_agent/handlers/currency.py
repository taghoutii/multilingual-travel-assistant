"""Currency handler: ExchangeRate-API v6 pair conversion (`/pair/{from}/{to}/{amount}`).

Any ISO 4217 code the API supports is accepted (not limited to the catalog). An unknown code ->
`unavailable`; the same currency on both sides -> rate 1 without a call.
"""

from __future__ import annotations

from typing import Any

from travel_agent.core.config import get_settings
from travel_agent.core.schemas import HandlerResult
from travel_agent.handlers.base import HandlerContext, HandlerError, get_json, result
from travel_agent.normalization.normalize import NormalizedRequest

SOURCE = "exchangerate-api"


class UnsupportedCurrencyError(ValueError):
    """The rate service does not know one of the codes."""


async def convert(ctx: HandlerContext, base: str, target: str, amount: float) -> dict[str, Any]:
    """Convert `amount`; raises HandlerError, or UnsupportedCurrencyError for unknown codes."""
    if base == target:
        return {"rate": 1.0, "converted_amount": amount, "updated": None}
    service = get_settings().services["exchangerate"]
    key = ctx.secrets.get(service.api_key_env)
    if not key:
        raise HandlerError(f"{service.api_key_env} is not set")
    url = f"{service.base_url}/{key}/pair/{base}/{target}/{amount:g}"
    status, body = await get_json(ctx.http, url, timeout_s=ctx.timeout_s, retries=ctx.retries)
    if isinstance(body, dict) and body.get("result") == "success":
        return {
            "rate": body["conversion_rate"],
            "converted_amount": round(float(body["conversion_result"]), 2),
            "updated": body.get("time_last_update_utc"),
        }
    error_type = body.get("error-type") if isinstance(body, dict) else None
    if error_type == "unsupported-code":
        raise UnsupportedCurrencyError(f"{base}/{target}")
    raise HandlerError(f"exchangerate-api HTTP {status}: {error_type}")


class CurrencyHandler:
    name = "currency"

    async def handle(self, req: NormalizedRequest, ctx: HandlerContext) -> HandlerResult:
        base, target = req.currency_from, req.currency_to
        if base is None or target is None:
            raise HandlerError("currency_exchange needs two currencies")
        amount = req.amount if req.amount is not None else 1.0
        data: dict[str, Any] = {"from": base, "to": target, "amount": amount}
        try:
            data.update(await convert(ctx, base, target, amount))
        except UnsupportedCurrencyError:
            data["reason"] = "currency_code_not_supported_by_the_rate_service"
            return result(req, "unavailable", data, SOURCE)
        return result(req, "ok", data, SOURCE)
