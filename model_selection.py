"""Runtime Claude model discovery, selection, fallback, and usage tracking.

All Anthropic Messages calls go through ModelClient so model retirement,
compatibility errors, and transient failures are handled in one place.
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import anthropic

import config

log = logging.getLogger(__name__)

# Error kinds returned by classify_error()
MODEL_UNAVAILABLE = "model_unavailable"
TOOL_CHOICE_UNSUPPORTED = "tool_choice_unsupported"
TRANSIENT = "transient"
RATE_LIMIT = "rate_limit"
AUTH = "auth"
BILLING = "billing"
VALIDATION = "validation"
OTHER = "other"

_LIFECYCLE_RANK = {"active": 0, "deprecated": 1}
_PREVIEW_MARKERS = ("preview", "experimental")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MISSING = object()


class ModelSelectionError(RuntimeError):
    """No usable model could be selected (or strict pinning forbids fallback)."""


@dataclass
class ModelInfoLite:
    id: str
    display_name: str
    line: str | None
    lifecycle: str
    created_at: datetime
    max_input_tokens: int | None
    max_tokens: int | None
    api_order: int = 0


@dataclass
class ModelSelection:
    model_id: str
    reason: str
    candidates: list[ModelInfoLite] = field(default_factory=list)
    strict: bool = False
    verified: bool = True


# --------------------------------------------------------------------------- #
# Error classification
# --------------------------------------------------------------------------- #


def _error_text(exc: BaseException) -> str:
    parts = [str(exc)]
    body = getattr(exc, "body", None)
    if body:
        parts.append(json.dumps(body, default=str) if not isinstance(body, str) else body)
    return " ".join(parts).lower()


def classify_error(exc: BaseException) -> str:
    """Map an Anthropic SDK exception to a handling category."""
    text = _error_text(exc)

    if isinstance(exc, anthropic.AuthenticationError):
        return AUTH
    if isinstance(exc, anthropic.PermissionDeniedError):
        return MODEL_UNAVAILABLE if "model" in text else AUTH
    if isinstance(exc, anthropic.NotFoundError):
        return MODEL_UNAVAILABLE
    if isinstance(exc, anthropic.RateLimitError):
        return RATE_LIMIT
    if isinstance(exc, (anthropic.APITimeoutError, anthropic.APIConnectionError)):
        return TRANSIENT
    if isinstance(exc, anthropic.InternalServerError):
        return TRANSIENT
    if isinstance(exc, anthropic.BadRequestError):
        if "tool_choice" in text and "not supported" in text:
            return TOOL_CHOICE_UNSUPPORTED
        if "credit balance" in text or "billing" in text:
            return BILLING
        if "model" in text and any(
            marker in text
            for marker in (
                "retired",
                "deprecated",
                "not supported",
                "does not support",
                "not available",
                "invalid model",
                "unknown model",
            )
        ):
            return MODEL_UNAVAILABLE
        return VALIDATION
    if isinstance(exc, anthropic.APIStatusError):
        status = getattr(exc, "status_code", None)
        if status in (408, 409, 529) or (isinstance(status, int) and status >= 500):
            return TRANSIENT
        return OTHER
    return OTHER


def _retry_after_seconds(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    try:
        value = headers.get("retry-after")
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _backoff_seconds(attempt: int, exc: BaseException | None = None) -> float:
    base = config.ANTHROPIC_RETRY_BASE_SECONDS * (2**attempt)
    hinted = _retry_after_seconds(exc) if exc is not None else None
    delay = max(base, hinted or 0.0)
    return min(delay, config.ANTHROPIC_RETRY_MAX_SECONDS) + random.uniform(0, 0.5)


# --------------------------------------------------------------------------- #
# Discovery and ranking
# --------------------------------------------------------------------------- #


def _parse_created_at(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            return _EPOCH
    return _EPOCH


def _model_line(raw: Any) -> str | None:
    line = getattr(raw, "line", _MISSING)
    if line is not _MISSING:
        return str(line).lower() if line else None
    # Older SDK/API responses without `line`: use the human-readable display name.
    words = str(getattr(raw, "display_name", "") or "").lower().split()
    for candidate in ("sonnet", "opus", "haiku", "fable", "mythos"):
        if candidate in words:
            return candidate
    return None


def _to_lite(raw: Any, order: int) -> ModelInfoLite:
    lifecycle = getattr(raw, "lifecycle", None) or "active"
    return ModelInfoLite(
        id=str(getattr(raw, "id")),
        display_name=str(getattr(raw, "display_name", "") or ""),
        line=_model_line(raw),
        lifecycle=str(lifecycle).lower(),
        created_at=_parse_created_at(getattr(raw, "created_at", None)),
        max_input_tokens=getattr(raw, "max_input_tokens", None),
        max_tokens=getattr(raw, "max_tokens", None),
        api_order=order,
    )


def discover_models(
    raw_client: Any, sleep: Callable[[float], None] = time.sleep
) -> list[ModelInfoLite]:
    """List models visible to this API key (all pages), with bounded retries."""
    attempt = 0
    while True:
        try:
            collected: list[Any] = []
            after_id: str | None = None
            for _ in range(config.ANTHROPIC_MODELS_MAX_PAGES):
                params: dict[str, Any] = {"limit": 100}
                if after_id:
                    params["after_id"] = after_id
                page = raw_client.models.list(**params)
                collected.extend(list(getattr(page, "data", None) or []))
                last_id = getattr(page, "last_id", None)
                if not getattr(page, "has_more", False) or not last_id:
                    break
                after_id = last_id
            models = [_to_lite(raw, index) for index, raw in enumerate(collected)]
            log.info("Model discovery: %d models visible to this API key", len(models))
            return models
        except Exception as exc:
            kind = classify_error(exc)
            if kind == AUTH:
                raise ModelSelectionError(
                    f"Anthropic authentication failed during model discovery: {exc}"
                ) from exc
            if kind in (TRANSIENT, RATE_LIMIT) and attempt < config.ANTHROPIC_TRANSIENT_RETRIES:
                delay = _backoff_seconds(attempt, exc)
                attempt += 1
                log.warning(
                    "Model discovery transient error (%s); retry %d in %.1fs",
                    kind,
                    attempt,
                    delay,
                )
                sleep(delay)
                continue
            raise


def _is_preview(model: ModelInfoLite) -> bool:
    text = f"{model.id} {model.display_name}".lower()
    return any(marker in text for marker in _PREVIEW_MARKERS)


def rank_candidates(models: list[ModelInfoLite]) -> list[ModelInfoLite]:
    """Filter by policy/compatibility and order best-first (newest active release first)."""
    allowed_lines = config.ANTHROPIC_ALLOWED_LINES
    eligible: list[ModelInfoLite] = []
    for model in models:
        skip_reason = None
        if model.line not in allowed_lines:
            skip_reason = f"line={model.line} not in allowed {allowed_lines}"
        elif model.lifecycle not in _LIFECYCLE_RANK:
            skip_reason = f"lifecycle={model.lifecycle}"
        elif model.lifecycle == "deprecated" and not config.ANTHROPIC_ALLOW_DEPRECATED:
            skip_reason = "deprecated models disabled"
        elif _is_preview(model):
            skip_reason = "preview/experimental"
        elif model.max_tokens is not None and model.max_tokens < config.MODEL_MIN_OUTPUT_TOKENS:
            skip_reason = f"max_tokens {model.max_tokens} < {config.MODEL_MIN_OUTPUT_TOKENS}"
        elif (
            model.max_input_tokens is not None
            and model.max_input_tokens < config.MODEL_MIN_CONTEXT_TOKENS
        ):
            skip_reason = (
                f"max_input_tokens {model.max_input_tokens} < {config.MODEL_MIN_CONTEXT_TOKENS}"
            )
        if skip_reason:
            log.debug("Model %s excluded: %s", model.id, skip_reason)
            continue
        eligible.append(model)

    eligible.sort(
        key=lambda m: (
            _LIFECYCLE_RANK[m.lifecycle],
            allowed_lines.index(m.line) if m.line in allowed_lines else 99,
            -m.created_at.timestamp(),
            m.api_order,
        )
    )
    return eligible


def _describe(model: ModelInfoLite) -> str:
    return (
        f"{model.id} ({model.display_name or 'n/a'}, line={model.line}, "
        f"lifecycle={model.lifecycle}, released={model.created_at.date().isoformat()})"
    )


def select_model(
    raw_client: Any,
    state: dict[str, Any] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> ModelSelection:
    """Resolve the model to use for this run (before any scraping/generation)."""
    state = state or {}
    override = config.ANTHROPIC_MODEL
    strict = config.ANTHROPIC_MODEL_STRICT

    if strict and not override:
        raise ModelSelectionError("ANTHROPIC_MODEL_STRICT is enabled but ANTHROPIC_MODEL is empty")

    try:
        models = discover_models(raw_client, sleep=sleep)
    except ModelSelectionError:
        raise
    except Exception as exc:
        log.error("Model discovery failed: %s", exc)
        fallback = override or state.get("last_model")
        if not fallback:
            raise ModelSelectionError(
                f"Model discovery failed and no override/last successful model is known: {exc}"
            ) from exc
        source = "manual override" if override else "last successful model"
        selection = ModelSelection(
            model_id=fallback,
            reason=f"model discovery failed ({type(exc).__name__}); using {source} unverified",
            strict=strict,
            verified=False,
        )
        _log_selection(selection)
        return selection

    candidates = rank_candidates(models)
    log.info(
        "Candidate models (best first): %s",
        "; ".join(_describe(m) for m in candidates) or "(none)",
    )
    by_id = {m.id: m for m in models}

    prefix = ""
    if override:
        info = by_id.get(override)
        if info is not None and info.lifecycle != "retired":
            selection = ModelSelection(
                model_id=override,
                reason="manual override ANTHROPIC_MODEL (verified available)",
                candidates=candidates,
                strict=strict,
            )
            _log_selection(selection)
            return selection
        if strict:
            raise ModelSelectionError(
                f"ANTHROPIC_MODEL={override} is not available to this API key and "
                "ANTHROPIC_MODEL_STRICT is enabled"
            )
        log.warning("ANTHROPIC_MODEL=%s is not available; falling back to automatic selection", override)
        prefix = f"manual override {override} unavailable; "

    if not candidates:
        raise ModelSelectionError(
            "No compatible model available for allowed lines "
            f"{config.ANTHROPIC_ALLOWED_LINES} ({len(models)} models visible)"
        )

    chosen = candidates[0]
    selection = ModelSelection(
        model_id=chosen.id,
        reason=(
            f"{prefix}automatic: newest {chosen.lifecycle} {chosen.line} model by release date "
            f"({chosen.created_at.date().isoformat()})"
        ),
        candidates=candidates,
        strict=False,
    )
    _log_selection(selection)
    return selection


def _log_selection(selection: ModelSelection) -> None:
    log.info("Selected model: %s", selection.model_id)
    log.info("Model selection reason: %s", selection.reason)


# --------------------------------------------------------------------------- #
# Central client with fallback
# --------------------------------------------------------------------------- #


class ModelClient:
    """Drop-in for `client.messages.create` that owns model choice and fallback."""

    def __init__(
        self,
        raw_client: Any,
        selection: ModelSelection,
        *,
        state: dict[str, Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._raw = raw_client
        self._sleep = sleep
        self.selection = selection
        self.current_model = selection.model_id
        self.messages = self
        self.fallback_events: list[str] = []
        self.usage: dict[str, dict[str, int]] = {}
        self._failed: set[str] = set()
        self._switches = 0
        self._candidates = list(selection.candidates)
        self._info = {m.id: m for m in self._candidates}
        self.auto_tool_choice_models: set[str] = set(
            (state or {}).get("forced_tool_choice_unsupported", [])
        )

    # -- request adaptation -------------------------------------------------
    def _adapt_request(self, model: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        request = dict(kwargs)
        request["model"] = model
        tool_choice = request.get("tool_choice")
        if (
            model in self.auto_tool_choice_models
            and isinstance(tool_choice, dict)
            and tool_choice.get("type") in ("tool", "any")
        ):
            request["tool_choice"] = {"type": "auto"}
            request["max_tokens"] = max(
                int(request.get("max_tokens") or 0), config.AUTO_TOOL_CHOICE_MAX_TOKENS
            )
        info = self._info.get(model)
        if info is not None and info.max_tokens and request.get("max_tokens"):
            request["max_tokens"] = min(int(request["max_tokens"]), int(info.max_tokens))
        return request

    @staticmethod
    def _is_forced(kwargs: dict[str, Any]) -> bool:
        tool_choice = kwargs.get("tool_choice")
        return isinstance(tool_choice, dict) and tool_choice.get("type") in ("tool", "any")

    # -- main entry point ---------------------------------------------------
    def create(self, **kwargs: Any) -> Any:
        transient_attempt = 0
        while True:
            model = self.current_model
            request = self._adapt_request(model, kwargs)
            try:
                response = self._raw.messages.create(**request)
            except Exception as exc:
                kind = classify_error(exc)
                if (
                    kind == TOOL_CHOICE_UNSUPPORTED
                    and self._is_forced(kwargs)
                    and model not in self.auto_tool_choice_models
                ):
                    self.auto_tool_choice_models.add(model)
                    self._event(
                        f"{model}: forced tool_choice unsupported; switching to tool_choice=auto"
                    )
                    continue
                if kind in (TRANSIENT, RATE_LIMIT) and (
                    transient_attempt < config.ANTHROPIC_TRANSIENT_RETRIES
                ):
                    delay = _backoff_seconds(transient_attempt, exc)
                    transient_attempt += 1
                    log.warning(
                        "Anthropic %s error on %s; retry %d/%d in %.1fs",
                        kind,
                        model,
                        transient_attempt,
                        config.ANTHROPIC_TRANSIENT_RETRIES,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                if kind == MODEL_UNAVAILABLE:
                    self._switch_model(model, exc)
                    transient_attempt = 0
                    continue
                if kind in (AUTH, BILLING):
                    log.error("Anthropic %s error (no model switch): %s", kind, exc)
                raise
            self._record_usage(model, response)
            return response

    def _event(self, message: str) -> None:
        self.fallback_events.append(message)
        log.warning("Model fallback: %s", message)

    def _switch_model(self, failed_model: str, exc: BaseException) -> None:
        self._failed.add(failed_model)
        if self.selection.strict:
            raise ModelSelectionError(
                f"Pinned model {failed_model} is unavailable and ANTHROPIC_MODEL_STRICT "
                f"is enabled: {exc}"
            ) from exc
        if self._switches >= config.MAX_MODEL_FALLBACKS:
            raise ModelSelectionError(
                f"Model fallback limit ({config.MAX_MODEL_FALLBACKS}) reached; "
                f"last failure on {failed_model}: {exc}"
            ) from exc

        try:
            refreshed = rank_candidates(discover_models(self._raw, sleep=self._sleep))
            if refreshed:
                self._candidates = refreshed
                self._info.update({m.id: m for m in refreshed})
        except Exception as refresh_exc:
            log.warning("Model list refresh failed during fallback: %s", refresh_exc)

        for candidate in self._candidates:
            if candidate.id not in self._failed:
                self._switches += 1
                self._event(
                    f"{failed_model} unavailable ({type(exc).__name__}); "
                    f"switching to {_describe(candidate)}"
                )
                self.current_model = candidate.id
                return
        raise ModelSelectionError(
            f"No compatible fallback model available after failures on: "
            f"{', '.join(sorted(self._failed))}"
        ) from exc

    # -- usage / cost -------------------------------------------------------
    def _record_usage(self, model: str, response: Any) -> None:
        usage = getattr(response, "usage", None)
        bucket = self.usage.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        bucket["calls"] += 1
        for key in ("input_tokens", "output_tokens"):
            value = getattr(usage, key, None)
            if isinstance(value, int):
                bucket[key] += value

    def estimated_cost_usd(self) -> float | None:
        pricing = config.ANTHROPIC_PRICING
        if not self.usage:
            return 0.0
        total = 0.0
        for model, bucket in self.usage.items():
            price = pricing.get(model)
            if not price:
                return None
            total += bucket["input_tokens"] / 1_000_000 * float(price["input"])
            total += bucket["output_tokens"] / 1_000_000 * float(price["output"])
        return total

    def log_summary(self) -> None:
        total_in = sum(b["input_tokens"] for b in self.usage.values())
        total_out = sum(b["output_tokens"] for b in self.usage.values())
        calls = sum(b["calls"] for b in self.usage.values())
        log.info("Final model used: %s", self.current_model)
        log.info(
            "Fallback attempts: %s",
            " | ".join(self.fallback_events) if self.fallback_events else "none",
        )
        log.info(
            "Token usage: calls=%d input_tokens=%d output_tokens=%d per_model=%s",
            calls,
            total_in,
            total_out,
            json.dumps(self.usage, sort_keys=True),
        )
        cost = self.estimated_cost_usd()
        if cost is None:
            log.info("Estimated API cost: unavailable (no ANTHROPIC_PRICING_JSON entry for model used)")
        else:
            log.info("Estimated API cost: $%.4f (from ANTHROPIC_PRICING_JSON)", cost)


# --------------------------------------------------------------------------- #
# State persistence (last successful model)
# --------------------------------------------------------------------------- #


def load_model_state(path: str | Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        log.warning("Could not read model state %s: %s", path, exc)
        return {}


def save_model_state(path: str | Path, state: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def updated_state(previous: dict[str, Any], client: ModelClient) -> dict[str, Any]:
    known_auto = set(previous.get("forced_tool_choice_unsupported", []))
    known_auto.update(client.auto_tool_choice_models)
    return {
        "last_model": client.current_model,
        "selection_reason": client.selection.reason,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "forced_tool_choice_unsupported": sorted(known_auto),
    }
