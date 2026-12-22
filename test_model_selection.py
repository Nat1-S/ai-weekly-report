"""Model discovery, selection, fallback, and model-state tests (Anthropic fully mocked)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import anthropic
import httpx

import model_selection as ms
from model_selection import (
    ModelClient,
    ModelSelection,
    ModelSelectionError,
    classify_error,
    rank_candidates,
    select_model,
)

_NO_SLEEP = lambda _seconds: None  # noqa: E731


def _api_error(cls, status: int, message: str):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request)
    return cls(message, response=response, body={"type": "error", "error": {"message": message}})


def _connection_error():
    return anthropic.APIConnectionError(
        request=httpx.Request("GET", "https://api.anthropic.com/v1/models")
    )


def _model(
    model_id: str,
    *,
    line: str | None = "sonnet",
    lifecycle: str = "active",
    created: str = "2026-01-01T00:00:00Z",
    display: str | None = None,
    max_tokens: int | None = 128000,
    max_input: int | None = 1000000,
):
    return SimpleNamespace(
        id=model_id,
        display_name=display or model_id,
        line=line,
        lifecycle=lifecycle,
        created_at=created,
        max_tokens=max_tokens,
        max_input_tokens=max_input,
    )


def _raw_client(*pages):
    """Raw Anthropic client mock whose models.list returns the given pages in order (cycled)."""
    client = MagicMock()
    page_objs = []
    for index, data in enumerate(pages):
        has_more = index < len(pages) - 1
        page_objs.append(
            SimpleNamespace(data=list(data), has_more=has_more, last_id=f"cursor-{index}")
        )

    def list_models(**kwargs):
        after = kwargs.get("after_id")
        if after is None:
            return page_objs[0]
        return page_objs[int(after.split("-")[1]) + 1]

    client.models.list.side_effect = list_models
    return client


def _ok_response(input_tokens: int = 100, output_tokens: int = 50):
    return SimpleNamespace(
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
        content=[],
    )


CURRENT = [
    _model("claude-opus-5-6", line="opus", created="2026-12-01T00:00:00Z"),
    _model("claude-sonnet-5-6", created="2026-12-01T00:00:00Z"),
    _model("claude-haiku-5-5", line="haiku", created="2026-10-01T00:00:00Z"),
    _model("claude-sonnet-5-5", created="2026-09-01T00:00:00Z"),
    _model("claude-sonnet-4-6", created="2026-02-01T00:00:00Z", lifecycle="deprecated"),
]


class ConfigPatchMixin:
    def setUp(self) -> None:  # type: ignore[override]
        self._patches = [
            patch.object(ms.config, "ANTHROPIC_MODEL", ""),
            patch.object(ms.config, "ANTHROPIC_MODEL_STRICT", False),
            patch.object(ms.config, "ANTHROPIC_ALLOWED_LINES", ["sonnet"]),
            patch.object(ms.config, "ANTHROPIC_ALLOW_DEPRECATED", True),
            patch.object(ms.config, "ANTHROPIC_PRICING", {}),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self) -> None:  # type: ignore[override]
        for p in self._patches:
            p.stop()


class TestSelection(ConfigPatchMixin, unittest.TestCase):
    def test_selects_latest_active_sonnet_not_opus_or_haiku(self) -> None:
        selection = select_model(_raw_client(CURRENT), sleep=_NO_SLEEP)
        self.assertEqual(selection.model_id, "claude-sonnet-5-6")
        self.assertIn("automatic", selection.reason)
        self.assertEqual(
            [m.id for m in selection.candidates],
            ["claude-sonnet-5-6", "claude-sonnet-5-5", "claude-sonnet-4-6"],
        )

    def test_new_sonnet_release_is_picked_up_by_release_date_not_id(self) -> None:
        # Alphabetically "claude-sonnet-10" < "claude-sonnet-9"; release date must win.
        models = [
            _model("claude-sonnet-9", created="2027-01-01T00:00:00Z"),
            _model("claude-sonnet-10", created="2027-06-01T00:00:00Z"),
        ]
        self.assertEqual(select_model(_raw_client(models), sleep=_NO_SLEEP).model_id, "claude-sonnet-10")

    def test_active_preferred_over_newer_deprecated(self) -> None:
        models = [
            _model("claude-sonnet-new-dep", created="2027-01-01T00:00:00Z", lifecycle="deprecated"),
            _model("claude-sonnet-old-active", created="2026-01-01T00:00:00Z"),
        ]
        self.assertEqual(
            select_model(_raw_client(models), sleep=_NO_SLEEP).model_id, "claude-sonnet-old-active"
        )

    def test_excludes_preview_and_insufficient_limits(self) -> None:
        models = [
            _model("claude-sonnet-x-preview", created="2027-03-01T00:00:00Z"),
            _model("claude-sonnet-small-out", created="2027-02-01T00:00:00Z", max_tokens=4096),
            _model("claude-sonnet-small-ctx", created="2027-02-01T00:00:00Z", max_input=32000),
            _model("claude-sonnet-ok", created="2026-01-01T00:00:00Z"),
        ]
        self.assertEqual([m.id for m in rank_candidates([ms._to_lite(m, i) for i, m in enumerate(models)])], ["claude-sonnet-ok"])

    def test_paginates_model_list(self) -> None:
        client = _raw_client(
            [_model("claude-opus-5-6", line="opus")],
            [_model("claude-sonnet-5-6", created="2026-12-01T00:00:00Z")],
        )
        selection = select_model(client, sleep=_NO_SLEEP)
        self.assertEqual(selection.model_id, "claude-sonnet-5-6")
        self.assertEqual(client.models.list.call_count, 2)
        self.assertEqual(client.models.list.call_args_list[1].kwargs["after_id"], "cursor-0")

    def test_line_from_display_name_when_field_absent(self) -> None:
        raw = SimpleNamespace(
            id="claude-x", display_name="Claude Sonnet 9", created_at="2027-01-01T00:00:00Z",
            max_tokens=None, max_input_tokens=None,
        )
        self.assertEqual(select_model(_raw_client([raw]), sleep=_NO_SLEEP).model_id, "claude-x")

    def test_no_compatible_models(self) -> None:
        models = [_model("claude-opus-5-6", line="opus"), _model("claude-haiku-5-5", line="haiku")]
        with self.assertRaises(ModelSelectionError):
            select_model(_raw_client(models), sleep=_NO_SLEEP)

    def test_opus_only_when_explicitly_allowed(self) -> None:
        models = [_model("claude-opus-5-6", line="opus")]
        with patch.object(ms.config, "ANTHROPIC_ALLOWED_LINES", ["sonnet", "opus"]):
            self.assertEqual(select_model(_raw_client(models), sleep=_NO_SLEEP).model_id, "claude-opus-5-6")

    def test_configured_model_retired_falls_back_automatically(self) -> None:
        # Retired models are not returned by the default list (active + deprecated only).
        with patch.object(ms.config, "ANTHROPIC_MODEL", "claude-sonnet-4-5"):
            selection = select_model(_raw_client(CURRENT), sleep=_NO_SLEEP)
        self.assertEqual(selection.model_id, "claude-sonnet-5-6")
        self.assertIn("claude-sonnet-4-5 unavailable", selection.reason)

    def test_manual_override_used_when_available(self) -> None:
        with patch.object(ms.config, "ANTHROPIC_MODEL", "claude-sonnet-5-5"):
            selection = select_model(_raw_client(CURRENT), sleep=_NO_SLEEP)
        self.assertEqual(selection.model_id, "claude-sonnet-5-5")
        self.assertIn("manual override", selection.reason)

    def test_strict_pinning_unavailable_model_fails(self) -> None:
        with patch.object(ms.config, "ANTHROPIC_MODEL", "claude-sonnet-4-5"), patch.object(
            ms.config, "ANTHROPIC_MODEL_STRICT", True
        ):
            with self.assertRaises(ModelSelectionError):
                select_model(_raw_client(CURRENT), sleep=_NO_SLEEP)

    def test_discovery_failure_uses_last_successful_model(self) -> None:
        client = MagicMock()
        client.models.list.side_effect = _connection_error()
        selection = select_model(client, {"last_model": "claude-sonnet-5-5"}, sleep=_NO_SLEEP)
        self.assertEqual(selection.model_id, "claude-sonnet-5-5")
        self.assertFalse(selection.verified)
        # 1 attempt + bounded transient retries
        self.assertEqual(client.models.list.call_count, ms.config.ANTHROPIC_TRANSIENT_RETRIES + 1)

    def test_discovery_failure_without_fallback_fails(self) -> None:
        client = MagicMock()
        client.models.list.side_effect = _connection_error()
        with self.assertRaises(ModelSelectionError):
            select_model(client, {}, sleep=_NO_SLEEP)

    def test_discovery_auth_error_fails_without_retry(self) -> None:
        client = MagicMock()
        client.models.list.side_effect = _api_error(anthropic.AuthenticationError, 401, "invalid x-api-key")
        with self.assertRaises(ModelSelectionError):
            select_model(client, {"last_model": "claude-sonnet-5-5"}, sleep=_NO_SLEEP)
        self.assertEqual(client.models.list.call_count, 1)


class TestErrorClassification(unittest.TestCase):
    def test_classification(self) -> None:
        self.assertEqual(
            classify_error(_api_error(anthropic.NotFoundError, 404, "model: claude-sonnet-4-5")),
            ms.MODEL_UNAVAILABLE,
        )
        self.assertEqual(
            classify_error(_api_error(anthropic.AuthenticationError, 401, "bad key")), ms.AUTH
        )
        self.assertEqual(
            classify_error(_api_error(anthropic.RateLimitError, 429, "slow down")), ms.RATE_LIMIT
        )
        self.assertEqual(classify_error(_connection_error()), ms.TRANSIENT)
        self.assertEqual(
            classify_error(_api_error(anthropic.InternalServerError, 529, "overloaded")),
            ms.TRANSIENT,
        )
        self.assertEqual(
            classify_error(
                _api_error(
                    anthropic.BadRequestError,
                    400,
                    'tool_choice: type "tool" and "any" are not supported for this model.',
                )
            ),
            ms.TOOL_CHOICE_UNSUPPORTED,
        )
        self.assertEqual(
            classify_error(
                _api_error(anthropic.BadRequestError, 400, "Your credit balance is too low")
            ),
            ms.BILLING,
        )
        self.assertEqual(
            classify_error(_api_error(anthropic.BadRequestError, 400, "messages: field required")),
            ms.VALIDATION,
        )


class TestModelClientFallback(ConfigPatchMixin, unittest.TestCase):
    def _client(self, raw, model_id="claude-sonnet-5-6", strict=False, state=None):
        candidates = rank_candidates([ms._to_lite(m, i) for i, m in enumerate(CURRENT)])
        selection = ModelSelection(model_id=model_id, reason="test", candidates=candidates, strict=strict)
        return ModelClient(raw, selection, state=state, sleep=_NO_SLEEP)

    def _forced_call(self, client):
        return client.messages.create(
            model="ignored",
            max_tokens=8192,
            messages=[{"role": "user", "content": "x"}],
            tools=[{"name": "submit_weekly_report"}],
            tool_choice={"type": "tool", "name": "submit_weekly_report"},
        )

    def test_404_during_generation_switches_to_next_model(self) -> None:
        raw = _raw_client(CURRENT)
        raw.messages.create.side_effect = [
            _api_error(anthropic.NotFoundError, 404, "model: claude-sonnet-5-6"),
            _ok_response(),
        ]
        client = self._client(raw)

        self._forced_call(client)

        models_used = [c.kwargs["model"] for c in raw.messages.create.call_args_list]
        self.assertEqual(models_used, ["claude-sonnet-5-6", "claude-sonnet-5-5"])
        self.assertEqual(client.current_model, "claude-sonnet-5-5")
        self.assertEqual(len(client.fallback_events), 1)
        raw.models.list.assert_called()  # list refreshed before choosing

    def test_failed_models_are_not_retried_and_loop_is_bounded(self) -> None:
        raw = _raw_client(CURRENT)
        raw.messages.create.side_effect = _api_error(anthropic.NotFoundError, 404, "model gone")
        client = self._client(raw)

        with self.assertRaises(ModelSelectionError):
            self._forced_call(client)

        models_used = [c.kwargs["model"] for c in raw.messages.create.call_args_list]
        self.assertEqual(len(models_used), len(set(models_used)))
        self.assertLessEqual(len(models_used), ms.config.MAX_MODEL_FALLBACKS + 1)

    def test_strict_pinning_does_not_switch(self) -> None:
        raw = _raw_client(CURRENT)
        raw.messages.create.side_effect = _api_error(anthropic.NotFoundError, 404, "model gone")
        client = self._client(raw, model_id="claude-sonnet-5-5", strict=True)

        with self.assertRaises(ModelSelectionError):
            self._forced_call(client)
        self.assertEqual(raw.messages.create.call_count, 1)

    def test_auth_error_does_not_switch_model(self) -> None:
        raw = _raw_client(CURRENT)
        raw.messages.create.side_effect = _api_error(anthropic.AuthenticationError, 401, "bad key")
        client = self._client(raw)

        with self.assertRaises(anthropic.AuthenticationError):
            self._forced_call(client)
        self.assertEqual(raw.messages.create.call_count, 1)
        self.assertEqual(client.current_model, "claude-sonnet-5-6")

    def test_rate_limit_retries_same_model_with_backoff(self) -> None:
        raw = _raw_client(CURRENT)
        raw.messages.create.side_effect = [
            _api_error(anthropic.RateLimitError, 429, "rate limited"),
            _ok_response(),
        ]
        sleeps: list[float] = []
        candidates = rank_candidates([ms._to_lite(m, i) for i, m in enumerate(CURRENT)])
        client = ModelClient(
            raw,
            ModelSelection("claude-sonnet-5-6", "test", candidates),
            sleep=sleeps.append,
        )

        self._forced_call(client)

        models_used = [c.kwargs["model"] for c in raw.messages.create.call_args_list]
        self.assertEqual(models_used, ["claude-sonnet-5-6", "claude-sonnet-5-6"])
        self.assertEqual(len(sleeps), 1)
        self.assertEqual(client.fallback_events, [])

    def test_persistent_rate_limit_fails_after_bounded_retries(self) -> None:
        raw = _raw_client(CURRENT)
        raw.messages.create.side_effect = _api_error(anthropic.RateLimitError, 429, "rate limited")
        client = self._client(raw)

        with self.assertRaises(anthropic.RateLimitError):
            self._forced_call(client)
        self.assertEqual(
            raw.messages.create.call_count, ms.config.ANTHROPIC_TRANSIENT_RETRIES + 1
        )
        self.assertEqual(client.current_model, "claude-sonnet-5-6")

    def test_validation_error_does_not_switch_model(self) -> None:
        raw = _raw_client(CURRENT)
        raw.messages.create.side_effect = _api_error(anthropic.BadRequestError, 400, "messages: bad")
        client = self._client(raw)
        with self.assertRaises(anthropic.BadRequestError):
            self._forced_call(client)
        self.assertEqual(raw.messages.create.call_count, 1)

    def test_forced_tool_choice_unsupported_uses_auto_on_same_model(self) -> None:
        raw = _raw_client(CURRENT)
        raw.messages.create.side_effect = [
            _api_error(
                anthropic.BadRequestError,
                400,
                'tool_choice: type "tool" and "any" are not supported for this model.',
            ),
            _ok_response(),
        ]
        client = self._client(raw)

        self._forced_call(client)

        second = raw.messages.create.call_args_list[1].kwargs
        self.assertEqual(second["model"], "claude-sonnet-5-6")
        self.assertEqual(second["tool_choice"], {"type": "auto"})
        self.assertGreaterEqual(second["max_tokens"], ms.config.AUTO_TOOL_CHOICE_MAX_TOKENS)
        self.assertIn("claude-sonnet-5-6", client.auto_tool_choice_models)

    def test_persisted_tool_choice_knowledge_skips_failing_call(self) -> None:
        raw = _raw_client(CURRENT)
        raw.messages.create.return_value = _ok_response()
        client = self._client(raw, state={"forced_tool_choice_unsupported": ["claude-sonnet-5-6"]})

        self._forced_call(client)

        self.assertEqual(raw.messages.create.call_count, 1)
        self.assertEqual(raw.messages.create.call_args.kwargs["tool_choice"], {"type": "auto"})

    def test_usage_and_cost(self) -> None:
        raw = _raw_client(CURRENT)
        raw.messages.create.return_value = _ok_response(1_000_000, 100_000)
        client = self._client(raw)
        self._forced_call(client)
        self.assertIsNone(client.estimated_cost_usd())
        with patch.object(
            ms.config, "ANTHROPIC_PRICING", {"claude-sonnet-5-6": {"input": 2, "output": 10}}
        ):
            self.assertAlmostEqual(client.estimated_cost_usd(), 3.0)


class TestModelStateAndMain(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.state_path = str(Path(self.tmp.name) / "model_state.json")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _model_client(self, model_id: str) -> ModelClient:
        return ModelClient(MagicMock(), ModelSelection(model_id, "automatic: test"), sleep=_NO_SLEEP)

    @patch("main.send_admin_notice")
    def test_model_change_notifies_admin_and_persists(self, notice: MagicMock) -> None:
        import main

        with patch.object(main.config, "MODEL_STATE_PATH", self.state_path):
            main._record_model_success(
                {"last_model": "claude-sonnet-4-5"}, self._model_client("claude-sonnet-5-6")
            )
        notice.assert_called_once()
        self.assertIn("claude-sonnet-5-6", notice.call_args.args[0])
        saved = json.loads(Path(self.state_path).read_text())
        self.assertEqual(saved["last_model"], "claude-sonnet-5-6")

    @patch("main.send_admin_notice")
    def test_unchanged_model_does_not_notify(self, notice: MagicMock) -> None:
        import main

        with patch.object(main.config, "MODEL_STATE_PATH", self.state_path):
            main._record_model_success(
                {"last_model": "claude-sonnet-5-6"}, self._model_client("claude-sonnet-5-6")
            )
        notice.assert_not_called()

    @patch("main.send_email")
    @patch("main.send_error_email")
    @patch("main.scrape_all")
    @patch("main.create_model_client")
    def test_model_selection_failure_happens_before_scraping(
        self,
        create_client: MagicMock,
        scrape_all: MagicMock,
        send_error_email: MagicMock,
        send_email: MagicMock,
    ) -> None:
        import main

        create_client.side_effect = ModelSelectionError("No compatible model available")
        with patch.object(main.config, "MODEL_STATE_PATH", self.state_path):
            self.assertEqual(main.main(), 1)
        scrape_all.assert_not_called()
        send_email.assert_not_called()
        send_error_email.assert_called_once()
        self.assertIn("Model selection failed", send_error_email.call_args.args[0])

    @patch("main.send_report_to_admin")
    @patch("main.send_email")
    @patch("main.summarize")
    @patch("main.scrape_all")
    @patch("main.create_model_client", return_value=None)
    def test_admin_only_delivery_never_uses_production(
        self,
        _create_client: MagicMock,
        scrape_all: MagicMock,
        summarize: MagicMock,
        send_email: MagicMock,
        send_admin: MagicMock,
    ) -> None:
        import main
        from scraper import NewsItem, ScrapeResult

        scrape_all.return_value = ScrapeResult(items=[NewsItem("t", "https://x", "s")])
        with patch.object(main.config, "REPORT_DELIVERY", "admin_only"), patch.object(
            main.config, "MODEL_STATE_PATH", self.state_path
        ):
            self.assertEqual(main.main(), 0)
        send_email.assert_not_called()
        send_admin.assert_called_once()

    @patch("main.send_email")
    @patch("main.send_error_email")
    @patch("main.scrape_all")
    @patch("main.create_model_client")
    def test_invalid_delivery_mode_fails_closed(
        self,
        create_client: MagicMock,
        scrape_all: MagicMock,
        send_error_email: MagicMock,
        send_email: MagicMock,
    ) -> None:
        import main

        with patch.object(main.config, "REPORT_DELIVERY", "everyone"):
            self.assertEqual(main.main(), 1)
        create_client.assert_not_called()
        scrape_all.assert_not_called()
        send_email.assert_not_called()


if __name__ == "__main__":
    unittest.main()
