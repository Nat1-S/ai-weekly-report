"""Pipeline reliability and execution-mode tests (scraping, Claude and SMTP fully mocked)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import main
import report_store
from model_selection import ModelClient, ModelSelection
from scraper import NewsItem, ScrapeResult, SourceResult
from sender import EmailAuthError, EmailDeliveryUnknownError
from summarizer import ReportGenerationError
from test_email_delivery import _report


def _scrape(ok: int = 7, failed: int = 0) -> ScrapeResult:
    result = ScrapeResult(
        items=[NewsItem(f"title {i}", f"https://example.com/{i}", "src") for i in range(30)]
    )
    result.sources = [SourceResult(f"ok-{i}", "RSS", "success", 4) for i in range(ok)] + [
        SourceResult(f"bad-{i}", "RSS", "failed", 0, "Rate Limit") for i in range(failed)
    ]
    result.skipped = [("VentureBeat AI", "bot checkpoint")]
    return result


def _model_client() -> ModelClient:
    return ModelClient(
        MagicMock(), ModelSelection("claude-sonnet-5-6", "automatic: test"), sleep=lambda _s: None
    )


class PipelineTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.out_dir = root / "report_output"
        self.ledger = root / "delivery_log.json"
        self.state = root / "model_state.json"
        self.summary_file = root / "step_summary.md"
        self.patches = [
            patch.object(main.config, "REPORT_OUTPUT_DIR", str(self.out_dir)),
            patch.object(main.config, "RESEND_REPORT_PATH", str(self.out_dir)),
            patch.object(main.config, "DELIVERY_LEDGER_PATH", str(self.ledger)),
            patch.object(main.config, "MODEL_STATE_PATH", str(self.state)),
            patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(self.summary_file)}),
        ]
        for p in self.patches:
            p.start()
        self.mocks: dict[str, MagicMock] = {}
        for name, kwargs in {
            "create_model_client": {"side_effect": lambda state: _model_client()},
            "scrape_all": {"side_effect": lambda: _scrape()},
            "summarize": {"side_effect": lambda scrape, model_client=None: _report()},
            "send_email": {},
            "send_report_to_admin": {},
            "send_test_email": {},
            "send_error_email": {},
            "send_admin_notice": {},
            "smtp_config_problems": {"return_value": ([], [])},
        }.items():
            p = patch(f"main.{name}", **kwargs)
            self.patches.append(p)
            self.mocks[name] = p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def run_mode(self, mode: str) -> int:
        with patch.object(main.config, "REPORT_DELIVERY", mode):
            return main.main()

    def run_summary(self) -> dict:
        return json.loads((self.out_dir / "run_summary.json").read_text(encoding="utf-8"))


class TestExecutionModes(PipelineTestCase):
    def test_generate_only_saves_report_and_sends_nothing(self) -> None:
        self.assertEqual(self.run_mode("generate_only"), 0)
        for name in ("report.html", "report.json", "report.txt"):
            self.assertTrue((self.out_dir / name).exists(), name)
        for name in ("send_email", "send_report_to_admin", "send_test_email", "send_admin_notice"):
            self.mocks[name].assert_not_called()
        self.assertEqual(json.loads(self.state.read_text())["last_model"], "claude-sonnet-5-6")
        self.assertEqual(self.run_summary()["email"], "not attempted (generate_only)")

    def test_admin_only_never_uses_production(self) -> None:
        self.assertEqual(self.run_mode("admin_only"), 0)
        self.mocks["send_email"].assert_not_called()
        self.mocks["send_report_to_admin"].assert_called_once()
        self.assertTrue((self.out_dir / "report.html").exists())

    def test_production_sends_once_and_rerun_does_not_duplicate(self) -> None:
        self.assertEqual(self.run_mode("production"), 0)
        self.assertEqual(self.run_mode("production"), 0)
        self.mocks["send_email"].assert_called_once()
        self.assertIn("already delivered", self.run_summary()["email"])

    def test_email_test_skips_scraping_and_claude(self) -> None:
        self.assertEqual(self.run_mode("email_test"), 0)
        self.mocks["send_test_email"].assert_called_once()
        self.mocks["scrape_all"].assert_not_called()
        self.mocks["create_model_client"].assert_not_called()
        self.mocks["send_email"].assert_not_called()

    def test_email_test_failure_is_reported(self) -> None:
        self.mocks["send_test_email"].side_effect = EmailAuthError("535 rejected")
        self.assertEqual(self.run_mode("email_test"), 1)
        summary = self.run_summary()
        self.assertEqual(summary["outcome"], "failed")
        self.assertIn("FAILED", summary["email"])

    def test_resend_admin_uses_saved_report_without_regenerating(self) -> None:
        self.assertEqual(self.run_mode("generate_only"), 0)
        self.mocks["scrape_all"].reset_mock()
        self.mocks["create_model_client"].reset_mock()
        self.mocks["summarize"].reset_mock()

        self.assertEqual(self.run_mode("resend_admin"), 0)

        self.mocks["scrape_all"].assert_not_called()
        self.mocks["create_model_client"].assert_not_called()
        self.mocks["summarize"].assert_not_called()
        self.mocks["send_email"].assert_not_called()
        resent = self.mocks["send_report_to_admin"].call_args.args[0]
        self.assertEqual(resent, _report())

    def test_resend_admin_without_saved_report_fails(self) -> None:
        self.assertEqual(self.run_mode("resend_admin"), 1)
        self.mocks["send_report_to_admin"].assert_not_called()

    def test_resend_admin_refuses_tampered_invalid_report(self) -> None:
        self.assertEqual(self.run_mode("generate_only"), 0)
        path = self.out_dir / "report.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["report"]["models_research"] = []
        path.write_text(json.dumps(payload), encoding="utf-8")

        self.assertEqual(self.run_mode("resend_admin"), 1)
        self.mocks["send_report_to_admin"].assert_not_called()

    def test_invalid_mode_does_nothing(self) -> None:
        self.assertEqual(self.run_mode("everyone"), 1)
        self.mocks["scrape_all"].assert_not_called()
        self.mocks["send_email"].assert_not_called()


class TestDeliveryFailureHandling(PipelineTestCase):
    def test_report_and_model_state_preserved_when_email_fails(self) -> None:
        self.state.write_text(json.dumps({"last_model": "claude-sonnet-4-5"}))
        self.mocks["send_email"].side_effect = EmailAuthError("535 rejected")

        self.assertEqual(self.run_mode("production"), 1)

        self.assertTrue((self.out_dir / "report.html").exists())
        self.assertTrue((self.out_dir / "report.json").exists())
        self.assertEqual(json.loads(self.state.read_text())["last_model"], "claude-sonnet-5-6")
        self.assertFalse(self.ledger.exists())
        summary = self.run_summary()
        self.assertEqual(summary["outcome"], "failed")
        self.assertIn("FAILED", summary["email"])
        self.assertEqual(summary["validation"], "passed")
        # The model-change notice is not sent through a delivery path that just failed.
        self.mocks["send_admin_notice"].assert_not_called()

    def test_connection_lost_during_data_blocks_rerun_duplicates(self) -> None:
        self.mocks["send_email"].side_effect = EmailDeliveryUnknownError("lost during DATA")
        self.assertEqual(self.run_mode("production"), 1)
        self.mocks["send_email"].side_effect = None

        self.assertEqual(self.run_mode("production"), 0)
        self.assertEqual(self.mocks["send_email"].call_count, 1)

    def test_job_summary_written(self) -> None:
        self.assertEqual(self.run_mode("admin_only"), 0)
        text = self.summary_file.read_text(encoding="utf-8")
        for expected in (
            "`admin_only`",
            "claude-sonnet-5-6",
            "Email delivery",
            "Report validation",
            "Skipped sources",
            "Duration",
        ):
            self.assertIn(expected, text)


class TestSourceCoverage(PipelineTestCase):
    def test_partial_source_failures_still_deliver_with_degraded_flag(self) -> None:
        self.mocks["scrape_all"].side_effect = lambda: _scrape(ok=5, failed=3)
        self.assertEqual(self.run_mode("admin_only"), 0)
        self.mocks["send_report_to_admin"].assert_called_once()
        summary = self.run_summary()
        self.assertEqual(summary["outcome"], "degraded")
        self.assertEqual(len(summary["sources_failed"]), 3)

    def test_insufficient_coverage_blocks_report(self) -> None:
        self.mocks["scrape_all"].side_effect = lambda: _scrape(ok=2, failed=6)
        self.assertEqual(self.run_mode("production"), 1)
        self.mocks["summarize"].assert_not_called()
        self.mocks["send_email"].assert_not_called()
        self.mocks["send_error_email"].assert_called_once()
        self.assertIn("Insufficient source coverage", self.run_summary()["failure_reason"])

    def test_validation_failure_saves_nothing_and_sends_nothing(self) -> None:
        def fail(scrape, model_client=None):
            raise ReportGenerationError("invalid", invalid_sections=["models_research"])

        self.mocks["summarize"].side_effect = fail
        self.assertEqual(self.run_mode("production"), 1)
        self.assertFalse((self.out_dir / "report.json").exists())
        self.mocks["send_email"].assert_not_called()
        self.assertIn("failed", self.run_summary()["validation"])


class TestReportStore(unittest.TestCase):
    def test_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report_store.save_report(_report(), tmp, model="claude-sonnet-5-6")
            self.assertEqual(report_store.load_report(tmp), _report())
            html = (Path(tmp) / "report.html").read_text(encoding="utf-8")
            self.assertIn('dir="rtl"', html)

    def test_refuses_to_save_invalid_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                report_store.save_report(_report(models_research=[]), tmp)
            self.assertFalse((Path(tmp) / "report.json").exists())


class TestSourceFixes(unittest.TestCase):
    def test_arxiv_query_uses_spaces_not_literal_plus(self) -> None:
        import scraper

        client = MagicMock()
        client.fetch.return_value = MagicMock(
            content=b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>', status_code=200
        )
        result = ScrapeResult()
        with patch("scraper.get_http_client", return_value=client):
            scraper.fetch_arxiv(result, set(), scraper._since_cutoff())
        query = client.fetch.call_args.kwargs["params"]["search_query"]
        self.assertNotIn("+", query)
        self.assertIn(" OR ", query)
        self.assertEqual(result.sources[0].failure_reason, "No items in lookback window")

    def test_reddit_and_x_skipped_without_configuration(self) -> None:
        import scraper

        result = ScrapeResult()
        with patch.object(scraper.config, "REDDIT_CLIENT_ID", ""), patch.object(
            scraper.config, "X_SOURCES_ENABLED", False
        ), patch("scraper.get_http_client") as client:
            scraper.fetch_reddit(result, set(), scraper._since_cutoff())
            scraper.fetch_twitter_profiles(result, set(), scraper._since_cutoff())
        client.return_value.fetch.assert_not_called()
        self.assertEqual(result.sources, [])
        self.assertEqual(len(result.skipped), 6)

    def test_reddit_official_api_parses_listing(self) -> None:
        import time

        import scraper

        listing = {
            "data": {
                "children": [
                    {"data": {"title": "New model", "permalink": "/r/x/1", "created_utc": time.time(),
                              "selftext": "details", "score": 10}},
                    {"data": {"title": "Pinned", "stickied": True, "created_utc": time.time()}},
                ]
            }
        }
        client = MagicMock()
        client.fetch.return_value = MagicMock(json=lambda: listing, raise_for_status=lambda: None)
        result = ScrapeResult()
        with patch.object(scraper.config, "REDDIT_CLIENT_ID", "id"), patch.object(
            scraper.config, "REDDIT_CLIENT_SECRET", "secret"
        ), patch.object(scraper.config, "REDDIT_SUBREDDITS", ("MachineLearning",)), patch(
            "scraper._reddit_token", return_value="tok"
        ), patch("scraper.get_http_client", return_value=client):
            scraper.fetch_reddit(result, set(), scraper._since_cutoff())
        self.assertEqual([i.title for i in result.items], ["New model"])
        headers = client.fetch.call_args.kwargs["extra_headers"]
        self.assertEqual(headers["Authorization"], "Bearer tok")


if __name__ == "__main__":
    unittest.main()
