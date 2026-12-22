"""SMTP delivery reliability tests (smtplib fully mocked; no real emails)."""

from __future__ import annotations

import smtplib
import unittest
from unittest.mock import MagicMock, patch

import sender
from summarizer import (
    BusinessItem,
    ProductItem,
    ReportContent,
    ResearchItem,
    ScrapeStatusSummary,
    TechnicalCorner,
)


def _server() -> MagicMock:
    server = MagicMock()
    server.mail.return_value = (250, b"ok")
    server.rcpt.return_value = (250, b"ok")
    server.data.return_value = (250, b"ok")
    return server


def _report(**overrides) -> ReportContent:
    base = dict(
        report_date="22 December 2026",
        period_display="16.12.2026 - 22.12.2026",
        period_start="2026-12-16",
        period_end="2026-12-22",
        executive_summary=["אחת", "שתיים", "שלוש"],
        models_research=[ResearchItem("Model", "summary", "why")],
        products_tools=[ProductItem("Tool", "summary", "relevance")],
        business_market=[BusinessItem("Deal", "summary", "why")],
        technical_corner=TechnicalCorner("RAG", "הסבר"),
        pm_takeaways=["one", "two"],
        sources=[],
        scrape_status=ScrapeStatusSummary(10, 8, 2, 80, 50),
        items_collected=50,
    )
    base.update(overrides)
    return ReportContent(**base)  # type: ignore[arg-type]


class SmtpTestCase(unittest.TestCase):
    def setUp(self) -> None:
        sender._DELIVERED_MESSAGE_IDS.clear()
        sender._SMTP_UNAVAILABLE_REASON = None
        self.patches = [
            patch.object(sender.config, "GMAIL_USER", "sender@example.com"),
            patch.object(sender.config, "GMAIL_APP_PASSWORD", "abcdefghijklmnop"),
            patch.object(sender.config, "ADMIN_EMAIL", "admin@example.com"),
            patch.object(sender.config, "EMAIL_RECIPIENT", "a@example.com,b@example.com"),
            patch.object(sender.config, "SMTP_MAX_ATTEMPTS", 3),
            patch.object(sender, "_sleep", lambda _s: None),
        ]
        for p in self.patches:
            p.start()
        self.ssl_patch = patch("sender.smtplib.SMTP_SSL")
        self.plain_patch = patch("sender.smtplib.SMTP")
        self.smtp_ssl = self.ssl_patch.start()
        self.smtp_plain = self.plain_patch.start()

    def tearDown(self) -> None:
        self.ssl_patch.stop()
        self.plain_patch.stop()
        for p in self.patches:
            p.stop()


class TestSmtpReliability(SmtpTestCase):
    def test_connection_closed_then_starttls_fallback_delivers_once(self) -> None:
        self.smtp_ssl.side_effect = smtplib.SMTPServerDisconnected(
            "Connection unexpectedly closed"
        )
        server = _server()
        self.smtp_plain.return_value = server

        sender.send_admin_notice("subject", "body")

        server.starttls.assert_called_once()
        server.data.assert_called_once()
        self.assertEqual(self.smtp_plain.call_args.args[1], 587)

    def test_disconnect_during_login_is_retried(self) -> None:
        flaky = _server()
        flaky.auth.side_effect = smtplib.SMTPServerDisconnected("Connection unexpectedly closed")
        good = _server()
        self.smtp_ssl.side_effect = [flaky, good]
        self.smtp_plain.return_value = flaky  # attempt 2 (587) also flaky

        sender.send_admin_notice("subject", "body")

        good.data.assert_called_once()
        flaky.data.assert_not_called()

    def test_authentication_failure_is_not_retried(self) -> None:
        server = _server()
        server.auth.side_effect = smtplib.SMTPAuthenticationError(
            535, b"5.7.8 Username and Password not accepted. For more information, go to\n5.7.8 x"
        )
        self.smtp_ssl.return_value = server

        with self.assertRaises(sender.EmailAuthError) as ctx:
            sender.send_admin_notice("subject", "body")

        self.assertEqual(self.smtp_ssl.call_count, 1)
        self.smtp_plain.assert_not_called()
        self.assertIn("535 5.7.8 Username and Password not accepted", str(ctx.exception))
        self.assertIn("apppasswords", str(ctx.exception))
        self.assertNotIn("abcdefghijklmnop", str(ctx.exception))

    def test_uses_single_auth_plain_mechanism_with_spaces_removed(self) -> None:
        # smtplib.login() would fall through to AUTH LOGIN after Gmail closes the socket,
        # masking the real 535 as "Connection unexpectedly closed".
        server = _server()
        self.smtp_ssl.return_value = server
        with patch.object(sender.config, "GMAIL_APP_PASSWORD", "abcd efgh\u00a0ijkl mnop\n"):
            sender.send_admin_notice("subject", "body")
        server.login.assert_not_called()
        server.auth.assert_called_once()
        self.assertEqual(server.auth.call_args.args[0], "PLAIN")
        self.assertEqual(server.password, "abcdefghijklmnop")

    def test_broken_channel_is_not_retried_for_followup_notifications(self) -> None:
        server = _server()
        server.auth.side_effect = smtplib.SMTPAuthenticationError(535, b"5.7.8 rejected")
        self.smtp_ssl.return_value = server
        with self.assertRaises(sender.EmailAuthError):
            sender.send_admin_notice("report", "body")
        with self.assertRaises(sender.EmailChannelUnavailableError):
            sender.send_error_email("failure notice")
        self.assertEqual(self.smtp_ssl.call_count, 1)

    def test_missing_credentials_fail_before_connecting(self) -> None:
        with patch.object(sender.config, "GMAIL_APP_PASSWORD", ""):
            with self.assertRaises(sender.EmailConfigError):
                sender.send_test_email()
        with patch.object(sender.config, "GMAIL_USER", "not-an-email"):
            with self.assertRaises(sender.EmailConfigError):
                sender.send_test_email()
        self.smtp_ssl.assert_not_called()

    def test_config_problems_never_echo_secret_values(self) -> None:
        with patch.object(sender.config, "GMAIL_APP_PASSWORD", "secretvalue123"):
            errors, warnings = sender.smtp_config_problems()
        self.assertFalse(errors)
        self.assertTrue(any("16 letters" in w for w in warnings))
        self.assertNotIn("secretvalue123", " ".join(errors + warnings))

    def test_email_test_goes_only_to_admin(self) -> None:
        server = _server()
        self.smtp_ssl.return_value = server
        sender.send_test_email()
        self.assertEqual([c.args[0] for c in server.rcpt.call_args_list], ["admin@example.com"])

    def test_disconnect_during_data_is_not_retried(self) -> None:
        server = _server()
        server.data.side_effect = smtplib.SMTPServerDisconnected("Connection unexpectedly closed")
        self.smtp_ssl.return_value = server

        with self.assertRaises(sender.EmailDeliveryUnknownError):
            sender.send_admin_notice("subject", "body")

        server.data.assert_called_once()
        self.assertEqual(self.smtp_ssl.call_count, 1)
        self.smtp_plain.assert_not_called()

    def test_persistent_network_failure_is_bounded(self) -> None:
        self.smtp_ssl.side_effect = OSError("network unreachable")
        self.smtp_plain.side_effect = OSError("network unreachable")

        with self.assertRaises(sender.EmailDeliveryError):
            sender.send_admin_notice("subject", "body")

        self.assertEqual(self.smtp_ssl.call_count + self.smtp_plain.call_count, 3)

    def test_same_message_is_never_sent_twice(self) -> None:
        server = _server()
        self.smtp_ssl.return_value = server
        msg = sender._new_message("subject", "admin@example.com")
        msg.attach(sender.MIMEText("body", "plain", "utf-8"))

        sender._deliver(msg, ["admin@example.com"])
        sender._deliver(msg, ["admin@example.com"])

        server.data.assert_called_once()


class TestProductionDeliveryGuards(SmtpTestCase):
    def test_valid_report_goes_to_distribution_list(self) -> None:
        server = _server()
        self.smtp_ssl.return_value = server

        sender.send_email(_report())

        recipients = [c.args[0] for c in server.rcpt.call_args_list]
        self.assertEqual(recipients, ["a@example.com", "b@example.com"])

    def test_invalid_report_never_reaches_smtp(self) -> None:
        with self.assertRaises(sender.EmailDeliveryError):
            sender.send_email(_report(models_research=[]))
        self.smtp_ssl.assert_not_called()
        self.smtp_plain.assert_not_called()

    def test_admin_only_report_goes_only_to_admin(self) -> None:
        server = _server()
        self.smtp_ssl.return_value = server

        sender.send_report_to_admin(_report())

        recipients = [c.args[0] for c in server.rcpt.call_args_list]
        self.assertEqual(recipients, ["admin@example.com"])
        payload = server.data.call_args.args[0]
        self.assertIn("To: admin@example.com", payload)
        self.assertNotIn("a@example.com", payload)

    def test_admin_only_requires_admin_email_no_fallback_to_production(self) -> None:
        with patch.object(sender.config, "ADMIN_EMAIL", ""):
            with self.assertRaises(ValueError):
                sender.send_report_to_admin(_report())
        self.smtp_ssl.assert_not_called()


if __name__ == "__main__":
    unittest.main()
