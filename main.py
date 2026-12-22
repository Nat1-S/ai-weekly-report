#!/usr/bin/env python3
"""AI Weekly Report — scrape, summarize, deliver."""

from __future__ import annotations

import logging
import sys
import traceback
from datetime import datetime

import config
from model_selection import (
    ModelClient,
    ModelSelectionError,
    load_model_state,
    save_model_state,
    updated_state,
)
from report_store import delivery_key, load_ledger, load_report, record_delivery, save_report
from run_summary import RunSummary
from scraper import ScrapeResult, scrape_all
from sender import (
    EmailAuthError,
    EmailChannelUnavailableError,
    EmailConfigError,
    EmailDeliveryError,
    EmailDeliveryUnknownError,
    _email_recipients,
    _error_recipients,
    send_admin_notice,
    send_email,
    send_error_email,
    send_report_to_admin,
    send_test_email,
    smtp_config_problems,
)
from summarizer import ReportGenerationError, create_model_client, summarize

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


def _notify_failure(
    message: str,
    details: str = "",
    *,
    stop_reason: str | None = None,
    scraped_items: int | None = None,
    sources_succeeded: int | None = None,
    sources_failed: int | None = None,
    invalid_sections: list[str] | None = None,
    stop_details: str | None = None,
    isolation_attempted: bool | None = None,
    problematic_items: list[str] | None = None,
    items_excluded: int | None = None,
    final_item_count: int | None = None,
    recovery_succeeded: bool | None = None,
    initial_item_count: int | None = None,
) -> None:
    log.error("Production email blocked")
    log.info("Sending failure report to ADMIN_EMAIL only")
    try:
        send_error_email(
            message,
            details,
            stop_reason=stop_reason,
            scraped_items=scraped_items,
            sources_succeeded=sources_succeeded,
            sources_failed=sources_failed,
            invalid_sections=invalid_sections,
            report_date=datetime.now(config.LOCAL_TZ).strftime("%Y-%m-%d"),
            stop_details=stop_details,
            isolation_attempted=isolation_attempted,
            problematic_items=problematic_items,
            items_excluded=items_excluded,
            final_item_count=final_item_count,
            recovery_succeeded=recovery_succeeded,
            initial_item_count=initial_item_count,
        )
        log.info("Failure notification sent to %s", ", ".join(_error_recipients()))
    except EmailChannelUnavailableError as exc:
        log.error("Failure notification not sent: %s", exc)
    except Exception:
        log.error("Failed to send failure notification:\n%s", traceback.format_exc())


def _scrape_counts(scrape: ScrapeResult | None) -> tuple[int | None, int | None, int | None]:
    if scrape is None:
        return None, None, None
    return len(scrape.items), scrape.sources_succeeded, scrape.sources_failed


def _deliver_report(report, summary: RunSummary) -> None:
    """Email a validated report according to the run mode. Raises on delivery failure."""
    mode = config.REPORT_DELIVERY
    if mode in ("admin_only", "resend_admin"):
        log.info("Mode %s: production distribution list will NOT be emailed", mode)
        send_report_to_admin(report)
        summary.email = "sent to ADMIN_EMAIL only (accepted by SMTP server)"
        log.info("Report sent to ADMIN_EMAIL only")
        return

    key = delivery_key(report)
    previous = load_ledger(config.DELIVERY_LEDGER_PATH).get(key)
    if previous:
        summary.email = f"skipped: production delivery for this period already {previous['status']}"
        summary.notes.append(
            f"Duplicate prevention: {key} was {previous['status']} at {previous.get('at')}. "
            "Use resend_admin to view it; production was not emailed again."
        )
        log.warning("Production report for %s already %s; not sending again", key, previous["status"])
        return
    try:
        send_email(report)
    except EmailDeliveryUnknownError:
        # The server may have accepted it; never risk a second copy to the distribution list.
        record_delivery(config.DELIVERY_LEDGER_PATH, key, "possibly delivered (connection lost during DATA)")
        raise
    record_delivery(config.DELIVERY_LEDGER_PATH, key, "delivered")
    recipients = _email_recipients()
    summary.email = f"sent to {len(recipients)} production recipient(s) (accepted by SMTP server)"
    log.info("HTML email sent to %d production recipient(s)", len(recipients))


def _persist_model_state(state: dict, model_client: ModelClient | None) -> str | None:
    """Save the last validated model (independent of email). Returns the previous model if it changed."""
    if model_client is None:
        return None
    previous = state.get("last_model")
    final = model_client.current_model
    try:
        save_model_state(config.MODEL_STATE_PATH, updated_state(state, model_client))
        log.info("Model state saved: last validated model = %s", final)
    except OSError as exc:
        log.error("Could not persist model state: %s", exc)
    if not previous:
        log.info("No previous model state; recorded %s", final)
        return None
    if previous == final:
        return None
    log.warning("Selected model changed: %s -> %s", previous, final)
    return previous


def _notify_model_change(previous: str | None, model_client: ModelClient | None) -> None:
    if not previous or model_client is None:
        return
    final = model_client.current_model
    body = "\n".join(
        [
            "The AI Weekly Report switched Claude models.",
            "",
            f"Previous model: {previous}",
            f"New model: {final}",
            f"Selection reason: {model_client.selection.reason}",
            "Fallback attempts: "
            + (" | ".join(model_client.fallback_events) if model_client.fallback_events else "none"),
            "",
            "No action is required unless this model is not approved.",
            "Pin a model with ANTHROPIC_MODEL (+ ANTHROPIC_MODEL_STRICT=true) if needed.",
        ]
    )
    try:
        send_admin_notice(f"ℹ️ AI Weekly Report model changed: {final}", body)
    except EmailChannelUnavailableError as exc:
        log.error("Model-change notice not sent: %s", exc)
    except Exception:
        log.error("Failed to send model-change notice:\n%s", traceback.format_exc())


def _record_model_success(state: dict, model_client: ModelClient | None) -> None:
    _notify_model_change(_persist_model_state(state, model_client), model_client)


def _log_scrape(scrape: ScrapeResult) -> None:
    log.info("Scraped %d items (%d source buckets)", len(scrape.items), len(scrape.stats))
    for source, count in sorted(scrape.stats.items()):
        log.info("  %s: %d", source, count)
    if scrape.errors:
        log.warning("%d sources failed", scrape.sources_failed)
        for err in scrape.errors:
            log.warning("  %s", err)
    for name, reason in scrape.skipped:
        log.info("  skipped %s: %s", name, reason)


def _run_email_test(summary: RunSummary) -> int:
    _, warnings = smtp_config_problems()
    summary.notes.extend(f"SMTP config warning: {w}" for w in warnings)
    try:
        send_test_email("Execution mode: email_test")
    except Exception as exc:
        log.error("Email test failed: %s", exc)
        summary.email = f"FAILED: {exc}"
        summary.finish("failed", f"Email test failed: {exc}")
        return 1
    summary.email = "test email sent to ADMIN_EMAIL only (accepted by SMTP server)"
    summary.finish("success")
    return 0


def _run_resend(summary: RunSummary) -> int:
    try:
        report = load_report(config.RESEND_REPORT_PATH)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.error("No valid saved report at %s: %s", config.RESEND_REPORT_PATH, exc)
        summary.validation = f"failed: {exc}"
        summary.finish("failed", f"No valid saved report to resend ({exc})")
        return 1
    summary.validation = "passed (saved report re-validated)"
    summary.report_saved = f"loaded from {config.RESEND_REPORT_PATH}"
    try:
        _deliver_report(report, summary)
    except Exception as exc:
        log.error("Resend failed: %s", exc)
        summary.email = f"FAILED: {exc}"
        summary.finish("failed", f"Email delivery failed: {exc}")
        return 1
    summary.finish("success")
    return 0


def _run_full(summary: RunSummary) -> int:
    scrape: ScrapeResult | None = None
    model_client: ModelClient | None = None
    mode = config.REPORT_DELIVERY
    degraded = False
    try:
        if mode in ("production", "admin_only"):
            errors, warnings = smtp_config_problems()
            summary.notes.extend(f"SMTP config warning: {w}" for w in warnings)
            for error in errors:
                log.error("SMTP config: %s (the report will still be generated and saved)", error)
                summary.notes.append(f"SMTP config error: {error}")

        state = load_model_state(config.MODEL_STATE_PATH)
        log.info("Last successful model (persisted): %s", state.get("last_model") or "none")
        try:
            model_client = create_model_client(state)
        except ModelSelectionError as exc:
            raise ReportGenerationError(f"Model selection failed: {exc}") from exc

        scrape = scrape_all()
        summary.set_scrape(scrape)
        _log_scrape(scrape)

        if not scrape.items:
            log.error("No items collected — aborting to avoid empty report")
            raise ReportGenerationError(
                "No items collected — aborting to avoid empty report",
                scraped_items=0,
                sources_succeeded=scrape.sources_succeeded,
                sources_failed=scrape.sources_failed,
            )
        if scrape.sources_succeeded < config.MIN_SUCCESSFUL_SOURCES:
            raise ReportGenerationError(
                f"Insufficient source coverage: {scrape.sources_succeeded} sources succeeded "
                f"(minimum {config.MIN_SUCCESSFUL_SOURCES})",
                scraped_items=len(scrape.items),
                sources_succeeded=scrape.sources_succeeded,
                sources_failed=scrape.sources_failed,
            )
        if scrape.coverage_pct < config.DEGRADED_COVERAGE_PCT:
            degraded = True
            summary.notes.append(
                f"Degraded source coverage: {scrape.coverage_pct}% of attempted sources succeeded "
                "(disclosed in the report's coverage section)"
            )

        summary.generation = "in progress"
        report = summarize(scrape, model_client=model_client)
        summary.generation = "completed"
        summary.validation = "passed"
        log.info(
            "Report generated for %s (coverage %d%%)",
            report.report_date,
            report.scrape_status.coverage_percentage,
        )

        save_report(
            report,
            config.REPORT_OUTPUT_DIR,
            model=getattr(model_client, "current_model", None),
        )
        summary.report_saved = f"{config.REPORT_OUTPUT_DIR}/ (report.html, report.json, report.txt)"
        changed_from = _persist_model_state(state, model_client)
        summary.model_changed_from = changed_from

        if mode == "generate_only":
            summary.email = "not attempted (generate_only)"
            if changed_from:
                summary.notes.append("Model changed; no notice emailed in generate_only mode")
            summary.finish("degraded" if degraded else "success")
            log.info("generate_only: report saved, no email sent")
            return 0

        _deliver_report(report, summary)
        _notify_model_change(changed_from, model_client)

        summary.finish("degraded" if degraded else "success")
        log.info("Pipeline completed successfully")
        return 0
    except ReportGenerationError as exc:
        log.error("%s", exc)
        if summary.generation == "in progress":
            summary.generation = "failed"
        if exc.invalid_sections:
            log.error("Invalid sections: %s", exc.invalid_sections)
            summary.validation = f"failed (invalid sections: {', '.join(exc.invalid_sections)})"
        summary.finish("failed", str(exc))
        items, ok, failed = _scrape_counts(scrape)
        _notify_failure(
            str(exc),
            traceback.format_exc(),
            stop_reason=exc.stop_reason,
            scraped_items=exc.scraped_items if exc.scraped_items is not None else items,
            sources_succeeded=(
                exc.sources_succeeded if exc.sources_succeeded is not None else ok
            ),
            sources_failed=exc.sources_failed if exc.sources_failed is not None else failed,
            invalid_sections=exc.invalid_sections,
            stop_details=exc.stop_details,
            isolation_attempted=exc.isolation_attempted,
            problematic_items=exc.problematic_items,
            items_excluded=exc.items_excluded,
            final_item_count=exc.final_item_count,
            recovery_succeeded=exc.recovery_succeeded,
            initial_item_count=exc.initial_item_count,
        )
        return 1
    except (EmailAuthError, EmailDeliveryError, EmailConfigError) as exc:
        log.error("Email delivery failed: %s", exc)
        summary.email = f"FAILED: {exc}"
        if summary.report_saved:
            log.error(
                "The validated report is preserved in %s and uploaded as the run artifact; "
                "resend it with mode=resend_admin once email works",
                config.REPORT_OUTPUT_DIR,
            )
        summary.finish("failed", f"Report generated but email delivery failed: {exc}")
        items, ok, failed = _scrape_counts(scrape)
        _notify_failure(
            f"Report generated and saved, but email delivery failed: {exc}",
            traceback.format_exc(),
            scraped_items=items,
            sources_succeeded=ok,
            sources_failed=failed,
        )
        return 1
    except Exception as exc:
        tb = traceback.format_exc()
        log.error("Pipeline failed:\n%s", tb)
        if summary.generation == "in progress":
            summary.generation = "failed"
        summary.finish("failed", f"Pipeline failed: {exc}")
        items, ok, failed = _scrape_counts(scrape)
        _notify_failure(
            f"Pipeline failed: {exc}",
            tb,
            scraped_items=items,
            sources_succeeded=ok,
            sources_failed=failed,
        )
        return 1
    finally:
        if model_client is not None:
            model_client.log_summary()
            summary.set_model(model_client)


def main() -> int:
    mode = config.REPORT_DELIVERY
    summary = RunSummary(mode=mode)
    log.info("Starting AI weekly report pipeline (mode: %s)", mode)
    try:
        if mode not in config.RUN_MODES:
            log.error("Invalid REPORT_DELIVERY=%r; expected one of %s", mode, ", ".join(config.RUN_MODES))
            summary.finish("failed", f"Invalid execution mode {mode!r}")
            return 1
        if mode == "email_test":
            return _run_email_test(summary)
        if mode == "resend_admin":
            return _run_resend(summary)
        return _run_full(summary)
    finally:
        if summary.outcome == "running":
            summary.finish("failed", "Run ended unexpectedly")
        summary.write(f"{config.REPORT_OUTPUT_DIR}/run_summary.json")


if __name__ == "__main__":
    sys.exit(main())
