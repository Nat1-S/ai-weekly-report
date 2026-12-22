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
from scraper import ScrapeResult, scrape_all
from sender import (
    _email_recipients,
    _error_recipients,
    send_admin_notice,
    send_email,
    send_error_email,
    send_report_to_admin,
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
    except Exception:
        log.error("Failed to send failure notification:\n%s", traceback.format_exc())


def _scrape_counts(scrape: ScrapeResult | None) -> tuple[int | None, int | None, int | None]:
    if scrape is None:
        return None, None, None
    return len(scrape.items), scrape.sources_succeeded, scrape.sources_failed


def _deliver_report(report) -> None:
    if config.REPORT_DELIVERY == "admin_only":
        log.info("REPORT_DELIVERY=admin_only: production distribution list will NOT be emailed")
        send_report_to_admin(report)
        log.info("Test report sent to ADMIN_EMAIL only")
        return
    send_email(report)
    log.info("HTML email sent to %s", ", ".join(_email_recipients()))


def _record_model_success(state: dict, model_client: ModelClient | None) -> None:
    """Persist the last successful model; notify ADMIN_EMAIL only when it changes."""
    if model_client is None:
        return
    previous = state.get("last_model")
    final = model_client.current_model
    try:
        save_model_state(config.MODEL_STATE_PATH, updated_state(state, model_client))
    except OSError as exc:
        log.error("Could not persist model state: %s", exc)

    if not previous:
        log.info("No previous model state; recorded %s", final)
        return
    if previous == final:
        return
    log.warning("Selected model changed: %s -> %s", previous, final)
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
    except Exception:
        log.error("Failed to send model-change notice:\n%s", traceback.format_exc())


def main() -> int:
    scrape: ScrapeResult | None = None
    model_client: ModelClient | None = None
    try:
        log.info("Starting AI weekly report pipeline")
        if config.REPORT_DELIVERY not in ("production", "admin_only"):
            raise ValueError(
                f"Invalid REPORT_DELIVERY={config.REPORT_DELIVERY!r}; "
                "expected 'production' or 'admin_only'"
            )
        log.info("Delivery mode: %s", config.REPORT_DELIVERY)

        state = load_model_state(config.MODEL_STATE_PATH)
        log.info("Last successful model (persisted): %s", state.get("last_model") or "none")
        try:
            model_client = create_model_client(state)
        except ModelSelectionError as exc:
            raise ReportGenerationError(f"Model selection failed: {exc}") from exc

        scrape = scrape_all()
        log.info("Scraped %d items (%d source buckets)", len(scrape.items), len(scrape.stats))
        for source, count in sorted(scrape.stats.items()):
            log.info("  %s: %d", source, count)
        if scrape.errors:
            log.warning("%d sources failed", scrape.sources_failed)
            for err in scrape.errors:
                log.warning("  %s", err)

        if not scrape.items:
            log.error("No items collected — aborting to avoid empty report")
            raise ReportGenerationError(
                "No items collected — aborting to avoid empty report",
                scraped_items=0,
                sources_succeeded=scrape.sources_succeeded,
                sources_failed=scrape.sources_failed,
            )

        report = summarize(scrape, model_client=model_client)
        log.info(
            "Report generated for %s (coverage %d%%)",
            report.report_date,
            report.scrape_status.coverage_percentage,
        )

        _deliver_report(report)
        _record_model_success(state, model_client)

        log.info("Pipeline completed successfully")
        return 0
    except ReportGenerationError as exc:
        log.error("%s", exc)
        if exc.invalid_sections:
            log.error("Invalid sections: %s", exc.invalid_sections)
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
    except Exception as exc:
        tb = traceback.format_exc()
        log.error("Pipeline failed:\n%s", tb)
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


if __name__ == "__main__":
    sys.exit(main())
