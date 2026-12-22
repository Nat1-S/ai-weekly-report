"""Persist validated reports (so delivery failures never lose them) and track deliveries."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sender import build_html_email, build_plain_text_email
from summarizer import (
    BusinessItem,
    ProductItem,
    ReportContent,
    ResearchItem,
    ScrapeStatusSummary,
    SourceCoverageDetail,
    SourceRef,
    TechnicalCorner,
    validate_report,
)

log = logging.getLogger(__name__)

REPORT_JSON = "report.json"
REPORT_HTML = "report.html"
REPORT_TEXT = "report.txt"
SCHEMA_VERSION = 1


def save_report(report: ReportContent, out_dir: str | Path, *, model: str | None = None) -> Path:
    """Write report.json / report.html / report.txt. Only validated reports may be saved."""
    invalid = validate_report(report)
    if invalid:
        raise ValueError(f"Refusing to save an invalid report (invalid sections: {invalid})")
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "report": asdict(report),
    }
    (target / REPORT_JSON).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (target / REPORT_HTML).write_text(build_html_email(report), encoding="utf-8")
    (target / REPORT_TEXT).write_text(build_plain_text_email(report), encoding="utf-8")
    log.info("Validated report saved to %s", target)
    return target / REPORT_JSON


def _report_from_dict(data: dict[str, Any]) -> ReportContent:
    status = dict(data["scrape_status"])
    status["source_details"] = [
        SourceCoverageDetail(**detail) for detail in status.get("source_details", [])
    ]
    technical = data.get("technical_corner")
    return ReportContent(
        report_date=data["report_date"],
        period_display=data["period_display"],
        period_start=data["period_start"],
        period_end=data["period_end"],
        executive_summary=list(data["executive_summary"]),
        models_research=[ResearchItem(**item) for item in data["models_research"]],
        products_tools=[ProductItem(**item) for item in data["products_tools"]],
        business_market=[BusinessItem(**item) for item in data["business_market"]],
        technical_corner=TechnicalCorner(**technical) if technical else None,
        pm_takeaways=list(data["pm_takeaways"]),
        sources=[SourceRef(**item) for item in data["sources"]],
        scrape_status=ScrapeStatusSummary(**status),
        items_collected=int(data["items_collected"]),
    )


def load_report(path: str | Path) -> ReportContent:
    """Load a saved report and re-validate it; raises ValueError if it is not deliverable."""
    source = Path(path)
    if source.is_dir():
        source = source / REPORT_JSON
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported report schema version: {payload.get('schema_version')}")
    report = _report_from_dict(payload["report"])
    invalid = validate_report(report)
    if invalid:
        raise ValueError(f"Saved report failed validation (invalid sections: {invalid})")
    return report


# --------------------------------------------------------------------------- #
# Delivery ledger: prevents a rerun from emailing the distribution list twice.
# --------------------------------------------------------------------------- #

def delivery_key(report: ReportContent) -> str:
    return f"production:{report.period_start}:{report.period_end}"


def load_ledger(path: str | Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        log.warning("Could not read delivery ledger %s: %s", path, exc)
        return {}


def record_delivery(path: str | Path, key: str, status: str) -> None:
    ledger = load_ledger(path)
    ledger[key] = {"status": status, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    # Keep the ledger small: the most recent 20 entries are enough to block reruns.
    trimmed = dict(sorted(ledger.items(), key=lambda kv: kv[1].get("at", ""))[-20:])
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(trimmed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
