"""Per-run status collected during the pipeline and written to the GitHub Actions Job Summary."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class RunSummary:
    mode: str
    started: float = field(default_factory=time.monotonic)
    duration_seconds: float | None = None
    outcome: str = "running"  # success | degraded | failed
    failure_reason: str | None = None
    sources_ok: list[str] = field(default_factory=list)
    sources_failed: list[str] = field(default_factory=list)
    sources_skipped: list[str] = field(default_factory=list)
    items_collected: int | None = None
    coverage_pct: int | None = None
    model: str | None = None
    model_reason: str | None = None
    model_changed_from: str | None = None
    fallback_events: list[str] = field(default_factory=list)
    token_usage: dict[str, Any] = field(default_factory=dict)
    estimated_cost_usd: float | None = None
    generation: str = "not run"
    validation: str = "not run"
    report_saved: str | None = None
    email: str = "not attempted"
    notes: list[str] = field(default_factory=list)

    def set_scrape(self, scrape: Any) -> None:
        self.items_collected = len(scrape.items)
        self.coverage_pct = scrape.coverage_pct
        self.sources_ok = [f"{s.name} ({s.items_count})" for s in scrape.sources if s.succeeded]
        self.sources_failed = [
            f"{s.name}: {s.error or 'no items'}" for s in scrape.sources if not s.succeeded
        ]
        self.sources_skipped = [f"{name}: {reason}" for name, reason in scrape.skipped]

    def set_model(self, client: Any) -> None:
        if client is None:
            return
        self.model = client.current_model
        self.model_reason = client.selection.reason
        self.fallback_events = list(client.fallback_events)
        self.token_usage = json.loads(json.dumps(client.usage))
        self.estimated_cost_usd = client.estimated_cost_usd()

    def finish(self, outcome: str, failure_reason: str | None = None) -> None:
        self.outcome = outcome
        if failure_reason:
            self.failure_reason = failure_reason
        self.duration_seconds = round(time.monotonic() - self.started, 1)

    def to_markdown(self) -> str:
        icon = {"success": "✅", "degraded": "⚠️", "failed": "❌"}.get(self.outcome, "•")
        calls = sum(b.get("calls", 0) for b in self.token_usage.values())
        tokens_in = sum(b.get("input_tokens", 0) for b in self.token_usage.values())
        tokens_out = sum(b.get("output_tokens", 0) for b in self.token_usage.values())
        if not self.token_usage:
            cost = "n/a (no Claude calls)"
        elif self.estimated_cost_usd is None:
            cost = "unavailable (set ANTHROPIC_PRICING_JSON)"
        else:
            cost = f"${self.estimated_cost_usd:.4f}"
        model = self.model or "n/a"
        if self.model_changed_from:
            model += f" (changed from {self.model_changed_from})"
        rows = [
            ("Outcome", f"{icon} {self.outcome}"),
            ("Execution mode", f"`{self.mode}`"),
            ("Failure reason", self.failure_reason or "—"),
            ("Items collected", _fmt(self.items_collected)),
            (
                "Sources",
                f"{len(self.sources_ok)} ok / {len(self.sources_failed)} failed / "
                f"{len(self.sources_skipped)} skipped"
                + (f" (coverage {self.coverage_pct}%)" if self.coverage_pct is not None else ""),
            ),
            ("Model", model),
            ("Model selection", self.model_reason or "—"),
            ("Model fallbacks", "; ".join(self.fallback_events) or "none"),
            ("Claude usage", f"{calls} calls, {tokens_in} input / {tokens_out} output tokens"),
            ("Estimated cost", cost),
            ("Report generation", self.generation),
            ("Report validation", self.validation),
            ("Report saved", self.report_saved or "no"),
            ("Email delivery", self.email),
            ("Duration", f"{self.duration_seconds}s" if self.duration_seconds is not None else "—"),
        ]
        lines = ["## AI Weekly Report run", "", "| | |", "|---|---|"]
        lines += [f"| {k} | {_cell(v)} |" for k, v in rows]
        for title, entries in (
            ("Failed sources", self.sources_failed),
            ("Skipped sources", self.sources_skipped),
            ("Successful sources", self.sources_ok),
            ("Notes", self.notes),
        ):
            if entries:
                lines += ["", f"**{title}**", ""] + [f"- {_cell(e)}" for e in entries]
        return "\n".join(lines) + "\n"

    def write(self, json_path: str | Path | None = None) -> None:
        markdown = self.to_markdown()
        summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_file:
            try:
                with open(summary_file, "a", encoding="utf-8") as fh:
                    fh.write(markdown)
            except OSError as exc:
                log.warning("Could not write GitHub job summary: %s", exc)
        if json_path:
            try:
                target = Path(json_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                data = asdict(self)
                data.pop("started", None)
                target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            except OSError as exc:
                log.warning("Could not write run summary JSON: %s", exc)
        log.info("Run summary:\n%s", markdown)


def _fmt(value: Any) -> str:
    return "n/a" if value is None else str(value)


def _cell(value: Any) -> str:
    return str(value).replace("\n", " ").replace("|", "\\|")
