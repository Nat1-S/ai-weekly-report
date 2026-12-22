"""Configuration loaded from environment variables (GitHub Secrets)."""

import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_pricing(name: str) -> dict:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


# --- API keys & delivery ---
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
# Empty = automatic selection of the newest compatible model (recommended).
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "").strip()
# When true, never fall back from ANTHROPIC_MODEL to another model.
ANTHROPIC_MODEL_STRICT = _env_bool("ANTHROPIC_MODEL_STRICT")
# Approved model lines in preference order. Haiku/Opus only if explicitly listed.
ANTHROPIC_ALLOWED_LINES = [
    line.strip().lower()
    for line in (os.environ.get("ANTHROPIC_ALLOWED_LINES") or "sonnet").split(",")
    if line.strip()
]
ANTHROPIC_ALLOW_DEPRECATED = _env_bool("ANTHROPIC_ALLOW_DEPRECATED", default=True)
MODEL_MIN_OUTPUT_TOKENS = int(os.environ.get("MODEL_MIN_OUTPUT_TOKENS", "8192"))
MODEL_MIN_CONTEXT_TOKENS = int(os.environ.get("MODEL_MIN_CONTEXT_TOKENS", "100000"))
# Output budget when a model requires tool_choice=auto (adaptive thinking shares it).
AUTO_TOOL_CHOICE_MAX_TOKENS = int(os.environ.get("AUTO_TOOL_CHOICE_MAX_TOKENS", "16000"))
MAX_MODEL_FALLBACKS = int(os.environ.get("MAX_MODEL_FALLBACKS", "3"))
ANTHROPIC_TRANSIENT_RETRIES = int(os.environ.get("ANTHROPIC_TRANSIENT_RETRIES", "3"))
ANTHROPIC_RETRY_BASE_SECONDS = float(os.environ.get("ANTHROPIC_RETRY_BASE_SECONDS", "2"))
ANTHROPIC_RETRY_MAX_SECONDS = float(os.environ.get("ANTHROPIC_RETRY_MAX_SECONDS", "60"))
ANTHROPIC_MODELS_MAX_PAGES = int(os.environ.get("ANTHROPIC_MODELS_MAX_PAGES", "20"))
# Optional: {"model-id": {"input": <USD per MTok>, "output": <USD per MTok>}}
ANTHROPIC_PRICING = _env_pricing("ANTHROPIC_PRICING_JSON")
MODEL_STATE_PATH = os.environ.get("MODEL_STATE_PATH") or ".state/model_state.json"

# Execution mode:
#   production    - full report to the distribution list (scheduled runs)
#   admin_only    - full report to ADMIN_EMAIL only
#   generate_only - full report saved as files/artifact, no email
#   email_test    - small SMTP test email to ADMIN_EMAIL; no scraping, no Claude
#   resend_admin  - resend a previously saved report to ADMIN_EMAIL; no scraping, no Claude
REPORT_DELIVERY = (os.environ.get("REPORT_DELIVERY") or "production").strip().lower()
RUN_MODES = ("production", "admin_only", "generate_only", "email_test", "resend_admin")
REPORT_OUTPUT_DIR = os.environ.get("REPORT_OUTPUT_DIR") or "report_output"
RESEND_REPORT_PATH = os.environ.get("RESEND_REPORT_PATH") or REPORT_OUTPUT_DIR
DELIVERY_LEDGER_PATH = os.environ.get("DELIVERY_LEDGER_PATH") or ".state/delivery_log.json"
# Below this many successful sources the report is not generated (degraded coverage).
MIN_SUCCESSFUL_SOURCES = int(os.environ.get("MIN_SUCCESSFUL_SOURCES", "4"))
DEGRADED_COVERAGE_PCT = int(os.environ.get("DEGRADED_COVERAGE_PCT", "70"))

# --- SMTP (Gmail) ---
SMTP_HOST = os.environ.get("SMTP_HOST") or "smtp.gmail.com"
SMTP_TIMEOUT = int(os.environ.get("SMTP_TIMEOUT", "60"))
SMTP_MAX_ATTEMPTS = int(os.environ.get("SMTP_MAX_ATTEMPTS", "3"))
SMTP_RETRY_BASE_SECONDS = float(os.environ.get("SMTP_RETRY_BASE_SECONDS", "5"))

GMAIL_USER = os.environ.get("GMAIL_USER", "")
GMAIL_APP_PASSWORD = os.environ.get("GMAIL_APP_PASSWORD", "")
EMAIL_RECIPIENT = os.environ.get("EMAIL_RECIPIENT") or GMAIL_USER
ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "").strip()
EMAIL_SUBJECT_PREFIX = os.environ.get("EMAIL_SUBJECT_PREFIX") or "AI Weekly Report"

REPORT_LANGUAGE = os.environ.get("REPORT_LANGUAGE") or "hebrew"

# --- Scraping window ---
LOOKBACK_DAYS = int(os.environ.get("LOOKBACK_DAYS", "7"))
LOCAL_TZ = ZoneInfo(os.environ.get("REPORT_TIMEZONE", "Asia/Jerusalem"))

# --- HTTP ---
REQUEST_TIMEOUT = int(os.environ.get("REQUEST_TIMEOUT", "25"))
ARXIV_TIMEOUT = int(os.environ.get("ARXIV_TIMEOUT", "60"))
USER_AGENT = os.environ.get("USER_AGENT", "AIWeeklyBriefBot/1.0")
HTTP_ACCEPT = "text/html,application/rss+xml,application/xml;q=0.9,*/*;q=0.8"
HTTP_ACCEPT_LANGUAGE = "en-US,en;q=0.9,he;q=0.8"
THROTTLE_DELAY_MIN = float(os.environ.get("THROTTLE_DELAY_MIN", "2"))
THROTTLE_DELAY_MAX = float(os.environ.get("THROTTLE_DELAY_MAX", "5"))
RATE_LIMIT_RETRY_SECONDS = int(os.environ.get("RATE_LIMIT_RETRY_SECONDS", "60"))
DOMAIN_THROTTLE_SECONDS = {
    "huggingface.co": float(os.environ.get("THROTTLE_HF_SECONDS", "10")),
    "venturebeat.com": float(os.environ.get("THROTTLE_VENTUREBEAT_SECONDS", "15")),
    "arxiv.org": float(os.environ.get("THROTTLE_ARXIV_SECONDS", "10")),
}
HTTP_CACHE_DIR = Path(os.environ.get("HTTP_CACHE_DIR", ".cache/http"))
HTTP_CACHE_ENABLED = os.environ.get("HTTP_CACHE_ENABLED", "1").lower() not in (
    "0",
    "false",
    "no",
)
REDDIT_USER_AGENT = os.environ.get("REDDIT_USER_AGENT", USER_AGENT)

# --- RSS feeds (free) ---
RSS_FEEDS = {
    "Hugging Face Blog": "https://huggingface.co/blog/feed.xml",
    "TechCrunch AI": "https://techcrunch.com/category/artificial-intelligence/feed/",
    "MIT Tech Review AI": "https://www.technologyreview.com/topic/artificial-intelligence/feed/",
    "OpenAI News": "https://openai.com/blog/rss.xml",
    "Google DeepMind Blog": "https://deepmind.google/blog/rss.xml",
    "Google AI Blog": "https://blog.google/innovation-and-ai/technology/ai/rss/",
    "Product Hunt": "https://www.producthunt.com/feed",
}

# Sources intentionally not attempted (listed in logs / job summary, excluded from coverage).
DISABLED_SOURCES = {
    "VentureBeat AI": "Feed behind a bot checkpoint (HTTP 429 'Vercel Security Checkpoint')",
}

# HTML listing fallback when RSS fails (single page; no per-article fetches)
RSS_HTML_FALLBACKS = {
    "MIT Tech Review AI": "https://www.technologyreview.com/topic/artificial-intelligence/",
    "OpenAI News": "https://openai.com/news/",
}

HF_DAILY_PAPERS_URL = "https://huggingface.co/api/daily_papers"
HN_ALGOLIA_URL = "https://hn.algolia.com/api/v1/search"
ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_CATEGORIES = ("cs.AI", "cs.LG", "cs.CL")

REDDIT_SUBREDDITS = ("MachineLearning", "artificial", "OpenAI")
REDDIT_BASE = "https://www.reddit.com"
# Official API (app-only OAuth). Without credentials Reddit is skipped: anonymous feeds return 404/429.
REDDIT_CLIENT_ID = os.environ.get("REDDIT_CLIENT_ID", "").strip()
REDDIT_CLIENT_SECRET = os.environ.get("REDDIT_CLIENT_SECRET", "").strip()
REDDIT_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
REDDIT_OAUTH_BASE = "https://oauth.reddit.com"

# Public Nitter mirrors are offline (HTTP 410/451); opt in only if a working mirror is configured.
X_SOURCES_ENABLED = _env_bool("X_SOURCES_ENABLED")

TWITTER_PROFILES = {
    "Sam Altman": "sama",
    "Andrej Karpathy": "karpathy",
    "Yann LeCun": "ylecun",
}

NITTER_RSS_INSTANCES = [
    "https://nitter.net",
    "https://nitter.poast.org",
    "https://xcancel.com",
]

MAX_ITEMS_PER_SOURCE = int(os.environ.get("MAX_ITEMS_PER_SOURCE", "12"))
MAX_TOTAL_ITEMS = int(os.environ.get("MAX_TOTAL_ITEMS", "120"))
MAX_ITEM_SUMMARY_CHARS = int(os.environ.get("MAX_ITEM_SUMMARY_CHARS", "400"))

# Refusal isolation / coverage thresholds
MIN_ITEMS_FOR_REPORT = int(os.environ.get("MIN_ITEMS_FOR_REPORT", "15"))
MIN_ITEM_RETENTION_RATIO = float(os.environ.get("MIN_ITEM_RETENTION_RATIO", "0.4"))
MAX_REFUSAL_PROBE_CALLS = int(os.environ.get("MAX_REFUSAL_PROBE_CALLS", "6"))
MAX_REFUSAL_RECOVERY_CALLS = int(os.environ.get("MAX_REFUSAL_RECOVERY_CALLS", "1"))
