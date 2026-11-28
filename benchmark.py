#!/usr/bin/env python3
"""Open reproducible benchmark for Russia & CIS AI API aggregators.

Measures:
  1. Public pricing in RUB (₽ / 1M tokens) and live FX rate (CBR) without API keys
     via ``--public-only``.
  2. Live streaming TTFT (p50/p95 ms), total latency (p50/p95 ms), and generation
     speed (TPS, tok/s) across configured providers via ``--live``.
  3. Offline config & math verification without network requests via ``--dry-run``.

Uses ``httpx`` + ``asyncio`` when installed, with a clean stdlib ``urllib``
fallback so ``--public-only`` works out of the box on bare Python 3.10+.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

try:
    import httpx  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised in fallback tests
    httpx = None  # type: ignore[assignment]

__version__ = "1.0.0"

UTM_QUERY = "utm_source=github&utm_medium=oss&utm_campaign=cis_llm_benchmark"
PRICING_COMPARE_URL = f"https://aggregate.surf/pricing/compare?{UTM_QUERY}"
STATUS_PAGE_URL = f"https://aggregate.surf/status?{UTM_QUERY}"

AGGREGATE_PUBLIC_PRICING_URL = (
    "https://api.aggregate.surf/v1/public/landing-pricing?include_all=true"
)
AGGREGATE_PUBLIC_FX_URL = "https://api.aggregate.surf/v1/public/fx-rate"
AGGREGATE_PUBLIC_STATUS_URL = "https://api.aggregate.surf/v1/models/status"

DEFAULT_FALLBACK_FX_RATE = 82.27
DEFAULT_FALLBACK_FX_DATE = "2026-11-28"
DEFAULT_PROMPT = (
    "Напиши короткий, технически точный список из 5 принципов проектирования "
    "надёжных асинхронных HTTP-клиентов на Python. Без вступления, только пункты."
)
DEFAULT_LIVE_MODEL = "deepseek-v4.1-flash"
DEFAULT_RUNS = 5
DEFAULT_MAX_TOKENS = 160
DEFAULT_TIMEOUT_S = 45.0
MIN_TPS_COMPLETION_TOKENS = 16


@dataclass(frozen=True)
class ProviderSpec:
    """Configuration and public comparison metadata for a CIS AI API aggregator."""

    slug: str
    name: str
    site_url: str
    env_vars: tuple[str, ...]
    base_url_env: str
    default_base_url: str
    default_model: str
    payment_methods: str
    min_topup: str
    claude_code: str
    ref_deepseek_out_rub: str
    ref_sonnet_out_rub: str
    notes: str = ""

    def resolve_api_key(self, env: dict[str, str] | None = None) -> str | None:
        source = os.environ if env is None else env
        for var in self.env_vars:
            val = source.get(var, "").strip()
            if val:
                return val
        return None

    def resolve_base_url(self, env: dict[str, str] | None = None) -> str:
        source = os.environ if env is None else env
        custom = source.get(self.base_url_env, "").strip()
        return (custom or self.default_base_url).rstrip("/")


PROVIDERS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        slug="aggregate",
        name="AggreGate AI",
        site_url="https://aggregate.surf",
        env_vars=("AGGREGATE_API_KEY",),
        base_url_env="AGGREGATE_BASE_URL",
        default_base_url="https://api.aggregate.surf/v1",
        default_model="deepseek-v4.1-flash",
        payment_methods="СБП, карты РФ (МИР), USDT/TON/BTC",
        min_topup="от $1 (~83 ₽)",
        claude_code="Нативный POST /v1/messages (2 переменные)",
        ref_deepseek_out_rub="4,20 ₽",
        ref_sonnet_out_rub="172,8 ₽",
        notes="Без подписки, остаток не сгорает, авто prompt caching до −90%",
    ),
    ProviderSpec(
        slug="polza",
        name="Polza.ai",
        site_url="https://polza.ai",
        env_vars=("POLZA_API_KEY",),
        base_url_env="POLZA_BASE_URL",
        default_base_url="https://api.polza.ai/api/v1",
        default_model="deepseek/deepseek-chat",
        payment_methods="СБП, карты РФ, безнал РФ",
        min_topup="от 100 ₽",
        claude_code="Да (/v1/messages)",
        ref_deepseek_out_rub="~24,0 ₽",
        ref_sonnet_out_rub="~954 ₽",
        notes="Прайс конкурента по открытым данным (ноябрь 2026)",
    ),
    ProviderSpec(
        slug="routerai",
        name="RouterAI",
        site_url="https://routerai.ru",
        env_vars=("ROUTERAI_API_KEY",),
        base_url_env="ROUTERAI_BASE_URL",
        default_base_url="https://routerai.ru/api/v1",
        default_model="deepseek/deepseek-chat",
        payment_methods="СБП, карты РФ, ЭДО",
        min_topup="от 100–500 ₽",
        claude_code="Да",
        ref_deepseek_out_rub="~24,1 ₽",
        ref_sonnet_out_rub="~1 079 ₽",
        notes="Прайс конкурента по открытым данным (ноябрь 2026)",
    ),
    ProviderSpec(
        slug="tkbk",
        name="TKBK",
        site_url="https://tkbk.online",
        env_vars=("TKBK_API_KEY",),
        base_url_env="TKBK_BASE_URL",
        default_base_url="https://api.tkbk.online/v1",
        default_model="deepseek-chat",
        payment_methods="СБП, ЮMoney, SberPay",
        min_topup="от 8 ₽",
        claude_code="Да",
        ref_deepseek_out_rub="~29,6 ₽",
        ref_sonnet_out_rub="от 116 ₽*",
        notes="*Зависит от канала и поколения Claude",
    ),
    ProviderSpec(
        slug="bothub",
        name="BotHub",
        site_url="https://bothub.chat",
        env_vars=("BOTHUB_API_KEY",),
        base_url_env="BOTHUB_BASE_URL",
        default_base_url="https://bothub.chat/api/v2/openai/v1",
        default_model="deepseek-chat",
        payment_methods="СБП, карты РФ",
        min_topup="от 250 ₽",
        claude_code="Да",
        ref_deepseek_out_rub="~141,4 ₽",
        ref_sonnet_out_rub="~1 179 ₽",
        notes="Тарифы / PAYG",
    ),
    ProviderSpec(
        slug="proxyapi",
        name="ProxyAPI",
        site_url="https://proxyapi.ru",
        env_vars=("PROXYAPI_KEY", "PROXYAPI_API_KEY"),
        base_url_env="PROXYAPI_BASE_URL",
        default_base_url="https://api.proxyapi.ru/openai/v1",
        default_model="deepseek-chat",
        payment_methods="СБП, карты РФ, ЭДО (ИП РФ)",
        min_topup="от 100 ₽",
        claude_code="Да",
        ref_deepseek_out_rub="~100,3 ₽",
        ref_sonnet_out_rub="~2 500 ₽",
        notes="Официальный прайс с наценкой",
    ),
    ProviderSpec(
        slug="altrouter",
        name="AltRouter",
        site_url="https://altrouter.ai",
        env_vars=("ALTROUTER_API_KEY",),
        base_url_env="ALTROUTER_BASE_URL",
        default_base_url="https://api.altrouter.ai/v1",
        default_model="deepseek-chat",
        payment_methods="СБП, карты РФ",
        min_topup="от $15 (~1 250 ₽)",
        claude_code="Да",
        ref_deepseek_out_rub="по тарифу в ЛК",
        ref_sonnet_out_rub="по тарифу в ЛК",
        notes="Динамический прайс в личном кабинете",
    ),
)

PROVIDER_MAP: dict[str, ProviderSpec] = {p.slug: p for p in PROVIDERS}


@dataclass(frozen=True)
class PriceRow:
    """Normalized model price row (USD per 1M tokens)."""

    model_id: str
    provider: str
    input_usd: float | None
    output_usd: float | None
    cache_usd: float | None = None
    official_input_usd: float | None = None
    official_output_usd: float | None = None
    landing_visible: bool = False
    order: int = 9999

    def output_saving_pct(self) -> int | None:
        if (
            self.output_usd is None
            or self.official_output_usd is None
            or self.official_output_usd <= 0
            or self.output_usd >= self.official_output_usd
        ):
            return None
        return round((1.0 - self.output_usd / self.official_output_usd) * 100)


# Verified reference snapshot from api.aggregate.surf on 2026-11-28 (used in --dry-run
# and as an explicit fallback when public endpoints are unreachable).
REFERENCE_PRICING_SNAPSHOT: tuple[PriceRow, ...] = (
    PriceRow("deepseek-v4.1-flash", "deepseek", 0.017, 0.051, 0.0017, landing_visible=True, order=0),
    PriceRow("claude-sonnet-4.6", "anthropic", 0.42, 2.10, 0.042, landing_visible=True, order=1),
    PriceRow("claude-opus-5.5", "anthropic", 1.625, 5.525, 0.1625, landing_visible=True, order=2),
    PriceRow("claude-haiku-4.5", "anthropic", 0.14, 0.70, None, landing_visible=True, order=3),
    PriceRow("gpt-6-luna", "openai", 0.13, 0.78, None, landing_visible=True, order=4),
    PriceRow("gpt-6.1-sol", "openai", 0.65, 3.90, None, landing_visible=True, order=5),
    PriceRow("gpt-6.2-astra", "openai", 1.04, 5.20, None, landing_visible=True, order=6),
    PriceRow("gemini-3.1-pro-preview", "google", 0.28, 1.68, None, landing_visible=True, order=7),
)


@dataclass(frozen=True)
class StatusRow:
    """Normalized public model status row from GET /v1/models/status."""

    model_id: str
    display_name: str
    provider_family: str
    status: str
    sample_size: int
    failure_rate: float | None
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    tps: float | None
    has_cache: bool = False


@dataclass(frozen=True)
class RunSample:
    """Single streaming probe observation."""

    ok: bool
    ttft_ms: float | None = None
    total_ms: float | None = None
    completion_tokens: int = 0
    tps: float | None = None
    tokens_source: str = "none"
    http_status: int | None = None
    error: str | None = None


@dataclass(frozen=True)
class ProviderBenchmarkResult:
    """Aggregated streaming latency & throughput metrics for one provider."""

    provider_slug: str
    provider_name: str
    model: str
    runs_total: int
    runs_ok: int
    error_rate: float
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    total_p50_ms: float | None
    total_p95_ms: float | None
    tps_weighted: float | None
    tps_p50: float | None
    errors: tuple[str, ...] = field(default_factory=tuple)


# ── Pure math & formatting helpers ──────────────────────────────────────────


def percentile(values: Sequence[float], q: float) -> float | None:
    """Compute linear-interpolated percentile (0 <= q <= 100).

    Matches PostgreSQL ``PERCENTILE_CONT(q / 100)`` and NumPy linear method.
    Returns ``None`` on an empty sequence.
    """
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"Percentile q must be in [0, 100], got {q!r}")
    clean = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    rank = (q / 100.0) * (len(clean) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return clean[lo]
    frac = rank - lo
    return clean[lo] + (clean[hi] - clean[lo]) * frac


def usd_to_rub(usd: float | None, usd_rub_rate: float) -> float | None:
    """Convert USD per 1M tokens to RUB per 1M tokens using the CBR rate."""
    if usd is None or not math.isfinite(usd):
        return None
    if not math.isfinite(usd_rub_rate) or usd_rub_rate <= 0:
        raise ValueError(f"Invalid USD/RUB rate: {usd_rub_rate!r}")
    return usd * usd_rub_rate


def format_rub(value_rub: float | None) -> str:
    """Format RUB amount cleanly for Russian engineering tables."""
    if value_rub is None or not math.isfinite(value_rub):
        return "—"
    if value_rub < 5.0:
        return f"{value_rub:.2f}".replace(".", ",") + " ₽"
    if value_rub < 1000.0:
        return f"{value_rub:.1f}".replace(".", ",") + " ₽"
    whole = f"{round(value_rub):,}".replace(",", " ")
    return f"{whole} ₽"


def format_usd(value_usd: float | None) -> str:
    """Format USD per 1M tokens cleanly (at least 2 decimals, up to 4 when needed)."""
    if value_usd is None or not math.isfinite(value_usd):
        return "—"
    if value_usd == 0:
        return "$0"
    formatted = f"{value_usd:.4f}".rstrip("0")
    whole, _, frac = formatted.partition(".")
    if len(frac) < 2:
        frac = frac.ljust(2, "0")
    return f"${whole}.{frac}"


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


# ── Public API payload parsers ──────────────────────────────────────────────


def parse_fx_rate(payload: Any) -> tuple[float, str, str | None]:
    """Parse ``GET /v1/public/fx-rate`` response -> ``(usd_rub, source, updated_at)``."""
    if not isinstance(payload, dict):
        raise ValueError("FX rate payload must be a JSON object")
    rate = _to_float(payload.get("usd_rub"))
    if rate is None or rate <= 0:
        raise ValueError(f"Invalid usd_rub in FX payload: {payload.get('usd_rub')!r}")
    source = str(payload.get("source") or "unknown")
    updated_at = payload.get("updated_at")
    return rate, source, str(updated_at) if updated_at else None


def parse_landing_pricing(payload: Any) -> list[PriceRow]:
    """Parse ``GET /v1/public/landing-pricing?include_all=true`` payload."""
    if not isinstance(payload, dict):
        return []
    raw_rows = payload.get("rows")
    if not isinstance(raw_rows, list):
        return []

    parsed: list[PriceRow] = []
    for item in raw_rows:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("model_id") or "").strip()
        if not model_id:
            continue
        order_raw = _to_float(item.get("order"))
        parsed.append(
            PriceRow(
                model_id=model_id,
                provider=str(item.get("provider") or "unknown").strip(),
                input_usd=_to_float(item.get("our_input_price_per_1m")),
                output_usd=_to_float(item.get("our_output_price_per_1m")),
                cache_usd=_to_float(item.get("our_cache_price_per_1m")),
                official_input_usd=_to_float(item.get("competitor_input_price_per_1m")),
                official_output_usd=_to_float(item.get("competitor_output_price_per_1m")),
                landing_visible=bool(item.get("landing_visible", False)),
                order=int(order_raw) if order_raw is not None else 9999,
            )
        )
    parsed.sort(key=lambda r: (not r.landing_visible, r.order, r.model_id))
    return parsed


def parse_models_status(payload: Any) -> tuple[str | None, int | None, list[StatusRow]]:
    """Parse ``GET /v1/models/status`` response.

    Supports both AggreGate's nested stat objects
    (``ttft_ms: {"p50": ..., "p95": ..., "samples": ...}``, ``tps: {"value": ...}``)
    and plain numeric values defensively.
    """
    if not isinstance(payload, dict):
        return None, None, []
    as_of = str(payload["as_of"]) if payload.get("as_of") else None
    window_raw = _to_float(payload.get("window_s"))
    window_s = int(window_raw) if window_raw is not None else None
    raw_models = payload.get("models")
    if not isinstance(raw_models, list):
        return as_of, window_s, []

    rows: list[StatusRow] = []
    for item in raw_models:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id") or item.get("model") or "").strip()
        if not model_id:
            continue
        ttft_obj = item.get("ttft_ms")
        if isinstance(ttft_obj, dict):
            ttft_p50 = _to_float(ttft_obj.get("p50"))
            ttft_p95 = _to_float(ttft_obj.get("p95"))
        else:
            ttft_p50 = _to_float(ttft_obj)
            ttft_p95 = None

        tps_obj = item.get("tps")
        if isinstance(tps_obj, dict):
            tps_val = _to_float(tps_obj.get("value"))
        else:
            tps_val = _to_float(tps_obj)

        sample_raw = _to_float(item.get("sample_size"))
        rows.append(
            StatusRow(
                model_id=model_id,
                display_name=str(item.get("display_name") or model_id),
                provider_family=str(item.get("provider_family") or "unknown"),
                status=str(item.get("status") or "unknown"),
                sample_size=int(sample_raw) if sample_raw is not None else 0,
                failure_rate=_to_float(item.get("failure_rate")),
                ttft_p50_ms=ttft_p50,
                ttft_p95_ms=ttft_p95,
                tps=tps_val,
                has_cache=bool(item.get("has_cache", False)),
            )
        )
    return as_of, window_s, rows


# ── SSE streaming & aggregation ─────────────────────────────────────────────


def parse_sse_line(line: str) -> tuple[str | None, int | None, bool]:
    """Parse one SSE line from an OpenAI-compatible ``/chat/completions`` stream.

    Returns ``(delta_text, completion_tokens_from_usage, is_done)``.
    """
    stripped = line.strip()
    if not stripped or stripped.startswith(":"):
        return None, None, False
    if not stripped.startswith("data:"):
        return None, None, False
    payload_str = stripped[5:].strip()
    if payload_str == "[DONE]":
        return None, None, True
    try:
        chunk = json.loads(payload_str)
    except json.JSONDecodeError:
        return None, None, False
    if not isinstance(chunk, dict):
        return None, None, False

    completion_tokens: int | None = None
    usage = chunk.get("usage")
    if isinstance(usage, dict):
        ct = usage.get("completion_tokens")
        if isinstance(ct, int) and ct >= 0:
            completion_tokens = ct

    delta_text: str | None = None
    choices = chunk.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            delta = first.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if isinstance(content, str) and content:
                    delta_text = content
                else:
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(reasoning, str) and reasoning:
                        delta_text = reasoning
    return delta_text, completion_tokens, False


def estimate_tokens_from_text(text: str) -> int:
    """Conservative fallback token estimate when upstream omits streaming usage."""
    stripped = text.strip()
    if not stripped:
        return 0
    # Cyrillic averages ~2.5-3.2 chars/token; ASCII ~4 chars/token.
    cyrillic = sum(1 for ch in stripped if "\u0400" <= ch <= "\u04ff")
    ratio = 3.0 if cyrillic > len(stripped) * 0.3 else 4.0
    return max(1, round(len(stripped) / ratio))


def summarize_runs(
    provider_slug: str,
    provider_name: str,
    model: str,
    samples: Sequence[RunSample],
    *,
    min_tps_tokens: int = MIN_TPS_COMPLETION_TOKENS,
) -> ProviderBenchmarkResult:
    """Aggregate per-request samples into honest p50/p95 TTFT, latency & TPS."""
    runs_total = len(samples)
    ok_samples = [s for s in samples if s.ok]
    runs_ok = len(ok_samples)
    error_rate = (runs_total - runs_ok) / runs_total if runs_total > 0 else 1.0

    ttfts = [s.ttft_ms for s in ok_samples if s.ttft_ms is not None]
    totals = [s.total_ms for s in ok_samples if s.total_ms is not None]

    # Prefer samples with >= min_tps_tokens so fixed overhead doesn't distort TPS.
    qualified_tps = [
        s
        for s in ok_samples
        if s.ttft_ms is not None
        and s.total_ms is not None
        and s.total_ms > s.ttft_ms
        and s.completion_tokens >= min_tps_tokens
    ]
    if not qualified_tps:
        qualified_tps = [
            s
            for s in ok_samples
            if s.ttft_ms is not None
            and s.total_ms is not None
            and s.total_ms > s.ttft_ms
            and s.completion_tokens > 0
        ]

    tps_weighted: float | None = None
    per_run_tps: list[float] = []
    if qualified_tps:
        total_tokens = sum(s.completion_tokens for s in qualified_tps)
        total_gen_s = sum((s.total_ms - s.ttft_ms) / 1000.0 for s in qualified_tps if s.total_ms is not None and s.ttft_ms is not None)
        if total_gen_s > 0 and total_tokens > 0:
            tps_weighted = round(total_tokens / total_gen_s, 2)
        for s in qualified_tps:
            assert s.total_ms is not None and s.ttft_ms is not None
            gen_s = (s.total_ms - s.ttft_ms) / 1000.0
            if gen_s > 0:
                per_run_tps.append(s.completion_tokens / gen_s)

    p50_ttft = percentile(ttfts, 50)
    p95_ttft = percentile(ttfts, 95)
    p50_total = percentile(totals, 50)
    p95_total = percentile(totals, 95)
    p50_tps = percentile(per_run_tps, 50)

    errors = tuple(
        s.error or f"HTTP {s.http_status}"
        for s in samples
        if not s.ok
    )

    return ProviderBenchmarkResult(
        provider_slug=provider_slug,
        provider_name=provider_name,
        model=model,
        runs_total=runs_total,
        runs_ok=runs_ok,
        error_rate=round(error_rate, 4),
        ttft_p50_ms=round(p50_ttft, 1) if p50_ttft is not None else None,
        ttft_p95_ms=round(p95_ttft, 1) if p95_ttft is not None else None,
        total_p50_ms=round(p50_total, 1) if p50_total is not None else None,
        total_p95_ms=round(p95_total, 1) if p95_total is not None else None,
        tps_weighted=tps_weighted,
        tps_p50=round(p50_tps, 2) if p50_tps is not None else None,
        errors=errors,
    )


# ── HTTP transport (httpx primary + urllib stdlib fallback) ─────────────────


def _urllib_get_json_sync(url: str, timeout_s: float) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": f"cis-llm-api-benchmark/{__version__}",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        return json.loads(body)


async def fetch_json(
    url: str,
    *,
    timeout_s: float = 15.0,
    use_urllib_fallback: bool = False,
) -> Any:
    """Fetch JSON asynchronously via ``httpx`` or stdlib ``urllib`` fallback."""
    if httpx is not None and not use_urllib_fallback:
        async with httpx.AsyncClient(
            timeout=timeout_s,
            follow_redirects=True,
            headers={
                "Accept": "application/json",
                "User-Agent": f"cis-llm-api-benchmark/{__version__}",
            },
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()
    return await asyncio.to_thread(_urllib_get_json_sync, url, timeout_s)


def _urllib_stream_probe_sync(
    url: str,
    api_key: str,
    body: dict[str, Any],
    timeout_s: float,
) -> RunSample:
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": f"cis-llm-api-benchmark/{__version__}",
        },
        method="POST",
    )
    t_start = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    usage_tokens: int | None = None

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status_code = int(getattr(resp, "status", 200))
            if status_code >= 400:
                return RunSample(ok=False, http_status=status_code, error=f"HTTP {status_code}")
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace")
                delta_text, ct, is_done = parse_sse_line(line)
                if delta_text is not None:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    chunks.append(delta_text)
                if ct is not None:
                    usage_tokens = ct
                if is_done:
                    break
    except urllib.error.HTTPError as exc:
        return RunSample(ok=False, http_status=exc.code, error=f"HTTP {exc.code}: {exc.reason}")
    except Exception as exc:
        return RunSample(ok=False, error=f"{type(exc).__name__}: {exc}")

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return _finalize_stream_sample(ttft_ms, total_ms, chunks, usage_tokens, status_code=200)


def _finalize_stream_sample(
    ttft_ms: float | None,
    total_ms: float,
    chunks: list[str],
    usage_tokens: int | None,
    *,
    status_code: int,
) -> RunSample:
    full_text = "".join(chunks)
    if ttft_ms is None and not full_text:
        return RunSample(
            ok=False,
            total_ms=round(total_ms, 1),
            http_status=status_code,
            error="Empty stream (no content tokens received)",
        )
    if usage_tokens is not None and usage_tokens > 0:
        tokens = usage_tokens
        tokens_source = "usage"
    else:
        tokens = estimate_tokens_from_text(full_text)
        tokens_source = "estimated"

    tps: float | None = None
    if ttft_ms is not None and total_ms > ttft_ms and tokens > 0:
        tps = round(tokens / ((total_ms - ttft_ms) / 1000.0), 2)

    return RunSample(
        ok=True,
        ttft_ms=round(ttft_ms, 1) if ttft_ms is not None else round(total_ms, 1),
        total_ms=round(total_ms, 1),
        completion_tokens=tokens,
        tps=tps,
        tokens_source=tokens_source,
        http_status=status_code,
    )


async def probe_streaming_once(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    include_usage: bool = True,
) -> RunSample:
    """Run one streaming ``POST /chat/completions`` probe and time TTFT & TPS."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": True,
    }
    if include_usage:
        body["stream_options"] = {"include_usage": True}

    if httpx is None:
        return await asyncio.to_thread(_urllib_stream_probe_sync, url, api_key, body, timeout_s)

    t_start = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    usage_tokens: int | None = None

    try:
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
            async with client.stream(
                "POST",
                url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                    "User-Agent": f"cis-llm-api-benchmark/{__version__}",
                },
                json=body,
            ) as resp:
                if resp.status_code == 400 and include_usage:
                    # Some older OpenAI-compatible gateways reject stream_options.
                    return await probe_streaming_once(
                        base_url,
                        api_key,
                        model,
                        prompt,
                        max_tokens=max_tokens,
                        timeout_s=timeout_s,
                        include_usage=False,
                    )
                if resp.status_code >= 400:
                    err_body = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                    return RunSample(
                        ok=False,
                        http_status=resp.status_code,
                        error=f"HTTP {resp.status_code}: {err_body.strip() or 'request failed'}",
                    )
                async for line in resp.aiter_lines():
                    delta_text, ct, is_done = parse_sse_line(line)
                    if delta_text is not None:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t_start) * 1000.0
                        chunks.append(delta_text)
                    if ct is not None:
                        usage_tokens = ct
                    if is_done:
                        break
    except Exception as exc:
        return RunSample(ok=False, error=f"{type(exc).__name__}: {exc}")

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return _finalize_stream_sample(ttft_ms, total_ms, chunks, usage_tokens, status_code=200)


async def benchmark_provider(
    provider: ProviderSpec,
    api_key: str,
    *,
    model: str | None = None,
    runs: int = DEFAULT_RUNS,
    prompt: str = DEFAULT_PROMPT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    probe_fn: Callable[..., Any] = probe_streaming_once,
) -> ProviderBenchmarkResult:
    """Execute ``runs`` sequential streaming probes for one provider."""
    chosen_model = model or provider.default_model
    base_url = provider.resolve_base_url()
    samples: list[RunSample] = []
    for _ in range(runs):
        sample = await probe_fn(
            base_url=base_url,
            api_key=api_key,
            model=chosen_model,
            prompt=prompt,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
        samples.append(sample)
    return summarize_runs(provider.slug, provider.name, chosen_model, samples)


# ── Public data collection ──────────────────────────────────────────────────


@dataclass
class PublicSnapshot:
    """Collected public pricing, CBR FX rate, and live status snapshot."""

    usd_rub: float
    fx_source: str
    fx_updated_at: str | None
    pricing_rows: list[PriceRow]
    status_as_of: str | None
    status_window_s: int | None
    status_rows: list[StatusRow]
    is_live_pricing: bool
    warnings: list[str] = field(default_factory=list)


async def collect_public_snapshot(
    *,
    window_s: int = 3600,
    timeout_s: float = 15.0,
    fetcher: Callable[..., Any] = fetch_json,
) -> PublicSnapshot:
    """Fetch public pricing, CBR FX rate, and status from ``api.aggregate.surf``."""
    warnings: list[str] = []
    status_url = f"{AGGREGATE_PUBLIC_STATUS_URL}?window={window_s}"

    fx_task = fetcher(AGGREGATE_PUBLIC_FX_URL, timeout_s=timeout_s)
    pricing_task = fetcher(AGGREGATE_PUBLIC_PRICING_URL, timeout_s=timeout_s)
    status_task = fetcher(status_url, timeout_s=timeout_s)

    fx_res, pricing_res, status_res = await asyncio.gather(
        fx_task, pricing_task, status_task, return_exceptions=True
    )

    if isinstance(fx_res, Exception):
        usd_rub = DEFAULT_FALLBACK_FX_RATE
        fx_source = f"fallback ({DEFAULT_FALLBACK_FX_DATE})"
        fx_updated_at = DEFAULT_FALLBACK_FX_DATE
        warnings.append(f"FX endpoint unavailable ({fx_res}); using fallback {usd_rub:.2f} ₽/USD.")
    else:
        try:
            usd_rub, fx_source, fx_updated_at = parse_fx_rate(fx_res)
        except Exception as exc:
            usd_rub = DEFAULT_FALLBACK_FX_RATE
            fx_source = f"fallback ({DEFAULT_FALLBACK_FX_DATE})"
            fx_updated_at = DEFAULT_FALLBACK_FX_DATE
            warnings.append(f"FX payload parse error ({exc}); using fallback {usd_rub:.2f} ₽/USD.")

    is_live_pricing = False
    if isinstance(pricing_res, Exception):
        pricing_rows = list(REFERENCE_PRICING_SNAPSHOT)
        warnings.append(f"Pricing endpoint unavailable ({pricing_res}); using snapshot ({DEFAULT_FALLBACK_FX_DATE}).")
    else:
        parsed_prices = parse_landing_pricing(pricing_res)
        if parsed_prices:
            pricing_rows = parsed_prices
            is_live_pricing = True
        else:
            pricing_rows = list(REFERENCE_PRICING_SNAPSHOT)
            warnings.append("Pricing endpoint returned 0 rows; using reference snapshot.")

    status_as_of: str | None = None
    status_window_s: int | None = None
    status_rows: list[StatusRow] = []
    if isinstance(status_res, Exception):
        warnings.append(f"Status endpoint unavailable ({status_res}); skipping live health section.")
    else:
        status_as_of, status_window_s, status_rows = parse_models_status(status_res)

    return PublicSnapshot(
        usd_rub=usd_rub,
        fx_source=fx_source,
        fx_updated_at=fx_updated_at,
        pricing_rows=pricing_rows,
        status_as_of=status_as_of,
        status_window_s=status_window_s,
        status_rows=status_rows,
        is_live_pricing=is_live_pricing,
        warnings=warnings,
    )


def build_offline_snapshot() -> PublicSnapshot:
    """Build deterministic snapshot for ``--dry-run`` with zero network I/O."""
    return PublicSnapshot(
        usd_rub=DEFAULT_FALLBACK_FX_RATE,
        fx_source=f"cbr-snapshot ({DEFAULT_FALLBACK_FX_DATE})",
        fx_updated_at=DEFAULT_FALLBACK_FX_DATE,
        pricing_rows=list(REFERENCE_PRICING_SNAPSHOT),
        status_as_of=None,
        status_window_s=None,
        status_rows=[],
        is_live_pricing=False,
        warnings=[],
    )


# ── Markdown report rendering ───────────────────────────────────────────────


def _find_price_row(rows: Iterable[PriceRow], exact_id: str, prefix: str) -> PriceRow | None:
    row_list = list(rows)
    for row in row_list:
        if row.model_id == exact_id:
            return row
    for row in row_list:
        if row.model_id.startswith(prefix):
            return row
    return None


def render_markdown_report(
    snapshot: PublicSnapshot,
    live_results: Sequence[ProviderBenchmarkResult] = (),
    *,
    mode: str = "public-only",
    generated_at: datetime | None = None,
    max_price_rows: int = 25,
) -> str:
    """Render a clean, engineering-oriented Markdown benchmark report."""
    ts = (generated_at or datetime.now(timezone.utc)).strftime("%Y-%m-%d %H:%M UTC")
    transport = "httpx (async)" if httpx is not None else "urllib (stdlib fallback)"

    ds_row = _find_price_row(snapshot.pricing_rows, "deepseek-v4.1-flash", "deepseek")
    sonnet_row = _find_price_row(snapshot.pricing_rows, "claude-sonnet-4.6", "claude-sonnet")

    agg_ds_out = (
        format_rub(usd_to_rub(ds_row.output_usd, snapshot.usd_rub))
        if ds_row and ds_row.output_usd is not None
        else "4,20 ₽"
    )
    agg_sonnet_out = (
        format_rub(usd_to_rub(sonnet_row.output_usd, snapshot.usd_rub))
        if sonnet_row and sonnet_row.output_usd is not None
        else "172,8 ₽"
    )
    agg_min_topup = f"от $1 (~{math.ceil(snapshot.usd_rub)} ₽)"

    lines: list[str] = [
        "# CIS LLM API Benchmark Report",
        "",
        f"- **Generated:** `{ts}`",
        f"- **Mode:** `{mode}` | **HTTP client:** `{transport}`",
        f"- **FX rate (USD/RUB):** `1 USD = {snapshot.usd_rub:.2f} ₽` (`{snapshot.fx_source}`)",
        f"- **AggreGate AI pricing source:** `{'live API' if snapshot.is_live_pricing else 'offline reference snapshot'}`",
        "",
    ]

    if snapshot.warnings:
        lines.append("> **Notices:**")
        for warn in snapshot.warnings:
            lines.append(f"> - {warn}")
        lines.append("")

    # Section 1: Aggregator comparison in RUB
    lines.extend(
        [
            "## 1. Сравнение AI API-агрегаторов РФ и СНГ (₽ / 1M выходных токенов)",
            "",
            "| Сервис | DeepSeek V4.1 Flash (выход / 1M) | Claude Sonnet (выход / 1M) | Мин. пополнение | Оплата | Claude Code (`/v1/messages`) |",
            "| :--- | ---: | ---: | :--- | :--- | :--- |",
        ]
    )
    for p in PROVIDERS:
        if p.slug == "aggregate":
            ds_cell = f"**{agg_ds_out}**"
            sonnet_cell = f"**{agg_sonnet_out}**"
            topup_cell = agg_min_topup
            name_cell = f"**[{p.name}]({PRICING_COMPARE_URL})**"
        else:
            ds_cell = p.ref_deepseek_out_rub
            sonnet_cell = p.ref_sonnet_out_rub
            topup_cell = p.min_topup
            name_cell = p.name
        lines.append(
            f"| {name_cell} | {ds_cell} | {sonnet_cell} | {topup_cell} | {p.payment_methods} | {p.claude_code} |"
        )
    lines.extend(
        [
            "",
            "_Цены AggreGate AI получены из публичного эндпоинта `/v1/public/landing-pricing?include_all=true` "
            "и пересчитаны по курсу ЦБ РФ (`/v1/public/fx-rate`). Значения по конкурентам — открытые прайсы на ноябрь 2026 года "
            "(могут отличаться в зависимости от поколения Claude и выбранного канала)._",
            "",
        ]
    )

    # Section 2: Detailed live RUB price table (AggreGate AI)
    lines.extend(
        [
            "## 2. Детальный прайс моделей (₽ и $ за 1M токенов)",
            "",
            "| Модель (`model_id`) | Провайдер | Вход / 1M | Выход / 1M | Кэш чтения / 1M |",
            "| :--- | :--- | ---: | ---: | ---: |",
        ]
    )
    for row in snapshot.pricing_rows[:max_price_rows]:
        in_rub = format_rub(usd_to_rub(row.input_usd, snapshot.usd_rub))
        out_rub = format_rub(usd_to_rub(row.output_usd, snapshot.usd_rub))
        cache_rub = format_rub(usd_to_rub(row.cache_usd, snapshot.usd_rub))
        in_cell = f"{in_rub} ({format_usd(row.input_usd)})" if row.input_usd is not None else "—"
        out_cell = f"{out_rub} ({format_usd(row.output_usd)})" if row.output_usd is not None else "—"
        cache_cell = f"{cache_rub} ({format_usd(row.cache_usd)})" if row.cache_usd is not None else "—"
        lines.append(f"| `{row.model_id}` | {row.provider} | {in_cell} | {out_cell} | {cache_cell} |")
    lines.append("")

    # Section 3: Public status & telemetry
    if snapshot.status_rows:
        measured = [r for r in snapshot.status_rows if r.ttft_p50_ms is not None or r.tps is not None]
        display_status = (measured or snapshot.status_rows)[:15]
        lines.extend(
            [
                f"## 3. Живая телеметрия `/v1/models/status` (окно `{snapshot.status_window_s or 3600}s`)",
                "",
                f"_Срез на: `{snapshot.status_as_of or 'unknown'}`. Полная таблица в реальном времени: "
                f"[aggregate.surf/status]({STATUS_PAGE_URL})._",
                "",
                "| Модель | Статус | Выборка | Ошибки сервера | TTFT p50 (мс) | TTFT p95 (мс) | TPS (ток/с) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in display_status:
            fail_str = f"{s.failure_rate * 100:.2f}%" if s.failure_rate is not None else "—"
            p50_str = f"{s.ttft_p50_ms:.0f}" if s.ttft_p50_ms is not None else "—"
            p95_str = f"{s.ttft_p95_ms:.0f}" if s.ttft_p95_ms is not None else "—"
            tps_str = f"{s.tps:.1f}" if s.tps is not None else "—"
            lines.append(
                f"| `{s.model_id}` | `{s.status}` | {s.sample_size} | {fail_str} | {p50_str} | {p95_str} | {tps_str} |"
            )
        lines.append("")

    # Section 4: Live streaming benchmark
    if live_results:
        lines.extend(
            [
                "## 4. Результаты живых стриминговых замеров (`--live`)",
                "",
                "| Провайдер | Модель | Успешно | TTFT p50 (мс) | TTFT p95 (мс) | Total p50 (мс) | Total p95 (мс) | TPS (взв.) | TPS p50 |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for res in live_results:
            ttft50 = f"{res.ttft_p50_ms:.1f}" if res.ttft_p50_ms is not None else "—"
            ttft95 = f"{res.ttft_p95_ms:.1f}" if res.ttft_p95_ms is not None else "—"
            tot50 = f"{res.total_p50_ms:.1f}" if res.total_p50_ms is not None else "—"
            tot95 = f"{res.total_p95_ms:.1f}" if res.total_p95_ms is not None else "—"
            tps_w = f"{res.tps_weighted:.1f}" if res.tps_weighted is not None else "—"
            tps_50 = f"{res.tps_p50:.1f}" if res.tps_p50 is not None else "—"
            lines.append(
                f"| {res.provider_name} | `{res.model}` | {res.runs_ok}/{res.runs_total} | "
                f"{ttft50} | {ttft95} | {tot50} | {tot95} | {tps_w} | {tps_50} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Живые данные",
            "",
            f"- Сравнение цен в рублях (СБП): [{PRICING_COMPARE_URL}]({PRICING_COMPARE_URL})",
            f"- Статус моделей, TTFT и TPS в реальном времени: [{STATUS_PAGE_URL}]({STATUS_PAGE_URL})",
            "",
        ]
    )
    return "\n".join(lines)


# ── CLI ─────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmark.py",
        description=(
            "Reproducible TTFT, TPS, and RUB pricing benchmark for Russia & CIS AI API aggregators."
        ),
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--public-only",
        action="store_true",
        help="Query public pricing, CBR FX rate, and status endpoints without API keys (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Run N streaming requests against every provider with an API key set in environment.",
    )
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, environment detection, and RUB math without any network calls.",
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help=f"Number of streaming probes per provider in --live mode (default: {DEFAULT_RUNS}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model ID for all providers in --live mode (default: per-provider default).",
    )
    parser.add_argument(
        "--providers",
        type=str,
        default=None,
        help=(
            "Comma-separated provider slugs to benchmark in --live mode "
            f"(available: {', '.join(PROVIDER_MAP)})."
        ),
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help="Prompt text for streaming probes in --live mode.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"max_tokens for streaming probes (default: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--window",
        type=int,
        choices=(900, 3600, 86400),
        default=3600,
        help="Observation window in seconds for /v1/models/status (default: 3600).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"HTTP timeout in seconds (default: {DEFAULT_TIMEOUT_S}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write generated Markdown report to this file path (e.g. results.md).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optionally save raw benchmark data as JSON.",
    )
    return parser


def select_providers(slugs_csv: str | None) -> list[ProviderSpec]:
    if not slugs_csv:
        return list(PROVIDERS)
    selected: list[ProviderSpec] = []
    for raw in slugs_csv.split(","):
        slug = raw.strip().lower()
        if not slug:
            continue
        if slug not in PROVIDER_MAP:
            valid = ", ".join(PROVIDER_MAP)
            raise ValueError(f"Unknown provider slug {slug!r}. Valid slugs: {valid}")
        selected.append(PROVIDER_MAP[slug])
    if not selected:
        raise ValueError("No valid provider slugs specified.")
    return selected


def _write_text_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


async def run_cli(args: argparse.Namespace) -> int:
    if args.runs < 1:
        print("Error: --runs must be >= 1", file=sys.stderr)
        return 2
    if args.max_tokens < 1:
        print("Error: --max-tokens must be >= 1", file=sys.stderr)
        return 2
    if args.timeout <= 0:
        print("Error: --timeout must be > 0", file=sys.stderr)
        return 2

    try:
        chosen_providers = select_providers(args.providers)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    # 1. Dry-run: zero network calls
    if args.dry_run:
        snapshot = build_offline_snapshot()
        print(f"[dry-run] cis-llm-api-benchmark v{__version__}")
        print(f"[dry-run] HTTP backend: {'httpx' if httpx is not None else 'urllib (stdlib fallback)'}")
        print(f"[dry-run] Reference FX: 1 USD = {snapshot.usd_rub:.2f} ₽ ({snapshot.fx_source})")
        print(f"[dry-run] Reference models validated: {len(snapshot.pricing_rows)}")
        print("[dry-run] Provider configuration (secrets are never printed):")
        for p in chosen_providers:
            key_present = p.resolve_api_key() is not None
            status = "configured" if key_present else "not set"
            env_hint = " / ".join(p.env_vars)
            print(
                f"  - {p.slug:10s} ({p.name:12s}) | env: {env_hint:32s} | "
                f"key: {status:10s} | base_url: {p.resolve_base_url()}"
            )
        if args.out is not None:
            report = render_markdown_report(snapshot, mode="dry-run")
            _write_text_file(args.out, report)
            print(f"[dry-run] Wrote preview report to {args.out}")
        if args.json_out is not None:
            payload = {
                "mode": "dry-run",
                "usd_rub": snapshot.usd_rub,
                "pricing_rows": [asdict(r) for r in snapshot.pricing_rows],
            }
            _write_text_file(args.json_out, json.dumps(payload, ensure_ascii=False, indent=2))
            print(f"[dry-run] Wrote preview JSON to {args.json_out}")
        print("[dry-run] OK — configuration valid, 0 network calls made.")
        return 0

    # 2. Live streaming mode
    if args.live:
        configured: list[tuple[ProviderSpec, str]] = []
        for p in chosen_providers:
            key = p.resolve_api_key()
            if key:
                configured.append((p, key))

        if not configured:
            env_list = ", ".join(p.env_vars[0] for p in chosen_providers)
            print(
                "No API keys found in environment for --live mode.\n"
                f"Export at least one of: {env_list}\n"
                "Or run with --public-only for keyless RUB pricing & status checks.",
                file=sys.stderr,
            )
            return 1

        snapshot = await collect_public_snapshot(window_s=args.window, timeout_s=min(args.timeout, 15.0))
        tasks = [
            benchmark_provider(
                p,
                api_key,
                model=args.model,
                runs=args.runs,
                prompt=args.prompt,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout,
            )
            for p, api_key in configured
        ]
        live_results = await asyncio.gather(*tasks)
        report = render_markdown_report(snapshot, live_results=live_results, mode="live")
        if args.out is not None:
            _write_text_file(args.out, report)
            print(f"Saved Markdown report to {args.out}")
        else:
            print(report)
        if args.json_out is not None:
            payload = {
                "mode": "live",
                "usd_rub": snapshot.usd_rub,
                "fx_source": snapshot.fx_source,
                "pricing_rows": [asdict(r) for r in snapshot.pricing_rows],
                "live_results": [asdict(r) for r in live_results],
            }
            _write_text_file(args.json_out, json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    # 3. Public-only mode (default)
    snapshot = await collect_public_snapshot(window_s=args.window, timeout_s=min(args.timeout, 20.0))
    report = render_markdown_report(snapshot, mode="public-only")
    if args.out is not None:
        _write_text_file(args.out, report)
        print(f"Saved Markdown report to {args.out}")
    else:
        print(report)
    if args.json_out is not None:
        payload = {
            "mode": "public-only",
            "usd_rub": snapshot.usd_rub,
            "fx_source": snapshot.fx_source,
            "fx_updated_at": snapshot.fx_updated_at,
            "is_live_pricing": snapshot.is_live_pricing,
            "pricing_rows": [asdict(r) for r in snapshot.pricing_rows],
            "status_as_of": snapshot.status_as_of,
            "status_window_s": snapshot.status_window_s,
            "status_rows": [asdict(r) for r in snapshot.status_rows],
            "warnings": snapshot.warnings,
        }
        _write_text_file(args.json_out, json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
