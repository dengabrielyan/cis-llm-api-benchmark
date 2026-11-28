"""Unit tests for cis-llm-api-benchmark."""
from __future__ import annotations

import asyncio
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

# Allow running pytest either from repo root or from oss/cis-llm-api-benchmark/
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmark  # noqa: E402


def test_percentile_p50_and_p95_linear_interpolation() -> None:
    assert benchmark.percentile([], 50) is None
    assert benchmark.percentile([123.4], 50) == pytest.approx(123.4)
    assert benchmark.percentile([123.4], 95) == pytest.approx(123.4)

    # 5 sorted values: [100, 200, 300, 400, 1000]
    # p50 -> index 2.0 -> 300.0
    # p95 -> rank = 0.95 * 4 = 3.8 -> 400 + 0.8 * (1000 - 400) = 880.0
    vals = [400.0, 100.0, 1000.0, 200.0, 300.0]
    assert benchmark.percentile(vals, 50) == pytest.approx(300.0)
    assert benchmark.percentile(vals, 95) == pytest.approx(880.0)

    # Even length: [10, 20, 30, 40] -> p50 = 25.0
    assert benchmark.percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)

    with pytest.raises(ValueError):
        benchmark.percentile([1.0, 2.0], 101.0)


def test_summarize_runs_p50_p95_ttft_and_weighted_tps() -> None:
    samples = [
        benchmark.RunSample(ok=True, ttft_ms=200.0, total_ms=1200.0, completion_tokens=100, tps=100.0),
        benchmark.RunSample(ok=True, ttft_ms=250.0, total_ms=1250.0, completion_tokens=100, tps=100.0),
        benchmark.RunSample(ok=True, ttft_ms=300.0, total_ms=2300.0, completion_tokens=100, tps=50.0),
        benchmark.RunSample(ok=True, ttft_ms=350.0, total_ms=1350.0, completion_tokens=100, tps=100.0),
        benchmark.RunSample(ok=True, ttft_ms=800.0, total_ms=2800.0, completion_tokens=200, tps=100.0),
        # Failed run must NOT pollute TTFT/TPS percentiles
        benchmark.RunSample(ok=False, ttft_ms=9999.0, total_ms=9999.0, http_status=502, error="HTTP 502"),
    ]
    res = benchmark.summarize_runs("aggregate", "AggreGate AI", "deepseek-v4.1-flash", samples)

    assert res.runs_total == 6
    assert res.runs_ok == 5
    assert res.error_rate == pytest.approx(1 / 6, abs=1e-4)
    assert res.errors == ("HTTP 502",)

    # TTFTs of ok runs: [200, 250, 300, 350, 800] -> p50 = 300.0, p95 = 350 + 0.8 * 450 = 710.0
    assert res.ttft_p50_ms == pytest.approx(300.0)
    assert res.ttft_p95_ms == pytest.approx(710.0)

    # Totals of ok runs: [1200, 1250, 1350, 2300, 2800] -> p50 = 1350.0, p95 = 2300 + 0.8 * 500 = 2700.0
    assert res.total_p50_ms == pytest.approx(1350.0)
    assert res.total_p95_ms == pytest.approx(2700.0)

    # Weighted TPS = sum(tokens) / sum((total - ttft) / 1000)
    # tokens = 100+100+100+100+200 = 600; gen_s = 1+1+2+1+2 = 7s -> 85.71 tok/s
    assert res.tps_weighted == pytest.approx(600 / 7.0, abs=0.02)
    assert res.tps_p50 == pytest.approx(100.0)


def test_summarize_runs_short_completion_guard() -> None:
    samples = [
        # Very short 4-token response (noisy 4 tok / 2s = 2 tok/s) should be ignored when >=16-token runs exist
        benchmark.RunSample(ok=True, ttft_ms=100.0, total_ms=2100.0, completion_tokens=4),
        benchmark.RunSample(ok=True, ttft_ms=200.0, total_ms=1200.0, completion_tokens=80),
        benchmark.RunSample(ok=True, ttft_ms=200.0, total_ms=1200.0, completion_tokens=120),
    ]
    res = benchmark.summarize_runs("aggregate", "AggreGate AI", "deepseek-v4.1-flash", samples)
    assert res.tps_weighted == pytest.approx(100.0)


def test_parse_landing_pricing_and_ordering() -> None:
    payload = {
        "rows": [
            {
                "model_id": "gpt-6.2-astra",
                "provider": "openai",
                "our_input_price_per_1m": 1.04,
                "our_output_price_per_1m": 5.20,
                "our_cache_price_per_1m": None,
                "competitor_input_price_per_1m": 2.50,
                "competitor_output_price_per_1m": 10.0,
                "order": 6,
                "landing_visible": True,
            },
            {
                "model_id": "deepseek-v4.1-flash",
                "provider": "deepseek",
                "our_input_price_per_1m": 0.017,
                "our_output_price_per_1m": 0.051,
                "our_cache_price_per_1m": 0.0017,
                "competitor_input_price_per_1m": 0.14,
                "competitor_output_price_per_1m": 0.28,
                "order": 0,
                "landing_visible": True,
            },
            {
                "model_id": "non-landing-model",
                "provider": "google",
                "our_input_price_per_1m": "0.28",
                "our_output_price_per_1m": "1.68",
                "order": 1,
                "landing_visible": False,
            },
            # Malformed rows should be safely ignored
            {"model_id": "", "provider": "broken"},
            "not-a-dict",
        ]
    }
    rows = benchmark.parse_landing_pricing(payload)
    assert [r.model_id for r in rows] == [
        "deepseek-v4.1-flash",
        "gpt-6.2-astra",
        "non-landing-model",
    ]
    ds = rows[0]
    assert ds.input_usd == pytest.approx(0.017)
    assert ds.output_usd == pytest.approx(0.051)
    assert ds.cache_usd == pytest.approx(0.0017)
    assert ds.output_saving_pct() == 82


def test_fx_rate_parsing_and_usd_to_rub_conversion() -> None:
    rate, source, updated = benchmark.parse_fx_rate(
        {
            "usd_rub": 82.2732,
            "source": "cbr",
            "updated_at": "2026-11-28T04:00:02+00:00",
        }
    )
    assert rate == pytest.approx(82.2732)
    assert source == "cbr"
    assert updated == "2026-11-28T04:00:02+00:00"

    # Verify RUB conversion on reference 28.11.2026 prices (rate = 82.27)
    cbr = 82.27
    assert benchmark.format_rub(benchmark.usd_to_rub(0.017, cbr)) == "1,40 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(0.051, cbr)) == "4,20 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(0.0017, cbr)) == "0,14 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(0.42, cbr)) == "34,6 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(2.10, cbr)) == "172,8 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(1.625, cbr)) == "133,7 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(5.525, 82.2732)) == "454,6 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(0.14, cbr)) == "11,5 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(0.70, cbr)) == "57,6 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(0.13, cbr)) == "10,7 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(0.78, cbr)) == "64,2 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(0.65, cbr)) == "53,5 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(3.90, cbr)) == "320,9 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(1.04, cbr)) == "85,6 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(5.20, cbr)) == "427,8 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(0.28, cbr)) == "23,0 ₽"
    assert benchmark.format_rub(benchmark.usd_to_rub(1.68, cbr)) == "138,2 ₽"
    assert benchmark.format_rub(None) == "—"

    assert benchmark.format_usd(0.0017) == "$0.0017"
    assert benchmark.format_usd(0.017) == "$0.017"
    assert benchmark.format_usd(0.1625) == "$0.1625"
    assert benchmark.format_usd(0.28) == "$0.28"
    assert benchmark.format_usd(0.70) == "$0.70"
    assert benchmark.format_usd(2.10) == "$2.10"
    assert benchmark.format_usd(5.525) == "$5.525"
    assert benchmark.format_usd(None) == "—"

    with pytest.raises(ValueError):
        benchmark.parse_fx_rate({"usd_rub": -5})
    with pytest.raises(ValueError):
        benchmark.usd_to_rub(1.0, 0.0)


def test_parse_models_status_nested_and_scalar() -> None:
    payload = {
        "as_of": "2026-11-28T07:00:00+00:00",
        "window_s": 3600,
        "models": [
            {
                "id": "claude-sonnet-4.6",
                "display_name": "Claude Sonnet 4.6",
                "provider_family": "anthropic",
                "status": "up",
                "sample_size": 45,
                "failure_rate": 0.0222,
                "ttft_ms": {"p50": 510.2, "p95": 980.4, "samples": 44},
                "tps": {"value": 74.5, "samples": 40},
                "has_cache": True,
            },
            {
                "id": "deepseek-v4.1-flash",
                "display_name": "DeepSeek V4.1 Flash",
                "provider_family": "deepseek",
                "status": "up",
                "sample_size": 25,
                "failure_rate": 0.0,
                "ttft_ms": 320.0,
                "tps": 118.4,
            },
            {
                "id": "low-traffic-model",
                "status": "unknown",
                "sample_size": 3,
                "failure_rate": None,
                "ttft_ms": None,
                "tps": None,
            },
        ],
    }
    as_of, window_s, rows = benchmark.parse_models_status(payload)
    assert as_of == "2026-11-28T07:00:00+00:00"
    assert window_s == 3600
    assert len(rows) == 3

    sonnet = rows[0]
    assert sonnet.ttft_p50_ms == pytest.approx(510.2)
    assert sonnet.ttft_p95_ms == pytest.approx(980.4)
    assert sonnet.tps == pytest.approx(74.5)
    assert sonnet.has_cache is True

    ds = rows[1]
    assert ds.ttft_p50_ms == pytest.approx(320.0)
    assert ds.ttft_p95_ms is None
    assert ds.tps == pytest.approx(118.4)

    low = rows[2]
    assert low.ttft_p50_ms is None
    assert low.tps is None


def test_parse_sse_line() -> None:
    assert benchmark.parse_sse_line(": keep-alive") == (None, None, False)
    assert benchmark.parse_sse_line("data: [DONE]") == (None, None, True)
    assert benchmark.parse_sse_line("data: not-json") == (None, None, False)

    text_line = 'data: {"choices":[{"delta":{"content":"Привет"}}]}'
    assert benchmark.parse_sse_line(text_line) == ("Привет", None, False)

    reason_line = 'data: {"choices":[{"delta":{"reasoning_content":"step 1"}}]}'
    assert benchmark.parse_sse_line(reason_line) == ("step 1", None, False)

    usage_line = 'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":87}}'
    assert benchmark.parse_sse_line(usage_line) == (None, 87, False)


def test_collect_public_snapshot_handles_partial_failure() -> None:
    async def fake_fetcher(url: str, *, timeout_s: float = 15.0) -> Any:
        if "fx-rate" in url:
            return {"usd_rub": 82.27, "source": "cbr", "updated_at": "2026-11-28T04:00:00+00:00"}
        if "landing-pricing" in url:
            return {
                "rows": [
                    {
                        "model_id": "deepseek-v4.1-flash",
                        "provider": "deepseek",
                        "our_input_price_per_1m": 0.017,
                        "our_output_price_per_1m": 0.051,
                        "our_cache_price_per_1m": 0.0017,
                        "landing_visible": True,
                        "order": 0,
                    }
                ]
            }
        raise RuntimeError("status endpoint timed out")

    snap = asyncio.run(benchmark.collect_public_snapshot(fetcher=fake_fetcher))
    assert snap.is_live_pricing is True
    assert snap.usd_rub == pytest.approx(82.27)
    assert len(snap.pricing_rows) == 1
    assert snap.status_rows == []
    assert len(snap.warnings) == 1
    assert "Status endpoint unavailable" in snap.warnings[0]


def test_render_markdown_report_contains_all_aggregators_and_utm() -> None:
    snap = benchmark.build_offline_snapshot()
    live = [
        benchmark.ProviderBenchmarkResult(
            provider_slug="aggregate",
            provider_name="AggreGate AI",
            model="deepseek-v4.1-flash",
            runs_total=5,
            runs_ok=5,
            error_rate=0.0,
            ttft_p50_ms=280.0,
            ttft_p95_ms=410.0,
            total_p50_ms=1450.0,
            total_p95_ms=1900.0,
            tps_weighted=112.4,
            tps_p50=110.2,
        )
    ]
    md = benchmark.render_markdown_report(
        snap,
        live_results=live,
        mode="live",
        generated_at=datetime(2026, 11, 28, 10, 0, tzinfo=timezone.utc),
    )

    for name in ("AggreGate AI", "Polza.ai", "RouterAI", "TKBK", "BotHub", "ProxyAPI", "AltRouter"):
        assert name in md
    assert "4,20 ₽" in md
    assert "172,8 ₽" in md
    assert "utm_source=github&utm_medium=oss&utm_campaign=cis_llm_benchmark" in md
    assert "https://aggregate.surf/pricing/compare?" in md
    assert "https://aggregate.surf/status?" in md
    assert "112.4" in md


def test_cli_dry_run_makes_zero_network_calls_and_never_leaks_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_value = "sk-ag-super-secret-do-not-print-99999"
    monkeypatch.setenv("AGGREGATE_API_KEY", secret_value)

    async def _forbid_async(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network call must not be made in --dry-run")

    def _forbid_sync(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("urllib.urlopen must not be called in --dry-run")

    monkeypatch.setattr(benchmark, "fetch_json", _forbid_async)
    monkeypatch.setattr(benchmark, "probe_streaming_once", _forbid_async)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_sync)

    out_md = tmp_path / "out" / "results.md"
    out_json = tmp_path / "out" / "results.json"

    rc = benchmark.main(["--dry-run", "--out", str(out_md), "--json-out", str(out_json)])
    captured = capsys.readouterr()

    assert rc == 0
    assert "0 network calls made" in captured.out
    assert secret_value not in captured.out
    assert secret_value not in captured.err

    md_text = out_md.read_text(encoding="utf-8")
    assert "AggreGate AI" in md_text
    assert "4,20 ₽" in md_text
    assert secret_value not in md_text

    json_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert json_data["mode"] == "dry-run"
    assert json_data["usd_rub"] == pytest.approx(82.27)
    assert len(json_data["pricing_rows"]) == 8


def test_cli_live_without_keys_exits_with_helpful_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for provider in benchmark.PROVIDERS:
        for var in provider.env_vars:
            monkeypatch.delenv(var, raising=False)

    rc = benchmark.main(["--live"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "No API keys found" in captured.err
    assert "AGGREGATE_API_KEY" in captured.err
