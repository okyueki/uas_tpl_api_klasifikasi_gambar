"""Repeatable single-stream HTTP benchmark client for /predict."""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import httpx

DEFAULT_FIXTURES = [
    ("tests/fixtures/golden_retriever.jpg", "image/jpeg"),
    ("tests/fixtures/coffee_mug.jpg", "image/jpeg"),
    ("tests/fixtures/banana.jpg", "image/jpeg"),
]


def percentile_linear(sorted_values: list[float], q: float) -> float:
    """Compute percentile using linear interpolation (Hyndman & Fan type 7)."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of empty sequence")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def wait_for_health(client: httpx.Client, base_url: str, timeout_s: float) -> None:
    """Poll GET /health until HTTP 200 is returned or timeout expires."""
    deadline = time.monotonic() + timeout_s
    last_error = "timeout"
    while time.monotonic() < deadline:
        try:
            resp = client.get(f"{base_url}/health")
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                return
            last_error = f"HTTP {resp.status_code}: {resp.text}"
        except httpx.HTTPError as exc:
            last_error = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"Service at {base_url}/health not ready within {timeout_s}s ({last_error})")


def run_benchmark(
    base_url: str,
    model_label: str,
    round_label: str,
    warmup: int,
    cycles: int,
    fixtures: list[tuple[str, str]],
    csv_out: Path | None,
    health_timeout: float,
) -> dict[str, object]:
    """Run warm-up and measured cycles sequentially against /predict."""
    loaded_fixtures: list[tuple[str, bytes, str]] = []
    for rel_path, mime in fixtures:
        path = Path(rel_path)
        loaded_fixtures.append((path.name, path.read_bytes(), mime))

    rows: list[dict[str, object]] = []
    latencies_ms: list[float] = []
    success_count = 0
    failure_count = 0

    with httpx.Client(trust_env=False, timeout=30.0) as client:
        wait_for_health(client, base_url, health_timeout)

        # Warm-up requests using the exact fixture sequence.
        for i in range(warmup):
            name, payload, mime = loaded_fixtures[i % len(loaded_fixtures)]
            resp = client.post(
                f"{base_url}/predict",
                files={"file": (name, payload, mime)},
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Warmup {i + 1} failed: HTTP {resp.status_code} {resp.text}")

        # Measured cycles: 1 active request at a time, batch size 1.
        for cycle in range(1, cycles + 1):
            for name, payload, mime in loaded_fixtures:
                t0 = time.perf_counter()
                status_code = 0
                pred_label = ""
                pred_conf = ""
                error_msg = ""
                ok = False
                try:
                    resp = client.post(
                        f"{base_url}/predict",
                        files={"file": (name, payload, mime)},
                    )
                    status_code = resp.status_code
                    if status_code == 200:
                        body = resp.json()
                        pred_label = str(body.get("label", ""))
                        pred_conf = f"{float(body.get('confidence', 0.0)):.6f}"
                        ok = True
                    else:
                        error_msg = resp.text
                except httpx.HTTPError as exc:
                    error_msg = str(exc)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                if ok:
                    success_count += 1
                    latencies_ms.append(elapsed_ms)
                else:
                    failure_count += 1

                rows.append(
                    {
                        "model": model_label,
                        "round": round_label,
                        "cycle": cycle,
                        "fixture": name,
                        "status_code": status_code,
                        "ok": ok,
                        "latency_ms": f"{elapsed_ms:.3f}",
                        "predicted_label": pred_label,
                        "confidence": pred_conf,
                        "error": error_msg,
                    }
                )

    if csv_out is not None and rows:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_out.exists()
        with csv_out.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

    sorted_lat = sorted(latencies_ms)
    median_ms = statistics.median(sorted_lat) if sorted_lat else float("nan")
    p95_ms = percentile_linear(sorted_lat, 95.0) if sorted_lat else float("nan")
    mean_ms = statistics.fmean(sorted_lat) if sorted_lat else float("nan")
    min_ms = sorted_lat[0] if sorted_lat else float("nan")
    max_ms = sorted_lat[-1] if sorted_lat else float("nan")

    summary = {
        "model": model_label,
        "round": round_label,
        "requests_total": success_count + failure_count,
        "success": success_count,
        "failure": failure_count,
        "median_ms": round(median_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "mean_ms": round(mean_ms, 3),
        "min_ms": round(min_ms, 3),
        "max_ms": round(max_ms, 3),
        "percentile_method": "linear_interpolation_R7",
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark /predict endpoint latency.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--round-label", default="R1")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--csv-out", type=Path, default=None)
    parser.add_argument("--health-timeout", type=float, default=30.0)
    args = parser.parse_args()

    summary = run_benchmark(
        base_url=args.base_url.rstrip("/"),
        model_label=args.model_label,
        round_label=args.round_label,
        warmup=args.warmup,
        cycles=args.cycles,
        fixtures=DEFAULT_FIXTURES,
        csv_out=args.csv_out,
        health_timeout=args.health_timeout,
    )
    print(summary)


if __name__ == "__main__":
    main()
