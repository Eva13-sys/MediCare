import argparse
import json
import statistics
import urllib.error
import urllib.parse
import urllib.request


def request(base_url, path, method="GET", data=None):
    body = None
    headers = {}

    if data is not None:
        body = urllib.parse.urlencode(data).encode("utf-8")
        headers["Content-Type"] = "application/x-www-form-urlencoded"

    request = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=body,
        headers=headers,
        method=method,
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def percentile(samples, percentile_value):
    ordered = sorted(samples)
    index = round((len(ordered) - 1) * percentile_value)
    return ordered[index]


def benchmark(base_url, runs):
    results = []

    for run in range(runs):
        status, payload = request(
            base_url,
            "/get",
            method="POST",
            data={"msg": "What are common symptoms of dehydration?"},
        )

        latency = payload.get("latency_ms")
        if status != 200 or latency is None:
            raise RuntimeError(f"Benchmark request failed: {status} {payload}")

        results.append(float(latency))
        print(f"Run {run + 1}/{runs}: {latency:.2f} ms")

    return {
        "requests": len(results),
        "avg_latency_ms": round(statistics.fmean(results), 2),
        "p50_latency_ms": round(percentile(results, 0.50), 2),
        "p95_latency_ms": round(percentile(results, 0.95), 2),
        "min_latency_ms": round(min(results), 2),
        "max_latency_ms": round(max(results), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Measure MediCare /get latency")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")

    _, health = request(args.url, "/health")
    if health.get("status") != "ok":
        raise RuntimeError("MediCare health check failed")

    summary = benchmark(args.url, args.runs)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except urllib.error.URLError as exc:
        raise SystemExit(f"Could not reach MediCare: {exc}")
