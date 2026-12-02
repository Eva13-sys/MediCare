from threading import Lock


MAX_SAMPLES = 1000

metrics_store = {
    "total_requests": 0,
    "total_latency": 0.0,
    "latencies": [],
    "per_endpoint": {},
}

_lock = Lock()


def _percentile(samples, percentile):
    if not samples:
        return 0.0

    ordered = sorted(samples)
    index = round((len(ordered) - 1) * percentile)
    return ordered[index]


def log_request(latency, endpoint):
    latency = round(float(latency), 2)

    with _lock:
        metrics_store["total_requests"] += 1
        metrics_store["total_latency"] += latency
        metrics_store["latencies"].append(latency)

        if len(metrics_store["latencies"]) > MAX_SAMPLES:
            metrics_store["latencies"].pop(0)

        endpoint_metrics = metrics_store["per_endpoint"].setdefault(
            endpoint,
            {"total_requests": 0, "total_latency": 0.0, "latencies": []},
        )
        endpoint_metrics["total_requests"] += 1
        endpoint_metrics["total_latency"] += latency
        endpoint_metrics["latencies"].append(latency)

        if len(endpoint_metrics["latencies"]) > MAX_SAMPLES:
            endpoint_metrics["latencies"].pop(0)


def get_metrics():
    with _lock:
        latencies = list(metrics_store["latencies"])
        total_requests = metrics_store["total_requests"]
        total_latency = metrics_store["total_latency"]

        per_endpoint = {}
        for endpoint, endpoint_metrics in metrics_store["per_endpoint"].items():
            samples = list(endpoint_metrics["latencies"])
            endpoint_requests = endpoint_metrics["total_requests"]
            endpoint_total_latency = endpoint_metrics["total_latency"]
            per_endpoint[endpoint] = {
                "total_requests": endpoint_requests,
                "avg_latency_ms": round(
                    endpoint_total_latency / endpoint_requests, 2
                ),
                "p50_latency_ms": round(_percentile(samples, 0.50), 2),
                "p95_latency_ms": round(_percentile(samples, 0.95), 2),
            }

    return {
        "total_requests": total_requests,
        "measured_requests": len(latencies),
        "avg_latency_ms": round(
            total_latency / total_requests, 2
        ) if total_requests else 0.0,
        "p50_latency_ms": round(_percentile(latencies, 0.50), 2),
        "p95_latency_ms": round(_percentile(latencies, 0.95), 2),
        "min_latency_ms": round(min(latencies), 2) if latencies else 0.0,
        "max_latency_ms": round(max(latencies), 2) if latencies else 0.0,
        "per_endpoint": per_endpoint,
    }


def reset_metrics():
    with _lock:
        metrics_store["total_requests"] = 0
        metrics_store["total_latency"] = 0.0
        metrics_store["latencies"] = []
        metrics_store["per_endpoint"] = {}