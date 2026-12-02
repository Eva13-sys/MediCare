import unittest

from metrics import get_metrics, log_request, reset_metrics


class MetricsTest(unittest.TestCase):
    def setUp(self):
        reset_metrics()

    def tearDown(self):
        reset_metrics()

    def test_latency_summary_calculates_percentiles(self):
        for latency in (100.0, 200.0, 300.0, 400.0, 500.0):
            log_request(latency, "/get")

        metrics = get_metrics()

        self.assertEqual(metrics["total_requests"], 5)
        self.assertEqual(metrics["measured_requests"], 5)
        self.assertEqual(metrics["avg_latency_ms"], 300.0)
        self.assertEqual(metrics["p50_latency_ms"], 300.0)
        self.assertEqual(metrics["p95_latency_ms"], 500.0)
        self.assertEqual(metrics["min_latency_ms"], 100.0)
        self.assertEqual(metrics["max_latency_ms"], 500.0)
        self.assertEqual(metrics["per_endpoint"]["/get"]["total_requests"], 5)


if __name__ == "__main__":
    unittest.main()
