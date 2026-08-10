import benchmark


def test_raw_engine_bench_reports_positive_throughput():
    r = benchmark.bench_raw(2)
    assert r.matches_per_s > 0
    assert r.realtime_x > 0


def test_scripted_bench_reports_positive_throughput():
    r = benchmark.bench_scripted(2)
    assert r.matches_per_s > 0


def test_env_bench_reports_positive_throughput():
    r = benchmark.bench_env(2)
    assert r.matches_per_s > 0


def test_batched_bench_reports_positive_throughput():
    r = benchmark.bench_batched(8)
    assert r.matches_per_s > 0
    assert r.realtime_x > 0


def test_rollout_bench_reports_positive_throughput():
    r = benchmark.bench_rollout(8, steps=50)
    assert r.matches_per_s > 0  # completed episodes per second
    assert r.realtime_x > 0
