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
    # 50 steps = 10 sim-seconds: far too short for any episode to finish,
    # so assert on step/obs throughput, not completed episodes
    r = benchmark.bench_rollout(8, steps=50)
    assert r.steps_per_s > 0
    assert r.obs_per_s > 0
    assert r.matches_per_s == 0.0
