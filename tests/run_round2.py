"""Round 2 回归测试 — 手动执行所有测试函数"""
import sys, os, traceback

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import tempfile

passed = 0
failed = 0
failures = []

def test(name, func):
    global passed, failed
    try:
        func()
        passed += 1
        print(f"  PASS: {name}")
    except Exception as e:
        failed += 1
        msg = f"  FAIL: {name} — {e}"
        print(msg)
        failures.append((name, str(e)))

print("=" * 60)
print("ROUND 2 回归测试")
print("=" * 60)

# ==========================================
# BUG FIX 1: CSV round-trip
# ==========================================
print("\n--- Bug Fix 1: load_csv() header detection ---")

from core.signal_io import SignalIO
from core.signal_data import SignalData

io = SignalIO()

# Test 1: basic CSV round-trip with header
def t1():
    data = np.array([[1.0, 2.0, 3.0, 4.0, 5.0],
                     [6.0, 7.0, 8.0, 9.0, 10.0]])
    with tempfile.TemporaryDirectory() as tmpdir:
        fp = os.path.join(tmpdir, "t1.csv")
        SignalIO.save_csv(data, fp, fs=100.0, channel_names=["Ch1", "Ch2"])
        ld, lfs, lcn, meta = io.load_csv(fp)
        assert ld.shape == (2, 5), f"shape {ld.shape}"
        np.testing.assert_array_almost_equal(ld, data)
        assert meta["has_header"] is True
test("CSV basic round-trip", t1)

# Test 2: CSV with time column
def t2():
    n = 100
    t = np.arange(n) / 100.0
    signal = np.sin(2 * np.pi * 10 * t)
    import pandas as pd
    with tempfile.TemporaryDirectory() as tmpdir:
        fp = os.path.join(tmpdir, "t2.csv")
        df = pd.DataFrame({"time": t, "signal": signal})
        df.to_csv(fp, index=False)
        ld, lfs, lcn, meta = io.load_csv(fp)
        assert ld.ndim == 2, f"ndim {ld.ndim}"
        assert abs(lfs - 100.0) < 1.0, f"fs {lfs}"
        assert meta["is_time_col"] is True
test("CSV with time column", t2)

# Test 3: CSV without time column, no header
def t3():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    with tempfile.TemporaryDirectory() as tmpdir:
        fp = os.path.join(tmpdir, "t3.csv")
        np.savetxt(fp, data.T, delimiter=",", fmt="%.6f")
        ld, lfs, lcn, meta = io.load_csv(fp)
        assert ld.shape == (2, 3), f"shape {ld.shape}"
        assert meta["has_header"] is False
test("CSV no header", t3)

# Test 4: signal_data load_from_file with CSV
def t4():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    with tempfile.TemporaryDirectory() as tmpdir:
        fp = os.path.join(tmpdir, "t4.csv")
        SignalIO.save_csv(data, fp, fs=100.0, channel_names=["Ch1", "Ch2"])
        sd = SignalData.load_from_file(fp)
        assert sd.n_channels == 2, f"n_channels {sd.n_channels}"
        assert sd.n_samples == 3, f"n_samples {sd.n_samples}"
        assert sd.fs == 100.0, f"fs {sd.fs}"
test("SignalData load_from_file CSV", t4)

# ==========================================
# BUG FIX 2: load_txt() time column detection
# ==========================================
print("\n--- Bug Fix 2: load_txt() time column detection ---")

# Test 5: TXT comma-separated multi-channel (should NOT be detected as time col)
def t5():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    with tempfile.TemporaryDirectory() as tmpdir:
        fp = os.path.join(tmpdir, "t5.txt")
        np.savetxt(fp, data.T, delimiter=",", fmt="%.6f")
        ld, lfs, lcn, meta = io.load_txt(fp)
        assert ld.shape == (2, 3), f"shape {ld.shape}"
        assert meta["has_time_col"] is False, f"has_time_col={meta['has_time_col']}"
test("TXT comma multi-channel (no time col)", t5)

# Test 6: TXT with actual time column
def t6():
    n = 200
    fs_val = 500.0
    t_arr = np.arange(n) / fs_val
    signal = np.sin(2 * np.pi * 50 * t_arr)
    with tempfile.TemporaryDirectory() as tmpdir:
        fp = os.path.join(tmpdir, "t6.txt")
        arr = np.column_stack([t_arr, signal])
        np.savetxt(fp, arr, delimiter=",", fmt="%.6f")
        ld, lfs, lcn, meta = io.load_txt(fp)
        assert ld.shape == (1, n), f"shape {ld.shape}"
        assert abs(lfs - fs_val) < 1.0, f"fs {lfs}"
        assert meta["has_time_col"] is True
test("TXT with real time column", t6)

# ==========================================
# BUG FIX 3: DBSCAN predict() recursion
# ==========================================
print("\n--- Bug Fix 3: DBSCAN predict() recursion ---")

from algorithms.dbscan_clusterer import DBSCANClusterer

# Test 7: Basic fit_predict
def t7():
    features = np.random.default_rng(42).normal(0, 1, (100, 5))
    c = DBSCANClusterer(eps=0.8, min_samples=3)
    labels = c.fit_predict(features)
    assert labels.shape == (100,), f"shape {labels.shape}"
    assert labels.dtype.kind in ("i", "u")
test("DBSCAN fit_predict shape", t7)

# Test 8: Predict after fit (no recursion!)
def t8():
    features = np.random.default_rng(42).normal(0, 1, (100, 5))
    c = DBSCANClusterer(eps=0.8, min_samples=3)
    c.fit(features)
    labels = c.predict(features)  # This used to recurse infinitely!
    assert labels.shape == (100,), f"shape {labels.shape}"
test("DBSCAN predict after fit (no recursion)", t8)

# Test 9: fit_predict repeated
def t9():
    features = np.random.default_rng(42).normal(0, 1, (100, 5))
    c = DBSCANClusterer(eps=0.8, min_samples=3)
    labels1 = c.fit_predict(features)
    labels2 = c.predict(features)
    np.testing.assert_array_equal(labels1, labels2)
test("DBSCAN fit_predict vs predict consistency", t9)

# Test 10: Insufficient samples
def t10():
    data = np.array([[1.0, 2.0]])
    c = DBSCANClusterer()
    labels = c.fit_predict(data)
    np.testing.assert_array_equal(labels, np.array([-1]))
test("DBSCAN insufficient samples", t10)

# Test 11: Blob data clustering
def t11():
    rng = np.random.default_rng(42)
    c1 = rng.normal(0, 0.3, (50, 2))
    c2 = rng.normal(3, 0.3, (50, 2))
    c3 = rng.normal(6, 0.3, (50, 2))
    data = np.vstack([c1, c2, c3])
    c = DBSCANClusterer(eps=1.0, min_samples=3)
    labels = c.fit_predict(data)
    n_labels = len(set(labels)) - (1 if -1 in labels else 0)
    assert n_labels >= 2, f"n_clusters={n_labels}"
test("DBSCAN blob clustering", t11)

# Test 12: n_clusters_ property
def t12():
    features = np.random.default_rng(42).normal(0, 1, (100, 5))
    c = DBSCANClusterer(eps=0.8, min_samples=3)
    c.fit_predict(features)
    n = c.n_clusters_
    assert isinstance(n, int), f"type {type(n)}"
test("DBSCAN n_clusters_ property", t12)

# ==========================================
# ADDITIONAL: Regression tests for unchanged modules
# ==========================================
print("\n--- Regression: Core modules (should still pass) ---")

from core.preprocessing import Preprocessor

# Test 13: Preprocessor pipeline
def t13():
    data = np.arange(100.0)
    result = Preprocessor.pipeline(data, [
        {"method": "detrend"},
        {"method": "normalize_minmax"},
    ])
    assert result.shape == data.shape
    assert np.min(result) >= -1e-10
    assert np.max(result) <= 1.0 + 1e-10
test("Preprocessor pipeline", t13)

# Test 14: Preprocessor normalize
def t14():
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = Preprocessor.normalize(data, method="minmax")
    np.testing.assert_array_almost_equal(result, np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
test("Preprocessor normalize minmax", t14)

# Test 15: SignalData properties
def t15():
    sd = SignalData(np.ones((2, 500)), fs=250.0)
    assert sd.n_channels == 2
    assert sd.n_samples == 500
    assert sd.duration == 2.0
    assert sd.fs == 250.0
test("SignalData properties", t15)

# Test 16: SignalData downsample
def t16():
    sd = SignalData(np.ones((1, 1000)), fs=1000.0)
    ds = sd.downsample(2)
    assert ds.n_samples == 500
    assert ds.fs == 500.0
test("SignalData downsample", t16)

# Test 17: FeatureExtractor
from algorithms.feature_extractor import FeatureExtractor
def t17():
    fe = FeatureExtractor(window_size=256, overlap_ratio=0.5)
    data = np.random.default_rng(42).normal(0, 1, 2000)
    features = fe.extract_all(data, fs=1000.0)
    assert features.shape[1] == 19
test("FeatureExtractor extract_all", t17)

# Test 18: IsolationForest
from algorithms.isolation_forest import IsolationForestDetector
def t18():
    features = np.random.default_rng(42).normal(0, 1, (200, 10))
    detector = IsolationForestDetector(random_state=42)
    labels = detector.fit_predict(features)
    assert labels.shape == (200,)
    assert set(np.unique(labels)).issubset({0, 1})
test("IsolationForest fit_predict", t18)

# Test 19: OneClassSVM
from algorithms.one_class_svm import OneClassSVMDetector
def t19():
    features = np.random.default_rng(42).normal(0, 1, (200, 10))
    detector = OneClassSVMDetector(nu=0.1)
    labels = detector.fit_predict(features)
    assert labels.shape == (200,)
test("OneClassSVM fit_predict", t19)

# Test 20: KMeans
from algorithms.kmeans_clusterer import KMeansClusterer
def t20():
    features = np.random.default_rng(42).normal(0, 1, (200, 10))
    clusterer = KMeansClusterer(n_clusters=3, random_state=42, n_init=5)
    labels = clusterer.fit_predict(features)
    assert labels.shape == (200,)
    assert set(np.unique(labels)) == {0, 1, 2}
test("KMeans fit_predict", t20)

# Test 21: AutoEncoder
from algorithms.autoencoder_detector import AutoEncoderDetector
def t21():
    features = np.random.default_rng(42).normal(0, 1, (200, 10))
    detector = AutoEncoderDetector(epochs=20, hidden_layers=[8, 4])
    labels = detector.fit_predict(features)
    assert labels.shape == (200,)
test("AutoEncoder fit_predict", t21)

# ==========================================
# SUMMARY
# ==========================================
print("\n" + "=" * 60)
print(f"RESULTS: {passed} passed, {failed} failed, {passed + failed} total")
if failed > 0:
    print("\nFAILURES:")
    for name, err in failures:
        print(f"  - {name}: {err}")
print("=" * 60)
sys.exit(0 if failed == 0 else 1)
