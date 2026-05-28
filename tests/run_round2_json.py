"""Round 2 回归测试 — 输出 JSON 结果到文件"""
import sys, os, json, tempfile, traceback

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np

results = {"passed": 0, "failed": 0, "tests": []}

def test(name, func):
    try:
        func()
        results["passed"] += 1
        results["tests"].append({"name": name, "status": "PASS"})
    except Exception as e:
        results["failed"] += 1
        results["tests"].append({"name": name, "status": "FAIL", "error": str(e)})

# ==========================================
# BUG FIX 1: CSV round-trip
# ==========================================
from core.signal_io import SignalIO
from core.signal_data import SignalData

io = SignalIO()

def t1():
    data = np.array([[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0]])
    with tempfile.TemporaryDirectory() as tmpdir:
        fp = os.path.join(tmpdir, "t1.csv")
        SignalIO.save_csv(data, fp, fs=100.0, channel_names=["Ch1", "Ch2"])
        ld, lfs, lcn, meta = io.load_csv(fp)
        assert ld.shape == (2, 5), f"shape {ld.shape}"
        np.testing.assert_array_almost_equal(ld, data)
        assert meta["has_header"] is True
test("CSV basic round-trip", t1)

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
        assert ld.ndim == 2
        assert abs(lfs - 100.0) < 1.0, f"fs={lfs}"
        assert meta["is_time_col"] is True
test("CSV with time column", t2)

def t3():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    with tempfile.TemporaryDirectory() as tmpdir:
        fp = os.path.join(tmpdir, "t3.csv")
        np.savetxt(fp, data.T, delimiter=",", fmt="%.6f")
        ld, lfs, lcn, meta = io.load_csv(fp)
        assert ld.shape == (2, 3), f"shape {ld.shape}"
        assert meta["has_header"] is False
test("CSV no header", t3)

def t4():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    with tempfile.TemporaryDirectory() as tmpdir:
        fp = os.path.join(tmpdir, "t4.csv")
        SignalIO.save_csv(data, fp, fs=100.0, channel_names=["Ch1", "Ch2"])
        sd = SignalData.load_from_file(fp)
        assert sd.n_channels == 2, f"n_channels={sd.n_channels}"
        assert sd.n_samples == 3, f"n_samples={sd.n_samples}"
        assert sd.fs == 100.0, f"fs={sd.fs}"
test("SignalData load_from_file CSV", t4)

# ==========================================
# BUG FIX 2: load_txt() time column detection
# ==========================================
def t5():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    with tempfile.TemporaryDirectory() as tmpdir:
        fp = os.path.join(tmpdir, "t5.txt")
        np.savetxt(fp, data.T, delimiter=",", fmt="%.6f")
        ld, lfs, lcn, meta = io.load_txt(fp)
        assert ld.shape == (2, 3), f"shape {ld.shape}"
        assert meta["has_time_col"] is False
test("TXT comma multi-channel (not time col)", t5)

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
        assert abs(lfs - fs_val) < 1.0, f"fs={lfs}"
        assert meta["has_time_col"] is True
test("TXT with real time column", t6)

# ==========================================
# BUG FIX 3: DBSCAN predict() recursion
# ==========================================
from algorithms.dbscan_clusterer import DBSCANClusterer

def t7():
    features = np.random.default_rng(42).normal(0, 1, (100, 5))
    c = DBSCANClusterer(eps=0.8, min_samples=3)
    labels = c.fit_predict(features)
    assert labels.shape == (100,)
    assert labels.dtype.kind in ("i", "u")
test("DBSCAN fit_predict shape", t7)

def t8():
    features = np.random.default_rng(42).normal(0, 1, (100, 5))
    c = DBSCANClusterer(eps=0.8, min_samples=3)
    c.fit(features)
    labels = c.predict(features)
    assert labels.shape == (100,)
test("DBSCAN predict after fit (no recursion)", t8)

def t9():
    features = np.random.default_rng(42).normal(0, 1, (100, 5))
    c = DBSCANClusterer(eps=0.8, min_samples=3)
    labels1 = c.fit_predict(features)
    labels2 = c.predict(features)
    np.testing.assert_array_equal(labels1, labels2)
test("DBSCAN fit_predict vs predict consistency", t9)

def t10():
    data = np.array([[1.0, 2.0]])
    c = DBSCANClusterer()
    labels = c.fit_predict(data)
    np.testing.assert_array_equal(labels, np.array([-1]))
test("DBSCAN insufficient samples", t10)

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

def t12():
    features = np.random.default_rng(42).normal(0, 1, (100, 5))
    c = DBSCANClusterer(eps=0.8, min_samples=3)
    c.fit_predict(features)
    n = c.n_clusters_
    assert isinstance(n, int)
test("DBSCAN n_clusters_ property", t12)

# ==========================================
# REGRESSION: Core modules
# ==========================================
from core.preprocessing import Preprocessor

def t13():
    data = np.arange(100.0)
    result = Preprocessor.pipeline(data, [
        {"method": "detrend"}, {"method": "normalize_minmax"}])
    assert result.shape == data.shape
    assert np.min(result) >= -1e-10 and np.max(result) <= 1.0 + 1e-10
test("Preprocessor pipeline", t13)

def t14():
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = Preprocessor.normalize(data, method="minmax")
    np.testing.assert_array_almost_equal(result, np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
test("Preprocessor normalize minmax", t14)

def t15():
    sd = SignalData(np.ones((2, 500)), fs=250.0)
    assert sd.n_channels == 2 and sd.n_samples == 500
    assert sd.duration == 2.0 and sd.fs == 250.0
test("SignalData properties", t15)

def t16():
    sd = SignalData(np.ones((1, 1000)), fs=1000.0)
    ds = sd.downsample(2)
    assert ds.n_samples == 500 and ds.fs == 500.0
test("SignalData downsample", t16)

from algorithms.feature_extractor import FeatureExtractor
def t17():
    fe = FeatureExtractor(window_size=256, overlap_ratio=0.5)
    data = np.random.default_rng(42).normal(0, 1, 2000)
    features = fe.extract_all(data, fs=1000.0)
    assert features.shape[1] == 19
test("FeatureExtractor extract_all", t17)

from algorithms.isolation_forest import IsolationForestDetector
def t18():
    features = np.random.default_rng(42).normal(0, 1, (200, 10))
    detector = IsolationForestDetector(random_state=42)
    labels = detector.fit_predict(features)
    assert labels.shape == (200,) and set(np.unique(labels)).issubset({0, 1})
test("IsolationForest fit_predict", t18)

from algorithms.one_class_svm import OneClassSVMDetector
def t19():
    features = np.random.default_rng(42).normal(0, 1, (200, 10))
    detector = OneClassSVMDetector(nu=0.1)
    labels = detector.fit_predict(features)
    assert labels.shape == (200,)
test("OneClassSVM fit_predict", t19)

from algorithms.kmeans_clusterer import KMeansClusterer
def t20():
    features = np.random.default_rng(42).normal(0, 1, (200, 10))
    clusterer = KMeansClusterer(n_clusters=3, random_state=42, n_init=5)
    labels = clusterer.fit_predict(features)
    assert labels.shape == (200,) and set(np.unique(labels)) == {0, 1, 2}
test("KMeans fit_predict", t20)

from algorithms.autoencoder_detector import AutoEncoderDetector
def t21():
    features = np.random.default_rng(42).normal(0, 1, (200, 10))
    detector = AutoEncoderDetector(epochs=20, hidden_layers=[8, 4])
    labels = detector.fit_predict(features)
    assert labels.shape == (200,)
test("AutoEncoder fit_predict", t21)

# ==========================================
# WRITE RESULTS
# ==========================================
total = results["passed"] + results["failed"]
results["total"] = total
results["all_passed"] = results["failed"] == 0

output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "round2_results.json")
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# Also write summary
summary_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "round2_summary.txt")
with open(summary_path, "w", encoding="utf-8") as f:
    f.write(f"ROUND 2 RESULTS: {results['passed']}/{total} passed, {results['failed']} failed\n")
    for t in results["tests"]:
        f.write(f"  [{t['status']}] {t['name']}")
        if t["status"] == "FAIL":
            f.write(f" — {t['error']}")
        f.write("\n")
    f.write(f"\nALL PASSED: {results['all_passed']}\n")

sys.exit(0 if results["all_passed"] else 1)
