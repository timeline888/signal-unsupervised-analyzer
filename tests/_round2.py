import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, tempfile

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_r2.json")
p = f = 0
t = []
def T(n, fn):
    global p, f
    try:
        fn()
        p += 1
        t.append({"n": n, "s": "PASS"})
    except Exception as e:
        f += 1
        t.append({"n": n, "s": "FAIL", "e": str(e)[:200]})

from core.signal_io import SignalIO
from core.signal_data import SignalData
io = SignalIO()

def t1():
    d = np.array([[1.,2.,3.,4.,5.],[6.,7.,8.,9.,10.]])
    with tempfile.TemporaryDirectory() as td:
        SignalIO.save_csv(d, os.path.join(td,"x.csv"), fs=100.0, channel_names=["A","B"])
        ld, lfs, lcn, m = io.load_csv(os.path.join(td,"x.csv"))
        assert ld.shape == (2,5) and m["has_header"]
T("CSV-roundtrip", t1)

def t2():
    import pandas as pd
    n=100; tv=np.arange(n)/100.0; s=np.sin(2*np.pi*10*tv)
    with tempfile.TemporaryDirectory() as td:
        fp=os.path.join(td,"x.csv"); pd.DataFrame({"time":tv,"sig":s}).to_csv(fp,index=False)
        ld,lfs,_,m=io.load_csv(fp)
        assert abs(lfs-100)<1 and m["is_time_col"]
T("CSV-timecol", t2)

def t3():
    d=np.array([[1.,2.,3.],[4.,5.,6.]])
    with tempfile.TemporaryDirectory() as td:
        fp=os.path.join(td,"x.csv"); np.savetxt(fp,d.T,delimiter=",",fmt="%.6f")
        ld,_,_,m=io.load_csv(fp)
        assert ld.shape==(2,3) and not m["has_header"]
T("CSV-no-header", t3)

def t4():
    d=np.array([[1.,2.,3.],[4.,5.,6.]])
    with tempfile.TemporaryDirectory() as td:
        fp=os.path.join(td,"x.csv"); SignalIO.save_csv(d,fp,fs=100.0,channel_names=["A","B"])
        sd=SignalData.load_from_file(fp)
        assert sd.n_channels==2 and sd.n_samples==3 and sd.fs==100.0
T("SignalData-loadCSV", t4)

def t5():
    d=np.array([[1.,2.,3.],[4.,5.,6.]])
    with tempfile.TemporaryDirectory() as td:
        fp=os.path.join(td,"x.txt"); np.savetxt(fp,d.T,delimiter=",",fmt="%.6f")
        ld,_,_,m=io.load_txt(fp)
        assert ld.shape==(2,3) and not m["has_time_col"]
T("TXT-not-timecol", t5)

def t6():
    n=200; fs_v=500.0; tv=np.arange(n)/fs_v; s=np.sin(2*np.pi*50*tv)
    with tempfile.TemporaryDirectory() as td:
        fp=os.path.join(td,"x.txt"); np.savetxt(fp,np.column_stack([tv,s]),delimiter=",",fmt="%.6f")
        ld,lfs,_,m=io.load_txt(fp)
        assert ld.shape==(1,n) and abs(lfs-fs_v)<1 and m["has_time_col"]
T("TXT-timecol", t6)

from algorithms.dbscan_clusterer import DBSCANClusterer
def t7():
    fe=np.random.default_rng(42).normal(0,1,(100,5))
    c=DBSCANClusterer(eps=0.8,min_samples=3)
    lb=c.fit_predict(fe)
    assert lb.shape==(100,) and lb.dtype.kind in ("i","u")
T("DBSCAN-fit_predict", t7)

def t8():
    fe=np.random.default_rng(42).normal(0,1,(100,5))
    c=DBSCANClusterer(eps=0.8,min_samples=3)
    c.fit(fe); lb=c.predict(fe)
    assert lb.shape==(100,)
T("DBSCAN-no-recursion", t8)

def t9():
    fe=np.random.default_rng(42).normal(0,1,(100,5))
    c=DBSCANClusterer(eps=0.8,min_samples=3)
    l1=c.fit_predict(fe); l2=c.predict(fe)
    np.testing.assert_array_equal(l1,l2)
T("DBSCAN-consistency", t9)

def t10():
    c=DBSCANClusterer(); lb=c.fit_predict(np.array([[1.,2.]]))
    np.testing.assert_array_equal(lb,np.array([-1]))
T("DBSCAN-insufficient", t10)

def t11():
    rg=np.random.default_rng(42)
    d=np.vstack([rg.normal(0,.3,(50,2)),rg.normal(3,.3,(50,2)),rg.normal(6,.3,(50,2))])
    c=DBSCANClusterer(eps=1.0,min_samples=3)
    lb=c.fit_predict(d)
    n=len(set(lb))-(1 if -1 in lb else 0)
    assert n>=2
T("DBSCAN-blobs", t11)

def t12():
    fe=np.random.default_rng(42).normal(0,1,(100,5))
    c=DBSCANClusterer(eps=0.8,min_samples=3)
    c.fit_predict(fe)
    assert isinstance(c.n_clusters_,int)
T("DBSCAN-n_clusters", t12)

# Regression
from core.preprocessing import Preprocessor
def t13():
    r=Preprocessor.pipeline(np.arange(100.),[{"method":"detrend"},{"method":"normalize_minmax"}])
    assert np.min(r)>=-1e-10 and np.max(r)<=1+1e-10
T("Preprocessor-pipeline", t13)

def t14():
    np.testing.assert_array_almost_equal(Preprocessor.normalize(np.array([1.,2.,3.,4.,5.]),"minmax"),np.array([0.,.25,.5,.75,1.]))
T("Preprocessor-normalize", t14)

def t15():
    sd=SignalData(np.ones((2,500)),fs=250.0)
    assert sd.n_channels==2 and sd.n_samples==500 and sd.duration==2.0
T("SignalData-props", t15)

def t16():
    sd=SignalData(np.ones((1,1000)),fs=1000.0)
    assert sd.downsample(2).n_samples==500
T("SignalData-downsample", t16)

from algorithms.feature_extractor import FeatureExtractor
def t17():
    assert FeatureExtractor(256,0.5).extract_all(np.random.default_rng(42).normal(0,1,2000),1000).shape[1]==19
T("FeatureExtractor", t17)

from algorithms.isolation_forest import IsolationForestDetector
def t18():
    lb=IsolationForestDetector(random_state=42).fit_predict(np.random.default_rng(42).normal(0,1,(200,10)))
    assert lb.shape==(200,) and set(np.unique(lb)).issubset({0,1})
T("IsolationForest", t18)

from algorithms.one_class_svm import OneClassSVMDetector
def t19():
    assert OneClassSVMDetector(nu=0.1).fit_predict(np.random.default_rng(42).normal(0,1,(200,10))).shape==(200,)
T("OneClassSVM", t19)

from algorithms.kmeans_clusterer import KMeansClusterer
def t20():
    lb=KMeansClusterer(n_clusters=3,random_state=42,n_init=5).fit_predict(np.random.default_rng(42).normal(0,1,(200,10)))
    assert set(np.unique(lb))=={0,1,2}
T("KMeans", t20)

from algorithms.autoencoder_detector import AutoEncoderDetector
def t21():
    assert AutoEncoderDetector(epochs=20,hidden_layers=[8,4]).fit_predict(np.random.default_rng(42).normal(0,1,(200,10))).shape==(200,)
T("AutoEncoder", t21)

with open(R,"w") as fh:
    json.dump({"p":p,"f":f,"t":t,"total":p+f,"ok":f==0},fh)
