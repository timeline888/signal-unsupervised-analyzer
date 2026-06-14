"""流式窗口读取测试"""

import numpy as np

from core.signal_data import SignalData
from core.stream_reader import stream_windows


def test_stream_windows_uses_channel_samples_and_chunk_boundaries():
    data = np.vstack([
        np.arange(20, dtype=float),
        np.arange(100, 120, dtype=float),
    ])
    signal = SignalData(data=data, fs=10.0)

    chunks = list(
        stream_windows(
            signal,
            channel_idx=1,
            window_size=4,
            overlap_ratio=0.5,
            chunk_size=8,
        )
    )

    windows = np.vstack(chunks)
    assert windows.shape[1] == 4
    np.testing.assert_array_equal(windows[0], np.array([100.0, 101.0, 102.0, 103.0]))
    assert np.all(windows >= 100.0)
