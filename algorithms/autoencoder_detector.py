"""自动编码器异常检测器（基于 PyTorch）"""

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from algorithms.base_detector import BaseDetector
from algorithms._utils import ensure_2d, normalize_scores

logger = logging.getLogger(__name__)


class AutoEncoder(nn.Module):
    """对称自动编码器网络

    结构: [n_features, h1, h2, h3, ..., h2, h1, n_features]
    """

    def __init__(self, input_dim: int, hidden_layers: list[int]) -> None:
        """初始化自动编码器

        Args:
            input_dim: 输入特征维度
            hidden_layers: 隐藏层维度列表（仅编码器部分，解码器对称）
        """
        super().__init__()

        # 构建编码器
        encoder_layers: list[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_layers:
            encoder_layers.append(nn.Linear(prev_dim, h_dim))
            encoder_layers.append(nn.ReLU())
            prev_dim = h_dim
        self._encoder = nn.Sequential(*encoder_layers)

        # 构建解码器（对称）
        decoder_layers: list[nn.Module] = []
        rev_hidden = list(reversed(hidden_layers)) + [input_dim]
        for i, h_dim in enumerate(rev_hidden):
            decoder_layers.append(nn.Linear(prev_dim, h_dim))
            if i < len(rev_hidden) - 1:
                decoder_layers.append(nn.ReLU())
            prev_dim = h_dim
        self._decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            x: 输入张量

        Returns:
            重建张量
        """
        encoded = self._encoder(x)
        decoded = self._decoder(encoded)
        return decoded


class AutoEncoderDetector(BaseDetector):
    """基于自动编码器重构误差的异常检测器

    训练自编码器正常重构数据，基于重构误差阈值判定异常。
    默认结构: [n_features, 64, 32, 16, 32, 64, n_features]
    """

    def __init__(self, **kwargs: Any) -> None:
        """初始化 AutoEncoder 检测器

        Args:
            hidden_layers: 编码器隐藏层列表，默认 [64, 32, 16]
            epochs: 训练轮数，默认 100
            batch_size: 批大小，默认 32
            learning_rate: 学习率，默认 0.001
            threshold_percentile: 重构误差分位数阈值，默认 95
            validation_split: 验证集比例，默认 0.2
            device: 计算设备，默认自动选择
        """
        super().__init__(
            hidden_layers=kwargs.pop("hidden_layers", [64, 32, 16]),
            epochs=kwargs.pop("epochs", 100),
            batch_size=kwargs.pop("batch_size", 32),
            learning_rate=kwargs.pop("learning_rate", 0.001),
            threshold_percentile=kwargs.pop("threshold_percentile", 95),
            validation_split=kwargs.pop("validation_split", 0.2),
            **kwargs,
        )
        self._model: AutoEncoder | None = None
        self._threshold: float = 0.0
        self._device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._input_dim: int = 0

    def fit(self, data: np.ndarray) -> "AutoEncoderDetector":
        """训练自动编码器

        Args:
            data: 训练数据 (n_samples, n_features)

        Returns:
            self
        """
        data = ensure_2d(data)

        n_samples, self._input_dim = data.shape
        if n_samples < 10:
            logger.warning("样本数不足（< 10），无法训练 AutoEncoder")
            self._model = None
            return self

        # 构建模型
        hidden_layers: list[int] = self._params.get("hidden_layers", [64, 32, 16])
        self._model = AutoEncoder(self._input_dim, hidden_layers).to(self._device)

        # 数据准备（shuffle 后划分，避免时序分布偏移）
        data_tensor = torch.tensor(data, dtype=torch.float32)
        n_samples = data_tensor.shape[0]
        val_size = int(n_samples * self._params["validation_split"])
        train_size = n_samples - val_size

        if val_size > 0:
            # 随机打乱数据，确保 train/val 分布一致
            indices = torch.randperm(n_samples)
            train_data = data_tensor[indices[:train_size]]
            val_data = data_tensor[indices[train_size:]]
        else:
            train_data = data_tensor
            val_data = data_tensor

        train_loader = DataLoader(
            TensorDataset(train_data),
            batch_size=self._params["batch_size"],
            shuffle=True,
        )

        # 训练
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self._model.parameters(), lr=self._params["learning_rate"])
        epochs: int = self._params["epochs"]

        self._model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for (batch,) in train_loader:
                batch = batch.to(self._device)
                optimizer.zero_grad()
                reconstructed = self._model(batch)
                loss = criterion(reconstructed, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            if (epoch + 1) % 20 == 0:
                logger.debug(f"AutoEncoder Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss / len(train_loader):.6f}")

        # 计算重构误差阈值
        self._model.eval()
        with torch.no_grad():
            val_tensor = val_data.to(self._device)
            reconstructed = self._model(val_tensor)
            errors = torch.mean((reconstructed - val_tensor) ** 2, dim=1).cpu().numpy()

        percentile: float = self._params["threshold_percentile"]
        self._threshold = np.percentile(errors, percentile)

        logger.info(
            f"AutoEncoder 训练完成，样本数: {n_samples}，特征数: {self._input_dim}，"
            f"阈值: {self._threshold:.6f}（{percentile}%分位数）"
        )
        return self

    def predict(self, data: np.ndarray) -> np.ndarray:
        """预测异常标签

        Args:
            data: 测试数据 (n_samples, n_features)

        Returns:
            异常标签数组，0=正常，1=异常
        """
        data = ensure_2d(data)

        if self._model is None:
            logger.warning("模型未训练，返回全正常")
            self._labels_ = np.zeros(data.shape[0], dtype=int)
            self._scores_ = np.zeros(data.shape[0])
            return self._labels_

        data_tensor = torch.tensor(data, dtype=torch.float32).to(self._device)

        self._model.eval()
        with torch.no_grad():
            reconstructed = self._model(data_tensor)
            errors = torch.mean((reconstructed - data_tensor) ** 2, dim=1).cpu().numpy()

        self._labels_ = (errors > self._threshold).astype(int)

        # 归一化重构误差作为异常分数
        self._scores_ = normalize_scores(errors, self._labels_)

        return self._labels_
