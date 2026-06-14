"""HTML 报告生成器"""

import base64
import io
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from jinja2 import Environment, FileSystemLoader

logger = logging.getLogger(__name__)


@dataclass
class ReportContext:
    """报告生成上下文 — 封装所有生成参数"""
    filepath: str
    signal_data: Any
    results: dict[str, Any] = field(default_factory=dict)
    time_figure: Any = None
    spectrum_figure: Any = None
    cluster_figure: Any = None
    params_summary: dict[str, Any] | None = None
    feature_contribution: list[dict[str, Any]] = field(default_factory=list)


class HtmlReportGenerator:
    """基于 Jinja2 的 HTML 报告生成器

    使用 Matplotlib figure → base64 PNG 嵌入图片。
    """

    def __init__(self, template_dir: str | None = None) -> None:
        """初始化报告生成器

        Args:
            template_dir: 模板目录，默认为 report/templates/
        """
        if template_dir is None:
            template_dir = str(Path(__file__).parent / "templates")

        self._env = Environment(
            loader=FileSystemLoader(template_dir),
            autoescape=True,
        )
        self._template_dir = Path(template_dir)

    @staticmethod
    def embed_figure_as_base64(fig) -> str:
        """将 Matplotlib Figure 转换为 base64 PNG

        Args:
            fig: Matplotlib Figure 实例

        Returns:
            base64 编码的 PNG 字符串（含 data URI 前缀）
        """
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        b64_data = base64.b64encode(buf.read()).decode("utf-8")
        return f"data:image/png;base64,{b64_data}"

    def generate(self, ctx: ReportContext) -> None:
        """生成 HTML 分析报告

        Args:
            ctx: 报告生成上下文
        """
        # 嵌入图片
        time_img = (
            self.embed_figure_as_base64(ctx.time_figure)
            if ctx.time_figure is not None else ""
        )
        spectrum_img = (
            self.embed_figure_as_base64(ctx.spectrum_figure)
            if ctx.spectrum_figure is not None else ""
        )
        cluster_img = (
            self.embed_figure_as_base64(ctx.cluster_figure)
            if ctx.cluster_figure is not None else ""
        )

        # 汇总检测结果
        detection_summary: list[dict[str, Any]] = []
        for signal_id, ch_results in ctx.results.items():
            for ch_idx, result in ch_results.items():
                labels = result.get("labels")
                if labels is not None:
                    total = len(labels)
                    anomalies = int(sum(labels))
                    detection_summary.append({
                        "signal_id": signal_id,
                        "channel": ch_idx,
                        "total_points": total,
                        "anomaly_count": anomalies,
                        "anomaly_ratio": f"{anomalies / total * 100:.2f}%" if total > 0 else "0%",
                        "algorithm": result.get("algorithm", "N/A"),
                    })

        # 渲染模板
        template = self._env.get_template("report.html")
        html_content = template.render(
            title="信号无监督分析报告",
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            signal_info={
                "n_channels": ctx.signal_data.n_channels,
                "n_samples": ctx.signal_data.n_samples,
                "fs": ctx.signal_data.fs,
                "duration": f"{ctx.signal_data.duration:.3f}",
                "channel_names": ctx.signal_data.channel_names,
            },
            time_plot=time_img,
            spectrum_plot=spectrum_img,
            cluster_plot=cluster_img,
            detection_summary=detection_summary,
            feature_contribution=ctx.feature_contribution[:10],
            params=ctx.params_summary or {},
        )

        with open(ctx.filepath, "w", encoding="utf-8") as f:
            f.write(html_content)

        logger.info(f"HTML 报告已生成: {ctx.filepath}")
