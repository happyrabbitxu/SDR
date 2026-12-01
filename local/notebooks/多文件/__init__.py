"""satcore —— 卫星信号分析核心库。

一条完整的分析链，每个环节一个模块：

    iqio      读 IQ / 去直流 / 体检            （输入层）
    spectrum  功率谱、瀑布图、带宽与 SNR 估计  （"信号长什么样"）
    demod     通用解调积木：FM、幅度、重采样    （从射频到基带）
    apt       NOAA APT：音频 → 云图            （慢速模拟图像卫星）
    lrpt      Meteor LRPT：IQ → CADU 帧        （高速数字卫星，含 Viterbi）
    doppler   多普勒曲线提取 + S 曲线拟合       （运动学观测）
    orbit     TLE → 过顶预报 + 理论多普勒       （动力学模型）
    geoloc    多普勒最小二乘定位                （反演测站位置）

设计原则（也是本项目的"核心代码"约定）：
    1. 每个函数只做一件事，输入输出都是 numpy 数组或 dict，不打印、不画图；
    2. 所有"魔法参数"都有名字、有默认值、有物理含义的注释；
    3. CLI 只负责把函数串起来，逻辑一律不写在 CLI 里。
"""

from __future__ import annotations

__version__ = "1.0.0"

from . import apt, demod, doppler, geoloc, iqio, lrpt, orbit, spectrum  # noqa: F401

__all__ = [
    "iqio", "spectrum", "demod", "apt", "lrpt", "doppler", "orbit", "geoloc",
    "__version__",
]
