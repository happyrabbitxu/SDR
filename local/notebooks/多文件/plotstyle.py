"""matplotlib 的中文与出图约定（Windows 上最容易踩的两个坑）。

1. 中文字体：matplotlib 默认 DejaVu Sans 没有汉字，标题会变成一串
   "Glyph missing" 警告 + 方框。指定 Microsoft YaHei (Win10/11 自带) 即可。
2. 负号：换成中文字体后，U+2212 负号常常消失，必须关掉 unicode_minus。

所有画图的模块都走 `apply()`，保证全项目风格一致。
"""

from __future__ import annotations

CJK_FONTS = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
             "WenQuanYi Zen Hei", "DejaVu Sans"]


def apply():
    """在 import matplotlib.pyplot 之后调用一次（重复调用无害）。"""
    import matplotlib
    if matplotlib.get_backend() != "Agg":
        try:
            matplotlib.use("Agg")          # 无 GUI 环境也能出图
        except Exception:                  # noqa: BLE001
            pass
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = CJK_FONTS
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 130
    return plt
