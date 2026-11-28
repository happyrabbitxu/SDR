"""NOAA APT：把 137 MHz 的"慢扫描电视"音频还原成云图。

APT(Automatic Picture Transmission) 是 NOAA 15/18/19 的模拟图像业务：

    载频 137.62 / 137.9125 MHz，带宽约 34 kHz
    幅度调制：2400 Hz 副载波，副载波幅度 = 像素亮度
    标准像素率 4160 像素/秒，每行 2080 像素，每秒 2 行
    每行开头是 7 像素 1040 Hz 的同步 A、7 像素间隔、7 像素同步 B、7 像素间隔
    然后 909 像素视频、45 像素遥测，剩下的是"空"

所以"解 APT"只有三步：

    1. 解析信号取模 → 包络（2400 Hz 副载波被"抹掉"，留下亮度）
    2. 重采样到像素率 → 每 N 个点是一行
    3. 对齐行首 → 拼图；如果两路图像交替（A/B 通道），再拆开

**第 2 步的 N 不能硬编码**。名义上是 2080，但实际录音经常对不上：
采样率设错、声卡时钟偏、转录时重采样，都会让一行变成 1040 或 1900 个点。
N 猜错的表现很直观——一行里塞进两条扫描线，画面左右各出现一块"同一个
地方但明暗不同"的图。本模块用"相邻行相关性"自动测 N，并用"隔一行相关
性"判断有没有 A/B 通道交替。

这也是为什么下面的 `detect_line_width` 值得单独写一段：**参数要能被数据
测出来，而不是靠人猜**。真实接收机（如 noaa-apt）还会逐行检测 1040 Hz
同步脉冲以纠正时钟漂移；那是进阶内容，这里留了 `roll` 参数手动微调。
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

from .demod import resample_to

__all__ = ["APT_PIXEL_RATE", "APT_LINE_PIXELS", "decode", "apt_pixels",
           "detect_line_width", "detect_frame_offset", "split_channels",
           "save_png"]

APT_SUBCARRIER = 2400.0     # Hz
APT_PIXEL_RATE = 4160.0     # 标称像素率（像素/秒）
APT_LINE_PIXELS = 2080      # 标称每行像素
APT_VIDEO_PIXELS = 909      # 真正有用的视频像素
APT_SYNC_PIXELS = 28        # 同步 A+B 占的像素


def _read_wav_mono(path: Path, max_seconds: float | None):
    with wave.open(str(path), "rb") as w:
        fs = w.getframerate()
        n_ch = w.getnchannels()
        width = w.getsampwidth()
        n = w.getnframes()
        if max_seconds:
            n = min(n, int(max_seconds * fs))
        raw = w.readframes(n)
    data = np.frombuffer(raw, dtype="<i2").reshape(-1, n_ch).astype(np.float32)
    x = data.mean(axis=1)
    x /= 32768.0 if width == 2 else 2147483648.0
    return x, fs


def _envelope_pixels(audio: np.ndarray, fs: float,
                     pixel_rate: float = APT_PIXEL_RATE,
                     max_seconds: float | None = None) -> np.ndarray:
    """音频 → 一维像素流（还没分行）。"""
    if max_seconds:
        audio = audio[: int(max_seconds * fs)]
    env = np.abs(hilbert(audio.astype(np.float32)))
    env -= env.mean()                  # 去直流，让"黑"在 0 附近
    return resample_to(env, fs, pixel_rate).astype(np.float32)


def apt_pixels(audio: np.ndarray, fs: float,
               pixel_rate: float = APT_PIXEL_RATE,
               line_pixels: int = APT_LINE_PIXELS,
               max_seconds: float | None = None) -> np.ndarray:
    """音频 → (行数, line_pixels) 的图像矩阵（未对齐）。"""
    px = _envelope_pixels(audio, fs, pixel_rate, max_seconds)
    n_lines = int(px.size // line_pixels)
    if n_lines == 0:
        raise ValueError("音频太短，还不够一行（约 0.5 秒）")
    return px[: n_lines * line_pixels].reshape(n_lines, line_pixels)


def _row_corr(rows_a: np.ndarray, rows_b: np.ndarray) -> float:
    a = rows_a - rows_a.mean(axis=1, keepdims=True)
    b = rows_b - rows_b.mean(axis=1, keepdims=True)
    denom = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1)) + 1e-12
    return float(np.mean((a * b).sum(axis=1) / denom))


def detect_line_width(audio: np.ndarray, fs: float, lo: int = 700,
                      hi: int = 2400, step: int = 2,
                      pixel_rate: float = APT_PIXEL_RATE,
                      max_seconds: float = 40.0) -> int:
    """自动测"一行有多少像素"，返回行宽。

    判据（两步，都很朴素但很有效）：

    1. **隔一行最像**：把像素流按候选宽度 w 切成若干行，比较第 i 行与
       第 i+2 行。真实行宽下它们拍的是同一片云，相关系数最高。
       （为什么不比相邻行：APT 的 A/B 两个通道是逐行交替的，相邻行本来
       就不是同一幅图，相关性甚至可能是负的。）
    2. **取最小的那个 w**：w 的所有整数倍也都能让"隔一行"很像（2080 就是
       两个 1040），但只有最小的那个才是真正的一行。

    返回 w 之后，`decode()` 会用同样的判据判断要不要拆 A/B 通道。
    """
    px = _envelope_pixels(audio, fs, pixel_rate, max_seconds)
    scores = {}
    for w in range(lo, hi + 1, step):
        n = px.size // w - 2
        if n < 16:
            continue
        rows = px[: (n + 2) * w].reshape(n + 2, w)
        scores[w] = _row_corr(rows[:-2], rows[2:])
    if not scores:
        return APT_LINE_PIXELS
    best = max(scores.values())
    return int(min(w for w, s in scores.items() if s >= best - 0.02))


def detect_frame_offset(img: np.ndarray, win: int = 24) -> int:
    """估计行首在图像宽度里的位置（近似，整幅统一平移）。

    做法：对每列取平均得到剖面；行首处"同步+遥测"与"视频"的亮度差会
    形成一个孤立的大台阶，找台阶最大的位置。返回 offset：
    执行 `np.roll(img, -offset, axis=1)` 后行首落在第 0 列。
    """
    prof = img.mean(axis=0)
    n = prof.size
    pad = np.concatenate([prof, prof])          # 环形展开，避免边界效应
    prefix = np.concatenate([[0.0], np.cumsum(pad)])
    idx = np.arange(n)
    a = prefix[idx + win] - prefix[idx]                 # [o, o+win)
    b = prefix[idx] - prefix[np.maximum(idx - win, 0)]  # [o-win, o)
    width = np.minimum(idx, win).astype(float) + 1e-9
    score = np.abs(a / win - b / width)
    score = np.convolve(np.concatenate([score[-5:], score, score[:5]]),
                        np.ones(5) / 5, mode="same")[5:-5]
    return int(np.argmax(score))


def split_channels(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把逐行交替的 A/B 两个通道拆成两张图（各取偶数行 / 奇数行）。"""
    return img[0::2], img[1::2]


def decode(path: str | Path, max_seconds: float | None = None,
           roll: int | None = None, align: bool = True,
           line_pixels: int | None = None, auto_lines: bool = True,
           split_ab: bool = True) -> dict:
    """完整解一张（或两张）APT 图。

    参数
    ----
    line_pixels : 手动指定行宽；None 表示自动测（推荐）
    align       : 是否自动平移对齐行首
    split_ab    : 检测到 A/B 通道交替时，是否拆成两张图

    返回 dict：channels（list，每个元素是二维数组，A、B 或只有 A）、
              line_pixels、offset、lines、seconds
    """
    path = Path(path)
    audio, fs = _read_wav_mono(path, max_seconds)

    w = line_pixels
    if w is None:
        w = detect_line_width(audio, fs) if auto_lines else APT_LINE_PIXELS
    img = apt_pixels(audio, fs, line_pixels=w)

    offset = 0
    if align:
        offset = detect_frame_offset(img) if roll is None else int(roll)
        img = np.roll(img, -offset, axis=1)

    channels = [img]
    if split_ab and img.shape[0] >= 8:
        c1 = _row_corr(img[:-1], img[1:])
        c2 = _row_corr(img[:-2], img[2:])
        if c2 > 0 and c1 < 0.6 * c2:          # 相邻行不像、隔行像 → A/B 交替
            channels = list(split_channels(img))

    return {
        "channels": channels,
        "img": channels[0],
        "line_pixels": int(w),
        "offset": int(offset),
        "lines": int(img.shape[0]),
        "pixels_per_line": int(w),
        "seconds": audio.size / fs,
        "fs": fs,
    }


def save_png(path: str | Path, img: np.ndarray, gamma: float = 1.0,
             pct: tuple[float, float] = (2.0, 98.0)) -> Path:
    """按稳健分位数拉伸对比度后存 PNG（灰度）。

    直接用 imshow 的默认归一化会被几根亮条纹拉爆对比度，所以先做
    2%~98% 的百分位裁剪——这是所有 APT 解码器的标配操作。
    """
    from .plotstyle import apply
    plt = apply()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lo, hi = np.percentile(img, pct)
    out = np.clip((img - lo) / (hi - lo + 1e-9), 0, 1) ** gamma
    plt.imsave(str(path), out, cmap="gray", vmin=0, vmax=1)
    return path
