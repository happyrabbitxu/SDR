"""通用解调积木：把"射频/中频"变成"信息"。

卫星下行里最常见三种调制，本模块各给一个函数：

    FM   （NOAA APT、气象卫星模拟图传、对讲）  -> 相位差分
    AM   （APT 的 2400 Hz 副载波）              -> 包络检波
    PSK  （Meteor LRPT 的 OQPSK）               -> 见 lrpt.py

FM 解调的核心公式只有一行（一定要理解，而不是背）：

    s[n] = angle( x[n] · conj(x[n-1]) )

瞬时频率就是相位的导数。两个相邻复采样点转过的角度，正比于频率偏移。
乘共轭 = 取相位差；angle() 把它变成 [-π, π]。所以：

    f_inst = s[n] · fs / (2π)

这一步对所有 FSK/PSK（作为残余频差）也成立，是软件无线电里最常用的一句代码。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import firwin, lfilter, resample_poly

__all__ = ["fm_demod", "am_envelope", "quadrature_demod", "resample_to",
           "agc", "lowpass", "block_reduce"]


def fm_demod(iq: np.ndarray, fs: float) -> np.ndarray:
    """复数 FM 解调，返回瞬时频率（Hz）。

    注意末尾补一个 0，保证输出与输入等长（第一点没有"前一点"可比）。
    """
    if iq.size < 2:
        return np.zeros(0, dtype=np.float32)
    d = iq[1:] * np.conj(iq[:-1])
    return (np.angle(d) * fs / (2 * np.pi)).astype(np.float32)


def quadrature_demod(iq: np.ndarray, f_sub: float, fs: float,
                     bw: float = 2000.0) -> np.ndarray:
    """把 f_sub Hz 的副载波搬到 0 Hz 再取幅度，返回基带视频（实数）。

    APT 就是这样：2400 Hz 副载波被幅度调制，先混频到 0、低通掉边带，
    剩下的 |I+jQ| 就是那一行像素的亮度。
    """
    t = np.arange(iq.size) / fs
    lo = np.exp(-2j * np.pi * f_sub * t)
    base = lowpass(iq * lo, bw, fs)
    return np.abs(base).astype(np.float32)


def am_envelope(x: np.ndarray, bw: float, fs: float) -> np.ndarray:
    """实信号的幅度包络：解析信号取模后再低通（抗噪声抖动）。"""
    from scipy.signal import hilbert
    env = np.abs(hilbert(x))
    return lowpass(env, bw, fs)


def lowpass(x: np.ndarray, cutoff: float, fs: float,
            numtaps: int = 129) -> np.ndarray:
    """线性相位 FIR 低通（零相位：正向 + 反向各滤一次）。

    用 filtfilt 而不是 lfilter：不引入群延迟，方便直接按采样点对齐时间轴。
    """
    nyq = fs / 2
    if cutoff >= nyq * 0.999:
        return x.astype(np.complex64) if np.iscomplexobj(x) else x.astype(np.float32)
    taps = firwin(numtaps, cutoff / nyq)
    from scipy.signal import filtfilt
    return filtfilt(taps, 1.0, x)


def resample_to(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """有理数重采样（多相），用于"像素率"这种非整数比。

    APT 例子：11025 Hz 音频 → 4160 像素/秒，比值为 4160/11025 = 832/2205，
    必须用有理数重采样，直接抽点会一行一行漂移。
    """
    from fractions import Fraction
    ratio = Fraction(fs_out / fs_in).limit_denominator(10000)
    return resample_poly(x, ratio.numerator, ratio.denominator)


def agc(x: np.ndarray, target: float = 0.5) -> np.ndarray:
    """按 RMS 归一化（最朴素的自动增益）。"""
    rms = float(np.sqrt(np.mean(np.abs(x) ** 2)) or 1.0)
    return (x * (target / rms)).astype(x.dtype)


def block_reduce(x: np.ndarray, factor: int, mode: str = "mean") -> np.ndarray:
    """整数倍降采样：每 factor 个点合成一个（mean/max/min）。"""
    n = (x.size // factor) * factor
    blocks = x[:n].reshape(-1, factor)
    return getattr(np, mode)(blocks, axis=1)
