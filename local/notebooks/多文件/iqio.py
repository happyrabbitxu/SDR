"""IQ 数据读写与体检。

SDR 输出的"原始数据"有两种常见形态，本模块都吃：

1. **WAV 立体声**（SatDump / SDR# 录制、以及本项目 samples/ 里的练习文件）
   16 bit，ch0 = I，ch1 = Q，采样率写在文件头里。
   注意：这是"复数基带"，不是音频！左右声道是实部/虚部，不是左右耳。

2. **裸 IQ 文件**（RTL-SDR 的 .iq / .cu8，GNU Radio 的 .complex）
   交错排列：I0 Q0 I1 Q1 ...，每点 int8/int16，**没有文件头**，
   采样率、中心频率得自己记住（这也是新手最容易踩的坑）。

统一约定：
   - 载波已搬到 0 Hz，所以 iq[n] = I[n] + 1j*Q[n] 的"频率"是相对中心频率的偏移；
   - 函数返回 complex64（单精度够用，省一半内存），幅度归一化到 ~[-1, 1]。
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

__all__ = [
    "load_wav_iq", "load_raw_iq", "save_wav_iq", "remove_dc", "describe",
]

# 裸文件支持的格式：名字 -> (numpy dtype, 满量程)
RAW_FORMATS = {
    "int8": (np.int8, 128.0),      # RTL-SDR 默认 .cu8
    "uint8": (np.uint8, 128.0),
    "int16": (np.int16, 32768.0),  # USRP / HackRF 常见 .cs16
}


def _wav_read(path: Path, max_seconds: float | None):
    """读 WAV，返回 (原始 int 数组 [n, ch], 采样率, 位宽字节数)。"""
    with wave.open(str(path), "rb") as w:
        n_ch = w.getnchannels()
        fs = w.getframerate()
        width = w.getsampwidth()
        n = w.getnframes()
        if max_seconds:
            n = min(n, int(max_seconds * fs))
        frames = w.readframes(n)
    if width == 2:
        data = np.frombuffer(frames, dtype="<i2")
        scale = 32768.0
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4")
        scale = 2147483648.0
    else:
        raise ValueError(f"只支持 16/32 bit PCM WAV，这个文件是 {width * 8} bit")
    return data.reshape(-1, n_ch).astype(np.float32) / scale, fs


def load_wav_iq(path: str | Path, max_seconds: float | None = None):
    """读取 WAV 里的复数 IQ。

    返回 (iq, fs)。立体声时 ch0→实部、ch1→虚部；单声道按实信号处理
    （虚部补零，只用于看频谱，不能做 OQPSK 这类复数解调）。
    """
    path = Path(path)
    data, fs = _wav_read(path, max_seconds)
    if data.shape[1] >= 2:
        iq = data[:, 0] + 1j * data[:, 1]
    else:
        iq = data[:, 0].astype(np.complex64)
    return iq.astype(np.complex64), fs


def load_raw_iq(path: str | Path, fmt: str = "int8", fs: float = 1.0,
                max_seconds: float | None = None):
    """读取裸交错 IQ 文件（无文件头），返回 (iq, fs)。

    fmt 取 'int8'（RTL-SDR）、'uint8'（带 127.5 直流偏置）或 'int16'。
    fs 必须由调用者提供 —— 文件里没有这个信息。
    """
    path = Path(path)
    if fmt not in RAW_FORMATS:
        raise ValueError(f"fmt 只能是 {list(RAW_FORMATS)}")
    dtype, scale = RAW_FORMATS[fmt]
    raw = np.fromfile(path, dtype=dtype)
    if fmt == "uint8":
        iq = (raw.astype(np.float32) - 127.5) / scale
        pairs = iq.reshape(-1, 2)
        iq = pairs[:, 0] + 1j * pairs[:, 1]
    else:
        if max_seconds:
            raw = raw[: int(max_seconds * fs) * 2]
        iq = raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)
        iq /= scale
    return iq.astype(np.complex64), fs


def save_wav_iq(path: str | Path, iq: np.ndarray, fs: float) -> Path:
    """把复数 IQ 存成 16 bit 立体声 WAV（ch0=I, ch1=Q），方便丢给 SatDump 复现。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = np.max(np.abs(iq)) or 1.0
    data = np.empty((iq.size, 2), dtype="<i2")
    data[:, 0] = np.clip(iq.real / scale * 32000, -32768, 32767)
    data[:, 1] = np.clip(iq.imag / scale * 32000, -32768, 32767)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(int(round(fs)))
        w.writeframes(data.tobytes())
    return path


def remove_dc(iq: np.ndarray) -> np.ndarray:
    """去直流。

    RTL-SDR 的 I/Q 支路增益不完全相等、本振泄漏，会让 0 Hz 处出现一根
    又高又窄的假谱线（"DC spike"）。不减掉它，找峰值时永远只找到它。
    这里用复均值（等价于分别减去 I、Q 的均值）。
    """
    return (iq - np.mean(iq)).astype(np.complex64)


def describe(iq: np.ndarray, fs: float) -> dict:
    """给一段 IQ 做"体检"，返回全是标量的 dict（方便打印/写报告）。"""
    mag = np.abs(iq)
    peak = float(mag.max()) if mag.size else 0.0
    rms = float(np.sqrt(np.mean(mag ** 2))) if mag.size else 0.0
    dix, dqy = float(iq.real.mean()), float(iq.imag.mean())
    return {
        "samples": int(iq.size),
        "fs_hz": float(fs),
        "seconds": iq.size / fs if fs else 0.0,
        "rms": rms,
        "peak": peak,
        "crest_db": 20 * np.log10(peak / rms) if rms > 0 else 0.0,
        # 削顶会让星座图糊成一团，必须先降增益重录
        "clip_frac": float(np.mean(mag > 0.98 * peak)) if peak else 0.0,
        "dc_i": dix,
        "dc_q": dqy,
        # 数字信号 IQ 两路功率应大致相等；差太多说明 I/Q 不平衡
        "iq_power_ratio_db": 10 * np.log10(
            (np.mean(iq.real ** 2) + 1e-20) / (np.mean(iq.imag ** 2) + 1e-20)),
    }
