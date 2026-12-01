"""频谱：从 IQ 到"信号长什么样"。

三件事，按重要性排序：

1. **功率谱 PSD**（Welch）：信号在哪个频率、占多宽、比噪声高多少 dB。
2. **瀑布图 STFT**：频率随时间怎么变（多普勒、跳频、突发）。
3. **带宽 / 信噪比估计**：把"看着像信号"变成数字，后面判帧、选参数都要用。

两个容易记错的公式：

    Δf = fs / N           频率分辨率（N = 一帧点数）
    t_res = N·(1-重叠) / fs  时间分辨率（STFT 帧步长）

它们是一对矛盾：想看清慢速多普勒 → 要频率细 → 帧拉长 → 时间变糊。
Nyquist：能看到的频率只有 [-fs/2, +fs/2)，想覆盖 1.7 GHz 的铱星得用 2.4 MS/s 以上。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import spectrogram

__all__ = [
    "welch_db", "stft_db", "noise_floor_db", "estimate_signal",
    "plot_spectrum", "plot_waterfall",
]


def welch_db(iq: np.ndarray, fs: float, nperseg: int = 4096):
    """Welch 平均功率谱，返回 (f, psd_db)，f 已经 fftshift 到 [-fs/2, fs/2)。

    为什么用 Welch 而不是直接 FFT：单次 FFT 的谱线抖动很大（方差≈均值），
    分段平均能把方差压下去，看噪声底和弱信号才靠谱。代价是分辨率降到 fs/nperseg。
    """
    f, t, s = spectrogram(
        iq, fs=fs, window="hann", nperseg=min(nperseg, iq.size),
        noverlap=nperseg // 2, return_onesided=False, mode="psd",
        scaling="density", detrend=False,
    )
    f = np.fft.fftshift(f)
    s = np.fft.fftshift(s, axes=0)
    psd_db = 10 * np.log10(np.mean(s, axis=1) + 1e-20)
    return f, psd_db


def stft_db(iq: np.ndarray, fs: float, nperseg: int = 1024,
            overlap: float = 0.75):
    """短时傅里叶，返回 (t, f, s_db)。f 已 fftshift；s_db 形状 (freq, time)。"""
    f, t, s = spectrogram(
        iq, fs=fs, window="hann", nperseg=min(nperseg, iq.size),
        noverlap=int(nperseg * overlap), return_onesided=False, mode="psd",
        scaling="density", detrend=False,
    )
    return t, np.fft.fftshift(f), 10 * np.log10(np.fft.fftshift(s, axes=0) + 1e-20)


def noise_floor_db(psd_db: np.ndarray, pct: float = 30.0) -> float:
    """稳健噪声底：取低分位数而不是均值。

    信号可能占了 30% 的频段，用 median/mean 都会被抬高；低分位数只反映"最安静的
    那部分频点"，相当于手工看图时眼睛做的事。
    """
    return float(np.percentile(psd_db, pct))


def estimate_signal(f: np.ndarray, psd_db: np.ndarray,
                    rel_db: float = 6.0, pct: float = 30.0) -> dict:
    """从功率谱里估出中心频率、带宽、信噪比。

    做法：噪声底 + rel_db 当门限 → 连续超过门限的一段就是信号 →
    用这段的左右边界算带宽，用功率加权重心算中心频率。

    返回 dict：
        cf_hz      中心频率（相对调谐频率的偏移）
        bw_hz      占用带宽（-3dB 近似：门限法，不是严格 99% 功率带宽）
        f_lo/f_hi  左右边界
        snr_db     信号总功率 / 同带宽噪声功率
        found      是否真的找到一段连续信号
    """
    floor = noise_floor_db(psd_db, pct)
    thr = floor + rel_db
    above = psd_db > thr
    if not above.any():
        return {"found": False, "cf_hz": 0.0, "bw_hz": 0.0, "f_lo": 0.0,
                "f_hi": 0.0, "snr_db": 0.0, "floor_db": floor}

    # 整个频谱可能有好几段信号：取"功率积分最大"的那一段。
    # ⚠ 必须先把 dB 换回线性功率再求和——直接加 dB 会得到负数，
    #   结果是"窄而高的尖刺"永远赢过"宽而平的信号"，这是很隐蔽的坑。
    edges = np.diff(np.concatenate([[0], above.astype(np.int8), [0]]))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    lin = 10 ** (psd_db / 10)
    power = np.array([lin[a:b].sum() for a, b in zip(starts, stops)])
    i = int(np.argmax(power))
    a, b = int(starts[i]), int(stops[i])

    df = float(f[1] - f[0]) if f.size > 1 else 0.0
    p_lin = 10 ** (psd_db[a:b] / 10)
    cf = float(np.sum(f[a:b] * p_lin) / np.sum(p_lin))
    bw = float((b - a) * df)
    sig_power = float(np.sum(p_lin))
    noise_power = float(10 ** (floor / 10) * (b - a))
    return {
        "found": True,
        "cf_hz": cf,
        "bw_hz": bw,
        "f_lo": float(f[a]),
        "f_hi": float(f[b - 1]),
        "snr_db": float(10 * np.log10(sig_power / noise_power + 1e-20)),
        "floor_db": floor,
    }


def plot_spectrum(f, psd_db, info: dict | None = None, ax=None, title=""):
    """画功率谱（dB），标注中心频率与带宽。返回 (fig, ax)。"""
    import matplotlib.pyplot as plt
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    else:
        fig = ax.figure
    ax.plot(f / 1e3, psd_db, lw=0.8)
    if info and info.get("found"):
        ax.axvline(info["cf_hz"] / 1e3, color="crimson", lw=1.2,
                   label=f"cf = {info['cf_hz'] / 1e3:.2f} kHz")
        for edge in (info["f_lo"], info["f_hi"]):
            ax.axvline(edge / 1e3, color="crimson", ls="--", lw=0.9)
        ax.axhline(info["floor_db"], color="gray", ls=":", lw=1,
                   label=f"noise floor {info['floor_db']:.1f} dB")
        ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("baseband frequency [kHz]")
    ax.set_ylabel("PSD [dB]")
    ax.set_title(title or "power spectral density")
    ax.grid(alpha=0.3)
    return fig, ax


def plot_waterfall(t, f, s_db, ax=None, floor_db: float | None = None,
                   dynamic_range: float = 50.0, title=""):
    """画瀑布图（时频图）。返回 (fig, ax)。"""
    import matplotlib.pyplot as plt
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    else:
        fig = ax.figure
    vmax = float(np.max(s_db))
    vmin = (floor_db if floor_db is not None else vmax - dynamic_range)
    # 用 imshow 而不是 pcolormesh：STFT 动辄上百万个格子，pcolormesh 又慢
    # 又在缩略图上容易把细谱线"抽没"；imshow 是按像素铺的，所见即所得。
    dt = (t[-1] - t[0]) / max(t.size - 1, 1)
    df = (f[-1] - f[0]) / max(f.size - 1, 1)
    mesh = ax.imshow(
        s_db, aspect="auto", origin="lower", interpolation="nearest",
        extent=[t[0] - dt / 2, t[-1] + dt / 2,
                (f[0] - df / 2) / 1e3, (f[-1] + df / 2) / 1e3],
        vmin=vmin, vmax=vmax, cmap="viridis",
    )
    fig.colorbar(mesh, ax=ax, label="power [dB]")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("baseband frequency [kHz]")
    ax.set_title(title or "spectrogram (waterfall)")
    return fig, ax
