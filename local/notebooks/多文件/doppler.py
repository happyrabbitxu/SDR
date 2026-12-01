"""多普勒：从"频率在滑"这件事里读出卫星的运动。

物理只有一条公式：

    f_d = -(f0 / c) · dR/dt

    f0     载频
    c      光速
    dR/dt  距离变化率（卫星远离为正 → 频率变低 → 负频移）

LEO 卫星在 137 MHz 上最大能产生 ±3.5 kHz 左右的频移，在 1.6 GHz（铱星）
上有 ±40 kHz。频移对"距离率"的敏感度与载频成正比——这就是为什么
高载频更适合做测速定位。

本模块两件事：
    1. **测**：STFT + 两级峰值跟踪，把 f_d(t) 从噪声里抠出来
       （coarse-to-fine：先整带找峰压住离群点，再沿轨迹 ±8 bin 细化 + 抛物线插值）
    2. **拟合**：把测到的曲线拟合成一条 S 曲线，提取 3 个物理量
       tca（最近点时刻）、f_dmax（最大频移）、k（斜率），后面定位直接用。

抛物线插值为什么有用：FFT 的频率分辨率是 fs/N，像 240 kHz/1024 ≈ 234 Hz，
而多普勒在 1 秒内可能只变几十 Hz——不插值根本看不出曲线形状。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import medfilt

from .spectrum import stft_db

__all__ = ["refine_peak", "track", "scurve_model", "fit_scurve"]

C_LIGHT = 299_792_458.0


def refine_peak(f: np.ndarray, col_db: np.ndarray, f_peak: float,
                half: int = 2) -> float:
    """抛物线插值：用峰值点附近 ±half 个 bin 拟合抛物线，顶点即亚 bin 频率。

    前提是这几点的谱形接近抛物线（对单根谱线成立）。插值后精度通常能
    提升到 FF 分辨率的 1/10 量级。
    """
    k = int(np.argmin(np.abs(f - f_peak)))
    lo, hi = max(k - half, 0), min(k + half + 1, f.size)
    if hi - lo < 3:
        return float(f_peak)
    a, b, _ = np.polyfit(f[lo:hi], col_db[lo:hi], 2)
    if a == 0:
        return float(f_peak)
    return float(-b / (2 * a))


def track(iq: np.ndarray, fs: float, nperseg: int = 1024,
          overlap: float = 0.75, search_hz: float | None = None,
          refine_bins: int = 8) -> dict:
    """从 IQ 里跟踪多普勒曲线。

    参数
    ----
    nperseg    : STFT 帧长。频率分辨率 = fs/nperseg，时间分辨率 ≈ nperseg/fs
    search_hz  : 只在 ±search_hz 内找峰（限制搜索带，压掉带外干扰）
    refine_bins: 细跟踪时在粗轨迹附近重找峰的窗口（bin）

    返回 dict：t, f_fine（细估，主结果）, f_coarse（粗估，含离群点，仅对照）,
              f（频率轴）, s_db（时频图）, 以及统计量
    """
    t, f, s_db = stft_db(iq, fs, nperseg=nperseg, overlap=overlap)
    if search_hz is None:
        search_hz = fs / 2

    # ---- ① 粗估：整带找最大峰；噪声帧会跳到别的谱线 ----
    mask = np.abs(f) <= search_hz
    f_sub = f[mask]
    coarse = f_sub[np.argmax(s_db[mask, :], axis=0)]
    # 中值滤波把"蹦出去"的离群帧压回轨迹上（不是平滑，是抗野值）
    coarse_s = medfilt(coarse, kernel_size=9) if coarse.size >= 9 else coarse

    # ---- ② 细估：沿平滑轨迹附近重找峰，再做抛物线插值 ----
    fine = np.empty(coarse_s.size, dtype=float)
    for j in range(s_db.shape[1]):
        k0 = int(np.argmin(np.abs(f - coarse_s[j])))
        lo = max(k0 - refine_bins, 0)
        hi = min(k0 + refine_bins + 1, f.size)
        k = lo + int(np.argmax(s_db[lo:hi, j]))
        fine[j] = refine_peak(f, s_db[:, j], f[k], half=2)

    # 单帧信噪比：峰值功率相对同帧噪声底
    floor = np.percentile(s_db, 30, axis=0)
    peak_db = s_db[max(0, int(np.argmin(np.abs(f - np.median(fine)))))].max()
    return {
        "t": t,
        "f_fine": fine,
        "f_coarse": coarse,
        "f": f,
        "s_db": s_db,
        "df_hz": float(f[1] - f[0]) if f.size > 1 else 0.0,
        "dt_s": float(t[1] - t[0]) if t.size > 1 else 0.0,
        "snr_db": float(peak_db - floor.min()),
        "span_hz": float(np.ptp(fine)),
    }


def scurve_model(t: np.ndarray, tca: float, fd_max: float, tau: float,
                 offset: float) -> np.ndarray:
    """过顶多普勒的解析近似：一条双曲正切（S 形）曲线。

    真实曲线是几何（斜距对时间求导）算出来的，但过顶前后
    形状非常接近 tanh：远 → 近 → 远，频率由 +fd_max 扫到 -fd_max。
    用这个模型是为了把曲线"压缩"成 4 个参数，便于比较和定位。
    """
    return offset - fd_max * np.tanh((t - tca) / max(tau, 1e-6))


def fit_scurve(t: np.ndarray, f_d: np.ndarray) -> dict:
    """对跟踪到的多普勒曲线做最小二乘拟合，返回 4 个参数 + rmse。

    初值由数据本身给（不猜）：中点频率当 offset，半摆幅当 fd_max，
    极值点当 tca，跨度/4 当 tau。这样几乎不会发散。
    """
    from scipy.optimize import curve_fit
    t = np.asarray(t, dtype=float)
    f_d = np.asarray(f_d, dtype=float)
    offset0 = float((f_d.max() + f_d.min()) / 2)
    fd0 = float((f_d.max() - f_d.min()) / 2)
    tca0 = float(t[int(np.argmax(np.abs(f_d - offset0)))])
    tau0 = float(max(t[-1] - t[0], 1e-3) / 4)
    try:
        p, _ = curve_fit(scurve_model, t, f_d,
                         p0=[tca0, fd0, tau0, offset0], maxfev=20000)
    except Exception as exc:                       # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    resid = f_d - scurve_model(t, *p)
    return {
        "ok": True,
        "tca_s": float(p[0]),
        "fd_max_hz": float(p[1]),
        "tau_s": float(abs(p[2])),
        "offset_hz": float(p[3]),
        "rmse_hz": float(np.sqrt(np.mean(resid ** 2))),
        "params": [float(x) for x in p],
    }


def range_rate_from_doppler(f_d_hz: float, f0_hz: float) -> float:
    """把频移换回距离率（m/s），符号约定：远离为正。"""
    return -f_d_hz * C_LIGHT / f0_hz
