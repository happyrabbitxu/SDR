"""自检：不依赖样本文件、不联网，几十秒内验证核心算法没被改坏。

    python -m satcore.selftest

每一项都对应一个"最容易写错、错了又最难发现"的地方：

    RRC Nyquist       滤波器系数错一点，误码率就上不去下不来
    Viterbi 往返      状态位的约定（谁是最新比特）最容易搞反
    NRZ-M 往返        差分编解码顺序
    PN 序列           扰码多项式
    频谱检测          dB 求和 vs 线性求和（真实踩过的坑）
    定位              可观测性/雅可比
"""

from __future__ import annotations

import sys

import numpy as np

from . import doppler, geoloc, lrpt, spectrum


def _ok(name: str, cond: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    return bool(cond)


def test_rrc() -> bool:
    """两次 RRC 串起来必须是 Nyquist：在符号间隔处串扰为 0。"""
    taps = lrpt.rrc_taps()
    ac = np.correlate(taps, taps, "full")
    c = taps.size - 1
    isi = max(abs(ac[c + 4]), abs(ac[c + 8]), abs(ac[c + 12]))
    # 注意：taps 是 4 样点/符号，所以"一个符号"= 滞后 4 个样点
    return _ok("RRC 满足 Nyquist（符号间隔串扰 ≈ 0）", isi < 2e-3, f"ISI={isi:.2e}")


def test_viterbi() -> bool:
    """编码 → 加噪 → 译码，必须原样还原。"""
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, 4000, dtype=np.uint8)
    coded = lrpt.conv_encode(bits)
    soft = np.where(coded == 0, 1.0, -1.0).astype(np.float32)
    # 加一点噪声，验证的是"软判决"而不是"原样抄一遍"
    soft += 0.35 * rng.standard_normal(soft.size).astype(np.float32)
    dec = lrpt.viterbi_decode(soft)
    errs = int((dec[: bits.size] != bits).sum())
    return _ok("Viterbi 译码往返（含噪声）", errs == 0, f"误比特 {errs}/{bits.size}")


def test_nrzm() -> bool:
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, 1000, dtype=np.uint8)
    enc, _ = lrpt.nrzm_encode(bits)
    dec = lrpt.nrzm_decode(enc)
    return _ok("NRZ-M 编解码往返", np.array_equal(dec, bits))


def test_pn() -> bool:
    """PN 序列异或两次必须还原；且前 4 个字节应为 CCSDS 标准值。"""
    pn = lrpt.pn_sequence(16)
    data = np.array([0x1A, 0xCF, 0xFC, 0x1D] * 4, dtype=np.uint8)
    twice = data ^ pn ^ pn
    known = np.array_equal(lrpt.pn_sequence(4),
                           np.array([0xFF, 0x48, 0x0E, 0xC0], np.uint8))
    return _ok("CCSDS 加扰序列（可逆 + 首字节正确）", np.array_equal(twice, data) and known,
               f"前 8 字节 {lrpt.pn_sequence(8).tobytes().hex(' ').upper()}")


def test_spectrum() -> bool:
    """合成单音，看能不能准确定位；顺带守住"dB 不能直接相加"这个坑。"""
    fs = 48000.0
    n = int(fs * 2)
    t = np.arange(n) / fs
    tone = np.exp(2j * np.pi * 3000.0 * t)
    rng = np.random.default_rng(0)
    iq = tone + 0.02 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    f, psd = spectrum.welch_db(iq.astype(np.complex64), fs, nperseg=2048)
    info = spectrum.estimate_signal(f, psd)
    err = abs(info["cf_hz"] - 3000.0)
    return _ok("单音中心频率估计", info["found"] and err < 50,
               f"估计 {info['cf_hz']:.0f} Hz（真值 3000），误差 {err:.0f} Hz")


def test_doppler_fit() -> bool:
    """已知 S 曲线 —— 拟合必须把 f_dmax 和 TCA 拿回来。"""
    fs = 240_000.0
    dur = 8.0
    n = int(fs * dur)
    t = np.arange(n) / fs
    f_d = -3000.0 * np.tanh((t - dur / 2) / (dur / 12))
    iq = np.exp(1j * 2 * np.pi * np.cumsum(f_d) / fs)
    tr = doppler.track(iq.astype(np.complex64), fs, nperseg=512, search_hz=20e3)
    fit = doppler.fit_scurve(tr["t"], tr["f_fine"])
    ok = fit["ok"] and abs(fit["fd_max_hz"] - 3000) < 100 and abs(fit["tca_s"] - 4.0) < 0.1
    return _ok("多普勒 S 曲线拟合", ok,
               f"f_dmax={fit.get('fd_max_hz', float('nan')):.0f} Hz, "
               f"TCA={fit.get('tca_s', float('nan')):.2f} s, "
               f"RMSE={fit.get('rmse_hz', float('nan')):.0f} Hz")


def test_geoloc() -> bool:
    """两星交叉联合解算；单星时"可观测性"应显著变差（σ 与误差都放大）。"""
    p_true = np.array([300e3, 200e3])
    obs2 = geoloc.make_observations(p_true, azimuths=(45.0, 135.0), sigma_hz=5.0)
    r2 = geoloc.solve_station(obs2, 1621.25e6)
    err2 = float(np.hypot(r2["x"] - p_true[0], r2["y"] - p_true[1]))
    obs1 = geoloc.make_observations(p_true, azimuths=(45.0,), sigma_hz=5.0)
    r1 = geoloc.solve_station(obs1, 1621.25e6)
    err1 = float(np.hypot(r1["x"] - p_true[0], r1["y"] - p_true[1]))
    ok = r2["rank"] == 2 and err2 < 200 and err1 > 5 * err2
    return _ok("定位：两星精度远好于单星", ok,
               f"两星误差 {err2:.0f} m（σ {r2['sigma'][0]:.0f} m），"
               f"单星误差 {err1:.0f} m（σ {r1['sigma'][0]:.0f} m）")


TESTS = [test_rrc, test_viterbi, test_nrzm, test_pn, test_spectrum,
         test_doppler_fit, test_geoloc]


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                     # noqa: BLE001
            pass
    print(f"satcore {__import__('satcore').__version__} 自检")
    results = [t() for t in TESTS]
    passed = sum(results)
    print(f"\n{passed}/{len(results)} 通过")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    # IPython/Spyder 里 sys.exit 会被拦下并打印
    # "To exit: use 'exit', 'quit', or Ctrl-D." 的警告，所以只在终端里退出。
    from .cli import in_ipython
    _rc = main()
    if _rc and not in_ipython():
        sys.exit(_rc)
