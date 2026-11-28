"""全链路报告：一条命令跑完"读数据 → 看频谱 → 解调 → 定位"。

产物（默认写到 out/）：

    01_spectrum.png      LRPT 练习样本的功率谱 + 瀑布图
    02_lrpt.png          OQPSK 星座图 + 判决统计
    03_apt.png           NOAA APT 云图
    04_doppler.png       合成多普勒曲线 + S 曲线拟合
    05_pass.png          真实 TLE 算出的过顶多普勒曲线
    分析报告.md           上面所有数字的汇总

每一节都独立 try/except：某一节失败（比如没网、样本缺失）不会让整份
报告挂掉，只在报告里把该节标成"跳过/失败"。这是"能交给别人跑"的底线。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import apt as apt_mod
from . import doppler as doppler_mod
from . import geoloc as geoloc_mod
from . import iqio, lrpt as lrpt_mod, orbit as orbit_mod, spectrum as spec_mod
from .cli import _synth_iq

METEOR = "samples/meteor_lrpt_practice_288k.wav"
NOAA = "samples/noaa_apt_argentina.wav"


def _section(results, name, fn):
    """跑一节，成功/失败都记进 results，绝不让异常冒出去。"""
    t0 = time.time()
    try:
        info = fn()
        results.append({"name": name, "ok": True, "seconds": time.time() - t0,
                        "info": info or {}})
        print(f"[ok] {name}  ({time.time() - t0:.1f} s)")
    except Exception as exc:                       # noqa: BLE001
        results.append({"name": name, "ok": False, "seconds": time.time() - t0,
                        "info": {"error": f"{type(exc).__name__}: {exc}"}})
        print(f"[!!] {name} 失败: {exc}")


def run(out_dir: Path = Path("out"), quick: bool = False) -> int:
    root = Path(__file__).resolve().parents[1]
    out_dir.mkdir(parents=True, exist_ok=True)
    mpl = _mpl()
    results: list[dict] = []

    # ---- 1. 频谱 --------------------------------------------------------
    def spectrum_section():
        iq, fs = iqio.load_wav_iq(root / METEOR, max_seconds=5.0)
        iq = iqio.remove_dc(iq)
        f, psd = spec_mod.welch_db(iq, fs, nperseg=4096)
        sig = spec_mod.estimate_signal(f, psd)
        t, ff, s_db = spec_mod.stft_db(iq, fs, nperseg=1024)
        fig, axes = mpl.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
        spec_mod.plot_spectrum(f, psd, sig, ax=axes[0],
                               title="Meteor LRPT 练习样本 · 功率谱")
        spec_mod.plot_waterfall(t, ff, s_db, ax=axes[1],
                                title="瀑布图（288 kHz 采样，4 样点/符号）")
        fig.savefig(out_dir / "01_spectrum.png", dpi=130)
        mpl.close(fig)
        return {"fs": fs, "cf_khz": sig["cf_hz"] / 1e3,
                "bw_khz": sig["bw_hz"] / 1e3, "snr_db": sig["snr_db"],
                "samples": int(iq.size)}

    _section(results, "功率谱与瀑布图", spectrum_section)

    # ---- 2. LRPT 解调 ---------------------------------------------------
    def lrpt_section():
        secs = 1.0 if quick else 2.0
        iq, fs = iqio.load_wav_iq(root / METEOR, max_seconds=secs)
        iq = iqio.remove_dc(iq)
        res = lrpt_mod.demodulate(iq, fs)
        sym = res["symbols"]
        fig, axes = mpl.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        lim = min(3000, sym.shape[0])
        axes[0].plot(sym[:lim, 0], sym[:lim, 1], ".", ms=2, alpha=0.5)
        axes[0].set_xlabel("I (real)")
        axes[0].set_ylabel("Q (imag, 半符号延迟)")
        axes[0].set_title("OQPSK 星座图（I/Q 各 3 电平 = 样本码间串扰，判决仍正确）")
        axes[0].grid(alpha=0.3)
        axes[0].set_aspect("equal", adjustable="datalim")
        axes[1].hist(sym[:, 0], bins=80, alpha=0.6, label="I 路")
        axes[1].hist(sym[:, 1], bins=80, alpha=0.6, label="Q 路")
        axes[1].set_xlabel("符号幅度")
        axes[1].set_ylabel("计数")
        axes[1].set_title("判决统计（双峰分离 = 眼睛张开）")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        fig.savefig(out_dir / "02_lrpt.png", dpi=130)
        mpl.close(fig)
        hdr = lrpt_mod.cadu_header(res["frames"][0]) if res["frames"] else {}
        return {"frames": res["frame_count"], "lock": res["lock"],
                "phase": res["phase"], "coded_bits": res["coded_bits"],
                "info_bits": res["info_bits"], "header": hdr,
                "head_hex": res["frames"][0][:16].hex(" ").upper()
                if res["frames"] else ""}

    _section(results, "LRPT 解调（IQ → CCSDS 帧）", lrpt_section)

    # ---- 3. APT 云图 ----------------------------------------------------
    def apt_section():
        res = apt_mod.decode(root / NOAA)
        names = []
        for i, img in enumerate(res["channels"]):
            name = "03_apt.png" if i == 0 else f"03_apt_{chr(65 + i)}.png"
            apt_mod.save_png(out_dir / name, img)
            names.append(name)
        return {"lines": res["lines"], "seconds": res["seconds"],
                "offset": res["offset"], "line_pixels": res["line_pixels"],
                "channels": len(res["channels"]), "files": names}

    _section(results, "NOAA APT 云图", apt_section)

    # ---- 4. 多普勒曲线 --------------------------------------------------
    def doppler_section():
        fs = 240_000.0
        iq = _synth_iq(fs=fs, dur=8.0)
        tr = doppler_mod.track(iq, fs, nperseg=1024, search_hz=20e3)
        fit = doppler_mod.fit_scurve(tr["t"], tr["f_fine"])
        fig, axes = mpl.subplots(2, 1, figsize=(10, 7), constrained_layout=True,
                                 sharex=True)
        spec_mod.plot_waterfall(tr["t"], tr["f"], tr["s_db"], ax=axes[0],
                                title="合成信号瀑布图（真值 +3 → -3 kHz）")
        axes[0].set_ylim(-10, 10)              # 纵轴单位是 kHz；不放大看不到那条细线
        axes[0].set_xlabel("时间 [s]")
        axes[1].plot(tr["t"], tr["f_fine"] / 1e3, lw=1.8, color="crimson",
                     label="提取的多普勒")
        if fit["ok"]:
            axes[1].plot(tr["t"], doppler_mod.scurve_model(tr["t"], *fit["params"]) / 1e3,
                         "--", color="k", label=f"S 曲线拟合 (RMSE {fit['rmse_hz']:.0f} Hz)")
        axes[1].set_xlabel("时间 [s]")
        axes[1].set_ylabel("多普勒 [kHz]")
        axes[1].set_ylim(-6, 6)
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=8)
        fig.savefig(out_dir / "04_doppler.png", dpi=130)
        mpl.close(fig)
        return {"fd_max": fit.get("fd_max_hz"), "tca": fit.get("tca_s"),
                "rmse": fit.get("rmse_hz"), "span": tr["span_hz"]}

    _section(results, "多普勒曲线提取与拟合", doppler_section)

    # ---- 5. TLE 过顶 ----------------------------------------------------
    def pass_section():
        sats, source = orbit_mod.get_satellites("weather", timeout=8.0)
        station = orbit_mod.make_station()
        t0 = orbit_mod.now_utc()
        ts = orbit_mod._timescale()
        t1 = ts.tt_jd(t0.tt + 2.0)
        rows = orbit_mod.pass_table(sats, station, t0, t1, 10.0, 137.9e6)
        if not rows:
            return {"source": source, "passes": 0}
        best = max(rows, key=lambda r: r["max_el"])
        sat = next(s for s in sats if s.name == best["name"])
        curve = orbit_mod.doppler_curve(sat, station, best["rise"], best["set"],
                                        137.9e6, n=500)
        fig, ax1 = mpl.subplots(figsize=(9, 4.6), constrained_layout=True)
        ax1.plot(curve["t_rel_s"] / 60, curve["f_d_hz"] / 1e3, lw=1.8,
                 color="crimson", label="理论多普勒")
        ax1.set_xlabel("距升起的分钟数")
        ax1.set_ylabel("多普勒 [kHz]", color="crimson")
        ax1.grid(alpha=0.3)
        ax2 = ax1.twinx()
        ax2.plot(curve["t_rel_s"] / 60, curve["elevation_deg"], "--",
                 color="steelblue", label="仰角")
        ax2.set_ylabel("仰角 [deg]", color="steelblue")
        ax1.set_title(f"{best['name']}  f0=137.9 MHz  max el={best['max_el']:.1f}°")
        fig.savefig(out_dir / "05_pass.png", dpi=130)
        mpl.close(fig)
        return {"source": source, "passes": len(rows), "best": best["name"],
                "max_el": best["max_el"], "max_doppler": best["max_doppler_hz"],
                "rise": best["rise"].utc_strftime("%Y-%m-%d %H:%M:%S")}

    _section(results, "TLE 过顶预报", pass_section)

    # ---- 6. 定位 --------------------------------------------------------
    def geoloc_section():
        p_true = np.array([300e3, 200e3])
        obs = geoloc_mod.make_observations(p_true, sigma_hz=20.0)
        res = geoloc_mod.solve_station(obs, 1621.25e6)
        err = float(np.hypot(res["x"] - p_true[0], res["y"] - p_true[1]))
        return {"err_m": err, "rank": res["rank"], "rmse": res["rmse"],
                "sigma_x": float(res["sigma"][0]), "sigma_y": float(res["sigma"][1])}

    _section(results, "多普勒最小二乘定位", geoloc_section)

    md = _write_report(out_dir / "分析报告.md", results)
    print(f"\n报告已生成: {md}")
    return 0


def _mpl():
    from .plotstyle import apply
    return apply()


def _write_report(path: Path, results: list[dict]) -> Path:
    get = {r["name"]: r for r in results}
    L = ["# 卫星信号分析报告", "",
         "> 由 `python -m satcore report` 自动生成，所有数字可在终端复现。", ""]

    s = get.get("功率谱与瀑布图")
    if s and s["ok"]:
        i = s["info"]
        L += ["## 1. 信号在频谱上长什么样", "",
              f"- 采样率 {i['fs'] / 1e3:.0f} kHz，处理 {i['samples']:,} 个复采样点",
              f"- 中心频率偏移 **{i['cf_khz']:+.2f} kHz**，占用带宽 **{i['bw_khz']:.2f} kHz**",
              f"- 信噪比 **{i['snr_db']:.1f} dB**（噪声底以上 6 dB 门限法）", "",
              "![功率谱与瀑布图](01_spectrum.png)", ""]

    s = get.get("LRPT 解调（IQ → CCSDS 帧）")
    if s and s["ok"]:
        i = s["info"]
        h = i.get("header") or {}
        L += ["## 2. Meteor LRPT：从 IQ 解回传输帧", "",
              f"- 抽样相位 {i['phase']}，编码比特 {i['coded_bits']:,} → "
              f"信息比特 {i['info_bits']:,}",
              f"- 帧同步：**{'锁定' if i['lock'] else '未锁定'}**，"
              f"解出 **{i['frames']} 帧** CADU（每帧 1024 字节，含 RS 校验）",
              ]
        if h:
            L += [f"- 首帧头：版本 {h['version']} / 航天器 0x{h['scid']:02X} / "
                  f"虚拟信道 {h['vcid']} / 帧计数 {h['counter']}",
                  f"- 首帧前 16 字节：`{i['head_hex']}`"]
        L += ["", "链路：RRC 匹配滤波 → 符号同步 → OQPSK 判决 → Viterbi(r=1/2,K=7) "
              "→ NRZ-M 差分译码 → 解扰 → ASM 同步。", "",
              "![星座图](02_lrpt.png)", ""]

    s = get.get("NOAA APT 云图")
    if s and s["ok"]:
        i = s["info"]
        L += ["## 3. NOAA APT：音频还原成云图", "",
              f"- 时长 {i['seconds']:.1f} s → 行宽 {i['line_pixels']} px、"
              f"{i['lines']} 行（自动测定，非硬编码）",
              f"- 行首平移 {i['offset']} px；检测到 {i['channels']} 个通道逐行交替，已拆分", "",
              "![APT 云图](03_apt.png)", ""]
        if i["channels"] > 1:
            L += ["![APT 第二通道](03_apt_B.png)", ""]

    s = get.get("多普勒曲线提取与拟合")
    if s and s["ok"]:
        i = s["info"]
        L += ["## 4. 多普勒曲线", "",
              f"- 跟踪摆幅 {i['span']:.0f} Hz"
              + (f"，S 曲线拟合：f_dmax={i['fd_max']:.0f} Hz，TCA={i['tca']:.2f} s，"
                 f"RMSE={i['rmse']:.1f} Hz" if i.get("fd_max") else ""), "",
              "![多普勒曲线](04_doppler.png)", ""]

    s = get.get("TLE 过顶预报")
    if s and s["ok"]:
        i = s["info"]
        if i.get("passes"):
            L += ["## 5. 真实轨道：TLE 预报", "",
                  f"- TLE 来源：{i['source']}；未来 2 天内满足仰角 ≥10° 的过顶 "
                  f"{i['passes']} 次",
                  f"- 最佳一次：{i['best']}，{i['rise']} UTC 升起，"
                  f"最大仰角 {i['max_el']:.1f}°，最大频移 {i['max_doppler'] / 1e3:.2f} kHz", "",
                  "![过顶多普勒](05_pass.png)", ""]
        else:
            L += ["## 5. 真实轨道：TLE 预报", "", "- 这两天内没有满足条件的过顶。", ""]

    s = get.get("多普勒最小二乘定位")
    if s and s["ok"]:
        i = s["info"]
        L += ["## 6. 定位：多普勒反解测站", "",
              f"- 雅可比秩 {i['rank']}（2 = 两个方向都可观）",
              f"- 定位误差 **{i['err_m']:.1f} m**，残差 RMSE {i['rmse']:.1f} Hz",
              f"- 1σ：σx={i['sigma_x']:.0f} m，σy={i['sigma_y']:.0f} m", ""]

    failed = [r for r in results if not r["ok"]]
    if failed:
        L += ["## 未完成的环节", ""]
        for r in failed:
            L.append(f"- **{r['name']}**：{r['info'].get('error', '未知错误')}")
        L.append("")

    L += ["---", "",
          "复现：`python -m satcore report` ｜ 单节：`python -m satcore --help`", ""]
    path.write_text("\n".join(L), encoding="utf-8")
    return path
