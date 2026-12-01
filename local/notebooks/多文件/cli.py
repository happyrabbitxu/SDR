"""命令行入口：把 satcore 的模块串成可执行的"一条龙"。

用法（在仓库根目录）：

    python -m satcore spectrum samples/meteor_lrpt_practice_288k.wav
    python -m satcore lrpt     samples/meteor_lrpt_practice_288k.wav
    python -m satcore apt      samples/noaa_apt_argentina.wav
    python -m satcore doppler  --synth
    python -m satcore pass     --days 2 --min-el 10
    python -m satcore geoloc
    python -m satcore report                 # 全跑一遍，生成 out/ 下的图和报告

设计约定：CLI 里**不写算法**，只做参数解析 + 调函数 + 打印。
算法要在库里，才能被别的程序复用、被单元测试覆盖。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import apt as apt_mod
from . import doppler as doppler_mod
from . import geoloc as geoloc_mod
from . import iqio, lrpt as lrpt_mod, orbit as orbit_mod, spectrum as spec_mod

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"


# --------------------------------------------------------------------------
# 输入
# --------------------------------------------------------------------------
class UserError(Exception):
    """用户输入/文件层面的错误（不是代码 bug）：只打一行提示，不打堆栈。"""


def in_ipython() -> bool:
    """是否跑在 IPython / Jupyter / Spyder 里。

    为什么要判断：IPython 会拦截 SystemExit，并打印
        UserWarning: To exit: use 'exit', 'quit', or Ctrl-D.
    （IPython/core/interactiveshell.py 的 run_code 里 warn 的那句）。
    所以入口在 IPython 下不调用 sys.exit()，在终端里照常返回退出码。

    用 IPython 自己的单例判断，比找命名空间里的 get_ipython 更可靠
    （脚本被 exec 到别的命名空间时那个名字可能不存在）。
    """
    if "IPython" not in sys.modules:
        return False
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except Exception:                          # noqa: BLE001
        return False


def _load_any(path: str, fs: float | None, fmt: str = "int8",
              max_seconds: float | None = None):
    """按扩展名判断是 WAV 还是裸 IQ，返回 (iq, fs)。"""
    p = Path(path)
    if not p.exists():
        raise UserError(f"文件不存在: {p}")
    if p.suffix.lower() == ".wav":
        return iqio.load_wav_iq(p, max_seconds=max_seconds)
    if fs is None:
        raise UserError("裸 IQ 文件必须给 --fs（文件里没有采样率信息）")
    return iqio.load_raw_iq(p, fmt=fmt, fs=fs, max_seconds=max_seconds)


def _plt():
    from .plotstyle import apply
    return apply()


# --------------------------------------------------------------------------
# 子命令
# --------------------------------------------------------------------------
def cmd_spectrum(args) -> int:
    iq, fs = _load_any(args.file, args.fs, args.format, args.max_s)
    iq = iqio.remove_dc(iq)
    info = iqio.describe(iq, fs)
    print(f"采样点 {info['samples']:,}，时长 {info['seconds']:.2f} s，fs={fs / 1e3:.1f} kHz")
    print(f"峰值 {info['peak']:.3f}，RMS {info['rms']:.3f}，"
          f"I/Q 功率比 {info['iq_power_ratio_db']:+.2f} dB")

    f, psd = spec_mod.welch_db(iq, fs, nperseg=args.nperseg)
    sig = spec_mod.estimate_signal(f, psd)
    if sig["found"]:
        print(f"检测到信号：中心 {sig['cf_hz'] / 1e3:+.2f} kHz，"
              f"带宽 {sig['bw_hz'] / 1e3:.2f} kHz，SNR {sig['snr_db']:.1f} dB")
    else:
        print("没找到明显信号（整段都是噪声？）")

    t, ff, s_db = spec_mod.stft_db(iq, fs, nperseg=args.nfft, overlap=0.75)
    plt = _plt()
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    spec_mod.plot_spectrum(f, psd, sig, ax=axes[0], title=f"{Path(args.file).name} 功率谱")
    spec_mod.plot_waterfall(t, ff, s_db, ax=axes[1],
                            title=f"瀑布图  (Δf={fs / args.nfft:.0f} Hz)")
    out = Path(args.out) if args.out else OUT / "spectrum.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"图已保存: {out}")
    return 0


def cmd_doppler(args) -> int:
    if args.synth:
        iq = _synth_iq(fs=240_000.0, dur=args.max_s or 8.0)
        fs = 240_000.0
        print("用合成数据（+3 kHz → -3 kHz 的 S 曲线，真值已知）")
    else:
        iq, fs = _load_any(args.file, args.fs, args.format, args.max_s)
        iq = iqio.remove_dc(iq)
        print(f"读入 {iq.size:,} 点，fs={fs / 1e3:.0f} kHz")
    tr = doppler_mod.track(iq, fs, nperseg=args.nperseg,
                           search_hz=args.search_khz * 1e3)
    print(f"帧数 {tr['t'].size}，时间步 {tr['dt_s'] * 1e3:.1f} ms，"
          f"频率分辨率 {tr['df_hz']:.0f} Hz")
    print(f"跟踪范围 {tr['f_fine'].min():+.0f} ~ {tr['f_fine'].max():+.0f} Hz，"
          f"摆幅 {tr['span_hz']:.0f} Hz")

    fit = doppler_mod.fit_scurve(tr["t"], tr["f_fine"])
    if fit["ok"]:
        print(f"S 曲线拟合：TCA={fit['tca_s']:.3f} s，fd_max={fit['fd_max_hz']:.0f} Hz，"
              f"τ={fit['tau_s']:.3f} s，RMSE={fit['rmse_hz']:.1f} Hz")

    plt = _plt()
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True,
                             sharex=True)
    spec_mod.plot_waterfall(tr["t"], tr["f"], tr["s_db"], ax=axes[0], title="")
    axes[0].set_ylim(-args.view_khz, args.view_khz)   # 纵轴单位是 kHz
    axes[1].plot(tr["t"], tr["f_coarse"] / 1e3, lw=0.8, alpha=0.4,
                 label="coarse argmax")
    axes[1].plot(tr["t"], tr["f_fine"] / 1e3, lw=2.0, color="crimson",
                 label="coarse-to-fine track")
    if fit["ok"]:
        axes[1].plot(tr["t"], doppler_mod.scurve_model(tr["t"], *fit["params"]) / 1e3,
                     "--", color="k", lw=1.2, label="S-curve fit")
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("Doppler [kHz]")
    axes[1].set_ylim(-args.view_khz, args.view_khz)
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="best", fontsize=8)
    axes[1].set_title("提取的多普勒曲线")
    out = Path(args.out) if args.out else OUT / "doppler_track.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"图已保存: {out}")
    return 0


def cmd_apt(args) -> int:
    res = apt_mod.decode(args.file, max_seconds=args.max_s, roll=args.roll,
                         align=not args.no_align, line_pixels=args.line_pixels)
    print(f"行宽 {res['line_pixels']} px（自动测定），共 {res['lines']} 行，"
          f"时长 {res['seconds']:.1f} s，行首平移 {res['offset']} px")
    base = Path(args.out) if args.out else OUT / "apt_image.png"
    base.parent.mkdir(parents=True, exist_ok=True)
    chans = res["channels"]
    if len(chans) > 1:
        print(f"检测到 A/B 两个通道逐行交替，已拆成 {len(chans)} 张图")
    for i, img in enumerate(chans):
        out = base if i == 0 else base.with_name(f"{base.stem}_{chr(65 + i)}{base.suffix}")
        apt_mod.save_png(out, img, gamma=args.gamma)
        print(f"图像已保存: {out}  ({img.shape[0]}×{img.shape[1]})")
    return 0


def cmd_lrpt(args) -> int:
    iq, fs = _load_any(args.file, args.fs, args.format, args.max_s)
    iq = iqio.remove_dc(iq)
    print(f"读入 {iq.size:,} 点，fs={fs / 1e3:.0f} kHz，"
          f"符号率 {fs / lrpt_mod.SPS / 1e3:.0f} ksymbol/s")
    res = lrpt_mod.demodulate(iq, fs)
    print(f"抽样相位 {res['phase']}，编码比特 {res['coded_bits']:,}，"
          f"信息比特 {res['info_bits']:,}")
    print(f"帧锁定: {'是' if res['lock'] else '否'}，解出 {res['frame_count']} 帧，"
          f"净数据 {res['frame_count'] * lrpt_mod.CADU_DATA_BYTES / 1024:.1f} kB")
    if res["frame_count"]:
        h = lrpt_mod.cadu_header(res["frames"][0])
        print(f"首帧头: 版本 {h['version']} / 航天器 0x{h['scid']:02X} / "
              f"虚拟信道 {h['vcid']} / 计数 {h['counter']}")
        print(f"首帧前 16 字节: {res['frames'][0][:16].hex(' ').upper()}")
    if args.save_cadu:
        p = Path(args.save_cadu)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"".join(res["frames"]))
        print(f"CADU 已保存: {p}")

    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    sym = res["symbols"]
    axes[0].plot(sym[: min(3000, sym.shape[0]), 0],
                 sym[: min(3000, sym.shape[0]), 1], ".", ms=2, alpha=0.5)
    axes[0].set_xlabel("I (real)")
    axes[0].set_ylabel("Q (imag, half-symbol delayed)")
    axes[0].set_title("OQPSK 星座图（I/Q 各 3 电平 = 样本码间串扰，判决仍正确）")
    axes[0].grid(alpha=0.3)
    axes[0].set_aspect("equal", adjustable="datalim")

    axes[1].hist(sym[:, 0], bins=80, alpha=0.6, label="I")
    axes[1].hist(sym[:, 1], bins=80, alpha=0.6, label="Q")
    axes[1].set_xlabel("symbol amplitude")
    axes[1].set_ylabel("count")
    axes[1].set_title("判决统计（双峰分离 = 眼睛张开）")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    out = Path(args.out) if args.out else OUT / "lrpt_constellation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"图已保存: {out}")
    return 0


def cmd_pass(args) -> int:
    sats, source = orbit_mod.get_satellites(args.group)
    print(f"TLE 来源: {source}，共 {len(sats)} 颗")
    if args.name:
        sats = [s for s in sats if args.name.lower() in s.name.lower()]
        if not sats:
            return print(f"没有名字含 '{args.name}' 的卫星") or 1

    t0 = orbit_mod.now_utc()
    ts = orbit_mod._timescale()
    t1 = ts.tt_jd(t0.tt + args.days)
    station = orbit_mod.make_station(args.lat, args.lon, args.alt)
    print(f"测站: {args.lat:.3f}N {args.lon:.3f}E {args.alt:.0f} m，"
          f"仰角门限 {args.min_el:.0f}°，载频 {args.f0_mhz:.3f} MHz")

    rows = orbit_mod.pass_table(sats, station, t0, t1, args.min_el,
                                args.f0_mhz * 1e6)
    if not rows:
        print("这段时间没有过顶，调低 --min-el 或加大 --days")
        return 0
    print(f"\n{'UTC 升起':<21}{'卫星':<20}{'最大仰角':>8}{'时长':>8}{'最大频移':>10}")
    print("-" * 68)
    for r in rows[: args.limit]:
        print(f"{r['rise'].utc_strftime('%Y-%m-%d %H:%M:%S'):<21}"
              f"{r['name']:<20}{r['max_el']:>7.1f}°{r['duration_s']:>7.0f}s"
              f"{r['max_doppler_hz'] / 1e3:>9.2f}k")
    if len(rows) > args.limit:
        print(f"… 共 {len(rows)} 次，只显示前 {args.limit} 次")

    if not args.no_plot:
        best = max(rows, key=lambda r: r["max_el"])
        sat = next(s for s in sats if s.name == best["name"])
        curve = orbit_mod.doppler_curve(sat, station, best["rise"], best["set"],
                                        args.f0_mhz * 1e6, n=500)
        plt = _plt()
        fig, ax1 = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
        ax1.plot(curve["t_rel_s"] / 60, curve["f_d_hz"] / 1e3, lw=1.8,
                 color="crimson", label="Doppler")
        ax1.set_xlabel("minutes from rise")
        ax1.set_ylabel("Doppler shift [kHz]", color="crimson")
        ax1.grid(alpha=0.3)
        ax2 = ax1.twinx()
        ax2.plot(curve["t_rel_s"] / 60, curve["elevation_deg"], "--",
                 color="steelblue", label="elevation")
        ax2.set_ylabel("elevation [deg]", color="steelblue")
        ax1.set_title(f"{best['name']}   f0={args.f0_mhz} MHz   "
                      f"max el={best['max_el']:.1f}°")
        out = Path(args.out) if args.out else OUT / "pass_doppler.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=130)
        print(f"图已保存: {out}")
    return 0


def cmd_geoloc(args) -> int:
    p_true = np.array([args.true_x_km * 1e3, args.true_y_km * 1e3])
    obs = geoloc_mod.make_observations(
        p_true, azimuths=tuple(args.az), sigma_hz=args.sigma,
        f0=args.f0_mhz * 1e6)
    res = geoloc_mod.solve_station(obs, args.f0_mhz * 1e6, p0=(0.0, 0.0))
    err = np.hypot(res["x"] - p_true[0], res["y"] - p_true[1])
    print(f"真值   x={p_true[0] / 1e3:+.2f} km  y={p_true[1] / 1e3:+.2f} km")
    print(f"解算   x={res['x'] / 1e3:+.3f} km  y={res['y'] / 1e3:+.3f} km")
    print(f"误差   {err:.1f} m，残差 RMSE {res['rmse']:.1f} Hz，"
          f"雅可比秩 {res['rank']}（=2 才可观）")
    if not res["observable"]:
        print("秩不足：该几何下某个方向不可观，必须增加卫星/过顶方向")
        return 1
    print(f"1σ: σx={res['sigma'][0]:.0f} m, σy={res['sigma'][1]:.0f} m")
    return 0


def cmd_report(args) -> int:
    from .report import run
    return run(OUT, quick=args.quick)


# --------------------------------------------------------------------------
def _synth_iq(fs: float = 240_000.0, dur: float = 8.0,
              snr_db: float = 10.0, seed: int = 0) -> np.ndarray:
    """合成一段带多普勒的卫星信号（时间轴压缩约 50 倍，便于几秒内看到 S 曲线）。"""
    rng = np.random.default_rng(seed)
    n = int(fs * dur)
    t = np.arange(n) / fs
    f_d = -3000.0 * np.tanh((t - dur / 2) / (dur / 12))
    phase = 2 * np.pi * np.cumsum(f_d) / fs
    sig = np.exp(1j * phase)
    p_noise = 1.0 / (10 ** (snr_db / 10))
    noise = np.sqrt(p_noise / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return (sig + noise).astype(np.complex64)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="satcore", description="卫星信号分析核心库（Python）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("file", nargs="?", help="WAV(IQ) 或裸 IQ 文件")
        p.add_argument("--fs", type=float, default=None, help="采样率 Hz（裸文件必填）")
        p.add_argument("--format", default="int8",
                       choices=["int8", "uint8", "int16"], help="裸 IQ 格式")
        p.add_argument("--max-s", type=float, default=None, help="只处理前 N 秒")
        p.add_argument("--out", default=None, help="输出图片路径")

    p = sub.add_parser("spectrum", help="功率谱 + 瀑布图 + 带宽/SNR 估计")
    add_common(p)
    p.add_argument("--nperseg", type=int, default=4096, help="Welch 分段长度")
    p.add_argument("--nfft", type=int, default=1024, help="STFT 帧长")
    p.set_defaults(func=cmd_spectrum)

    p = sub.add_parser("doppler", help="提取多普勒曲线并拟合 S 曲线")
    add_common(p)
    p.add_argument("--synth", action="store_true", help="用合成数据自测")
    p.add_argument("--nperseg", type=int, default=1024)
    p.add_argument("--search-khz", type=float, default=100.0)
    p.add_argument("--view-khz", type=float, default=10.0, help="画图纵轴范围")
    p.set_defaults(func=cmd_doppler)

    p = sub.add_parser("apt", help="NOAA APT 音频 → 云图")
    add_common(p)
    p.add_argument("--roll", type=int, default=None, help="手动指定行首平移量(px)")
    p.add_argument("--no-align", action="store_true", help="不平移，保留原始帧")
    p.add_argument("--line-pixels", type=int, default=None,
                   help="手动指定行宽；默认自动测定")
    p.add_argument("--gamma", type=float, default=1.0)
    p.set_defaults(func=cmd_apt)

    p = sub.add_parser("lrpt", help="Meteor LRPT：IQ → CCSDS 帧")
    add_common(p)
    p.add_argument("--save-cadu", default=None, help="把解出的帧存成文件")
    p.set_defaults(func=cmd_lrpt)

    p = sub.add_parser("pass", help="TLE 过顶预报 + 理论多普勒")
    p.add_argument("--group", default="weather")
    p.add_argument("--name", default=None, help="只看名字含关键字的卫星")
    p.add_argument("--days", type=float, default=2.0)
    p.add_argument("--min-el", type=float, default=10.0)
    p.add_argument("--f0-mhz", type=float, default=137.9)
    p.add_argument("--lat", type=float, default=orbit_mod.DEFAULT_STATION["lat"])
    p.add_argument("--lon", type=float, default=orbit_mod.DEFAULT_STATION["lon"])
    p.add_argument("--alt", type=float, default=orbit_mod.DEFAULT_STATION["elev_m"])
    p.add_argument("--limit", type=int, default=25)
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_pass)

    p = sub.add_parser("geoloc", help="多普勒最小二乘定位（可观测性演示）")
    p.add_argument("--true-x-km", type=float, default=300.0)
    p.add_argument("--true-y-km", type=float, default=200.0)
    p.add_argument("--az", type=float, nargs="+", default=[45.0, 135.0])
    p.add_argument("--sigma", type=float, default=20.0, help="测频误差 Hz")
    p.add_argument("--f0-mhz", type=float, default=1621.25)
    p.set_defaults(func=cmd_geoloc)

    p = sub.add_parser("report", help="全链路跑一遍，生成 out/ 下的图和报告")
    p.add_argument("--quick", action="store_true", help="缩短处理时长")
    p.set_defaults(func=cmd_report)
    return ap


def main(argv=None) -> int:
    # Windows 控制台默认 GBK，中文输出会乱码；统一切到 UTF-8。
    # （终端本身也得是 UTF-8：PowerShell 里先执行 chcp 65001）
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                     # noqa: BLE001
            pass

    # argparse 在 --help / 参数错误时会 sys.exit()；IPython 会把它拦下来
    # 并打印 "To exit: use 'exit', 'quit', or Ctrl-D."，所以转成返回值。
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)

    try:
        return args.func(args)
    except UserError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


def run(argv=None) -> int:
    """脚本式入口：终端里按退出码退出，IPython 里只跑不退出。"""
    code = main(argv)
    if code and not in_ipython():
        sys.exit(code)
    return int(code)


if __name__ == "__main__":
    run()
