"""轨道：用 TLE 算"什么时候卫星会飞过我头顶"，以及它该有多普勒。

三个必须分清的概念（新手最容易混）：

    TLE      两行轨道根数，是某一时刻的轨道"快照"。含 SGP4 的摄动项，
             **不包含**地球重力场的精确模型。一般几天内可用，超过一周误差
             可能到分钟级。下载地址：celestrak.org。
    SGP4     由 TLE 外推位置的解析模型。skyfield 里 `sat.at(t)` 就是它。
    过顶     仰角 > 门限（通常 5°~10°）的那段时间。通信窗口就是它。

多普勒曲线必须用"距离率"算，不能拿速度直接投影：

    pos = r_sat - r_station          （相对位置矢量）
    R   = |pos|                       （斜距）
    dR/dt = pos · v_rel / R           （斜距变化率，正 = 远离）
    f_d = -(f0/c) · dR/dt

本模块只依赖 skyfield；没有网络时用内置的几条 TLE 兜底（够做演示，
但**不要**拿它当真实预报用）。
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

__all__ = ["GROUPS", "BUILTIN_TLES", "make_station", "get_satellites",
           "list_passes", "doppler_curve", "pass_table"]

C_LIGHT_KM_S = 299_792.458

# 广西大学（南宁）附近，换成你实测的经纬高更准
DEFAULT_STATION = {"lat": 22.8400, "lon": 108.2900, "elev_m": 80.0}

GROUPS = {
    "weather": "https://celestrak.org/NORAD/elements/gp.php?GROUP=weather&FORMAT=tle",
    "noaa": "https://celestrak.org/NORAD/elements/gp.php?GROUP=noaa&FORMAT=tle",
    "stations": "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle",
    "amateur": "https://celestrak.org/NORAD/elements/gp.php?GROUP=amateur&FORMAT=tle",
}

# 离线兜底：2026-10-21 抓自 Celestrak 的 weather 组（演示用，会过期）
BUILTIN_TLES = """\
METEOR-M2 3
1 57166U 23091A   26294.28915516 -.00000009  00000+0  14724-4 0  9991
2 57166  98.5937 346.5899 0004466 150.2252 209.9182 14.24054645172465
METEOR-M2 4
1 59051U 24039A   26294.30610602  .00000021  00000+0  29259-4 0  9992
2 59051  98.7193 252.1149 0007319 156.7347 203.4163 14.22440844137199
NOAA 20 (JPSS-1)
1 43013U 17073A   26294.31201754  .00000078  00000+0  57825-4 0  9990
2 43013  98.7880 232.6999 0000218 102.0391 258.0810 14.19532416462361
NOAA 21 (JPSS-2)
1 54234U 22150A   26294.27231420  .00000055  00000+0  46944-4 0  9992
2 54234  98.7161 230.9815 0001694 158.6411 201.4836 14.19554778204434
METOP-C
1 43689U 18087A   26294.27356906  .00000075  00000+0  54266-4 0  9993
2 43689  98.7283 351.8293 0000931 141.5359 218.5885 14.21480155412747
"""


def _timescale():
    from skyfield.api import load
    return load.timescale()


def make_station(lat: float = DEFAULT_STATION["lat"],
                 lon: float = DEFAULT_STATION["lon"],
                 elev_m: float = DEFAULT_STATION["elev_m"]):
    """测站对象（WGS84 椭球上的一个点）。"""
    from skyfield.api import wgs84
    return wgs84.latlon(lat, lon, elevation_m=elev_m)


def _parse_tle(text: str, ts):
    from skyfield.api import EarthSatellite
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    sats = []
    i = 0
    while i + 2 < len(lines) + 1 and i + 2 <= len(lines):
        name, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
        if l1.startswith("1 ") and l2.startswith("2 "):
            sats.append(EarthSatellite(l1, l2, name, ts))
            i += 3
        else:
            i += 1
    return sats


def get_satellites(group: str = "weather", timeout: float = 15.0):
    """下载一组 TLE；失败则退回内置 TLE。

    返回 (sats, source)，source 是 'celestrak' 或 'builtin'，方便在报告里
    写明数据来源和新旧程度（TLE 越旧，预报越不准）。
    """
    ts = _timescale()
    url = GROUPS.get(group, group)
    try:
        import urllib.request
        with urllib.request.urlopen(url, timeout=timeout) as r:
            text = r.read().decode("utf-8", "replace")
        sats = _parse_tle(text, ts)
        if sats:
            return sats, "celestrak"
    except Exception:                       # noqa: BLE001  网络不可用时必须能跑
        pass
    return _parse_tle(BUILTIN_TLES, ts), "builtin"


def list_passes(sat, station, t0, t1, min_el: float = 10.0) -> list[dict]:
    """列出 [t0, t1] 内的过顶事件。

    返回 [{rise, culm, set, max_el}]，时间是 skyfield Time 对象，
    可以直接 .utc_strftime() 或 .tt 换算。
    """
    times, events = sat.find_events(station, t0, t1, altitude_degrees=min_el)
    out, cur = [], {}
    for t, ev in zip(times, events):
        if ev == 0:                          # 升起
            cur = {"rise": t}
        elif ev == 1:                        # 最高点
            cur["culm"] = t
        elif ev == 2:                        # 落下
            if "rise" in cur and "culm" in cur:
                alt, _, _ = (sat - station).at(cur["culm"]).altaz()
                out.append({"rise": cur["rise"], "culm": cur["culm"],
                            "set": t, "max_el": float(alt.degrees)})
            cur = {}
    return out


def doppler_curve(sat, station, t0, t1, f0_hz: float, n: int = 600) -> dict:
    """在 [t0, t1] 内算理论多普勒曲线。

    返回 dict：t_rel_s, f_d_hz, elevation_deg, range_km, range_rate_km_s
    """
    ts = _timescale()
    tt = ts.tt_jd(np.linspace(t0.tt, t1.tt, n))
    d = (sat - station).at(tt)
    pos = d.position.km                       # (3, n)
    vel = d.velocity.km_per_s                 # (3, n)
    dist = np.linalg.norm(pos, axis=0)
    r_hat = pos / dist
    range_rate = np.sum(vel * r_hat, axis=0)  # 远离为正
    f_d = -f0_hz / C_LIGHT_KM_S * range_rate
    alt, _, _ = d.altaz()
    return {
        "t_rel_s": (tt.tt - tt.tt[0]) * 86400.0,
        "f_d_hz": f_d,
        "elevation_deg": alt.degrees,
        "range_km": dist,
        "range_rate_km_s": range_rate,
    }


def pass_table(sats, station, t0, t1, min_el: float = 10.0,
               f0_hz: float = 137.9e6) -> list[dict]:
    """批量算过顶表，按时间排序。每行带上该次过顶的最大频移。"""
    rows = []
    for sat in sats:
        for p in list_passes(sat, station, t0, t1, min_el):
            curve = doppler_curve(sat, station, p["rise"], p["set"], f0_hz, n=120)
            rows.append({
                "name": sat.name,
                "rise": p["rise"],
                "culm": p["culm"],
                "set": p["set"],
                "max_el": p["max_el"],
                "max_doppler_hz": float(np.max(np.abs(curve["f_d_hz"]))),
                "duration_s": float((p["set"].tt - p["rise"].tt) * 86400.0),
            })
    rows.sort(key=lambda r: r["rise"].tt)
    return rows


def now_utc():
    """当前 UTC 时间（skyfield Time），给 CLI 用。"""
    ts = _timescale()
    d = datetime.now(timezone.utc)
    return ts.utc(d.year, d.month, d.day, d.hour, d.minute)
