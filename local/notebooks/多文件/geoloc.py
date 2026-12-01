"""定位：用测到的多普勒反解"我在哪"。

这是整个项目的上限所在——从"收星"到"定位"，原理只有一条：

    观测方程   f_d(p) = -(f0/c) · d/dt |r_sat(t) - p|

未知量 p 是测站位置（贴地时只有 x、y 两个自由度），方程是非线性的，
所以用 `scipy.optimize.least_squares` 迭代。**关键不是优化器，而是
"参数可不可观"**：

    一颗卫星、一个方向的过顶，测站沿"垂直于轨道"方向平移时，斜距变化
    很小 → 多普勒几乎不变 → 那个方向的可观测性极弱。
    本库自检里的实测数字：同样的 5 Hz 测频误差，两星交叉定位误差 27 m
    （1σ≈55 m），单星定位误差 1581 m（1σ≈947 m）——差了一个数量级。
    所以真实的多普勒定位必须靠多颗卫星（Orbcomm/铱星）或多个方向的过顶。

代码里专门留了一步 `matrix_rank` 检查：秩不够就直接标出"不可观"，
而不是给出一个看着像结果、其实随便乱飘的解。这是"工程代码"和
"玩具代码"的区别。
"""

from __future__ import annotations

import numpy as np

__all__ = ["C_LIGHT", "doppler_of_station", "solve_station", "synth_pass",
           "make_observations"]

C_LIGHT = 299_792_458.0


def doppler_of_station(p_xy: np.ndarray, sat_pos: np.ndarray,
                       sat_vel: np.ndarray, f0: float) -> np.ndarray:
    """正向模型：测站在 (x, y, 0)，求每个时刻的多普勒频移（Hz）。

    这是最小二乘里要被反复调用的函数，所以写成纯数组运算（无循环）。
    """
    p = np.array([p_xy[0], p_xy[1], 0.0])
    los = sat_pos - p                                # 测站 → 卫星
    dist = np.linalg.norm(los, axis=1)
    unit = los / dist[:, None]
    range_rate = np.sum(sat_vel * unit, axis=1)      # 远离为正
    return -f0 / C_LIGHT * range_rate


def solve_station(observations: list[dict], f0: float,
                  p0=(0.0, 0.0)) -> dict:
    """多星多普勒联合定位。

    参数
    ----
    observations : [{'pos': (n,3) m, 'vel': (n,3) m/s, 'f_d': (n,) Hz}, ...]
                   每颗卫星 / 每个过顶一组，可以来自不同方向
    f0           : 载频 Hz
    p0           : 初值（米）。故意给个偏差大的，看它能不能收敛

    返回 dict：x, y, rank, cov, sigma, rmse, converged
    """
    from scipy.optimize import least_squares

    def residual(p):
        parts = [doppler_of_station(p, o["pos"], o["vel"], f0) - o["f_d"]
                 for o in observations]
        return np.concatenate(parts)

    sol = least_squares(residual, np.asarray(p0, dtype=float),
                        method="trf", xtol=1e-12, ftol=1e-12)
    jac = sol.jac
    rank = int(np.linalg.matrix_rank(jac))
    n_obs = jac.shape[0]
    dof = max(n_obs - jac.shape[1], 1)
    rss = float(sol.fun @ sol.fun)
    try:
        cov = np.linalg.inv(jac.T @ jac) * rss / dof
        sigma = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        cov, sigma = None, np.array([np.nan, np.nan])
    return {
        "x": float(sol.x[0]),
        "y": float(sol.x[1]),
        "rank": rank,
        "observable": rank >= 2,
        "cov": cov,
        "sigma": sigma,
        "rmse": float(np.sqrt(rss / n_obs)),
        "nfev": int(sol.nfev),
        "converged": bool(sol.success),
    }


def synth_pass(az_deg: float, t_s: np.ndarray, v_sat: float = 7000.0,
               h_sat: float = 800e3, offset_m=(0.0, 0.0)):
    """造一条"卫星从头顶匀速飞过"的轨迹（直线近似，教学/自测用）。

    真实项目里 pos/vel 来自 TLE 的 SGP4 外推（见 orbit.py）；这里用直线
    是为了让"可观测性"这件事看得更清楚。
    """
    a = np.deg2rad(az_deg)
    vx, vy = -v_sat * np.cos(a), -v_sat * np.sin(a)
    pos = np.stack([offset_m[0] + vx * t_s,
                    offset_m[1] + vy * t_s,
                    np.full_like(t_s, h_sat)], axis=1)
    vel = np.tile([vx, vy, 0.0], (t_s.size, 1))
    return pos, vel


def make_observations(p_true_xy, azimuths=(45.0, 135.0),
                      t_span=(-200.0, 500.0), n=14, sigma_hz=20.0,
                      f0: float = 1621.25e6, seed: int = 42) -> list[dict]:
    """生成含噪观测（真值 -> 正向模型 -> 加高斯噪声）。

    sigma_hz 是测频误差。注意：定位误差 ∝ sigma_hz / f0 ——
    同样 20 Hz 的测频误差，在 1.6 GHz 上比在 137 MHz 上好一个数量级。
    """
    rng = np.random.default_rng(seed)
    t_s = np.linspace(t_span[0], t_span[1], n)
    obs = []
    for az in azimuths:
        pos, vel = synth_pass(az, t_s)
        f_true = doppler_of_station(p_true_xy, pos, vel, f0)
        obs.append({"az": az, "pos": pos, "vel": vel, "t_s": t_s,
                    "f_d": f_true + sigma_hz * rng.standard_normal(t_s.size)})
    return obs
