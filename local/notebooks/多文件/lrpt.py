"""Meteor-M LRPT：把 IQ 一路解回 CCSDS 传输帧（CADU）。

这是本项目"数字卫星"方向最核心的一段代码，也是最能体现"软件无线电"
价值的地方：市面上没有便宜的 LRPT 接收机，全靠在 CPU 里做 DSP。

发射端链路（见 tools/lrpt_modulate.py，参数抄自真实的 Meteor-M 下行）：

    CADU(1024 B = ASM 4 B + 数据 892 B + RS 校验 128 B)
      → CCSDS 加扰（x^8+x^7+x^5+x^3+1，初值 0xFF，每帧重置、跳过 ASM）
      → NRZ-M 差分编码（跨帧连续）
      → 卷积编码 r=1/2, K=7, G1=171(八进制)=0x79, G2=133=0x5B
      → OQPSK（偶比特→I，奇比特→Q，Q 延迟半个符号）
      → RRC 成形 α=0.5，4 样点/符号 → 288 kHz

接收端必须**严格逆序**做一遍，本模块的顺序就是：

    iq → 匹配滤波(RRC) → 符号同步(4 sps→1 sps) → OQPSK 判决
       → Viterbi 译码 → NRZ-M 差分译码 → 解扰 → 找 ASM → 1024 B 帧

每一步都有坑，注释里逐个标了。

> 关于本项目 samples/ 里的练习样本：它是用 tools/lrpt_modulate.py 生成的，
> 那个脚本的 RRC 用的是 `(1-α)·sin(πt)` 这种非标准变体（Nyquist 条件差一点，
> 相邻符号串扰约 20%）。本模块坚持用标准 RRC——因为真实卫星是标准的。
> 匹配滤波"失配"只损失几 dB，实测这份样本仍然 100% 锁定、误码为零，
> 这本身就是个好练习：**接收机对发射端的小偏差是有容忍度的**。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = [
    "ASM", "SPS", "rrc_taps", "matched_filter", "estimate_symbol_phase",
    "oqpsk_hard_bits", "viterbi_decode", "nrzm_decode", "pn_sequence",
    "descramble", "find_frames", "demodulate", "cadu_header",
]

ASM = b"\x1a\xcf\xfc\x1d"     # 帧同步字，CCSDS 标准（0x1ACFFC1D）
CADU_SIZE = 1024
ASM_SIZE = 4
RS_PARITY = 128               # Reed-Solomon(255,223) 校验占用每帧最后 128 字节
CADU_DATA_BYTES = CADU_SIZE - ASM_SIZE - RS_PARITY   # 892 字节净数据/帧
SPS = 4                       # 每符号采样数（发射端 288 kHz / 72 ksymbol/s）
RRC_SPAN = 33
RRC_ALPHA = 0.5

# 卷积码参数：K=7（6 级寄存器），生成多项式 G1=0x79, G2=0x5B
_PARITY = np.array([bin(x).count("1") & 1 for x in range(256)], dtype=np.uint8)


# --------------------------------------------------------------------------
# 1) 匹配滤波与符号同步
# --------------------------------------------------------------------------
def rrc_taps(span: int = RRC_SPAN, sps: int = SPS,
             alpha: float = RRC_ALPHA) -> np.ndarray:
    """根升余弦（RRC）滤波器系数，归一化为单位能量。

    发射端用它成形，接收端用同一个滤波器做"匹配滤波"——两次 RRC 串起来
    就是一个完整的升余弦响应，满足 Nyquist 无码间串扰条件。

        h(t) = [sin(πt(1-α)) + 4αt·cos(πt(1+α))] / [πt(1-(4αt)²)]

    两个必须处理的数值陷阱：
      1. t=0 时是 0/0，取极限 h(0) = 1-α+4α/π；
      2. t=±1/(4α) 时同样是 0/0，必须单独取极限，否则系数出现 NaN，
         整条链路直接废掉（这是最常见的报错来源）。
    """
    n = span * sps + 1
    half = n // 2
    t = (np.arange(n) - half) / sps
    a = alpha
    with np.errstate(divide="ignore", invalid="ignore"):
        h = (np.sin(np.pi * t * (1 - a)) + 4 * a * t * np.cos(np.pi * t * (1 + a))) / (
            np.pi * t * (1 - (4 * a * t) ** 2))
    h[t == 0] = 1 - a + 4 * a / np.pi
    tq = 1.0 / (4 * a)
    near = np.isclose(np.abs(t), tq, atol=1e-12)
    h[near] = a / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * a))
                                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * a)))
    h = np.nan_to_num(h)
    return (h / np.sqrt((h ** 2).sum())).astype(np.float32)


def matched_filter(iq: np.ndarray, taps: np.ndarray | None = None) -> np.ndarray:
    """RRC 匹配滤波（'same' 对齐，不引入符号级延迟）。

    OQPSK 是复数信号，所以直接对整个复数序列卷积（I、Q 各滤一遍）。
    """
    from scipy.signal import fftconvolve
    if taps is None:
        taps = rrc_taps()
    return fftconvolve(iq, taps, mode="same").astype(np.complex64)


def estimate_symbol_phase(y: np.ndarray, sps: int = SPS) -> int:
    """在 0..sps-1 里找最佳抽样相位（"眼睛张开最大"的那个相位）。

    正确相位上，1 sps 的样点都落在 ±1 附近；错相位会落在过渡带，
    平均幅度被码间串扰拉低。所以"平均 |样点| 最大的相位"就是最佳相位。
    真实接收机用 Gardner/Mueller-Müller 闭环逐符号跟踪（能抵抗采样钟漂移），
    这里用一次性的全局估计——对几十秒的干净录音足够。
    """
    scores = [float(np.abs(y[p::sps]).mean()) for p in range(sps)]
    return int(np.argmax(scores))


def oqpsk_hard_bits(y: np.ndarray, phase: int = 0, sps: int = SPS):
    """OQPSK 硬判决：I 路在 phase+4k，Q 路在 phase+2+4k（Q 延迟半符号）。

    发射端约定：比特 0 → +1，比特 1 → -1。
    返回 (coded_bits, symbols)。symbols 用于画星座图（诊断用）。
    """
    i_sym = y[phase::sps]
    q_sym = y[phase + sps // 2::sps]
    n = min(i_sym.size, q_sym.size)
    i_sym, q_sym = i_sym[:n], q_sym[:n]
    bits = np.empty(2 * n, dtype=np.uint8)
    bits[0::2] = (i_sym.real < 0)
    bits[1::2] = (q_sym.imag < 0)
    return bits, np.stack([i_sym.real, q_sym.imag], axis=1)


# --------------------------------------------------------------------------
# 2) Viterbi 译码（r=1/2, K=7）
# --------------------------------------------------------------------------
def _build_trellis():
    """预计算 64 状态的转移表。

    编码器约定（务必和发射端保持一致，错了就永远是 50% 误码）：
        state 的第 j 位 = i-6+j 时刻的比特（bit0 最老，bit5 最新）
        next_state = (state >> 1) | (bit << 5)
        symbol = (bit << 6) | state
        g1 = parity(symbol & 0x79), g2 = parity(symbol & 0x5B)
    """
    nxt = np.zeros((64, 2), dtype=np.int64)
    g1 = np.zeros((64, 2), dtype=np.int64)
    g2 = np.zeros((64, 2), dtype=np.int64)
    pred = np.zeros((64, 2), dtype=np.int64)
    pb = np.zeros((64, 2), dtype=np.int64)
    seen = np.zeros(64, dtype=np.int64)
    for s in range(64):
        for b in range(2):
            nxt[s, b] = (s >> 1) | (b << 5)
            sym = (b << 6) | s
            g1[s, b] = _PARITY[sym & 0x79]
            g2[s, b] = _PARITY[sym & 0x5B]
    for s in range(64):
        for b in range(2):
            ns = nxt[s, b]
            pred[ns, seen[ns]] = s
            pb[ns, seen[ns]] = b
            seen[ns] += 1
    return {"pred": pred, "pb": pb, "g1": g1, "g2": g2}


_TRELLIS = _build_trellis()


def viterbi_decode(soft: np.ndarray, trellis: dict | None = None) -> np.ndarray:
    """软判决 Viterbi 译码。

    输入 soft：每个编码比特一个实数（+1 表示"像 0"，-1 表示"像 1"），
    长度必须是偶数（每 2 个对应 1 个信息比特）。

    为什么一定要 Viterbi：卷积码没有"逐比特最优"这回事，必须找整条路径
    的最优解。硬判决再纠错会把"接近 0"的有用信息丢掉，软判决能多赚约 2 dB。

    实现：64 个状态各存一条"累计相关度"最高路径的分支选择，
    走完整个序列后从最优终态回溯。
    """
    trellis = trellis or _TRELLIS
    pred, pb = trellis["pred"], trellis["pb"]
    g1, g2 = trellis["g1"], trellis["g2"]
    n = soft.size // 2
    r = soft[: 2 * n].reshape(n, 2)

    # 每个分支的"期望符号"：比特 0 → +1，比特 1 → -1
    m1 = np.where(g1[pred, pb] == 0, 1.0, -1.0).astype(np.float32)
    m2 = np.where(g2[pred, pb] == 0, 1.0, -1.0).astype(np.float32)

    pm = np.full(64, -1e9, dtype=np.float32)
    pm[0] = 0.0                       # 编码器从全零状态开始（前导 6 个 0）
    decisions = np.zeros((64, n), dtype=np.uint8)
    for i in range(n):
        x0 = r[i, 0]
        x1 = r[i, 1]
        a = pm[pred[:, 0]] + m1[:, 0] * x0 + m2[:, 0] * x1
        c = pm[pred[:, 1]] + m1[:, 1] * x0 + m2[:, 1] * x1
        take = c > a
        decisions[:, i] = take
        pm = np.where(take, c, a)
        pm -= pm.max()                # 防止数值下溢，不影响路径比较

    s = int(np.argmax(pm))
    out = np.zeros(n, dtype=np.uint8)
    for i in range(n - 1, -1, -1):
        k = int(decisions[s, i])
        out[i] = pb[s, k]
        s = int(pred[s, k])
    return out


def nrzm_decode(bits: np.ndarray) -> np.ndarray:
    """NRZ-M（差分）译码：data[i] = enc[i] XOR enc[i-1]。

    差分编码的作用：接收端即使把整段比特反相，也能正确恢复。
    代价是一个比特错误会连带影响下一个比特（误码倍增）——所以解码顺序
    必须是"先 Viterbi 再差分"，反过来就全毁了。
    """
    if bits.size == 0:
        return bits
    return np.concatenate([[bits[0]], bits[1:] ^ bits[:-1]]).astype(np.uint8)


def nrzm_encode(bits: np.ndarray, last: int = 0):
    """NRZ-M 编码（发射端用，这里给自检和造测试信号用）。

    返回 (encoded, 末状态)。末状态要跨帧传下去，否则每帧边界都会错一个比特。
    """
    enc = (np.bitwise_xor.accumulate(bits) ^ np.uint8(last)).astype(np.uint8)
    return enc, int(enc[-1]) if enc.size else last


def conv_encode(bits: np.ndarray) -> np.ndarray:
    """卷积编码 r=1/2、K=7（发射端，配套 viterbi_decode 做自检）。

    输出顺序：每个输入比特输出 (g1, g2) 两个比特，g1 在前。
    开头补 6 个 0，让编码器从全零状态起步——接收端才能用 state=0 初始化。
    """
    n = bits.size
    padded = np.concatenate([np.zeros(6, dtype=np.uint8), bits.astype(np.uint8)])
    win = np.lib.stride_tricks.sliding_window_view(padded, 7)[:n]
    state = np.zeros(n, dtype=np.uint8)
    for j in range(6):
        state |= win[:, j] << j
    sym = (win[:, 6].astype(np.int64) << 6) | state.astype(np.int64)
    out = np.empty(2 * n, dtype=np.uint8)
    out[0::2] = _PARITY[sym & 0x79]
    out[1::2] = _PARITY[sym & 0x5B]
    return out


# --------------------------------------------------------------------------
# 3) 解扰与帧同步
# --------------------------------------------------------------------------
def pn_sequence(nbytes: int) -> np.ndarray:
    """CCSDS 伪随机序列：x^8 + x^7 + x^5 + x^3 + 1，初值 0xFF。

    加扰让数据接近"随机"，保证符号定时恢复有足够的跳变；解扰就是
    再异或一次同样的序列。注意每帧重置、且跳过开头的 ASM 4 字节——
    不然同步字也被打乱，就再也找不到帧头了。
    """
    sr = 0xFF
    out = np.empty(nbytes, dtype=np.uint8)
    for i in range(nbytes):
        out[i] = sr
        for _ in range(8):
            fb = (sr ^ (sr >> 2) ^ (sr >> 4) ^ (sr >> 7)) & 1
            sr = ((sr << 1) | fb) & 0xFF
    return out


def descramble(frame: bytes, pn: np.ndarray | None = None) -> bytes:
    """解一帧 1024 字节的 CADU：前 4 字节 ASM 原样保留，其余异或 PN 序列。"""
    pn = pn if pn is not None else pn_sequence(CADU_SIZE - ASM_SIZE)
    body = np.frombuffer(frame[ASM_SIZE:], dtype=np.uint8) ^ pn
    return bytes(frame[:ASM_SIZE]) + body.tobytes()


def find_frames(data: bytes) -> list[bytes]:
    """在字节流里找 ASM，并按 1024 的节拍把帧切出来（已解扰）。

    为什么要"按节拍"而不是每 1024 字节切：解码器输出的第一个比特不一定
    落在帧首（前面有滤波器瞬态、符号相位等因素），必须自己找同步。
    找到第一个 ASM 之后，后面每隔 1024 字节校验一次同步字——这叫
    "帧同步 + 保持"，是数字通信接收机的标准动作。
    """
    frames = []
    pos = data.find(ASM)
    pn = pn_sequence(CADU_SIZE - ASM_SIZE)
    while pos >= 0 and pos + CADU_SIZE <= len(data):
        if data[pos: pos + 4] == ASM:
            frames.append(descramble(data[pos: pos + CADU_SIZE], pn))
            pos = data.find(ASM, pos + CADU_SIZE)
        else:
            pos = data.find(ASM, pos + 1)
    return frames


def cadu_header(frame: bytes) -> dict:
    """解出 CCSDS 传输帧头（ASM 之后的头 2 字节 + 帧计数）。

    帧结构：ASM(4 B) | 版本(2 bit) 航天器ID(8 bit) 虚拟信道ID(6 bit) | 帧计数(4 B) | ...

    第 1~2 字节：版本号(2 bit) | 航天器 ID(8 bit) | 虚拟信道 ID(6 bit)
    第 3~6 字节：虚拟信道帧计数（每帧 +1，丢帧就是从这里发现的）
    """
    body = frame[ASM_SIZE:] if frame[:ASM_SIZE] == ASM else frame
    if len(body) < 6:
        return {}
    w = (body[0] << 8) | body[1]
    return {
        "version": (w >> 14) & 0x03,
        "scid": (w >> 6) & 0xFF,
        "vcid": w & 0x3F,
        "counter": int.from_bytes(body[2:6], "big"),
    }


# --------------------------------------------------------------------------
# 4) 一条龙
# --------------------------------------------------------------------------
def demodulate(iq: np.ndarray, fs: float, sps: int = SPS,
               phase: int | None = None) -> dict:
    """IQ → 帧。返回 dict（bits / frames / 星座 / 各阶段计数）。

    调用者通常只关心 frames 和 asm_lock；其余字段是给报告和排错用的。
    """
    y = matched_filter(iq)
    if phase is None:
        phase = estimate_symbol_phase(y, sps)
    coded, symbols = oqpsk_hard_bits(y, phase, sps)

    soft = np.where(coded == 0, 1.0, -1.0).astype(np.float32)
    info = viterbi_decode(soft)
    data = nrzm_decode(info)
    nbytes = data.size // 8
    stream = np.packbits(data[: nbytes * 8]).tobytes()
    frames = find_frames(stream)

    # 帧间隔应为 1024；若出现 2048 说明中途漏了一帧（可用来估误帧率）
    hits = len(frames)
    expected = (len(stream) // CADU_SIZE) if stream else 0
    return {
        "phase": int(phase),
        "coded_bits": int(coded.size),
        "info_bits": int(info.size),
        "bytes": len(stream),
        "frames": frames,
        "frame_count": hits,
        "lock": hits > 0,
        "lock_ratio": hits / max(expected, 1),
        "symbols": symbols,
        "one_ratio": float(coded.mean()) if coded.size else 0.0,
        "fs": fs,
    }
