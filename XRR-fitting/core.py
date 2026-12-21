
import os
import sys
import json
import re
import csv
import threading
import traceback

import numpy as np

try:
    from scipy.optimize import least_squares
    from scipy.ndimage import gaussian_filter1d
    HAVE_SCIPY = True
except Exception:                                     # pragma: no cover
    HAVE_SCIPY = False

# ----------------------------------------------------------------------------
# 常量与材料库
# ----------------------------------------------------------------------------
RE_CLASSICAL = 2.8179403262e-5       # Å
NA = 6.02214076e23
LAMBDA_CU_KA1 = 1.5405980            # Å

# 名称: (体密度 g/cm3, 摩尔质量 g/mol, 每化学式电子数)
MATERIALS = {
    "Si":      (2.329,   28.085, 14.0),
    "SiO2":    (2.196,   60.084, 30.0),
    "a-Si":    (2.280,   28.085, 14.0),
    "Si3N4":   (3.170,  140.280, 70.0),
    "SiC":     (3.210,   40.100, 20.0),
    "Al2O3":   (3.950,  101.960, 50.0),
    "TiO2":    (4.230,   79.870, 38.0),
    "HfO2":    (9.680,  210.490, 88.0),
    "ZrO2":    (5.680,  123.220, 56.0),
    "Ta2O5":   (8.200,  441.890, 186.0),
    "ITO":     (7.140,  278.400, 122.2),
    "ZnO":     (5.606,   81.380, 38.0),
    "AlN":     (3.255,   40.988, 20.0),
    "TiN":     (5.210,   61.874, 29.0),
    "W":       (19.250, 183.840, 74.0),
    "Ti":      (4.507,   47.867, 22.0),
    "Pt":      (21.450, 195.084, 78.0),
    "Au":      (19.320, 196.967, 79.0),
    "Ag":      (10.490, 107.868, 47.0),
    "Cu":      (8.960,   63.546, 29.0),
    "Al":      (2.700,   26.982, 13.0),
    "Ni":      (8.908,   58.693, 28.0),
    "Cr":      (7.190,   51.996, 24.0),
    "Mo":      (10.280,  95.950, 42.0),
    "Ru":      (12.370, 101.070, 44.0),
    "Ge":      (5.323,   72.630, 32.0),
    "GaAs":    (5.318,  144.645, 64.0),
    "InP":     (4.810,  145.792, 64.0),
    "C(石墨)":  (2.000,   12.011,  6.0),
    "C(金刚石)": (3.510,   12.011,  6.0),
    "PMMA":    (1.180,  100.120, 54.0),
    "自定义":   (1.000,    1.000,  1.0),
}


def sld_of(rho, mass, nelec):
    """质量密度 g/cm³ -> SLD (Å⁻²)"""
    n_atom = rho / mass * NA * 1e-24           # atoms / Å³
    return RE_CLASSICAL * n_atom * nelec


# Cu Kα 下的 β/δ = f2/f1（按化学式加权）。Si / SiO2 用 AMASS 输出反标定：
#   Si   δ=7.5686e-6 β=1.73e-7 -> 0.02286
#   SiO2 δ=7.3373e-6 β=0.957e-7 -> 0.01304
BETA_RATIO = {
    "Si": 0.0229, "a-Si": 0.0229, "SiO2": 0.0130, "Si3N4": 0.016, "SiC": 0.012,
    "Al2O3": 0.0095, "TiO2": 0.045, "HfO2": 0.160, "ZrO2": 0.130, "Ta2O5": 0.200,
    "ITO": 0.090, "ZnO": 0.060, "AlN": 0.008, "TiN": 0.030,
    "W": 0.270, "Ti": 0.068, "Pt": 0.290, "Au": 0.280, "Ag": 0.150,
    "Cu": 0.065, "Al": 0.0125, "Ni": 0.060, "Cr": 0.045, "Mo": 0.130, "Ru": 0.190,
    "Ge": 0.085, "GaAs": 0.060, "InP": 0.070,
    "C(石墨)": 0.0035, "C(金刚石)": 0.0035, "PMMA": 0.002, "自定义": 0.013,
}


def beta_of(sld, name=None):
    """β（与 δ 同单位）。β/δ 按材料给，缺省 0.011（典型氧化物）"""
    return BETA_RATIO.get(name, 0.011) * sld


def mass_density_from_sld(sld, mass, nelec):
    return sld * mass / (RE_CLASSICAL * NA * 1e-24 * nelec)


# ----------------------------------------------------------------------------
# 数据读取
# ----------------------------------------------------------------------------
def parse_xrdml(path):
    """返回 [(scan_index, scan_attrs, tt, counts, ctime)]"""
    raw = open(path, encoding="utf-8-sig", errors="ignore").read()
    out = []
    blocks = re.findall(r"<scan\b([^>]*)>(.*?)</scan>", raw, re.S)
    for idx, (attrs, body) in enumerate(blocks):
        pos = re.search(r'positions axis="2Theta"[^>]*>(.*?)</positions>', body, re.S)
        if not pos:
            continue
        inner = pos.group(1)
        st = re.search(r"<startPosition>(.*?)</startPosition>", inner)
        en = re.search(r"<endPosition>(.*?)</endPosition>", inner)
        cnt = re.search(r"<counts[^>]*>(.*?)</counts>", body, re.S)
        if not (st and en and cnt):
            continue
        t = re.search(r"<commonCountingTime[^>]*>(.*?)</commonCountingTime>", body)
        ctime = float(t.group(1)) if t else 1.0
        y = np.array(cnt.group(1).split(), dtype=float)
        x0, x1 = float(st.group(1)), float(en.group(1))
        if len(y) < 2:
            continue
        x = np.linspace(x0, x1, len(y))
        out.append((idx, attrs.strip(), x, y, ctime))
    if not out:
        raise ValueError("未在文件中找到 2Theta 扫描数据")
    return out


def load_any(path):
    """通用读取：xrdml / 两列或多列文本"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xrdml":
        scans = parse_xrdml(path)
        idx, attrs, x, y, ct = max(scans, key=lambda s: len(s[2]))
        meta = parse_instrument(path)
        return x, y, ct, f"xrdml scan#{idx}  ({len(x)} 点, {ct} s/点)", meta
    # 文本：自动跳过注释行，取第 1 列 2θ、第 2 列强度
    rows = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        s = line.strip().replace(",", " ").replace(";", " ").replace("\t", " ")
        if not s or s[0] in "#%!/*":
            continue
        parts = s.split()
        try:
            vals = [float(p) for p in parts[:3]]
        except ValueError:
            continue
        if len(vals) >= 2:
            rows.append(vals)
    if not rows:
        raise ValueError("无法解析该文本文件")
    arr = np.array(rows)
    order = np.argsort(arr[:, 0])
    arr = arr[order]
    # 去重
    keep = np.r_[True, np.diff(arr[:, 0]) > 0]
    arr = arr[keep]
    return arr[:, 0], arr[:, 1], 1.0, f"text  ({len(arr)} 点)", None


# ----------------------------------------------------------------------------
# Parratt 前向模型
# ----------------------------------------------------------------------------
def _kz(n, cos2, k0):
    v = np.sqrt(n ** 2 - cos2 + 0j)
    v = np.where(v.real < 0, -v, v)
    v = np.where(v.imag < 0, np.conj(v), v)
    return k0 * v


def parratt(tt_deg, layers, sigmas, sub_sld, sub_beta, lam=LAMBDA_CU_KA1):
    """layers: [(厚度Å, SLD, beta)] 自上而下；sigmas: 长度 n+1 的界面粗糙度 (Å)"""
    th = np.deg2rad(np.asarray(tt_deg, dtype=float) / 2.0)
    k0 = 2 * np.pi / lam
    cos2 = np.cos(th) ** 2
    fac = lam ** 2 / (2 * np.pi)
    shape = th.shape
    ns = [np.ones(shape, dtype=complex)]
    for (_t, s, b) in layers:
        ns.append(np.full(shape, 1.0 - s * fac - 1j * b * fac, dtype=complex))
    ns.append(np.full(shape, 1.0 - sub_sld * fac - 1j * sub_beta * fac, dtype=complex))
    kzs = [_kz(n, cos2, k0) for n in ns]
    N = len(layers)
    X = (kzs[N] - kzs[N + 1]) / (kzs[N] + kzs[N + 1]) * np.exp(-2 * kzs[N] * kzs[N + 1] * sigmas[-1] ** 2)
    for j in range(N - 1, -1, -1):
        rr = (kzs[j] - kzs[j + 1]) / (kzs[j] + kzs[j + 1]) * np.exp(-2 * kzs[j] * kzs[j + 1] * sigmas[j] ** 2)
        ph = np.exp(2j * kzs[j + 1] * layers[j][0])
        X = (rr + X * ph) / (1.0 + rr * X * ph)
    return np.abs(X) ** 2




# ----------------------------------------------------------------------------
# 仪器信息解析（xrdml 文件头）
# ----------------------------------------------------------------------------
def _block(raw, tag):
    m = re.search(r"<%s\b[^>]*>(.*?)</%s>" % (tag, tag), raw, re.S)
    return m.group(1) if m else None


def _tag(block, tag):
    if block is None:
        return None
    m = re.search(r"<%s[^>]*>(.*?)</%s>" % (tag, tag), block, re.S)
    return m.group(1).strip() if m else None


def _f(block, tag, default=None):
    v = _tag(block, tag)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _name_attr(raw, tag):
    m = re.search(r"<%s\b[^>]*\bname=\"([^\"]*)\"" % tag, raw)
    return m.group(1) if m else None


def parse_instrument(path):
    """从 .xrdml 头部读出设备/光路/扫描信息，缺项返回 None，不抛异常"""
    try:
        raw = open(path, encoding="utf-8-sig", errors="ignore").read()
    except Exception:
        return None
    if "<xrdMeasurements" not in raw:
        return None
    meta = {}

    def g(pattern, key, cast=str, group=1):
        m = re.search(pattern, raw, re.S)
        if m:
            try:
                meta[key] = cast(m.group(group).strip())
            except Exception:
                pass

    g(r'<xrdMeasurements[^>]*\bstatus="([^"]+)"', "status")
    g(r'<xrdMeasurement[^>]*\bstatus="([^"]+)"', "measurement_status")
    g(r'<scan[^>]*\bstatus="([^"]+)"', "scan_status")
    g(r'<scan[^>]*\bscanAxis="([^"]+)"', "scan_axis")

    # comment 里的几行
    for e in re.findall(r"<entry>(.*?)</entry>", raw, re.S):
        e = e.strip()
        for key, name in [("Diffractometer system", "diffractometer"),
                          ("Goniometer", "goniometer"),
                          ("Sample stage", "stage"),
                          ("Measurement program", "program"),
                          ("Batch program", "batch_program")]:
            if e.startswith(key + "="):
                val = e.split("=", 1)[1].split(",")[0].split(";")[0].strip()
                if name == "program":
                    val = os.path.basename(val)
                meta[name] = val
        if "Fine Calibration Offset" in e:
            mm = re.search(r"=\s*([-+\d.]+)", e)
            if mm:
                meta["calib_offset"] = float(mm.group(1))

    # 波长
    g(r"<kAlpha1[^>]*>([\d.]+)</kAlpha1>", "lambda", float)
    g(r"<kAlpha2[^>]*>([\d.]+)</kAlpha2>", "kalpha2", float)
    g(r"<ratioKAlpha2KAlpha1[^>]*>([\d.]+)<", "kalpha2_ratio", float)
    g(r"<usedWavelength[^>]*intended=\"([^\"]+)\"", "intended")

    tube = _block(raw, "xRayTube")
    meta["tube"] = _name_attr(raw, "xRayTube")
    meta["kv"] = _f(tube, "tension")
    meta["mA"] = _f(tube, "current")
    meta["anode"] = _tag(tube, "anodeMaterial")
    meta["takeoff"] = _f(tube, "takeOffAngle")

    mirr = _block(raw, "xRayMirror")
    meta["mirror"] = _name_attr(raw, "xRayMirror")
    if mirr:
        meta["mirror_acceptance"] = _f(mirr, "acceptanceAngle")
        meta["mirror_crystal"] = _tag(mirr, "crystal")

    mono = _block(raw, "monochromator")
    meta["monochromator"] = _name_attr(raw, "monochromator")
    if mono:
        meta["mono_crystal"] = _tag(mono, "crystal")
        meta["mono_reflections"] = _f(mono, "numberOfReflections")

    ds = _block(raw, "divergenceSlit")
    meta["div_slit"] = _name_attr(raw, "divergenceSlit")
    meta["div_height"] = _f(ds, "height")
    meta["div_distance"] = _f(ds, "distanceToSample")

    meta["ppc"] = _name_attr(raw, "parallelPlateCollimator")
    meta["ppc_opening"] = _f(_block(raw, "parallelPlateCollimator"), "opening")
    meta["rec_slit"] = _name_attr(raw, "receivingSlit")
    meta["rec_height"] = _f(_block(raw, "receivingSlit"), "height")
    meta["detector"] = _name_attr(raw, "detector")
    det = _block(raw, "detector")
    if det:
        phd = _block(det, "phd")
        meta["phd_lo"] = _f(phd, "lowerLevel")
        meta["phd_hi"] = _f(phd, "upperLevel")
        meta["det_mode"] = _tag(det, "mode")

    meta["radius"] = _f(_block(raw, "incidentBeamPath"), "radius")
    so = _block(raw, "sampleOffset")
    if so:
        mm = re.search(r'axis="Omega"[^>]*>([-\d.]+)<', so)
        if mm:
            meta["omega_offset"] = float(mm.group(1))
    for ax in ["Phi", "Chi", "Z"]:
        mm = re.search(r'<positions axis="%s"[^>]*>\s*<commonPosition>([-\d.]+)' % ax, raw)
        if mm:
            meta["pos_" + ax.lower()] = float(mm.group(1))

    meta["ctime"] = _f(_block(raw, "dataPoints"), "commonCountingTime")
    sp = _block(raw, "positions")
    meta["start"] = _f(sp, "startPosition") if sp else None
    if sp is None:
        mm = re.search(r'positions axis="2Theta"[^>]*>(.*?)</positions>', raw, re.S)
        if mm:
            meta["start"] = _f(mm.group(1), "startPosition")
            meta["end"] = _f(mm.group(1), "endPosition")
    else:
        meta["end"] = _f(sp, "endPosition")
    mm = re.search(r"<counts[^>]*>(.*?)</counts>", raw, re.S)
    if mm:
        meta["npoints"] = len(mm.group(1).split())
    return meta


def verdict(res, fit=None):
    """把拟合结果的可信度判断成几条人话"""
    out = []
    chi2 = res.get("chi2", 0)
    if chi2 > 6:
        out.append(f"χ²={chi2:.1f} 偏大：模型或区间有问题，参数仅供参考")
    elif chi2 > 3:
        out.append(f"χ²={chi2:.1f} 一般：低角几何或本底未完全描述")
    names, free, ab = res["names"], res["free"], res["at_bound"]
    hit = [n for n, f, a in zip(names, free, ab) if f and a]
    for n in hit:
        if n == "sig_sub":
            out.append("界面 σ 顶到下界：该界面的粗糙度在数据里没有可分辨的信息（或被其他项吃掉），"
                       "不要引用这个 σ")
        elif n.startswith("t"):
            out.append(f"{n} 顶到边界：厚度扫描区间不够，改初值/放宽再拟")
        elif n.startswith("rho"):
            out.append(f"{n} 顶到边界：密度被约束卡住，检查材质与边界")
        else:
            out.append(f"{n} 顶到边界")
    # 参数之间的强相关：这是"单个数字不可引用"的最硬证据
    corr, fidx = res.get("corr"), res.get("free_idx")
    if corr is not None and fidx is not None:
        ns = [names[k] for k in fidx]
        told = False
        for a in range(len(ns)):
            if told:
                break
            for b in range(a + 1, len(ns)):
                if abs(corr[a, b]) < 0.92:
                    continue
                pa, pb = ns[a], ns[b]
                if pa.startswith("t") and pb.startswith("rho"):
                    out.append(f"厚度与密度强相关（r={corr[a, b]:+.2f}）：两者不能单独引用。"
                               "把拟合区间拉到高角（≥3°）让条纹相位定住厚度，或固定密度只拟厚度")
                    told = True
                    break
                if {(pa, pb)} <= {("sig1", "rho1"), ("sig1", "sig_sub")}:
                    out.append(f"{pa} 与 {pb} 强相关（r={corr[a, b]:+.2f}）：粗糙度与密度在互相代偿")
                    told = True
                    break
    if "bg" in [n for n, f in zip(names, free) if f] and res.get("at_bound"):
        for n, f, a in zip(names, free, res["at_bound"]):
            if n == "bg" and f and a:
                out.append("本底顶到边界：高角多出来的强度不是常数本底，"
                           "勾上「漫散射」让它按 q⁻ⁿ 衰减")
    # 足印几何自检：反推的照射长度不能超过片子本身
    if fit is not None and getattr(fit, "slit_mm", None):
        try:
            tf = fit.inst.get("tf") or 0
            if tf > 1e-3:
                Lmm = fit.slit_mm / np.sin(np.deg2rad(tf / 2.0))
                if Lmm > 320:
                    out.append(f"足印项给出的照射长度 {Lmm:.0f} mm 超出片子尺寸："
                               "低角平台不是几何足印造成的，检查狭缝/样品尺寸，或把足印指数固定为 1")
        except Exception:
            pass
    if fit is not None:
        try:
            if fit.tt.max() > fit.window[1] + 1.2 and chi2 > 1.8:
                out.append(f"拟合止于 {fit.window[1]:.1f}°，但数据到 {fit.tt.max():.1f}°："
                           "把上限放到 5° 附近可让漫散射项接管高角拖尾，厚度也更稳")
        except Exception:
            pass
    return out


def meta_summary(meta):
    """把仪器信息排成可读的多行文本"""
    if not meta:
        return "（该文件不含仪器信息；文本格式只有 2θ 与强度两列）"
    L = []
    L.append(f"状态        : {meta.get('status','?')}"
             + (f"（measurement={meta.get('measurement_status')}, scan={meta.get('scan_status')}）"
                if meta.get("measurement_status") else ""))
    if meta.get("diffractometer") or meta.get("goniometer"):
        L.append(f"衍射仪      : {meta.get('diffractometer','?')} / {meta.get('goniometer','?')}")
    if meta.get("stage"):
        L.append(f"样品台      : {meta['stage']}")
    if meta.get("program"):
        L.append(f"测量程序    : {meta['program']}")
    lam = meta.get("lambda")
    if lam:
        extra = ""
        if meta.get("kalpha2") and (meta.get("kalpha2_ratio") or 0) > 0.01:
            extra = f"，Kα2 比例 {meta['kalpha2_ratio']:.2f}（未抑制）"
        L.append(f"波长        : {lam:.7f} Å（{meta.get('intended','Kα1')}{extra}）")
    if meta.get("anode") or meta.get("kv"):
        L.append(f"光管        : {meta.get('tube','')} {meta.get('anode','')} "
                 f"{meta.get('kv','')} kV / {meta.get('mA','')} mA，take-off {meta.get('takeoff','')}°")
    if meta.get("mirror") or meta.get("monochromator"):
        L.append(f"入射光路    : {meta.get('mirror') or ''} "
                 f"{('+ ' + meta['monochromator']) if meta.get('monochromator') else ''}")
    if meta.get("div_slit"):
        L.append(f"发散狭缝    : {meta['div_slit']}（高度 {meta.get('div_height','?')} mm，"
                 f"距样品 {meta.get('div_distance','?')} mm）")
    if meta.get("ppc") or meta.get("rec_slit"):
        parts = [x for x in [meta.get("ppc"), meta.get("rec_slit")] if x]
        L.append("接收光路    : " + " + ".join(parts))
    if meta.get("detector"):
        phd = ""
        if meta.get("phd_lo") is not None:
            phd = f"，PHD {meta['phd_lo']:.0f}–{meta['phd_hi']:.0f}%"
        L.append(f"探测器      : {meta['detector']}{phd}")
    if meta.get("calib_offset") is not None:
        L.append(f"2θ 校准偏移 : {meta['calib_offset']:+.4f}°（仪器已记录的零点修正）")
    if meta.get("ctime"):
        rng = ""
        if meta.get("start") is not None:
            rng = f"，2θ {meta['start']:.4f}–{meta['end']:.4f}°"
        L.append(f"扫描        : {meta.get('scan_axis','')}{rng}，{meta.get('npoints','?')} 点，"
                 f"{meta['ctime']:.3f} s/点")
    return "\n".join(L)


# ----------------------------------------------------------------------------
# 拟合核心
# ----------------------------------------------------------------------------
class XRRFit:
    """一个样品的一次拟合任务。layers 自上而下，最后一层贴衬底。"""

    def __init__(self, tt, counts, ctime=1.0, lam=LAMBDA_CU_KA1):
        self.tt = np.asarray(tt, float)
        self.counts = np.asarray(counts, float)
        self.ctime = float(ctime) if ctime else 1.0
        self.lam = float(lam)
        self.step = 0.001
        self.sub = {"name": "Si", "rho": 2.329, "mass": 28.085, "nelec": 14.0, "sigma": 0.3}
        self.layers = []          # [{"name","rho","mass","nelec","t","sigma","free_t","free_rho","free_sigma"}]
        self.inst = dict(S=None, tf=0.45, bg=2.0, smear=0.01, offset=0.0, fpow=1.0,
                         tailA=0.0, tailn=3.0)
        self.free_inst = dict(S=True, tf=True, bg=True, smear=True, offset=False, fpow=True,
                              tailA=False)
        self.free_sub_sigma = True
        self.auto_tail = True   # 高角拟不上时自动启用漫散射项
        self.slit_mm = None     # 发散狭缝高度，供几何自检
        self.sys_err = 0.02       # 系统误差下限
        self.window = (0.30, 2.60)
        self._xg = None
        self._xg_bounds = None
        self.result = None
        self.diag = {}

    # -- 结构管理 ---------------------------------------------------------
    def set_layer(self, i, name="SiO2", t=100.0, rho=None, sigma=0.5,
                  free_t=True, free_rho=True, free_sigma=True):
        r, m, z = MATERIALS.get(name, MATERIALS["自定义"])
        d = dict(name=name, rho=r if rho is None else rho, mass=m, nelec=z, t=t,
                 sigma=sigma, free_t=free_t, free_rho=free_rho, free_sigma=free_sigma,
                 # grad=True 时该层按密度线性渐变建模：表面 rho，底部 rho*gfac
                 grad=False, gfac=0.90, free_grad=True, gdep=3.0, free_gdep=True)
        if i >= len(self.layers):
            self.layers.append(d)
        else:
            self.layers[i] = d
        self._xg = None

    def clear_layers(self):
        self.layers = []
        self._xg = None

    def set_substrate(self, name="Si", rho=None, sigma=0.3):
        r, m, z = MATERIALS.get(name, MATERIALS["自定义"])
        self.sub = dict(name=name, rho=r if rho is None else rho, mass=m, nelec=z, sigma=sigma)
        self._xg = None

    # -- 前向模型 ---------------------------------------------------------
    def _grid(self):
        # 只在拟合区间附近算 Parratt，高角 6° 全网格没必要
        lo = max(self.tt.min() - 0.10, self.window[0] - 0.15)
        hi = min(self.tt.max() + 0.10, self.window[1] + 0.20)
        n = max(600, int((hi - lo) / self.step))
        return lo + self.step * np.arange(n + 1)

    def _accept(self, x, tf, p=1.0, w=0.03):
        s = np.clip(np.sin(np.deg2rad(x / 2)) / np.sin(np.deg2rad(max(tf, 1e-3) / 2)), 0, 1) ** p
        if w < 1e-4:
            return s
        sp = w / self.step
        pad = int(5 * sp) + 2
        p = np.r_[np.full(pad, s[0]), s, np.full(pad, s[-1])]
        return gaussian_filter1d(p, sp, mode="nearest")[pad:-pad]

    def _smear(self, R, sdeg):
        if sdeg is None or sdeg < 1e-4:
            return R
        sp = sdeg / self.step
        pad = int(5 * sp) + 2
        p = np.r_[np.full(pad, R[0]), R, np.full(pad, R[-1])]
        return gaussian_filter1d(p, sp, mode="nearest")[pad:-pad]

    def model(self, x, tvals=None, rhovals=None, sigvals=None, inst=None):
        """返回 x 处的强度；参数可覆盖（供拟合内部调用）"""
        xg = self._grid()
        tv = [L["t"] if tvals is None else tvals[i] for i, L in enumerate(self.layers)]
        rv = [L["rho"] if rhovals is None else rhovals[i] for i, L in enumerate(self.layers)]
        sv = ([L["sigma"] for L in self.layers] + [self.sub["sigma"]] if sigvals is None else list(sigvals))
        layers, sigs = self._expand(tv, rv, sv)
        sigs = [max(s, 0.02) * 10.0 for s in sigs] + [max(sv[-1], 0.02) * 10.0]
        sub_sld = sld_of(self.sub["rho"], self.sub["mass"], self.sub["nelec"])
        R = parratt(xg + (self.inst["offset"] if inst is None else inst["offset"]),
                    layers, sigs,
                    sub_sld, beta_of(sub_sld, self.sub.get("name")), self.lam)
        I = inst or self.inst
        R = self._smear(R, I["smear"])
        S = I["S"] if I["S"] else float(np.max(self.counts))
        out = S * self._accept(xg, I["tf"], I["fpow"]) * R + I["bg"]
        A = I.get("tailA") or 0.0
        if A > 0:
            out = out + A * np.power(np.maximum(xg, 0.1), -float(I.get("tailn") or 3.0))
        return np.interp(x, xg, out)

    # -- 参数打包 ---------------------------------------------------------
    def _pack(self):
        p, lo, hi, names, free = [], [], [], [], []
        for i, L in enumerate(self.layers):
            p.append(L["t"]); names.append(f"t{i+1}")
            lo.append(0.2); hi.append(2000.0); free.append(L["free_t"])
            p.append(L["rho"]); names.append(f"rho{i+1}")
            # 薄膜可能疏松（低至体相一半），但几乎不会显著超过体相 —— 边界取不对称
            lo.append(0.50 * L["rho"]); hi.append(1.25 * L["rho"]); free.append(L["free_rho"])
            if L.get("grad"):
                p.append(L.get("gfac", 0.90)); names.append(f"g{i+1}")
                lo.append(0.40); hi.append(1.05)
                free.append(bool(L.get("free_grad", True)) and L["free_rho"])
                p.append(min(L.get("gdep", 3.0), 0.85 * L["t"])); names.append(f"d{i+1}")
                lo.append(0.15); hi.append(max(0.3, 0.85 * L["t"]))
                free.append(bool(L.get("free_gdep", True)) and L["free_rho"])
        for i, L in enumerate(self.layers):
            p.append(L["sigma"]); names.append(f"sig{i+1}")
            lo.append(0.02); hi.append(max(1.0, min(5.0, 0.5 * L["t"]))); free.append(L["free_sigma"])
        p.append(self.sub["sigma"]); names.append("sig_sub")
        lo.append(0.02)
        hi.append(max(1.0, min(5.0, 0.5 * sum(L["t"] for L in self.layers))))
        free.append(self.free_sub_sigma)
        Smax = float(np.max(self.counts))
        p.append(self.inst["S"] or Smax); names.append("S")
        lo.append(0.2 * Smax); hi.append(3.0 * Smax); free.append(self.free_inst["S"])
        p.append(self.inst["tf"]); names.append("tf")
        lo.append(0.20); hi.append(1.60); free.append(self.free_inst["tf"])
        p.append(self.inst["bg"]); names.append("bg")
        # 本底必须落在实测高角本底附近：谱的末端镜面反射已衰减到 ~0，那里剩下的就是本底。
        # 不框住的话，优化器会用"低本底 + 偏高的尾部"另一个局部解，χ² 差 3 倍且密度偏离。
        try:
            tail = self.counts[self.tt >= self.tt.max() - 0.12 * (self.tt.max() - self.tt.min())]
            med = float(np.median(tail))
        except Exception:
            med = 0.02 * Smax
        med = max(med, 0.5)
        # 本底下界取 0（真实本底可能就是 0），上界给到 6 倍尾部中位数：
        # 高角真正多出来的强度应该由 tailA 描述，不能靠压 bg 硬凑
        lo.append(0.0)
        hi.append(max(3.0, 3.0 * med))
        free.append(self.free_inst["bg"])
        p.append(self.inst["smear"]); names.append("smear")
        lo.append(0.0); hi.append(0.10); free.append(self.free_inst["smear"])
        p.append(self.inst["offset"]); names.append("offset")
        lo.append(-0.15); hi.append(0.15); free.append(self.free_inst["offset"])
        p.append(self.inst["fpow"]); names.append("fpow")
        lo.append(0.3); hi.append(3.0); free.append(self.free_inst["fpow"])
        p.append(self.inst.get("tailA", 0.0)); names.append("tailA")
        lo.append(0.0); hi.append(0.08 * Smax); free.append(self.free_inst.get("tailA", False))
        p.append(self.inst.get("tailn", 3.0)); names.append("tailn")
        lo.append(0.5); hi.append(6.0); free.append(self.free_inst.get("tailA", False))
        return (np.array(p, float), np.array(lo), np.array(hi),
                names, np.array(free, bool))

    def _apply(self, p):
        i = 0
        tv, rv, gv, dv = [], [], [], []
        for L in self.layers:
            tv.append(p[i]); rv.append(p[i + 1]); i += 2
            if L.get("grad"):
                gv.append(p[i]); dv.append(p[i + 1]); i += 2
            else:
                gv.append(None); dv.append(None)
        sv = list(p[i:i + len(self.layers)]); i += len(self.layers)
        self.sub["sigma"] = p[i]; i += 1
        self.inst["S"] = p[i]; i += 1
        self.inst["tf"] = p[i]; i += 1
        self.inst["bg"] = p[i]; i += 1
        self.inst["smear"] = p[i]; i += 1
        self.inst["offset"] = p[i]; i += 1
        self.inst["fpow"] = p[i]; i += 1
        self.inst["tailA"] = p[i]; i += 1
        self.inst["tailn"] = p[i]
        for k, L in enumerate(self.layers):
            L["t"], L["rho"] = tv[k], rv[k]
            L["sigma"] = sv[k]
            if gv[k] is not None:
                L["gfac"], L["gdep"] = gv[k], dv[k]
        return tv, rv, sv + [self.sub["sigma"]]

    # -- 拟合 -------------------------------------------------------------
    def estimate_thickness(self):
        """用滑动平均去掉包络后对残余条纹做 FFT，给厚度初值（nm）"""
        try:
            m = (self.tt >= self.window[0]) & (self.tt <= self.window[1]) & (self.counts > 1)
            x, y = self.tt[m], np.log10(self.counts[m])
            if len(x) < 60:
                return None
            step = float(np.median(np.diff(x)))
            w = max(3, int(round(0.5 / step)))          # 0.5° 窗口去包络
            ker = np.ones(w) / w
            base = np.convolve(np.r_[np.full(w, y[0]), y, np.full(w, y[-1])], ker, "same")[w:-w]
            r = y - base
            n = len(r)
            win = np.hanning(n)
            F = np.abs(np.fft.rfft(r * win))
            fr = np.fft.rfftfreq(n, step)               # cycles / deg
            ok = (fr > 0.4) & (fr < 200)
            if not ok.any():
                return None
            f = fr[ok][np.argmax(F[ok])]
            # 条纹周期 Δ(2θ)=1/f 度 -> t = λ / Δ2θ(rad)
            return float(self.lam * f * 180.0 / np.pi / 10.0)
        except Exception:
            return None

    def _lsq(self, p0, free_mask, v0=None, nfev=2500):
        idx = np.where(free_mask)[0]
        if len(idx) == 0:
            return None
        x0 = (p0[idx] if v0 is None else v0)
        lo, hi = self._LO[idx], self._HI[idx]
        x0 = np.clip(x0, lo * 1.0001 + 1e-12, hi * 0.9999)
        return least_squares(lambda v: self._resid_full(self._with(p0, idx, v)),
                             x0, bounds=(lo, hi),
                             x_scale=np.abs(x0) * 0.2 + 1e-3, max_nfev=nfev)

    def fit(self, verbose=False, nstart=6, progress=None):
        """厚度剖面扫描（固定 t 拟合其余）→ 取最优几个 → 全参数精修。
        厚度方向的极小值又窄又密，直接多起点很容易掉进次优盆。"""
        if not HAVE_SCIPY:
            raise RuntimeError("需要 scipy 才能拟合")
        self._prepare()
        p0, self._LO, self._HI, names, free = self._pack()
        idx = np.where(free)[0]

        ti = [k for k, nm in enumerate(names) if nm.startswith("t") and nm != "tf"]
        ti = [k for k in ti if k in set(idx.tolist())]

        pool = []
        if ti:
            k_t = ti[0]
            est = self.estimate_thickness() or p0[k_t]
            est = min(max(est, 1.5), 2000.0)
            grid = np.unique(np.r_[np.geomspace(max(1.5, est * 0.55), min(2000, est * 1.75), 10),
                                   est * 0.88, est * 1.00, est * 1.12])
            free_wo_t = free.copy(); free_wo_t[k_t] = False
            for n, tv in enumerate(grid):
                if progress:
                    progress(f"厚度扫描 {n+1}/{len(grid)}：t = {tv:.1f} nm")
                p_t = p0.copy(); p_t[k_t] = tv
                try:
                    r = self._lsq(p_t, free_wo_t, nfev=1200)
                except Exception:
                    continue
                if r is not None:
                    pool.append((r.cost, tv, p_t, r))
            pool.sort(key=lambda z: z[0])
            if not pool: raise RuntimeError("厚度扫描失败，请检查初值")
            if progress:
                progress("粗扫最优 t = %.1f nm，全参数精修…" % pool[0][1])
        else:
            pool = [(0.0, None, p0, self._lsq(p0, free))]

        # 密度也要多起点：从体相密度出发常掉进局部极小
        ri = [k for k, nm in enumerate(names) if nm.startswith("rho")]
        ri = [k for k in ri if k in set(idx.tolist())]
        best = None
        tries = 0
        for cost, tv, p_t, r0 in pool:
            if tries >= max(2, nstart // 2):
                break
            tries += 1
            v0 = r0.x if r0 is not None and tv is not None else None
            v_base = None
            if tv is not None:
                p_init = p_t.copy()
                idx2 = np.where(free_wo_t)[0]
                if r0 is not None and len(idx2) == len(r0.x):
                    p_init[idx2] = r0.x
                v_base = np.array([p_init[k] for k in idx])
            for f_rho in ([1.0, 0.80, 1.20] if ri else [1.0]):
                try:
                    if v_base is not None:
                        v = v_base.copy()
                        if ri:
                            for kr in ri:
                                j = list(idx).index(kr)
                                v[j] = v[j] * f_rho
                        r = self._lsq(p0, free, v0=v, nfev=4000)
                    else:
                        r = self._lsq(p0, free, nfev=4000)
                except Exception:
                    continue
                if r is not None and (best is None or r.cost < best.cost):
                    best = r
        # 额外重置起点：S / 本底 / 密度 三者强耦合，单一初值容易卡在次优盆
        try:
            tail = self.counts[self.tt >= self.tt.max() - 0.12 * (self.tt.max() - self.tt.min())]
            bg_med = max(float(np.median(tail)), 0.5)
        except Exception:
            bg_med = max(0.02 * Smax, 0.5)
        k_of = {n: i for i, n in enumerate(names)}
        Smax = float(np.max(self.counts))
        t_best = pool[0][1] if pool and pool[0][1] else p0[k_of.get("t1", 0)]
        do_reset = best is None or (2 * best.cost / max(1, len(self._X) - len(idx))) > 1.4
        for fs in ((1.0, 1.8) if do_reset else ()):
            for fb in (1.0, 1.3):
                for frho in (0.72, 1.0):
                    v = p0[idx].copy()
                    for k in idx:
                        nm = names[k]
                        j = list(idx).index(k)
                        if nm.startswith("rho") and k in ri:
                            v[j] = np.clip(p0[k] * frho, self._LO[k], self._HI[k])
                        elif nm == "t1":
                            v[j] = t_best
                        elif nm == "S":
                            v[j] = np.clip(fs * Smax, self._LO[k], self._HI[k])
                        elif nm == "bg":
                            v[j] = np.clip(bg_med * fb, self._LO[k], self._HI[k])
                        elif nm == "tf":
                            v[j] = 0.9
                        elif nm == "fpow":
                            v[j] = 0.5
                        elif nm == "smear":
                            v[j] = 0.01
                        elif nm.startswith("sig"):
                            v[j] = 0.5
                    try:
                        r = self._lsq(p0, free, v0=v, nfev=2500)
                    except Exception:
                        continue
                    if r is not None and (best is None or r.cost < best.cost):
                        best = r
        if best is None:
            raise RuntimeError("拟合失败：无法收敛")
        res = self._finalize(p0, free, names, idx, best)
        res["scan"] = [(c, t) for c, t, _, _ in pool[:5]]
        # 高角明显欠拟合 → 自动启用幂律漫散射本底。
        # 关键：加上 tailA 后，厚度-密度的极小位置会整体平移（本例 180 → 131 nm），
        # 必须"带着 tailA 重新扫厚度"，否则会卡在无 tailA 时的那个盆里。
        if self.auto_tail and not self.free_inst.get("tailA") and res["chi2"] > 1.8:
            smax = float(np.max(self.counts))
            k_t = names.index("t1") if "t1" in names else None
            est = self.estimate_thickness()
            if not (est and 1 < est < 2000):
                est = res["values"][k_t] if k_t is not None else None
            best2 = None
            self.free_inst["tailA"] = True
            for ft in (0.85, 1.0, 1.15):
                for frac in (0.003, 0.02):
                    try:
                        p_try = res["values"].copy()
                        if k_t is not None and free[k_t] and est:
                            p_try[k_t] = float(np.clip(est * ft, 2.0, 1500.0))
                        p_try[names.index("tailA")] = max(2.0, frac * smax)
                        p_try[names.index("tailn")] = 4.0
                        p0b, lo2, hi2, names2, free2 = self._pack()
                        self._LO, self._HI = lo2, hi2
                        idx2 = np.where(free2)[0]
                        r2 = self._lsq(p_try, free2, v0=p_try[idx2], nfev=3000)
                        if r2 is None:
                            continue
                        res2 = self._finalize(p0b, free2, names2, idx2, r2)
                        if best2 is None or res2["chi2"] < best2["chi2"]:
                            best2 = res2
                    except Exception:
                        continue
            if best2 is not None and best2["chi2"] < res["chi2"] - 0.05:
                best2["auto_tail"] = True
                res = best2
                self._apply(res["values"])
            else:
                self.free_inst["tailA"] = False
                if best2 is not None:
                    self._apply(res["values"])
                    self._xg = None
        if verbose:
            self.echo(res)
        return res

    def echo(self, res):
        for nm, v, e, f, ab in zip(res["names"], res["values"], res["errors"],
                                   res["free"], res["at_bound"]):
            tag = "" if f else "  (固定)"
            if f and ab:
                tag += "  ⚠ 顶到边界"
            print(f"  {nm:10s} = {v:12.5g} ± {e:<10.3g}{tag}")
        print(f"  chi2_red = {res['chi2']:.3f}")

    def _resid_full(self, p):
        tv, rv, sv, gv, dv = self._unpack_partial(p)
        mod = np.interp(self._X, self._xg, self._model_parts(tv, rv, sv, gv, dv))
        return (np.log10(np.maximum(mod, 1e-9)) - np.log10(self._Yref)) / self._sl

    def _prepare(self):
        m = (self.tt >= self.window[0]) & (self.tt <= self.window[1]) & (self.counts > 0)
        self._X, self._Yref = self.tt[m], self.counts[m]
        self._sl = np.sqrt(1.0 / np.maximum(self._Yref, 1.0) + self.sys_err ** 2) / np.log(10)
        self._xg = self._grid()

    def global_fit(self, maxiter=40, popsize=10, verbose=False, progress=None):
        """差分进化（全局）+ 信赖域精修；等价于 AMASS 那类"遗传/退火 + LM"策略"""
        from scipy.optimize import differential_evolution
        if not HAVE_SCIPY:
            raise RuntimeError("需要 scipy")
        self._prepare()
        p0, lo, hi, names, free = self._pack()
        self._LO, self._HI = lo, hi
        idx = np.where(free)[0]
        lo_i, hi_i = lo[idx].copy(), hi[idx].copy()

        # 用条纹 FFT 收紧厚度搜索域（厚度盆很窄，全区间盲搜会漏掉全局最优）
        est = self.estimate_thickness()
        if est and 1.0 < est < 2000:
            for k, nm in enumerate(names):
                if nm.startswith("t") and nm != "tf" and free[k]:
                    j = list(idx).index(k)
                    lo_i[j] = max(lo[k], est * 0.62)
                    hi_i[j] = min(hi[k], est * 1.55)

        def obj(v):
            r = self._resid_full(self._with(p0, idx, v))
            return float(np.sum(r * r))

        if progress:
            progress("全局搜索（差分进化）…")
        de = differential_evolution(obj, bounds=list(zip(lo_i, hi_i)),
                                    maxiter=maxiter, popsize=popsize, tol=0.02,
                                    mutation=(0.4, 1.0), recombination=0.7,
                                    polish=False, seed=7, init="latinhypercube", disp=False)
        if progress:
            progress(f"全局最优 χ²={de.fun:.2f}，局部精修…")
        r = least_squares(lambda v: self._resid_full(self._with(p0, idx, v)),
                          np.clip(de.x, lo_i * 1.0001 + 1e-9, hi_i * 0.9999),
                          bounds=(lo_i, hi_i),
                          x_scale=np.abs(de.x) * 0.2 + 1e-3, max_nfev=4000)

        # 与常规多起点结果比较，取更优者
        p_save = list(p0)
        local = None
        try:
            local = self.fit(nstart=4)
        except Exception:
            local = None
        if local is not None and local["chi2"] <= (2 * r.cost / max(1, len(self._X) - len(idx))):
            if verbose:
                self.echo(local)
            return local

        res = self._finalize(p0, free, names, idx, r)
        if verbose:
            self.echo(res)
        return res

    def _with(self, p0, idx, v):
        p = p0.copy()
        p[idx] = v
        return p

    def _finalize(self, p0, free, names, idx, best):
        pbest = self._with(p0, idx, best.x)
        self._apply(pbest)
        self._xg = self._grid()
        ndata, nfree = len(self._X), len(idx)
        chi2 = 2 * best.cost / max(1, ndata - nfree)
        cov = None
        try:
            cov = np.linalg.pinv(best.jac.T @ best.jac) * max(1.0, chi2)
        except Exception:
            pass
        err = np.zeros(len(p0))
        corr = None
        if cov is not None:
            sd = np.sqrt(np.abs(np.diag(cov)))
            err[idx] = sd
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = cov / np.outer(np.maximum(sd, 1e-30), np.maximum(sd, 1e-30))
        if getattr(self, "_LO", None) is not None:
            lo_, hi_ = self._LO, self._HI
        else:
            _, lo_, hi_, _, _ = self._pack()
        at_bound = [(abs(pbest[k] - lo_[k]) <= 1e-3 * max(abs(lo_[k]), 1e-12)) or
                    (abs(pbest[k] - hi_[k]) <= 1e-3 * max(abs(hi_[k]), 1e-12))
                    for k in range(len(pbest))]
        self.result = dict(names=names, values=pbest, errors=err, free=free, chi2=chi2,
                           x=self._X, y=self._Yref, at_bound=at_bound,
                           lo=lo_, hi=hi_, corr=corr, free_idx=idx)
        self.diag = dict(chi2=chi2, ndata=ndata, nfree=nfree)
        return self.result

    # -- 供 resid 使用的分段模型（避免重复解析参数） ----------------------
    def _unpack_partial(self, p):
        i = 0
        tv, rv, gv, dv = [], [], [], []
        for L in self.layers:
            tv.append(p[i]); rv.append(p[i + 1]); i += 2
            if L.get("grad"):
                gv.append(p[i]); dv.append(p[i + 1]); i += 2
            else:
                gv.append(None); dv.append(None)
        sv = list(p[i:i + len(self.layers)]); i += len(self.layers)
        sv.append(p[i]); i += 1
        self._inst_tmp = dict(S=p[i], tf=p[i + 1], bg=p[i + 2], smear=p[i + 3],
                              offset=p[i + 4], fpow=p[i + 5],
                              tailA=p[i + 6], tailn=p[i + 7])
        return tv, rv, sv, gv, dv

    def _expand(self, tv, rv, sv, gv=None, nsl=4, dv=None):
        """把「界面渐变层」展开成子层：上部均匀，底部 gdep 厚度内密度降到 rho*gfac。
        返回 (layers, 各子层上界面 σ)"""
        layers, sigs = [], []
        for k, L in enumerate(self.layers):
            if not L.get("grad"):
                sld = sld_of(rv[k], L["mass"], L["nelec"])
                layers.append((tv[k] * 10.0, sld, beta_of(sld, L["name"])))
                sigs.append(max(sv[k], 0.02))
                continue
            gf = float((gv[k] if gv is not None and gv[k] is not None else L.get("gfac", 0.90)))
            gf = min(max(gf, 0.30), 1.10)
            d = float((dv[k] if dv is not None and dv[k] is not None else L.get("gdep", 3.0)))
            t = float(tv[k])
            d = min(max(d, 0.10), max(0.10, 0.85 * t))
            t_uni = max(t - d, 0.0)
            if t_uni > 0.05:
                sld = sld_of(rv[k], L["mass"], L["nelec"])
                layers.append((t_uni * 10.0, sld, beta_of(sld, L["name"])))
                sigs.append(max(sv[k], 0.02))
            for j in range(nsl):
                fr = 1.0 - (1.0 - gf) * (j + 0.5) / nsl
                sld = sld_of(rv[k] * fr, L["mass"], L["nelec"])
                layers.append((d * 10.0 / nsl, sld, beta_of(sld, L["name"])))
                sigs.append(max(sv[k], 0.02) if (j == 0 and t_uni <= 0.05) else 0.02)
        return layers, sigs

    def _model_parts(self, tv, rv, sv, gv=None, dv=None):
        layers, sigs = self._expand(tv, rv, sv, gv, dv=dv)
        sigs = [max(s, 0.02) * 10.0 for s in sigs] + [max(sv[-1], 0.02) * 10.0]
        sub_sld = sld_of(self.sub["rho"], self.sub["mass"], self.sub["nelec"])
        I = self._inst_tmp
        R = parratt(self._xg + I["offset"], layers, sigs, sub_sld,
                    beta_of(sub_sld, self.sub.get("name")), self.lam)
        R = self._smear(R, I["smear"])
        out = I["S"] * self._accept(self._xg, I["tf"], I["fpow"]) * R + I["bg"]
        A = I.get("tailA") or 0.0
        if A > 0:
            out = out + A * np.power(np.maximum(self._xg, 0.1), -float(I.get("tailn") or 3.0))
        return out

    def profile(self):
        """返回 (深度 nm, SLD Å⁻²) 剖面：真空 → 各层 → 衬底，界面用 erf 展宽"""
        sub_sld = sld_of(self.sub["rho"], self.sub["mass"], self.sub["nelec"])
        if not self.layers:
            z = np.linspace(-0.5, 2.0, 200)
            return z, np.where(z < 0, 0.0, sub_sld)
        # 渐变层按 8 个子层铺开，剖面才能看出密度斜坡
        tv = [L["t"] for L in self.layers]
        rv = [L["rho"] for L in self.layers]
        sv = [L["sigma"] for L in self.layers]
        ex, sig = self._expand(tv, rv, sv, nsl=8)
        edges = [0.0]
        vals = [0.0]
        for th, sld, _ in ex:
            edges.append(edges[-1] + th / 10.0)
            vals.append(sld)
        vals.append(sub_sld)
        sig.append(max(self.sub["sigma"], 0.02))
        total = edges[-1] + 5 * sig[-1] + 1.0
        z = np.linspace(-1.0, total, 800)
        y = np.zeros_like(z)
        for k in range(1, len(vals)):
            s = sig[k - 1]
            y = y + (vals[k] - vals[k - 1]) * 0.5 * (1.0 + np.tanh((z - edges[k - 1]) / s))
        return z, y

