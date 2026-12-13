# -*- coding: utf-8 -*-
"""Fig. 8(f) 风格出图：粒子平流模式 + 切片模式（ParaView 5.11 / pvpython）。

用法：
    pvpython tools\\render_fig8f.py [输入.vti] [输出.png] [--slice | --particles]

    --particles（默认）  读速度场做 SSP-RK3 粒子平流，输出半透明粒子云，
                         同时写出同名 .vtp 供你在 ParaView 里继续调。
    --slice              原来的截面速度幅值图（论文图注的 cross-section）。

两种模式共用同一套配色、白背景与相机，产物都是 PNG + .pvsm 状态文件。

粒子平流做的事：
  1. 从 VTI 抽取 x 2D..9D、y/z ±2D 的三维子域（约 3.7M 点）；
  2. 在子域内均匀随机播种，每个粒子做 SSP-RK3 积分，速度三线性插值；
  3. 粒子进入球体或离开子域就终止；只保留球后（x > 3.2D）的存活粒子；
  4. 按终点 speed 着色，Point Gaussian 半透明渲染，叠一个白色实体球。
"""

import os
import sys

import numpy as np
from paraview.simple import *  # noqa: F403
import paraview.servermanager as servermanager
from vtkmodules.util.numpy_support import (numpy_to_vtk, numpy_to_vtkIdTypeArray,
                                           vtk_to_numpy)
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkIOXML import vtkXMLPolyDataWriter

# ── 参数 ────────────────────────────────────────────────────────────────────
DEFAULT_INPUT = r"d:\work\project\opencal\build\field_step_8000.vti"

args = [a for a in sys.argv[1:] if not a.startswith("--")]
flags = [a for a in sys.argv[1:] if a.startswith("--")]
MODE = "slice" if "--slice" in flags else "particles"

inp = args[0] if len(args) > 0 else DEFAULT_INPUT
suffix = "_fig8f_particles.png" if MODE == "particles" else "_fig8f.png"
out = args[1] if len(args) > 1 else os.path.splitext(inp)[0] + suffix
vtp_out = os.path.splitext(out)[0] + ".vtp"

# 球心与直径（与 sphere_re800k_home.yaml 一致：D=1.0、dx=1/32、球心 (4.0, 3.125, 3.125)）
CX, CY, CZ = 4.0, 3.125, 3.125
DX = 0.03125
D_BALL = 1.0

# 色标：来流值 0.050 压成纯白，扰动才上色
V_IN = 0.050
V_MAX = 0.081

# 粒子平流参数（LBM 时间步为单位：dt=12 ≈ 每步走 0.6 格）
# 做法是在球上游的入口薄层播种，积分到粒子走出子域，并每隔几步记录一次位置，
# 于是一条轨迹覆盖整条流线——这正是论文那种“粒子云/烟雾”的来源。
N_PARTICLES = 20000
N_STEPS = 600
DT_ADVECT = 6.0
RECORD_EVERY = 3

ResetSession()


def read_extent(path):
    """从 VTI 头部读 WholeExtent；不触发整份数据读取。"""
    import re

    with open(path, "rb") as fh:
        head = fh.read(4096).decode("utf-8", "ignore")
    m = re.search(r'WholeExtent="([^"]+)"', head)
    if not m:
        raise RuntimeError("cannot find WholeExtent in %s" % path)
    return tuple(int(v) for v in m.group(1).split())


def vortex_lut():
    """论文那套配色：低速回流深紫 → 来流纯白 → 加速区橙。"""
    return GetLookupTableForArray(
        "speed", 1,
        RGBPoints=[
            0.020, 0.23, 0.06, 0.44,
            0.032, 0.55, 0.16, 0.63,
            0.045, 0.85, 0.55, 0.80,
            0.050, 1.00, 1.00, 1.00,
            0.062, 0.95, 0.45, 0.35,
            0.081, 0.99, 0.68, 0.38,
        ],
        ColorSpace="RGB",
        NanColor=[0.0, 0.0, 0.0],
        UseLogScale=0,
    )


def setup_view():
    """白背景 + 正交相机（视线 -z、流向朝上），两种模式共用。"""
    view = GetActiveViewOrCreate("RenderView")
    # 画布比例与裁剪后子域一致（y 4 单位 : x 7 单位 ≈ 0.57），避免宽白边。
    view.ViewSize = [800, 1400]
    view.OrientationAxesVisibility = 0
    view.CameraParallelProjection = 1
    return view


def finish(view, out_png):
    """钉相机 → 出图 → 存状态。Render() 会触发 ResetCamera，所以参数要重设一次。"""
    cam = view.GetActiveCamera()
    cam.SetParallelProjection(1)
    cam.SetPosition(CX + 1.5 * D_BALL, CY, 20.0)
    cam.SetFocalPoint(CX + 1.5 * D_BALL, CY, CZ)
    cam.SetViewUp(1.0, 0.0, 0.0)
    cam.SetParallelScale(3.75)

    # 背景改白：ParaView 5.11 会优先取 color palette，两个开关都要给。
    view.Background = [1.0, 1.0, 1.0]
    view.Background2 = [1.0, 1.0, 1.0]
    try:
        view.UseColorPaletteForBackground = 0
    except Exception as exc:
        print("no UseColorPaletteForBackground:", exc)

    Render()
    SaveScreenshot(out_png, view, TransparentBackground=0)
    SaveState(os.path.splitext(out_png)[0] + ".pvsm")
    print("saved:", out_png)


def add_ball(view, dz=0.0):
    """白色实体球，补上切片/粒子云里被 cut link 遮掉的球面。

    粒子云模式把球沿视线方向往前挪半个直径，否则球会被前后两层粒子糊住。
    """
    ball = Sphere(Center=[CX, CY, CZ + dz], Radius=0.5 * D_BALL,
                  ThetaResolution=64, PhiResolution=64)
    bdisp = Show(ball, view)
    bdisp.DiffuseColor = [1.0, 1.0, 1.0]
    bdisp.Ambient = 0.55
    bdisp.Specular = 0.1
    return ball


# ── 读入 ────────────────────────────────────────────────────────────────────
reader = XMLImageDataReader(FileName=[inp])
ext = read_extent(inp)
print("extent:", ext)

# 子域索引：x ∈ [2D, 9D]，y/z ∈ ±2D
ix0 = max(int(round((CX - 2.0 * D_BALL) / DX)), ext[0])
ix1 = min(int(round((CX + 5.0 * D_BALL) / DX)), ext[1])
iy0 = max(int(round((CY - 2.0 * D_BALL) / DX)), ext[2])
iy1 = min(int(round((CY + 2.0 * D_BALL) / DX)), ext[3])
iz = int(round(CZ / DX))

if MODE == "slice":
    # ── 切片模式 ────────────────────────────────────────────────────────────
    sub = ExtractSubset(Input=reader)
    sub.VOI = [ix0, ix1, iy0, iy1, iz, iz]

    calc = Calculator(Input=sub)
    calc.ResultArrayName = "speed"
    calc.Function = "mag(Velocity)"

    view = setup_view()
    disp = Show(calc, view)
    disp.LookupTable = vortex_lut()
    disp.SetScalarBarVisibility(view, False)

    add_ball(view)
    finish(view, out)

else:
    # ── 粒子平流模式 ────────────────────────────────────────────────────────
    sub = ExtractSubset(Input=reader)
    sub.VOI = [ix0, ix1, iy0, iy1, iy0, iy1]
    sub.UpdatePipeline()
    img = servermanager.Fetch(sub)
    print("sub-grid:", img.GetDimensions())

    vel = vtk_to_numpy(img.GetPointData().GetArray("Velocity"))
    nx, ny, nz = img.GetDimensions()          # VTK 的维度顺序是 x,y,z
    vel = vel.reshape(nz, ny, nx, 3)          # numpy 索引 (z, y, x)
    # ExtractSubset 出来的 vtkImageData 把 origin 丢了（读回 0），必须用 VOI 的
    # 起点自己算子域原点，否则粒子会被平移 2D，直接撞到球上。
    origin = np.array([ix0, iy0, iy0], dtype=float) * DX
    spacing = np.array(img.GetSpacing())
    npts = np.array([nx, ny, nz])
    print("origin:", list(origin), "spacing:", list(spacing))
    print("velocity range: %.4g .. %.4g  nan=%d" %
          (float(np.nanmin(vel)), float(np.nanmax(vel)),
           int(np.isnan(vel).sum())))

    def sample_scalar(field, pos):
        """三线性插值；返回 (值, 是否在子域内)。"""
        g = (pos - origin) / spacing
        inside = np.all((g >= 0.0) & (g <= npts - 1), axis=1)
        gc = np.clip(g, 0.0, npts - 1.000001)
        i = np.minimum(np.floor(gc).astype(np.int64), npts - 2)
        f = gc - i
        ix_, iy_, iz_ = i[:, 0], i[:, 1], i[:, 2]
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        c000 = field[iz_, iy_, ix_]
        c100 = field[iz_, iy_, ix_ + 1]
        c010 = field[iz_, iy_ + 1, ix_]
        c110 = field[iz_, iy_ + 1, ix_ + 1]
        c001 = field[iz_ + 1, iy_, ix_]
        c101 = field[iz_ + 1, iy_, ix_ + 1]
        c011 = field[iz_ + 1, iy_ + 1, ix_]
        c111 = field[iz_ + 1, iy_ + 1, ix_ + 1]
        w000 = (1 - fx) * (1 - fy) * (1 - fz)
        w100 = fx * (1 - fy) * (1 - fz)
        w010 = (1 - fx) * fy * (1 - fz)
        w110 = fx * fy * (1 - fz)
        w001 = (1 - fx) * (1 - fy) * fz
        w101 = fx * (1 - fy) * fz
        w011 = (1 - fx) * fy * fz
        w111 = fx * fy * fz
        val = (c000 * w000 + c100 * w100 + c010 * w010 + c110 * w110 +
               c001 * w001 + c101 * w101 + c011 * w011 + c111 * w111)
        return val, inside

    def velocity_at(pos):
        ok = np.ones(pos.shape[0], dtype=bool)
        comps = []
        for d in range(3):
            val, good = sample_scalar(vel[..., d], pos)
            comps.append(val)
            ok &= good
        return np.stack(comps, axis=1), ok

    rng = np.random.default_rng(20261212)

    # 入口薄层播种：x ∈ [2.0D, 2.4D]，y/z ∈ ±2D（正好盖住整个通道截面）
    x_lo, x_hi = CX - 2.0 * D_BALL, CX - 1.6 * D_BALL
    y_lo, y_hi = CY - 1.9 * D_BALL, CY + 1.9 * D_BALL
    z_lo, z_hi = CZ - 1.9 * D_BALL, CZ + 1.9 * D_BALL
    X_DOMAIN = (CX - 2.0 * D_BALL, CX + 4.6 * D_BALL)
    # 全域随机播种：粒子一开始就铺满子域，避免“同一波前”变成横条纹
    pos = np.stack([
        rng.uniform(X_DOMAIN[0], X_DOMAIN[1], N_PARTICLES),
        rng.uniform(y_lo, y_hi, N_PARTICLES),
        rng.uniform(z_lo, z_hi, N_PARTICLES),
    ], axis=1)

    center = np.array([CX, CY, CZ])
    alive = np.linalg.norm(pos - center, axis=1) > 0.55 * D_BALL

    def seed(n):
        """在入口薄层重新播种 n 个粒子（相当于持续注入）。"""
        return np.stack([
            rng.uniform(x_lo, x_hi, n),
            rng.uniform(y_lo, y_hi, n),
            rng.uniform(z_lo, z_hi, n),
        ], axis=1)

    positions = []
    speeds = []
    reseed_every = 1
    for step in range(N_STEPS):
        # 死掉的粒子立刻回到入口重新注入：出生时刻随机，不会形成波前条纹，
        # 整体点数稳定，等价于“持续喂粒子”的稳态粒子云。
        if step > 0:
            dead = ~alive
            if dead.any():
                pos[dead] = seed(int(dead.sum()))
                alive[dead] = True

        k1, ok1 = velocity_at(pos)
        k2, ok2 = velocity_at(pos + 0.5 * DT_ADVECT * k1)
        k3, ok3 = velocity_at(pos + DT_ADVECT * (2.0 * k2 - k1))
        newpos = pos + (DT_ADVECT / 6.0) * (k1 + 4.0 * k2 + k3)
        good = alive & ok1 & ok2 & ok3
        good &= np.linalg.norm(newpos - center, axis=1) > 0.5 * D_BALL
        pos = np.where(good[:, None], newpos, pos)
        alive = good
        if step % RECORD_EVERY == 0:
            positions.append(pos[alive].copy())
            speeds.append(np.linalg.norm(k1[alive], axis=1))
        if step % 150 == 0:
            print("step", step, "alive", int(alive.sum()))

    pts = np.concatenate(positions, axis=0)
    speed_mag = np.concatenate(speeds, axis=0)
    # 只保留“扰动粒子”：速度等于来流的点直接丢弃，否则白色半透明点叠加
    # 会在背景上形成一层灰雾，把干净的尾迹淹没掉。
    perturb = np.abs(speed_mag - V_IN) > 0.007
    pts = pts[perturb]
    speed_mag = speed_mag[perturb]
    print("trajectory points:", pts.shape[0])

    # ── 构造 vtkPolyData（点 + 顶点 cell） ──────────────────────────────────
    n = pts.shape[0]
    vtk_pts = vtkPoints()
    vtk_pts.SetData(numpy_to_vtk(pts, deep=1))
    poly = vtkPolyData()
    poly.SetPoints(vtk_pts)

    # VTK 9 的 vtkCellArray 用 offsets + connectivity 两段式
    offsets = np.arange(n + 1, dtype=np.int64)
    conn = np.arange(n, dtype=np.int64)
    verts = vtkCellArray()
    verts.SetData(numpy_to_vtkIdTypeArray(offsets, deep=1),
                  numpy_to_vtkIdTypeArray(conn, deep=1))
    poly.SetVerts(verts)

    speed_arr = numpy_to_vtk(speed_mag, deep=1)
    speed_arr.SetName("speed")
    poly.GetPointData().AddArray(speed_arr)

    writer = vtkXMLPolyDataWriter()
    writer.SetFileName(vtp_out)
    writer.SetInputData(poly)
    writer.Write()
    print("saved particles:", vtp_out)

    # ── 渲染粒子云 ──────────────────────────────────────────────────────────
    producer = TrivialProducer(registrationName="particles")
    producer.GetClientSideObject().SetOutput(poly)

    view = setup_view()
    disp = Show(producer, view)
    disp.Representation = "Point Gaussian"
    disp.GaussianRadius = 0.016
    disp.Opacity = 0.22
    disp.ColorArrayName = ["POINTS", "speed"]
    disp.LookupTable = vortex_lut()
    disp.SetScalarBarVisibility(view, False)

    add_ball(view, dz=1.2)
    finish(view, out)
