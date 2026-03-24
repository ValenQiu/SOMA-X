# SOMA BVH → SMPL 转换模块：迁移难度评估文档

本文档用于将 SOMA-X 仓库中开发的"SOMA BVH → AMASS NPZ"转换功能迁移到其他数据管线仓库时的评估参考。

---

## 一、功能边界说明

本次开发共涉及两类工作：

| 类型 | 说明 |
|------|------|
| **新增脚本（可独立迁移）** | `tools/soma_bvh_to_smpl.py`、`tools/vis_pyrender.py`、`tools/compare_static_skeletons.py` |
| **依赖的 SOMA-X 内部函数（需内联或一起迁移）** | `soma/geometry/rig_utils.py` 中 2 个函数，`soma/geometry/transforms.py` 中 1 个函数 |

**核心转换逻辑（BVH 解析 / FK / 旋转映射 / NPZ 保存）完全独立，可脱离 SOMA-X 运行。**  
唯一强依赖 SOMA-X 的部分是：
1. `SOMALayer`（用于渲染 SOMA 对比视频）
2. `soma._t_pose_orient` / `soma._t_pose_orient_parent_T`（用于剥离 BVH 的 T-pose orient）

如果目标仓库只需要 **NPZ 输出**，而不需要 SOMA 侧网格渲染，则可以完全脱离 `SOMALayer`。

---

## 二、文件清单和绝对路径

### 2.1 需复制的脚本（整体复制）

| 文件 | 大小 | 说明 |
|------|------|------|
| `/home/qiulm/sources/SOMA-X/tools/soma_bvh_to_smpl.py` | 1113 行 | **主转换脚本**，独立可运行 |
| `/home/qiulm/sources/SOMA-X/tools/vis_pyrender.py` | 376 行 | 渲染工具类（`MeshRenderer`），被主脚本依赖 |
| `/home/qiulm/sources/SOMA-X/tools/compare_static_skeletons.py` | 499 行 | 静态骨架对比图生成（独立调试工具）|

### 2.2 需从 SOMA-X 内联的函数（共 3 个函数 + 1 个辅助函数）

以下函数可以直接拷贝到目标仓库的工具模块中，无需引入 SOMA-X 作为依赖。

#### ① `remove_joint_orient_local`
**来源**：`/home/qiulm/sources/SOMA-X/soma/geometry/rig_utils.py`（L191–L213）

```python
def remove_joint_orient_local(local_rotations, orient, orient_parent_T):
    """Remove joint orient — inverse of apply_joint_orient_local.

    Converts absolute local rotations (with orient baked in) back to
    T-pose-relative rotations:

        R_rel[j] = orient_parent_T[j]^T @ R_abs[j] @ orient[j]^T

    Args:
        local_rotations: (B, J, 3, 3) absolute local rotations from BVH.
        orient:          (J, 3, 3) T-pose joint orientations.
        orient_parent_T: (J, 3, 3) parent joint orientation transposed.

    Returns:
        (B, J, 3, 3) T-pose-relative rotations.
    """
    orient_parent = orient_parent_T.transpose(-2, -1)  # (J, 3, 3)
    orient_T = orient.transpose(-2, -1)                # (J, 3, 3)
    return orient_parent[None] @ local_rotations @ orient_T[None]
```

#### ② `precompute_joint_orient`（生成 ① 所需输入）
**来源**：`/home/qiulm/sources/SOMA-X/soma/geometry/rig_utils.py`（L151–L165）

```python
def precompute_joint_orient(joint_orient, joint_parent_ids):
    """Precompute tensors for remove_joint_orient_local.

    Args:
        joint_orient:    (J, 3, 3) world-space orientation per joint in T-pose.
        joint_parent_ids: (J,) int list/array of parent indices.

    Returns:
        (orient, orient_parent_T) — both (J, 3, 3) tensors.
    """
    orient = joint_orient[..., :3, :3]
    orient_parent_T = orient[joint_parent_ids].transpose(-2, -1)
    return orient, orient_parent_T
```

#### ③ `matrix_to_rotvec`
**来源**：`/home/qiulm/sources/SOMA-X/soma/geometry/transforms.py`（L272–L328）

```python
import torch

def matrix_to_rotvec(R, eps=1e-6):
    """(...,3,3) rotation matrices -> (...,3) rotation vectors (axis * angle).
    Robust for small angles and near-pi.
    """
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (...,3,3), got {R.shape}")

    tr = torch.diagonal(R, dim1=-2, dim2=-1).sum(-1)
    cos_theta = torch.clamp((tr - 1.0) * 0.5, -1.0, 1.0)
    theta = torch.acos(cos_theta)

    S = R - R.swapaxes(-2, -1)
    v = torch.stack([
        S[..., 2, 1] - S[..., 1, 2],
        S[..., 0, 2] - S[..., 2, 0],
        S[..., 1, 0] - S[..., 0, 1],
    ], dim=-1)
    sin_theta = 0.5 * torch.linalg.norm(v, dim=-1)

    small   = theta <= 1e-3
    near_pi = theta >= (torch.pi - 1e-3)

    # Small-angle series
    theta2_approx = torch.clamp(3.0 - tr, min=0.0)
    factor_small  = 0.5 + theta2_approx / 12.0
    w_small = v * factor_small[..., None]

    # Generic
    denom   = torch.where(sin_theta < eps, eps, 2.0 * sin_theta)
    factor_gen = theta / denom
    w_gen   = v * factor_gen[..., None]

    # Near-pi: axis from diagonals + sign from v
    R00, R11, R22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    u0 = torch.sqrt(torch.clamp((R00 - R11 - R22 + 1.0) * 0.5, min=0.0))
    u1 = torch.sqrt(torch.clamp((-R00 + R11 - R22 + 1.0) * 0.5, min=0.0))
    u2 = torch.sqrt(torch.clamp((-R00 - R11 + R22 + 1.0) * 0.5, min=0.0))
    u  = torch.stack([u0, u1, u2], dim=-1)

    sx, sy, sz = torch.sign(v[..., 0]), torch.sign(v[..., 1]), torch.sign(v[..., 2])
    sx = torch.where(sx == 0, 1, sx)
    sy = torch.where(sy == 0, 1, sy)
    sz = torch.where(sz == 0, 1, sz)
    u  = torch.stack([u[..., 0] * sx, u[..., 1] * sy, u[..., 2] * sz], dim=-1)

    u_norm   = torch.linalg.norm(u, dim=-1, keepdim=True)
    u_norm   = torch.where(u_norm < eps, eps, u_norm)
    axis_pi  = u / u_norm
    w_pi     = axis_pi * theta[..., None]

    return torch.where(near_pi[..., None], w_pi,
                       torch.where(small[..., None], w_small, w_gen))
```

### 2.3 需要的资产文件（Assets）

| 文件 | 说明 | 获取方式 |
|------|------|----------|
| `assets/SMPL/SMPL_NEUTRAL.pkl` | SMPL 中性模型 | 从 SMPL 官网下载 |
| `assets/SOMA_neutral.npz` | SOMA T-pose 骨架定义（含 `_t_pose_orient`）| SOMA-X 项目附带 |
| SOMA shape NPZ（bonex-seed 数据集内） | 形状参数，位于 BVH 同目录 | 数据集自带 |

> **注**：如目标仓库已有 `SOMA_neutral.npz` 或类似骨架定义，可直接从中提取 `_t_pose_orient`，无需整体迁移 `SOMALayer`。

---

## 三、外部 Python 包依赖

| 包 | 版本（测试环境） | 用途 | 迁移需要？ |
|----|-----------------|------|------------|
| `torch` | 2.10.0 | FK、旋转计算 | ✅ 必须 |
| `numpy` | 1.23.5 | NPZ 读写、数组操作 | ✅ 必须 |
| `smplx` | 0.1.28 | SMPL 前向、J_regressor | ✅ 必须 |
| `scipy` | 1.15.3 | Y-up→Z-up 旋转变换（`Rotation`）| ✅ 必须 |
| `imageio[ffmpeg]` | 2.37.3 | 视频编码输出 | 渲染才需要 |
| `Pillow` | 12.1.1 | 视频帧标签绘制 | 渲染才需要 |
| `pyrender` | 0.1.45 | 3D 网格渲染 | 渲染才需要 |
| `trimesh` | 4.11.3 | `pyrender` 内部依赖 | 渲染才需要 |
| `tqdm` | 4.67.3 | 渲染进度条 | 渲染才需要 |

**最小依赖（仅 NPZ 输出，无渲染）**：`torch`, `numpy`, `smplx`, `scipy`

---

## 四、迁移方案选择

### 方案 A：仅迁移 NPZ 生成（推荐）

**迁移内容**：
1. 复制 `tools/soma_bvh_to_smpl.py`，删除渲染相关部分（`render_multiview_video`、`MeshRenderer` 调用）
2. 内联三个函数：`remove_joint_orient_local`、`precompute_joint_orient`、`matrix_to_rotvec`
3. 修改导入：去掉 `from soma.xxx import ...`，改为本地定义或本地模块引用
4. 提供 T-pose orient 数据：通过 `SOMALayer` 或直接读取 `SOMA_neutral.npz` 中的骨架数据

**修改 import 示例**：
```python
# 原始（SOMA-X 仓库中）
from soma.geometry.rig_utils import remove_joint_orient_local
from soma.geometry.transforms import matrix_to_rotvec
from soma.soma import SOMALayer
from soma.units import Unit
from tools.vis_pyrender import MeshRenderer, compute_camera_pose, look_at, ...

# 迁移后（目标仓库中，假设函数已内联到 utils.py）
from .utils import remove_joint_orient_local, matrix_to_rotvec
# 删除 SOMALayer / MeshRenderer 相关导入
```

**依赖简化**：`torch`, `numpy`, `smplx`, `scipy`

---

### 方案 B：完整迁移（含对比视频渲染）

**迁移内容**：在方案 A 基础上，还需要：
1. 复制 `tools/vis_pyrender.py`（完整）
2. 安装完整依赖：`imageio[ffmpeg]`, `Pillow`, `pyrender`, `trimesh`, `tqdm`
3. 如需 SOMA 侧渲染，仍需 `SOMALayer`（即依赖完整 SOMA-X）

---

### 方案 C：完整迁移（含静态骨架对比图）

在方案 A/B 基础上，额外复制 `tools/compare_static_skeletons.py`（调试工具，可选）。

---

## 五、主要转换函数接口

迁移时最核心的三个函数调用链（以方案 A 为参考）：

```python
# ① BVH 解析
bvh = parse_bvh(Path("motion.bvh"))          # -> BVHData
local_rot, local_trans = bvh_to_pose_tensors(bvh, device=device)
# local_rot:   (T, 78, 3, 3)  BVH 绝对局部旋转（含 T-pose orient）
# local_trans: (T, 78, 3)     各关节位置（Hips 为绝对世界坐标，单位 m）

# ② 平移修正（去除 T-pose offset 重复叠加）
hips_offset_m = torch.tensor(bvh.offsets[1]) * 0.01
soma_transl = local_trans[:, 1] - hips_offset_m  # 真实 Hips 世界坐标 (T, 3)

# ③ 剥离 T-pose Joint Orient（需要 soma._t_pose_orient 和 _t_pose_orient_parent_T）
rot_rel = remove_joint_orient_local(
    local_rot[:, 1:],          # 从 Hips 开始，(T, 77, 3, 3)
    soma_tpose_orient,         # (77, 3, 3)，来自 soma._t_pose_orient[1:]
    soma_tpose_orient_pT,      # (77, 3, 3)，来自 soma._t_pose_orient_parent_T[1:]
)

# ④ FK-based 旋转映射（FK → 世界旋转 → 映射到 SMPL → 转为父子相对旋转）
smpl_motion = build_smpl_motion(
    soma_joint_names=bvh.joint_names[1:],
    soma_bvh_rot=local_rot[:, 1:],
    soma_tpose_orient=soma_tpose_orient,
    soma_tpose_orient_parent_T=soma_tpose_orient_pT,
    soma_parent_ids=source_parent_ids,
    hips_translation=soma_transl,
    smpl_parent_ids=smpl_model.parents.tolist(),
    smpl_rest_pelvis=smpl_rest_pelvis,
)
# smpl_motion: {"global_orient": (T,3), "body_pose": (T,23,3), "transl": (T,3)}

# ⑤ 保存 AMASS NPZ（Z-up 坐标系）
save_motion_npz(output_path, smpl_motion, betas, fps=1.0/bvh.frame_time)
```

---

## 六、迁移工作量估算

| 任务 | 估计耗时 | 说明 |
|------|----------|------|
| 复制 3 个函数并调整 import | 0.5h | 去掉 SOMA-X 内部依赖 |
| 提供 `soma._t_pose_orient` 数据 | 1-2h | 从目标仓库的 SOMA 骨架定义中提取，或直接加载 npy 文件 |
| 适配目标仓库的 BVH 读取接口 | 0-1h | 如果目标仓库已有 BVH 解析器，可替换 `parse_bvh` |
| 验证 NPZ 输出正确性 | 1h | 用 SMPL 模型加载验证高度、姿态 |
| （可选）迁移渲染对比视频 | 2-3h | 需要 pyrender 环境 |

**方案 A（仅 NPZ）总计：约 2-4 小时**  
**方案 B（含渲染）总计：约 5-8 小时**

---

## 七、验证方法

迁移后可通过以下命令快速验证输出：

```python
import numpy as np
from scipy.spatial.transform import Rotation as R

d = np.load("output.npz", allow_pickle=True)
poses = d["poses"]   # (T, 156)
trans = d["trans"]   # (T, 3), Z-up

# 验证高度合理性（Z-up 时 trans[:,2] ≈ 0.9~1.1m 为正常站立）
print(f"Pelvis height Z: {trans[:,2].min():.3f} ~ {trans[:,2].max():.3f} m")

# 验证 global_orient 接近零（T-pose 时应约为 [π/2, 0, 0] 因为 Z-up 变换）
go = poses[0, :3]
print(f"Frame-0 global_orient: {go.round(3)}")  # 应约为 [1.57, 0, 0]

# 验证 body_pose T-pose 时接近零
bp = poses[0, 3:66].reshape(21, 3)
print(f"Frame-0 body_pose max: {np.abs(bp).max():.4f} rad")  # 应 < 0.1 rad for T-pose
```

---

## 八、参考文件路径汇总

```
SOMA-X 仓库根目录: /home/qiulm/sources/SOMA-X/

# 需复制的脚本
/home/qiulm/sources/SOMA-X/tools/soma_bvh_to_smpl.py        # 主转换脚本
/home/qiulm/sources/SOMA-X/tools/vis_pyrender.py             # 渲染工具（可选）
/home/qiulm/sources/SOMA-X/tools/compare_static_skeletons.py # 静态对比图（可选）

# 需内联的函数来源文件
/home/qiulm/sources/SOMA-X/soma/geometry/rig_utils.py        # remove_joint_orient_local (L191-213)
                                                              # precompute_joint_orient   (L151-165)
/home/qiulm/sources/SOMA-X/soma/geometry/transforms.py       # matrix_to_rotvec          (L272-328)

# 资产文件
/home/qiulm/sources/SOMA-X/assets/SMPL/SMPL_NEUTRAL.pkl      # SMPL 模型
/home/qiulm/sources/SOMA-X/assets/SOMA_neutral.npz           # SOMA T-pose 骨架（含 joint_orient）

# 参考 AMASS 格式文件
/home/qiulm/sources/SOMA-X/tools/0017_circle_walk_poses.npz  # AMASS NPZ 格式参考

# 数据集
/home/qiulm/sources/mj_retargeting/datasets/bonex-seed/       # SOMA BVH + shape NPZ 数据集
```
