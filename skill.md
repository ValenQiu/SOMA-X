# SOMA → SMPL 动作转换完整指南

> 一次性读懂：从 SOMA BVH 到 AMASS 兼容 SMPL-H NPZ 的完整实现

---

## 目录

1. [骨架参数索引](#骨架参数索引)
2. [SOMA BVH 格式约定](#soma-bvh-格式约定)
3. [核心映射算法](#核心映射算法)
4. [关键 Bug 和修复](#关键-bug-和修复)
5. [输出格式](#输出格式)
6. [可视化方法](#可视化方法)
7. [运行指令](#运行指令)
8. [参考文件](#参考文件)

---

## 骨架参数索引

### SMPL 24 关节索引表

通过 `vertices2joints(J_regressor, v_shaped)` 精确计算（不可用 `out.joints[:24]` 近似）。

| 索引 | 父节点 | 名称 | SOMA 对应关节 |
|------|--------|------|---------------|
| 0 | -1 | `pelvis` | `Hips` |
| 1 | 0 | `left_hip` | `LeftLeg` |
| 2 | 0 | `right_hip` | `RightLeg` |
| 3 | 0 | `spine1` | `Spine1` |
| 4 | 1 | `left_knee` | `LeftShin` |
| 5 | 2 | `right_knee` | `RightShin` |
| 6 | 3 | `spine2` | `Spine2` |
| 7 | 4 | `left_ankle` | `LeftFoot` |
| 8 | 5 | `right_ankle` | `RightFoot` |
| 9 | 6 | `spine3` | `Chest` |
| 10 | 7 | `left_foot` | `LeftToeBase` |
| 11 | 8 | `right_foot` | `RightToeBase` |
| 12 | 9 | `neck` | `Neck1` |
| 13 | 9 | `left_collar` | `LeftShoulder` |
| 14 | 9 | `right_collar` | `RightShoulder` |
| 15 | 12 | `head` | `Head` |
| 16 | 13 | `left_shoulder` | `LeftArm` |
| 17 | 14 | `right_shoulder` | `RightArm` |
| 18 | 16 | `left_elbow` | `LeftForeArm` |
| 19 | 17 | `right_elbow` | `RightForeArm` |
| 20 | 18 | `left_wrist` | `LeftHand` |
| 21 | 19 | `right_wrist` | `RightHand` |
| 22 | 20 | `left_hand` | `None`（继承父节点）|
| 23 | 21 | `right_hand` | `None`（继承父节点）|

**注意**：`global_orient` = pelvis(0) 的旋转；`body_pose` = 关节 1-23 的旋转。

---

## SOMA BVH 格式约定

### 关节层次结构

```
Root (虚拟根，位置恒为原点，旋转可能非零)
└── Hips (真实根，position channels = 绝对世界坐标)
    ├── Spine1 → Spine2 → Chest → Neck1 → Head
    │                            ├── LeftShoulder → LeftArm → LeftForeArm → LeftHand
    │                            │                                          ├── LeftHandThumb1/2/3
    │                            │                                          ├── LeftHandIndex1/2/3/4
    │                            │                                          └── ...（手指关节）
    │                            └── RightShoulder → RightArm → ...（右臂同理）
    ├── LeftLeg → LeftShin → LeftFoot → LeftToeBase
    └── RightLeg → RightShin → RightFoot → RightToeBase
```

### BVH 约定的关键细节

| 项目 | 约定 |
|------|------|
| 旋转顺序 | ZYX Euler（`Zrotation Yrotation Xrotation`），组合为 `R = Rz @ Ry @ Rx` |
| 单位 | 旋转：度；位移：**厘米**（需 ×0.01 转换为米） |
| Root | 始终在原点 `[0,0,0]`，平移通道全为零 |
| Hips position channels | **绝对世界坐标**（非相对于 Root 的偏移） |
| BVH offsets | Hips 的 T-pose offset ≈ 101 cm；这个值已被 `bvh_to_pose_tensors` 叠加进 `local_trans[:,1]` |
| 旋转语义 | BVH 存储的是"绝对局部旋转"（含 T-pose joint orient），不是 T-pose 相对旋转 |

### 关键 BVH 解析陷阱

```python
# bvh_to_pose_tensors 的行为：
translations[:, joint_idx] = bvh.offsets[joint_idx]  # 先用 T-pose offset 初始化
translations[:, joint_idx, axis] += channel_values    # 再叠加 position channel 值

# 对 Hips 而言：
# local_trans[:, 1] = T-pose_offset(≈1.013m) + absolute_world_pos(≈0.999m) = 2.012m  ← 错误！
# 正确的 Hips 世界坐标 = local_trans[:, 1] - T-pose_offset
hips_offset_m = torch.tensor(bvh.offsets[1]) * 0.01   # T-pose offset in meters
soma_transl = local_trans[:, 1] - hips_offset_m         # 真实世界坐标（~0.999m）
```

---

## 核心映射算法

### 总体流程

```
SOMA BVH
  → 解析旋转（ZYX Euler）
  → 去除 T-pose Joint Orient（remove_joint_orient_local）
  → FK 计算世界空间旋转
  → 按关节名称映射到 SMPL 世界旋转
  → 转换为父子相对旋转（local = parent_world^T @ child_world）
  → 修正末端关节（left_hand/right_hand 继承父节点世界旋转）
  → 输出 global_orient + body_pose（axis-angle）
  → 平移修正（减去 SMPL 静止姿态骨盆位置）
  → 地面对齐（基于 frame-0 网格顶点最低点）
  → 坐标系转换（Y-up → Z-up）
  → 保存 AMASS NPZ
```

### Step 1：去除 T-pose Joint Orient

SOMA BVH 存储的是"绝对局部旋转"（absolute local），包含了 T-pose joint orient。需要先剥离，得到 T-pose 相对旋转，才能做正确的 FK。

```python
from soma.geometry.rig_utils import remove_joint_orient_local

# soma_bvh_rot: (T, 77, 3, 3) — BVH 原始旋转（含 T-pose orient）
# soma_tpose_orient:    (77, 3, 3) — T-pose 关节方向（从 soma._t_pose_orient[1:] 获取）
# soma_tpose_orient_pT: (77, 3, 3) — 父节点 T-pose 转置（从 soma._t_pose_orient_parent_T[1:] 获取）

rot_rel = remove_joint_orient_local(soma_bvh_rot, soma_tpose_orient, soma_tpose_orient_pT)
# rot_rel: T-pose 相对旋转，T-pose 时约为单位矩阵
```

公式：`rot_rel[j] = orient_parent^T @ R_abs[j] @ orient^T`

### Step 2：FK 计算 SOMA 世界旋转

```python
def fk_world_rotations(rot_rel, parent_ids):
    # parent_ids: Hips 映射到自身(0)，其余子节点映射到父节点索引
    T, J, _, _ = rot_rel.shape
    world = rot_rel.clone()
    for j in range(J):
        p = parent_ids[j]
        if p != j:
            world[:, j] = world[:, p] @ rot_rel[:, j]
    return world  # (T, 77, 3, 3)
```

### Step 3：映射到 SMPL 世界旋转

```python
# 对有映射的关节：直接赋值 SOMA 的世界旋转
smpl_world[:, smpl_idx] = soma_world[:, name_to_idx[soma_name]]

# 对 None 映射的关节（left_hand=22, right_hand=23）：
# 继承父节点世界旋转 → local rotation = identity（不产生额外旋转）
# ⚠️ 若保持 identity，则 local = parent_world^T @ I = parent_world^T（反向旋转！）
if soma_name is None:
    p = smpl_parent_ids[smpl_idx]
    smpl_world[:, smpl_idx] = smpl_world[:, p]  # 与父节点相同 → local = I
```

### Step 4：世界旋转 → 父子相对旋转

```python
for j in range(24):
    p = smpl_parent_ids[j]
    if p < 0:
        smpl_local[:, j] = smpl_world[:, j]          # root: local == world
    else:
        smpl_local[:, j] = smpl_world[:, p].T @ smpl_world[:, j]

global_orient = matrix_to_rotvec(smpl_local[:, 0])   # (T, 3)
body_pose     = matrix_to_rotvec(smpl_local[:, 1:])  # (T, 23, 3)
```

### Step 5：平移计算

SMPL 的 `transl` 定义为：世界坐标中 pelvis 关节的位置。

```python
# SMPL rest pose 中 pelvis 的位置（J_regressor 精确计算）
smpl_rest_joints = vertices2joints(smpl_model.J_regressor, v_shaped)
smpl_rest_pelvis = smpl_rest_joints[0]  # (3,), Y ≈ -0.2233m

# 平移 = SOMA Hips 世界坐标 - SMPL 静止骨盆位置
transl = soma_hips_world_m - smpl_rest_pelvis.unsqueeze(0)
# soma_hips_world_m: (T,3)，即上面修正后的 soma_transl
```

### Step 6：地面对齐（可选）

由于 SOMA 和 SMPL 的腿部长度略有差异，需要对齐脚底到地面：

```python
# 各自 frame-0 的最低顶点 Y 坐标
soma_floor_y = soma_vertices[0, :, 1].min()
smpl_floor_y = smpl_vertices[0, :, 1].min()
floor_dy = soma_floor_y - smpl_floor_y  # SMPL 需要上移的量
smpl_motion["transl"][:, 1] += floor_dy
```

### Step 7：Y-up → Z-up 坐标系转换（AMASS 格式要求）

AMASS 存储的是 **Z-up** 世界坐标，SMPL 模型本身定义在 Y-up。

```python
# R_x(+90°): Y-up → Z-up
# [x, y, z]_yup → [x, -z, y]_zup
R_y2z = np.array([[1,  0,  0],
                   [0,  0, -1],
                   [0,  1,  0]], dtype=np.float64)

trans_zup = (R_y2z @ trans_yup.T).T        # 平移变换

# global_orient 需叠加坐标系旋转
from scipy.spatial.transform import Rotation as R_scipy
R_go = R_scipy.from_rotvec(go_yup).as_matrix()   # (T, 3, 3)
R_go_zup = R_y2z @ R_go                           # (T, 3, 3)
go_zup = R_scipy.from_matrix(R_go_zup).as_rotvec()

# body_pose（父子相对旋转）无需变换
```

---

## 关键 Bug 和修复

以下是开发过程中发现的所有核心 Bug，理解这些有助于避免重蹈覆辙。

### Bug 1：BVH Hips 平移双重叠加

**现象**：输出 transl Y ≈ 2.2m，远高于正常人体骨盆高度（~1.0m）

**根因**：SOMA BVH 的 Hips position channels 存储的是**绝对世界坐标**（≈1.0m），但 `bvh_to_pose_tensors` 用 T-pose offset（≈1.013m）初始化后再叠加，导致 2.012m。

**修复**：
```python
hips_offset_m = torch.tensor(bvh.offsets[1]) * 0.01
soma_transl = local_trans[:, 1] - hips_offset_m  # 减去误叠加的 T-pose offset
```

### Bug 2：末端手关节反向旋转

**现象**：手掌法向面始终平行地面，不随手腕运动

**根因**：`left_hand`(22)、`right_hand`(23) 映射为 None，`smpl_world[:,22]` 初始化为单位矩阵 I，导致：
```
local[:, 22] = smpl_world[:, 20]^T @ I = R_wrist^T   ← 腕部旋转的逆！
```
而 `left_hand` 关节支配 503 个手部顶点（多于 `left_wrist` 的 275 个），几乎所有手部顶点都被反向旋转。

**修复**：None 映射的关节继承父节点世界旋转，使其 local = I：
```python
if soma_name is None:
    smpl_world[:, smpl_idx] = smpl_world[:, parent_idx]  # local = I
```

### Bug 3：T-pose Joint Orient 未剥离

**现象**：SMPL 双腿、双臂旋转严重错误（左腿抬至头顶等）

**根因**：SOMA BVH 的旋转是"绝对局部旋转"（含 T-pose joint orient），直接 FK 等于把 T-pose 预旋转也计算进去了。

**修复**：用 `remove_joint_orient_local` 剥离 T-pose orient 后再做 FK。

### Bug 4：SMPL 关节位置来源不准确

**现象**：静态骨架 joint 0 连接到 joint 23（`root → right_hand` 异常连线）

**根因**：用 `out.joints[:24]` 获取关节位置时，输出的实际上不是严格遵循父子拓扑的 kinematic joints，而是近似结果，导致索引混乱。

**修复**：使用 `J_regressor` 精确回归：
```python
blend_shape = torch.einsum("bl,mkl->bmk", [betas, model.shapedirs])
v_shaped = model.v_template.unsqueeze(0) + blend_shape
joints = vertices2joints(model.J_regressor, v_shaped)  # (1, 24, 3) — 严格对应 parents
```

### Bug 5：地面高度不一致（前后跳跃时双脚上浮）

**根因**：SOMA 骨架与 SMPL 骨架的腿部比例不同，直接平移 Hips 世界坐标时脚底不在地面。

**修复**：`compute_floor_correction_from_mesh` 对比两者 frame-0 最低顶点，计算补偿量。

---

## 输出格式

### AMASS 兼容 NPZ（Z-up 世界坐标）

```python
np.savez_compressed(
    out_path,
    poses   = poses,    # (T, 156) float64 — [0:3]=global_orient, [3:66]=body_joints(21个), [66:]=手部(零)
    trans   = trans,    # (T, 3)   float64 — Z-up 世界坐标，Z=高度
    betas   = betas16,  # (16,)    float64 — SMPL 10个beta补零到16
    dmpls   = dmpls,    # (T, 8)   float64 — 全零
    gender  = "neutral",
    mocap_framerate = fps,
    # 额外元数据（不影响AMASS兼容性）
    input_bvh    = str(input_bvh),
    source_shape = str(shape_path),
)
```

**坐标系说明**：
- `trans` 是 Z-up 空间中骨盆的世界坐标（Z ≈ 1.0m 为正常站立高度）
- `global_orient` 已包含 Y→Z 坐标系旋转（frame-0 约为 [π/2, 0, 0]）
- `body_pose`（关节 1-21，父子相对旋转）**无需**坐标系变换

**`poses` 结构**（SMPL-H 格式，兼容 AMASS）：

| 区间 | 内容 | 维度 |
|------|------|------|
| [0:3] | global_orient（Z-up） | 3 |
| [3:66] | body joints 1-21（21×3） | 63 |
| [66:111] | 左手关节（全零） | 45 |
| [111:156] | 右手关节（全零） | 45 |

---

## 可视化方法

### 静态骨架对比图

```bash
python tools/compare_static_skeletons.py \
    --output out/static_skeleton_compare.png
```

**功能**：
- 三视图（front / side / top）并排对比 SOMA 和 SMPL T-pose 骨架
- SMPL 关节标注索引编号（0-23）
- 与 SMPL 对应的 SOMA 关节高亮显示
- 两侧面板之间用虚线连接对应关节
- 以地面为基准对齐（SOMA 为参考）

### 动作重映射对比视频

```bash
python tools/soma_bvh_to_smpl.py \
    --input-bvh /path/to/soma.bvh \
    --data-root ./assets \
    --device cuda \
    --output-dir out/result
```

**视频布局**：3 行（front/side/top）× 2 列（SOMA | SMPL）的 3×2 网格

**视频特性**：
- SOMA（橙色）和 SMPL（蓝色）各自独立相机（从 frame-0 固定）
- 棋盘格地面（20×20 格，5m×5m，浅灰/深灰交替），地面 Y = 各自 frame-0 最低顶点
- 标签：黑色文字 + 白色阴影，透明背景
- 固定相机：以 frame-0 质心为基准，保留运动轨迹
- 帧率：保持原始 BVH 帧率

**主要参数**：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--device` | `auto` | `cuda` / `cpu` / `auto` |
| `--subsample` | `1` | 帧采样间隔（2=隔帧采样，加速） |
| `--max-frames` | 全部 | 最大处理帧数 |
| `--image-size` | `640` | 单格渲染分辨率（px） |
| `--no-floor-align` | - | 禁用地面对齐修正 |
| `--no-render` | - | 仅生成 NPZ，不渲染视频 |
| `--batch-size` | `256` | 前向传播批次大小 |

---

## 运行指令

### 完整转换 + 渲染

```bash
cd /home/qiulm/sources/SOMA-X
source /home/qiulm/miniconda3/etc/profile.d/conda.sh && conda activate soma-x

python tools/soma_bvh_to_smpl.py \
    --input-bvh /home/qiulm/sources/mj_retargeting/datasets/bonex-seed/210531/jump_and_land_heavy_001__A001.bvh \
    --data-root ./assets \
    --device cuda \
    --subsample 2 \
    --output-dir out/soma_bvh_to_smpl_result
```

### 仅生成 NPZ（不渲染视频）

```bash
python tools/soma_bvh_to_smpl.py \
    --input-bvh /path/to/soma.bvh \
    --data-root ./assets \
    --no-render \
    --output-dir out/result
```

### 静态骨架对比

```bash
python tools/compare_static_skeletons.py \
    --output out/static_skeleton_compare.png
```

### 读取输出 NPZ（验证）

```python
import numpy as np
d = np.load("out/result/xxx_smpl_params.npz", allow_pickle=True)

# AMASS 标准字段
poses  = d["poses"]           # (T, 156)
trans  = d["trans"]           # (T, 3), Z-up
betas  = d["betas"]           # (16,)
gender = str(d["gender"])     # 'neutral'
fps    = float(d["mocap_framerate"])

# 拆分 poses
global_orient = poses[:, :3]        # (T, 3) axis-angle, Z-up
body_joints   = poses[:, 3:66]      # (T, 63) = (T, 21, 3)

# 验证高度（Z-up 时 trans[:,2] ≈ 0.9-1.1m 为正常站立高度）
print(f"Pelvis height Z: min={trans[:,2].min():.3f} max={trans[:,2].max():.3f} m")
```

---

## 参考文件

| 文件 | 说明 |
|------|------|
| `tools/soma_bvh_to_smpl.py` | 主转换脚本（BVH → AMASS NPZ + 对比视频） |
| `tools/compare_static_skeletons.py` | 静态 T-pose 骨架对比图生成 |
| `tools/vis_pyrender.py` | `MeshRenderer` 渲染工具类 |
| `soma/geometry/rig_utils.py` | `remove_joint_orient_local` 实现 |
| `soma/geometry/transforms.py` | `matrix_to_rotvec` 实现 |
| `assets/SMPL/SMPL_NEUTRAL.pkl` | SMPL 中性模型 |
| `tools/0017_circle_walk_poses.npz` | AMASS 格式参考文件 |

---

## 更新日志

| 日期 | 内容 |
|------|------|
| 2026-03-19 | 创建初始版本，实现基本骨架映射框架 |
| 2026-03-19 | 修复 BVH ZYX 旋转顺序；修复 Root+Hips 组合旋转 |
| 2026-03-19 | 引入 `remove_joint_orient_local`，剥离 T-pose joint orient |
| 2026-03-19 | 引入 FK-based 世界旋转映射，替换原始局部坐标系修正方案 |
| 2026-03-19 | 修复 SMPL 关节来源（改用 `J_regressor` 精确回归） |
| 2026-03-19 | 实现三视图对比视频；添加地面对齐；修复平移偏差 |
| 2026-03-19 | 修复 render 空白（独立质心居中、自动相机）；固定相机位置 |
| 2026-03-20 | 修复末端手关节反向旋转 Bug（left_hand/right_hand 继承父节点） |
| 2026-03-20 | 修复 Hips 平移双重叠加 Bug（骨盆从 2.2m → 1.0m） |
| 2026-03-20 | 输出格式改为 AMASS NPZ（poses/trans/betas/dmpls/gender/mocap_framerate） |
| 2026-03-20 | 添加 Y-up → Z-up 坐标系转换（trans + global_orient） |
| 2026-03-20 | 渲染添加棋盘格地面辅助判断脚部对齐 |
