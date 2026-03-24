#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Convert a SOMA BVH motion into approximate SMPL motion parameters.

This is a first-stage, skeleton-level conversion:

1. Parse a BONES-SEED style SOMA BVH file.
2. Interpret the BVH local rotations as SOMA pose parameters.
3. Map the major body joints directly onto the SMPL kinematic chain.
4. Save approximate SMPL motion parameters (body_pose/global_orient/transl).
5. Optionally render a mesh comparison between:
   - source SOMA motion + source shape
   - output SMPL motion + fixed SMPL shape

The output focuses on motion fidelity, not exact body-shape recovery.
"""

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import smplx
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
from smplx.lbs import vertices2joints
from scipy.spatial import cKDTree

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from soma.geometry.rig_utils import remove_joint_orient_local  # noqa: E402
from soma.geometry.transforms import matrix_to_rotvec  # noqa: E402
from soma.soma import SOMALayer  # noqa: E402
from soma.units import Unit  # noqa: E402
from tools.vis_pyrender import (  # noqa: E402
    MeshRenderer,
    compute_camera_pose,
    look_at,
    default_pyopengl_platform,
    set_pyopengl_platform,
)


@dataclass
class BVHData:
    joint_names: List[str]
    parent_ids: List[int]
    offsets: np.ndarray
    channel_names: List[List[str]]
    channel_slices: List[slice]
    frames: np.ndarray
    frame_time: float


SMPL_KINEMATIC_JOINTS = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
]

SOMA_TO_SMPL_BODY = {
    "pelvis": "Hips",
    "left_hip": "LeftLeg",
    "right_hip": "RightLeg",
    "spine1": "Spine1",
    "left_knee": "LeftShin",
    "right_knee": "RightShin",
    "spine2": "Spine2",
    "left_ankle": "LeftFoot",
    "right_ankle": "RightFoot",
    "spine3": "Chest",
    "left_foot": "LeftToeBase",
    "right_foot": "RightToeBase",
    "neck": "Neck1",
    "left_collar": "LeftShoulder",
    "right_collar": "RightShoulder",
    "head": "Head",
    "left_shoulder": "LeftArm",
    "right_shoulder": "RightArm",
    "left_elbow": "LeftForeArm",
    "right_elbow": "RightForeArm",
    "left_wrist": "LeftHand",
    "right_wrist": "RightHand",
    # SOMA has no direct equivalents for SMPL's terminal hand joints.
    "left_hand": None,
    "right_hand": None,
}


def fk_world_rotations(
    local_rotations: torch.Tensor,
    parent_ids: List[int],
) -> torch.Tensor:
    """Forward kinematics: compute world-space rotation for each joint.

    Args:
        local_rotations: (B, J, 3, 3) pure local rotation matrices (no joint orient)
        parent_ids: list of length J, parent_ids[j] == j for root

    Returns:
        (B, J, 3, 3) world-space rotation matrices
    """
    world = local_rotations.clone()
    for j in range(local_rotations.shape[1]):
        p = parent_ids[j]
        if p == j:
            continue  # root: world == local
        world[:, j] = world[:, p] @ local_rotations[:, j]
    return world


def fk_world_positions(
    soma_bvh_rot: torch.Tensor,     # (T, J, 3, 3) absolute-local BVH rotations (raw, NOT rot_rel)
    offsets_m: np.ndarray,          # (J, 3) T-pose bone offsets in METRES
    parent_ids: List[int],          # length J, root self-maps (parent_ids[0] == 0)
    root_trans_m: np.ndarray,       # (T, 3) root (Hips) world translation in METRES
) -> np.ndarray:
    """Compute world-space joint positions via forward kinematics.

    Uses the raw BVH absolute-local rotations (NOT the T-pose-relative rot_rel) so
    that the accumulated world rotation correctly orients each bone offset vector.

    world_rot[root] = bvh_rot[root]
    world_rot[j]    = world_rot[parent[j]] @ bvh_rot[j]
    world_pos[j]    = world_pos[parent[j]] + world_rot[parent[j]] @ offset[j]
    """
    T, J = soma_bvh_rot.shape[:2]
    bvh_np = soma_bvh_rot.cpu().numpy()      # (T, J, 3, 3)

    # Accumulate world rotations via standard BVH FK
    R_world = bvh_np.copy()
    for j in range(1, J):
        p = parent_ids[j]
        R_world[:, j] = R_world[:, p] @ bvh_np[:, j]

    world_pos = np.zeros((T, J, 3), dtype=np.float32)
    world_pos[:, 0] = root_trans_m.astype(np.float32)
    off = offsets_m.astype(np.float32)                   # (J, 3)
    for j in range(1, J):
        p = parent_ids[j]
        world_pos[:, j] = world_pos[:, p] + np.einsum("tij,j->ti", R_world[:, p], off[j])
    return world_pos  # (T, J, 3)


def compute_per_frame_errors(
    soma_joint_pos: np.ndarray,    # (T, J_soma, 3)  FK world positions, metres
    soma_joint_names: List[str],   # length J_soma, starting from "Hips"
    smpl_joint_pos: np.ndarray,    # (T, 24, 3)  SMPL regressed joints, metres
) -> Dict[str, np.ndarray]:
    """Compute per-frame positional errors between corresponding SOMA / SMPL joints.

    Returns
    -------
    mpjpe_mm          (T,)     mean per-joint error over all 22 mapped joints [mm]
    root_err_mm       (T,)     pelvis/Hips position error [mm]
    pelvis_height_err_mm (T,)  |SOMA_hips_Y − SMPL_pelvis_Y| [mm]
    joint_errors_mm   (T, 24)  per-SMPL-joint error (0 for unmapped joints) [mm]
    """
    name_to_idx = {n: i for i, n in enumerate(soma_joint_names)}
    T = soma_joint_pos.shape[0]
    joint_errors = np.zeros((T, 24), dtype=np.float32)
    mapped: List[int] = []

    for smpl_idx, smpl_name in enumerate(SMPL_KINEMATIC_JOINTS):
        soma_name = SOMA_TO_SMPL_BODY.get(smpl_name)
        if soma_name is None:
            continue
        soma_idx = name_to_idx.get(soma_name)
        if soma_idx is None:
            continue
        diff = soma_joint_pos[:, soma_idx] - smpl_joint_pos[:, smpl_idx]   # (T, 3)
        joint_errors[:, smpl_idx] = np.linalg.norm(diff, axis=-1) * 1000.0  # mm
        mapped.append(smpl_idx)

    mpjpe = joint_errors[:, mapped].mean(axis=-1) if mapped else np.zeros(T, dtype=np.float32)
    root_err = joint_errors[:, 0]
    pelvis_height_err = np.abs(
        soma_joint_pos[:, 0, 1] - smpl_joint_pos[:, 0, 1]
    ) * 1000.0  # mm

    return {
        "mpjpe_mm":           mpjpe,
        "root_err_mm":        root_err,
        "pelvis_height_err_mm": pelvis_height_err,
        "joint_errors_mm":    joint_errors,
    }


def compute_chamfer_distance(
    soma_verts: np.ndarray,     # (T, V_soma, 3) in metres
    smpl_verts: np.ndarray,     # (T, V_smpl, 3) in metres
    soma_root_pos: np.ndarray,  # (T, 3) SOMA Hips world position
    smpl_root_pos: np.ndarray,  # (T, 3) SMPL Pelvis world position
) -> np.ndarray:                # (T,) chamfer distance in mm
    """Per-frame bidirectional Chamfer distance after root alignment.

    Root-aligns SOMA mesh to SMPL root so that we measure *pose* error
    without translational bias.  Uses scipy cKDTree for fast NN queries.
    """
    T = len(soma_verts)
    chamfer = np.zeros(T, dtype=np.float32)
    root_offset = smpl_root_pos - soma_root_pos          # (T, 3)
    for t in range(T):
        sv = soma_verts[t] + root_offset[t]              # align SOMA to SMPL root
        mv = smpl_verts[t]
        # SOMA → SMPL: for each SOMA vertex, nearest SMPL vertex
        tree_smpl = cKDTree(mv)
        d_s2m, _ = tree_smpl.query(sv, workers=-1)
        # SMPL → SOMA: for each SMPL vertex, nearest SOMA vertex
        tree_soma = cKDTree(sv)
        d_m2s, _ = tree_soma.query(mv, workers=-1)
        chamfer[t] = (d_s2m.mean() + d_m2s.mean()) * 0.5 * 1000.0  # mm
    return chamfer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert SOMA BVH motion to SMPL params.")
    parser.add_argument("--input-bvh", required=True, help="Path to a BONES-SEED SOMA BVH file.")
    parser.add_argument(
        "--data-root",
        default=str(repo_root / "assets"),
        help="Path to SOMA-X assets directory.",
    )
    parser.add_argument(
        "--shape-mode",
        choices=("proportional", "uniform"),
        default="uniform",
        help="How to infer the source SOMA shape file.",
    )
    parser.add_argument(
        "--source-shape",
        default=None,
        help="Optional explicit BONES-SEED shape .npz path. Overrides --shape-mode.",
    )
    parser.add_argument(
        "--smpl-model-path",
        default=None,
        help="Optional explicit path to SMPL_NEUTRAL.pkl/npz. Defaults to assets/SMPL/SMPL_NEUTRAL.pkl.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Execution device (default: auto).",
    )
    parser.add_argument(
        "--subsample",
        type=int,
        default=1,
        help="Use every N-th frame from the input motion (default: 1).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on the number of frames processed.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Chunk size for forward passes (default: 256).",
    )
    parser.add_argument(
        "--fixed-beta",
        type=float,
        default=0.0,
        help="Scalar value used for all SMPL beta coefficients (default: 0.0).",
    )
    parser.add_argument(
        "--output-dir",
        default="out/soma_bvh_to_smpl",
        help="Output directory for npz/video files.",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Skip comparison video rendering.",
    )
    parser.add_argument(
        "--center-video",
        action="store_true",
        help="Center meshes per frame in the comparison video.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=640,
        help="Per-panel render size in pixels (default: 640). Final video is 2×W × 3×H.",
    )
    parser.add_argument(
        "--no-floor-align",
        action="store_true",
        help="Disable mesh-based floor alignment correction.",
    )
    return parser.parse_args()


def choose_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested `--device cuda`, but no CUDA GPU is available.")
    return device_arg


def _skip_block(lines: List[str], idx: int) -> int:
    while idx < len(lines) and lines[idx].strip() != "{":
        idx += 1
    depth = 0
    while idx < len(lines):
        token = lines[idx].strip()
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
            if depth == 0:
                return idx + 1
        idx += 1
    raise ValueError("Malformed BVH: unmatched block.")


def parse_bvh(path: Path) -> BVHData:
    lines = path.read_text(errors="ignore").splitlines()
    idx = 0
    joint_names: List[str] = []
    parent_ids: List[int] = []
    offsets: List[List[float]] = []
    channel_names: List[List[str]] = []
    channel_slices: List[slice] = []
    channel_cursor = 0

    def parse_node(parent_id: int) -> None:
        nonlocal idx, channel_cursor
        header = lines[idx].strip()
        if not (header.startswith("ROOT ") or header.startswith("JOINT ")):
            raise ValueError(f"Expected ROOT/JOINT at line {idx + 1}, got: {header}")
        name = header.split(maxsplit=1)[1]
        joint_id = len(joint_names)
        joint_names.append(name)
        parent_ids.append(parent_id if parent_id >= 0 else joint_id)
        offsets.append([0.0, 0.0, 0.0])
        channel_names.append([])
        channel_slices.append(slice(channel_cursor, channel_cursor))
        idx += 1
        if lines[idx].strip() != "{":
            raise ValueError(f"Expected '{{' after {name} at line {idx + 1}")
        idx += 1

        joint_offset = [0.0, 0.0, 0.0]
        joint_channels: List[str] = []

        while idx < len(lines):
            token = lines[idx].strip()
            if token.startswith("OFFSET "):
                joint_offset = [float(v) for v in token.split()[1:4]]
                offsets[joint_id] = joint_offset
                idx += 1
            elif token.startswith("CHANNELS "):
                parts = token.split()
                count = int(parts[1])
                joint_channels = parts[2 : 2 + count]
                channel_names[joint_id] = joint_channels
                channel_slices[joint_id] = slice(channel_cursor, channel_cursor + count)
                channel_cursor += count
                idx += 1
            elif token.startswith("JOINT "):
                parse_node(joint_id)
            elif token.startswith("End Site"):
                idx = _skip_block(lines, idx)
            elif token == "}":
                idx += 1
                break
            else:
                idx += 1

    while idx < len(lines) and lines[idx].strip() != "HIERARCHY":
        idx += 1
    if idx == len(lines):
        raise ValueError(f"No HIERARCHY section found in {path}")
    idx += 1
    parse_node(-1)

    while idx < len(lines) and lines[idx].strip() != "MOTION":
        idx += 1
    if idx == len(lines):
        raise ValueError(f"No MOTION section found in {path}")
    idx += 1

    frames = int(lines[idx].split(":")[1].strip())
    idx += 1
    frame_time = float(lines[idx].split(":")[1].strip())
    idx += 1

    motion_rows = []
    for line in lines[idx:]:
        stripped = line.strip()
        if stripped:
            motion_rows.append([float(v) for v in stripped.split()])
    motion = np.asarray(motion_rows, dtype=np.float32)
    if motion.shape != (frames, channel_cursor):
        raise ValueError(
            f"Unexpected motion shape {motion.shape} for {path}; expected ({frames}, {channel_cursor})"
        )

    return BVHData(
        joint_names=joint_names,
        parent_ids=parent_ids,
        offsets=np.asarray(offsets, dtype=np.float32),
        channel_names=channel_names,
        channel_slices=channel_slices,
        frames=motion,
        frame_time=frame_time,
    )


def _rotation_x(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta)
    s = torch.sin(theta)
    zeros = torch.zeros_like(theta)
    ones = torch.ones_like(theta)
    return torch.stack(
        [
            torch.stack([ones, zeros, zeros], dim=-1),
            torch.stack([zeros, c, -s], dim=-1),
            torch.stack([zeros, s, c], dim=-1),
        ],
        dim=-2,
    )


def _rotation_y(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta)
    s = torch.sin(theta)
    zeros = torch.zeros_like(theta)
    ones = torch.ones_like(theta)
    return torch.stack(
        [
            torch.stack([c, zeros, s], dim=-1),
            torch.stack([zeros, ones, zeros], dim=-1),
            torch.stack([-s, zeros, c], dim=-1),
        ],
        dim=-2,
    )


def _rotation_z(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta)
    s = torch.sin(theta)
    zeros = torch.zeros_like(theta)
    ones = torch.ones_like(theta)
    return torch.stack(
        [
            torch.stack([c, -s, zeros], dim=-1),
            torch.stack([s, c, zeros], dim=-1),
            torch.stack([zeros, zeros, ones], dim=-1),
        ],
        dim=-2,
    )


def bvh_to_pose_tensors(
    bvh: BVHData,
    device: str,
    subsample: int = 1,
    max_frames: Optional[int] = None,
    unit_scale: float = Unit.CENTIMETERS.meters_per_unit,
) -> Tuple[torch.Tensor, torch.Tensor]:
    frames_np = bvh.frames[:: max(1, subsample)]
    if max_frames is not None:
        frames_np = frames_np[:max_frames]
    frames = torch.from_numpy(frames_np).to(device=device, dtype=torch.float32)
    num_frames = frames.shape[0]
    num_joints = len(bvh.joint_names)

    rotations = torch.eye(3, device=device).reshape(1, 1, 3, 3).repeat(num_frames, num_joints, 1, 1)
    translations = (
        torch.from_numpy(bvh.offsets).to(device=device, dtype=torch.float32)[None].repeat(num_frames, 1, 1)
    )

    rot_fns = {
        "Xrotation": _rotation_x,
        "Yrotation": _rotation_y,
        "Zrotation": _rotation_z,
    }

    for joint_idx, names in enumerate(bvh.channel_names):
        if not names:
            continue
        values = frames[:, bvh.channel_slices[joint_idx]]
        # Build rotation matrix from Euler angles in the order specified by BVH
        # BVH typically uses ZYX order: Zrotation Yrotation Xrotation
        # Standard Euler composition: R = R_z @ R_y @ R_x (apply from right to left)
        rotation_channels = [ch for ch in names if ch.endswith("rotation")]
        if rotation_channels:
            # Parse rotation order from channel names
            # Common orders: ZYX (Zrotation Yrotation Xrotation) or XYZ
            rot_order = [ch[0] for ch in rotation_channels]  # e.g., ['Z', 'Y', 'X']
            # Build rotation matrix in correct order (right to left for Euler)
            rot_mat = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0).repeat(num_frames, 1, 1)
            for ch in reversed(rotation_channels):  # Apply from right to left
                value_idx = names.index(ch)
                theta = values[:, value_idx] * (math.pi / 180.0)
                rot_mat = rot_fns[ch](theta) @ rot_mat
            rotations[:, joint_idx] = rot_mat
        # Handle translations
        for value_idx, channel_name in enumerate(names):
            if channel_name.endswith("position"):
                axis = "XYZ".index(channel_name[0])
                translations[:, joint_idx, axis] += values[:, value_idx]

    translations = translations * unit_scale
    return rotations, translations


def infer_shape_path(input_bvh: Path, shape_mode: str, explicit: Optional[str]) -> Path:
    if explicit is not None:
        return Path(explicit)

    # Walk up from the BVH file to find the dataset root that contains "soma_shapes/".
    # Handles both flat layouts (bonex-seed/{date}/file.bvh) and nested layouts
    # (bonex-seed/bvh/{date}/file.bvh or bonex-seed/soma_uniform/bvh/{date}/file.bvh).
    candidate = input_bvh.parent
    dataset_root = None
    for _ in range(5):  # search at most 5 levels up
        if (candidate / "soma_shapes").is_dir():
            dataset_root = candidate
            break
        candidate = candidate.parent
    if dataset_root is None:
        raise FileNotFoundError(
            f"Could not locate 'soma_shapes/' directory starting from '{input_bvh}'. "
            "Pass --source-shape explicitly."
        )

    shape_root = dataset_root / "soma_shapes"
    if shape_mode == "uniform":
        return shape_root / "soma_base_fit_mhr_params.npz"

    match = re.search(r"__(A\d{3})", input_bvh.name)
    if match is None:
        raise ValueError(
            f"Could not infer actor id from '{input_bvh.name}'. Pass --source-shape explicitly."
        )
    actor_id = match.group(1)
    return shape_root / "soma_proportion_fit_mhr_params" / f"{actor_id}.npz"


def load_seed_shape_npz(path: Path, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    data = np.load(path, allow_pickle=False)
    identity = torch.from_numpy(data["identity_params"]).to(device=device, dtype=torch.float32)
    scale = torch.from_numpy(data["scale_params"]).to(device=device, dtype=torch.float32)
    return identity, scale


def compute_smpl_rest_joints(smpl_model, betas: torch.Tensor) -> torch.Tensor:
    """Return SMPL kinematic joint positions in shaped rest pose.

    Returns: (24, 3) in metres, on CPU.
    """
    with torch.no_grad():
        blend_shape = torch.einsum("bl,mkl->bmk", [betas.cpu(), smpl_model.shapedirs.cpu()])
        v_shaped = smpl_model.v_template.cpu().unsqueeze(0) + blend_shape
        joints = vertices2joints(smpl_model.J_regressor.cpu(), v_shaped)  # (1, 24, 3)
    return joints[0, :len(SMPL_KINEMATIC_JOINTS)].float()  # (24, 3)


def compute_floor_correction_from_mesh(
    soma: SOMALayer,
    soma_pose_mat: torch.Tensor,
    soma_transl: torch.Tensor,
    smpl_model,
    smpl_body_pose: torch.Tensor,
    smpl_global_orient: torch.Tensor,
    smpl_transl: torch.Tensor,
    betas: torch.Tensor,
) -> float:
    """Compute Y correction so that SMPL's lowest vertex matches SOMA's at frame 0.

    Uses actual mesh vertices (not BVH offsets) — robust to coordinate-system
    differences between the two rigs.  Returns the scalar Y offset (metres) to
    ADD to all smpl_transl[:, 1].
    """
    with torch.no_grad():
        soma_out = soma.pose(
            soma_pose_mat[:1], transl=soma_transl[:1],
            pose2rot=False, absolute_pose=True,
        )
        soma_floor_y = float(soma_out["vertices"][0, :, 1].min().cpu())

        smpl_out = smpl_model(
            body_pose=smpl_body_pose[:1],
            global_orient=smpl_global_orient[:1].unsqueeze(1),
            transl=smpl_transl[:1],
            betas=betas.expand(1, -1),
            pose2rot=True,
        )
        smpl_floor_y = float(smpl_out.vertices[0, :, 1].min().cpu())

    return soma_floor_y - smpl_floor_y


def build_smpl_motion(
    soma_joint_names: List[str],
    soma_bvh_rot: torch.Tensor,
    soma_tpose_orient: torch.Tensor,
    soma_tpose_orient_parent_T: torch.Tensor,
    soma_parent_ids: List[int],
    hips_translation: torch.Tensor,
    smpl_parent_ids: List[int],
    smpl_rest_pelvis: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Convert SOMA BVH rotations to SMPL body_pose / global_orient / transl.

    Root cause of previous failures
    --------------------------------
    SOMA BVH exports "absolute local" rotations — i.e. each joint's local
    rotation matrix already has the joint orient (T-pose pre-rotation) baked
    in.  This is what SOMALayer.pose(absolute_pose=True) expects.

    SMPL body_pose, however, expects *pure T-pose-relative* local rotations
    (no joint orient).  Directly mapping BVH rotations to body_pose therefore
    embeds large spurious T-pose offsets into every joint, causing the well-
    known asymmetric (left vs right) and overall-rotated failures.

    Correct three-step recipe
    --------------------------
    1. ``remove_joint_orient_local`` — strip the baked-in joint orient from
       every BVH local rotation, yielding clean T-pose-relative rotations.
       At T-pose all of these become identity (verified in unit tests).
    2. FK (``fk_world_rotations``) — accumulate parent-to-child to obtain
       world-space rotation matrices for each SOMA joint.
    3. Map → SMPL — for each SMPL joint k pick the matching SOMA world
       rotation, then compute parent-relative:
           body_pose[k] = R_world[smpl_parent(k)]^T  @  R_world[soma_k]

    Translation correction
    ----------------------
    If ``smpl_rest_pelvis`` is provided, the translation is corrected so that
    the SMPL pelvis tracks the SOMA Hips exactly:

        transl[t] = soma_hips_world_m[t] - J_smpl_pelvis_rest

    Without this correction SMPL hovers/sinks by the pelvis rest height.
    """
    from soma.geometry.rig_utils import remove_joint_orient_local  # local import avoids circular

    name_to_idx = {name: idx for idx, name in enumerate(soma_joint_names)}
    T = soma_bvh_rot.shape[0]
    device = soma_bvh_rot.device

    # --- Step 1: Remove joint orient → pure T-pose-relative local rotations ---
    # apply_joint_orient:   R_abs[j] = orient_parent_T[j] @ R_rel[j] @ orient[j]
    # remove_joint_orient:  R_rel[j] = orient_parent[j]   @ R_abs[j] @ orient_T[j]
    #                     = T_soma[parent(j)] @ R_bvh[j]  @ T_soma[j]^T
    rot_rel = remove_joint_orient_local(
        soma_bvh_rot,
        soma_tpose_orient,
        soma_tpose_orient_parent_T,
    )  # (T, J_soma, 3, 3) — all ≈ I at T-pose

    # --- Step 2: FK → world-space rotations ---
    soma_world = fk_world_rotations(rot_rel, soma_parent_ids)  # (T, J_soma, 3, 3)

    # --- Step 3: Assemble SMPL world rotations from mapped SOMA joints ---
    smpl_world = torch.eye(3, device=device).reshape(1, 1, 3, 3).repeat(T, 24, 1, 1)
    for smpl_idx, smpl_name in enumerate(SMPL_KINEMATIC_JOINTS):
        soma_name = SOMA_TO_SMPL_BODY[smpl_name]
        if soma_name is None:
            # Inherit parent world rotation so that the local rotation of this
            # unmapped joint becomes identity (no spurious anti-rotation on hand verts).
            p = smpl_parent_ids[smpl_idx]
            if p >= 0:
                smpl_world[:, smpl_idx] = smpl_world[:, p]
            continue
        src_idx = name_to_idx[soma_name]
        smpl_world[:, smpl_idx] = soma_world[:, src_idx]

    # --- Step 4: World → parent-relative (SMPL convention) ---
    smpl_local = torch.eye(3, device=device).reshape(1, 1, 3, 3).repeat(T, 24, 1, 1)
    for j in range(24):
        p = smpl_parent_ids[j]
        if p < 0:
            smpl_local[:, j] = smpl_world[:, j]   # root: local == world
        else:
            smpl_local[:, j] = smpl_world[:, p].transpose(-2, -1) @ smpl_world[:, j]

    global_orient_mat = smpl_local[:, 0]
    body_pose_mat = smpl_local[:, 1:]
    global_orient = matrix_to_rotvec(global_orient_mat.reshape(-1, 3, 3)).reshape(T, 3)
    body_pose = matrix_to_rotvec(body_pose_mat.reshape(-1, 3, 3)).reshape(T, 23, 3)

    # Translation: optionally apply pelvis-offset correction.
    # SMPL transl is added to ALL vertices after LBS.  The pelvis stays at
    # J_smpl[0] (rest position) regardless of global_orient.  Therefore:
    #   pelvis_world[t] = J_smpl[0] + transl[t]
    # → transl[t] = soma_hips_world_m[t] - J_smpl[0]
    if smpl_rest_pelvis is not None:
        transl = hips_translation - smpl_rest_pelvis.to(device=device).unsqueeze(0)
    else:
        transl = hips_translation

    return {
        "global_orient":     global_orient,
        "body_pose":         body_pose,
        "global_orient_mat": global_orient_mat,
        "body_pose_mat":     body_pose_mat,
        "transl":            transl,
        # Expose SOMA world rotations so callers can derive FK joint positions.
        "soma_world_rot":    soma_world,   # (T, J_soma, 3, 3)
    }


def forward_soma_mesh(
    soma: SOMALayer, poses_mat: torch.Tensor, transl: torch.Tensor, batch_size: int
) -> torch.Tensor:
    chunks = []
    with torch.no_grad():
        for start in range(0, poses_mat.shape[0], batch_size):
            end = min(start + batch_size, poses_mat.shape[0])
            out = soma.pose(
                poses_mat[start:end],
                transl=transl[start:end],
                pose2rot=False,
                # BONES-SEED BVH channels already encode local joint rotations on the
                # exported SOMA rig, so treat them as absolute local rotations.
                absolute_pose=True,
            )
            chunks.append(out["vertices"].cpu())
    return torch.cat(chunks, dim=0)


def forward_smpl_mesh(
    smpl_model, body_pose: torch.Tensor, global_orient: torch.Tensor, transl: torch.Tensor, betas: torch.Tensor, batch_size: int
) -> torch.Tensor:
    chunks = []
    with torch.no_grad():
        for start in range(0, body_pose.shape[0], batch_size):
            end = min(start + batch_size, body_pose.shape[0])
            beta_chunk = betas.expand(end - start, -1)
            out = smpl_model(
                body_pose=body_pose[start:end],
                global_orient=global_orient[start:end].unsqueeze(1),
                transl=transl[start:end],
                betas=beta_chunk,
                pose2rot=True,
            )
            chunks.append(out.vertices.cpu())
    return torch.cat(chunks, dim=0)


def save_motion_npz(
    out_path: Path,
    body_pose: torch.Tensor,
    global_orient: torch.Tensor,
    transl: torch.Tensor,
    betas: torch.Tensor,
    *,
    frame_time: float,
    input_bvh: Path,
    shape_path: Path,
) -> None:
    """Save motion in AMASS-compatible SMPL-H NPZ format (Z-up world).

    Key layout matches AMASS files (e.g. 0017_circle_walk_poses.npz):
      poses       : (T, 156)  = global_orient(3) + 21 body joints(63)
                                + left-hand zeros(45) + right-hand zeros(45)
      trans       : (T, 3)    — in Z-up world coordinates
      betas       : (16,)     — SMPL 10 betas zero-padded to 16
      dmpls       : (T, 8)    — zeros (no dynamic shape)
      gender      : str       — 'neutral'
      mocap_framerate : float

    Coordinate convention
    ---------------------
    Internally the motion is computed in Y-up (standard BVH / SMPL convention).
    AMASS stores data in a Z-up world frame, so we apply the transform:

        R_y2z = Rx(+90°) = [[1, 0,  0],
                             [0, 0, -1],
                             [0, 1,  0]]

    * trans  : trans_zup = (R_y2z @ trans_yup.T).T
                           i.e. [x, y, z]_yup → [x, -z, y]_zup
    * global_orient : R_go_zup = R_y2z @ R_go_yup
                      (only the world-space root orientation changes;
                       parent-relative body_pose joints are unaffected)
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bp  = body_pose.detach().cpu().numpy().astype(np.float64)    # (T, 23, 3) or (T, 69)
    go  = global_orient.detach().cpu().numpy().astype(np.float64)  # (T, 3) axis-angle
    tr  = transl.detach().cpu().numpy().astype(np.float64)        # (T, 3)
    bt  = betas.detach().cpu().numpy().astype(np.float64).reshape(-1)  # (10,) or (16,)

    T = go.shape[0]

    # Reshape body_pose to (T, 23, 3) if needed
    if bp.ndim == 2:
        bp = bp.reshape(T, -1, 3)

    # ── Y-up → Z-up coordinate transform ──────────────────────────────────────
    # R_y2z = Rx(+90°):  Y→Z,  Z→-Y,  X unchanged
    R_y2z = np.array([[1, 0,  0],
                       [0, 0, -1],
                       [0, 1,  0]], dtype=np.float64)

    # Transform translation: [x, y, z]_yup → [x, -z, y]_zup
    tr_zup = (R_y2z @ tr.T).T  # (T, 3)

    # Transform global_orient: convert axis-angle → matrix, premultiply R_y2z
    from scipy.spatial.transform import Rotation as R_scipy
    R_go  = R_scipy.from_rotvec(go).as_matrix()      # (T, 3, 3)
    R_go_zup = R_y2z @ R_go                           # broadcast (T, 3, 3)
    go_zup = R_scipy.from_matrix(R_go_zup).as_rotvec()  # (T, 3)
    # ──────────────────────────────────────────────────────────────────────────

    # AMASS poses: (T, 156)
    #   [0:3]    global_orient  (Z-up)
    #   [3:66]   body joints 1-21 (parent-relative, unchanged by world coord flip)
    #   [66:111] left-hand joints (zeros)
    #   [111:156] right-hand joints (zeros)
    poses = np.zeros((T, 156), dtype=np.float64)
    poses[:, :3]   = go_zup                       # root orientation (Z-up)
    poses[:, 3:66] = bp[:, :21].reshape(T, 63)   # first 21 body joints (unchanged)

    # betas: pad to 16 with zeros
    betas16 = np.zeros(16, dtype=np.float64)
    betas16[:len(bt)] = bt

    mocap_framerate = float(1.0 / frame_time) if frame_time > 0 else 30.0

    np.savez_compressed(
        out_path,
        poses=poses,
        trans=tr_zup,
        betas=betas16,
        dmpls=np.zeros((T, 8), dtype=np.float64),
        gender=np.array("neutral"),
        mocap_framerate=np.float64(mocap_framerate),
        # Extra metadata (not in standard AMASS, but harmless)
        input_bvh=np.array(str(input_bvh)),
        source_shape=np.array(str(shape_path)),
    )
    print(f"Saved motion params (AMASS format): {out_path}")


def load_label_font(size: int) -> ImageFont.ImageFont:
    for font_name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def add_side_by_side_labels(frame: np.ndarray, left_label: str, right_label: str) -> np.ndarray:
    # Convert to RGBA so we can composite a semi-transparent overlay.
    image = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = image.size
    font = load_label_font(max(20, height // 14))
    half_width = width // 2

    def draw_label(x: int, text: str) -> None:
        y = 12
        bbox = draw.textbbox((x, y), text, font=font)
        pad = 6
        rect = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
        # Draw text with a thin white shadow for readability, then black text on top.
        draw.text((x + 1, y + 1), text, fill=(255, 255, 255, 180), font=font)
        draw.text((x, y), text, fill=(0, 0, 0, 230), font=font)

    draw_label(12, left_label)
    draw_label(half_width + 12, right_label)
    composited = Image.alpha_composite(image, overlay).convert("RGB")
    return np.asarray(composited)


def _cam_from_dir(
    verts0: np.ndarray,
    view_dir: np.ndarray,
    up: np.ndarray,
    cam_dist_scale: float = 6.0,
) -> np.ndarray:
    """Compute a camera pose looking at the mesh from a given world direction."""
    vmin = verts0.min(0)
    vmax = verts0.max(0)
    center = (vmin + vmax) * 0.5
    extent = float(np.linalg.norm(vmax - vmin)) + 1e-6
    dist = max(extent * cam_dist_scale, 0.1)
    eye = center + np.asarray(view_dir, dtype=np.float32) * dist
    return look_at(eye, center, np.asarray(up, dtype=np.float32))


# (label, view_direction, up_vector)
_VIEWS = [
    ("front", np.array([0., 0., 1.]), np.array([0., 1., 0.])),
    ("side",  np.array([1., 0., 0.]), np.array([0., 1., 0.])),
    ("top",   np.array([0., 1., 0.]), np.array([0., 0., 1.])),
]


def _make_ground_plane_pyrender_mesh(pyrender_mod, y_level: float,
                                     size: float = 4.0, grid_n: int = 20):
    """Build a checkerboard ground-plane pyrender.Mesh at the given Y level.

    Each grid cell is an independent quad (non-shared vertices) so we can
    assign alternating light / dark grey colours per cell.
    """
    cell = size / grid_n
    half = size / 2.0

    verts, faces, colors = [], [], []
    vi = 0
    for i in range(grid_n):
        for j in range(grid_n):
            x0, x1 = -half + j * cell, -half + (j + 1) * cell
            z0, z1 = -half + i * cell, -half + (i + 1) * cell
            # 4 corners (Y is up)
            quad = np.array([[x0, y_level, z0],
                              [x1, y_level, z0],
                              [x1, y_level, z1],
                              [x0, y_level, z1]], dtype=np.float32)
            verts.append(quad)
            faces.append([vi, vi + 1, vi + 2])
            faces.append([vi, vi + 2, vi + 3])
            vi += 4
            c = [0.82, 0.82, 0.82, 1.0] if (i + j) % 2 == 0 else [0.62, 0.62, 0.62, 1.0]
            colors.extend([c] * 4)

    verts = np.concatenate(verts, axis=0)          # (V, 3)
    faces = np.array(faces, dtype=np.int32)         # (F, 3)
    colors = np.array(colors, dtype=np.float32)     # (V, 4)
    normals = np.zeros_like(verts)
    normals[:, 1] = 1.0                             # all face up (+Y)

    material = pyrender_mod.MetallicRoughnessMaterial(
        metallicFactor=0.0, roughnessFactor=0.9,
        baseColorFactor=[1.0, 1.0, 1.0, 1.0], doubleSided=True,
    )
    prim = pyrender_mod.Primitive(
        positions=verts, normals=normals, indices=faces,
        color_0=colors, material=material, mode=4,
    )
    return pyrender_mod.Mesh(primitives=[prim])


def _label_overlay_view(
    img: np.ndarray, view_name: str, mpjpe_mm: float
) -> np.ndarray:
    """Stamp view name + current MPJPE value onto an overlay frame (transparent bg)."""
    pil_img = Image.fromarray(img)
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = load_label_font(18)
    text = f"{view_name}  |  MPJPE: {mpjpe_mm:.1f} mm"
    x, y = 8, 6
    draw.text((x + 1, y + 1), text, fill=(255, 255, 255, 180), font=font)
    draw.text((x, y), text, fill=(30, 30, 30, 230), font=font)
    return np.array(Image.alpha_composite(pil_img.convert("RGBA"), overlay).convert("RGB"))


def _draw_error_chart(
    error_sequences: Dict[str, np.ndarray],
    current_frame: int,
    width: int,
    height: int,
    colors: Optional[Dict[str, Tuple[int, int, int]]] = None,
    model_legend: Optional[List[Tuple[str, Tuple[int, int, int]]]] = None,
) -> np.ndarray:
    """Draw a multi-series error time-chart using PIL.  Returns (height, width, 3) uint8.

    Args:
        model_legend: optional list of (label, rgb_color) to show as a mesh-color legend
                      at the top of the panel, e.g. [("SOMA", (250,166,38)), ("SMPL", (38,89,242))]
    """
    palette = [(220, 60, 60), (60, 120, 220), (60, 180, 60), (180, 60, 180)]
    if colors is None:
        colors = {k: palette[i % len(palette)] for i, k in enumerate(error_sequences)}

    img = Image.new("RGB", (width, height), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)

    font = load_label_font(11)
    font_title = load_label_font(13)

    # ── Model legend block (top of panel) ──────────────────────────────────
    model_legend_h = 0
    if model_legend:
        model_legend_h = 12 + len(model_legend) * 22 + 8  # top-padding + rows + bottom-margin
        draw.rectangle([0, 0, width, model_legend_h], fill=(248, 248, 248))
        draw.text((8, 5), "Mesh Legend", fill=(60, 60, 60), font=font_title)
        for idx, (name, col) in enumerate(model_legend):
            row_y = 20 + idx * 22
            # Filled square swatch
            draw.rectangle([10, row_y, 26, row_y + 14], fill=col, outline=(100, 100, 100))
            draw.text((32, row_y + 1), name, fill=(30, 30, 30), font=font_title)
        # Divider
        draw.line([(0, model_legend_h - 2), (width, model_legend_h - 2)], fill=(200, 200, 200), width=1)

    pad_l, pad_r = 52, 12
    pad_t = model_legend_h + 14
    pad_b = 26
    cx0, cy0 = pad_l, pad_t
    cx1, cy1 = width - pad_r, height - pad_b
    cw, ch = cx1 - cx0, max(cy1 - cy0, 10)

    draw.rectangle([cx0, cy0, cx1, cy1], fill=(255, 255, 255), outline=(180, 180, 180))

    all_vals = np.concatenate([v for v in error_sequences.values()])
    y_max = max(float(np.percentile(all_vals, 98)), 1.0)
    y_max = math.ceil(y_max / 10) * 10  # round up to nearest 10 mm

    T = max(len(v) for v in error_sequences.values())

    def to_xy(t: int, val: float) -> Tuple[int, int]:
        x = cx0 + int(t / max(T - 1, 1) * cw)
        y = cy1 - int(val / y_max * ch)
        return x, max(cy0, min(cy1, y))

    # Y-axis grid + labels
    n_ticks = min(5, int(y_max // 10))
    tick_step = max(10, int(y_max // max(n_ticks, 1)))
    for mm in range(0, int(y_max) + 1, tick_step):
        _, ty = to_xy(0, mm)
        draw.line([(cx0, ty), (cx1, ty)], fill=(210, 210, 210), width=1)
        draw.text((2, ty - 7), f"{mm}", fill=(100, 100, 100), font=font)

    # Each error series
    legend_y = cy0 + 2
    for label, vals in error_sequences.items():
        col = colors[label]
        pts = [to_xy(t, float(vals[t])) for t in range(len(vals))]
        for i in range(len(pts) - 1):
            draw.line([pts[i], pts[i + 1]], fill=col, width=2)
        if current_frame < len(vals):
            cx_, cy_ = pts[current_frame]
            draw.ellipse([cx_ - 4, cy_ - 4, cx_ + 4, cy_ + 4], fill=col)
            draw.text((cx_ + 6, cy_ - 8), f"{vals[current_frame]:.1f}", fill=col, font=font)
        # Error legend swatch
        draw.rectangle([cx0 + 4, legend_y, cx0 + 16, legend_y + 10], fill=col)
        draw.text((cx0 + 20, legend_y - 1), label, fill=(60, 60, 60), font=font)
        legend_y += 14

    # Current-frame vertical marker
    if 0 <= current_frame < T:
        fx, _ = to_xy(current_frame, 0)
        draw.line([(fx, cy0), (fx, cy1)], fill=(120, 120, 120), width=1)

    # X-axis labels
    draw.text((cx0, cy1 + 3), "0", fill=(100, 100, 100), font=font)
    draw.text((cx1 - 14, cy1 + 3), f"{T}", fill=(100, 100, 100), font=font)
    draw.text((width // 2 - 40, cy1 + 3), "Joint Pos Err (mm)", fill=(80, 80, 80), font=font)

    return np.array(img)


def render_overlay_video(
    out_path: Path,
    soma_vertices: np.ndarray,   # (T, V_soma, 3) metres
    soma_faces: np.ndarray,
    smpl_vertices: np.ndarray,   # (T, V_smpl, 3) metres
    smpl_faces: np.ndarray,
    *,
    error_metrics: Dict[str, np.ndarray],
    soma_alpha: float = 0.65,
    smpl_alpha: float = 0.65,
    image_size: int = 640,
    fps: int = 30,
) -> None:
    """Render a 3-view overlay video: SOMA (orange) + SMPL (blue) in the same scene.

    Both meshes share the same coordinate frame (centred on SOMA frame-0 centroid).
    Each mesh is rendered separately on a white background and composited with
    per-pixel alpha blending:
      - Only SOMA pixel  →  soma_alpha × soma  + (1-soma_alpha) × white
      - Only SMPL pixel  →  smpl_alpha × smpl  + (1-smpl_alpha) × white
      - Overlapping      →  0.5 × soma  +  0.5 × smpl
    An error chart panel (MPJPE / Root Err / Pelvis ΔY) is appended below.
    """
    # Align both models to SOMA frame-0 centroid (shared world frame).
    offset = soma_vertices[0].mean(axis=0, keepdims=True)
    soma_v = soma_vertices - offset
    smpl_v = smpl_vertices - offset

    soma_ground_y = float(soma_v[0][:, 1].min())
    smpl_ground_y = float(smpl_v[0][:, 1].min())
    combined_ground_y = min(soma_ground_y, smpl_ground_y)

    # Shared cameras derived from the combined frame-0 bounding box.
    all_verts0 = np.concatenate([soma_v[0], smpl_v[0]], axis=0)
    shared_cams = [_cam_from_dir(all_verts0, vdir, up) for _, vdir, up in _VIEWS]

    light = np.array([0.0, -0.5, -1.0], dtype=np.float32)
    renderer = MeshRenderer(image_size=image_size, light_intensity=5)

    ground_mesh = _make_ground_plane_pyrender_mesh(
        renderer.pyrender, combined_ground_y, size=5.0, grid_n=20
    )

    render_kw = dict(light_dir=light, metallic=0.0, roughness=0.5,
                     base_color_factor=[0.9, 0.9, 0.9, 1.0])
    bg = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    THRESH = 240.0  # pixel value below which we consider it foreground (not white bg)

    err_seqs = {
        "MPJPE":      error_metrics["mpjpe_mm"],
        "Root Err":   error_metrics["root_err_mm"],
        "Pelvis ΔY":  error_metrics["pelvis_height_err_mm"],
        "Chamfer":    error_metrics["chamfer_mm"],
    }
    err_colors = {
        "MPJPE":     (220, 60, 60),
        "Root Err":  (60, 120, 220),
        "Pelvis ΔY": (60, 180, 60),
        "Chamfer":   (160, 60, 200),
    }
    # Color swatches for each mesh model (BGR→PIL-RGB order)
    model_legend = [
        ("SOMA  (orange)", (250, 166, 38)),
        ("SMPL  (blue)",   (38,  89, 242)),
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out_path), fps=fps)

    T = len(soma_vertices)
    for t in range(T):
        panels = []  # Will hold each view as (H, W, 3)
        for vi, (vname, _, _) in enumerate(_VIEWS):
            cam = shared_cams[vi]

            # ── SOMA (orange) on white bg ────────────────────────────────────
            renderer.setup_mesh(faces=soma_faces, mesh_color=(0.98, 0.65, 0.15, 1.0),
                                 cam_pose=cam, **render_kw)
            gn = renderer.scene.add(ground_mesh)
            img_s = renderer.render_frame(soma_v[t]).astype(np.float32)
            renderer.scene.remove_node(gn)

            # ── SMPL (blue) on white bg ──────────────────────────────────────
            renderer.setup_mesh(faces=smpl_faces, mesh_color=(0.15, 0.35, 0.95, 1.0),
                                 cam_pose=cam, **render_kw)
            gn = renderer.scene.add(ground_mesh)
            img_sm = renderer.render_frame(smpl_v[t]).astype(np.float32)
            renderer.scene.remove_node(gn)

            # ── Alpha composite ──────────────────────────────────────────────
            mask_s  = (img_s  < THRESH).any(axis=-1)   # foreground in SOMA render
            mask_sm = (img_sm < THRESH).any(axis=-1)   # foreground in SMPL render

            overlay = np.full_like(img_s, 255.0)
            only_s  = mask_s  & ~mask_sm
            only_sm = ~mask_s & mask_sm
            both    = mask_s  & mask_sm
            overlay[only_s]  = soma_alpha * img_s[only_s]  + (1 - soma_alpha) * bg
            overlay[only_sm] = smpl_alpha * img_sm[only_sm] + (1 - smpl_alpha) * bg
            overlay[both]    = 0.5 * img_s[both]  + 0.5 * img_sm[both]
            overlay = np.clip(overlay, 0, 255).astype(np.uint8)

            # Stamp view-name + per-frame MPJPE label
            mpjpe_t = float(error_metrics["mpjpe_mm"][min(t, len(error_metrics["mpjpe_mm"]) - 1)])
            overlay = _label_overlay_view(overlay, vname, mpjpe_t)
            panels.append(overlay)

        # ── Layout: [Front | Side | Top] [Error Chart]  (all same height = image_size)
        row = np.concatenate(panels, axis=1)          # (H, 3*W, 3)
        chart = _draw_error_chart(
            err_seqs, t, image_size, image_size,      # chart same height as each view
            colors=err_colors, model_legend=model_legend,
        )
        frame_img = np.concatenate([row, chart], axis=1)   # (H, 4*W, 3)

        writer.append_data(frame_img[..., ::-1])

    writer.close()
    renderer.delete()
    print(f"Saved overlay video : {out_path}")


def render_multiview_video(
    out_path: Path,
    soma_vertices: np.ndarray,
    soma_faces: np.ndarray,
    smpl_vertices: np.ndarray,
    smpl_faces: np.ndarray,
    *,
    image_size: int,
    fps: int,
) -> None:
    """Render a 3-view (front / side / top) × 2-mesh (SOMA / SMPL) comparison video.

    Each video frame is a 3-row × 2-column grid:
      row 0: front view  — SOMA | SMPL
      row 1: side  view  — SOMA | SMPL
      row 2: top   view  — SOMA | SMPL
    """
    # Subtract the frame-0 centroid from all frames so the character stays
    # centred relative to the fixed camera.  Using a constant offset (not
    # per-frame) preserves the motion trajectory.
    soma_centroid0 = soma_vertices[0].mean(axis=0, keepdims=True)
    smpl_centroid0 = smpl_vertices[0].mean(axis=0, keepdims=True)
    soma_vertices = soma_vertices - soma_centroid0
    smpl_vertices = smpl_vertices - smpl_centroid0

    # Ground Y = lowest vertex of each mesh at frame 0 (after centroid subtraction).
    soma_ground_y = float(soma_vertices[0][:, 1].min())
    smpl_ground_y = float(smpl_vertices[0][:, 1].min())

    light = np.array([0., -0.5, -1.], dtype=np.float32)

    # Pre-compute 3 cameras per mesh from the first frame (fixed for all frames).
    soma_cams = [_cam_from_dir(soma_vertices[0], vdir, up) for _, vdir, up in _VIEWS]
    smpl_cams = [_cam_from_dir(smpl_vertices[0], vdir, up) for _, vdir, up in _VIEWS]

    renderer = MeshRenderer(image_size=image_size, light_intensity=5)

    # Build persistent ground plane meshes (one per model, swapped each render).
    soma_ground_mesh = _make_ground_plane_pyrender_mesh(
        renderer.pyrender, soma_ground_y, size=5.0, grid_n=20)
    smpl_ground_mesh = _make_ground_plane_pyrender_mesh(
        renderer.pyrender, smpl_ground_y, size=5.0, grid_n=20)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out_path), fps=fps)

    render_kw_base = dict(light_dir=light, metallic=0.0, roughness=0.5,
                          base_color_factor=[0.9, 0.9, 0.9, 1.0])

    for t in range(len(soma_vertices)):
        rows = []
        for vi, (vname, _, _) in enumerate(_VIEWS):
            # ── SOMA render ──────────────────────────────────────────────────
            renderer.setup_mesh(faces=soma_faces, mesh_color=(0.98, 0.65, 0.15, 1.0),
                                cam_pose=soma_cams[vi], **render_kw_base)
            soma_gnd_node = renderer.scene.add(soma_ground_mesh)
            img_soma = renderer.render_frame(soma_vertices[t])
            renderer.scene.remove_node(soma_gnd_node)

            # ── SMPL render ──────────────────────────────────────────────────
            renderer.setup_mesh(faces=smpl_faces, mesh_color=(0.15, 0.35, 0.95, 1.0),
                                cam_pose=smpl_cams[vi], **render_kw_base)
            smpl_gnd_node = renderer.scene.add(smpl_ground_mesh)
            img_smpl = renderer.render_frame(smpl_vertices[t])
            renderer.scene.remove_node(smpl_gnd_node)

            row = np.concatenate([img_soma, img_smpl], axis=1)
            row = add_side_by_side_labels(row, f"SOMA  [{vname}]", f"SMPL  [{vname}]")
            rows.append(row)

        frame = np.concatenate(rows, axis=0)
        writer.append_data(frame[..., ::-1])

    writer.close()
    renderer.delete()
    print(f"Saved multi-view video: {out_path}  (3 views × SOMA|SMPL)")


def main() -> None:
    args = parse_args()
    set_pyopengl_platform(default_pyopengl_platform())

    device = choose_device(args.device)
    data_root = Path(args.data_root)
    input_bvh = Path(args.input_bvh)
    shape_path = infer_shape_path(input_bvh, args.shape_mode, args.source_shape)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_bvh.exists():
        raise FileNotFoundError(f"Input BVH not found: {input_bvh}")
    if not shape_path.exists():
        raise FileNotFoundError(f"Source shape file not found: {shape_path}")

    print(f"Using device: {device}")
    print(f"Input BVH: {input_bvh}")
    print(f"Source shape: {shape_path}")

    bvh = parse_bvh(input_bvh)
    local_rot, local_trans = bvh_to_pose_tensors(
        bvh,
        device=device,
        subsample=args.subsample,
        max_frames=args.max_frames,
    )
    if bvh.joint_names[0] != "Root" or bvh.joint_names[1] != "Hips":
        raise ValueError(
            "Expected BONES-SEED SOMA BVH ordering with joints ['Root', 'Hips', ...]."
        )

    root_motion = local_trans[:, 0].abs().max().item()
    if root_motion > 1e-5:
        print(
            f"Warning: BVH Root carries non-zero translation (max {root_motion:.6f} m); "
            "this script currently uses only Hips translation for output transl."
        )

    # Drop Root (index 0): SOMA BVH Root is always identity (all-zero channels).
    # We work with the 77-joint sub-array starting at Hips.
    soma_pose_mat = local_rot[:, 1:]   # (T, 77, 3, 3) — BVH absolute-local rotations

    # SOMA BVH convention: Hips has absolute-world-position channels.
    # bvh_to_pose_tensors initialises translations with bvh.offsets and then
    # ADDS the channel values, so local_trans[:, 1] = T-pose-offset + world-pos.
    # We must subtract the T-pose offset to recover the true world position.
    hips_offset_m = torch.tensor(
        bvh.offsets[1], dtype=torch.float32, device=device
    ) * Unit.CENTIMETERS.meters_per_unit
    soma_transl = local_trans[:, 1].to(device) - hips_offset_m  # (T, 3) true Hips world pos (m)

    # Build source (SOMA) parent_ids for the 77-joint sub-array (Hips = root, idx 0).
    # bvh.parent_ids uses full BVH indices (Root=0, Hips=1, ...).
    # After dropping Root: new_idx = old_idx - 1, and Hips parent maps to itself (0).
    source_parent_ids = [0]  # Hips is root in sub-array
    for parent in bvh.parent_ids[2:]:
        source_parent_ids.append(parent - 1)

    source_identity, source_scale = load_seed_shape_npz(shape_path, device=device)
    soma = SOMALayer(
        data_root=data_root,
        low_lod=True,
        device=device,
        identity_model_type="mhr",
        mode="dense",
        output_unit=Unit.METERS,
    )
    soma.prepare_identity(source_identity, source_scale)

    smpl_model_path = args.smpl_model_path
    if smpl_model_path is None:
        default_pkl = data_root / "SMPL" / "SMPL_NEUTRAL.pkl"
        default_npz = data_root / "SMPL" / "SMPL_NEUTRAL.npz"
        smpl_model_path = default_pkl if default_pkl.exists() else default_npz
    smpl_model_path = Path(smpl_model_path)
    if not smpl_model_path.exists():
        raise FileNotFoundError(f"SMPL model not found: {smpl_model_path}")

    smpl_model = smplx.create(
        model_type="smpl",
        model_path=smpl_model_path,
        ext=smpl_model_path.suffix[1:],
        use_pca=False,
        flat_hand_mean=True,
    ).to(device)

    betas = torch.full(
        (1, smpl_model.num_betas),
        float(args.fixed_beta),
        device=device,
        dtype=torch.float32,
    )

    # SOMA output_unit is meters; bvh_to_pose_tensors already applied unit_scale=0.01
    # so soma_transl is already in metres — no further scaling needed.
    soma_tpose_orient = soma._t_pose_orient[1:].to(device=device, dtype=torch.float32)
    soma_tpose_orient_pT = soma._t_pose_orient_parent_T[1:].to(device=device, dtype=torch.float32)

    # Compute SMPL rest pelvis for translation correction.
    # SMPL transl[t] = soma_hips_world_m[t] - J_smpl_pelvis_rest
    smpl_rest_joints = compute_smpl_rest_joints(smpl_model, betas)
    smpl_rest_pelvis = smpl_rest_joints[0]
    print(f"SMPL pelvis rest Y (J_regressor): {float(smpl_rest_pelvis[1]):.4f} m")

    smpl_motion = build_smpl_motion(
        soma_joint_names=bvh.joint_names[1:],
        soma_bvh_rot=soma_pose_mat,
        soma_tpose_orient=soma_tpose_orient,
        soma_tpose_orient_parent_T=soma_tpose_orient_pT,
        soma_parent_ids=source_parent_ids,
        hips_translation=soma_transl,
        smpl_parent_ids=smpl_model.parents.tolist(),
        smpl_rest_pelvis=smpl_rest_pelvis,
    )

    # Floor alignment: adjust Y so SMPL lowest vertex matches SOMA at frame 0.
    if not args.no_floor_align:
        floor_dy = compute_floor_correction_from_mesh(
            soma, soma_pose_mat, soma_transl,
            smpl_model,
            smpl_motion["body_pose"],
            smpl_motion["global_orient"],
            smpl_motion["transl"],
            betas,
        )
        print(f"Floor alignment Δy = {floor_dy:+.4f} m")
        smpl_motion["transl"][:, 1] += floor_dy

    stem = input_bvh.stem
    motion_npz = output_dir / f"{stem}_smpl_params.npz"
    save_motion_npz(
        motion_npz,
        smpl_motion["body_pose"],
        smpl_motion["global_orient"],
        smpl_motion["transl"],
        betas,
        frame_time=bvh.frame_time * max(1, args.subsample),
        input_bvh=input_bvh,
        shape_path=shape_path,
    )

    if args.no_render:
        return

    print("Forwarding source SOMA mesh...")
    soma_vertices = forward_soma_mesh(soma, soma_pose_mat, soma_transl, args.batch_size)
    # SOMA output_unit=METERS → vertices in metres; use as-is.
    soma_verts_np = soma_vertices.numpy()

    print("Forwarding output SMPL mesh...")
    smpl_vertices = forward_smpl_mesh(
        smpl_model,
        smpl_motion["body_pose"],
        smpl_motion["global_orient"],
        smpl_motion["transl"],
        betas,
        args.batch_size,
    )
    # SMPL vertices are also in metres.
    smpl_verts_np = smpl_vertices.numpy()

    video_path = output_dir / f"{stem}_compare.mp4"
    fps = max(1, int(round(1.0 / (bvh.frame_time * max(1, args.subsample)))))
    render_multiview_video(
        video_path,
        soma_verts_np,
        soma.faces.cpu().numpy(),
        smpl_verts_np,
        smpl_model.faces,
        image_size=args.image_size,
        fps=fps,
    )

    # ── Overlay + error-metric video ─────────────────────────────────────────
    print("Computing per-frame joint position errors...")

    # SOMA FK world joint positions via standard BVH FK (raw absolute-local rotations).
    # Must use soma_pose_mat (not the T-pose-relative soma_world_rot) so the
    # accumulated world rotation correctly orients each bone offset vector.
    unit_scale = Unit.CENTIMETERS.meters_per_unit
    soma_offsets_m = bvh.offsets[1:] * unit_scale         # (77, 3) in metres
    soma_world_pos = fk_world_positions(
        soma_pose_mat,                    # (T, 77, 3, 3) raw BVH absolute-local rotations
        soma_offsets_m,
        source_parent_ids,
        soma_transl.cpu().numpy(),        # (T, 3) in metres
    )  # (T, 77, 3)

    # SMPL kinematic joint positions from vertices via J_regressor
    J_reg = smpl_model.J_regressor.cpu().numpy()          # (24, V_smpl)
    smpl_joint_pos = np.einsum("jv,tvd->tjd", J_reg, smpl_verts_np)  # (T, 24, 3)

    error_metrics = compute_per_frame_errors(
        soma_world_pos,
        bvh.joint_names[1:],
        smpl_joint_pos,
    )

    # Chamfer distance: root-aligned bidirectional mesh surface error
    # soma_world_pos[:, 0] = Hips world pos;  smpl_joint_pos[:, 0] = Pelvis world pos
    print("  Computing Chamfer distance (mesh surface error)...")
    chamfer_mm = compute_chamfer_distance(
        soma_verts_np,
        smpl_verts_np,
        soma_world_pos[:, 0],   # SOMA Hips
        smpl_joint_pos[:, 0],   # SMPL Pelvis
    )
    error_metrics["chamfer_mm"] = chamfer_mm

    print(f"  Mean MPJPE           : {error_metrics['mpjpe_mm'].mean():.1f} mm")
    print(f"  Mean root error      : {error_metrics['root_err_mm'].mean():.1f} mm")
    print(f"  Mean pelvis ΔY       : {error_metrics['pelvis_height_err_mm'].mean():.1f} mm")
    print(f"  Mean Chamfer dist    : {chamfer_mm.mean():.1f} mm")

    overlay_path = output_dir / f"{stem}_overlay.mp4"
    render_overlay_video(
        overlay_path,
        soma_verts_np,
        soma.faces.cpu().numpy(),
        smpl_verts_np,
        smpl_model.faces,
        error_metrics=error_metrics,
        image_size=args.image_size,
        fps=fps,
    )


if __name__ == "__main__":
    main()
