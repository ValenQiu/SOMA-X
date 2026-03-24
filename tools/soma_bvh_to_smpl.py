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
        default="proportional",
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

    dataset_root = input_bvh.parent.parent if input_bvh.parent.name.isdigit() else input_bvh.parent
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
        "global_orient": global_orient,
        "body_pose": body_pose,
        "global_orient_mat": global_orient_mat,
        "body_pose_mat": body_pose_mat,
        "transl": transl,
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


if __name__ == "__main__":
    main()
