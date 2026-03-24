#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Render a side-by-side comparison of static SOMA and SMPL skeletons.

Defaults:
- SOMA skeleton: `assets/SOMA_neutral.npz` using `t_pose_world`
- SMPL skeleton: `assets/SMPL/SMPL_NEUTRAL.pkl` (or `.npz`) with zero pose

The output is a side-by-side comparison image. By default it includes
three views stacked vertically:
- front
- side
- top

Within each view:
- left panel: SOMA
- right panel: SMPL

SOMA shows all joints by default, while the body joints that map to SMPL
are highlighted and connected to their SMPL counterparts with dashed lines.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import smplx
import torch
from PIL import Image, ImageDraw, ImageFont
from smplx.lbs import vertices2joints

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from tools.soma_bvh_to_smpl import (  # noqa: E402
    SMPL_KINEMATIC_JOINTS,
    SOMA_TO_SMPL_BODY,
    compute_rest_positions_from_offsets,
    parse_bvh,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare static SOMA and SMPL skeletons.")
    parser.add_argument(
        "--soma-rig",
        default=str(repo_root / "assets" / "SOMA_neutral.npz"),
        help="Path to SOMA static rig definition (.npz or .bvh).",
    )
    parser.add_argument(
        "--soma-pose-key",
        choices=("t_pose_world", "bind_pose_world"),
        default="t_pose_world",
        help="Pose key used when `--soma-rig` is a SOMA .npz asset.",
    )
    parser.add_argument(
        "--smpl-model-path",
        default=None,
        help="Path to `SMPL_NEUTRAL.pkl`/`.npz`. Defaults to assets/SMPL/SMPL_NEUTRAL.*",
    )
    parser.add_argument(
        "--smpl-beta",
        type=float,
        default=0.0,
        help="Scalar value used for all SMPL beta coefficients (default: 0.0).",
    )
    parser.add_argument(
        "--soma-subset",
        choices=("body", "full"),
        default="full",
        help="Draw only the SOMA body subset corresponding to SMPL, or the full SOMA rig.",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        choices=("front", "side", "top"),
        default=("front", "side", "top"),
        help="One or more 2D projection views for the comparison (default: front side top).",
    )
    parser.add_argument(
        "--image-width",
        type=int,
        default=1600,
        help="Output image width in pixels.",
    )
    parser.add_argument(
        "--image-height",
        type=int,
        default=900,
        help="Output image height in pixels.",
    )
    parser.add_argument(
        "--output",
        default=str(repo_root / "out" / "static_skeleton_compare.png"),
        help="Output image path.",
    )
    return parser.parse_args()


def load_font(size: int) -> ImageFont.ImageFont:
    for font_name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def load_soma_skeleton(path: Path, pose_key: str) -> Tuple[List[str], List[int], np.ndarray]:
    if path.suffix.lower() == ".npz":
        data = np.load(path, allow_pickle=False)
        joint_names = data["joint_names"].tolist()
        parent_ids = data["joint_parent_ids"].tolist()
        positions = data[pose_key][:, :3, 3].astype(np.float32)
        return joint_names, parent_ids, positions

    if path.suffix.lower() == ".bvh":
        bvh = parse_bvh(path)
        positions = compute_rest_positions_from_offsets(
            bvh.parent_ids, bvh.offsets, device="cpu"
        ).cpu().numpy()
        return bvh.joint_names, bvh.parent_ids, positions

    raise ValueError(f"Unsupported SOMA rig file: {path}")


def default_smpl_model_path() -> Path:
    pkl = repo_root / "assets" / "SMPL" / "SMPL_NEUTRAL.pkl"
    npz = repo_root / "assets" / "SMPL" / "SMPL_NEUTRAL.npz"
    return pkl if pkl.exists() else npz


def load_smpl_skeleton(path: Path, beta_scalar: float) -> Tuple[List[str], List[int], np.ndarray]:
    model = smplx.create(
        model_type="smpl",
        model_path=path,
        ext=path.suffix[1:],
        use_pca=False,
        flat_hand_mean=True,
    )
    betas = torch.full((1, model.num_betas), float(beta_scalar), dtype=torch.float32)
    with torch.no_grad():
        blend_shape = torch.einsum("bl,mkl->bmk", [betas, model.shapedirs])
        v_shaped = model.v_template.unsqueeze(0) + blend_shape
        joints = vertices2joints(model.J_regressor, v_shaped)
    positions = joints[0, : len(SMPL_KINEMATIC_JOINTS)].cpu().numpy().astype(np.float32)
    # SMPL joints are in meters, while the SOMA rig assets used here are in centimeters.
    positions = positions * 100.0
    parent_ids = model.parents.tolist()[: len(SMPL_KINEMATIC_JOINTS)]
    return SMPL_KINEMATIC_JOINTS, parent_ids, positions


def subset_skeleton(
    names: Sequence[str],
    parents: Sequence[int],
    positions: np.ndarray,
    subset_names: Sequence[str],
) -> Tuple[List[str], List[int], np.ndarray]:
    idx_map = {name: i for i, name in enumerate(names)}
    subset_indices = [idx_map[name] for name in subset_names]
    old_to_new = {old: new for new, old in enumerate(subset_indices)}

    new_parents: List[int] = []
    for old_idx in subset_indices:
        parent = parents[old_idx]
        while parent != old_idx and parent not in old_to_new:
            next_parent = parents[parent]
            if next_parent == parent:
                parent = old_idx
                break
            parent = parents[parent]
        new_parents.append(old_to_new[parent] if parent in old_to_new else old_to_new[old_idx])

    return list(subset_names), new_parents, positions[subset_indices]


def project_points(points: np.ndarray, view: str) -> np.ndarray:
    if view == "front":
        return points[:, [0, 1]]
    if view == "side":
        return points[:, [2, 1]]
    if view == "top":
        return points[:, [0, 2]]
    raise ValueError(f"Unsupported view: {view}")


def normalize_points_for_view(points_2d: np.ndarray, view: str, anchor_idx: int = 0) -> np.ndarray:
    anchor = points_2d[anchor_idx : anchor_idx + 1]
    normalized = points_2d - anchor
    if view in ("front", "side"):
        normalized[:, 1] -= normalized[:, 1].min()
    return normalized


def compute_reference_scale(ref_points: np.ndarray, panel_width: int, panel_height: int, view: str) -> float:
    span_x = max(np.max(np.abs(ref_points[:, 0])), 1e-6)
    if view in ("front", "side"):
        span_y = max(ref_points[:, 1].max(), 1e-6)
        denom = max(span_x / max(panel_width * 0.34, 1), span_y / max(panel_height * 0.58, 1), 1e-6)
    else:
        span_y = max(np.max(np.abs(ref_points[:, 1])), 1e-6)
        denom = max(span_x / max(panel_width * 0.34, 1), span_y / max(panel_height * 0.34, 1), 1e-6)
    return 1.0 / denom


def fit_to_panel(
    points_2d: np.ndarray,
    panel_width: int,
    panel_height: int,
    scale: float,
    *,
    view: str,
) -> np.ndarray:
    projected = points_2d * scale
    projected[:, 0] += panel_width / 2
    if view in ("front", "side"):
        projected[:, 1] = panel_height * 0.86 - projected[:, 1]
    else:
        projected[:, 1] = panel_height / 2 - projected[:, 1]
    return projected


def draw_skeleton(
    draw: ImageDraw.ImageDraw,
    points: np.ndarray,
    parents: Sequence[int],
    color: Tuple[int, int, int],
    joint_radius: int,
    line_width: int,
    active_mask: Sequence[bool] | None = None,
) -> None:
    for idx, parent in enumerate(parents):
        if parent < 0:  # Skip root nodes (parent == -1)
            continue
        if idx == parent:
            continue
        if active_mask is not None and not (active_mask[idx] and active_mask[parent]):
            continue
        draw.line(
            [tuple(points[parent]), tuple(points[idx])],
            fill=color,
            width=line_width,
        )
    for idx, (x, y) in enumerate(points):
        if active_mask is not None and not active_mask[idx]:
            continue
        draw.ellipse(
            (x - joint_radius, y - joint_radius, x + joint_radius, y + joint_radius),
            fill=color,
            outline=color,
        )


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    *,
    color: Tuple[int, int, int],
    width: int,
    dash: int = 10,
    gap: int = 8,
) -> None:
    p0 = np.asarray(p0, dtype=np.float32)
    p1 = np.asarray(p1, dtype=np.float32)
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return
    direction = vec / length
    cursor = 0.0
    while cursor < length:
        seg_end = min(cursor + dash, length)
        a = p0 + direction * cursor
        b = p0 + direction * seg_end
        draw.line([tuple(a), tuple(b)], fill=color, width=width)
        cursor += dash + gap


def draw_panel(
    image: Image.Image,
    soma_names: Sequence[str],
    soma_points: np.ndarray,
    soma_parents: Sequence[int],
    smpl_names: Sequence[str],
    smpl_points: np.ndarray,
    smpl_parents: Sequence[int],
    correspondences: Sequence[Tuple[int, int]],
    *,
    x_offset: int,
    y_offset: int,
    panel_width: int,
    panel_height: int,
    view: str,
    title_font: ImageFont.ImageFont,
    note_font: ImageFont.ImageFont,
) -> None:
    draw = ImageDraw.Draw(image)
    soma_proj = project_points(soma_points, view)
    smpl_proj = project_points(smpl_points, view)
    soma_norm = normalize_points_for_view(soma_proj, view, anchor_idx=0)
    smpl_norm = normalize_points_for_view(smpl_proj, view, anchor_idx=0)
    if view in ("front", "side"):
        soma_height = max(soma_norm[:, 1].max(), 1e-6)
        smpl_height = max(smpl_norm[:, 1].max(), 1e-6)
        smpl_norm = smpl_norm * (soma_height / smpl_height)
    reference_scale = compute_reference_scale(soma_norm, panel_width, panel_height, view)
    soma_xy = fit_to_panel(soma_norm, panel_width, panel_height, reference_scale, view=view)
    smpl_xy = fit_to_panel(smpl_norm, panel_width, panel_height, reference_scale, view=view)
    soma_xy[:, 0] += x_offset
    soma_xy[:, 1] += y_offset
    smpl_xy[:, 0] += x_offset + panel_width
    smpl_xy[:, 1] += y_offset

    draw.rectangle((x_offset + panel_width - 1, y_offset, x_offset + panel_width + 1, y_offset + panel_height), fill=(220, 220, 220))
    draw.text((x_offset + 30, y_offset + 24), "SOMA", fill=(0, 0, 0), font=title_font)
    draw.text((x_offset + panel_width + 30, y_offset + 24), "SMPL", fill=(0, 0, 0), font=title_font)
    draw.text((x_offset + 30, y_offset + panel_height - 48), f"View: {view}", fill=(80, 80, 80), font=note_font)

    joint_radius = max(4, panel_height // 120)
    line_width = max(3, panel_height // 220)

    soma_body_mask = [False] * len(soma_names)
    smpl_body_mask = [False] * len(smpl_names)
    for soma_idx, smpl_idx in correspondences:
        soma_body_mask[soma_idx] = True
        smpl_body_mask[smpl_idx] = True

    draw_skeleton(
        draw,
        soma_xy,
        soma_parents,
        color=(235, 205, 170),
        joint_radius=max(2, joint_radius - 1),
        line_width=max(1, line_width - 1),
    )
    draw_skeleton(
        draw,
        smpl_xy,
        smpl_parents,
        color=(180, 200, 240),
        joint_radius=max(2, joint_radius - 1),
        line_width=max(1, line_width - 1),
    )

    draw_skeleton(
        draw,
        soma_xy,
        soma_parents,
        color=(230, 150, 30),
        joint_radius=joint_radius,
        line_width=line_width,
        active_mask=soma_body_mask,
    )
    draw_skeleton(
        draw,
        smpl_xy,
        smpl_parents,
        color=(40, 100, 235),
        joint_radius=joint_radius,
        line_width=line_width,
        active_mask=smpl_body_mask,
    )

    for soma_idx, smpl_idx in correspondences:
        draw_dashed_line(
            draw,
            tuple(soma_xy[soma_idx]),
            tuple(smpl_xy[smpl_idx]),
            color=(150, 150, 150),
            width=max(1, line_width - 1),
        )

    # Draw SMPL joint indices
    index_font = load_font(max(12, panel_height // 50))
    overlay = Image.new("RGBA", image.size, (255, 255, 255, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    for idx in range(len(smpl_names)):
        x, y = smpl_xy[idx]
        text = str(idx)
        bbox = overlay_draw.textbbox((x + 6, y - 6), text, font=index_font)
        pad = 2
        rect = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
        overlay_draw.rounded_rectangle(rect, radius=3, fill=(255, 255, 255, 180))
        overlay_draw.text((x + 6, y - 6), text, fill=(20, 60, 150), font=index_font)
    image.alpha_composite(overlay)


def render_static_comparison(
    soma_names: Sequence[str],
    soma_points: np.ndarray,
    soma_parents: Sequence[int],
    smpl_names: Sequence[str],
    smpl_points: np.ndarray,
    smpl_parents: Sequence[int],
    correspondences: Sequence[Tuple[int, int]],
    *,
    output_path: Path,
    image_width: int,
    image_height: int,
    views: Sequence[str],
) -> None:
    panel_width = image_width // 2
    panel_height = image_height
    total_height = panel_height * len(views)

    image = Image.new("RGBA", (image_width, total_height), color=(255, 255, 255, 255))
    draw = ImageDraw.Draw(image)
    title_font = load_font(max(26, panel_height // 22))
    note_font = load_font(max(18, panel_height // 34))

    for row, view in enumerate(views):
        y_offset = row * panel_height
        if row > 0:
            draw.rectangle((0, y_offset - 1, image_width, y_offset + 1), fill=(220, 220, 220))
        draw_panel(
            image,
            soma_names,
            soma_points,
            soma_parents,
            smpl_names,
            smpl_points,
            smpl_parents,
            correspondences,
            x_offset=0,
            y_offset=y_offset,
            panel_width=panel_width,
            panel_height=panel_height,
            view=view,
            title_font=title_font,
            note_font=note_font,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path)
    print(f"Saved skeleton comparison: {output_path}")


def main() -> None:
    args = parse_args()
    soma_path = Path(args.soma_rig)
    smpl_path = Path(args.smpl_model_path) if args.smpl_model_path else default_smpl_model_path()

    if not soma_path.exists():
        raise FileNotFoundError(f"SOMA rig not found: {soma_path}")
    if not smpl_path.exists():
        raise FileNotFoundError(f"SMPL model not found: {smpl_path}")

    soma_names, soma_parents, soma_points = load_soma_skeleton(soma_path, args.soma_pose_key)
    smpl_names, smpl_parents, smpl_points = load_smpl_skeleton(smpl_path, args.smpl_beta)

    if args.soma_subset == "body":
        subset_names = [SOMA_TO_SMPL_BODY[name] for name in SMPL_KINEMATIC_JOINTS if SOMA_TO_SMPL_BODY[name] is not None]
        soma_names, soma_parents, soma_points = subset_skeleton(
            soma_names,
            soma_parents,
            soma_points,
            subset_names,
        )

    soma_name_to_idx = {name: idx for idx, name in enumerate(soma_names)}
    smpl_name_to_idx = {name: idx for idx, name in enumerate(smpl_names)}
    correspondences = []
    for smpl_name in SMPL_KINEMATIC_JOINTS:
        soma_name = SOMA_TO_SMPL_BODY[smpl_name]
        if soma_name is None:
            continue
        if soma_name in soma_name_to_idx and smpl_name in smpl_name_to_idx:
            correspondences.append((soma_name_to_idx[soma_name], smpl_name_to_idx[smpl_name]))

    render_static_comparison(
        soma_names,
        soma_points,
        soma_parents,
        smpl_names,
        smpl_points,
        smpl_parents,
        correspondences,
        output_path=Path(args.output),
        image_width=args.image_width,
        image_height=args.image_height,
        views=args.views,
    )

    print("\nDefault static skeleton definitions:")
    print(f"- SOMA: `{repo_root / 'assets' / 'SOMA_neutral.npz'}` (keys: `t_pose_world`, `bind_pose_world`)")
    print(f"- SMPL: `{smpl_path}` loaded via `smplx.create()`")
    print("- BONES-SEED also provides a SOMA base BVH rig at "
          "`/home/qiulm/sources/mj_retargeting/datasets/bonex-seed/soma_shapes/soma_base_rig/soma_base_skel_minimal.bvh`")


if __name__ == "__main__":
    main()
