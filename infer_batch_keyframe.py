import time
from dataclasses import dataclass, field
import os
import random
import numpy as np
import torch

from accelerate import Accelerator, DistributedDataParallelKwargs
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from igs.IGS import IGS
import kiui
import torch.nn.functional as F
from igs.utils.typing import *
from igs.utils.config import parse_structured
import shutil, pathlib
from omegaconf import OmegaConf
from igs.utils.system_utils import mkdir_p,save_tensor_2_npy
from torch.utils.tensorboard import SummaryWriter
from einops import rearrange
import cv2
import math
from diff_gaussian_rasterization_rade import GaussianRasterizationSettings as GaussianRasterizationSettings_rade, GaussianRasterizer as GaussianRasterizer_rade

from igs.utils.loss_utils import l1_loss, ssim
import torch.nn as nn
import igs
from icecream import ic
from tqdm import tqdm
import json
import torchvision


from random import randint
from igs.models.gs import Camera
from igs.models.gs import load_from_radegs
from igs.utils.ops import scale_tensor_batch, scale_tensor, select_points_bbox, position_embedding
import time
def forward_single_view(
    gs,
    viewpoint_camera: Camera,
    background_color: Optional[Float[Tensor, "3"]],
    sh_degree = 3,
    # need_depth = False,
    ):
        ret = {}
        
        bg_color = background_color

        # Set up rasterization configuration
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
        screenspace_points = torch.zeros_like(gs.get_xyz, dtype=gs.get_xyz.dtype, requires_grad=True, device="cuda") + 0
        try:
            screenspace_points.retain_grad()
        except:
            pass
        

        raster_settings = GaussianRasterizationSettings_rade(
            image_height=int(viewpoint_camera.height),
            image_width=int(viewpoint_camera.width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=bg_color,
            scale_modifier=1.0,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform.float(),
            sh_degree=sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            debug=False,

            #rade-GS的默认参数
            kernel_size = 0.0,
            require_coord = True,
            require_depth = True,

        )
        rasterizer = GaussianRasterizer_rade(raster_settings=raster_settings)

        means3D = gs.get_xyz

        means2D = screenspace_points.contiguous().float()
        opacity = gs.get_opacity

        # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
        # scaling / rotation by the rasterizer.
        scales = None
        rotations = None
        cov3D_precomp = None
        scales = gs.get_scaling 

        rotations = gs.get_rotation

        # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
        # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
        shs = None
        colors_precomp = None

        shs = gs.get_features


        rendered_image, radii,rendered_expected_coord, rendered_median_coord, rendered_expected_depth, rendered_median_depth, rendered_alpha, rendered_normal = rasterizer(
            means3D = means3D,
            means2D = means2D,
            shs = shs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)


        ret = {
            "images_pred": rendered_image,#.permute(1, 2, 0),
            "bg_color": bg_color,
            "depth_pred": rendered_expected_depth,
            "radii": radii,
            "visibility_filter" : radii > 0,
            "viewspace_points": screenspace_points,

        }
        return ret
def test_rendering_speed(batch):
    view_num = batch['c2w_output'].shape[1]
    cam_list = []
    gs_model = batch["gs"][0]
    for i in range(view_num):
        c2w = batch['c2w_output'][0,i]#不能用test view

        FOV = batch['FOV'][0]
        bg = batch['background_color'][0]
        cam = Camera.from_c2w(c2w, FOV,  batch['resolution'][0])
        cam_list.append(cam)

    duration = []

    for i in range(3):
        for cam in tqdm(cam_list):
            start = time.time()
            render_pkg = forward_single_view(gs_model, cam, bg, sh_degree=3)
            duration.append(time.time()-start)
    fps = 1/np.mean(duration)
    return  fps


def _to_bool_flag(value):
    if value is None:
        return False

    if torch.is_tensor(value):
        if value.numel() == 0:
            return False
        if value.dtype == torch.bool:
            return bool(value.any().item())
        return bool((value != 0).any().item())

    if isinstance(value, (list, tuple)):
        return any(_to_bool_flag(v) for v in value)

    if isinstance(value, str):
        return value.strip().lower() in {
            "1",
            "true",
            "yes",
            "y",
            "kf",
            "keyframe",
        }

    if isinstance(value, (int, float)):
        return value != 0

    return bool(value)


def _batch_has_keyframe_metadata(batch):
    if "keyframe" not in batch:
        return False
    return _to_bool_flag(batch["keyframe"])


def _init_refine_scheduler(cfg):
    eval_batch_size = int(cfg.opt.eval_batch_size)
    default_gap = max(eval_batch_size, 1)

    return {
        "mode": str(getattr(cfg.opt, "refine_schedule_mode", "keyframe_novelty")),
        "ema_psnr": None,
        "ema_alpha": float(getattr(cfg.opt, "novelty_ema_alpha", 0.9)),
        "prev_mask": None,
        "last_refine_frame": 0,
        "min_refine_frame": int(getattr(cfg.opt, "refine_min_frame", -1)),
        "max_refine_frame": int(getattr(cfg.opt, "refine_max_frame", -1)),
        "psnr_drop_thresh": float(getattr(cfg.opt, "novelty_psnr_drop_thresh", 0.2)),
        "mask_ratio_thresh": float(getattr(cfg.opt, "novelty_mask_ratio_thresh", 0.2)),
        "min_frame_gap": int(getattr(cfg.opt, "novelty_min_frame_gap", default_gap)),
        "max_frame_gap": int(getattr(cfg.opt, "novelty_max_frame_gap", default_gap * 3)),
        "trigger_count": 0,
        "trigger_by_metadata": 0,
        "trigger_by_novelty": 0,
        "trigger_by_max_gap": 0,
        "accepted_count": 0,
        "rejected_count": 0,
        "candidate_gate_calls": 0,
        "candidate_gate_pass": 0,
        "candidate_gate_fail": 0,
        "candidate_gate_soft_calls": 0,
        "candidate_gate_weight_sum": 0.0,
        "candidate_gate_raw_score_sum": 0.0,
        "trust_region_commits": 0,
        "trust_region_ratio_sum": 0.0,
        "trust_region_improved_count": 0,
        "band_refine_calls": 0,
        "band_refine_peak_calls": 0,
        "band_refine_tail_calls": 0,
    }


def _should_refine_this_batch(
    scheduler_state,
    batch,
    idx,
    eval_batch_size,
    refine_dataset,
    current_psnr,
    current_mask_num,
):
    frame_idx = (idx + 1) * eval_batch_size
    metadata_flag = _batch_has_keyframe_metadata(batch)

    ema_psnr = scheduler_state["ema_psnr"]
    if ema_psnr is None:
        ema_psnr = float(current_psnr)

    psnr_drop = max(0.0, float(ema_psnr) - float(current_psnr))
    prev_mask = scheduler_state["prev_mask"]
    if prev_mask is None:
        mask_ratio_change = 0.0
    else:
        denom = max(1.0, float(prev_mask))
        mask_ratio_change = abs(float(current_mask_num) - float(prev_mask)) / denom

    novelty_flag = (
        psnr_drop >= scheduler_state["psnr_drop_thresh"]
        or mask_ratio_change >= scheduler_state["mask_ratio_thresh"]
    )

    should_refine = False
    trigger_reason = None

    max_refine_frame = scheduler_state["max_refine_frame"]
    if max_refine_frame > 0 and frame_idx > max_refine_frame:
        alpha = scheduler_state["ema_alpha"]
        scheduler_state["ema_psnr"] = alpha * float(ema_psnr) + (1.0 - alpha) * float(current_psnr)
        scheduler_state["prev_mask"] = float(current_mask_num)
        return (
            False,
            frame_idx,
            metadata_flag,
            novelty_flag,
            psnr_drop,
            mask_ratio_change,
            "beyond_max_refine_frame",
        )

    min_refine_frame = scheduler_state["min_refine_frame"]
    if min_refine_frame > 0 and frame_idx < min_refine_frame:
        alpha = scheduler_state["ema_alpha"]
        scheduler_state["ema_psnr"] = alpha * float(ema_psnr) + (1.0 - alpha) * float(current_psnr)
        scheduler_state["prev_mask"] = float(current_mask_num)
        return (
            False,
            frame_idx,
            metadata_flag,
            novelty_flag,
            psnr_drop,
            mask_ratio_change,
            "before_min_refine_frame",
        )

    if frame_idx in refine_dataset:
        frame_gap = frame_idx - scheduler_state["last_refine_frame"]
        min_gap = max(1, scheduler_state["min_frame_gap"])
        max_gap = max(min_gap, scheduler_state["max_frame_gap"])

        if scheduler_state["mode"] == "interval":
            should_refine = True
            trigger_reason = "interval"
        elif scheduler_state["mode"] == "keyframe_and_novelty":
            if metadata_flag and novelty_flag and frame_gap >= min_gap:
                should_refine = True
                trigger_reason = "metadata+novelty"
            elif frame_gap >= max_gap:
                should_refine = True
                trigger_reason = "max_gap"
        elif scheduler_state["mode"] == "novelty_or_maxgap":
            if novelty_flag and frame_gap >= min_gap:
                should_refine = True
                trigger_reason = "novelty"
            elif frame_gap >= max_gap:
                should_refine = True
                trigger_reason = "max_gap"
        else:
            if metadata_flag and frame_gap >= min_gap:
                should_refine = True
                trigger_reason = "metadata"
            elif novelty_flag and frame_gap >= min_gap:
                should_refine = True
                trigger_reason = "novelty"
            elif frame_gap >= max_gap:
                should_refine = True
                trigger_reason = "max_gap"

    if should_refine:
        scheduler_state["last_refine_frame"] = frame_idx
        scheduler_state["trigger_count"] += 1
        if trigger_reason == "metadata":
            scheduler_state["trigger_by_metadata"] += 1
        elif trigger_reason == "novelty":
            scheduler_state["trigger_by_novelty"] += 1
        elif trigger_reason == "metadata+novelty":
            scheduler_state["trigger_by_metadata"] += 1
            scheduler_state["trigger_by_novelty"] += 1
        elif trigger_reason == "max_gap":
            scheduler_state["trigger_by_max_gap"] += 1

    alpha = scheduler_state["ema_alpha"]
    scheduler_state["ema_psnr"] = alpha * float(ema_psnr) + (1.0 - alpha) * float(current_psnr)
    scheduler_state["prev_mask"] = float(current_mask_num)

    return (
        should_refine,
        frame_idx,
        metadata_flag,
        novelty_flag,
        psnr_drop,
        mask_ratio_change,
        trigger_reason,
    )


def _render_output_batch_with_gs(gs_model, batch, sh_degree, max_views=None):
    rendered_images = []
    rendered_psnrs = []

    gt_images = batch["images_output"][:, 0:1]
    batch_size = int(gt_images.shape[0])
    if max_views is not None:
        batch_size = min(batch_size, int(max_views))

    for bi in range(batch_size):
        c2w = batch["c2w_output"][bi, 0]
        if batch["FOV"].shape[0] == 1:
            fov = batch["FOV"][0]
            resolution = batch["resolution"][0]
            bg = batch["background_color"][0]
        else:
            fov = batch["FOV"][bi]
            resolution = batch["resolution"][bi]
            bg = batch["background_color"][bi]

        cam = Camera.from_c2w(c2w, fov, resolution)
        render_pkg = forward_single_view(gs_model, cam, bg, sh_degree=sh_degree)
        render_image = torch.clamp(render_pkg["images_pred"], 0, 1)

        gt_image = gt_images[bi, 0].detach()
        mse = torch.mean((render_image - gt_image) ** 2)
        psnr_val = -10 * torch.log10(torch.clamp(mse, min=1e-12))

        rendered_images.append(render_image)
        rendered_psnrs.append(float(psnr_val.item()))

    return rendered_images, rendered_psnrs


def _run_refine_optimization(
    gs_model,
    cfg,
    batch,
    dataset,
    frame_idx,
    iterations,
    enable_densify,
    first_view_idx=None,
    deterministic_view=False,
):
    viewpoint_cam = None
    viewpoint_img = None

    for iteration in range(iterations):
        if viewpoint_cam is None or len(viewpoint_cam) == 0:
            viewpoint_cam = dataset.refine_dataset[frame_idx]["c2ws"].copy()
            viewpoint_img = dataset.refine_dataset[frame_idx]["images"].copy()

        if iteration == 0 and first_view_idx is not None:
            pick = int(np.clip(int(first_view_idx), 0, len(viewpoint_cam) - 1))
        elif deterministic_view:
            pick = int(iteration % len(viewpoint_cam))
        else:
            pick = randint(0, len(viewpoint_cam)-1)
        c2w = viewpoint_cam.pop(pick).to("cuda")
        gt_image = viewpoint_img.pop(pick).to("cuda")
        fov = dataset.refine_dataset[frame_idx]["FOV"].to("cuda")
        bg = dataset.refine_dataset[frame_idx]["bg"].to("cuda")
        cam = Camera.from_c2w(c2w, fov, gt_image.shape[-2:])
        if cfg.opt.use_ntc:
            gs_model.query_ntc()
        elif cfg.opt.use_anchor:
            gs_model.query_ir_grid()
        render_pkg = forward_single_view(gs_model, cam, bg, sh_degree=cfg.data.data.max_sh_degree)
        render_image = render_pkg["images_pred"]
        radii = render_pkg["radii"]
        visibility_filter = render_pkg["visibility_filter"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        ll1_render = l1_loss(render_image, gt_image)

        rgb_loss = cfg.opt.lambda_l1 * ll1_render + (1 - cfg.opt.lambda_l1) * (
            1.0 - ssim(render_image, gt_image.unsqueeze(0), size_average=False)
        )
        rgb_loss.backward()
        with torch.no_grad():
            if enable_densify and cfg.opt.use_densify:
                if iteration < cfg.opt.densify_until_iter:
                    gs_model.max_radii2D[visibility_filter] = torch.max(
                        gs_model.max_radii2D[visibility_filter],
                        radii[visibility_filter],
                    )
                    gs_model.add_densification_stats(viewspace_point_tensor, visibility_filter)

                    if (
                        iteration > cfg.opt.densify_from_iter
                        and iteration % cfg.opt.densification_interval == 0
                    ):
                        size_threshold = None
                        control_max = True
                        if "control_max" in cfg.opt:
                            control_max = cfg.opt.control_max
                        gs_model.densify_and_prune(
                            cfg.opt.densify_grad_threshold,
                            0.005,
                            batch["radius"][0],
                            size_threshold,
                            control_max=control_max,
                        )

            gs_model.optimizer.step()
            gs_model.optimizer.zero_grad(set_to_none=True)


def _compute_dynamic_refine_settings(
    cfg,
    scheduler_state,
    frame_idx,
    total_eval_frames,
    psnr_drop,
    mask_ratio_change,
):
    enabled = bool(getattr(cfg.opt, "dynamic_refine_enable", False))
    if not enabled:
        return {
            "enabled": False,
            "strength": 1.0,
            "lr_scale": 1.0,
            "iter_scale": 1.0,
            "novelty_score": 0.0,
            "progress_score": 1.0,
            "psnr_score": 0.0,
            "mask_score": 0.0,
        }

    psnr_thresh = max(1e-6, float(scheduler_state["psnr_drop_thresh"]))
    mask_thresh = max(1e-6, float(scheduler_state["mask_ratio_thresh"]))

    psnr_score = float(np.clip(psnr_drop / psnr_thresh, 0.0, 1.0))
    mask_score = float(np.clip(mask_ratio_change / mask_thresh, 0.0, 1.0))
    novelty_score = 0.5 * psnr_score + 0.5 * mask_score

    frame_progress = float(np.clip(frame_idx / max(1, total_eval_frames), 0.0, 1.0))
    progress_score = 1.0 - frame_progress

    novelty_weight = float(getattr(cfg.opt, "dynamic_refine_novelty_weight", 0.65))
    novelty_weight = float(np.clip(novelty_weight, 0.0, 1.0))
    combined_score = novelty_weight * novelty_score + (1.0 - novelty_weight) * progress_score

    min_strength = float(getattr(cfg.opt, "dynamic_refine_min_strength", 0.35))
    max_strength = float(getattr(cfg.opt, "dynamic_refine_max_strength", 1.0))
    if max_strength < min_strength:
        min_strength, max_strength = max_strength, min_strength
    strength = min_strength + (max_strength - min_strength) * combined_score
    strength = float(np.clip(strength, min_strength, max_strength))

    min_lr_scale = float(getattr(cfg.opt, "dynamic_refine_min_lr_scale", 0.4))
    max_lr_scale = float(getattr(cfg.opt, "dynamic_refine_max_lr_scale", 1.0))
    if max_lr_scale < min_lr_scale:
        min_lr_scale, max_lr_scale = max_lr_scale, min_lr_scale
    lr_scale = float(np.clip(strength, min_lr_scale, max_lr_scale))

    min_iter_scale = float(getattr(cfg.opt, "dynamic_refine_min_iter_scale", 0.35))
    max_iter_scale = float(getattr(cfg.opt, "dynamic_refine_max_iter_scale", 1.0))
    if max_iter_scale < min_iter_scale:
        min_iter_scale, max_iter_scale = max_iter_scale, min_iter_scale
    iter_scale = float(np.clip(strength, min_iter_scale, max_iter_scale))

    band_enabled = bool(getattr(cfg.opt, "band_refine_enable", False))
    band_name = "base"
    band_lr_mult = 1.0
    band_iter_mult = 1.0
    if band_enabled:
        peak_start = int(getattr(cfg.opt, "band_refine_peak_start", 21))
        peak_end = int(getattr(cfg.opt, "band_refine_peak_end", 30))
        tail_start = int(getattr(cfg.opt, "band_refine_tail_start", 41))

        peak_lr_mult = float(getattr(cfg.opt, "band_refine_peak_lr_mult", 1.0))
        peak_iter_mult = float(getattr(cfg.opt, "band_refine_peak_iter_mult", 1.0))
        tail_lr_mult = float(getattr(cfg.opt, "band_refine_tail_lr_mult", 1.0))
        tail_iter_mult = float(getattr(cfg.opt, "band_refine_tail_iter_mult", 1.0))

        if peak_start <= frame_idx <= peak_end:
            band_name = "peak"
            band_lr_mult = peak_lr_mult
            band_iter_mult = peak_iter_mult
        elif frame_idx >= tail_start:
            band_name = "tail"
            band_lr_mult = tail_lr_mult
            band_iter_mult = tail_iter_mult

        lr_scale = float(np.clip(lr_scale * band_lr_mult, min_lr_scale, max_lr_scale))
        iter_scale = float(np.clip(iter_scale * band_iter_mult, min_iter_scale, max_iter_scale))

    return {
        "enabled": True,
        "strength": strength,
        "lr_scale": lr_scale,
        "iter_scale": iter_scale,
        "novelty_score": novelty_score,
        "progress_score": progress_score,
        "psnr_score": psnr_score,
        "mask_score": mask_score,
        "band_enabled": band_enabled,
        "band_name": band_name,
        "band_lr_mult": float(band_lr_mult),
        "band_iter_mult": float(band_iter_mult),
    }


def _blend_stream_gaussians(stream_before, stream_candidate, commit_ratio):
    ratio = float(np.clip(commit_ratio, 0.0, 1.0))
    if ratio <= 0.0:
        return stream_before
    if ratio >= 1.0:
        return stream_candidate

    same_shape = (
        stream_before.xyz.shape == stream_candidate.xyz.shape
        and stream_before.opacity.shape == stream_candidate.opacity.shape
        and stream_before.rotation.shape == stream_candidate.rotation.shape
        and stream_before.scaling.shape == stream_candidate.scaling.shape
        and stream_before.shs.shape == stream_candidate.shs.shape
    )
    if not same_shape:
        return None

    xyz = torch.lerp(stream_before.xyz, stream_candidate.xyz, ratio)
    opacity = torch.lerp(stream_before.opacity, stream_candidate.opacity, ratio)
    scaling = torch.lerp(stream_before.scaling, stream_candidate.scaling, ratio)
    shs = torch.lerp(stream_before.shs, stream_candidate.shs, ratio)
    rotation_raw = torch.lerp(stream_before.rotation, stream_candidate.rotation, ratio)

    # Rotation is quaternion-like; renormalize after linear interpolation.
    rotation = F.normalize(rotation_raw, dim=-1, eps=1e-8)

    return stream_before._replace(
        xyz=xyz,
        opacity=opacity,
        rotation=rotation,
        scaling=scaling,
        shs=shs,
    )


def _compute_trust_region_commit_ratio(
    cfg,
    post_refine_psnr,
    required_psnr,
    gate_weight=1.0,
    worst_delta=None,
):
    if not bool(getattr(cfg.opt, "refine_trust_region_enable", False)):
        return 0.0

    psnr_drop_cap = abs(float(getattr(cfg.opt, "refine_trust_region_psnr_drop_cap", 0.25)))
    if psnr_drop_cap <= 1e-6:
        return 0.0

    margin = float(post_refine_psnr - required_psnr)
    if margin < -psnr_drop_cap:
        return 0.0

    if worst_delta is not None:
        worst_drop_cap = abs(
            float(getattr(cfg.opt, "refine_trust_region_worst_drop_cap", psnr_drop_cap * 2.0))
        )
        if float(worst_delta) < -worst_drop_cap:
            return 0.0

    min_commit = float(getattr(cfg.opt, "refine_trust_region_min_commit", 0.12))
    max_commit = float(getattr(cfg.opt, "refine_trust_region_max_commit", 0.60))
    min_commit = float(np.clip(min_commit, 0.0, 1.0))
    max_commit = float(np.clip(max_commit, 0.0, 1.0))
    if max_commit < min_commit:
        min_commit, max_commit = max_commit, min_commit

    scaled = (margin + psnr_drop_cap) / psnr_drop_cap
    scaled = float(np.clip(scaled, 0.0, 1.0))
    ratio = min_commit + (max_commit - min_commit) * scaled

    if bool(getattr(cfg.opt, "refine_trust_region_scale_by_gate", True)):
        ratio *= float(np.clip(gate_weight, 0.0, 1.0))

    min_gate_weight = float(getattr(cfg.opt, "refine_trust_region_min_gate_weight", 0.0))
    if float(gate_weight) < min_gate_weight:
        return 0.0

    return float(np.clip(ratio, 0.0, 1.0))


def _select_gate_view_index(cfg, frame_idx, num_views):
    if num_views <= 0:
        return 0

    fixed_view_idx = int(getattr(cfg.opt, "refine_candidate_view_index", -1))
    if fixed_view_idx >= 0:
        return int(np.clip(fixed_view_idx, 0, num_views - 1))

    deterministic_view = bool(getattr(cfg.opt, "refine_candidate_deterministic_view", True))
    if deterministic_view:
        return int(frame_idx % num_views)

    return randint(0, num_views - 1)


def _select_probe_and_eval_view_indices(cfg, frame_idx, num_views):
    probe_view_idx = _select_gate_view_index(cfg, frame_idx, num_views)
    use_holdout_eval = bool(getattr(cfg.opt, "refine_candidate_use_holdout_eval", True))

    if (not use_holdout_eval) or num_views <= 1:
        return probe_view_idx, probe_view_idx

    fixed_eval_view_idx = int(getattr(cfg.opt, "refine_candidate_eval_view_index", -1))
    if fixed_eval_view_idx >= 0:
        eval_view_idx = int(np.clip(fixed_eval_view_idx, 0, num_views - 1))
        if eval_view_idx == probe_view_idx:
            eval_view_idx = (eval_view_idx + 1) % num_views
        return probe_view_idx, eval_view_idx

    holdout_mode = str(getattr(cfg.opt, "refine_candidate_holdout_mode", "deterministic_offset"))
    if holdout_mode == "random":
        eval_view_idx = randint(0, num_views - 2)
        if eval_view_idx >= probe_view_idx:
            eval_view_idx += 1
        return probe_view_idx, eval_view_idx

    holdout_offset = max(1, int(getattr(cfg.opt, "refine_candidate_holdout_offset", 1)))
    eval_view_idx = (probe_view_idx + holdout_offset) % num_views
    return probe_view_idx, eval_view_idx


def _render_refine_view_psnr(gs_model, dataset, frame_idx, view_idx, sh_degree):
    item = dataset.refine_dataset[frame_idx]
    num_views = len(item["c2ws"])
    safe_view_idx = int(np.clip(int(view_idx), 0, max(0, num_views - 1)))

    c2w = item["c2ws"][safe_view_idx].to("cuda")
    gt_image = item["images"][safe_view_idx].to("cuda")
    fov = item["FOV"].to("cuda")
    bg = item["bg"].to("cuda")

    cam = Camera.from_c2w(c2w, fov, gt_image.shape[-2:])
    render_pkg = forward_single_view(gs_model, cam, bg, sh_degree=sh_degree)
    render_image = torch.clamp(render_pkg["images_pred"], 0, 1)

    mse = torch.mean((render_image - gt_image) ** 2)
    psnr = -10 * torch.log10(torch.clamp(mse, min=1e-12))
    return render_image, float(psnr.item())


def _scale_lr_config(lr_config, scale):
    if isinstance(lr_config, (int, float)):
        return float(lr_config) * float(scale)

    if OmegaConf.is_config(lr_config):
        lr_config = OmegaConf.to_container(lr_config, resolve=True)

    if isinstance(lr_config, dict):
        return {k: _scale_lr_config(v, scale) for k, v in lr_config.items()}

    if isinstance(lr_config, list):
        return [_scale_lr_config(v, scale) for v in lr_config]

    if isinstance(lr_config, tuple):
        return tuple(_scale_lr_config(v, scale) for v in lr_config)

    return lr_config


def infer(cfg):
    eval_seed = int(getattr(cfg.opt, "eval_seed", 1234))
    random.seed(eval_seed)
    np.random.seed(eval_seed)
    torch.manual_seed(eval_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(eval_seed)

    cfg.data.data.up_sample = cfg.system.up_sample

    dataset = igs.find(cfg.data.data_cls)(cfg.data.data,training=False)
    eval_num_workers = int(getattr(cfg.opt, "num_workers", 10))
    total_eval_frames = int(len(dataset))
    dataloader = DataLoader(dataset,
                        batch_size=cfg.opt.eval_batch_size, 
                        num_workers=eval_num_workers,
                        shuffle=False,#False
                        collate_fn=dataset.collate
                    )
    
    if cfg.opt.free_view:
        dataset.get_spiral()
        free_views = []
    
    if cfg.opt.refine_gs:
        # build key frame
        dataset.build_refine_dataset(cfg.opt.eval_batch_size)
        refine_scheduler = _init_refine_scheduler(cfg)
    else:
        refine_scheduler = None



    model = IGS(cfg.system).to(device)
    if cfg.opt.stream_eval:
        model.set_stream_eval()
    elif cfg.opt.stream_eval_batch:
        model.stream_eval_batch = True
    ckpt = torch.load(cfg.opt.resume, map_location='cpu')
    


    state_dict = model.state_dict()
    for k, v in ckpt.items():
        if k in state_dict: 
            if state_dict[k].shape == v.shape:
                state_dict[k].copy_(v)
    print("load model ckpt done")

    print("batched inference step", len(dataloader))
    print("current workspace", cfg.opt.workspace)
    psnrs = []
    mask_num = []#number of masked
    points_num = [] #number of keyframe points
    out_images = []
    pbar = tqdm(enumerate(dataloader), total = len(dataloader))
    big_mask = None
    perframe_times = []
    gs_model_free = None

    if model.render.cfg.sh_degree != cfg.data.data.max_sh_degree:
        # align training sh_degree to eval sh_degree
        print(f"reset sh_degree to {cfg.data.data.max_sh_degree}")
        model.render.cfg.sh_degree = cfg.data.data.max_sh_degree

    for idx, batch in pbar:
        batch = todevice(batch)

        # prepare input to AGM net
        if idx==0:
            start_gs = batch["gs"][0]
            print("start point num:",start_gs.get_xyz.shape[0])
            start_depth = batch["depth"]
            start_history = None
            fps = test_rendering_speed(batch)

        else:            
            start_depth = depth_pred.repeat(batch["cur_images_input"].shape[0],1,1,1)
            start_gs = stream_gs
            batch["depth"] = start_depth # from last
            batch["gs"] = [start_gs]

        start_time = time.time()

        #AGM net inference
        out = model(batch)

        duration = time.time()-start_time# the duration of AGM-Net inference

        perframe_times+=[duration/batch['images_output'].shape[0] for i in range(batch['images_output'].shape[0])]

        pred_images = out['images_pred'][:,0:1]
        out_images.extend([img for img in pred_images.detach().squeeze(1).cpu()])

        # compute PSNR
        gt_images = batch['images_output'][:,0:1]
        pred_images = torch.clamp(pred_images,0,1)
        psnr = -10 * torch.log10(torch.mean((pred_images.detach() - gt_images) ** 2, dim=(1,2,3,4)))
        psnrs += psnr.tolist()

        depth_pred = out['depth_pred'][-1:,1:].squeeze(2)
        stream_gs = out["3dgs"][-1]
        mask_num.append(len(stream_gs.mask))
        points_num.append(stream_gs.get_xyz.shape[0])



        if cfg.opt.refine_gs:
            # key-frame guided streaming
            start_time = time.time()
            pre_refine_psnr = psnr.detach().clone()
            current_psnr = float(psnr.mean().item())
            current_mask_num = int(mask_num[-1])
            (
                should_refine,
                frame_idx,
                metadata_flag,
                novelty_flag,
                psnr_drop,
                mask_ratio_change,
                trigger_reason,
            ) = _should_refine_this_batch(
                refine_scheduler,
                batch,
                idx,
                int(cfg.opt.eval_batch_size),
                dataset.refine_dataset,
                current_psnr,
                current_mask_num,
            )

            if should_refine:
                print(
                    f"[refine] frame={frame_idx} reason={trigger_reason} "
                    f"metadata={int(metadata_flag)} novelty={int(novelty_flag)} "
                    f"psnr_drop={psnr_drop:.4f} mask_ratio_change={mask_ratio_change:.4f}"
                )
                stream_gs_before = stream_gs
                stream_gs_seed = stream_gs_before

                gate_enabled = bool(getattr(cfg.opt, "refine_candidate_gate_enable", True))
                gate_pass = True
                gate_weight = 1.0
                if gate_enabled:
                    gate_probe_iterations = max(
                        1,
                        int(getattr(cfg.opt, "refine_candidate_probe_iterations", 8)),
                    )
                    gate_eval_views = max(
                        1,
                        int(getattr(cfg.opt, "refine_candidate_eval_views", 2)),
                    )
                    gate_margin = float(getattr(cfg.opt, "refine_candidate_gate_margin", 0.0))
                    gate_worst_drop = float(
                        getattr(cfg.opt, "refine_candidate_gate_worst_drop", 0.4)
                    )
                    gate_mode = str(getattr(cfg.opt, "refine_candidate_gate_mode", "single_view"))
                    gate_probe_lr_scale = float(
                        getattr(cfg.opt, "refine_candidate_probe_lr_scale", 1.0)
                    )
                    gate_probe_training_lr = _scale_lr_config(
                        cfg.opt.training_lr,
                        gate_probe_lr_scale,
                    )

                    refine_item = dataset.refine_dataset[frame_idx]
                    probe_view_idx, gate_eval_view_idx = _select_probe_and_eval_view_indices(
                        cfg,
                        frame_idx,
                        len(refine_item["c2ws"]),
                    )

                    with torch.enable_grad():
                        gs_model_gate = igs.find(cfg.opt.gs_model_cls)(cfg.opt.gs_model)
                        if cfg.opt.use_anchor:
                            gs_model_gate.anchor_idx = model.pre_compute_states["fps_idx_precompute"]
                        gs_model_gate.load_fromstream(
                            stream_gs_before,
                            gate_probe_training_lr,
                            refine_item=cfg.opt.refine_item,
                            mask=big_mask,
                        )

                        pre_gate_psnr = None
                        if gate_mode == "single_view":
                            with torch.no_grad():
                                _, pre_gate_psnr = _render_refine_view_psnr(
                                    gs_model_gate,
                                    dataset,
                                    frame_idx,
                                    gate_eval_view_idx,
                                    cfg.data.data.max_sh_degree,
                                )

                        _run_refine_optimization(
                            gs_model_gate,
                            cfg,
                            batch,
                            dataset,
                            frame_idx,
                            gate_probe_iterations,
                            enable_densify=False,
                            first_view_idx=probe_view_idx,
                            deterministic_view=bool(
                                getattr(cfg.opt, "refine_candidate_deterministic_probe", True)
                            ),
                        )
                        stream_gs_seed = gs_model_gate.convert2stream()

                    if gate_mode == "single_view" and pre_gate_psnr is not None:
                        with torch.no_grad():
                            _, post_gate_psnr = _render_refine_view_psnr(
                                gs_model_gate,
                                dataset,
                                frame_idx,
                                gate_eval_view_idx,
                                cfg.data.data.max_sh_degree,
                            )
                        gate_mean = float(post_gate_psnr - pre_gate_psnr)
                        gate_min = gate_mean
                    else:
                        _, gate_psnrs = _render_output_batch_with_gs(
                            gs_model_gate,
                            batch,
                            cfg.data.data.max_sh_degree,
                            max_views=gate_eval_views,
                        )
                        gate_psnr_tensor = pre_refine_psnr.new_tensor(gate_psnrs)
                        pre_gate_psnr_tensor = pre_refine_psnr[: gate_psnr_tensor.shape[0]]
                        gate_delta = gate_psnr_tensor - pre_gate_psnr_tensor
                        gate_mean = float(gate_delta.mean().item())
                        gate_min = float(gate_delta.min().item())

                    gate_raw_score = min(gate_mean - gate_margin, gate_min + gate_worst_drop)
                    gate_pass = gate_raw_score >= 0.0

                    soft_gate_enable = bool(
                        getattr(cfg.opt, "refine_candidate_soft_gate_enable", False)
                    )
                    if soft_gate_enable:
                        gate_temp = max(
                            1e-6,
                            float(getattr(cfg.opt, "refine_candidate_soft_temperature", 0.25)),
                        )
                        gate_weight = 1.0 / (1.0 + np.exp(-gate_raw_score / gate_temp))
                        gate_min_w = float(
                            getattr(cfg.opt, "refine_candidate_soft_min_weight", 0.05)
                        )
                        gate_max_w = float(
                            getattr(cfg.opt, "refine_candidate_soft_max_weight", 1.0)
                        )
                        if gate_max_w < gate_min_w:
                            gate_min_w, gate_max_w = gate_max_w, gate_min_w
                        gate_weight = float(np.clip(gate_weight, gate_min_w, gate_max_w))
                        refine_scheduler["candidate_gate_soft_calls"] += 1
                    else:
                        gate_weight = 1.0 if gate_pass else 0.0

                    refine_scheduler["candidate_gate_calls"] += 1
                    refine_scheduler["candidate_gate_weight_sum"] += gate_weight
                    refine_scheduler["candidate_gate_raw_score_sum"] += gate_raw_score
                    if gate_pass:
                        refine_scheduler["candidate_gate_pass"] += 1
                        print(
                            f"[refine][gate][pass] frame={frame_idx} "
                            f"mean_delta={gate_mean:.4f} min_delta={gate_min:.4f} "
                            f"weight={gate_weight:.3f} probe_view={probe_view_idx} eval_view={gate_eval_view_idx}"
                        )
                    else:
                        refine_scheduler["candidate_gate_fail"] += 1
                        print(
                            f"[refine][gate][reject] frame={frame_idx} "
                            f"mean_delta={gate_mean:.4f} min_delta={gate_min:.4f} "
                            f"weight={gate_weight:.3f} probe_view={probe_view_idx} eval_view={gate_eval_view_idx}"
                        )

                soft_gate_enable = bool(getattr(cfg.opt, "refine_candidate_soft_gate_enable", False))
                if gate_pass or (soft_gate_enable and gate_weight > 0.0):
                    dynamic_settings = _compute_dynamic_refine_settings(
                        cfg,
                        refine_scheduler,
                        frame_idx,
                        total_eval_frames,
                        psnr_drop,
                        mask_ratio_change,
                    )
                    effective_gate_weight = gate_weight if soft_gate_enable else 1.0
                    min_soft_lr_scale = float(
                        getattr(cfg.opt, "refine_candidate_soft_min_lr_scale", 0.15)
                    )
                    min_soft_iter_scale = float(
                        getattr(cfg.opt, "refine_candidate_soft_min_iter_scale", 0.15)
                    )
                    effective_lr_scale = max(
                        min_soft_lr_scale,
                        float(dynamic_settings["lr_scale"]) * effective_gate_weight,
                    )
                    effective_iter_scale = max(
                        min_soft_iter_scale,
                        float(dynamic_settings["iter_scale"]) * effective_gate_weight,
                    )
                    current_refine_iterations = max(
                        1,
                        int(round(float(cfg.opt.refine_iterations) * effective_iter_scale)),
                    )
                    current_training_lr = _scale_lr_config(cfg.opt.training_lr, effective_lr_scale)

                    if dynamic_settings["enabled"]:
                        band_suffix = ""
                        if dynamic_settings.get("band_enabled", False):
                            band_suffix = (
                                f" band={dynamic_settings['band_name']}"
                                f" band_lr_mult={dynamic_settings['band_lr_mult']:.3f}"
                                f" band_iter_mult={dynamic_settings['band_iter_mult']:.3f}"
                            )
                        print(
                            f"[refine][dynamic] frame={frame_idx} "
                            f"strength={dynamic_settings['strength']:.3f} "
                            f"lr_scale={effective_lr_scale:.3f} "
                            f"iter={current_refine_iterations} "
                            f"gate_weight={effective_gate_weight:.3f} "
                            f"novelty={dynamic_settings['novelty_score']:.3f} "
                            f"progress={dynamic_settings['progress_score']:.3f}"
                            f"{band_suffix}"
                        )

                        refine_scheduler["dynamic_calls"] = refine_scheduler.get("dynamic_calls", 0) + 1
                        refine_scheduler["dynamic_strength_sum"] = refine_scheduler.get("dynamic_strength_sum", 0.0) + dynamic_settings["strength"]
                        refine_scheduler["dynamic_lr_scale_sum"] = refine_scheduler.get("dynamic_lr_scale_sum", 0.0) + dynamic_settings["lr_scale"]
                        refine_scheduler["dynamic_iter_sum"] = refine_scheduler.get("dynamic_iter_sum", 0.0) + current_refine_iterations
                        if dynamic_settings.get("band_enabled", False):
                            refine_scheduler["band_refine_calls"] = (
                                refine_scheduler.get("band_refine_calls", 0) + 1
                            )
                            if dynamic_settings.get("band_name") == "peak":
                                refine_scheduler["band_refine_peak_calls"] = (
                                    refine_scheduler.get("band_refine_peak_calls", 0) + 1
                                )
                            elif dynamic_settings.get("band_name") == "tail":
                                refine_scheduler["band_refine_tail_calls"] = (
                                    refine_scheduler.get("band_refine_tail_calls", 0) + 1
                                )

                    with torch.enable_grad():
                        gs_model = igs.find(cfg.opt.gs_model_cls)(cfg.opt.gs_model)
                        if cfg.opt.use_anchor:
                            gs_model.anchor_idx = model.pre_compute_states["fps_idx_precompute"]
                        # convert stream gs model to a GaussianModel
                        gs_model.load_fromstream(stream_gs_seed, current_training_lr, refine_item=cfg.opt.refine_item, mask=big_mask)
                        if cfg.opt.use_densify:
                            gs_model.max_num = cfg.opt.max_num
                            model.reset_pre_compute_states()

                        _run_refine_optimization(
                            gs_model,
                            cfg,
                            batch,
                            dataset,
                            frame_idx,
                            current_refine_iterations,
                            enable_densify=True,
                        )

                        stream_gs_candidate = gs_model.convert2stream()

                    acceptance_mode = str(getattr(cfg.opt, "refine_acceptance_mode", "legacy_single"))

                    if acceptance_mode == "batch_safe":
                        post_images, post_psnrs = _render_output_batch_with_gs(
                            gs_model, batch, cfg.data.data.max_sh_degree
                        )
                        post_psnr_tensor = pre_refine_psnr.new_tensor(post_psnrs)

                        acceptance_margin = float(getattr(cfg.opt, "refine_acceptance_margin", 0.0))
                        worst_drop_tol = float(getattr(cfg.opt, "refine_worst_drop_tolerance", 0.2))
                        per_frame_margin = float(getattr(cfg.opt, "refine_frame_acceptance_margin", 0.0))
                        late_start_ratio = float(
                            getattr(cfg.opt, "refine_late_acceptance_start_ratio", 1.1)
                        )
                        late_start_frame = int(round(late_start_ratio * total_eval_frames))
                        late_margin = float(getattr(cfg.opt, "refine_late_acceptance_margin", 0.0))
                        is_late_frame = frame_idx >= late_start_frame

                        post_refine_psnr_val = float(post_psnr_tensor.mean().item())
                        psnr_delta = post_psnr_tensor - pre_refine_psnr
                        required_psnr = current_psnr + late_margin if is_late_frame else (current_psnr - acceptance_margin)
                        accept_refine = (
                            post_refine_psnr_val >= required_psnr
                            and float(psnr_delta.min().item()) >= -worst_drop_tol
                        )

                        batch_start = len(psnrs) - int(pre_refine_psnr.shape[0])
                        improved_mask = post_psnr_tensor >= (pre_refine_psnr - per_frame_margin)
                        improved_count = 0
                        for bi in range(int(pre_refine_psnr.shape[0])):
                            if bool(improved_mask[bi].item()):
                                improved_count += 1
                                psnrs[batch_start + bi] = float(post_psnr_tensor[bi].item())
                                out_images[batch_start + bi] = post_images[bi].detach().cpu()

                        if improved_count > 0:
                            refine_scheduler["accepted_count"] += improved_count

                        if accept_refine:
                            stream_gs = stream_gs_candidate
                            out["3dgs"][-1] = stream_gs
                        else:
                            trust_ratio = _compute_trust_region_commit_ratio(
                                cfg,
                                post_refine_psnr_val,
                                required_psnr,
                                gate_weight=gate_weight,
                                worst_delta=float(psnr_delta.min().item()),
                            )
                            if trust_ratio > 0.0:
                                blended_stream = _blend_stream_gaussians(
                                    stream_gs_before,
                                    stream_gs_candidate,
                                    trust_ratio,
                                )
                                if blended_stream is None:
                                    refine_scheduler["rejected_count"] += 1
                                    stream_gs = stream_gs_before
                                    print(
                                        f"[refine][trust-skip] frame={frame_idx} "
                                        f"reason=topology_mismatch before_n={stream_gs_before.xyz.shape[0]} "
                                        f"candidate_n={stream_gs_candidate.xyz.shape[0]}"
                                    )
                                else:
                                    stream_gs = blended_stream
                                    out["3dgs"][-1] = stream_gs

                                    trust_images, trust_psnrs = _render_output_batch_with_gs(
                                        stream_gs,
                                        batch,
                                        cfg.data.data.max_sh_degree,
                                    )
                                    trust_psnr_tensor = pre_refine_psnr.new_tensor(trust_psnrs)
                                    trust_improved_mask = trust_psnr_tensor >= (
                                        pre_refine_psnr - per_frame_margin
                                    )
                                    trust_improved_count = 0
                                    for bi in range(int(pre_refine_psnr.shape[0])):
                                        if bool(trust_improved_mask[bi].item()):
                                            trust_improved_count += 1
                                            psnrs[batch_start + bi] = float(
                                                trust_psnr_tensor[bi].item()
                                            )
                                            out_images[batch_start + bi] = trust_images[bi].detach().cpu()

                                    refine_scheduler["trust_region_commits"] += 1
                                    refine_scheduler["trust_region_ratio_sum"] += trust_ratio
                                    refine_scheduler["trust_region_improved_count"] += trust_improved_count
                                    refine_scheduler["accepted_count"] += trust_improved_count
                                    print(
                                        f"[refine][trust] frame={frame_idx} ratio={trust_ratio:.3f} "
                                        f"pre_psnr={current_psnr:.4f} post_psnr={post_refine_psnr_val:.4f} "
                                        f"blended_psnr={float(trust_psnr_tensor.mean().item()):.4f} "
                                        f"improved={trust_improved_count}/{int(pre_refine_psnr.shape[0])}"
                                    )
                            else:
                                refine_scheduler["rejected_count"] += 1
                                stream_gs = stream_gs_before
                                print(
                                    f"[refine][reject] frame={frame_idx} pre_psnr={current_psnr:.4f} "
                                    f"post_psnr={post_refine_psnr_val:.4f} margin={acceptance_margin:.4f} "
                                    f"min_delta={float(psnr_delta.min().item()):.4f}"
                                )
                    else:
                        c2w = batch["c2w_output"][0, 0]
                        fov = batch["FOV"][0]
                        cam = Camera.from_c2w(c2w, fov, batch["resolution"][0])
                        render_pkg = forward_single_view(
                            gs_model,
                            cam,
                            batch["background_color"][0],
                            sh_degree=cfg.data.data.max_sh_degree,
                        )
                        render_image = torch.clamp(render_pkg["images_pred"], 0, 1)
                        gt_image = gt_images[-1].detach()
                        post_refine_psnr = -10 * torch.log10(torch.mean((render_image - gt_image) ** 2))
                        post_refine_psnr_val = float(post_refine_psnr.item())
                        acceptance_margin = float(getattr(cfg.opt, "refine_acceptance_margin", 0.0))
                        late_start_ratio = float(
                            getattr(cfg.opt, "refine_late_acceptance_start_ratio", 1.1)
                        )
                        late_start_frame = int(round(late_start_ratio * total_eval_frames))
                        late_margin = float(getattr(cfg.opt, "refine_late_acceptance_margin", 0.0))
                        is_late_frame = frame_idx >= late_start_frame
                        required_psnr = current_psnr + late_margin if is_late_frame else (current_psnr - acceptance_margin)
                        accept_refine = post_refine_psnr_val >= required_psnr

                        if accept_refine:
                            refine_scheduler["accepted_count"] += 1
                            stream_gs = stream_gs_candidate
                            psnrs[-1] = post_refine_psnr_val
                            out_images[-1] = render_image.detach().cpu()
                            out["3dgs"][-1] = stream_gs
                        else:
                            trust_ratio = _compute_trust_region_commit_ratio(
                                cfg,
                                post_refine_psnr_val,
                                required_psnr,
                                gate_weight=gate_weight,
                                worst_delta=post_refine_psnr_val - current_psnr,
                            )
                            if trust_ratio > 0.0:
                                blended_stream = _blend_stream_gaussians(
                                    stream_gs_before,
                                    stream_gs_candidate,
                                    trust_ratio,
                                )
                                if blended_stream is None:
                                    refine_scheduler["rejected_count"] += 1
                                    stream_gs = stream_gs_before
                                    print(
                                        f"[refine][trust-skip] frame={frame_idx} "
                                        f"reason=topology_mismatch before_n={stream_gs_before.xyz.shape[0]} "
                                        f"candidate_n={stream_gs_candidate.xyz.shape[0]}"
                                    )
                                else:
                                    stream_gs = blended_stream
                                    out["3dgs"][-1] = stream_gs

                                    trust_render_pkg = forward_single_view(
                                        stream_gs,
                                        cam,
                                        batch["background_color"][0],
                                        sh_degree=cfg.data.data.max_sh_degree,
                                    )
                                    trust_render_image = torch.clamp(
                                        trust_render_pkg["images_pred"],
                                        0,
                                        1,
                                    )
                                    trust_psnr = -10 * torch.log10(
                                        torch.mean((trust_render_image - gt_image) ** 2).clamp(min=1e-12)
                                    )
                                    trust_psnr_val = float(trust_psnr.item())

                                    refine_scheduler["trust_region_commits"] += 1
                                    refine_scheduler["trust_region_ratio_sum"] += trust_ratio
                                    if trust_psnr_val >= (current_psnr - acceptance_margin):
                                        refine_scheduler["trust_region_improved_count"] += 1
                                        refine_scheduler["accepted_count"] += 1

                                    psnrs[-1] = trust_psnr_val
                                    out_images[-1] = trust_render_image.detach().cpu()
                                    print(
                                        f"[refine][trust] frame={frame_idx} ratio={trust_ratio:.3f} "
                                        f"pre_psnr={current_psnr:.4f} post_psnr={post_refine_psnr_val:.4f} "
                                        f"blended_psnr={trust_psnr_val:.4f}"
                                    )
                            else:
                                refine_scheduler["rejected_count"] += 1
                                stream_gs = stream_gs_before
                                print(
                                    f"[refine][reject] frame={frame_idx} pre_psnr={current_psnr:.4f} "
                                    f"post_psnr={post_refine_psnr_val:.4f} margin={acceptance_margin:.4f}"
                                )
                else:
                    stream_gs = stream_gs_before

        if cfg.opt.free_view:
            #generate free view
            start_view = idx*cfg.opt.eval_batch_size
            for i in range(len(out["3dgs"])):
                gs = out["3dgs"][i]
                c2w = dataset.free_poses[start_view+i].to("cuda")
                # c2w = batch["c2w_output"][0,0]                

                # print(c2w)
                FOV = batch["FOV"][0]

                cam = Camera.from_c2w(c2w, FOV, batch['resolution'][0])
                if gs_model_free is None:
                    gs_model_free = igs.find(cfg.opt.gs_model_cls)(cfg.opt.gs_model)
                gs_model_free.load_fromstream(gs, cfg.opt.training_lr, refine_item=cfg.opt.refine_item, mask=big_mask)

                render_pkg = forward_single_view(gs_model_free, cam, batch['background_color'][0], sh_degree=cfg.data.data.max_sh_degree)
                render_image, depth_pred_ = render_pkg["images_pred"], render_pkg["depth_pred"]
                free_views.append(render_image)


        perframe_times[-1]+=time.time()-start_time # add key-frame refine time to per-frame time
        historry_state = out.get("motion_feature", None)




    print("avg psnrs:", np.mean(psnrs))
    total_time = pbar.format_dict['elapsed'] # use all the time, same with the paper report
    print("total time", total_time)
    print("per frame train time:", total_time/len(psnrs))
    refine_stats = {}
    if refine_scheduler is not None:
        candidate_gate_calls = int(refine_scheduler.get("candidate_gate_calls", 0))
        candidate_gate_pass = int(refine_scheduler.get("candidate_gate_pass", 0))
        candidate_gate_fail = int(refine_scheduler.get("candidate_gate_fail", 0))
        dynamic_calls = int(refine_scheduler.get("dynamic_calls", 0))
        avg_dynamic_strength = 0.0
        avg_dynamic_lr_scale = 0.0
        avg_dynamic_iterations = 0.0
        if dynamic_calls > 0:
            avg_dynamic_strength = float(refine_scheduler.get("dynamic_strength_sum", 0.0)) / dynamic_calls
            avg_dynamic_lr_scale = float(refine_scheduler.get("dynamic_lr_scale_sum", 0.0)) / dynamic_calls
            avg_dynamic_iterations = float(refine_scheduler.get("dynamic_iter_sum", 0.0)) / dynamic_calls

        refine_stats = {
            "mode": refine_scheduler["mode"],
            "trigger_count": refine_scheduler["trigger_count"],
            "trigger_by_metadata": refine_scheduler["trigger_by_metadata"],
            "trigger_by_novelty": refine_scheduler["trigger_by_novelty"],
            "trigger_by_max_gap": refine_scheduler["trigger_by_max_gap"],
            "accepted_count": refine_scheduler["accepted_count"],
            "rejected_count": refine_scheduler["rejected_count"],
            "psnr_drop_thresh": refine_scheduler["psnr_drop_thresh"],
            "mask_ratio_thresh": refine_scheduler["mask_ratio_thresh"],
            "min_frame_gap": refine_scheduler["min_frame_gap"],
            "max_frame_gap": refine_scheduler["max_frame_gap"],
            "min_refine_frame": refine_scheduler["min_refine_frame"],
            "candidate_gate_enabled": bool(getattr(cfg.opt, "refine_candidate_gate_enable", True)),
            "candidate_gate_calls": candidate_gate_calls,
            "candidate_gate_pass": candidate_gate_pass,
            "candidate_gate_fail": candidate_gate_fail,
            "candidate_gate_soft_calls": int(refine_scheduler.get("candidate_gate_soft_calls", 0)),
            "avg_candidate_gate_weight": (
                float(refine_scheduler.get("candidate_gate_weight_sum", 0.0)) / candidate_gate_calls
                if candidate_gate_calls > 0
                else 0.0
            ),
            "avg_candidate_gate_raw_score": (
                float(refine_scheduler.get("candidate_gate_raw_score_sum", 0.0)) / candidate_gate_calls
                if candidate_gate_calls > 0
                else 0.0
            ),
            "trust_region_enabled": bool(getattr(cfg.opt, "refine_trust_region_enable", False)),
            "trust_region_commits": int(refine_scheduler.get("trust_region_commits", 0)),
            "avg_trust_region_commit_ratio": (
                float(refine_scheduler.get("trust_region_ratio_sum", 0.0))
                / max(1, int(refine_scheduler.get("trust_region_commits", 0)))
            ),
            "trust_region_improved_count": int(refine_scheduler.get("trust_region_improved_count", 0)),
            "dynamic_enabled": bool(getattr(cfg.opt, "dynamic_refine_enable", False)),
            "dynamic_calls": dynamic_calls,
            "avg_dynamic_strength": avg_dynamic_strength,
            "avg_dynamic_lr_scale": avg_dynamic_lr_scale,
            "avg_dynamic_iterations": avg_dynamic_iterations,
            "band_refine_enabled": bool(getattr(cfg.opt, "band_refine_enable", False)),
            "band_refine_calls": int(refine_scheduler.get("band_refine_calls", 0)),
            "band_refine_peak_calls": int(refine_scheduler.get("band_refine_peak_calls", 0)),
            "band_refine_tail_calls": int(refine_scheduler.get("band_refine_tail_calls", 0)),
            "band_refine_peak_start": int(getattr(cfg.opt, "band_refine_peak_start", 21)),
            "band_refine_peak_end": int(getattr(cfg.opt, "band_refine_peak_end", 30)),
            "band_refine_tail_start": int(getattr(cfg.opt, "band_refine_tail_start", 41)),
            "band_refine_peak_lr_mult": float(getattr(cfg.opt, "band_refine_peak_lr_mult", 1.0)),
            "band_refine_peak_iter_mult": float(getattr(cfg.opt, "band_refine_peak_iter_mult", 1.0)),
            "band_refine_tail_lr_mult": float(getattr(cfg.opt, "band_refine_tail_lr_mult", 1.0)),
            "band_refine_tail_iter_mult": float(getattr(cfg.opt, "band_refine_tail_iter_mult", 1.0)),
            "late_acceptance_start_ratio": float(getattr(cfg.opt, "refine_late_acceptance_start_ratio", 1.1)),
            "late_acceptance_margin": float(getattr(cfg.opt, "refine_late_acceptance_margin", 0.0)),
            "eval_seed": eval_seed,
        }

    result = {
        'psnr': {f"frame_{i+1}": psnrs[i] for i in range(len(psnrs))},
        "avg": np.mean(psnrs),
        "total_time": total_time,
        "mask_num": mask_num,
        "points_num": points_num,
        "fps": fps,
        "per_frame_times": perframe_times,
        "refine_stats": refine_stats,
    }
    resultes_path = f'{cfg.opt.workspace}/results.json'
    with open(resultes_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False,indent=4)
    os.makedirs(f'{cfg.opt.workspace}/eval_pred/', exist_ok=True)
    for idx, img in enumerate(out_images):
        torchvision.utils.save_image(img, f'{cfg.opt.workspace}/eval_pred/train_pred_images_{idx+1}.png')
    
    if cfg.opt.free_view:
        os.makedirs(f'{cfg.opt.workspace}/free_views/', exist_ok=True)
        for idx, img in enumerate(free_views):
            torchvision.utils.save_image(img, f'{cfg.opt.workspace}/free_views/train_pred_images_{idx+1}.png')


def transpose_2_write(img_tensor):
    #b v c h w
    assert len(img_tensor.shape) == 5
    c = img_tensor.shape[2]
    img_np = img_tensor.detach().cpu().numpy() # [B, V, 3, output_size, output_size]
    img_np = img_np.transpose(0, 3, 1, 4, 2).reshape(-1, img_np.shape[1] * img_np.shape[3], 3) # [B*output_size, V*output_size, 3]
    return img_np

if __name__ == "__main__":
    import argparse
    import subprocess
    from igs.utils.config import ExperimentConfig, load_config
    # from tgs.data import CustomImageOrbitDataset
    from igs.utils.misc import todevice, get_device

    parser = argparse.ArgumentParser("Triplane Gaussian Splatting")
    parser.add_argument("--config", required=True, help="path to config file")
    parser.add_argument("--out", default="outputs", help="path to output folder")
    parser.add_argument("--cam_dist", default=1.9, type=float, help="distance between camera center and scene center")
    parser.add_argument("--image_preprocess", action="store_true", help="whether to segment the input image by rembg and SAM")
    args, extras = parser.parse_known_args()

    device = get_device()

    cfg: ExperimentConfig = load_config(args.config, cli_args=extras)
    
    resume_cfg: ExperimentConfig = load_config(cfg.opt.resume_cfg)
    cfg.system = resume_cfg.system
    
    os.makedirs(cfg.opt.workspace,exist_ok=True)
    # convert ExperimentConfig to DictConfig

    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    # save as yaml
    with open(os.path.join(cfg.opt.workspace,'experiment_config.yaml'), 'w') as f:
        OmegaConf.save(config=cfg_dict, f=f)

    ic.disable()

    with torch.no_grad():
        infer(cfg)






