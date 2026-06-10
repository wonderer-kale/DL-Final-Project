# import tyro
import time
from dataclasses import dataclass, field
import os

os.environ['NCCL_BLOCKING_WAIT'] = '0'  # not to enforce timeout
os.environ["NCCL_P2P_DISABLE"] = '1'

import random
import numpy as np
import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
import accelerate.accelerator as accelerate_accelerator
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
from igs.utils.loss_utils import l1_loss, ssim, quaternion_loss
from igs.utils.general_utils import visualize_flow, build_rotation, quaternion_to_rotation_vector
import torch.nn as nn
import igs
from icecream import ic
from tqdm import tqdm
from kiui.lpips import LPIPS
from torchvision.utils import flow_to_image
from torch_cluster import fps, knn

# Suppress Accelerate's kernel-version warning on managed hosts where kernel upgrade is not feasible.
accelerate_accelerator.check_os_kernel = lambda: None


# ### Regularization implementation ###
def compute_translation_regularization(
    gs_list,
    trans_robust_eps: float = 1e-4,
    trans_norm_by_radius: bool = False,
    radii: Optional[torch.Tensor] = None,
):
    """Compute robust translation regularization from per-Gaussian displacement.

    gs_list: list of per-batch GaussianModel returned by renderer via out["3dgs"].
    """
    loss_sum = None
    valid = 0

    for b, gs in enumerate(gs_list):
        dmu = gs.resi_xyz
        if dmu is None or dmu.numel() == 0:
            continue

        if dmu.ndim != 2 or dmu.shape[-1] != 3:
            continue

        finite_mask = torch.isfinite(dmu).all(dim=-1)
        if not finite_mask.any():
            continue
        dmu = dmu[finite_mask]

        # Charbonnier on displacement magnitude: sqrt(||dmu||^2 + eps^2)
        mag = torch.sqrt((dmu ** 2).sum(dim=-1) + trans_robust_eps ** 2)
        mag = torch.nan_to_num(mag, nan=0.0, posinf=1e6, neginf=0.0)

        if trans_norm_by_radius and radii is not None:
            radius = radii[b].to(mag)
            if radius.ndim > 0 and radius.shape[0] == finite_mask.shape[0]:
                radius = radius[finite_mask]
            mag = mag / (radius + 1e-6)
            mag = torch.nan_to_num(mag, nan=0.0, posinf=1e6, neginf=0.0)

        cur = mag.mean()
        if not torch.isfinite(cur):
            continue
        loss_sum = cur if loss_sum is None else (loss_sum + cur)
        valid += 1

    if valid == 0:
        # Keep graph/type/device consistent when no valid residual exists.
        if len(gs_list) > 0:
            return gs_list[0].xyz.new_tensor(0.0)
        return torch.tensor(0.0)

    return loss_sum / valid


# ### Regularization implementation ###
def get_trans_warmup_scale(step_ratio: float, warmup_ratio: float) -> float:
    if warmup_ratio <= 0:
        return 1.0
    if step_ratio <= 0:
        return 0.0
    if step_ratio >= warmup_ratio:
        return 1.0
    return step_ratio / warmup_ratio


def compute_temporal_acceleration_regularization(
    gs_list,
    scene_names,
    cur_frame_ids,
    next_frame_ids,
    temporal_motion_cache: Dict[Tuple[str, int, int], torch.Tensor],
    temporal_accel_eps: float = 1e-4,
):
    """Penalize change of frame-pair mean motion between adjacent temporal pairs.

    For pair (t -> t+delta), this compares current mean translation to cached
    mean translation from pair (t-delta -> t) when available.
    """
    loss_sum = None
    valid = 0

    if scene_names is None or cur_frame_ids is None or next_frame_ids is None:
        if len(gs_list) > 0:
            return gs_list[0].xyz.new_tensor(0.0)
        return torch.tensor(0.0)

    for b, gs in enumerate(gs_list):
        dmu = gs.resi_xyz
        if dmu is None or dmu.numel() == 0:
            continue

        if dmu.ndim != 2 or dmu.shape[-1] != 3:
            continue

        finite_mask = torch.isfinite(dmu).all(dim=-1)
        if not finite_mask.any():
            continue
        dmu = dmu[finite_mask]

        if b >= len(scene_names):
            continue

        scene_name = str(scene_names[b])
        cur_id = int(cur_frame_ids[b].item() if torch.is_tensor(cur_frame_ids[b]) else cur_frame_ids[b])
        next_id = int(next_frame_ids[b].item() if torch.is_tensor(next_frame_ids[b]) else next_frame_ids[b])

        if cur_id < 0 or next_id < 0:
            continue

        mean_motion = dmu.mean(dim=0)
        if not torch.isfinite(mean_motion).all():
            continue
        delta = next_id - cur_id
        prev_key = (scene_name, cur_id - delta, cur_id)

        if prev_key in temporal_motion_cache:
            prev_motion = temporal_motion_cache[prev_key].to(mean_motion)
            diff = mean_motion - prev_motion
            if not torch.isfinite(diff).all():
                continue
            cur_loss = torch.sqrt((diff ** 2).sum() + temporal_accel_eps ** 2)
            if not torch.isfinite(cur_loss):
                continue
            loss_sum = cur_loss if loss_sum is None else (loss_sum + cur_loss)
            valid += 1

        cur_key = (scene_name, cur_id, next_id)
        temporal_motion_cache[cur_key] = mean_motion.detach().cpu()

    if valid == 0:
        if len(gs_list) > 0:
            return gs_list[0].xyz.new_tensor(0.0)
        return torch.tensor(0.0)

    return loss_sum / valid


def compute_rot_trans_consistency_regularization(
    gs_list,
    rot_trans_eps: float = 1e-4,
    rot_trans_max_points: int = 4096,
):
    """Couple residual rotation and translation with a rigid-motion proxy."""
    loss_sum = None
    valid = 0

    for gs in gs_list:
        dmu = gs.resi_xyz
        drot = gs.resi_rotation
        xyz = gs.xyz
        if dmu is None or drot is None or xyz is None or dmu.numel() == 0 or drot.numel() == 0:
            continue

        if dmu.ndim != 2 or drot.ndim != 2 or xyz.ndim != 2:
            continue
        if dmu.shape[-1] != 3 or xyz.shape[-1] != 3 or drot.shape[-1] != 4:
            continue

        # Some scenes can expose mismatched residual lengths; truncate to shared prefix.
        n_points = min(int(xyz.shape[0]), int(dmu.shape[0]), int(drot.shape[0]))
        if n_points <= 0:
            continue

        xyz = xyz[:n_points]
        dmu = dmu[:n_points]
        drot = drot[:n_points]

        finite_mask = (
            torch.isfinite(xyz).all(dim=-1)
            & torch.isfinite(dmu).all(dim=-1)
            & torch.isfinite(drot).all(dim=-1)
        )
        if not finite_mask.any():
            continue
        xyz = xyz[finite_mask]
        dmu = dmu[finite_mask]
        drot = drot[finite_mask]
        n_points = int(xyz.shape[0])
        if n_points <= 0:
            continue

        if n_points > rot_trans_max_points:
            keep = torch.randperm(n_points, device=xyz.device)[:rot_trans_max_points]
        else:
            keep = torch.arange(n_points, device=xyz.device)

        dmu_sel = dmu[keep]
        xyz_prev = xyz[keep] - dmu_sel
        drot_sel = F.normalize(drot[keep], dim=-1, eps=1e-8)

        # Convert quaternion residual into a local angular displacement vector.
        omega = quaternion_to_rotation_vector(drot_sel)
        safe_mask = (
            torch.isfinite(omega).all(dim=-1)
            & torch.isfinite(dmu_sel).all(dim=-1)
            & torch.isfinite(xyz_prev).all(dim=-1)
        )
        if not safe_mask.any():
            continue
        omega = omega[safe_mask]
        dmu_sel = dmu_sel[safe_mask]
        xyz_prev = xyz_prev[safe_mask]

        xyz_centered = xyz_prev - xyz_prev.mean(dim=0, keepdim=True)
        dmu_rigid = torch.cross(omega, xyz_centered, dim=-1)

        diff = dmu_sel - dmu_rigid
        per_point = torch.sqrt((diff ** 2).sum(dim=-1) + rot_trans_eps ** 2)
        per_point = per_point[torch.isfinite(per_point)]
        if per_point.numel() == 0:
            continue
        cur_loss = per_point.mean()
        if not torch.isfinite(cur_loss):
            continue
        loss_sum = cur_loss if loss_sum is None else (loss_sum + cur_loss)
        valid += 1

    if valid == 0:
        if len(gs_list) > 0:
            return gs_list[0].xyz.new_tensor(0.0)
        return torch.tensor(0.0)

    return loss_sum / valid


def select_grad_monitor_params(
    model: torch.nn.Module,
    name_filters: Optional[List[str]] = None,
):
    """Select trainable parameters whose names contain any token in name_filters."""
    named_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name_filters and len(name_filters) > 0:
            if not any(token in name for token in name_filters):
                continue
        named_params.append((name, param))
    return named_params


def compute_term_grad_norm(
    term_loss: torch.Tensor,
    named_params: List[Tuple[str, torch.nn.Parameter]],
) -> float:
    """Compute L2 norm of gradients induced by a single term loss on selected params."""
    if term_loss is None or len(named_params) == 0:
        return 0.0

    grads = torch.autograd.grad(
        term_loss,
        [p for _, p in named_params],
        retain_graph=True,
        allow_unused=True,
    )

    total_sq = None
    for g in grads:
        if g is None:
            continue
        cur_sq = (g.detach().float() ** 2).sum()
        total_sq = cur_sq if total_sq is None else (total_sq + cur_sq)

    if total_sq is None:
        return 0.0
    return torch.sqrt(total_sq).item()

def saveRuntimeCode(dst: str) -> None:
    if os.path.exists(dst):
        print("backup path exists, failed")
        return
    additionalIgnorePatterns = [
        '.git',
        '.gitignore',
        'IGS_data',
        'igs_data',
        'IGS_data*',
        'igs_data*',
        'logs',
        'release',
        'tensorboard_logs',
        'AGMnet_train_log',
        'agmnet_training_log',
        '.venv',
        '__MACOSX',
    ]
    ignorePatterns = set()
    ROOT = '.'
    with open(os.path.join(ROOT, '.gitignore')) as gitIgnoreFile:
        for line in gitIgnoreFile:
            if not line.startswith('#'):
                if line.endswith('\n'):
                    line = line[:-1]
                if line.endswith('/'):
                    line = line[:-1]
                ignorePatterns.add(line)
    ignorePatterns = list(ignorePatterns)
    for additionalPattern in additionalIgnorePatterns:
        ignorePatterns.append(additionalPattern)

    log_dir = pathlib.Path(__file__).parent.resolve()

    try:
        shutil.copytree(log_dir, dst, ignore=shutil.ignore_patterns(*ignorePatterns),dirs_exist_ok=True)
        print('Backup Finished!')
    except Exception as e:
        # Do not block training on best-effort backup failures (e.g. low disk space).
        print(f'[WARN] Runtime backup failed, continue training without backup: {e}')


@dataclass
class OptConfig:
    compute_environment: str = "LOCAL_MACHINE"
    debug: bool = False
    distributed_type: str = "MULTI_GPU"
    downcast_bf16: str = "no"
    machine_rank: int = 0
    main_training_function: str = "main"
    mixed_precision: str = "fp16"
    num_machines: int = 1
    num_processes: int = 4
    rdzv_backend: str = "static"
    same_network: bool = True
    tpu_env: list = field(default_factory=list)
    tpu_use_cluster: bool = False
    tpu_use_sudo: bool = False
    use_cpu: bool = False
    gradient_accumulation_steps: int = 1
    resume: Optional[str] = None
    resume_opt: Optional[str] = None

    data_mode: str = "s3"
    batch_size: int = 8
    lr: float = 4e-4
    num_workers: int = 4  # Assuming batch_size is 8
    num_epochs: int = 30
    workspace: str = "/workspace"

    lambda_lpips: float = 0
    lambda_ssim : float = 0
    lambda_flow : float = 0
    lambda_render_flow : float = 0
    lambda_rgb : float = 1
    lambda_gstream: float = 0
    lambda_rigid: float = 0.1

    # ### Regularization implementation ###
    lambda_trans: float = 0.02
    trans_warmup_ratio: float = 0.2
    trans_robust_eps: float = 1e-4
    trans_norm_by_radius: bool = False

    enable_temporal_accel: bool = False
    lambda_temporal_accel: float = 0.04
    temporal_accel_eps: float = 1e-4

    enable_rot_trans_consistency: bool = False
    lambda_rot_trans_consistency: float = 0.01
    rot_trans_eps: float = 1e-4
    rot_trans_max_points: int = 4096

    grad_monitor_enabled: bool = False
    grad_monitor_interval: int = 200
    grad_monitor_name_filters: List[str] = field(
        default_factory=lambda: ["transformer", "triplane_encoder", "render"]
    )

    gradient_clip: float = 1.0

    image_list: Any = ""
    background_color: Tuple[float, float, float] = field(
        default_factory=lambda: (1.0, 1.0, 1.0)
    )
    relative_pose: bool = False

    debug:bool = False
    project:str = "obja-lvis"
    exp_name:str = "test"

    start_epoch:int = 0

    flow_cls: str = ""
    flow: dict = field(default_factory=dict)

    different_lr: bool = False


def main(cfg, accelerator):    
    opt: OptConfig = parse_structured(OptConfig, cfg.opt)


    writer = None
    if accelerator.is_main_process and not opt.debug:
        writer = SummaryWriter(os.path.join(opt.workspace,"runs"))

    # model
    model = IGS(cfg.system)

    start_epoch = 0

    if opt.resume is not None:
        start_epoch = opt.start_epoch

        if opt.resume.endswith('safetensors'):
            ckpt = load_file(opt.resume, device='cpu')
        else:
            ckpt = torch.load(opt.resume, map_location='cpu')

        state_dict = model.state_dict()
        # print(state_dict.keys(), ckpt.keys())
        for k, v in ckpt.items():
            if k in state_dict: 
                if state_dict[k].shape == v.shape:
                    state_dict[k].copy_(v)
                else:
                    accelerator.print(f'[WARN] mismatching shape for param {k}: ckpt {v.shape} != model {state_dict[k].shape}, ignored.')
            else:
                accelerator.print(f'[WARN] unexpected param {k}: {v.shape}')
        accelerator.print("load ckpt ok")

    train_dataset = igs.find(cfg.data.data_cls)(cfg.data.data, training=True)

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=opt.batch_size,
        shuffle=True, # false only debug
        num_workers=opt.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=train_dataset.collate
    )

    test_dataset = igs.find(cfg.data.data_cls)(cfg.data.data,training=False)

    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=opt.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=test_dataset.collate
    )
 

    if opt.different_lr:
        all_params = {name: param for name, param in model.named_parameters() if param.requires_grad}

        temporal_net_params = {name: param for name, param in all_params.items() if "temporal_net" in name}

        params = [
            {'params': temporal_net_params.values(), 'lr': opt.lr},
            {'params': [param for name, param in all_params.items() if name not in temporal_net_params], 'lr': 0.1*opt.lr}
        ]
        optimizer = torch.optim.AdamW(params, weight_decay=0.05, betas=(0.9, 0.95))

    else:
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=opt.lr, weight_decay=0.05, betas=(0.9, 0.95))

    total_steps = opt.num_epochs * len(train_dataloader)
    accelerator.print(opt.num_epochs,len(train_dataloader),total_steps)
    pct_start = 3000 / total_steps

    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=opt.lr, total_steps=total_steps, pct_start=pct_start)

    if opt.resume is not None:

        if opt.resume_opt is not None:
            ckpt_opt = torch.load(opt.resume_opt, map_location='cpu')
            optimizer.load_state_dict(ckpt_opt['optimizer_state_dict'])
            scheduler.load_state_dict(ckpt_opt['scheduler_state_dict'])

    # accelerate
    model, optimizer, train_dataloader, test_dataloader, scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, test_dataloader, scheduler
    )
    
    # if opt.lambda_flow >0:
    #     flow_model = igs.find(opt.flow_cls)(opt.flow)

    #     flow_model = accelerator.prepare(flow_model)
    #     flow_model.eval()
    #     flow_model.requires_grad_(False)
    
    if opt.lambda_lpips >0:
        lpips_loss = LPIPS(net="vgg")
        lpips_loss.requires_grad_(False)
        lpips_loss = accelerator.prepare(lpips_loss)
        lpips_loss.requires_grad_(False)

    temporal_motion_cache: Dict[Tuple[str, int, int], torch.Tensor] = {}

   
    for epoch in range(start_epoch, opt.num_epochs):
        # train
        model.train()
        total_loss = 0
        total_psnr = 0
        epoch_loss_terms = {}
        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch}", disable=not accelerator.is_local_main_process)
        
        for i, data in enumerate(train_dataloader):

            with accelerator.accumulate(model):
                optimizer.zero_grad()
                loss = 0
                step_ratio = (epoch + i / len(train_dataloader)) / opt.num_epochs

                image_shape = data["cur_images_input"].shape
                cur_images_input = data["cur_images_input"].reshape((-1, *image_shape[-3:]))
                next_images_input = data["next_images_input"].reshape((-1, *image_shape[-3:]))
                
                cur_images_input = F.interpolate(cur_images_input, size=(cfg.data.data.input_height, cfg.data.data.input_width), mode='bilinear', align_corners=False)
                next_images_input = F.interpolate(next_images_input, size=(cfg.data.data.input_height, cfg.data.data.input_width), mode='bilinear', align_corners=False)
                data["cur_images_input"] = cur_images_input.reshape((*image_shape[:-2], cfg.data.data.input_height, cfg.data.data.input_width))

                data["next_images_input"] = next_images_input.reshape((*image_shape[:-2], cfg.data.data.input_height, cfg.data.data.input_width))
                data['images_output'].to("cpu")
                out = model(data)
                pred_images = out['images_pred'] # [B, V, C, output_size, output_size]

                gt_images = data['images_output'].to("cuda") # [B, V, 3, output_size, output_size], ground-truth novel views

               
                if opt.lambda_rgb >0:

                    loss_mse = l1_loss(pred_images, gt_images)
                    out["loss_mse"] = loss_mse.item()
                    loss = loss + opt.lambda_rgb * loss_mse

                if opt.lambda_ssim >0:
                    img1 = rearrange(pred_images, " B V C H W -> (B V) C H W")
                    img2 = rearrange(gt_images, " B V C H W -> (B V) C H W")
                    ssim_value, ssim_map = ssim(img1, img2)

                    loss_ssim = 1.0 - ssim_value
                    out['loss_ssim'] = loss_ssim.item()
                    loss = loss + opt.lambda_ssim*loss_ssim

                if opt.lambda_lpips > 0:
                    loss_lpips = lpips_loss(

                        # downsampled to at most 256 to reduce memory cost
                        F.interpolate(gt_images.view(-1, 3,cfg.data.data.output_height, cfg.data.data.output_width) * 2 - 1, (256, 256), mode='bilinear', align_corners=False), 
                        F.interpolate(pred_images.view(-1, 3,cfg.data.data.output_height, cfg.data.data.output_width) * 2 - 1, (256, 256), mode='bilinear', align_corners=False),
                    ).mean()
                    out['loss_lpips'] = loss_lpips.item()
                    loss = loss + opt.lambda_lpips * loss_lpips

                reg_scale = get_trans_warmup_scale(step_ratio, opt.trans_warmup_ratio)

                # ### Regularization implementation ###
                if opt.lambda_trans > 0:
                    loss_trans = compute_translation_regularization(
                        out["3dgs"],
                        trans_robust_eps=opt.trans_robust_eps,
                        trans_norm_by_radius=opt.trans_norm_by_radius,
                        radii=data.get("radius", None),
                    )
                    loss_trans_weight = opt.lambda_trans * reg_scale
                    loss_trans_contrib = loss_trans * loss_trans_weight
                    # Keep tensor contribution in-graph for backward; store scalar values for logging.
                    loss = loss + loss_trans_contrib
                    out["loss_trans"] = loss_trans.item()
                    out["loss_trans_weight"] = float(loss_trans_weight)
                    out["loss_trans_contrib"] = loss_trans_contrib.item()

                if opt.enable_temporal_accel and opt.lambda_temporal_accel > 0:
                    loss_temporal_accel = compute_temporal_acceleration_regularization(
                        out["3dgs"],
                        scene_names=data.get("scene_name", None),
                        cur_frame_ids=data.get("cur_frame_id", None),
                        next_frame_ids=data.get("next_frame_id", None),
                        temporal_motion_cache=temporal_motion_cache,
                        temporal_accel_eps=opt.temporal_accel_eps,
                    )
                    loss_temporal_accel_weight = opt.lambda_temporal_accel * reg_scale
                    loss_temporal_accel_contrib = (
                        loss_temporal_accel * loss_temporal_accel_weight
                    )
                    loss = loss + loss_temporal_accel_contrib
                    out["loss_temporal_accel"] = loss_temporal_accel.item()
                    out["loss_temporal_accel_weight"] = float(loss_temporal_accel_weight)
                    out["loss_temporal_accel_contrib"] = loss_temporal_accel_contrib.item()

                if opt.enable_rot_trans_consistency and opt.lambda_rot_trans_consistency > 0:
                    loss_rot_trans_consistency = compute_rot_trans_consistency_regularization(
                        out["3dgs"],
                        rot_trans_eps=opt.rot_trans_eps,
                        rot_trans_max_points=opt.rot_trans_max_points,
                    )
                    loss_rot_trans_consistency_weight = (
                        opt.lambda_rot_trans_consistency * reg_scale
                    )
                    loss_rot_trans_consistency_contrib = (
                        loss_rot_trans_consistency * loss_rot_trans_consistency_weight
                    )
                    loss = loss + loss_rot_trans_consistency_contrib
                    out["loss_rot_trans_consistency"] = loss_rot_trans_consistency.item()
                    out["loss_rot_trans_consistency_weight"] = float(
                        loss_rot_trans_consistency_weight
                    )
                    out["loss_rot_trans_consistency_contrib"] = (
                        loss_rot_trans_consistency_contrib.item()
                    )

                nonfinite_loss_flag = torch.tensor(
                    float(not torch.isfinite(loss.detach())),
                    device=loss.device,
                )
                nonfinite_loss_flag = accelerator.reduce(nonfinite_loss_flag, reduction="max")
                if nonfinite_loss_flag.item() > 0:
                    if accelerator.is_main_process:
                        print(f"[WARN] skip step due to non-finite loss at epoch={epoch}, iter={i}")
                    optimizer.zero_grad(set_to_none=True)
                    continue

                try:
                    accelerator.backward(loss)
                except:
                    print("idx", data["idx"])
                    print("loss", loss)
                    for k in out:
                        if "loss" in k:
                            print(k, out[k])
                    accelerator.save_state(f'{opt.workspace}/error')
                    raise RuntimeError("Loss backward")

                with torch.no_grad():
                    psnr = -10 * torch.log10(torch.mean((pred_images.detach() - gt_images) ** 2))


                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), opt.gradient_clip)
                

                optimizer.step()
                scheduler.step()
                total_loss += loss.detach()
                total_psnr += psnr.detach()

                for key, value in out.items():
                    if "loss" not in key:
                        continue
                    epoch_loss_terms[key] = epoch_loss_terms.get(key, 0.0) + float(value)

            if accelerator.is_main_process:

                with torch.no_grad():
                    if i>0 and i%10 ==0:
                        progress_bar.set_postfix({'loss': loss.item()})
                        progress_bar.update(10)

                    if i % 100 == 0:

                        
                        mem_free, mem_total = torch.cuda.mem_get_info()  

                        loss_dict = {k:v for k,v in out.items() if "loss" in k}
                        loss_output = ""
                        for k in loss_dict:
                            loss_output += f"{k}:{loss_dict[k]:6f} "

                        print(f"[INFO] {i}/{len(train_dataloader)} mem: {(mem_total-mem_free)/1024**3:.2f}/{mem_total/1024**3:.2f}G lr: {scheduler.get_last_lr()[0]:.7f} step_ratio: {step_ratio:.4f} loss: {loss.item():.6f}", loss_output)

                        if writer is not None:
                            global_step = epoch * len(train_dataloader) + i
                            writer.add_scalar("train/loss_total", loss.item(), global_step) #日志中记录x在第step i 的值
                            writer.add_scalar("train_loss", loss.item(), global_step) # backward compatibility
                            for key, value in loss_dict.items():
                                writer.add_scalar(f"train/{key}", value, global_step)
            
                    # save log images
                    # if i % 500 == 0:

                    #     if len(gt_images.shape)==6:
                    #         gt_images = gt_images[:,-1]
                    #         pred_images = pred_images[:,-1]

                    #     gt_images = gt_images.detach().cpu().numpy() # [B, V, 3, output_size, output_size]
                    #     gt_images = gt_images.transpose(0, 3, 1, 4, 2).reshape(-1, gt_images.shape[1] * gt_images.shape[4], 3) # [B*output_size, V*output_size, 3]
                    #     kiui.write_image(f'{opt.workspace}/train_gt/train_gt_images_{epoch}_{i}.jpg', gt_images)
   

                    #     pred_images = pred_images.detach().cpu().numpy() # [B, V, 3, output_size, output_size]
                    #     pred_images = pred_images.transpose(0, 3, 1, 4, 2).reshape(-1, pred_images.shape[1] * pred_images.shape[4], 3)
                    #     pred_images = np.clip(pred_images, 0.0 ,1.0)
                    #     kiui.write_image(f'{opt.workspace}/train_pred/train_pred_images_{epoch}_{i}.jpg', pred_images)
                        
                    #     error_map = abs(pred_images - gt_images).mean(axis=-1)[...,np.newaxis]

                    #     kiui.write_image(f'{opt.workspace}/error_map/err_map_{epoch}_{i}.jpg', error_map)
                        
                    #     if opt.lambda_ssim >0:
                    #         ssim_map = torch.linalg.norm(ssim_map +1 /2, dim=1, keepdim=True)
                    #         ssim_map = rearrange(ssim_map, "(B V) C H W -> B V C H W", V =cfg.data.data.num_output_views).detach().cpu().numpy()
                            
                    #         ssim_map = ssim_map.transpose(0, 3, 1, 4, 2).reshape(-1, ssim_map.shape[1] * ssim_map.shape[4], 1)
                    #         ssim_map = np.clip(ssim_map, 0.0, 1.0)
                    #         kiui.write_image(f'{opt.workspace}/ssim_map/ssim_map_{epoch}_{i}.jpg', ssim_map)
                               
        total_loss = accelerator.gather_for_metrics(total_loss).mean()
        total_psnr = accelerator.gather_for_metrics(total_psnr).mean()#聚合所有process上的指标
        if accelerator.is_main_process:
            total_loss /= len(train_dataloader)
            total_psnr /= len(train_dataloader)
            accelerator.print(f"[train] epoch: {epoch} loss: {total_loss.item():.6f} psnr: {total_psnr.item():.4f}")
            if writer is not None:
                writer.add_scalar("train_epoch/loss_total", total_loss.item(), epoch) #日志中记录x在第step i 的值
                writer.add_scalar("total_loss", total_loss.item(), epoch) # backward compatibility
                writer.add_scalar("train_epoch/psnr", total_psnr.item(), epoch) #日志中记录x在第step i 的值
                writer.add_scalar("total_psnr", total_psnr.item(), epoch) # backward compatibility

                for key, value in epoch_loss_terms.items():
                    writer.add_scalar(f"train_epoch/{key}", value / len(train_dataloader), epoch)
        # checkpoint
        # if epoch % 10 == 0 or epoch == opt.num_epochs - 1:
        accelerator.wait_for_everyone()
        ckpt_path = os.path.join(opt.workspace,str(epoch))
        accelerator.save_model(model, ckpt_path,safe_serialization=False)

        checkpoint = {
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        }
        torch.save(checkpoint, os.path.join(ckpt_path,"optim.pth"))

        # eval
        with torch.no_grad():
            model.eval()
            total_psnr = 0
            for i, data in enumerate(test_dataloader):

                image_shape = data["cur_images_input"].shape
                cur_images_input = data["cur_images_input"].reshape((-1, *image_shape[-3:]))
                next_images_input = data["next_images_input"].reshape((-1, *image_shape[-3:]))
                
                cur_images_input = F.interpolate(cur_images_input, size=(cfg.data.data.input_height, cfg.data.data.input_width), mode='bilinear', align_corners=False)
                next_images_input = F.interpolate(next_images_input, size=(cfg.data.data.input_height, cfg.data.data.input_width), mode='bilinear', align_corners=False)
                data["cur_images_input"] = cur_images_input.reshape((*image_shape[:-2], cfg.data.data.input_height, cfg.data.data.input_width))

                data["next_images_input"] = next_images_input.reshape((*image_shape[:-2], cfg.data.data.input_height, cfg.data.data.input_width))
 

                out = model(data)
                pred_images = out['images_pred'] # [B, V, C, output_size, output_size]


                gt_images = data['images_output'] # [B, V, 3, output_size, output_size], ground-truth novel views

                bg_color = data["background_color"]
                psnr = -10 * torch.log10(torch.mean((pred_images.detach() - gt_images) ** 2))

                # psnr = out['psnr']
                total_psnr += psnr.detach()
                
                # save some images
                if accelerator.is_main_process:
                    if len(gt_images.shape)==6:
                        gt_images=gt_images[:,0]
                        pred_images = pred_images[:,0]
                    
                    #only save first of a batch
                    gt_images = gt_images[:1]
                    pred_images = pred_images[:1]

                    gt_images = gt_images.detach().cpu().numpy() # [B, V, 3, output_size, output_size]
                    gt_images = gt_images.transpose(0, 3, 1, 4, 2).reshape(-1, gt_images.shape[1] * gt_images.shape[4], 3) # [B*output_size, V*output_size, 3]
                    kiui.write_image(f'{opt.workspace}/eval_gt/eval_gt_images_{epoch}_{i}.jpg', gt_images)

                    pred_images = pred_images.detach().cpu().numpy() # [B, V, 3, output_size, output_size]
                    pred_images = pred_images.transpose(0, 3, 1, 4, 2).reshape(-1, pred_images.shape[1] * pred_images.shape[4], 3)
                    kiui.write_image(f'{opt.workspace}/eval_pred/eval_pred_images_{epoch}_{i}.jpg', pred_images)



            total_psnr = accelerator.gather_for_metrics(total_psnr).mean()
            if accelerator.is_main_process:
                total_psnr /= len(test_dataloader)
                accelerator.print(f"[eval] epoch: {epoch} psnr: {total_psnr.item():.4f}")
                if writer is not None:
                    writer.add_scalar("eval_psnr", total_psnr.item(), epoch) #日志中记录x在第step i 的值



if __name__ == "__main__":
    import argparse
    import subprocess
    from igs.utils.config import ExperimentConfig, load_config
    from igs.utils.misc import todevice, get_device

    parser = argparse.ArgumentParser("Triplane Gaussian Splatting")
    parser.add_argument("--config", required=True, help="path to config file")
    parser.add_argument("--out", default="outputs", help="path to output folder")
    parser.add_argument("--cam_dist", default=1.9, type=float, help="distance between camera center and scene center")
    parser.add_argument("--image_preprocess", action="store_true", help="whether to segment the input image by rembg and SAM")
    args, extras = parser.parse_known_args()

    device = get_device()

    cfg: ExperimentConfig = load_config(args.config, cli_args=extras)

    accelerator = Accelerator(
        mixed_precision=cfg.opt.mixed_precision,
        gradient_accumulation_steps=cfg.opt.gradient_accumulation_steps,
    )


    if accelerator.is_main_process:

        os.makedirs(cfg.opt.workspace,exist_ok=True)


        # 将 ExperimentConfig 对象转换为 DictConfig
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        # 保存为 YAML 文件
        with open(os.path.join(cfg.opt.workspace,'experiment_config.yaml'), 'w') as f:
            OmegaConf.save(config=cfg_dict, f=f)

        saveRuntimeCode(os.path.join(cfg.opt.workspace,"backup"))

    np.random.seed(6)
    torch.manual_seed(1111)
    torch.cuda.manual_seed(2222)
    torch.cuda.manual_seed_all(3333)
    ic.disable()
    main(cfg, accelerator)






    
