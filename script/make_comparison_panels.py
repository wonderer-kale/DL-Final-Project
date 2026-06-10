import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create GT / baseline / method comparison panels and optional video."
    )
    parser.add_argument("--root-dir", required=True, help="Dataset root, e.g. DL-Final-Project/IGS_data")
    parser.add_argument("--scene", required=True, help="Scene name, e.g. flame_salmon_1")
    parser.add_argument(
        "--gs-mode",
        default="3dgs_rade",
        help="Folder under colmap_0 that contains cameras.json, e.g. 3dgs_rade or start_gs",
    )
    parser.add_argument("--exp-a-dir", required=True, help="Baseline experiment directory")
    parser.add_argument("--exp-b-dir", required=True, help="Method experiment directory")
    parser.add_argument("--exp-a-label", default="Baseline", help="Label for experiment A")
    parser.add_argument("--exp-b-label", default="Method", help="Label for experiment B")
    parser.add_argument("--camera-index", type=int, default=0, help="Camera index used for GT, default 0")
    parser.add_argument("--gt-subdir", default="images_r2", help="GT image subdir under each frame")
    parser.add_argument("--output-dir", required=True, help="Output directory for panels/video")
    parser.add_argument("--fps", type=int, default=6, help="Video FPS")
    parser.add_argument("--make-video", action="store_true", help="Also write comparison.mp4")
    return parser.parse_args()


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_frame_index(name: str):
    m = re.search(r"train_pred_images_(\d+)\.png$", name)
    if m is None:
        return None
    return int(m.group(1))


def read_image(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return image


def add_label(image: np.ndarray, text: str):
    labeled = image.copy()
    cv2.rectangle(labeled, (0, 0), (image.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(
        labeled,
        text,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return labeled


def make_error_map(pred: np.ndarray, gt: np.ndarray):
    diff = cv2.absdiff(pred, gt)
    diff_gray = diff.mean(axis=2).astype(np.uint8)
    heat = cv2.applyColorMap(diff_gray, cv2.COLORMAP_JET)
    return heat


def list_scene_frames(scene_dir: Path):
    frames = []
    for p in scene_dir.iterdir():
        if not p.is_dir():
            continue
        m = re.match(r"^colmap_(\d+)$", p.name)
        if m is None:
            continue
        frames.append((int(m.group(1)), p.name))
    frames.sort(key=lambda x: x[0])
    return [name for _, name in frames]


def infer_next_frame_name(frame_idx: int, scene_frames):
    # Prefer exact numeric naming convention colmap_{frame_idx}.
    expected = f"colmap_{frame_idx}"
    if expected in scene_frames:
        return expected
    # Fallback to 1-based positional mapping when exact naming is unavailable.
    pos = frame_idx - 1
    if 0 <= pos < len(scene_frames):
        return scene_frames[pos]
    raise ValueError(f"Cannot infer GT frame for prediction index {frame_idx}.")


def write_text_block(width: int, height: int, lines):
    block = np.full((height, width, 3), 245, dtype=np.uint8)
    y = 36
    for line in lines:
        cv2.putText(
            block,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
        y += 34
    return block


def hstack_same_height(images):
    height = images[0].shape[0]
    resized = [cv2.resize(img, (int(img.shape[1] * height / img.shape[0]), height)) for img in images]
    return np.concatenate(resized, axis=1)


def main():
    args = parse_args()

    root_dir = Path(args.root_dir).expanduser().resolve()
    exp_a_dir = Path(args.exp_a_dir).expanduser().resolve()
    exp_b_dir = Path(args.exp_b_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    results_a = read_json(exp_a_dir / "results.json")
    results_b = read_json(exp_b_dir / "results.json")

    frame_scores_a = results_a.get("frame_scores", [])
    frame_scores_b = results_b.get("frame_scores", [])

    scene_dir = root_dir / args.scene
    cameras = read_json(scene_dir / "colmap_0" / args.gs_mode / "cameras.json")
    camera_name = cameras[args.camera_index]["img_name"]
    scene_frames = list_scene_frames(scene_dir)

    if len(frame_scores_a) > 0 and len(frame_scores_b) > 0:
        if len(frame_scores_a) != len(frame_scores_b):
            raise ValueError("Experiment frame counts do not match.")

    pred_dir_a = exp_a_dir / "eval_pred"
    pred_dir_b = exp_b_dir / "eval_pred"

    # Build frame list. Prefer frame_scores metadata; otherwise compare all common eval_pred images.
    frame_items = []
    if len(frame_scores_a) > 0 and len(frame_scores_b) > 0:
        for idx, (meta_a, meta_b) in enumerate(zip(frame_scores_a, frame_scores_b), start=1):
            next_frame_a = meta_a["next_frame"]
            next_frame_b = meta_b["next_frame"]
            if next_frame_a != next_frame_b:
                raise ValueError(f"Frame mismatch at index {idx}: {next_frame_a} vs {next_frame_b}")
            frame_items.append((idx, next_frame_a, meta_a, meta_b))
    else:
        files_a = {parse_frame_index(p.name): p for p in pred_dir_a.glob("train_pred_images_*.png")}
        files_b = {parse_frame_index(p.name): p for p in pred_dir_b.glob("train_pred_images_*.png")}
        files_a.pop(None, None)
        files_b.pop(None, None)
        common = sorted(set(files_a.keys()) & set(files_b.keys()))
        if len(common) == 0:
            raise ValueError("No common prediction images found between exp-a and exp-b eval_pred directories.")
        for idx in common:
            next_frame = infer_next_frame_name(idx, scene_frames)
            frame_items.append((idx, next_frame, None, None))

    writer = None
    for idx, next_frame, meta_a, meta_b in frame_items:
        pred_a_path = pred_dir_a / f"train_pred_images_{idx}.png"
        pred_b_path = pred_dir_b / f"train_pred_images_{idx}.png"

        pred_a = read_image(pred_a_path)
        pred_b = read_image(pred_b_path)

        gt_path = scene_dir / next_frame / args.gt_subdir / f"{camera_name}.png"
        gt = read_image(gt_path)

        err_a = make_error_map(pred_a, gt)
        err_b = make_error_map(pred_b, gt)

        psnr_a = None
        psnr_b = None
        if meta_a is not None:
            psnr_a = meta_a.get("psnr_before_refine", None)
        if meta_b is not None:
            psnr_b = meta_b.get("psnr_before_refine", None)
        if psnr_a is None:
            psnr_a = results_a.get("psnr", {}).get(f"frame_{idx}", None)
        if psnr_b is None:
            psnr_b = results_b.get("psnr", {}).get(f"frame_{idx}", None)

        delta_str = "N/A"
        if psnr_a is not None and psnr_b is not None:
            delta_str = f"{(psnr_b - psnr_a):+.4f}"

        top = hstack_same_height(
            [
                add_label(pred_a, f"{args.exp_a_label}"),
                add_label(pred_b, f"{args.exp_b_label}"),
                add_label(gt, f"GT {next_frame} {camera_name}"),
            ]
        )
        bottom = hstack_same_height(
            [
                add_label(err_a, f"ErrorMap {args.exp_a_label} vs GT"),
                add_label(err_b, f"ErrorMap {args.exp_b_label} vs GT"),
                write_text_block(
                    err_b.shape[1],
                    err_b.shape[0],
                    [
                        f"Frame: {idx:03d}",
                        f"Target: {next_frame}",
                        f"{args.exp_a_label} PSNR: {psnr_a:.4f}" if psnr_a is not None else f"{args.exp_a_label} PSNR: N/A",
                        f"{args.exp_b_label} PSNR: {psnr_b:.4f}" if psnr_b is not None else f"{args.exp_b_label} PSNR: N/A",
                        f"Delta: {delta_str}",
                    ],
                ),
            ]
        )

        panel = np.concatenate([top, bottom], axis=0)

        panel_path = output_dir / f"comparison_{idx:03d}.png"
        cv2.imwrite(str(panel_path), panel)

        if args.make_video:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(output_dir / "comparison.mp4"),
                    fourcc,
                    args.fps,
                    (panel.shape[1], panel.shape[0]),
                )
            writer.write(panel)

    if writer is not None:
        writer.release()

    print(f"Wrote panels to: {output_dir}")
    print(f"Processed frames: {len(frame_items)}")
    if args.make_video:
        print(f"Wrote video to: {output_dir / 'comparison.mp4'}")


if __name__ == "__main__":
    main()
