import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import time
from datetime import datetime

import decord
from decord import VideoReader
decord.bridge.set_bridge("torch")

from pytorchvideo.models.hub import x3d_xs, x3d_s, x3d_m, x3d_l

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def preprocess_video(path: str, num_frames=16, sample_rate=4, size=224):
    vr = VideoReader(path)
    total = len(vr)

    span = num_frames * sample_rate
    start = 0 if total <= span else (total - span) // 2  # center clip

    frame_ids = [min(start + i * sample_rate, total - 1) for i in range(num_frames)]
    frames = vr.get_batch(frame_ids)  # [T,H,W,C] uint8 torch
    frames = frames.permute(0, 3, 1, 2).float() / 255.0  # [T,C,H,W]

    # center crop square
    _, _, h, w = frames.shape
    short = min(h, w)
    top = (h - short) // 2
    left = (w - short) // 2
    frames = frames[:, :, top:top+short, left:left+short]

    # resize to model input
    frames = torch.nn.functional.interpolate(frames, size=(size, size), mode="bilinear", align_corners=False)

    # -> [1, C, T, H, W]
    x = frames.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
    return x

def build_x3d(model_size: str, num_classes: int, pretrained: bool = False):
    if model_size == "xs":
        model = x3d_xs(pretrained=pretrained)
    elif model_size == "s":
        model = x3d_s(pretrained=pretrained)
    elif model_size == "m":
        model = x3d_m(pretrained=pretrained)
    elif model_size == "l":
        model = x3d_l(pretrained=pretrained)
    else:
        raise ValueError("model_size must be one of: xs, s, m, l")

    # Replace classifier head to match num_classes (same logic as training)
    replaced = False
    if hasattr(model, "blocks") and len(model.blocks) > 0:
        last = model.blocks[-1]
        if hasattr(last, "proj") and isinstance(last.proj, nn.Linear):
            in_features = last.proj.in_features
            last.proj = nn.Linear(in_features, num_classes)
            replaced = True

    if not replaced:
        # fallback: replace last Linear found
        linear_layers = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
        if not linear_layers:
            raise RuntimeError("Could not find a Linear layer to replace.")
        name, layer = linear_layers[-1]
        in_features = layer.in_features
        parent = model
        parts = name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], nn.Linear(in_features, num_classes))

    return model

def log_inference(video_path: str, inference_time: float, predicted_label: str):
    """Log inference time and predictions to inference_logs.txt"""
    log_file = "inference_logs.txt"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    log_entry = f"[{timestamp}] Video: {video_path} | Inference Time: {inference_time:.4f}s | Predicted Label: {predicted_label}\n"
    
    with open(log_file, "a") as f:
        f.write(log_entry)

@torch.no_grad()
def predict(
    video_path: str,
    ckpt_path: str = "x3d_pytorchvideo_finetuned/model_config2_proj_head_only.pt",
    topk: int = 3,
):
    inference_start_time = time.time()
    
    ckpt_path = str(Path(ckpt_path).resolve())
    ckpt = torch.load(ckpt_path, map_location="cpu")

    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    model_size = ckpt.get("model_size", "s")
    num_frames = ckpt.get("num_frames", 16)
    sample_rate = ckpt.get("sample_rate", 4)
    size = ckpt.get("size", 224)
    num_classes = len(class_to_idx)

    model = build_x3d(model_size=model_size, num_classes=num_classes, pretrained=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model = model.to(DEVICE)
    model.eval()

    x = preprocess_video(video_path, num_frames=num_frames, sample_rate=sample_rate, size=size).to(DEVICE)
    logits = model(x)[0]  # [num_classes]
    probs = F.softmax(logits, dim=-1)

    k = min(topk, probs.numel())
    top_probs, top_idx = torch.topk(probs, k=k)

    results = [{"label": idx_to_class.get(i, str(i)), "prob": float(p)}
               for p, i in zip(top_probs.tolist(), top_idx.tolist())]

    inference_end_time = time.time()
    inference_time = inference_end_time - inference_start_time

    result_dict = {
        "video_path": str(Path(video_path).resolve()),
        "topk": results,
        "pred_label": results[0]["label"],
        "pred_conf": results[0]["prob"],
        "model_size": model_size,
        "num_frames": num_frames,
        "sample_rate": sample_rate,
        "size": size,
        "inference_time_seconds": round(inference_time, 4),
    }
    
    # Log inference time
    log_inference(video_path, inference_time, result_dict["pred_label"])
    
    return result_dict