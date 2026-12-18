"""Frozen TravelUAV trajectory completion and GroundingDINO stop inference.

The public API handles a single episode (a chronological list of observations).
Heavy dependencies are only needed when a worker constructs TravelModels.
"""
from contextlib import nullcontext
from functools import partial
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from .travel import REPO

LLAMAVID = REPO / "Model/LLaMA-UAV/llamavid"
DINO = REPO / "src/model_wrapper/utils/GroundingDINO"


def _traj_model(path, device):
    import torch
    from transformers import CLIPImageProcessor

    # Import the pinned visual model without importing the unrelated LLaMA
    # language model or requiring its Vicuna, LoRA and Q-Former weights.
    name = "_aerodive_travel_model"
    package = ModuleType(name)
    package.__path__ = [str(LLAMAVID / "model")]
    sys.modules.setdefault(name, package)
    arch = import_module(name + ".vis_traj_arch")
    eva = import_module(name + ".multimodal_encoder.eva_vit")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not any(k.startswith("vision_tower.vision_tower.") for k in state):
        raise ValueError(f"missing frozen EVA tower in {path}")

    # model_5.pth contains the complete state_dict, including the EVA weights.
    # Build the same EVAVisionTowerLavis as load_model(), deferring ALL weights
    # to a single strict load. Keep its scalar drop-path schedule on the CPU.
    processor_dir = str(LLAMAVID / "processor/clip-patch14-224")
    tower = eva.EVAVisionTowerLavis(str(path), processor_dir, args=None, delay_load=True)
    tower.image_processor = CLIPImageProcessor.from_pretrained(processor_dir, local_files_only=True)
    local_torch = ModuleType("torch")
    vars(local_torch).update(vars(torch))
    local_torch.linspace = partial(torch.linspace, device="cpu")
    with torch.device("meta"), patch.object(eva, "torch", local_torch):
        tower.vision_tower = eva.VisionTransformer(
            img_size=tower.image_processor.size["shortest_edge"], patch_size=tower.patch_size,
            use_mean_pooling=False, embed_dim=tower.out_channel, depth=39,
            num_heads=tower.out_channel // 88, mlp_ratio=4.3637, qkv_bias=True,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6))
        tower.is_loaded = True
        with patch.object(arch, "build_vision_tower", lambda config, delay_load: tower):
            model = arch.VisionTrajectoryGenerator(SimpleNamespace())
    model.load_state_dict(state, strict=True, assign=True)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return model.eval().requires_grad_(False).to(device=device, dtype=dtype)


def _dino_model(weights, device):
    import torch

    with patch.object(sys, "path", [str(DINO), *sys.path]):
        import groundingdino
        if Path(groundingdino.__file__).resolve().parent != (DINO / "groundingdino").resolve():
            raise RuntimeError("expected the GroundingDINO bundled with TravelUAV")
        from groundingdino.models import build_model
        from groundingdino.util.misc import clean_state_dict
        from groundingdino.util.slconfig import SLConfig

    cfg = SLConfig.fromfile(str(DINO / "groundingdino/config/GroundingDINO_SwinT_OGC.py"))
    cfg.text_encoder_type = str(weights / "bert-base-uncased")
    cfg.device = str(device)
    # Disable backward-only activation checkpointing in this inference worker.
    cfg.use_checkpoint = cfg.use_transformer_ckpt = False
    model = build_model(cfg)
    checkpoint = torch.load(weights / "groundingdino_swint_ogc.pth", map_location="cpu",
                            weights_only=True)
    state = clean_state_dict(checkpoint["model"])
    # Older Transformers exposed additional position buffers, and the release
    # has a training-only label encoder. Require all inference weights.
    mismatch = model.load_state_dict(state, strict=False)
    if mismatch.missing_keys:
        raise RuntimeError(f"missing GroundingDINO weights: {mismatch.missing_keys}")
    return model.eval().requires_grad_(False).to(device)


def _attention_backend():
    from groundingdino.models.GroundingDINO import ms_deform_attn as attn
    if hasattr(attn, "_C"):
        return nullcontext()

    # The bundled CUDA branch unconditionally calls _C. Use its own equivalent
    # PyTorch implementation on the input device if no compiled op is present.
    def apply(value, shapes, starts, locations, weights, step):
        return attn.multi_scale_deformable_attn_pytorch(value, shapes, locations, weights)

    return patch.object(attn, "MultiScaleDeformableAttnFunction", SimpleNamespace(apply=apply))


def _body_displacement(episodes, displacement, rotation_to_target):
    start = np.asarray(episodes[0]["sensors"]["imu"]["rotation"])
    now = np.asarray(episodes[-1]["sensors"]["imu"]["rotation"])
    target = now.T @ start @ np.asarray(rotation_to_target) @ np.asarray(displacement)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("expected a finite 3D target displacement")
    return target


def _world_points(observation, points):
    state = observation["sensors"]
    if points.shape != (7, 3):
        raise ValueError("expected seven 3D trajectory points")
    world = (np.asarray(state["imu"]["rotation"]) @ points.T).T + state["state"]["position"]
    if not np.isfinite(world).all():
        raise ValueError("non-finite trajectory")
    return world


def _close_detection(boxes, depth):
    """DinoMonitor.detect and get_dino_results use pixel-space xyxy boxes."""
    height, width = depth.shape
    for box in boxes:
        if (box[2] - box[0]) / width > 0.6 or (box[3] - box[1]) / height > 0.5:
            continue
        left, top, right, bottom = map(int, box)
        x, y = int((left + right) / 2), int((top + bottom) / 2)
        if 0 <= y < height and 0 <= x < width and int(depth[y, x] / 2.55) < 18:
            return True
    return False


class TravelModels:
    def __init__(self, weights: Path):
        weights = Path(weights).resolve()
        for filename in ("model_5.pth", "groundingdino_swint_ogc.pth", "bert-base-uncased/config.json"):
            if not (weights / filename).is_file():
                raise FileNotFoundError(weights / filename)
        import torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.traj = _traj_model(weights / "model_5.pth", self.device)
        self.detector = _dino_model(weights, self.device)
        from groundingdino.datasets import transforms as T
        self.transform = T.Compose([
            T.RandomResize([800], max_size=1333), T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def trajectory(self, episodes, displacement, rotation_to_target):
        """Complete one high-level displacement to seven world-frame positions."""
        import torch
        target = _body_displacement(episodes, displacement, rotation_to_target)
        image = np.stack([episodes[-1]["rgb"][0]])
        processor = self.traj.get_vision_tower().image_processor
        pixels = processor.preprocess(image, return_tensors="pt")["pixel_values"]
        with torch.inference_mode():
            points = self.traj({"img": pixels, "target": torch.tensor(target[None])})
        return _world_points(episodes[-1], points[0].float().cpu().numpy())

    def done(self, episodes, description):
        """Run the post-motion TravelUAV stop test on both record cameras."""
        import torch
        from groundingdino.util.box_ops import box_cxcywh_to_xyxy
        from groundingdino.util.inference import predict

        obs = episodes[-1]
        if len(obs["rgb_record"]) != 2 or len(obs["depth_record"]) != 2:
            raise ValueError("expected front and down record cameras")
        with torch.inference_mode(), _attention_backend():
            for rgb, depth in zip(obs["rgb_record"], obs["depth_record"]):
                rgb, depth = np.asarray(rgb), np.asarray(depth)
                if depth.shape != rgb.shape[:2] or depth.dtype != np.uint8:
                    raise ValueError("expected aligned uint8 DepthPerspective in the 0-100 m range")
                image, _ = self.transform(Image.fromarray(rgb), None)
                boxes, _, _ = predict(model=self.detector, image=image, caption=description,
                                      box_threshold=0.6, text_threshold=0.40, device=str(self.device))
                h, w = depth.shape
                pixels = box_cxcywh_to_xyxy(boxes) * torch.tensor([w, h, w, h])
                if _close_detection(pixels.cpu().numpy(), depth):
                    return True
        return False
