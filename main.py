import os
import sys
import csv
import json
import time
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import cv2
import lpips
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

try:
    from torch.cuda.amp import GradScaler, autocast
    AMP_AVAILABLE = True
except Exception:
    AMP_AVAILABLE = False

from skimage.metrics import peak_signal_noise_ratio as psnr_score
from skimage.metrics import structural_similarity as ssim_score


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class SequenceConfig:
    name: str
    video_path: str
    hq_dir: str
    lq_dir: str
    enh_dir: str
    enhanced_video_path: str


# Portable root
RUN_ROOT = Path(os.environ.get("MWGAN_ROOT", str(Path.cwd() / "icip_revision")))
FRAMES_ROOT = RUN_ROOT / "frames"
VIDEOS_DIR = RUN_ROOT / "videos"
CKPT_DIR = RUN_ROOT / "checkpoints"
METRICS_DIR = RUN_ROOT / "metrics"
CROPS_DIR = RUN_ROOT / "zoomed_crops"

for d in [RUN_ROOT, FRAMES_ROOT, VIDEOS_DIR, CKPT_DIR, METRICS_DIR, CROPS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# UPDATE THESE PATHS FOR YOUR SYSTEM
# -----------------------------------------------------------------------------
VIDEO_PATHS = {
    "Bosphorus": "/content/drive/MyDrive/ICIP/Bosphorus_3840x2160_120fps_420_8bit_HEVC_RAW.hevc",
    "Jockey": "/content/drive/MyDrive/ICIP/Jockey_3840x2160_120fps_420_8bit_HEVC_RAW.hevc",
    "YachtRide": "/content/drive/MyDrive/ICIP/YachtRide_3840x2160_120fps_420_8bit_HEVC_RAW.hevc",
    "ShakeNDry": "/content/drive/MyDrive/ICIP/ShakeNDry_3840x2160_120fps_420_8bit_HEVC_RAW.hevc",
    "Beauty": "/content/drive/MyDrive/ICIP/Beauty_3840x2160_120fps_420_8bit_HEVC_RAW.hevc",
    "HoneyBee": "/content/drive/MyDrive/ICIP/HoneyBee_3840x2160_120fps_420_8bit_HEVC_RAW.hevc",
}


VIDEO_CONFIGS: List[SequenceConfig] = [
    # Training sequences
    SequenceConfig(
        name="Bosphorus",
        video_path=VIDEO_PATHS["Bosphorus"],
        hq_dir=str(FRAMES_ROOT / "Bosphorus" / "HQ"),
        lq_dir=str(FRAMES_ROOT / "Bosphorus" / "LQ"),
        enh_dir=str(FRAMES_ROOT / "Bosphorus" / "OURS"),
        enhanced_video_path=str(VIDEOS_DIR / "Bosphorus_ours.mp4"),
    ),
    SequenceConfig(
        name="Jockey",
        video_path=VIDEO_PATHS["Jockey"],
        hq_dir=str(FRAMES_ROOT / "Jockey" / "HQ"),
        lq_dir=str(FRAMES_ROOT / "Jockey" / "LQ"),
        enh_dir=str(FRAMES_ROOT / "Jockey" / "OURS"),
        enhanced_video_path=str(VIDEOS_DIR / "Jockey_ours.mp4"),
    ),
    SequenceConfig(
        name="YachtRide",
        video_path=VIDEO_PATHS["YachtRide"],
        hq_dir=str(FRAMES_ROOT / "YachtRide" / "HQ"),
        lq_dir=str(FRAMES_ROOT / "YachtRide" / "LQ"),
        enh_dir=str(FRAMES_ROOT / "YachtRide" / "OURS"),
        enhanced_video_path=str(VIDEOS_DIR / "YachtRide_ours.mp4"),
    ),
    # Test-only sequences
    SequenceConfig(
        name="ShakeNDry",
        video_path=VIDEO_PATHS["ShakeNDry"],
        hq_dir=str(FRAMES_ROOT / "ShakeNDry" / "HQ"),
        lq_dir=str(FRAMES_ROOT / "ShakeNDry" / "LQ"),
        enh_dir=str(FRAMES_ROOT / "ShakeNDry" / "OURS"),
        enhanced_video_path=str(VIDEOS_DIR / "ShakeNDry_ours.mp4"),
    ),
    SequenceConfig(
        name="Beauty",
        video_path=VIDEO_PATHS["Beauty"],
        hq_dir=str(FRAMES_ROOT / "Beauty" / "HQ"),
        lq_dir=str(FRAMES_ROOT / "Beauty" / "LQ"),
        enh_dir=str(FRAMES_ROOT / "Beauty" / "OURS"),
        enhanced_video_path=str(VIDEOS_DIR / "Beauty_ours.mp4"),
    ),
    SequenceConfig(
        name="HoneyBee",
        video_path=VIDEO_PATHS["HoneyBee"],
        hq_dir=str(FRAMES_ROOT / "HoneyBee" / "HQ"),
        lq_dir=str(FRAMES_ROOT / "HoneyBee" / "LQ"),
        enh_dir=str(FRAMES_ROOT / "HoneyBee" / "OURS"),
        enhanced_video_path=str(VIDEOS_DIR / "HoneyBee_ours.mp4"),
    ),
]

TRAIN_SEQUENCE_NAMES = {"Bosphorus", "Jockey", "YachtRide"}
TEST_SEQUENCE_NAMES = {"ShakeNDry", "Beauty", "HoneyBee"}

assert TRAIN_SEQUENCE_NAMES.isdisjoint(TEST_SEQUENCE_NAMES), \
    "Train and test sequence sets must not overlap."


# =============================================================================
# HYPERPARAMETERS
# =============================================================================

SEED = 42

TARGET_SIZE = (256, 256)   # (width, height)
W, H = TARGET_SIZE

assert W % 4 == 0 and H % 4 == 0, \
    "TARGET_SIZE must be divisible by 4 for 2-level wavelet decomposition."

MAX_FRAMES = 120
OUT_FPS = 30

H265_CRF = 32
H265_PRESET = "medium"

GAP = 2
assert MAX_FRAMES > 2 * GAP, "MAX_FRAMES must be > 2*GAP."

USE_PATCHES = True
PATCH_SIZE = 128
assert PATCH_SIZE % 4 == 0, "PATCH_SIZE must be divisible by 4."

BATCH_SIZE = 8
STEPS_PER_EPOCH = 500
EPOCHS_STAGE1 = 50

NF = 96
NUM_BLOCKS = 20
LR_G = 2e-4

# Loss weights
PERC_W = 1.0
WENERGY_W = 5e-3
ORTHO_W = 1e-3
TEMP_W = 0.05
FREQ_W = 0.3

USE_GAN = True
EPOCHS_GAN = 5
STEPS_PER_EPOCH_GAN = 300
LR_D = 2e-4
ADV_IMG_W = 1e-4
ADV_WAV_W = 1e-4

# Safe engineering additions
USE_AMP = bool(torch.cuda.is_available() and AMP_AVAILABLE)
USE_GRAD_CLIP = True
GRAD_CLIP_NORM = 1.0
USE_LR_SCHEDULER = True   # keep off by default to preserve original behaviour

SAVE_CROPS = True
NUM_CROP_FRAMES = 5
CROP_SIZE = 64
CROP_SCALE = 4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# REPRODUCIBILITY / LOGGING
# =============================================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_json(obj, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def save_csv(rows: List[Dict], path: Path):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def log_environment():
    env_info = {
        "timestamp": datetime.now().isoformat(),
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "device": str(DEVICE),
        "opencv_version": cv2.__version__,
        "seed": SEED,
        "target_size": TARGET_SIZE,
        "max_frames": MAX_FRAMES,
        "train_sequences": sorted(TRAIN_SEQUENCE_NAMES),
        "test_sequences": sorted(TEST_SEQUENCE_NAMES),
        "use_amp": USE_AMP,
    }
    if torch.cuda.is_available():
        env_info["gpu_name"] = torch.cuda.get_device_name(0)
        env_info["gpu_memory_mb"] = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
    save_json(env_info, RUN_ROOT / "environment.json")


set_seed(SEED)


# =============================================================================
# UTILITIES
# =============================================================================

def to_bgr_uint8(rgb01: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(
        (np.clip(rgb01, 0, 1) * 255.0 + 0.5).astype(np.uint8),
        cv2.COLOR_RGB2BGR
    )


def read_rgb01(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def tensor_to_rgb01(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().permute(1, 2, 0).numpy()


def to_y_channel(rgb01: np.ndarray) -> np.ndarray:
    return (
        0.299 * rgb01[:, :, 0]
        + 0.587 * rgb01[:, :, 1]
        + 0.114 * rgb01[:, :, 2]
    )


def to_4d_tensor(frames: List[np.ndarray]) -> torch.Tensor:
    arr = np.stack(frames, axis=0)
    arr = np.transpose(arr, (0, 3, 1, 2))
    return torch.from_numpy(arr.astype(np.float32))


def build_temporal_triplets(frames_4d: torch.Tensor) -> torch.Tensor:
    """
    For each frame i, concatenate [prev, curr, next] along channel dim.
    Boundary frames repeat the nearest valid frame.
    Returns (T, 9, H, W).
    """
    T = frames_4d.shape[0]
    triplets = []
    for i in range(T):
        prev_ = frames_4d[max(i - 1, 0)]
        curr_ = frames_4d[i]
        next_ = frames_4d[min(i + 1, T - 1)]
        triplets.append(torch.cat([prev_, curr_, next_], dim=0).unsqueeze(0))
    return torch.cat(triplets, dim=0)


def wavelet_energy(x: torch.Tensor) -> torch.Tensor:
    return torch.mean(x * x)


def save_frames_as_video(frames: List[np.ndarray], output_path: str, fps: int):
    if not frames:
        return
    h, w = frames[0].shape[:2]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames:
        vw.write(to_bgr_uint8(fr))
    vw.release()


def list_pngs(folder: Path) -> List[Path]:
    return sorted(folder.glob("*.png"))


def check_ffmpeg() -> bool:
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False


def check_video_files(configs: List[SequenceConfig]) -> bool:
    missing = []
    for cfg in configs:
        if not Path(cfg.video_path).exists():
            missing.append({"sequence": cfg.name, "path": cfg.video_path})
    if missing:
        print("\nERROR: Missing video files:")
        for m in missing:
            print(f"  {m['sequence']}: {m['path']}")
        return False
    return True


# =============================================================================
# FRAME EXTRACTION AND LQ GENERATION
# =============================================================================

def ffmpeg_extract_hq_frames(video_path: str, out_dir: Path,
                             max_frames: int, target_size: Tuple[int, int]):
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list_pngs(out_dir)
    if len(existing) >= max_frames:
        print(f"    HQ frames already exist ({len(existing)} found), skipping.")
        return

    for p in existing:
        p.unlink()

    scale_filter = f"scale={target_size[0]}:{target_size[1]}:flags=lanczos"
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vf", scale_filter,
        "-frames:v", str(max_frames),
        "-q:v", "1",
        str(out_dir / "frame_%04d.png"),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg HQ extraction failed:\n{result.stderr}")

    print(f"    Extracted {len(list_pngs(out_dir))} HQ frames → {out_dir}")


def ffmpeg_generate_lq_frames(video_path: str, out_dir: Path,
                              max_frames: int, target_size: Tuple[int, int],
                              crf: int, preset: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list_pngs(out_dir)
    if len(existing) >= max_frames:
        print(f"    LQ frames already exist ({len(existing)} found), skipping.")
        return

    for p in existing:
        p.unlink()

    temp_mp4 = out_dir / "_temp_compressed.mp4"

    scale_filter = f"scale={target_size[0]}:{target_size[1]}:flags=lanczos"
    cmd_encode = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vf", scale_filter,
        "-frames:v", str(max_frames),
        "-c:v", "libx265",
        "-crf", str(crf),
        "-preset", preset,
        "-pix_fmt", "yuv420p",
        str(temp_mp4),
    ]
    result = subprocess.run(cmd_encode, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg H.265 compression failed:\n{result.stderr}")

    cmd_decode = [
        "ffmpeg", "-y",
        "-i", str(temp_mp4),
        "-frames:v", str(max_frames),
        str(out_dir / "frame_%04d.png"),
    ]
    result = subprocess.run(cmd_decode, capture_output=True, text=True)
    if result.returncode != 0:
        temp_mp4.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg LQ decode failed:\n{result.stderr}")

    temp_mp4.unlink(missing_ok=True)
    print(f"    Generated {len(list_pngs(out_dir))} LQ frames (CRF={crf}) → {out_dir}")


def synthetic_degrade(rgb01: np.ndarray) -> np.ndarray:
    x = rgb01.copy()
    if random.random() < 0.7:
        k = random.choice([3, 5])
        x = cv2.GaussianBlur(x, (k, k), 0)
    if random.random() < 0.7:
        sigma = random.uniform(0.0, 0.03)
        x = x + np.random.normal(0, sigma, x.shape).astype(np.float32)
    if random.random() < 0.9:
        q = random.randint(10, 40)
        tmp = (np.clip(x, 0, 1) * 255).astype(np.uint8)
        ok, enc = cv2.imencode(
            ".jpg",
            cv2.cvtColor(tmp, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), q],
        )
        if ok:
            dec = cv2.imdecode(enc, 1)
            x = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.clip(x, 0, 1)


def load_sequence_frames(cfg: SequenceConfig,
                         use_real_compression: bool) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    hq_dir = Path(cfg.hq_dir)
    lq_dir = Path(cfg.lq_dir)
    enh_dir = Path(cfg.enh_dir)
    for d in [hq_dir, lq_dir, enh_dir, Path(cfg.enhanced_video_path).parent]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading sequence: {cfg.name}")

    if use_real_compression:
        ffmpeg_extract_hq_frames(cfg.video_path, hq_dir, MAX_FRAMES, TARGET_SIZE)
        ffmpeg_generate_lq_frames(cfg.video_path, lq_dir, MAX_FRAMES,
                                  TARGET_SIZE, H265_CRF, H265_PRESET)
        hq_paths = list_pngs(hq_dir)[:MAX_FRAMES]
        lq_paths = list_pngs(lq_dir)[:MAX_FRAMES]
        n = min(len(hq_paths), len(lq_paths))
        hq_frames = [read_rgb01(p) for p in hq_paths[:n]]
        lq_frames = [read_rgb01(p) for p in lq_paths[:n]]
    else:
        ffmpeg_extract_hq_frames(cfg.video_path, hq_dir, MAX_FRAMES, TARGET_SIZE)
        hq_paths = list_pngs(hq_dir)[:MAX_FRAMES]
        hq_frames = [read_rgb01(p) for p in hq_paths]
        lq_frames = [synthetic_degrade(fr) for fr in hq_frames]
        for i, fr in enumerate(lq_frames):
            cv2.imwrite(str(lq_dir / f"frame_{i+1:04d}.png"), to_bgr_uint8(fr))

    if len(hq_frames) < 3:
        raise ValueError(f"{cfg.name}: only {len(hq_frames)} frames — need at least 3.")

    print(f"  HQ: {len(hq_frames)} frames | LQ: {len(lq_frames)} frames")
    return hq_frames, lq_frames


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================

class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.sqrt(diff * diff + self.eps ** 2).mean()


class FrequencyLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_fft = torch.fft.rfft2(pred, norm="ortho")
        target_fft = torch.fft.rfft2(target, norm="ortho")

        h_f = pred_fft.shape[-2]
        w_f = pred_fft.shape[-1]

        yy = torch.linspace(0, 1, h_f, device=pred.device).view(h_f, 1)
        xx = torch.linspace(0, 1, w_f, device=pred.device).view(1, w_f)
        rr = torch.sqrt(xx * xx + yy * yy) / (2 ** 0.5)
        weight = (0.5 + 1.5 * rr).view(1, 1, h_f, w_f)

        return (weight * (pred_fft - target_fft).abs()).mean()


class LPIPSLoss(nn.Module):
    def __init__(self, net: str = "vgg", device: Optional[torch.device] = None):
        super().__init__()
        if device is None:
            device = DEVICE
        self.dev = device
        self.lp = lpips.LPIPS(net=net).to(device).eval()
        for p in self.lp.parameters():
            p.requires_grad_(False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.clamp(0, 1) * 2.0 - 1.0
        target = target.clamp(0, 1) * 2.0 - 1.0
        return self.lp(pred.to(self.dev), target.to(self.dev)).mean()


def compute_wavelet_energy_loss(gen, lvl1_f, lvl2_f,
                                tgt: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        gt_L1, gt_L2 = gen.wd.forward_analysis_2level(tgt)

    pairs = [
        (gt_L1[1], lvl1_f[1]), (gt_L1[2], lvl1_f[2]), (gt_L1[3], lvl1_f[3]),
        (gt_L2[1], lvl2_f[1]), (gt_L2[2], lvl2_f[2]), (gt_L2[3], lvl2_f[3]),
    ]
    return sum((wavelet_energy(a) - wavelet_energy(b)).abs() for a, b in pairs)


def compute_generator_losses(gen, out: torch.Tensor, tgt: torch.Tensor,
                             idxs: np.ndarray, lvl1_f, lvl2_f,
                             charbonnier: CharbonnierLoss,
                             lpips_fn: LPIPSLoss,
                             freq_fn: FrequencyLoss) -> Dict[str, torch.Tensor]:
    char_loss = charbonnier(out, tgt)
    lp_loss = lpips_fn(out, tgt)
    fr_loss = freq_fn(out, tgt)
    we_loss = compute_wavelet_energy_loss(gen, lvl1_f, lvl2_f, tgt)
    ortho_loss = gen.orthogonality_loss()

    temp_loss = torch.tensor(0.0, device=DEVICE)
    if out.shape[0] > 1 and np.all(np.diff(idxs) == 1):
        temp_loss = (out[1:] - out[:-1]).abs().mean()

    total = (
        char_loss
        + PERC_W * lp_loss
        + FREQ_W * fr_loss
        + WENERGY_W * we_loss
        + ORTHO_W * ortho_loss
        + TEMP_W * temp_loss
    )

    return {
        "total": total,
        "char": char_loss,
        "lpips": lp_loss,
        "freq": fr_loss,
        "we": we_loss,
        "ortho": ortho_loss,
        "temp": temp_loss,
    }


# =============================================================================
# MODEL ARCHITECTURE
# =============================================================================

class LearnableHaarFilters(nn.Module):
    def __init__(self):
        super().__init__()
        h0 = torch.tensor([1.0, 1.0], dtype=torch.float32) / np.sqrt(2.0)
        g0 = torch.tensor([1.0, -1.0], dtype=torch.float32) / np.sqrt(2.0)
        self.h = nn.Parameter(h0.clone())
        self.g = nn.Parameter(g0.clone())

    def get_2d_kernels(self) -> torch.Tensor:
        ll = torch.outer(self.h, self.h)
        lh = torch.outer(self.g, self.h)
        hl = torch.outer(self.h, self.g)
        hh = torch.outer(self.g, self.g)
        return torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)

    def orthogonality_loss(self) -> torch.Tensor:
        h, g = self.h, self.g
        return (
            (torch.sum(h * h) - 1.0).abs()
            + (torch.sum(g * g) - 1.0).abs()
            + torch.sum(h * g).abs()
        )


class LearnableWavelet2Level(nn.Module):
    def __init__(self):
        super().__init__()
        self.filters = LearnableHaarFilters()

    def analysis_level(self, x: torch.Tensor):
        B, C, Hn, Wn = x.shape
        k = self.filters.get_2d_kernels().to(x.device)
        k = k.repeat(C, 1, 1, 1)
        y = F.conv2d(x, k, stride=2, padding=0, groups=C)
        y = y.view(B, C, 4, Hn // 2, Wn // 2)
        return y[:, :, 0], y[:, :, 1], y[:, :, 2], y[:, :, 3]

    def synthesis_level(self, LL, LH, HL, HH) -> torch.Tensor:
        B, C, h, w = LL.shape
        x = torch.stack([LL, LH, HL, HH], dim=2).view(B, 4 * C, h, w)
        k = self.filters.get_2d_kernels().to(LL.device)
        k = k.repeat(C, 1, 1, 1)
        return F.conv_transpose2d(x, k, stride=2, padding=0, groups=C)

    def forward_analysis_2level(self, x: torch.Tensor):
        L1 = self.analysis_level(x)
        L2 = self.analysis_level(L1[0])
        return L1, L2

    def forward_synthesis_2level(self, LL1, LH1p, HL1p, HH1p,
                                 LL2p, LH2p, HL2p, HH2p) -> torch.Tensor:
        """
        Preserve the original level-1 low-frequency pathway explicitly in the API.
        """
        _ = LL1  # kept explicitly for method clarity / interface stability
        LL1_rec = self.synthesis_level(LL2p, LH2p, HL2p, HH2p)
        return self.synthesis_level(LL1_rec, LH1p, HL1p, HH1p)

    def ortho_loss(self) -> torch.Tensor:
        return self.filters.orthogonality_loss()


class ResidualBlock2D(nn.Module):
    def __init__(self, nf: int):
        super().__init__()
        self.c1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.r = nn.ReLU(inplace=True)
        self.c2 = nn.Conv2d(nf, nf, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.c2(self.r(self.c1(x)))


class TemporalWaveletFusion(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(ch * 3, ch, 1),
            nn.ReLU(True),
            nn.Conv2d(ch, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, w_prev, w_curr, w_next) -> torch.Tensor:
        cat = torch.cat([w_prev, w_curr, w_next], dim=1)
        a = self.attn(cat)
        return w_curr + a * (0.5 * (w_prev + w_next) - w_curr)


class CrossScaleWaveletAttention(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.q = nn.Conv2d(ch, ch, 1)
        self.k = nn.Conv2d(ch, ch, 1)
        self.v = nn.Conv2d(ch, ch, 1)
        self.act = nn.Sigmoid()

    def forward(self, coarse, fine) -> torch.Tensor:
        coarse_up = F.interpolate(coarse, size=fine.shape[-2:], mode="nearest")
        Q = self.q(fine)
        K = self.k(coarse_up)
        V = self.v(coarse_up)
        att = self.act((Q * K).sum(dim=1, keepdim=True))
        return fine + att * V


class MWGeneratorTemporal(nn.Module):
    def __init__(self, nf: int = 96, num_blocks: int = 20):
        super().__init__()
        self.wd = LearnableWavelet2Level()
        self.fuse = TemporalWaveletFusion(3)
        self.cs_att = CrossScaleWaveletAttention(3)

        trunk_in = 3 * 7
        self.head = nn.Conv2d(trunk_in, nf, 3, 1, 1)
        self.body = nn.Sequential(*[ResidualBlock2D(nf) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(nf, 21, 3, 1, 1)

    def forward(self, x: torch.Tensor):
        x_prev, x_curr, x_next = torch.chunk(x, 3, dim=1)

        L1_p, L2_p = self.wd.forward_analysis_2level(x_prev)
        L1_c, L2_c = self.wd.forward_analysis_2level(x_curr)
        L1_n, L2_n = self.wd.forward_analysis_2level(x_next)

        LH1 = self.fuse(L1_p[1], L1_c[1], L1_n[1])
        HL1 = self.fuse(L1_p[2], L1_c[2], L1_n[2])
        HH1 = self.fuse(L1_p[3], L1_c[3], L1_n[3])

        LH2 = self.fuse(L2_p[1], L2_c[1], L2_n[1])
        HL2 = self.fuse(L2_p[2], L2_c[2], L2_n[2])
        HH2 = self.fuse(L2_p[3], L2_c[3], L2_n[3])

        LH1 = self.cs_att(L2_c[1], LH1)
        HL1 = self.cs_att(L2_c[2], HL1)
        HH1 = self.cs_att(L2_c[3], HH1)

        LL1 = L1_c[0]
        LL2 = L2_c[0]

        ll1_size = LL1.shape[-2:]
        up = lambda t: F.interpolate(t, size=ll1_size, mode="nearest")
        LL2r = up(LL2)
        LH2r = up(LH2)
        HL2r = up(HL2)
        HH2r = up(HH2)

        feat = torch.cat([LL2r, LH2r, HL2r, HH2r, LH1, HL1, HH1], dim=1)
        feats = torch.relu(self.head(feat))
        feats = self.body(feats)
        delta = self.tail(feats)

        C = 3
        dLL2, dLH2, dHL2, dHH2, dLH1, dHL1, dHH1 = torch.split(delta, C, dim=1)

        h2, w2 = LL2.shape[-2:]
        back = lambda t: F.interpolate(t, size=(h2, w2), mode="nearest")
        LL2p = back(LL2r + dLL2)
        LH2p = back(LH2r + dLH2)
        HL2p = back(HL2r + dHL2)
        HH2p = back(HH2r + dHH2)

        LH1p = LH1 + dLH1
        HL1p = HL1 + dHL1
        HH1p = HH1 + dHH1

        reconstructed = self.wd.forward_synthesis_2level(
            LL1, LH1p, HL1p, HH1p,
            LL2p, LH2p, HL2p, HH2p
        )

        out = (x_curr + reconstructed).clamp(0, 1)

        return out, (L1_c, L2_c), ((LL1, LH1p, HL1p, HH1p), (LL2p, LH2p, HL2p, HH2p))

    def orthogonality_loss(self) -> torch.Tensor:
        return self.wd.ortho_loss()


class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch: int = 3):
        super().__init__()
        nf = 64
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, nf, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf, nf * 2, 4, 2, 1), nn.BatchNorm2d(nf * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf * 2, nf * 4, 4, 2, 1), nn.BatchNorm2d(nf * 4), nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf * 4, 1, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WaveletDiscriminator(nn.Module):
    def __init__(self, in_ch: int = 9):
        super().__init__()
        nf = 64
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, nf, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf, nf * 2, 4, 2, 1), nn.BatchNorm2d(nf * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf * 2, nf * 4, 4, 2, 1), nn.BatchNorm2d(nf * 4), nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf * 4, 1, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def init_weights(model: nn.Module):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)


# =============================================================================
# DATASET BUILDING
# =============================================================================

def get_split_name(seq_name: str) -> str:
    if seq_name in TRAIN_SEQUENCE_NAMES:
        return "train"
    if seq_name in TEST_SEQUENCE_NAMES:
        return "test"
    raise ValueError(
        f"Sequence '{seq_name}' is not assigned to either TRAIN_SEQUENCE_NAMES "
        f"or TEST_SEQUENCE_NAMES."
    )


def make_split_indices(num_frames: int, split_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Original protocol:
      - train sequences: all frames used for training
      - test sequences : all frames except first/last GAP used for evaluation
    """
    if split_name == "train":
        train_ids = np.arange(0, num_frames)
        eval_ids = np.array([], dtype=np.int64)
    elif split_name == "test":
        train_ids = np.array([], dtype=np.int64)
        eval_ids = np.arange(GAP, num_frames - GAP)
    else:
        raise ValueError(f"Unknown split_name: {split_name}")
    return train_ids, eval_ids


def build_dataset(configs: List[SequenceConfig],
                  use_real_compression: bool) -> Dict[str, Dict]:
    dataset = {}

    for cfg in configs:
        hq_frames, lq_frames = load_sequence_frames(cfg, use_real_compression)
        n = min(len(hq_frames), len(lq_frames))
        hq_frames = hq_frames[:n]
        lq_frames = lq_frames[:n]

        hq_4d = to_4d_tensor(hq_frames)
        lq_4d = to_4d_tensor(lq_frames)
        temp_lq = build_temporal_triplets(lq_4d)

        split_name = get_split_name(cfg.name)
        train_ids, eval_ids = make_split_indices(n, split_name)

        dataset[cfg.name] = {
            "cfg": cfg,
            "hq_list": hq_frames,
            "lq_list": lq_frames,
            "hq_4d": hq_4d,
            "lq_4d": lq_4d,
            "temporal_lq": temp_lq,
            "train_ids": train_ids,
            "eval_ids": eval_ids,
            "split": split_name,
        }

        print(
            f"  {cfg.name}: split={split_name} | "
            f"train={len(train_ids)} | eval={len(eval_ids)} | total={n}"
        )

    return dataset


def get_trainable_names(dataset: Dict[str, Dict]) -> List[str]:
    return [k for k, v in dataset.items()
            if v["split"] == "train" and len(v["train_ids"]) > 0]


def get_test_names(dataset: Dict[str, Dict]) -> List[str]:
    return [k for k, v in dataset.items()
            if v["split"] == "test" and len(v["eval_ids"]) > 0]


# =============================================================================
# BATCH SAMPLING
# =============================================================================

def sample_batch(dataset: Dict[str, Dict]) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, str]:
    trainable_names = get_trainable_names(dataset)
    if not trainable_names:
        raise RuntimeError("No training sequences available.")

    weights = np.array([len(dataset[n]["train_ids"]) for n in trainable_names], dtype=float)
    weights /= weights.sum()
    seq_name = np.random.choice(trainable_names, p=weights)

    data = dataset[seq_name]
    temp_lq = data["temporal_lq"]
    hq_4d = data["hq_4d"]
    train_ids = data["train_ids"]
    _, _, Hn, Wn = temp_lq.shape

    use_consecutive = (random.random() < 0.5 and len(train_ids) >= BATCH_SIZE)

    if use_consecutive:
        start = random.randint(0, len(train_ids) - BATCH_SIZE)
        idxs = train_ids[start:start + BATCH_SIZE]
        y0 = random.randint(0, Hn - PATCH_SIZE) if USE_PATCHES else 0
        x0 = random.randint(0, Wn - PATCH_SIZE) if USE_PATCHES else 0
    else:
        idxs = np.random.choice(train_ids, size=BATCH_SIZE,
                                replace=(len(train_ids) < BATCH_SIZE))
        y0 = x0 = None

    inp_list, tgt_list = [], []
    for i in idxs:
        if USE_PATCHES:
            y = y0 if use_consecutive else random.randint(0, Hn - PATCH_SIZE)
            x = x0 if use_consecutive else random.randint(0, Wn - PATCH_SIZE)
            inp_list.append(temp_lq[i:i+1, :, y:y+PATCH_SIZE, x:x+PATCH_SIZE])
            tgt_list.append(hq_4d[i:i+1, :, y:y+PATCH_SIZE, x:x+PATCH_SIZE])
        else:
            inp_list.append(temp_lq[i:i+1])
            tgt_list.append(hq_4d[i:i+1])

    inp = torch.cat(inp_list, dim=0).to(DEVICE)
    tgt = torch.cat(tgt_list, dim=0).to(DEVICE)
    return inp, tgt, np.array(idxs), seq_name


# =============================================================================
# TRAINING HELPERS
# =============================================================================

def maybe_clip_gradients(model: nn.Module):
    if USE_GRAD_CLIP:
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)


# =============================================================================
# STAGE 1 TRAINING
# =============================================================================

def train_stage1(gen: MWGeneratorTemporal, dataset: Dict[str, Dict],
                 lpips_fn: LPIPSLoss):
    print("\n" + "=" * 70)
    print("Stage 1 — Paired restoration training (no GAN)")
    print("=" * 70)

    charbonnier = CharbonnierLoss()
    freq_fn = FrequencyLoss()
    opt_g = optim.Adam(gen.parameters(), lr=LR_G, betas=(0.9, 0.999))
    scaler = GradScaler(enabled=USE_AMP)

    scheduler = None
    if USE_LR_SCHEDULER:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            opt_g, mode="min", factor=0.5, patience=3
        )

    history = []
    best_loss = float("inf")

    for ep in range(1, EPOCHS_STAGE1 + 1):
        gen.train()
        run = {k: 0.0 for k in ["total", "char", "lpips", "freq", "we", "ortho", "temp"]}

        for _ in range(STEPS_PER_EPOCH):
            inp, tgt, idxs, _ = sample_batch(dataset)
            opt_g.zero_grad(set_to_none=True)

            if USE_AMP:
                with autocast():
                    out, _, (lvl1_f, lvl2_f) = gen(inp)
                    losses = compute_generator_losses(
                        gen, out, tgt, idxs, lvl1_f, lvl2_f,
                        charbonnier, lpips_fn, freq_fn
                    )
                scaler.scale(losses["total"]).backward()
                scaler.unscale_(opt_g)
                maybe_clip_gradients(gen)
                scaler.step(opt_g)
                scaler.update()
            else:
                out, _, (lvl1_f, lvl2_f) = gen(inp)
                losses = compute_generator_losses(
                    gen, out, tgt, idxs, lvl1_f, lvl2_f,
                    charbonnier, lpips_fn, freq_fn
                )
                losses["total"].backward()
                maybe_clip_gradients(gen)
                opt_g.step()

            for k in run:
                run[k] += float(losses[k].item())

        s = STEPS_PER_EPOCH
        row = {"epoch": ep, **{k: run[k] / s for k in run}}
        history.append(row)

        if scheduler is not None:
            scheduler.step(row["total"])

        if row["total"] < best_loss:
            best_loss = row["total"]
            torch.save({
                "epoch": ep,
                "model": gen.state_dict(),
                "optimizer": opt_g.state_dict(),
                "loss": best_loss,
            }, CKPT_DIR / "best_stage1_model.pth")

        print(
            f"  Epoch {ep:02d}/{EPOCHS_STAGE1} | "
            f"loss={row['total']:.4f} | char={row['char']:.4f} | "
            f"lpips={row['lpips']:.4f} | freq={row['freq']:.4f} | "
            f"we={row['we']:.4f} | temp={row['temp']:.4f}"
        )

        torch.save({
            "epoch": ep,
            "model": gen.state_dict(),
            "optimizer": opt_g.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
        }, CKPT_DIR / f"stage1_epoch_{ep:02d}.pth")

    save_csv(history, METRICS_DIR / "train_stage1_history.csv")


# =============================================================================
# STAGE 2 TRAINING — GAN
# =============================================================================

def train_gan(gen: MWGeneratorTemporal, dataset: Dict[str, Dict],
              lpips_fn: LPIPSLoss):
    print("\n" + "=" * 70)
    print("Stage 2 — GAN fine-tuning")
    print("=" * 70)

    charbonnier = CharbonnierLoss()
    freq_fn = FrequencyLoss()

    D_img = PatchDiscriminator(3).to(DEVICE)
    D_wav = WaveletDiscriminator(9).to(DEVICE)
    init_weights(D_img)
    init_weights(D_wav)

    opt_g = optim.Adam(gen.parameters(), lr=LR_G, betas=(0.9, 0.999))
    opt_di = optim.Adam(D_img.parameters(), lr=LR_D, betas=(0.9, 0.999))
    opt_dw = optim.Adam(D_wav.parameters(), lr=LR_D, betas=(0.9, 0.999))

    scaler_g = GradScaler(enabled=USE_AMP)
    scaler_di = GradScaler(enabled=USE_AMP)
    scaler_dw = GradScaler(enabled=USE_AMP)

    scheduler_g = scheduler_di = scheduler_dw = None
    if USE_LR_SCHEDULER:
        scheduler_g = optim.lr_scheduler.ReduceLROnPlateau(opt_g, mode="min", factor=0.5, patience=3)
        scheduler_di = optim.lr_scheduler.ReduceLROnPlateau(opt_di, mode="min", factor=0.5, patience=3)
        scheduler_dw = optim.lr_scheduler.ReduceLROnPlateau(opt_dw, mode="min", factor=0.5, patience=3)

    history = []
    best_g_loss = float("inf")

    for ep in range(1, EPOCHS_GAN + 1):
        gen.train()
        D_img.train()
        D_wav.train()
        run_g = run_di = run_dw = 0.0

        for _ in range(STEPS_PER_EPOCH_GAN):
            inp, tgt, idxs, _ = sample_batch(dataset)

            # -------------------------------------------------------------
            # Train image discriminator
            # -------------------------------------------------------------
            with torch.no_grad():
                fake, _, (lvl1_f_fake_det, lvl2_f_fake_det) = gen(inp)

            opt_di.zero_grad(set_to_none=True)
            if USE_AMP:
                with autocast():
                    loss_di = (
                        F.relu(1.0 - D_img(tgt)).mean()
                        + F.relu(1.0 + D_img(fake.detach())).mean()
                    )
                scaler_di.scale(loss_di).backward()
                scaler_di.unscale_(opt_di)
                maybe_clip_gradients(D_img)
                scaler_di.step(opt_di)
                scaler_di.update()
            else:
                loss_di = (
                    F.relu(1.0 - D_img(tgt)).mean()
                    + F.relu(1.0 + D_img(fake.detach())).mean()
                )
                loss_di.backward()
                maybe_clip_gradients(D_img)
                opt_di.step()

            # -------------------------------------------------------------
            # Train wavelet discriminator
            # -------------------------------------------------------------
            with torch.no_grad():
                gt_L1, _ = gen.wd.forward_analysis_2level(tgt)

            wav_real = torch.cat([gt_L1[1], gt_L1[2], gt_L1[3]], dim=1)
            wav_fake = torch.cat([
                lvl1_f_fake_det[1].detach(),
                lvl1_f_fake_det[2].detach(),
                lvl1_f_fake_det[3].detach()
            ], dim=1)

            opt_dw.zero_grad(set_to_none=True)
            if USE_AMP:
                with autocast():
                    loss_dw = (
                        F.relu(1.0 - D_wav(wav_real)).mean()
                        + F.relu(1.0 + D_wav(wav_fake)).mean()
                    )
                scaler_dw.scale(loss_dw).backward()
                scaler_dw.unscale_(opt_dw)
                maybe_clip_gradients(D_wav)
                scaler_dw.step(opt_dw)
                scaler_dw.update()
            else:
                loss_dw = (
                    F.relu(1.0 - D_wav(wav_real)).mean()
                    + F.relu(1.0 + D_wav(wav_fake)).mean()
                )
                loss_dw.backward()
                maybe_clip_gradients(D_wav)
                opt_dw.step()

            # -------------------------------------------------------------
            # Train generator
            # -------------------------------------------------------------
            opt_g.zero_grad(set_to_none=True)
            if USE_AMP:
                with autocast():
                    fake, _, (lvl1_f, lvl2_f) = gen(inp)
                    losses = compute_generator_losses(
                        gen, fake, tgt, idxs, lvl1_f, lvl2_f,
                        charbonnier, lpips_fn, freq_fn
                    )
                    adv_img = -D_img(fake).mean()
                    wav_out = torch.cat([lvl1_f[1], lvl1_f[2], lvl1_f[3]], dim=1)
                    adv_wav = -D_wav(wav_out).mean()
                    g_loss = losses["total"] + ADV_IMG_W * adv_img + ADV_WAV_W * adv_wav

                scaler_g.scale(g_loss).backward()
                scaler_g.unscale_(opt_g)
                maybe_clip_gradients(gen)
                scaler_g.step(opt_g)
                scaler_g.update()
            else:
                fake, _, (lvl1_f, lvl2_f) = gen(inp)
                losses = compute_generator_losses(
                    gen, fake, tgt, idxs, lvl1_f, lvl2_f,
                    charbonnier, lpips_fn, freq_fn
                )
                adv_img = -D_img(fake).mean()
                wav_out = torch.cat([lvl1_f[1], lvl1_f[2], lvl1_f[3]], dim=1)
                adv_wav = -D_wav(wav_out).mean()
                g_loss = losses["total"] + ADV_IMG_W * adv_img + ADV_WAV_W * adv_wav

                g_loss.backward()
                maybe_clip_gradients(gen)
                opt_g.step()

            run_g += float(g_loss.item())
            run_di += float(loss_di.item())
            run_dw += float(loss_dw.item())

        s = STEPS_PER_EPOCH_GAN
        row = {
            "epoch": ep,
            "g_loss": run_g / s,
            "d_img_loss": run_di / s,
            "d_wav_loss": run_dw / s
        }
        history.append(row)

        if scheduler_g is not None:
            scheduler_g.step(row["g_loss"])
            scheduler_di.step(row["d_img_loss"])
            scheduler_dw.step(row["d_wav_loss"])

        if row["g_loss"] < best_g_loss:
            best_g_loss = row["g_loss"]
            torch.save({
                "epoch": ep,
                "model": gen.state_dict(),
                "D_img": D_img.state_dict(),
                "D_wav": D_wav.state_dict(),
                "g_loss": best_g_loss,
            }, CKPT_DIR / "best_stage2_model.pth")

        print(
            f"  [GAN] Epoch {ep:02d}/{EPOCHS_GAN} | "
            f"G={row['g_loss']:.4f} | D_img={row['d_img_loss']:.4f} | "
            f"D_wav={row['d_wav_loss']:.4f}"
        )

        torch.save({
            "epoch": ep,
            "model": gen.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_di": opt_di.state_dict(),
            "opt_dw": opt_dw.state_dict(),
        }, CKPT_DIR / f"stage2_epoch_{ep:02d}.pth")

    save_csv(history, METRICS_DIR / "train_stage2_history.csv")


# =============================================================================
# EFFICIENCY MEASUREMENT
# =============================================================================

def measure_efficiency(gen: nn.Module, n_runs: int = 100) -> Dict:
    gen.eval()

    total_params = sum(p.numel() for p in gen.parameters())
    trainable_params = sum(p.numel() for p in gen.parameters() if p.requires_grad)

    gpu_name = "CPU"
    peak_mem_mb = 0.0
    dummy = torch.zeros(1, 9, H, W, device=DEVICE)

    if DEVICE.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            gen(dummy)
        torch.cuda.synchronize()
        peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    with torch.no_grad():
        for _ in range(20):
            gen(dummy)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    times_ms = []
    with torch.no_grad():
        for _ in range(n_runs):
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen(dummy)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    flops_g = None
    try:
        from thop import profile
        flops, _ = profile(gen, inputs=(dummy,), verbose=False)
        flops_g = float(flops / 1e9)
    except Exception:
        pass

    result = {
        "device": str(DEVICE),
        "gpu_name": gpu_name,
        "total_params": int(total_params),
        "total_params_m": float(total_params / 1e6),
        "trainable_params_m": float(trainable_params / 1e6),
        "peak_memory_mb": float(peak_mem_mb),
        "mean_ms": float(np.mean(times_ms)),
        "std_ms": float(np.std(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "fps": float(1000.0 / np.mean(times_ms)),
        "flops_g": flops_g,
    }

    print("\n" + "=" * 60)
    print("Efficiency Metrics")
    print("=" * 60)
    print(f"  Device           : {result['device']} ({result['gpu_name']})")
    print(f"  Total params     : {result['total_params_m']:.2f} M")
    print(f"  Peak GPU memory  : {result['peak_memory_mb']:.1f} MB")
    print(f"  Inference time   : {result['mean_ms']:.2f} ± {result['std_ms']:.2f} ms/frame")
    print(f"  95th percentile  : {result['p95_ms']:.2f} ms/frame")
    print(f"  Throughput       : {result['fps']:.1f} FPS")
    if result["flops_g"] is not None:
        print(f"  FLOPs            : {result['flops_g']:.2f} GFLOPs")
    else:
        print("  FLOPs            : run 'pip install thop' to enable")
    print("=" * 60)

    return result


# =============================================================================
# QUALITATIVE FIGURES
# =============================================================================

CROP_COORDINATES = {}
EVALUATED_FRAMES = {}

def choose_crop_region(gt: np.ndarray, lq: np.ndarray) -> Tuple[int, int]:
    H_img, W_img = gt.shape[:2]
    step = max(8, CROP_SIZE // 2)
    best_x, best_y, best_err = 0, 0, -1.0

    for y in range(0, H_img - CROP_SIZE + 1, step):
        for x in range(0, W_img - CROP_SIZE + 1, step):
            err = np.mean(
                (gt[y:y+CROP_SIZE, x:x+CROP_SIZE] - lq[y:y+CROP_SIZE, x:x+CROP_SIZE]) ** 2
            )
            if err > best_err:
                best_err = err
                best_x, best_y = x, y

    return best_x, best_y


def save_zoomed_comparison(seq_name: str, frame_idx: int,
                           lq_np: np.ndarray, out_np: np.ndarray,
                           gt_np: np.ndarray):
    x, y = choose_crop_region(gt_np, lq_np)

    CROP_COORDINATES[f"{seq_name}_{frame_idx}"] = {
        "x": int(x),
        "y": int(y),
        "crop_size": int(CROP_SIZE),
        "crop_scale": int(CROP_SCALE),
    }

    images = [lq_np, out_np, gt_np]
    labels = ["LQ input", "Ours (MW-GAN)", "HQ (GT)"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    for col, (img, label) in enumerate(zip(images, labels)):
        framed = img.copy()
        cv2.rectangle(framed, (x, y), (x + CROP_SIZE, y + CROP_SIZE),
                      color=(1.0, 0.0, 0.0), thickness=2)
        axes[0, col].imshow(np.clip(framed, 0, 1))
        axes[0, col].set_title(label, fontsize=13, fontweight="bold")
        axes[0, col].axis("off")

        crop = img[y:y+CROP_SIZE, x:x+CROP_SIZE]
        crop = cv2.resize(
            crop,
            (CROP_SIZE * CROP_SCALE, CROP_SIZE * CROP_SCALE),
            interpolation=cv2.INTER_NEAREST
        )
        axes[1, col].imshow(np.clip(crop, 0, 1))
        axes[1, col].set_title(f"{label} (crop ×{CROP_SCALE})", fontsize=11)
        axes[1, col].axis("off")

    plt.suptitle(f"{seq_name} — frame {frame_idx}", fontsize=14)
    plt.tight_layout()

    out_dir = CROPS_DIR / seq_name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"frame_{frame_idx:04d}_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved crop figure → {save_path}")


# =============================================================================
# METRIC COMPUTATION
# =============================================================================

def compute_metrics(gt_np: np.ndarray, pred_np: np.ndarray,
                    lpips_fn: LPIPSLoss) -> Tuple[float, float, float]:
    gt_y = to_y_channel(gt_np)
    pred_y = to_y_channel(pred_np)
    psnr = psnr_score(gt_y, pred_y, data_range=1.0)
    ssim = ssim_score(gt_y, pred_y, data_range=1.0)

    gt_t = torch.from_numpy(np.transpose(gt_np, (2, 0, 1))).unsqueeze(0).float().to(DEVICE)
    pred_t = torch.from_numpy(np.transpose(pred_np, (2, 0, 1))).unsqueeze(0).float().to(DEVICE)
    with torch.no_grad():
        lpv = lpips_fn(pred_t, gt_t).item()

    return float(psnr), float(ssim), float(lpv)


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_sequence(gen: MWGeneratorTemporal, data: Dict,
                      lpips_fn: LPIPSLoss) -> Dict:
    cfg = data["cfg"]
    eval_ids = data["eval_ids"]
    temp_lq = data["temporal_lq"]
    hq_4d = data["hq_4d"]
    lq_4d = data["lq_4d"]

    EVALUATED_FRAMES[cfg.name] = [int(i) for i in eval_ids.tolist()]

    Path(cfg.enh_dir).mkdir(parents=True, exist_ok=True)
    print(f"\nEvaluating: {cfg.name}  ({len(eval_ids)} test frames)")

    gen.eval()
    enhanced_frames = []
    with torch.no_grad():
        for i in eval_ids:
            inp = temp_lq[i:i+1].to(DEVICE)
            out, _, _ = gen(inp)
            enhanced_frames.append(tensor_to_rgb01(out[0]))

    save_frames_as_video(enhanced_frames, cfg.enhanced_video_path, OUT_FPS)

    n_crops = min(NUM_CROP_FRAMES, len(eval_ids))
    crop_j_set = set(int(j) for j in np.linspace(0, len(eval_ids) - 1, n_crops))

    psnr_list = []
    ssim_list = []
    lpips_list = []
    frame_rows = []

    for j, i in enumerate(eval_ids):
        gt_np = tensor_to_rgb01(hq_4d[i])
        lq_np = tensor_to_rgb01(lq_4d[i])
        out_np = enhanced_frames[j]

        psnr_val, ssim_val, lpips_val = compute_metrics(gt_np, out_np, lpips_fn)
        psnr_list.append(psnr_val)
        ssim_list.append(ssim_val)
        lpips_list.append(lpips_val)

        frame_rows.append({
            "sequence": cfg.name,
            "frame": int(i),
            "psnr": psnr_val,
            "ssim": ssim_val,
            "lpips": lpips_val
        })

        cv2.imwrite(str(Path(cfg.enh_dir) / f"enh_{i:04d}.png"), to_bgr_uint8(out_np))

        if SAVE_CROPS and j in crop_j_set:
            save_zoomed_comparison(cfg.name, int(i), lq_np, out_np, gt_np)

    save_csv(frame_rows, METRICS_DIR / f"{cfg.name}_per_frame.csv")

    idx = np.arange(len(eval_ids))
    for vals, ylabel, fname in [
        (psnr_list, "Y-PSNR (dB)", f"{cfg.name}_psnr.png"),
        (ssim_list, "Y-SSIM", f"{cfg.name}_ssim.png"),
        (lpips_list, "LPIPS (lower = better)", f"{cfg.name}_lpips.png"),
    ]:
        plt.figure(figsize=(12, 5))
        plt.plot(idx, vals, linewidth=1.5, marker="o", markersize=2)
        plt.axhline(y=float(np.mean(vals)), color="r", linestyle="--",
                    label=f"Mean: {np.mean(vals):.3f}")
        plt.xlabel("Test frame index", fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.title(f"{ylabel} — {cfg.name}", fontsize=13)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(METRICS_DIR / fname, dpi=120)
        plt.close()

    summary = {
        "name": cfg.name,
        "split": data["split"],
        "frames": len(eval_ids),
        "psnr": float(np.mean(psnr_list)) if psnr_list else None,
        "ssim": float(np.mean(ssim_list)) if ssim_list else None,
        "lpips": float(np.mean(lpips_list)) if lpips_list else None,
    }

    print(f"  Y-PSNR: {summary['psnr']:.3f} dB | "
          f"Y-SSIM: {summary['ssim']:.4f} | "
          f"LPIPS: {summary['lpips']:.4f}")
    return summary


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "=" * 80)
    print("  MW-GAN: Wavelet-based Compressed Video Enhancement — ICIP Revision")
    print("  Sequence-level generalisation evaluation")
    print("=" * 80)

    log_environment()

    print(f"  Device          : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  GPU             : {torch.cuda.get_device_name(0)}")
    else:
        print("  Warning         : Running on CPU. Training will be very slow.")
        print("  Recommendation  : Use a GPU or Google Colab for reasonable speed.")
    print(f"  Train sequences : {sorted(TRAIN_SEQUENCE_NAMES)}")
    print(f"  Test sequences  : {sorted(TEST_SEQUENCE_NAMES)}")
    print(f"  H.265 CRF       : {H265_CRF}")
    print(f"  Results root    : {RUN_ROOT}")
    print(f"  AMP enabled     : {USE_AMP}")
    print("=" * 80)

    ffmpeg_ok = check_ffmpeg()
    if ffmpeg_ok:
        print("\nFFmpeg found — LQ frames will use real H.265 compression.")
    else:
        print("\nFFmpeg not found — falling back to synthetic degradation.")
        print("Install FFmpeg from https://ffmpeg.org for better LQ frame quality.")

    if not check_video_files(VIDEO_CONFIGS):
        raise FileNotFoundError("One or more input video files are missing. Update VIDEO_PATHS.")

    print("\nLoading dataset ...")
    dataset = build_dataset(VIDEO_CONFIGS, use_real_compression=ffmpeg_ok)

    trainable = get_trainable_names(dataset)
    test_names = get_test_names(dataset)

    if not trainable:
        raise RuntimeError("No training sequences found. Check TRAIN_SEQUENCE_NAMES.")
    if not test_names:
        raise RuntimeError("No test sequences found. Check TEST_SEQUENCE_NAMES.")

    print(f"\nTraining sequences : {trainable}")
    print(f"Test sequences     : {test_names}")

    print("\nInitialising model ...")
    gen = MWGeneratorTemporal(nf=NF, num_blocks=NUM_BLOCKS).to(DEVICE)
    init_weights(gen)
    n_params = sum(p.numel() for p in gen.parameters())
    print(f"  Parameters: {n_params:,} ({n_params / 1e6:.2f} M)")

    lpips_fn = LPIPSLoss(device=DEVICE)

    # Stage 1
    train_stage1(gen, dataset, lpips_fn)

    # Stage 2
    if USE_GAN:
        train_gan(gen, dataset, lpips_fn)

    final_path = CKPT_DIR / "final_model.pth"
    torch.save({
        "model": gen.state_dict(),
        "config": {
            "nf": NF,
            "num_blocks": NUM_BLOCKS,
            "target_size": TARGET_SIZE,
            "h265_crf": H265_CRF,
            "train_sequences": sorted(TRAIN_SEQUENCE_NAMES),
            "test_sequences": sorted(TEST_SEQUENCE_NAMES),
            "use_amp": USE_AMP,
            "use_grad_clip": USE_GRAD_CLIP,
            "grad_clip_norm": GRAD_CLIP_NORM,
        }
    }, final_path)
    print(f"\nFinal model saved to: {final_path}")

    efficiency = measure_efficiency(gen, n_runs=100)
    save_json(efficiency, METRICS_DIR / "efficiency.json")

    print("\nEvaluating on test sequences ...")
    results = []
    for seq_name in test_names:
        result = evaluate_sequence(gen, dataset[seq_name], lpips_fn)
        results.append(result)

    save_json(results, METRICS_DIR / "results_summary.json")
    save_csv(results, METRICS_DIR / "results_summary.csv")

    save_json(CROP_COORDINATES, METRICS_DIR / "crop_coordinates.json")
    save_json(EVALUATED_FRAMES, METRICS_DIR / "evaluated_frames.json")

    all_metrics = []
    for r in results:
        all_metrics.append({
            "sequence": r["name"],
            "split": r["split"],
            "frames": r["frames"],
            "psnr": r["psnr"],
            "ssim": r["ssim"],
            "lpips": r["lpips"],
            "params_m": efficiency["total_params_m"],
            "inference_ms": efficiency["mean_ms"],
            "fps": efficiency["fps"],
            "flops_g": efficiency["flops_g"],
        })
    save_csv(all_metrics, METRICS_DIR / "all_metrics_summary.csv")

    print("\n" + "=" * 80)
    print("  Final Results — sequence-level generalisation (copy into Table 2)")
    print("  Model trained on: " + ", ".join(sorted(TRAIN_SEQUENCE_NAMES)))
    print("  Model tested on : " + ", ".join(sorted(TEST_SEQUENCE_NAMES)))
    print("=" * 80)
    print(f"  {'Sequence':<15} {'Frames':>7} {'Y-PSNR':>9} {'Y-SSIM':>9} {'LPIPS':>9}")
    print("  " + "-" * 58)
    for r in results:
        print(f"  {r['name']:<15} {r['frames']:>7} "
              f"{r['psnr']:>9.3f} {r['ssim']:>9.4f} {r['lpips']:>9.4f}")
    if len(results) > 1:
        valid = [r for r in results if r["psnr"] is not None]
        avg_p = np.mean([r["psnr"] for r in valid])
        avg_s = np.mean([r["ssim"] for r in valid])
        avg_lp = np.mean([r["lpips"] for r in valid])
        print("  " + "-" * 58)
        print(f"  {'Average':<15} {'':>7} {avg_p:>9.3f} {avg_s:>9.4f} {avg_lp:>9.4f}")
    print("=" * 80)

    print(f"\n  Params         : {efficiency['total_params_m']:.2f} M")
    print(f"  Inference time : {efficiency['mean_ms']:.2f} ms/frame")
    print(f"  Throughput     : {efficiency['fps']:.1f} FPS")
    if efficiency["flops_g"] is not None:
        print(f"  FLOPs          : {efficiency['flops_g']:.2f} GFLOPs")

    print(f"\n  Checkpoints : {CKPT_DIR}")
    print(f"  Metrics     : {METRICS_DIR}")
    print(f"  Crop figures: {CROPS_DIR}")
    print(f"  Videos      : {VIDEOS_DIR}")
    print("\nDone!")


 