"""Original RGB-I3D feature path and exact five-crop preprocessing."""

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
REFERENCE = PROJECT / 'models/original/XDVioOriginalModel'
SOURCE = Path('/mnt/d/tutorés/XDVioDet/XDVioOriginalModel/video_features')
CROP_NAMES = ('center', 'top_left', 'top_right', 'bottom_left', 'bottom_right')


def strict_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_original(source=SOURCE):
    source = Path(source)
    spec = importlib.util.spec_from_file_location('edgevio_original_i3d', source / 'models/i3d/i3d_src/i3d_net.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.I3D(num_classes=400, modality='rgb')
    state = torch.load(source / 'models/i3d/checkpoints/i3d_rgb.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.float().eval()


class RGBI3D(torch.nn.Module):
    """Retain the original feature path, with classifier parameters removed."""

    def __init__(self, original):
        super().__init__()
        import copy
        self.backbone = copy.deepcopy(original)
        del self.backbone.conv3d_0c_1x1
        del self.backbone.dropout
        del self.backbone.softmax
        self.eval()

    def forward(self, rgb_clip):
        return self.backbone(rgb_clip, features=True)


def crop_geometry(height, width):
    scale = 256 / min(height, width)
    new_width = max(256, int(round(width * scale)))
    new_height = max(256, int(round(height * scale)))
    y, x = new_height - 224, new_width - 224
    return new_height, new_width, ((y // 2, x // 2), (0, 0), (0, x), (y, 0), (y, x))


def preprocess(frames_rgb):
    if frames_rgb.dtype != np.uint8 or frames_rgb.ndim != 4 or frames_rgb.shape[0] != 16 or frames_rgb.shape[-1] != 3:
        raise ValueError('Expected uint8 RGB frames [16,H,W,3]')
    height, width = frames_rgb.shape[1:3]
    new_height, new_width, positions = crop_geometry(height, width)
    pending = []
    for frame in frames_rgb:
        if (new_height, new_width) != (height, width):
            frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        crops = [frame[y:y + 224, x:x + 224] for y, x in positions]
        pending.append(np.transpose(np.stack(crops), (0, 3, 1, 2)))
    clip = torch.from_numpy(np.stack(pending, axis=2)).float()
    return clip.mul_(2.0 / 255.0).sub_(1.0).contiguous()
