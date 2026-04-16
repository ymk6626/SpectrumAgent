from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision.models import resnet18


def _mask_to_bbox_xyxy(mask: np.ndarray) -> list[int]:
	ys, xs = np.where(mask > 0)
	if len(xs) == 0:
		return [0, 0, 0, 0]
	return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _estimate_mask_spectral_stats(mask_bin: np.ndarray, freq_low_mhz: float, freq_high_mhz: float) -> tuple[int, float | None, float | None]:
	area = int(mask_bin.sum())
	if area <= 0:
		return 0, None, None
	h, _ = mask_bin.shape
	row_occ = mask_bin.mean(axis=1)
	rows = np.where(row_occ > 0)[0]
	if len(rows) == 0:
		return area, None, None

	def row_to_mhz(r: np.ndarray | float) -> np.ndarray | float:
		return freq_high_mhz - (np.asarray(r) / max(1, h - 1)) * (freq_high_mhz - freq_low_mhz)

	f_top = float(row_to_mhz(float(rows.min())))
	f_bottom = float(row_to_mhz(float(rows.max())))
	bw = abs(f_top - f_bottom)

	weights = row_occ[rows]
	if float(weights.sum()) <= 1e-12:
		center = 0.5 * (f_top + f_bottom)
	else:
		center = float(np.average(row_to_mhz(rows).astype(np.float64), weights=weights.astype(np.float64)))
	return area, round(center, 4), round(float(bw), 4)


class SpecClaNet(nn.Module):
	def __init__(self, num_classes: int, max_instances: int) -> None:
		super().__init__()
		backbone = resnet18(weights=None)
		self.conv1 = backbone.conv1
		self.bn1 = backbone.bn1
		self.relu = backbone.relu
		self.maxpool = backbone.maxpool
		self.layer1 = backbone.layer1
		self.layer2 = backbone.layer2
		self.layer3 = backbone.layer3
		self.layer4 = backbone.layer4
		self.mask_low_head = nn.Conv2d(512, max_instances, kernel_size=1)
		self.mask_decoder = nn.Sequential(
			nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),
			nn.ReLU(inplace=True),
			nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
			nn.ReLU(inplace=True),
			nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
			nn.ReLU(inplace=True),
			nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
			nn.ReLU(inplace=True),
			nn.ConvTranspose2d(32, max_instances, kernel_size=2, stride=2),
		)
		self.cls_head = nn.Linear(512, num_classes)
		self.obj_head = nn.Linear(512, 1)

	def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		x = self.relu(self.bn1(self.conv1(x)))
		x = self.maxpool(x)
		x = self.layer1(x)
		x = self.layer2(x)
		x = self.layer3(x)
		f = self.layer4(x)
		mask_low_logits = self.mask_low_head(f)
		mask_logits = self.mask_decoder(f)
		mask_low_prob = torch.sigmoid(mask_low_logits).unsqueeze(2)
		feat = f.unsqueeze(1)
		weighted_sum = (feat * mask_low_prob).sum(dim=(3, 4))
		weight = mask_low_prob.sum(dim=(3, 4)) + 1e-6
		route_feat = weighted_sum / weight
		obj_logits = self.obj_head(route_feat).squeeze(-1)
		cls_logits = self.cls_head(route_feat)
		return obj_logits, cls_logits, mask_logits


@dataclass
class OverlapRecognitionTool:
	model_path: Path
	output_root: Path
	freq_low_mhz: float = 2580.0
	freq_high_mhz: float = 2620.0

	def __post_init__(self) -> None:
		self._model: SpecClaNet | None = None
		self._class_names: list[str] = []
		self._img_size = 256
		self._max_instances = 3
		self._conf_threshold = 0.35
		self._mask_threshold = 0.5
		self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	def _load(self) -> None:
		if self._model is not None:
			return
		ckpt = torch.load(self.model_path, map_location=self._device)
		cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
		self._class_names = list(ckpt.get("class_names", []))
		if not self._class_names:
			self._class_names = ["chirp", "cw", "gfsk", "nr_ofdm", "wb_noise"]
		self._img_size = int(cfg.get("img_size", self._img_size))
		self._max_instances = int(cfg.get("max_instances", self._max_instances))
		self._conf_threshold = float(cfg.get("conf_threshold", self._conf_threshold))
		self._mask_threshold = float(cfg.get("mask_threshold", self._mask_threshold))

		model = SpecClaNet(num_classes=len(self._class_names), max_instances=self._max_instances).to(self._device)
		model.load_state_dict(ckpt["model_state"])
		model.eval()
		self._model = model

	def __call__(self, params: dict[str, Any]) -> dict[str, Any]:
		self._load()
		assert self._model is not None
		image_path = Path(str(params["image_path"]))

		conf_thr = float(params.get("conf_threshold", self._conf_threshold))
		mask_thr = float(params.get("mask_threshold", self._mask_threshold))

		img = Image.open(image_path).convert("RGB").resize((self._img_size, self._img_size))
		arr = np.array(img, dtype=np.float32) / 255.0
		x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self._device)

		with torch.no_grad():
			obj_logits, cls_logits, mask_logits = self._model(x)

		obj_prob = torch.sigmoid(obj_logits[0])
		cls_prob = cls_logits[0].softmax(dim=-1)
		cls_score, cls_id = cls_prob.max(dim=-1)
		score = obj_prob * cls_score

		out_dir = self.output_root / "speccla"
		out_dir.mkdir(parents=True, exist_ok=True)

		signals: list[dict[str, Any]] = []
		for i in range(score.shape[0]):
			s = float(score[i].item())
			if s < conf_thr:
				continue
			cls_idx = int(cls_id[i].item())
			mask_bin = (torch.sigmoid(mask_logits[0, i]).cpu().numpy() >= mask_thr).astype(np.uint8)
			bbox = _mask_to_bbox_xyxy(mask_bin)
			area_pixels, center_freq_mhz, est_bandwidth_mhz = _estimate_mask_spectral_stats(
				mask_bin,
				self.freq_low_mhz,
				self.freq_high_mhz,
			)

			mask_path = out_dir / f"{image_path.stem}_{i}.png"
			Image.fromarray((mask_bin * 255).astype(np.uint8), mode="L").save(mask_path)

			signals.append(
				{
					"signal_id": len(signals),
					"mask_path": str(mask_path.as_posix()),
					"bbox_xyxy": bbox,
					"mask_area_pixels": area_pixels,
					"center_freq_mhz": center_freq_mhz,
					"est_bandwidth_mhz": est_bandwidth_mhz,
					"class_id": cls_idx,
					"class_name": self._class_names[cls_idx],
					"score": round(s, 6),
				}
			)

		return {
			"status": "ok",
			"tool": "overlap_recognition",
			"input": {"image_path": str(image_path.as_posix())},
			"result": {
				"signal_count": len(signals),
				"signals": signals,
			},
		}

