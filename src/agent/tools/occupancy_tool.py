from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
	def __init__(self, in_ch: int, out_ch: int) -> None:
		super().__init__()
		self.seq = nn.Sequential(
			nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
			nn.BatchNorm2d(out_ch),
			nn.ReLU(inplace=True),
			nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
			nn.BatchNorm2d(out_ch),
			nn.ReLU(inplace=True),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.seq(x)


class TinyUNet(nn.Module):
	def __init__(self, in_ch: int = 3, out_ch: int = 1, base: int = 32) -> None:
		super().__init__()
		self.enc1 = ConvBlock(in_ch, base)
		self.enc2 = ConvBlock(base, base * 2)
		self.enc3 = ConvBlock(base * 2, base * 4)
		self.pool = nn.MaxPool2d(2)
		self.bottleneck = ConvBlock(base * 4, base * 8)
		self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
		self.dec3 = ConvBlock(base * 8, base * 4)
		self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
		self.dec2 = ConvBlock(base * 4, base * 2)
		self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
		self.dec1 = ConvBlock(base * 2, base)
		self.head = nn.Conv2d(base, out_ch, kernel_size=1)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		e1 = self.enc1(x)
		e2 = self.enc2(self.pool(e1))
		e3 = self.enc3(self.pool(e2))
		b = self.bottleneck(self.pool(e3))
		d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
		d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
		d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
		return self.head(d1)


def _mask_to_available_bands(mask: np.ndarray, freq_low_mhz: float, freq_high_mhz: float) -> list[list[float]]:
	mask_for_freq = np.flipud(mask)
	row_occ = mask_for_freq.mean(axis=1)
	available = row_occ < 0.05
	bands: list[list[float]] = []
	start = None
	h = len(available)
	for i, flag in enumerate(available):
		if flag and start is None:
			start = i
		elif (not flag) and start is not None:
			end = i - 1
			if end - start + 1 >= 3:
				f0 = freq_low_mhz + (start / max(1, h - 1)) * (freq_high_mhz - freq_low_mhz)
				f1 = freq_low_mhz + (end / max(1, h - 1)) * (freq_high_mhz - freq_low_mhz)
				bands.append([round(float(f0), 4), round(float(f1), 4)])
			start = None
	if start is not None:
		end = h - 1
		if end - start + 1 >= 3:
			f0 = freq_low_mhz + (start / max(1, h - 1)) * (freq_high_mhz - freq_low_mhz)
			f1 = freq_low_mhz + (end / max(1, h - 1)) * (freq_high_mhz - freq_low_mhz)
			bands.append([round(float(f0), 4), round(float(f1), 4)])
	return bands


@dataclass
class SpectrumOccupancyTool:
	model_path: Path
	output_root: Path

	def __post_init__(self) -> None:
		self._model: TinyUNet | None = None
		self._thr = 0.6
		self._freq_low = 2580.0
		self._freq_high = 2620.0
		self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	def _load(self) -> None:
		if self._model is not None:
			return
		ckpt = torch.load(self.model_path, map_location=self._device)
		cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
		self._thr = float(cfg.get("threshold", self._thr))
		self._freq_low = float(cfg.get("freq_low_mhz", self._freq_low))
		self._freq_high = float(cfg.get("freq_high_mhz", self._freq_high))

		model = TinyUNet().to(self._device)
		model.load_state_dict(ckpt["model_state"])
		model.eval()
		self._model = model

	def __call__(self, params: dict[str, Any]) -> dict[str, Any]:
		self._load()
		assert self._model is not None

		image_path = Path(str(params["image_path"]))
		threshold = float(params.get("threshold", self._thr))

		img = Image.open(image_path).convert("RGB")
		arr = np.array(img, dtype=np.float32) / 255.0
		h, w = arr.shape[:2]

		# TinyUNet has 3 downsampling stages; pad H/W to multiples of 8 to keep skip shapes aligned.
		pad_h = (8 - (h % 8)) % 8
		pad_w = (8 - (w % 8)) % 8
		if pad_h or pad_w:
			arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")

		x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self._device)

		with torch.no_grad():
			logits = self._model(x)
			prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

		# Crop back to original image size so downstream metrics/map keep original resolution.
		prob = prob[:h, :w]

		mask = (prob >= threshold).astype(np.uint8)
		occ_ratio = float(mask.mean())
		bands = _mask_to_available_bands(mask, self._freq_low, self._freq_high)

		out_dir = self.output_root / "specocc"
		out_dir.mkdir(parents=True, exist_ok=True)
		out_png = out_dir / f"{image_path.stem}_occupancy.png"

		rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
		rgb[mask > 0] = np.array([255, 0, 0], dtype=np.uint8)
		Image.fromarray(rgb, mode="RGB").save(out_png)

		return {
			"status": "ok",
			"tool": "spectrum_occupancy",
			"input": {"image_path": str(image_path.as_posix())},
			"result": {
				"occupancy_ratio": occ_ratio,
				"available_bands_mhz": bands,
				"occupancy_map_url": str(out_png.as_posix()),
			},
		}

