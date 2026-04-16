---
name: spectrum_occupancy_analysis
keywords: 占用,空闲,可用频段,occupancy,available band,闲置频段
tools: spectrum_occupancy
run_in_parallel: false
---

# Skill: Spectrum Occupancy Analysis

## When to use
- User asks occupancy ratio or available frequency bands.
- User asks for occupied map visualization.

## Inputs
- image_path: path of one spectrogram image.
- optional threshold.

## Expected outputs
- occupancy_ratio
- available_bands_mhz
- occupancy_map_url

## Notes
- Use this skill as baseline context for most spectrum questions.
