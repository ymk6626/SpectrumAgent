---
name: signal_parameter_estimation
keywords: 参数,中心频率,带宽,持续时间,parameter,center,bandwidth
tools: overlap_recognition
run_in_parallel: false
---

# Skill: Signal Parameter Estimation

## When to use
- User asks for center frequency, bandwidth, and route-level measurements.

## Inputs
- image_path

## Expected outputs
- signals[].center_freq_mhz
- signals[].est_bandwidth_mhz
- signals[].mask_area_pixels

## Notes
- Current implementation derives parameters from predicted masks.
- Future versions can swap in dedicated parameter regression tools.
