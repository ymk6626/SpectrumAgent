---
name: overlap_signal_recognition
keywords: 混叠,信号类型,识别,哪几类,classification,class,调制类型
tools: overlap_recognition
run_in_parallel: false
---

# Skill: Overlap Signal Recognition

## When to use
- User asks what signal types are present in a spectrogram.
- User asks per-route class and confidence.

## Inputs
- image_path
- optional conf_threshold, mask_threshold

## Expected outputs
- signal_count
- signals[].class_name
- signals[].score
- signals[].mask_path

## Notes
- This skill can also provide coarse parameter estimates from mask geometry.
