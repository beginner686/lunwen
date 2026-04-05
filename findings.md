# Findings

## Initial
- Top-level items include `.idea`, `.venv`, `src`, `venv`, `readme.md`, `使用说明.md`, `实验报告.md`, `项目总结.md`, and `PROJECT_COMPLETION.md`.
- The repository appears to be a Python project with virtual environment folders committed alongside source files.

## Structure Scan
- The active codebase is under `src/` and is organized into `models/`, `detector/`, `attacks/`, and `utils/`.
- The project also stores dataset artifacts in `src/dataset/` and generated outputs in `src/results/`.
- Key runnable scripts include `run_pipeline.py`, `quick_demo.py`, `train_classifier.py`, `train_detector.py`, `extract_features.py`, and `evaluate_detector.py`.

## Architecture Summary
- The project implements an end-to-end adversarial sample detection workflow for CIFAR-10 using a modified ResNet18 classifier plus LR/MLP detectors trained on layer-statistics features.
- Execution flow is: train classifier -> generate adversarial samples -> extract hook-based layer features -> train detector -> evaluate and visualize.
- The repository already contains bundled CIFAR-10 data, trained detector/model artifacts, figures, and an evaluation report showing 99.62% LR accuracy on 800 FGSM test samples.
- Root-level Chinese documents (`使用说明.md`, `实验报告.md`, `项目总结.md`, `PROJECT_COMPLETION.md`) mainly expand usage guidance, experiment write-up, and project completion summary.
- Virtual environment directories are present in the repo but are environment artifacts rather than core project source.
