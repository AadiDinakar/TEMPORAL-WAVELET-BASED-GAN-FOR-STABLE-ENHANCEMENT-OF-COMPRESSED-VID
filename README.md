# Temporal Wavelet-Based GAN for Stable Enhancement of Compressed Video

## Overview

This project presents a PyTorch-based framework for enhancing HEVC-compressed video. It combines temporal information from neighbouring frames with wavelet-domain processing and generative adversarial learning to improve visual quality and maintain consistency across consecutive frames.

## Problem Addressed

HEVC compression can introduce visual artefacts such as blocking, ringing, loss of fine details, and temporal flicker. Although frame-based enhancement methods can improve individual frames, they may produce inconsistent results across time.

This project aims to reduce compression artefacts and improve temporal stability without relying on optical-flow estimation.

## Technical Approach

- Three-frame temporal input using the previous, current, and next frames
- Learnable two-level wavelet decomposition
- High-frequency temporal fusion
- Cross-scale wavelet attention
- Residual convolutional neural network
- Inverse wavelet reconstruction
- RGB-domain and wavelet-domain adversarial discriminators
- PyTorch-based model training and evaluation
