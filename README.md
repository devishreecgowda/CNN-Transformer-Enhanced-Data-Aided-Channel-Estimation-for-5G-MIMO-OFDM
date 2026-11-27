# CNN-Transformer Enhanced Data-Aided Channel Estimation for 5G MIMO-OFDM

## Overview

This project implements a hybrid CNN-Transformer framework for data-aided channel estimation in MIMO-OFDM wireless communication systems.

The model combines multi-scale CNN feature extraction with Transformer-based attention to capture local channel characteristics and long-range dependencies. A Channel Awareness Module (CAM) incorporates channel-related information to support channel estimation and channel quality classification.

## Features

- Hybrid CNN-Transformer architecture
- Multi-scale CNN feature extraction
- Transformer-based attention
- Channel Awareness Module (CAM)
- Channel estimation and channel quality classification
- Performance evaluation using MSE, BER, and classification accuracy
- Graphical interface for model demonstration

## Project Workflow

1. Generate the wireless communication dataset using Sionna.
2. Train the CNN-Transformer model using TensorFlow/Keras.
3. Evaluate the trained model using the testing script.
4. Analyze the generated performance graphs and results.
5. Demonstrate model predictions through the GUI.

## Development Environment

- Dataset generation: Python Shell
- Model training: Kaggle
- Model testing: Kaggle
- GUI development and demonstration: Python Shell

## Technologies Used

Python, TensorFlow, Keras, Sionna, NumPy, Matplotlib, Tkinter, CNN, Transformer, MIMO-OFDM

## Repository Structure

- `dataset/` – Dataset generation code and dataset documentation
- `src/` – Training and testing scripts
- `gui/` – GUI demonstration
- `models/` – Trained model files
- `graphs/` – Training and evaluation graphs
- `results/` – Performance evaluation results
- `notebooks/` – Jupyter notebooks

## Note

The dataset is simulation-generated using Sionna. Large dataset files and trained model files may not be included in this repository due to storage limitations.
