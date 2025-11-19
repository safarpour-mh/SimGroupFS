# SimGroup-FS: A Graph-Based Framework for Multi-Way Redundancy Elimination in Supervised Feature Selection

This repository contains the official MATLAB implementation of the **SimGroup-FS** algorithm, introduced in our paper:

> **SimGroup-FS: A Graph-Based Framework for Multi-Way Redundancy Elimination in Supervised Feature Selection**  
> Author: [Mohammad Hossein Safarpour]  
> Journal: [To be added when published]  
> DOI: [To be added when published]

## 📋 Overview

SimGroup-FS is a novel graph-based framework designed to eliminate multi-way redundancy in supervised feature selection tasks. This approach improves model interpretability and prediction performance by identifying and removing redundant feature groups. This repository includes:

- Complete MATLAB implementation of the SimGroup-FS algorithm
- Evaluation scripts for comparing with other state-of-the-art methods
- Example usage and sample datasets
- Reproducible experiments from the paper

## 📁 Structure

The repository is organized as follows:

- `Dataset/` – Contains 6 benchmark UCI datasets used in the experiments
- `FeatureSelection/` – Core MATLAB code implementing the SimGroup-FS algorithm
- `Evaluation/` – Scripts for comparing SimGroup-FS against other feature selection methods
- `Example/` – Example code demonstrating how to run SimGroup-FS on sample data

## 🧪 Requirements

- **MATLAB R2020a or later**
- Statistics and Machine Learning Toolbox
- Bioinformatics Toolbox (optional, if required by specific algorithms)
- Graph and Network Toolbox (if applicable)

## 🚀 Usage

1. Download or clone this repository
2. Add all subdirectories to your MATLAB path:
   ```matlab
   addpath(genpath('SimGroupFS'));