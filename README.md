# SimGroup-FS: Multi-Way Redundancy Modeling for Interpretable Feature Selection

Official implementation of the paper published in **IEEE Access (Vol. 14, 2026)**.

📄 **Paper:** [IEEE Xplore Link](https://ieeexplore.ieee.org/document/10.1109/ACCESS.2026.3667273)  
🆔 **DOI:** 10.1109/ACCESS.2026.3667273  
💾 **Data & Code:** [Zenodo DOI](https://doi.org/10.5281/zenodo.18215330)  
📄 **License:** CC BY 4.0

## Citation
If you use this code in your research, please cite our paper:

```bibtex
@ARTICLE{10.1109/ACCESS.2026.3667273,
  author={Safarpour, Mohammad Hossein},
  journal={IEEE Access}, 
  title={SimGroup-FS: Multi-Way Redundancy Modeling for Interpretable Feature Selection in Supervised Learning}, 
  year={2026},
  volume={14},
  pages={30327-30338},
  doi={10.1109/ACCESS.2026.3667273}
}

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
