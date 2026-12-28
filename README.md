# Machine Learning from Scratch: Neural Networks and Clustering

> A multi-layer perceptron and K-Means clustering, implemented in NumPy without a machine learning library.

## Results

Final models on the test set:

| Model | Task | Result |
|---|---|---|
| **MLP** | Classification | 88.0% accuracy, 0.84 macro F1 |
| **MLP** | Regression | 0.98 mean squared error |
| **K-Means** | Classification | 74.25% accuracy, 0.57 macro F1 |

The full experiments are in the [report](CS-233%20-%20MS2%20Report.pdf).

## Overview

This is the second of two projects that predict gaming addiction from a gaming and mental health dataset with 2,000 samples and 13 features. It classifies the addiction level and predicts the addiction score. The [first project](https://github.com/nehachak1/predictive-modeling-toolkit-1) covers classic supervised methods.

## Features

- **Multi-layer perceptron** with backpropagation and mini-batch training
- **Activation functions:** ReLU, tanh, sigmoid and linear
- **K-Means** with Euclidean, Manhattan or chi-square distance, used as a classifier by majority vote
- **Hyperparameter search** scripts that produce the report's plots

## Tech Stack

Python, NumPy, Matplotlib

## How to Run

```bash
git clone https://github.com/nehachak1/predictive-modelling-toolkit-2.git
cd predictive-modelling-toolkit-2
pip install numpy matplotlib

# MLP classification
python main.py --task classification --method mlp --activation tanh --hidden_dim 8 --lr 0.1 --max_iters 200

# MLP regression
python main.py --task regression --method mlp --activation sigmoid --hidden_dim 128 --lr 0.001 --batch_size 16 --max_iters 50

# K-Means
python main.py --task classification --method kmeans --K 28 --max_iters 50
```

These are the settings chosen in the report. Add `--test` to train on all the training data and evaluate on the test set. Run the tests with `python test_ms2.py`.

## Project Structure

```text
├── main.py             command-line entry point
├── src/
│   ├── methods/        mlp and kmeans
│   ├── activations.py
│   ├── losses.py
│   └── utils.py        metrics and normalisation
├── *_report.py         hyperparameter searches and plots
├── data/               dataset
└── test_ms2.py         tests
```

## Team

- **Neha Chakraborty:** K-Means and its experiments
- **Alexis Cazal**
- **Aurélien Néctoux**

## Course Context

Built for **CS-233 Introduction to Machine Learning** at EPFL (milestone 2).
