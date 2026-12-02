# Hyperparameter Optimization for CNN on CIFAR-10

This project explores hyperparameter optimization for a convolutional neural network (CNN) on the CIFAR-10 dataset using PyTorch and Optuna. The hyperparameter search runs on a reduced version of the dataset (1K train, 300 validation) to test optimization efficiency; a separate baseline CNN is trained on the full training set.

## 🚀 Results
- Baseline CNN (`Cfar10 CNN.ipynb`, 45,000 train / 5,000 validation images, Adam, 10 epochs): peak validation accuracy 77.8% at epoch 7
- Optuna search (`cfar10 optuna tune hyperparameter.ipynb`, 1K train / 300 validation subset, 10 epochs per trial): 30 trials, 18 pruned early; best trial 58.3% validation accuracy on the subset
- Pruning cut the search to 148 s, against an estimated ~256 s if all 30 trials had run to completion (about 42% less)

## 🔧 Technologies
- PyTorch
- Optuna
- torchvision

## 📁 Structure
- `Cfar10 CNN.ipynb`: baseline CNN trained on the full CIFAR-10 training set
- `cfar10 optuna tune hyperparameter.ipynb`: Optuna search over filters, dropout, linear width, optimizer and learning rate, then retraining of the best configuration

## 📊 Features
- Dropout rate tuning
- Optimizer selection (Adam, SGD, RMSprop)
- Learning rate range search
- Pruned trials for faster convergence

## 🧠 Future Work
- Expand to full dataset training
- Try other NAS libraries like Ray Tune or Hyperopt
