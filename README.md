# Brain Tumor MRI Image Classification

Deep learning project that classifies brain MRI scans into four classes: glioma, meningioma, pituitary tumor and no tumor. A custom CNN built in PyTorch reaches 87.8% test accuracy, and a Streamlit app lets users upload an MRI image and get a prediction.

> **Educational project. Not a medical device and not for clinical use.**

## Results

Evaluated on a held-out test set of 246 images.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| glioma | 0.93 | 0.86 | 0.90 | 80 |
| meningioma | 0.80 | 0.83 | 0.81 | 63 |
| no_tumor | 0.81 | 0.86 | 0.83 | 49 |
| pituitary | 0.96 | 0.98 | 0.97 | 54 |

**Overall accuracy: 87.8% (216/246), macro F1: 0.88**

![Confusion matrix](images/confusion_matrix.png)

![Training curves](images/graph.png)

## Key observations

- Pituitary is the easiest class (F1 0.97).
- Meningioma is the hardest class (recall 0.83); 9 of 63 meningioma images were predicted as "no tumor".
- 10 of 197 tumor images were predicted as "no tumor". In a medical screening setting, this false-negative error is the most costly one.
- Glioma is sometimes confused with meningioma (9 of 80 glioma images).
- Final training accuracy is 94.4% and validation accuracy is 92.2%, a small gap, so overfitting is limited. Validation loss stops improving after about epoch 4.

## Dataset

- Brain MRI images in four classes: glioma, meningioma, pituitary and no tumor
- Organised as `train/`, `valid/` and `test/` folders, with one sub-folder per class
- The dataset is not included in this repository

## Model

A custom CNN built with PyTorch:

- 3 convolutional blocks (16, 32 and 64 filters, 3x3 kernels), each with ReLU and max pooling
- Fully connected layer with 256 units, dropout of 0.5, and a 4-class output layer

## Training setup

- Input: 224x224 RGB images, normalised
- Augmentation (training only): random rotation (15 degrees), random affine, brightness and contrast jitter
- Loss: cross-entropy (no class weights)
- Optimizer: Adam, learning rate 0.001, batch size 32
- 10 epochs, random seed 42

## Limitations

- Small dataset and a single custom CNN trained once
- The test set has only 246 images, so results can change by a few points between runs
- Not validated on any clinical data

## Possible improvements

- Fine-tune a pretrained model (for example ResNet18 or MobileNetV2) and compare it with the custom CNN
- Try class-weighted loss to improve meningioma recall
- Add Grad-CAM to visualise which image regions the model uses
- Use early stopping and a learning rate scheduler

## Tech stack

Python, PyTorch, torchvision, scikit-learn, Matplotlib, Pillow, Streamlit

## How to run

1. Install the requirements: `pip install -r requirements.txt`
2. Arrange the dataset as `train/`, `valid/` and `test/` folders with class sub-folders, and set `DATA_DIR` in the data-loading cell of the notebook
3. Run the notebook from top to bottom. It saves `brain_tumor_model.pth`, `class_names.json`, `confusion_matrix.png` and `training_curves.png`

## Output

### 1. Streamlit Application
![Streamlit App](images/output1.png)

### 2. Prediction Output
![Prediction](images/prediction1.png)


## Author

**Sonal Chauhan**
- GitHub: [@SonalJC](https://github.com/SonalJC)
- LinkedIn: [sonal-chauhan-457946297](https://www.linkedin.com/in/sonal-chauhan-457946297)
