# BrainTumorApp: Brain Tumor MRI Classifier

Classifies brain MRI scans into four classes (glioma, meningioma, pituitary tumor and no tumor) with MobileNetV2, transfer learning and fine-tuning, and explains each prediction with a Grad-CAM heatmap.

> Academic project for the Artificial Intelligence and Expert Systems course, Universidad Nacional de Misiones (2026). It is not a medical device and is not intended for clinical use.

## Results

Evaluated on a held-out test set of 702 images that the model never saw during training.

| Model | Test accuracy | Macro F1 |
| --- | --- | --- |
| V1: transfer learning, frozen base | 91% | 0.90 |
| V2: fine-tuning, learning rate 1e-5 | 96% | 0.96 |

Per-class results for V2:

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Glioma | 0.99 | 0.88 | 0.93 |
| Meningioma | 0.90 | 0.97 | 0.93 |
| No tumor | 1.00 | 1.00 | 1.00 |
| Pituitary | 0.95 | 0.99 | 0.97 |

**Main finding:** the dominant error is gliomas classified as meningiomas (16 of 148 test gliomas). On contrast-enhanced T1 images alone the two look alike, so the proposed next step is adding T2 and FLAIR sequences as extra input channels rather than a deeper network.

## Data

- Masoud Nickparvar's consolidated dataset: 7,023 MRI images from Figshare, SARTAJ and Br35H.
- Mislabeled images inherited from SARTAJ were cleaned up.
- Split 80/10/10: 5,619 training, 702 validation and 702 test images.
- Augmentation: rotation, zoom and horizontal shift.

## Model

- Base: MobileNetV2 pretrained on ImageNet, without the top layer.
- Head: GlobalAveragePooling2D, Dense(128, ReLU), Dropout(0.3), Dense(4, softmax).
- Phase 1: base frozen, head trained for 20 epochs.
- Phase 2: last convolutional blocks unfrozen and retrained for 10 epochs at a learning rate of 1e-5.

## How to run

Streamlit app (upload an image and see the prediction, class probabilities and Grad-CAM):

```bash
pip install -r requirements.txt
streamlit run app.py
```

REST API with FastAPI (`POST /predict`; serves `index.html` at `/`):

```bash
pip install -r requirements.txt fastapi uvicorn python-multipart
python main.py
```

Sample images for each class are in `test_img/`.

## Tech

Python, TensorFlow/Keras, OpenCV, NumPy, Streamlit, FastAPI.

## Author

Mauricio Ezequiel Pulikoski, Systems Analyst, Universidad Nacional de Misiones. [LinkedIn](https://www.linkedin.com/in/ezequielpulikoski)
