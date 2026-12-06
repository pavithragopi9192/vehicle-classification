# 🚗 Vehicle Classification

A simple AI-based Vehicle Classification web application built using **Python, PyTorch and Streamlit**.

## Features
- Upload JPG, JPEG, PNG or WEBP vehicle images
- Predicts broad categories such as:
  - Car
  - Bus
  - Truck
  - Motorcycle
  - Bicycle
- Shows confidence score
- Shows the top 5 model predictions

## How it works

1. The app loads a pre-trained MobileNetV3-Small model.
2. The uploaded image is resized and normalized.
3. The neural network predicts ImageNet classes.
4. The app maps relevant ImageNet vehicle labels into simple vehicle categories.
5. The prediction and confidence are displayed.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the pre-trained model weights.

## Deploy

This project is suitable for **Streamlit Community Cloud**.

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, `README.md` and `.gitignore`.
3. Open Streamlit Community Cloud.
4. Sign in with GitHub.
5. Select your repository and `app.py`.
6. Deploy.

## Important note

This version uses transfer learning with a pre-trained ImageNet model, so you do not need to upload a large trained model file to GitHub.
