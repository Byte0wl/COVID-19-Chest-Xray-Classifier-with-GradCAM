# 🩺 COVIDxCXR Classifier with Grad-CAM

This project implements a **deep learning pipeline** for detecting **COVID-19 vs. Negative** chest X-rays. 
It covers **training, evaluation, and deployment** with an explainable web app powered by **Streamlit** and **Grad-CAM**.

---

## 🚀 Features
- **Training notebook (`main.ipynb`)**
  - Transfer learning with **ResNet50 / DenseNet121**
  - CrossEntropy loss + class weighting
  - Aspect-ratio preserving transforms (Resize→CenterCrop)
  - OneCycleLR, AdamW, mixed-precision (AMP)
  - Early stopping on validation score
- **Evaluation**
  - Accuracy, Balanced Accuracy, AUROC
  - Per-class breakdown & confusion matrix
- **Explainability**
  - Integrated **Grad-CAM** visualization (see suspicious lung regions)
- **Deployment**
  - `app.py` + `gradcam.py`: Streamlit app for interactive predictions + heatmaps
  - Upload an X-ray → get prediction probabilities + Grad-CAM overlay

---

## 📂 Project Structure
```
├── main.ipynb        # Training & evaluation notebook
├── app.py            # Streamlit web app
├── gradcam.py        # Grad-CAM implementation
├── requirements.txt  # Dependencies
└── weights/          # (created after training, stores best.pt and classes.json)
```

---

## 📊 Dataset
The notebook expects the **COVIDx CXR2** dataset (or similar) with structure:
```
dataset/
  train/   val/   test/        # subfolders with images
  train.txt val.txt test.txt   # list files: [patient_id] [filename] [class] [source]
```

Classes supported: **`COVID-19`** and **`Negative`**.

Dataset Link : https://www.kaggle.com/datasets/andyczhao/covidx-cxr2/data

---

## 🛠️ Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model (Kaggle or Jupyter)
- Open **`main.ipynb`**
- Edit the **Config** cell (`BASE` path) to point to your dataset root
- Run all cells  
The best checkpoint will be saved to:
```
weights/best.pt
weights/classes.json
```

### 3. Run the Streamlit app (local)
```bash
streamlit run app.py
```

- Default weight path: `weights/best.pt`
- Upload a chest X-ray → see predicted probabilities & Grad-CAM heatmap

---

## 📈 Example Outputs
- **Training logs**: per-epoch loss, validation accuracy, AUROC
- **Confusion matrix**: COVID vs Negative
- **Grad-CAM overlay**: model attention on lung regions

---

## 🔮 Future Work
- Add support for **multi-label** tasks (Pneumonia, TB, etc.)
- Hyperparameter search for higher accuracy
- Deploy on Hugging Face Spaces / Docker for online access

---

## 📌 Step-by-step Usage Summary

### ✅ Training on Kaggle
1. Upload repo and dataset to Kaggle Notebook
2. Open `main.ipynb`
3. Set `BASE = "/kaggle/input/covidx-cxr2"`
4. Run all cells → model saved to `/kaggle/working/weights/best.pt`

### ✅ Running Streamlit locally
```bash
git clone project_repo
cd project_repo
pip install -r requirements.txt
streamlit run app.py
```
Upload an image → see predictions + Grad-CAM heatmap.
