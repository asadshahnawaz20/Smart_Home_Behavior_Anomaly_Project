# 🏠 Smart Home Behavior Anomaly Detection

### **Deep Learning Model using LSTM on CASAS Smart Home Sensor Data**

This project implements an **LSTM-based anomaly detection system** for smart homes using multi-sensor IoT event data.
The model learns patterns of **normal daily activities** and predicts whether a behavior sequence is:

* **0 → Normal behavior**
* **1 → Anomalous behavior**

This project demonstrates skills in **AI, ML, time-series analysis, LSTM modeling, data engineering, and IoT systems**.

---



## 🚀 Features

* ✔ **Complete preprocessing pipeline** (timestamp parsing, label encoding, feature extraction)
* ✔ **Sequence generation for LSTM** (50-step window)
* ✔ **Deep Learning model training** on ~1M data rows
* ✔ **Model evaluation** with accuracy, precision, recall, F1-score
* ✔ **Demo prediction script** included
* ✔ **Exported `.keras` model** ready for deployment
* ✔ **Fully reproducible pipeline**


---

## 📊 Model Performance

![Classification Report](screenshots/classification.png)

---

## ▶️ How to Run the Demo

### **1️⃣ Install required libraries**

```
pip install tensorflow pandas numpy
```

### **2️⃣ Run the demo script**

```
python demo/demo.py
```

### **3️⃣ Example output**

![Demo Output](screenshots/demo_output.png)

---

## 📥 Dataset Used

This repo includes a **very small sample (26 files, ~5 KB each)** extracted from the full CASAS dataset.

The small subset is:

* Used only for **demo/testing**
* Enough to show **preprocessing + prediction**
* Safe to upload to GitHub
* Makes the project **lightweight and portable**

---

## 🛠 How It Works (Pipeline)

1. Load multiple sensor CSV files
2. Standardize format
3. Convert timestamps → hour/minute/day/weekday
4. Encode sensor names → sensor_id
5. Create sequences of **50 time steps**
6. Train LSTM binary classifier
7. Evaluate & save model
8. Predict anomalies using `demo.py`

---

## 🛠 Tech Stack

* **Python**
* **TensorFlow/Keras**
* **NumPy, Pandas**
* **LSTM (Long Short-Term Memory)**
* **VS Code**
* **GitHub version control**

---

## 🚧 Future Improvements

* Build a **Flask web app** to upload sensor files and get anomaly predictions
* Use **GRU or Transformer models**
* Add anomaly visualization dashboard
* Train on full CASAS dataset for >90% accuracy
* Deploy on cloud (Render / HuggingFace Spaces / AWS)

---

## 👤 Author

**Asad Channa**


