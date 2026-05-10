# 🔐 Network Intrusion Detection System using Machine Learning

A Python + Machine Learning project that monitors network traffic and automatically detects whether a connection is **normal or an attack** — classifying it as DoS, Probe, R2L, or U2R.

---

## 📌 Problem Statement

Every second, thousands of connections pass through a company's network. Manually monitoring all of them is impossible. This system uses Machine Learning to **automatically classify every connection** and raise an alert when an attack is detected — helping security teams respond instantly.

---

## 🎯 What Attacks Does it Detect?

| Attack Type | Description |
|---|---|
| **Normal** | Regular safe network traffic |
| **DoS** | Denial of Service — floods server to crash it |
| **Probe** | Port scanning — attacker mapping your network |
| **R2L** | Remote to Local — outsider trying to get inside |
| **U2R** | User to Root — normal user trying to gain admin access |

---

## 🧩 Project Pipeline

```
Raw Data → Preprocessing → EDA → Model Training → Evaluation → Visualizations
```

### Steps:
1. **Data Generation** — Realistic NSL-KDD style network traffic dataset
2. **Preprocessing** — Label encoding, feature scaling, train/test split
3. **Model Training** — Logistic Regression, Decision Tree, Random Forest
4. **Evaluation** — Accuracy, F1 Score, Confusion Matrix, Classification Report
5. **Visualization** — Attack distribution, confusion matrix, feature importance, model comparison

---

## 📊 Model Results

| Model | Accuracy |
|---|---|
| Logistic Regression | ~99.96% |
| Decision Tree | ~100.00% |
| **Random Forest** | **~100.00%** |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| **Python** | Core programming language |
| **Pandas** | Data loading and manipulation |
| **NumPy** | Numerical operations |
| **Scikit-learn** | ML models, preprocessing, evaluation |
| **Matplotlib** | Data visualization |
| **Seaborn** | Statistical visualizations |

---

## 📁 Project Structure

```
network-intrusion-detection/
│
├── data/
│   ├── train.csv                  → Training dataset
│   └── test.csv                   → Testing dataset
│
├── src/
│   ├── preprocess.py              → Data loading & preprocessing
│   ├── train_model.py             → Model training (3 models)
│   ├── evaluate.py                → Model evaluation & metrics
│   └── visualize.py               → All chart generation
│
├── outputs/
│   ├── attack_distribution.png    → Attack type bar chart
│   ├── confusion_matrix.png       → Confusion matrix heatmap
│   ├── feature_importance.png     → Top 10 important features
│   ├── model_comparison.png       → Accuracy comparison chart
│   ├── best_model.pkl             → Saved trained model
│   └── encoders.pkl               → Saved encoders & scaler
│
├── generate_dataset.py            → Generates train.csv & test.csv
├── main.py                        → Runs full pipeline in one command
├── requirements.txt               → Python dependencies
└── README.md                      → Project documentation
```

---

## 🚀 How to Run

### Step 1: Clone the repository
```bash
git clone https://github.com/yourusername/network-intrusion-detection.git
cd network-intrusion-detection
```

### Step 2: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Generate the dataset
```bash
python generate_dataset.py
```

### Step 4: Run the full pipeline
```bash
python main.py
```

All outputs (charts + trained model) will be saved in the `outputs/` folder.

---

## 📈 Output Visualizations

- **attack_distribution.png** — How many records of each attack type
- **confusion_matrix.png** — How accurately each attack type was classified
- **feature_importance.png** — Which network features mattered most
- **model_comparison.png** — Accuracy of all 3 models side by side

---

## 💬 Key Concepts Used

- **Label Encoding** — Convert text categories to numbers
- **Standard Scaling** — Normalize features to same range
- **Random Forest** — Ensemble of decision trees for high accuracy
- **Confusion Matrix** — Visual breakdown of correct vs wrong predictions
- **F1 Score** — Better metric than accuracy for imbalanced data
- **Feature Importance** — Which input features drive the model's decisions

---

## 🌍 Real World Relevance

| Project Component | Real World Tool |
|---|---|
| Network traffic classification | AWS GuardDuty |
| Anomaly detection | Splunk SIEM |
| Intrusion detection | Cisco Firepower IDS |
| Threat classification | IBM QRadar |

> *"This project is a simplified version of what tools like Splunk and AWS GuardDuty do in real enterprise security environments."*

---

## 👨‍💻 Author

Built as a portfolio project demonstrating Python + Machine Learning skills for a **System Engineer** role.
