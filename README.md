# 🏥 Sports Injury Prediction Model  
**Predicting the likelihood of athlete injury in the next season using machine learning.**

This project develops a complete machine learning pipeline to analyze athlete performance and wellness metrics, engineer features, train multiple models, tune hyperparameters, compare performance, and deploy an interactive **Streamlit web app** that allows users to generate predictions.

---

## 🚀 Streamlit Web App (Coming Soon)
A deployed web app will be available here after deployment.  
**(Placeholder — will update after deployment)**

---

## 📌 **Project Motivation**
Athlete injuries have major impacts on both player development and team performance.  
This project predicts **whether an athlete is likely to get injured next season** using physical metrics, training load, and wellness data.

This type of model is useful for:
- Injury prevention  
- Training load management  
- Early risk flagging  
- Sports performance science  

---

## 📊 **Exploratory Data Analysis**

### **Correlation Heatmap**
Shows relationships between features and the injury label.

![Correlation Heatmap](results/correlation_heatmap.png)

### **Injury Class Distribution**
Dataset is balanced across injury outcomes.

![Injury Distribution](results/injury_distribution.png)

---

## ⚙️ **Machine Learning Pipeline**

### **Models Used**
- Logistic Regression  
- Decision Tree  
- Random Forest  
- XGBoost  

Each model was tuned using **GridSearchCV** for optimized performance.

### **Feature Engineering**
- One-hot encoding for `Position`
- Selective scaling of continuous features
- Manual BMI calculation
- Training/test split (80/20)

---

## 📈 **Learning Curves**

### Logistic Regression
![LR Curve](results/learning_curve_Logistic_Regression.png)

### Random Forest
![RF Curve](results/learning_curve_Random_Forest.png)

### XGBoost
![XGB Curve](results/learning_curve_XGBoost.png)

---

## 🧪 **Model Evaluation**

### **Metrics**
- Accuracy  
- Precision  
- Recall  
- F1 Score  
- Confusion Matrices  
- ROC Curves  
- Cross-validation during tuning  

### **Model Comparison Summary**
(Values may vary depending on random seed)

| Model            | Accuracy | F1 Score |
|------------------|----------|----------|
| Logistic Regression | ~0.95 | ~0.95 |
| Decision Tree       | ~0.92 | ~0.92 |
| Random Forest       | ~0.94 | ~0.94 |
| XGBoost             | ~0.93 | ~0.93 |

---

## 🧩 **Streamlit App**
The `app.py` file loads the trained model and allows users to:

- Input athlete stats  
- Simulate different training conditions  
- Predict injury risk  
- View probability scores  

App features:
- Clean UI  
- Real-time prediction  
- Uses trained XGBoost model  
- Fully deployable  

---

## 📁 **Project Structure**

```
athlete-injury-prediction/
│
├── app.py                       # Streamlit application
├── athlete_injury_full.ipynb    # Full combined notebook
├── notebook_part1.ipynb         # EDA & preprocessing
├── notebook_part2.ipynb         # Modeling & tuning
│
├── data/
│   ├── injury_data.csv
│   ├── processed_part1.csv
│
├── models/
│   ├── lr_model.pkl
│   ├── dt_model.pkl
│   ├── rf_model.pkl
│   ├── xgb_model.pkl
│   ├── scaler.pkl
│
├── results/
│   ├── correlation_heatmap.png
│   ├── injury_distribution.png
│   ├── learning_curve_Logistic_Regression.png
│   ├── learning_curve_Random_Forest.png
│   ├── learning_curve_XGBoost.png
│
└── README.md
```

---

## ▶️ **How to Run Locally**

### Step 1 — Install dependencies
```
pip install -r requirements.txt
```

### Step 2 — Run the Streamlit app
```
streamlit run app.py
```

### Step 3 — Run the full notebook (optional)
Open `athlete_injury_full.ipynb` in Jupyter and run all cells.

---

## 🙏 Acknowledgements
Dataset provided for academic / research purposes.  
This project was developed as part of injury-risk modeling research and ML practice.
