# 🏦 Loan Approval Prediction System

An AI-powered web application that predicts loan approval eligibility in real-time. Built with **Streamlit** for a premium glassmorphic UI and **Scikit-Learn** for machine learning, this tool provides instant approval probabilities based on user financial profiles.

## ✨ Features

- **Premium UI:** A sleek, modern dark-mode aesthetic with glassmorphism effects and custom animations.
- **Real-Time Predictions:** Instant feedback on loan approval/rejection with confidence percentages.
- **Data Visualization:** Interactive Plotly charts including Feature Importance, Correlation Heatmaps, and Credit History analysis.
- **Technical Metrics:** A built-in "Model Performance" expander that visualizes the Confusion Matrix and Accuracy score for technical audiences.

## 📂 Project Structure

- `app.py`: The main Streamlit web application with custom CSS and interactive UI.
- `entry.py`: The machine learning training script. Preprocesses data and trains the Random Forest model.
- `LoanApprovalPrediction.csv`: The dataset containing historical loan application records.
- `loan_model.pkl`: The serialized Random Forest classifier (generated after running `entry.py`).
- `encoders.pkl`: Serialized LabelEncoders to handle categorical data translation.

## 🚀 Setup & Installation

### 1. Install Dependencies
Make sure you have Python installed. Then, install the required packages using pip:
```bash
pip install streamlit pandas numpy scikit-learn plotly matplotlib seaborn joblib
```

### 2. Train the Model
Before running the web app, you must train the machine learning model so it can generate the `.pkl` files.
Run the training script:
```bash
python entry.py
```
*Note: This will read the CSV, train a Random Forest model with 79%+ accuracy, and save `loan_model.pkl` and `encoders.pkl` to your directory.*

### 3. Run the Web App
Once the model is trained, start the Streamlit server:
```bash
streamlit run app.py
```

## 📊 Understanding the Technical Metrics

Inside the app, at the very bottom, there is an expander for **Model Performance & Technical Details**.
- **Model Accuracy:** Shows the global historical accuracy of the Random Forest model on unseen test data.
- **Confusion Matrix:** Displays exactly how many True Positives (correct approvals), True Negatives (correct rejections), False Positives, and False Negatives the model generated.

---
*Built with Scikit-learn & Streamlit*
