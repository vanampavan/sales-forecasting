# Retail Sales Forecasting with LSTM and PyTorch

I recently built a **time-series forecasting project** to predict daily retail sales using a **Long Short-Term Memory (LSTM) neural network** in PyTorch.

This project was an opportunity to move beyond classical machine learning models and explore **Deep Learning for sequential data**. 🤖📈

### 🔍 What the project does

• Generates a synthetic **4-year daily retail sales dataset** with trend, weekly seasonality, festive-season spikes, and noise
• Uses the previous **30 days of sales** to predict the next day's sales
• Incorporates **day-of-week and day-of-year** calendar features
• Trains an LSTM model using **PyTorch**
• Compares the LSTM against:

* Naive Persistence
* Holt-Winters Exponential Smoothing
  • Performs **14-day future forecasting** using recursive prediction

### Model Performance

> **Evaluation scope:** The dataset is synthetically generated. The metrics below describe this experiment only; they are not evidence of performance on real retail data.

| Model        |      RMSE |       MAE |      MAPE |
| ------------ | --------: | --------: | --------: |
| 🏆 **LSTM**  | **45.12** | **35.28** | **3.42%** |
| Naive        |     54.15 |     44.09 |     4.26% |
| Holt-Winters |    164.90 |    131.31 |    13.65% |

The LSTM achieved approximately **17% lower RMSE than the naive baseline** and significantly outperformed Holt-Winters on the test period.

### 💡 Key Learnings

✅ Calendar features can significantly improve time-series forecasting
✅ A simple baseline should always be treated as a serious benchmark
✅ Early stopping helps prevent unnecessary training and improves model selection
✅ Scaling must be performed using training data only to avoid data leakage
✅ Recursive forecasting can compound errors over longer horizons

### 🛠️ Tech Stack

**Python | PyTorch | LSTM | Pandas | NumPy | Scikit-learn | Matplotlib | Statsmodels**

The project structure includes dedicated modules for preprocessing, model training, evaluation, and future forecasting.

🔮 **Next steps:** I’d like to experiment with GRUs, Transformers, direct multi-step forecasting, and eventually test the pipeline on a real-world retail dataset.

This project helped me understand not only **how LSTMs work**, but also the importance of proper time-series evaluation and strong baseline comparisons.

#MachineLearning #DeepLearning #LSTM #PyTorch #Python #TimeSeries #Forecasting #DataScience #AI #ArtificialIntelligence #MachineLearningProjects #StudentDeveloper
