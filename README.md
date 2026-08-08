# Retail Sales Forecasting with LSTM

A time series forecasting project that predicts daily retail sales using an
LSTM (Long Short-Term Memory) neural network built in PyTorch, benchmarked
against classical statistical baselines (naive persistence and Holt-Winters
exponential smoothing).

I built this to learn how LSTMs work for forecasting — moving beyond the
classical ML (Naive Bayes, Random Forest, SVM, KMeans) I'd used in past
projects into deep learning for sequential data.

## Why LSTM for forecasting?

A regular feedforward network sees each row of data in isolation — it has no
sense of "what happened before this point." An LSTM is a type of recurrent
neural network built specifically to carry information forward through a
sequence, deciding at each step what to remember and what to forget via its
internal gates. That makes it a natural fit for time series, where today's
sales depend on recent trends, not just today's date.

## What this project does

1. **Generates a synthetic daily retail sales dataset** (4 years) with a
   realistic mix of long-term trend, weekly seasonality (weekends busier),
   yearly seasonality (festive season spikes), and random noise.
2. **Trains an LSTM** to predict the next day's sales from the past 30 days,
   using engineered calendar features (day-of-week and day-of-year, cyclically
   encoded) alongside the raw sales values.
3. **Benchmarks it** against a naive "tomorrow = today" baseline and a
   Holt-Winters exponential smoothing model — because a deep learning model
   is only worth its complexity if it actually beats the simple stuff.
4. **Forecasts future sales** beyond the dataset using recursive multi-step
   prediction.

## Project structure

```
sales-forecasting-lstm/
├── data/
│   ├── generate_data.py     # creates the synthetic dataset
│   └── retail_sales.csv     # generated data (date, sales)
├── src/
│   ├── preprocessing.py     # scaling, calendar features, windowing
│   ├── model.py              # SalesLSTM (PyTorch nn.Module)
│   ├── train.py              # training loop, early stopping, checkpointing
│   ├── evaluate.py           # metrics + baseline comparison + plots
│   └── forecast.py           # recursive future forecasting
├── models/                   # saved model weights, scaler, training history
├── outputs/                  # generated plots and forecast CSVs
├── requirements.txt
└── LICENSE
```

## Setup

```bash
git clone <your-repo-url>
cd sales-forecasting-lstm
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run these in order from the project root:

```bash
python data/generate_data.py      # creates data/retail_sales.csv
python src/train.py               # trains the LSTM, saves to models/
python src/evaluate.py            # prints metrics, saves plots to outputs/
python src/forecast.py --days 14  # forecasts the next 14 days
```

## Results

On the held-out test period (the last ~15% of the data, chronologically —
never shuffled, since that would leak future information into training):

| Model              | RMSE   | MAE    | MAPE  |
|---------------------|-------:|-------:|------:|
| **LSTM**            | **45.12** | **35.28** | **3.42%** |
| Naive (t-1)          | 54.15  | 44.09  | 4.26% |
| Holt-Winters         | 164.90 | 131.31 | 13.65% |

The LSTM beats the naive baseline by ~17% (RMSE) and comfortably outperforms
Holt-Winters, which struggles here because the seasonal pattern isn't purely
additive/multiplicative in the way the model assumes.

![Forecast vs actual](outputs/forecast_plot.png)

![Training curve](outputs/loss_curve.png)

![14-day future forecast](outputs/future_forecast_plot.png)

## What I learned

- **A naive baseline is a real opponent, not a formality.** My first version
  of the LSTM (raw sales values only, no calendar features) actually lost to
  the naive "tomorrow = today" baseline. Adding day-of-week and day-of-year
  as explicit input features — instead of expecting the network to infer
  calendar structure purely from a 30-day window — is what closed the gap.
- **Early stopping matters.** Validation loss bounces around a lot epoch to
  epoch; saving the checkpoint with the best validation loss (rather than
  whatever the last epoch happens to be) gave a noticeably better final model.
- **Scale on train data only.** Fitting the `MinMaxScaler` on the full
  dataset before splitting would leak test-set information into training —
  a classic and easy-to-miss time series bug.
- **Recursive forecasting compounds errors.** Each future prediction in
  `forecast.py` is generated using previous *predictions*, not real data, so
  accuracy degrades the further out you forecast. Worth knowing before
  trusting a 90-day-ahead forecast from a model like this.

## Possible extensions

- Add exogenous features (promotions, weather, holidays as explicit flags).
- Try a GRU or a small Transformer and compare against the LSTM.
- Multi-step direct forecasting (predict all N future days in one shot)
  instead of recursive single-step forecasting.
- Swap in a real retail dataset (e.g. Kaggle's Store Sales or Walmart
  Recruiting datasets) once the pipeline is validated on synthetic data.

## License

MIT — see [LICENSE](LICENSE).
