# Customer Churn Prediction

Which customers might cancel their service? A logistic regression model estimates a probability for each customer. The Flask API returns that number together with a Yes or No decision. The decision changes to Yes at 0.5.

**Follow one prediction** from [the sample request](test_data/sample_input.json) to [the API route](app/main.py) and [feature preparation](app/utils.py). The saved transformer encodes the customer fields before the model scores them.

## Run the Streamlit dashboard

From the repository root with Python 3.12, run

```powershell
python -m pip install -r requirements.txt
python -m streamlit run dashboard.py --server.port 8503
```

Open [Churn dashboard](http://localhost:8503). Change a contract to preview its effect on one customer. Risk breakdown compares groups, and Customer list exports the original scores. Use the data source panel to upload up to 5,000 rows matching the example CSV.

The dashboard trains from the bundled data once per server process and caches the fitted model in memory. It runs independently of Flask. For Streamlit hosting, select `dashboard.py` on `main` as the entry point. Only use sample data on a shared demo. These scores illustrate the model and do not measure performance on unseen data.

## Start the API

For a fresh checkout, open PowerShell in this repository with Python 3.12 installed. Run the first three commands once. On later visits, activate the environment again and start the server.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python -m app.main
```

Open [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health). Press Ctrl+C in the server terminal to stop it.

## Score one customer

Leave the API running. In a second PowerShell terminal in this folder, send the sample.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -InFile test_data/sample_input.json
```

Look for `churn_probability` and `churn_prediction`. The health endpoint only confirms that the service is running.

## Score a file

With the server still running, use `.\.venv\Scripts\python.exe batch.py` in the second terminal. The script sends the 100 records in `test_data/all_customers.csv` to the same endpoint. It overwrites `scored_customers.csv` and logs failures in `logs/batch_log.txt`.

Training uses `gold_churn_data.csv` and replaces both model files under `app/`. Retrain after changing the training data or the scikit-learn version. See the [maintenance plan](maintenance_plan.md).

---

Based on [Saras-AI-Institute/Saras_predict_with_Machinelearning](https://github.com/Saras-AI-Institute/Saras_predict_with_Machinelearning).
