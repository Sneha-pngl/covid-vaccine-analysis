# COVID-19 Vaccination Analysis and Prediction System (India)

An end-to-end Data Science mini project built with Python, Flask, pandas, seaborn, matplotlib, and scikit-learn using the `covid_vaccine_statewise.csv` dataset.

## Features Covered
- Data loading with pandas
- Data preprocessing
- Missing value handling
- Date conversion
- Duplicate removal
- Data wrangling and feature engineering
- Descriptive statistics
- Data visualization
- Outlier detection and capping with IQR
- Data normalization using `MinMaxScaler`
- Machine learning with 3 regression algorithms
- Hyperparameter tuning with `GridSearchCV`
- Model comparison using RMSE, MAE, and R2 Score
- Flask backend API
- Frontend with HTML, CSS, and JavaScript
- Postman-ready API testing files
- Deployment instructions for Render and Railway

## Project Structure
```text
covid vaccine peoject/
├── app.py
├── covid_vaccine_statewise.csv
├── data/
│   ├── covid_vaccine_statewise.csv
│   └── README.md
├── models/
│   └── README.md
├── notebooks/
│   └── README.md
├── postman/
│   ├── COVID_Vaccine_API.postman_collection.json
│   └── predict_request.json
├── src/
│   ├── __init__.py
│   ├── analytics.py
│   ├── config.py
│   ├── data_processing.py
│   ├── modeling.py
│   ├── pipeline.py
│   └── train_pipeline.py
├── static/
│   ├── plots/
│   ├── script.js
│   └── style.css
├── templates/
│   └── index.html
└── requirements.txt
```

## Mandatory Analytics Tasks
This project generates and serves the following mandatory analytics:

1. Dataset description
2. Number of persons state-wise vaccinated for first dose
3. Number of persons state-wise vaccinated for second dose
4. Number of males vaccinated
5. Number of females vaccinated

## Data Handling
The preprocessing pipeline performs:

- CSV loading using pandas
- column name normalization
- date conversion from `Updated On` to datetime
- invalid date removal
- duplicate removal
- numeric conversion for vaccination columns
- median-based missing value filling
- feature creation:
  - `total_vaccination`
  - `vaccination_ratio`
  - `days_since_start`

## Descriptive Statistics
The project calculates:

- mean
- median
- mode
- variance
- standard deviation
- `describe()` summary

## Visualizations Generated
The pipeline saves these graphs inside `static/plots/`:

- `first_dose_statewise.png`
- `second_dose_statewise.png`
- `gender_pie.png`
- `vaccination_trend.png`
- `correlation_heatmap.png`
- `model_comparison.png`

## Outlier Handling
Outliers are detected and capped using the IQR method on:

- `total_doses_administered`
- `first_dose_administered`
- `second_dose_administered`
- `total_individuals_vaccinated`
- `vaccination_ratio`

## Normalization
The machine learning pipeline uses `MinMaxScaler` on numeric features before model fitting.

## Machine Learning Models
Three regression models are trained to predict `total_individuals_vaccinated`:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

## Hyperparameter Tuning
The following models use `GridSearchCV`:

- Decision Tree Regressor
- Random Forest Regressor

## Model Comparison Metrics
Models are compared using:

- RMSE
- MAE
- R2 Score

The best model is saved as:

```text
models/best_model.pkl
```

## Backend API
### `GET /stats`
Returns:

- dataset overview
- preprocessing summary
- descriptive statistics
- outlier summary
- model comparison table

### `POST /predict`
Accepts JSON and returns predicted total vaccinations.

Sample request:

```json
{
  "state": "Maharashtra",
  "updated_on": "2021-08-31",
  "sessions": 9000,
  "sites": 5500,
  "first_dose_administered": 44000000,
  "second_dose_administered": 14000000,
  "total_doses_administered": 58000000,
  "covaxin_doses_administered": 9500000,
  "covishield_doses_administered": 48000000,
  "sputnik_v_doses_administered": 50000,
  "18_44_years_doses_administered": 26000000,
  "45_60_years_doses_administered": 18000000,
  "60_years_doses_administered": 14000000,
  "total_vaccination": 58000000,
  "vaccination_ratio": 0.76
}
```

## Frontend
The frontend provides:

- prediction form
- result panel
- project requirement coverage section
- dataset summary cards
- model comparison table
- graph gallery

## Postman Testing
Use the files in `postman/`:

- `postman/predict_request.json`
- `postman/COVID_Vaccine_API.postman_collection.json`

Suggested Postman tests:

1. `GET http://127.0.0.1:5000/stats`
2. `POST http://127.0.0.1:5000/predict`

## Step-by-Step Run Instructions
1. Create a virtual environment:

```bash
python -m venv .venv
```

2. Activate it:

```bash
.venv\Scripts\activate
```

3. Use Python `3.12` if possible, then install dependencies:

```bash
pip install -r requirements.txt
```

4. Generate model and plot artifacts:

```bash
python -m src.train_pipeline
```

5. Start the Flask app:

```bash
python app.py
```

6. Open the browser:

```text
http://127.0.0.1:5000/
```

## Deployment on Render
1. Push the project to GitHub.
2. Create a new Render Web Service.
3. Set the build command to:

```bash
pip install -r requirements.txt && python -m src.train_pipeline
```

4. Set the start command to:

```bash
gunicorn app:app
```

5. Deploy and test `/stats` and `/predict`.

## Deployment on Railway
1. Create a new Railway project from your GitHub repository.
2. Railway detects the Python app automatically.
3. Use this start command:

```bash
gunicorn app:app
```

4. Add the dataset file in the repo so the training pipeline can run during deploy.

## File Explanations
- `app.py`: Flask app with API endpoints and frontend route
- `src/data_processing.py`: loading, preprocessing, wrangling, outlier capping
- `src/analytics.py`: descriptive stats and graph generation
- `src/modeling.py`: scaling, training, tuning, evaluation, pickle saving
- `src/pipeline.py`: end-to-end orchestration and artifact generation
- `src/train_pipeline.py`: command-line entry point to build all outputs
- `templates/index.html`: frontend page
- `static/script.js`: frontend API integration
- `static/style.css`: frontend styling

## Output Files Produced
After running the training pipeline, the project produces:

- saved model pickle
- stats JSON
- model comparison CSV
- graph images
- Postman request file
- Postman collection file

## Notes
- The code reads the dataset from `data/covid_vaccine_statewise.csv` first, then falls back to the project root copy.
- If artifacts are missing, the Flask app rebuilds them automatically on startup.
- `runtime.txt` pins Python `3.12.7` for cloud deployment because it is a stable target for the data-science stack used here.
