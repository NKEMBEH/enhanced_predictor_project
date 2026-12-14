# Enhanced Substance Dependency Predictor

[![Tests](https://github.com/NKEMBEH/enhanced_predictor_project/actions/workflows/tests.yml/badge.svg)](https://github.com/NKEMBEH/enhanced_predictor_project/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An advanced AI-powered Django web application for predicting substance dependency based on behavioral and demographic factors using machine learning.

![Home page](docs/screenshots/home.png)

## Screenshots

| Single prediction with LIME explanation | Batch prediction charts |
|---|---|
| ![Single prediction](docs/screenshots/single_prediction_lime.png) | ![Batch charts](docs/screenshots/batch_charts.png) |

*The batch screenshot uses randomly generated demo data, not real survey answers.*

## Features

- **Single Prediction**: Get instant predictions for individuals with multi-step forms
- **Batch Prediction**: Upload and analyze multiple records at once with Excel support
- **LIME Explainability**: See which answers pushed the prediction up or down, and their share of the total influence
- **Visualizations**: Interactive charts and analytics for batch predictions
- **Secure & Professional UI**: Modern, responsive design with gradient aesthetics

## Technology Stack

- **Backend**: Django 5.2, Python 3.12
- **ML Model**: AdaBoost Classifier with scikit-learn
- **Interpretability**: LIME (Local Interpretable Model-agnostic Explanations)
- **Frontend**: Bootstrap 5.3.3, Font Awesome Icons
- **Database**: SQLite3 (easily switched to PostgreSQL for production)
- **Data Processing**: Pandas, NumPy, Matplotlib

## Installation

### Prerequisites
- Python 3.12+
- pip
- Virtual environment (recommended)

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/NKEMBEH/enhanced_predictor_project.git
cd enhanced_predictor_project
```

2. **Create and activate virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Turn on development mode**

For local use, set `DEBUG=True` (this also gives the app a temporary secret key):
```bash
export DEBUG=True        # On Windows (PowerShell): $env:DEBUG="True"
```

5. **Run migrations**
```bash
python manage.py migrate
```

6. **Start the development server**
```bash
python manage.py runserver
```

Visit `http://localhost:8000` in your browser.

7. **Run the tests** (optional)
```bash
python manage.py test predictor
```

## Usage

### Single Prediction
1. Navigate to "Single Prediction"
2. Fill out the multi-step form with demographic and behavioral data
3. Click "Get Prediction" to receive results
4. View LIME explanation for model interpretability

### Batch Prediction
1. Navigate to "Batch Prediction"
2. Upload an Excel file (.xls or .xlsx)
3. View visualizations and prediction results
4. Download full results as Excel


## Project Structure

```
enhanced_predictor_project/
├── main_project/          # Django project settings
├── predictor/             # Main Django app
│   ├── models.py
│   ├── views.py
│   ├── forms.py
│   ├── urls.py
│   ├── templates/
│   └── ml_model/          # Saved model, scaler, label encoder, LIME answer counts
├── templates/             # Base templates
├── manage.py
├── requirements.txt
└── db.sqlite3
```

## Model Details

- **Algorithm**: Tuned AdaBoost Classifier
- **Input Features**: 35 categorical features (values 1-9)
- **Output Classes**: 10 substance dependency categories
- **Accuracy**: 85%+

## License

The code is released under the [MIT License](LICENSE). The trained model files are for educational and research purposes; the original survey data is not included.

## Author

NKEMBEH BENJAMIN MEZINDAH

---

For questions or issues, please open an issue on GitHub.
