# Fake Job Posting Prediction

![Working Project Screenshot](https://raw.githubusercontent.com/38832/Fake-Job-Posting-Prediction/main/assets/Working_screenshot.png)

## Project Overview
This project uses an **LSTM-based deep learning model** to detect fraudulent job postings with an accuracy of **98%**. The solution involves extensive data preprocessing (text cleaning, tokenization, and padding), addressing class imbalance using SMOTE, and training an LSTM network to classify postings as either fraudulent or legitimate. The final model is deployed as a Flask web application and is also converted to TensorFlow Lite for edge deployment.

---

## Table of Contents
1. [Introduction](#introduction)
2. [Data Preprocessing](#data-preprocessing)
3. [Model Training](#model-training)
4. [Evaluation](#evaluation)
5. [Deployment](#deployment)
6. [Technologies Used](#technologies-used)
7. [Folder Structure](#folder-structure)
8. [Installation Steps](#installation-steps)
9. [Conclusion](#conclusion)
10. [Contributor](#contributor)
11. [License](#license)

---

## Introduction
In an era of increasing online job frauds, this project provides a deep learning-based solution to detect fraudulent job postings. By leveraging deep learning techniques and advanced data preprocessing methods, the system aims to help job seekers avoid scams and employers maintain credibility.

---

## Data Preprocessing
- **Text Cleaning:** Removing URLs, non-alphabetic characters, and converting text to lowercase.
- **Tokenization:** Converting job posting text into sequences of word indices.
- **Padding:** Standardizing sequence lengths to ensure uniform input.
- **SMOTE:** Addressing class imbalance by generating synthetic samples for the minority class.

---

## Exploratory Data Analysis (EDA)
Before training the model, an in-depth exploratory data analysis was conducted to understand the dataset and identify patterns, trends, and potential issues. Key steps included:
- **Data Overview:** Analyzing the structure of the dataset, including the number of features, rows, and data types.
- **Class Distribution:** Visualizing the distribution of fraudulent vs. legitimate job postings to identify class imbalance.
- **Text Analysis:** Examining the most frequent words, bigrams, and trigrams in fraudulent and legitimate postings.
- **Missing Values:** Identifying and handling missing or incomplete data.
- **Feature Correlation:** Exploring relationships between numerical features (if any) and the target variable.

Visualizations such as bar plots and more were used to gain insights into the data. This step was crucial for informing the preprocessing and modeling strategies.

---

## Model Training
An LSTM-based model is built with the following architecture:
- **Embedding Layer:** Converts text into dense vector representations.
- **LSTM Layer:** Captures sequential dependencies in the data.
- **Dense & Dropout Layers:** Enhance feature extraction and reduce overfitting.
- **Sigmoid Activation:** Produces probabilities for binary classification.

The model is compiled with binary crossentropy loss and the Adam optimizer, and trained for several epochs to achieve optimal performance.

---

## Evaluation
The trained model achieves an accuracy of **98%**. Evaluation is performed using precision, recall, F1-score, and a detailed classification report, confirming the model's robustness in detecting fraudulent postings.

---

## Deployment
The trained model is deployed as a Flask web application, enabling real-time predictions. Additionally, the model is saved in both H5 and TFLite formats, ensuring flexibility for deployment in various environments.

---

## Technologies Used


<div align="center">
  <table>
    <tr>
      <td align="center"><img src="https://raw.githubusercontent.com/38832/Fake-Job-Posting-Prediction/main/assets/tensorflow.png" width="250"></td>
      <td align="center"><img src="https://raw.githubusercontent.com/38832/Fake-Job-Posting-Prediction/main/assets/keras.png" width="250"></td>
      <td align="center"><img src="https://raw.githubusercontent.com/38832/Fake-Job-Posting-Prediction/main/assets/scikit-learn.png" width="250"></td>
    </tr>
    <tr>
      <td align="center" colspan="3">
        <table align="center">
          <tr>
            <td align="center"><img src="https://raw.githubusercontent.com/38832/Fake-Job-Posting-Prediction/main/assets/seaborn.png" width="250"></td>
            <td align="center"><img src="https://raw.githubusercontent.com/38832/Fake-Job-Posting-Prediction/main/assets/matplotlib.png" width="250"></td>
          </tr>
        </table>
      </td>
    </tr>
  </table>
</div>

---

## Folder Structure
```

├── app.py                      # Flask application for deployment
├── converting_model.py         # Converts LSTM model to TFLite format
├── EDA_FAKE_JOB.ipynb          # Jupyter Notebook for Exploratory Data Analysis
├── Model_Training.ipynb        # Jupyter Notebook for Model Training
├── fake_job_lstm_model.h5      # Trained LSTM model (H5 format)
├── fake_job_lstm_model.tflite  # Converted TFLite model
├── fake_job_postings.csv       # Dataset of job postings
├── requirements.txt            # Project dependencies
├── tokenizer.pkl               # Saved tokenizer for text processing
├── README.md                   # Project documentation
├── assets/                     # Images and screenshots
│   ├── keras.png
│   ├── matplotlib.png
│   ├── scikit-learn.png
│   ├── seaborn.png
│   ├── tensorflow.png
│   └── Working_screenshot.png  # Screenshot of the working project
├── static/                     # Custom styles for the web application
│   └── style.css
└── templates/                  # HTML template for the Flask application
    └── index.html
```

---

## Installation & Running (Windows / Linux)

Follow these steps to run the app locally. There are short scripts included for convenience: `run_windows.bat`, `run_windows.ps1`, and `start.sh`.

### 1. Clone the Repository
```bash
git clone https://github.com/38832/Fake-Job-Posting-Prediction.git
cd Fake-Job-Posting-Prediction
```

### 2. Create & Activate a Virtual Environment
Windows (PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
Windows (cmd.exe):
```cmd
python -m venv venv
venv\Scripts\activate
```
macOS / Linux:
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```
> Tip: If you run into big TF memory or install issues and you don't need GPU support, try `pip install tensorflow-cpu`.

### 4. Verify required files
Make sure the following files are present in the project root:
- `tokenizer.pkl`
- `fake_job_lstm_model.tflite` (or `fake_job_lstm_model.h5` if you plan to convert)

If `fake_job_lstm_model.tflite` is missing, create it with:
```bash
python converting_model.py
```

### 5. Run the App (dev)
Development run (default):
```bash
python app.py
```
Open: `http://127.0.0.1:5000/`

### 6. Run using convenience scripts
Windows (batch):
```cmd
run_windows.bat
```
Windows (PowerShell):
```powershell
./run_windows.ps1
```
Linux / macOS:
```bash
./start.sh
```

### 7. Production / Windows-friendly server
- On Windows consider `waitress`:
```bash
pip install waitress
set USE_WAITRESS=True
python app.py
# or: waitress-serve --port=5000 app:app
```
- On Linux use `gunicorn` (already in `requirements.txt`):
```bash
gunicorn --bind 0.0.0.0:5000 app:app
```

### 8. Health check & quick test
- Health: `GET http://127.0.0.1:5000/health` — returns JSON (tokenizer/model loaded)
- Simple POST test (curl):
```bash
curl -X POST -F "combined_text=Sample job description here" http://127.0.0.1:5000/predict
```
- PowerShell test:
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5000/predict -Method POST -Body @{ combined_text = "Sample job description" }
```

---

(Existing instructions retained elsewhere in the README.)

---

## Troubleshooting tips ⚠️
- If `/health` shows `tokenizer_loaded: false` or `model_loaded: false` → check filenames/paths and server logs.  
- If `.tflite` missing → create it from `.h5`: `python converting_model.py`.
- If `python app.py` logs an error like `Select TensorFlow op(s) ... FlexTensorListReserve failed to prepare` then your TFLite model requires the TensorFlow Flex delegate ("select TF ops"). In that case you have these options:
  - Use the Keras `.h5` model (heavier) instead of TFLite (the app now falls back automatically to `.h5` when the TFLite interpreter cannot run the model). Check `/health` for `"using_keras": true`.
  - Re-convert the model to a pure TFLite model without `SELECT_TF_OPS` (may require changing the model architecture or conversion settings). If you want help attempting a re-conversion, tell me and I'll try converting without `SELECT_TF_OPS` and report the result.
  - Use the Flex delegate in environments that support it (advanced; not portable across all hosts).
- If TensorFlow causes memory/install issues → consider `pip install tensorflow-cpu`.

---

## Recommended updates & notes ✅
- Added environment-driven configuration (see `.env.example`): `TOKENIZER_PATH`, `TFLITE_MODEL_PATH`, `MODEL_THRESHOLD`, `HOST`, `PORT`, `FLASK_DEBUG`, `USE_WAITRESS`.
- Startup checks for the tokenizer and TFLite model (friendly error messages if missing).
- `/health` endpoint to verify service health and model/tokenizer loading.
- Convenience run scripts: `run_windows.bat`, `run_windows.ps1`, and `start.sh`.
- Pinned dependency versions in `requirements.txt` and added `waitress` as a Windows-friendly server option.

## Conclusion
This project demonstrates an effective approach to detect fraudulent job postings using deep learning. With an impressive accuracy of **98%**, it provides a reliable solution to mitigate job fraud risks. The integration of advanced data preprocessing techniques, robust model training, and seamless deployment underscores its practical application in real-world scenarios.

---

## Contributor
**Abutalha Shaikh** - [GitHub](https://github.com/38832)

---

## License
This project **does not** have a license.

*Feel free to contribute or reach out for any improvements!*
