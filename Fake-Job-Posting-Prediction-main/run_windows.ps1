# PowerShell script to run the app
if (-not (Test-Path .\venv\Scripts\Activate.ps1)) {
  Write-Host "Virtual environment not found. Create one with: python -m venv venv"
  exit 1
}
.\venv\Scripts\Activate.ps1
$Env:TOKENIZER_PATH = "tokenizer.pkl"
$Env:TFLITE_MODEL_PATH = "fake_job_lstm_model.tflite"
$Env:MODEL_THRESHOLD = "0.7"
python app.py
