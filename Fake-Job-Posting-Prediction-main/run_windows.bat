@echo off
if exist venv\Scripts\activate (
    call venv\Scripts\activate
) else (
    echo Virtual environment not found. Create one with: python -m venv venv
    pause
    goto :eof
)
set TOKENIZER_PATH=tokenizer.pkl
set TFLITE_MODEL_PATH=fake_job_lstm_model.tflite
set MODEL_THRESHOLD=0.7
python app.py
