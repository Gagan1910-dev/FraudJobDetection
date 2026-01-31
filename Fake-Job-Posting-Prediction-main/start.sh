#!/usr/bin/env bash
if [ ! -f venv/bin/activate ]; then
  echo "Virtual environment not found. Create one with: python -m venv venv"
  exit 1
fi
source venv/bin/activate
export TOKENIZER_PATH="tokenizer.pkl"
export TFLITE_MODEL_PATH="fake_job_lstm_model.tflite"
export MODEL_THRESHOLD="0.7"
python app.py
