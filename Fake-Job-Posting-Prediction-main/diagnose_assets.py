import os
import sys
import pickle
import tensorflow as tf

print('CWD:', os.getcwd())
print('Python:', sys.version.replace('\n',' '))
print('TensorFlow version:', tf.__version__)

TOKENIZER = os.getenv('TOKENIZER_PATH', 'tokenizer.pkl')
TFLITE = os.getenv('TFLITE_MODEL_PATH', 'fake_job_lstm_model.tflite')

print('\nChecking files:')
for p in (TOKENIZER, TFLITE):
    print(p, '->', 'exists' if os.path.exists(p) else 'MISSING', end='')
    if os.path.exists(p):
        print(', size=' + str(os.path.getsize(p)) + ' bytes')
    else:
        print()

print('\nTesting tokenizer load...')
if not os.path.exists(TOKENIZER):
    print('Tokenizer file missing:', TOKENIZER)
else:
    try:
        with open(TOKENIZER, 'rb') as f:
            tok = pickle.load(f)
        print('Loaded tokenizer type:', type(tok))
        # Try to inspect basic attrs
        widx = getattr(tok, 'word_index', None)
        if widx is not None:
            print('word_index length:', len(widx))
        else:
            print('tokenizer has no attribute word_index')
    except Exception as e:
        print('ERROR loading tokenizer:', repr(e))

print('\nTesting TFLite load...')
if not os.path.exists(TFLITE):
    print('TFLite file missing:', TFLITE)
else:
    try:
        it = tf.lite.Interpreter(model_path=TFLITE)
        it.allocate_tensors()
        idt = it.get_input_details()
        odt = it.get_output_details()
        print('Interpreter loaded; inputs:', idt)
        print('Interpreter outputs:', odt)
    except Exception as e:
        print('ERROR loading/interpreting TFLite model:', repr(e))

print('\nDone.')
