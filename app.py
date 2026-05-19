import os
import io
import base64
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from flask_socketio import SocketIO, emit
from werkzeug.utils import secure_filename
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import librosa
import soundfile as sf
from collections import deque
import threading
import time

from model import create_model
from data import load_audio, preprocess_audio, compute_spectrogram

app = Flask(__name__, static_folder='static', template_folder='templates')
app.config['SECRET_KEY'] = 'sonar-classification-secret-key'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'ogg'}
MAX_CONTENT_LENGTH = 50 * 1024 * 1024

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

CLASS_NAMES = ['submarine', 'whale', 'background']
CLASS_LABELS = {
    'submarine': '潜艇',
    'whale': '鲸鱼',
    'background': '背景噪声'
}
CLASS_COLORS = {
    'submarine': '#ff6b6b',
    'whale': '#4ecdc4',
    'background': '#45b7d1'
}

MODEL_PATH = 'checkpoints/best_model.pth'
INPUT_LENGTH = 16000
SAMPLE_RATE = 16000
DURATION = 1.0
STREAM_WINDOW_SIZE = INPUT_LENGTH
STREAM_OVERLAP = int(INPUT_LENGTH * 0.5)
STREAM_MIN_CHUNK = int(INPUT_LENGTH * 0.25)

model = None
if os.path.exists(MODEL_PATH):
    try:
        model = create_model(
            num_classes=3,
            input_length=INPUT_LENGTH,
            pretrained_path=MODEL_PATH,
            device=device
        )
        print(f"Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        print(f"Failed to load model: {e}")
        print("Creating untrained model for demo...")
        model = create_model(
            num_classes=3,
            input_length=INPUT_LENGTH,
            device=device
        )
else:
    print(f"Model not found at {MODEL_PATH}, creating untrained model for demo...")
    model = create_model(
        num_classes=3,
        input_length=INPUT_LENGTH,
        device=device
    )


class StreamProcessor:
    def __init__(self, window_size=STREAM_WINDOW_SIZE, overlap=STREAM_OVERLAP, min_chunk=STREAM_MIN_CHUNK):
        self.window_size = window_size
        self.overlap = overlap
        self.min_chunk = min_chunk
        self.buffer = np.array([], dtype=np.float32)
        self.last_process_pos = 0
        self.lock = threading.Lock()
        self.is_streaming = False
        self.client_sid = None

    def reset(self):
        with self.lock:
            self.buffer = np.array([], dtype=np.float32)
            self.last_process_pos = 0

    def add_audio(self, audio_data, sample_rate=16000):
        with self.lock:
            if len(audio_data) > 0:
                audio_data = np.asarray(audio_data, dtype=np.float32)
                if np.max(np.abs(audio_data)) > 0:
                    audio_data = audio_data / np.max(np.abs(audio_data))
                self.buffer = np.concatenate([self.buffer, audio_data])

    def process_if_ready(self):
        with self.lock:
            if len(self.buffer) < self.window_size:
                return None

            current_pos = len(self.buffer)
            if current_pos - self.last_process_pos < self.min_chunk:
                return None

            window = self.buffer[-self.window_size:]
            self.last_process_pos = current_pos

            if len(self.buffer) > self.window_size * 4:
                self.buffer = self.buffer[-self.window_size * 2:]

            return window

    def get_buffer_status(self):
        with self.lock:
            return {
                'buffer_size': len(self.buffer),
                'window_size': self.window_size,
                'ready': len(self.buffer) >= self.window_size
            }


stream_processors = {}


def predict_audio(waveform):
    if model is None:
        raise RuntimeError("Model not loaded")

    input_tensor = preprocess_audio(waveform, target_sr=SAMPLE_RATE, duration=DURATION)
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)

    probs = probabilities.cpu().numpy()[0]
    pred_idx = predicted.item()

    results = []
    for i, class_name in enumerate(CLASS_NAMES):
        results.append({
            'class': class_name,
            'label': CLASS_LABELS[class_name],
            'probability': float(probs[i]),
            'color': CLASS_COLORS[class_name]
        })

    results.sort(key=lambda x: x['probability'], reverse=True)

    return {
        'predicted_class': CLASS_NAMES[pred_idx],
        'predicted_label': CLASS_LABELS[CLASS_NAMES[pred_idx]],
        'confidence': float(probs[pred_idx]),
        'all_probabilities': results,
        'timestamp': time.time()
    }


def spectrogram_to_base64(spectrogram, sr=SAMPLE_RATE, hop_length=256):
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(
        spectrogram,
        sr=sr,
        hop_length=hop_length,
        x_axis='time',
        y_axis='mel',
        ax=ax
    )
    ax.set_title('梅尔频谱图 (Mel Spectrogram)')
    ax.set_xlabel('时间 (s)')
    ax.set_ylabel('频率 (Hz)')
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    return img_base64


def waveform_to_base64(waveform, sr=SAMPLE_RATE):
    duration = len(waveform) / sr
    time_axis = np.linspace(0, duration, len(waveform))

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(time_axis, waveform, color='#1f77b4', linewidth=0.5)
    ax.set_title('波形图 (Waveform)')
    ax.set_xlabel('时间 (s)')
    ax.set_ylabel('幅度')
    ax.set_ylim(-1.1, 1.1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    return img_base64


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@socketio.on('connect')
def handle_connect():
    sid = request.sid
    stream_processors[sid] = StreamProcessor()
    stream_processors[sid].client_sid = sid
    print(f"Client connected: {sid}")
    emit('connected', {
        'status': 'connected',
        'sample_rate': SAMPLE_RATE,
        'window_size': STREAM_WINDOW_SIZE,
        'classes': CLASS_NAMES,
        'labels': CLASS_LABELS
    })


@socketio.on('disconnect')
def handle_disconnect():
    sid = request.sid
    if sid in stream_processors:
        del stream_processors[sid]
    print(f"Client disconnected: {sid}")


@socketio.on('start_stream')
def handle_start_stream(data):
    sid = request.sid
    if sid in stream_processors:
        stream_processors[sid].reset()
        stream_processors[sid].is_streaming = True
        print(f"Stream started for client: {sid}")
        emit('stream_started', {'status': 'ok'})


@socketio.on('stop_stream')
def handle_stop_stream():
    sid = request.sid
    if sid in stream_processors:
        stream_processors[sid].is_streaming = False
        print(f"Stream stopped for client: {sid}")
        emit('stream_stopped', {'status': 'ok'})


@socketio.on('audio_chunk')
def handle_audio_chunk(data):
    sid = request.sid
    if sid not in stream_processors:
        return

    processor = stream_processors[sid]

    try:
        if 'samples' in data:
            audio_samples = np.array(data['samples'], dtype=np.float32)
        elif 'audio' in data:
            if isinstance(data['audio'], str):
                audio_bytes = base64.b64decode(data['audio'])
                audio_samples, _ = sf.read(io.BytesIO(audio_bytes))
            else:
                audio_samples = np.array(data['audio'], dtype=np.float32)
        else:
            emit('error', {'message': 'No audio data received'})
            return

        sample_rate = data.get('sample_rate', SAMPLE_RATE)
        if sample_rate != SAMPLE_RATE and len(audio_samples) > 0:
            audio_samples = librosa.resample(audio_samples, orig_sr=sample_rate, target_sr=SAMPLE_RATE)

        processor.add_audio(audio_samples, SAMPLE_RATE)

        window = processor.process_if_ready()
        if window is not None:
            prediction = predict_audio(window)
            emit('prediction', prediction)

        status = processor.get_buffer_status()
        emit('buffer_status', status)

    except Exception as e:
        emit('error', {'message': str(e)})


@socketio.on('get_status')
def handle_get_status():
    sid = request.sid
    if sid in stream_processors:
        status = stream_processors[sid].get_buffer_status()
        emit('buffer_status', status)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            waveform, sr = load_audio(filepath, target_sr=SAMPLE_RATE, duration=DURATION)
            prediction = predict_audio(waveform)
            spectrogram = compute_spectrogram(waveform, sr=sr)
            spec_base64 = spectrogram_to_base64(spectrogram, sr=sr)
            wave_base64 = waveform_to_base64(waveform, sr=sr)
            os.remove(filepath)

            return jsonify({
                'success': True,
                'prediction': prediction,
                'spectrogram': spec_base64,
                'waveform': wave_base64,
                'sample_rate': sr,
                'duration': len(waveform) / sr
            })

        except Exception as e:
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': f'Processing error: {str(e)}'}), 500

    return jsonify({'error': 'Invalid file type'}), 400


@app.route('/api/predict-blob', methods=['POST'])
def predict_blob():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio data'}), 400

    file = request.files['audio']
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'recorded_audio.wav')
    file.save(filepath)

    try:
        waveform, sr = load_audio(filepath, target_sr=SAMPLE_RATE, duration=DURATION)
        prediction = predict_audio(waveform)
        spectrogram = compute_spectrogram(waveform, sr=sr)
        spec_base64 = spectrogram_to_base64(spectrogram, sr=sr)
        wave_base64 = waveform_to_base64(waveform, sr=sr)
        os.remove(filepath)

        return jsonify({
            'success': True,
            'prediction': prediction,
            'spectrogram': spec_base64,
            'waveform': wave_base64,
            'sample_rate': sr,
            'duration': len(waveform) / sr
        })

    except Exception as e:
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': f'Processing error: {str(e)}'}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'device': str(device),
        'classes': CLASS_NAMES,
        'streaming_supported': True,
        'sample_rate': SAMPLE_RATE,
        'window_size': STREAM_WINDOW_SIZE
    })


if __name__ == '__main__':
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)
