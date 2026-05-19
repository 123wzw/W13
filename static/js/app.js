const fileInput = document.getElementById('fileInput');
const uploadArea = document.getElementById('uploadArea');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const clearFile = document.getElementById('clearFile');
const predictBtn = document.getElementById('predictBtn');

const recordBtn = document.getElementById('recordBtn');
const stopBtn = document.getElementById('stopBtn');
const clearRecordBtn = document.getElementById('clearRecordBtn');
const predictRecordBtn = document.getElementById('predictRecordBtn');
const statusIndicator = document.getElementById('statusIndicator');
const statusText = document.getElementById('statusText');
const recordingTime = document.getElementById('recordingTime');
const audioPreview = document.getElementById('audioPreview');

const loading = document.getElementById('loading');
const resultPlaceholder = document.getElementById('resultPlaceholder');
const resultContent = document.getElementById('resultContent');
const predictedLabel = document.getElementById('predictedLabel');
const confidenceValue = document.getElementById('confidenceValue');
const spectrogramImg = document.getElementById('spectrogramImg');
const waveformImg = document.getElementById('waveformImg');

const errorMessage = document.getElementById('errorMessage');
const errorText = document.getElementById('errorText');

let selectedFile = null;
let mediaRecorder = null;
let recordedChunks = [];
let recordedBlob = null;
let recordingInterval = null;
let recordingStartTime = null;

const tabBtns = document.querySelectorAll('.tab-btn');
const tabContents = document.querySelectorAll('.tab-content');

tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        const tab = btn.dataset.tab;
        tabBtns.forEach(b => b.classList.remove('active'));
        tabContents.forEach(c => c.style.display = 'none');
        btn.classList.add('active');
        document.getElementById(tab + 'Tab').style.display = 'block';
    });
});

const startStreamBtn = document.getElementById('startStreamBtn');
const stopStreamBtn = document.getElementById('stopStreamBtn');
const connDot = document.getElementById('connDot');
const connText = document.getElementById('connText');
const sampleRateInfo = document.getElementById('sampleRateInfo');
const windowSizeInfo = document.getElementById('windowSizeInfo');
const bufferInfo = document.getElementById('bufferInfo');
const inferenceCount = document.getElementById('inferenceCount');
const currentPrediction = document.getElementById('currentPrediction');
const currentClass = document.getElementById('currentClass');
const currentConfidence = document.getElementById('currentConfidence');

let socket = null;
let audioContext = null;
let streamSource = null;
let processor = null;
let isStreaming = false;
let inferenceCounter = 0;
let probabilityChart = null;
let chartData = {
    labels: [],
    submarine: [],
    whale: [],
    background: []
};
const MAX_CHART_POINTS = 50;

function initChart() {
    const ctx = document.getElementById('probabilityChart').getContext('2d');
    probabilityChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: '潜艇',
                    data: [],
                    borderColor: '#ff6b6b',
                    backgroundColor: 'rgba(255, 107, 107, 0.1)',
                    borderWidth: 2,
                    fill: true,
                    tension: 0.3
                },
                {
                    label: '鲸鱼',
                    data: [],
                    borderColor: '#4ecdc4',
                    backgroundColor: 'rgba(78, 205, 196, 0.1)',
                    borderWidth: 2,
                    fill: true,
                    tension: 0.3
                },
                {
                    label: '背景噪声',
                    data: [],
                    borderColor: '#45b7d1',
                    backgroundColor: 'rgba(69, 183, 209, 0.1)',
                    borderWidth: 2,
                    fill: true,
                    tension: 0.3
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: {
                duration: 300
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: '推理次数'
                    },
                    grid: {
                        display: false
                    }
                },
                y: {
                    min: 0,
                    max: 1,
                    title: {
                        display: true,
                        text: '概率'
                    },
                    ticks: {
                        callback: function(value) {
                            return (value * 100).toFixed(0) + '%';
                        }
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return context.dataset.label + ': ' + (context.raw * 100).toFixed(1) + '%';
                        }
                    }
                }
            },
            interaction: {
                intersect: false,
                mode: 'index'
            }
        }
    });
}

function updateChart(submarineProb, whaleProb, backgroundProb) {
    if (!probabilityChart) return;

    inferenceCounter++;
    chartData.labels.push(inferenceCounter);
    chartData.submarine.push(submarineProb);
    chartData.whale.push(whaleProb);
    chartData.background.push(backgroundProb);

    if (chartData.labels.length > MAX_CHART_POINTS) {
        chartData.labels.shift();
        chartData.submarine.shift();
        chartData.whale.shift();
        chartData.background.shift();
    }

    probabilityChart.data.labels = chartData.labels;
    probabilityChart.data.datasets[0].data = chartData.submarine;
    probabilityChart.data.datasets[1].data = chartData.whale;
    probabilityChart.data.datasets[2].data = chartData.background;
    probabilityChart.update('none');
}

function resetChart() {
    inferenceCounter = 0;
    chartData = {
        labels: [],
        submarine: [],
        whale: [],
        background: []
    };
    if (probabilityChart) {
        probabilityChart.data.labels = [];
        probabilityChart.data.datasets.forEach(ds => ds.data = []);
        probabilityChart.update();
    }
}

function connectSocket() {
    if (socket) {
        socket.disconnect();
    }

    socket = io({ transports: ['websocket', 'polling'] });

    socket.on('connect', () => {
        console.log('Connected to server');
        connDot.classList.add('connected');
        connText.textContent = '已连接';
    });

    socket.on('connected', (data) => {
        sampleRateInfo.textContent = data.sample_rate + ' Hz';
        windowSizeInfo.textContent = data.window_size + ' 样本';
    });

    socket.on('disconnect', () => {
        console.log('Disconnected from server');
        connDot.classList.remove('connected', 'streaming');
        connText.textContent = '已断开';
        if (isStreaming) {
            stopStreaming();
        }
    });

    socket.on('prediction', (data) => {
        handleStreamPrediction(data);
    });

    socket.on('buffer_status', (data) => {
        bufferInfo.textContent = data.buffer_size + ' / ' + data.window_size;
    });

    socket.on('error', (data) => {
        showError('流错误: ' + data.message);
    });
}

function handleStreamPrediction(data) {
    currentPrediction.style.display = 'block';
    currentClass.textContent = data.predicted_label;
    currentConfidence.textContent = (data.confidence * 100).toFixed(2) + '%';

    let subProb = 0, whaleProb = 0, bgProb = 0;
    data.all_probabilities.forEach(item => {
        if (item.class === 'submarine') {
            subProb = item.probability;
            document.getElementById('streamSubmarineBar').style.width = (item.probability * 100) + '%';
            document.getElementById('streamSubmarineProb').textContent = (item.probability * 100).toFixed(1) + '%';
        } else if (item.class === 'whale') {
            whaleProb = item.probability;
            document.getElementById('streamWhaleBar').style.width = (item.probability * 100) + '%';
            document.getElementById('streamWhaleProb').textContent = (item.probability * 100).toFixed(1) + '%';
        } else if (item.class === 'background') {
            bgProb = item.probability;
            document.getElementById('streamBackgroundBar').style.width = (item.probability * 100) + '%';
            document.getElementById('streamBackgroundProb').textContent = (item.probability * 100).toFixed(1) + '%';
        }
    });

    updateChart(subProb, whaleProb, bgProb);
    inferenceCount.textContent = inferenceCounter;
}

async function startStreaming() {
    try {
        if (!socket) {
            connectSocket();
        }

        const stream = await navigator.mediaDevices.getUserMedia({
            audio: {
                sampleRate: 16000,
                channelCount: 1,
                echoCancellation: true,
                noiseSuppression: true
            }
        });

        audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
        streamSource = audioContext.createMediaStreamSource(stream);

        const bufferSize = 4096;
        processor = audioContext.createScriptProcessor(bufferSize, 1, 1);

        processor.onaudioprocess = (e) => {
            if (!isStreaming) return;

            const inputData = e.inputBuffer.getChannelData(0);
            const samples = Array.from(inputData);

            socket.emit('audio_chunk', {
                samples: samples,
                sample_rate: audioContext.sampleRate
            });
        };

        streamSource.connect(processor);
        processor.connect(audioContext.destination);

        socket.emit('start_stream', {});
        isStreaming = true;
        resetChart();

        connDot.classList.add('streaming');
        connText.textContent = '实时识别中...';
        startStreamBtn.disabled = true;
        stopStreamBtn.disabled = false;

    } catch (err) {
        showError('无法启动实时识别: ' + err.message);
    }
}

function stopStreaming() {
    isStreaming = false;

    if (socket) {
        socket.emit('stop_stream', {});
    }

    if (processor) {
        processor.disconnect();
        processor = null;
    }
    if (streamSource) {
        streamSource.disconnect();
        streamSource = null;
    }
    if (audioContext) {
        audioContext.close();
        audioContext = null;
    }

    connDot.classList.remove('streaming');
    connDot.classList.add('connected');
    connText.textContent = '已连接';
    startStreamBtn.disabled = false;
    stopStreamBtn.disabled = true;
}

startStreamBtn.addEventListener('click', () => {
    if (!socket) {
        initChart();
        connectSocket();
        setTimeout(() => startStreaming(), 500);
    } else {
        initChart();
        startStreaming();
    }
});

stopStreamBtn.addEventListener('click', stopStreaming);

uploadArea.addEventListener('click', () => fileInput.click());

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileSelect(files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
    }
});

function handleFileSelect(file) {
    const allowedTypes = ['audio/wav', 'audio/mpeg', 'audio/flac', 'audio/ogg', 'audio/mp3'];
    const allowedExtensions = ['.wav', '.mp3', '.flac', '.ogg'];
    
    const fileExtension = '.' + file.name.split('.').pop().toLowerCase();
    
    if (!allowedTypes.includes(file.type) && !allowedExtensions.includes(fileExtension)) {
        showError('请上传有效的音频文件 (.wav, .mp3, .flac, .ogg)');
        return;
    }

    selectedFile = file;
    fileName.textContent = file.name + ' (' + formatFileSize(file.size) + ')';
    fileInfo.style.display = 'flex';
    predictBtn.disabled = false;
}

function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

clearFile.addEventListener('click', () => {
    selectedFile = null;
    fileInput.value = '';
    fileInfo.style.display = 'none';
    predictBtn.disabled = true;
});

recordBtn.addEventListener('click', async () => {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream);
        recordedChunks = [];

        mediaRecorder.ondataavailable = (e) => {
            if (e.data.size > 0) {
                recordedChunks.push(e.data);
            }
        };

        mediaRecorder.onstop = () => {
            recordedBlob = new Blob(recordedChunks, { type: 'audio/wav' });
            const audioUrl = URL.createObjectURL(recordedBlob);
            audioPreview.src = audioUrl;
            audioPreview.style.display = 'block';
            stream.getTracks().forEach(track => track.stop());
        };

        mediaRecorder.start();
        recordingStartTime = Date.now();
        recordBtn.disabled = true;
        stopBtn.disabled = false;
        clearRecordBtn.disabled = true;
        predictRecordBtn.disabled = true;
        statusIndicator.classList.add('recording');
        statusText.textContent = '正在录音...';
        recordingTime.style.display = 'inline';
        recordingTime.textContent = '00:00';

        recordingInterval = setInterval(updateRecordingTime, 1000);

    } catch (err) {
        showError('无法访问麦克风: ' + err.message);
    }
});

stopBtn.addEventListener('click', () => {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
        clearInterval(recordingInterval);
        recordBtn.disabled = false;
        stopBtn.disabled = true;
        clearRecordBtn.disabled = false;
        predictRecordBtn.disabled = false;
        statusIndicator.classList.remove('recording');
        statusText.textContent = '录音完成';
    }
});

clearRecordBtn.addEventListener('click', () => {
    recordedChunks = [];
    recordedBlob = null;
    audioPreview.src = '';
    audioPreview.style.display = 'none';
    recordingTime.style.display = 'none';
    clearRecordBtn.disabled = true;
    predictRecordBtn.disabled = true;
    statusText.textContent = '准备就绪';
});

function updateRecordingTime() {
    if (recordingStartTime) {
        const elapsed = Math.floor((Date.now() - recordingStartTime) / 1000);
        const minutes = Math.floor(elapsed / 60).toString().padStart(2, '0');
        const seconds = (elapsed % 60).toString().padStart(2, '0');
        recordingTime.textContent = `${minutes}:${seconds}`;
    }
}

predictBtn.addEventListener('click', () => {
    if (selectedFile) {
        uploadAndPredict(selectedFile);
    }
});

predictRecordBtn.addEventListener('click', () => {
    if (recordedBlob) {
        uploadBlobAndPredict(recordedBlob);
    }
});

async function uploadAndPredict(file) {
    showLoading();

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            displayResults(data);
        } else {
            showError(data.error || '预测失败');
        }
    } catch (err) {
        showError('网络错误: ' + err.message);
    } finally {
        hideLoading();
    }
}

async function uploadBlobAndPredict(blob) {
    showLoading();

    const formData = new FormData();
    formData.append('audio', blob, 'recording.wav');

    try {
        const response = await fetch('/api/predict-blob', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            displayResults(data);
        } else {
            showError(data.error || '预测失败');
        }
    } catch (err) {
        showError('网络错误: ' + err.message);
    } finally {
        hideLoading();
    }
}

function displayResults(data) {
    resultPlaceholder.style.display = 'none';
    resultContent.style.display = 'block';

    predictedLabel.textContent = data.prediction.predicted_label;
    confidenceValue.textContent = (data.prediction.confidence * 100).toFixed(2) + '%';

    const probs = data.prediction.all_probabilities;
    probs.forEach(item => {
        if (item.class === 'submarine') {
            document.getElementById('submarineBar').style.width = (item.probability * 100) + '%';
            document.getElementById('submarineProb').textContent = (item.probability * 100).toFixed(1) + '%';
        } else if (item.class === 'whale') {
            document.getElementById('whaleBar').style.width = (item.probability * 100) + '%';
            document.getElementById('whaleProb').textContent = (item.probability * 100).toFixed(1) + '%';
        } else if (item.class === 'background') {
            document.getElementById('backgroundBar').style.width = (item.probability * 100) + '%';
            document.getElementById('backgroundProb').textContent = (item.probability * 100).toFixed(1) + '%';
        }
    });

    spectrogramImg.src = 'data:image/png;base64,' + data.spectrogram;
    waveformImg.src = 'data:image/png;base64,' + data.waveform;
}

function showLoading() {
    loading.style.display = 'block';
    resultPlaceholder.style.display = 'none';
    resultContent.style.display = 'none';
}

function hideLoading() {
    loading.style.display = 'none';
}

function showError(message) {
    errorText.textContent = message;
    errorMessage.style.display = 'flex';
    setTimeout(() => {
        errorMessage.style.display = 'none';
    }, 5000);
}

async function checkHealth() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();
        if (!data.model_loaded) {
            console.warn('模型未加载，将使用未训练的模型进行演示');
        }
        if (data.streaming_supported) {
            console.log('实时流识别已启用');
        }
    } catch (err) {
        console.error('健康检查失败:', err);
    }
}

checkHealth();
