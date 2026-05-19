# 声纳回波信号分类系统

基于 PyTorch 1D-CNN 的声纳回波信号分类系统，支持潜艇、鲸鱼和背景噪声三种类别的识别。

## 功能特性

- 🎯 **1D-CNN 模型**: 使用一维卷积神经网络对原始音频波形进行分类
- 📤 **文件上传**: 支持 .wav, .mp3, .flac, .ogg 格式音频文件上传
- 🎙️ **现场录音**: 支持浏览器端麦克风录音并直接识别
- 📡 **实时流识别**: WebSocket 实时音频流传输，滑动窗口推理
- 📈 **实时曲线**: Chart.js 实时绘制三类别概率变化曲线
- 📊 **可视化**: 生成梅尔频谱图和波形图
- 🖥️ **Web 界面**: 友好的中文交互界面，Tab 切换不同模式

## 项目结构

```
W13/
├── model/
│   ├── __init__.py
│   └── cnn1d.py           # 1D-CNN 模型定义
├── data/
│   ├── __init__.py
│   └── audio_processing.py # 音频处理模块
├── templates/
│   └── index.html         # 前端页面
├── static/
│   ├── css/
│   │   └── style.css      # 样式文件
│   └── js/
│       └── app.js         # 前端脚本
├── uploads/               # 临时上传目录
├── checkpoints/           # 模型检查点目录
├── train.py               # 模型训练脚本
├── app.py                 # Flask 后端服务
└── requirements.txt       # 依赖包列表
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 模型训练

项目包含合成数据生成器，可用于训练演示：

### 基础训练
```bash
python train.py --epochs 50 --num_samples 1000
```

### 使用数据增强训练（推荐，提升低信噪比鲁棒性）
```bash
python train.py --epochs 50 --num_samples 1000 --use_augment --snr_min -5 --snr_max 20 --augment_prob 0.7
```

### 常用参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 50 | 训练轮数 |
| `--batch_size` | 32 | 批次大小 |
| `--lr` | 0.001 | 学习率 |
| `--num_samples` | 1000 | 合成样本数量 |
| `--duration` | 1.0 | 音频时长（秒） |
| `--device` | auto | 训练设备 (cuda/cpu) |
| `--use_augment` | True | 启用数据增强 |
| `--snr_min` | -5 | 噪声增强最小 SNR (dB) |
| `--snr_max` | 20 | 噪声增强最大 SNR (dB) |
| `--augment_prob` | 0.7 | 每个样本应用增强的概率 |

### 数据增强技术：
- **加噪增强**: 高斯噪声、粉红噪声、均匀噪声，SNR 范围 -5dB ~ 20dB
- **时移增强**: 时间轴上随机偏移 ±50ms
- **幅度缩放**: 随机缩放 0.6 ~ 1.4 倍

训练完成后，最优模型将保存在 `checkpoints/best_model.pth`，并自动执行噪声鲁棒性评估。

## 低信噪比（SNR）优化说明

### 问题分析
原始模型在 SNR < 5dB 的环境下识别率骤降，主要原因是训练数据缺乏噪声样本，模型对纯净信号过拟合。

### 解决方案
1. **训练阶段噪声注入**: 在训练时随机向样本添加不同强度的噪声，模拟真实环境
2. **多类型噪声混合**: 使用高斯、粉红、均匀等多种噪声类型，提升泛化能力
3. **SNR 范围覆盖**: 覆盖从 -5dB（强噪声）到 20dB（弱噪声）的全范围训练
4. **组合增强**: 噪声与时移、幅度缩放组合使用，进一步提升鲁棒性

### 验证方法
训练完成后自动执行多 SNR 级别评估：
- 20dB, 15dB, 10dB, 5dB, 0dB, -5dB, -10dB
- 输出每个 SNR 级别的识别准确率
- 低 SNR 下准确率低于 70% 时会显示警告标记

## 启动 Web 服务

```bash
python app.py
```

启动后访问 http://localhost:5000 即可使用。

## API 接口

### 1. 健康检查
```
GET /api/health
```

### 2. 文件上传识别
```
POST /api/predict
Content-Type: multipart/form-data

参数: file (音频文件)
```

### 3. 录音数据识别
```
POST /api/predict-blob
Content-Type: multipart/form-data

参数: audio (音频 Blob)
```

响应格式：
```json
{
  "success": true,
  "prediction": {
    "predicted_class": "submarine",
    "predicted_label": "潜艇",
    "confidence": 0.95,
    "all_probabilities": [
      {"class": "submarine", "label": "潜艇", "probability": 0.95},
      {"class": "whale", "label": "鲸鱼", "probability": 0.03},
      {"class": "background", "label": "背景噪声", "probability": 0.02}
    ]
  },
  "spectrogram": "base64编码的频谱图",
  "waveform": "base64编码的波形图"
}
```

## 实时流处理 (WebSocket)

系统支持通过 WebSocket 进行实时音频流识别，使用滑动窗口机制进行持续推理。

### 连接建立
```javascript
const socket = io('http://localhost:5000');
```

### WebSocket 事件

| 事件 | 方向 | 说明 |
|------|------|------|
| `connect` | 客户端→服务器 | 连接建立 |
| `connected` | 服务器→客户端 | 连接确认，返回配置信息 |
| `start_stream` | 客户端→服务器 | 开始流识别 |
| `stream_started` | 服务器→客户端 | 流已启动 |
| `audio_chunk` | 客户端→服务器 | 发送音频块 |
| `prediction` | 服务器→客户端 | 返回预测结果 |
| `buffer_status` | 服务器→客户端 | 缓冲区状态更新 |
| `stop_stream` | 客户端→服务器 | 停止流识别 |
| `stream_stopped` | 服务器→客户端 | 流已停止 |
| `disconnect` | 双向 | 连接断开 |

### 发送音频数据
```javascript
socket.emit('audio_chunk', {
    samples: [...],        // 音频样本数组 (Float32Array)
    sample_rate: 16000     // 采样率
});
```

### 接收预测结果
```javascript
socket.on('prediction', (data) => {
    console.log('预测类别:', data.predicted_label);
    console.log('置信度:', data.confidence);
    console.log('各类别概率:', data.all_probabilities);
});
```

### 滑动窗口机制
- **窗口大小**: 16000 样本（1秒 @ 16kHz）
- **步长**: 4000 样本（0.25秒）
- **最小处理间隔**: 累积 4000 新样本后推理一次
- **缓冲区大小**: 自动管理，最大保留 4 秒数据

### 前端实时曲线
使用 Chart.js 实时绘制三类别的概率变化曲线：
- 最多显示最近 50 个推理点
- 平滑过渡动画
- 悬停显示详细数值
- 每条曲线对应一个类别

## 模型架构

1D-CNN 模型包含：
- 4 个卷积块（Conv1d + BatchNorm1d + ReLU + MaxPool1d）
- 3 个全连接层
- Dropout 正则化
- 输入：1 秒 16kHz 采样的单声道音频（16000 个样本点）
- 输出：3 个类别的概率分布

## 注意事项

1. **模型训练**: 首次使用需要先运行 `train.py` 训练模型，否则系统将使用未训练的随机权重进行演示
2. **真实数据**: 合成数据仅用于演示，实际使用时请替换为真实的声纳数据集
3. **浏览器权限**: 使用录音和实时流功能需要浏览器授权麦克风访问权限
4. **文件大小**: 上传文件限制为 50MB
5. **实时流延迟**: 首次推理需要缓冲 1 秒音频，之后约每 0.25 秒更新一次
6. **浏览器兼容性**: 实时流功能需要浏览器支持 Web Audio API 和 WebSocket

## 技术栈

- **后端**: Python, PyTorch, Flask, Flask-SocketIO, Librosa
- **前端**: HTML5, CSS3, JavaScript (MediaRecorder API, Web Audio API, Socket.IO)
- **可视化**: Matplotlib, Chart.js
- **通信**: WebSocket (Socket.IO)

## 许可证

MIT License
