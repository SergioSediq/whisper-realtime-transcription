# Whisper Real-time Transcription

A modern, real-time speech transcription application powered by OpenAI's Whisper model with a sleek graphical user interface built using PySide6.

![Demo](https://img.shields.io/badge/Status-Active-brightgreen) ![Python](https://img.shields.io/badge/Python-3.8%2B-blue) ![License](https://img.shields.io/badge/License-MIT-yellow)

## ✨ Features

- **Real-time Speech Transcription**: Live audio transcription using OpenAI's Whisper models
- **Multiple Model Support**: Choose from 5 different Whisper model sizes (tiny, base, small, medium, large)
- **Multi-language Support**: Supports 60+ languages with auto-detection capability
- **Live Audio Visualization**: Real-time waveform display with smooth animations
- **Intelligent Text Processing**: Smart text merging and duplicate elimination
- **Timestamped Transcripts**: Automatic timestamp generation for transcription segments
- **Modern Dark UI**: Clean, modern interface with dark theme
- **Hardware Acceleration**: Automatic GPU/MPS acceleration detection (CUDA, Apple Silicon)
- **Robust Error Handling**: Comprehensive error handling and automatic recovery
- **Audio Health Monitoring**: Automatic audio stream monitoring and restart capabilities

## 🛠️ Installation

### Prerequisites

- Python 3.10 or higher
- Audio input device (microphone)
- Sufficient RAM for Whisper models (2GB+ recommended)

### Using uv (Recommended)

This project uses `uv` for fast Python dependency management:

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the repository
git clone https://github.com/SergioSediq/whisper-realtime-transcription.git
cd whisper-realtime-transcription

# Install dependencies
uv sync

# Run the application
uv run python main.py
```

### Alternative Installation with pip

If you prefer using pip:

```bash
pip install torch torchvision torchaudio
pip install transformers
pip install sounddevice
pip install numpy
pip install PySide6
```

## 🚀 Usage

### Basic Usage

1. **Start the Application**:
   ```bash
   # Using uv (recommended)
   uv run python main.py
   
   # Or if using pip installation
   python main.py
   ```

2. **Run via installed CLI** (after building/installing the package):

   ```bash
   whisper-transcribe
   ```

2. **Select Model Size**:
   - Choose from dropdown: `tiny`, `base`, `small`, `medium`, `large`
   - Larger models provide better accuracy but require more resources

3. **Choose Language** (Optional):
   - Select a specific language or leave on "Auto-detect"
   - Supports 60+ languages including English, Spanish, French, German, etc.

4. **Start Recording**:
   - Click "Start Recording" button
   - Speak into your microphone
   - Watch real-time transcription appear in the text area

5. **Stop Recording**:
   - Click "Stop Recording" to end the session
   - Transcription history is preserved with timestamps

### Model Sizes and Performance

| Model | Parameters | VRAM Usage | Speed | Accuracy |
|-------|------------|------------|--------|----------|
| tiny  | 39M        | ~1GB       | Fastest | Good |
| base  | 74M        | ~1GB       | Fast   | Better |
| small | 244M       | ~2GB       | Medium | Good |
| medium| 769M       | ~5GB       | Slow   | Very Good |
| large | 1550M      | ~10GB      | Slowest| Best |

## 🖥️ System Requirements

### Minimum Requirements
- **CPU**: Dual-core processor (2.0 GHz+)
- **RAM**: 4GB (8GB recommended)
- **Storage**: 2GB free space
- **Audio**: Microphone input device

### Recommended Requirements
- **CPU**: Quad-core processor (3.0 GHz+)
- **RAM**: 8GB+ (16GB for large models)
- **GPU**: NVIDIA GPU with 4GB+ VRAM (optional but recommended)
- **Storage**: 5GB free space

### Hardware Acceleration Support
- **NVIDIA GPUs**: CUDA acceleration (automatic detection)
- **Apple Silicon**: MPS acceleration (M1/M2 chips)
- **CPU Fallback**: Works on CPU-only systems

## 🎛️ Interface Overview

### Main Components

1. **Control Panel**:
   - Model selection dropdown
   - Speed/accuracy preset dropdown
   - Microphone device dropdown
   - Language selection dropdown
   - Start/Stop recording button

2. **Waveform Visualization**:
   - Real-time audio level display
   - Animated green bars showing audio input
   - Visual feedback for recording status

3. **Transcription Display**:
   - Dark-themed text area
   - Historical transcriptions with timestamps
   - Current ongoing transcription display

4. **Status Bar**:
   - Real-time status updates
   - Queue monitoring information
   - Error messages and notifications
   - Current device and model information

5. **Transcript Controls**:
   - Clear transcript
   - Copy transcript (also via `Ctrl+C`)
   - Save transcript to file (also via `Ctrl+S`)
   - Open autosave folder for previous sessions

### Keyboard Shortcuts

- **Start/Stop Recording**: `Ctrl+R`
- **Copy Transcript**: `Ctrl+C`
- **Save Transcript**: `Ctrl+S`

User preferences such as last-used model, preset, window size, language, and device are persisted between sessions.

### Windows Executable (Optional)

You can build a standalone Windows executable using PyInstaller:

```bash
uv run pyinstaller --name whisper-realtime --onefile --noconfirm main.py
```

On macOS or Linux you can use a similar command:

```bash
uv run pyinstaller --name whisper-realtime --onefile --noconfirm main.py
```

This will produce a single `.exe` you can distribute and run without a separate Python installation.

## 🔧 Technical Details

### Audio Processing
- **Sample Rate**: 16kHz
- **Channels**: Mono (1 channel)
- **Block Size**: 0.3 seconds per chunk
- **Format**: 32-bit float
- **Buffer Management**: Dynamic queue management with overflow protection

### Transcription Pipeline
1. **Audio Capture**: Real-time audio input via `sounddevice`
2. **Preprocessing**: Audio normalization and buffering
3. **Feature Extraction**: Whisper processor converts audio to features
4. **Model Inference**: Whisper model generates transcription
5. **Post-processing**: Text merging and duplicate elimination
6. **Display Update**: UI updates with new transcription

### Memory Management
- **Buffer Reset**: Automatic buffer reset every 15 seconds
- **Queue Monitoring**: Dynamic queue size management
- **Memory Optimization**: Efficient audio chunk processing

## 🐛 Troubleshooting

### Common Issues

**1. Audio Not Working**
- Check microphone permissions
- Verify audio device is connected
- Try restarting the application

**2. Model Loading Errors**
- Ensure sufficient RAM available
- Check internet connection for model download
- Try smaller model size

**3. Poor Transcription Quality**
- Use larger model size
- Ensure good audio quality
- Reduce background noise
- Select specific language instead of auto-detect

**4. Performance Issues**
- Close other applications
- Use GPU acceleration if available
- Try smaller model size
- Check system resources

**5. Application Freezing**
- Monitor queue size in status bar
- Restart application if queue becomes too large
- Check for audio stream errors

### Debug Information

The application provides comprehensive logging:
- Audio stream status
- Queue size monitoring
- Model loading progress
- Error messages and stack traces

## 🔍 Advanced Features

### Automatic Recovery
- **Audio Stream Restart**: Automatic detection and restart of failed audio streams
- **Queue Management**: Dynamic queue size adjustment based on processing speed
- **Error Recovery**: Graceful handling of transcription errors

### Timestamp Management
- **Segment Tracking**: Automatic timestamp generation for transcription segments
- **History Preservation**: Timestamped transcription history
- **Real-time Updates**: Live timestamp display during transcription

### Performance Optimization
- **Beam Search**: Optimized beam search parameters for speed
- **Batch Processing**: Efficient audio chunk processing
- **Memory Cleanup**: Automatic memory management and cleanup

## 🤝 Contributing

### Development Setup

1. Fork the repository
2. Clone your fork:
   ```bash
   git clone https://github.com/SergioSediq/whisper-realtime-transcription.git
   cd whisper-realtime-transcription
   ```

3. Install development dependencies:
   ```bash
   uv sync --group dev
   ```

4. Make your changes and run formatting:
   ```bash
   uv run black .
   uv run isort .
   uv run flake8 .
   ```

5. Test your changes:
   ```bash
   uv run pytest
   ```

6. Submit a pull request

### Development Tools

- **Code Formatting**: `black` and `isort`
- **Linting**: `flake8`
- **Testing**: `pytest`
- **Dependency Management**: `uv`

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **OpenAI**: For the Whisper speech recognition model
- **Hugging Face**: For the Transformers library
- **PySide6**: For the GUI framework
- **PyTorch**: For the deep learning framework

## 📞 Support

For issues and questions:
1. Check the troubleshooting section above
2. Review the logs in the console output
3. Submit an issue on the [GitHub repository](https://github.com/SergioSediq/whisper-realtime-transcription/issues)
4. Reach out via email at `sediqsergio@gmail.com`
5. Connect on LinkedIn: [`linkedin.com/in/sedyagho`](https://www.linkedin.com/in/sedyagho)

---

**Note**: This application requires an active internet connection for the initial model download. Once downloaded, models are cached locally for offline use.
