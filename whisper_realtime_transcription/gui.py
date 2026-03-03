import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

import numpy as np
import sounddevice as sd
import torch
from PySide6.QtCore import QTimer, QRectF, Qt, Signal
from PySide6.QtGui import QKeySequence, QLinearGradient, QColor, QPainter, QPainterPath, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QShortcut,
)
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from .engine import get_whisper_languages, resolve_model_name, merge_text
from . import __version__


LOG_PATH = Path("whisper_realtime.log")
CONFIG_PATH = Path.home() / ".whisper_realtime_config.json"


logger = logging.getLogger("whisper_realtime")


def _setup_logging() -> None:
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
        file_handler = RotatingFileHandler(
            LOG_PATH,
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        console = logging.StreamHandler()
        console.setFormatter(formatter)
        logger.addHandler(console)


_setup_logging()


class WaveformWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(100)
        self.waves: list[float] = []
        self.target_waves: list[float] = []
        self._rng = np.random.default_rng(42)
        self.animation_timer = QTimer()
        self.animation_timer.timeout.connect(self.update_waves)
        self.animation_timer.start(30)  # Faster updates for smoother animation
        self.is_recording = False

    def start_animation(self) -> None:
        self.is_recording = True
        self.waves = [0.1] * 30  # Start with small waves

    def stop_animation(self) -> None:
        self.is_recording = False
        self.target_waves = [0] * 30

    def update_audio_data(self, data: np.ndarray) -> None:
        if len(data) == 0:
            return

        normalized = np.abs(data) / np.max(np.abs(data) + 1e-10)
        if self.is_recording:
            chunk_size = max(1, len(normalized) // 30)
            target_waves = [
                normalized[i : i + chunk_size].mean() * 1.2
                for i in range(0, len(normalized), chunk_size)
            ][:30]
            self.target_waves = [
                w * (1 + float(self._rng.uniform(-0.3, 0.3)))
                for w in target_waves
            ]
        else:
            self.target_waves = [0] * 30
        self.update()

    def update_waves(self) -> None:
        if not self.waves:
            self.waves = [0] * 30
            self.target_waves = [0] * 30

        for i in range(len(self.waves)):
            target = self.target_waves[i] if self.is_recording else 0
            self.waves[i] += (target - self.waves[i]) * 0.2

        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        if not self.waves:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        try:
            width = self.width()
            height = self.height()
            center_y = height / 2
            bar_width = width / (len(self.waves) * 1.5)
            max_height = height * 0.85

            gradient = QLinearGradient(0, 0, 0, height)
            if self.is_recording:
                gradient.setColorAt(0, QColor(46, 204, 113))
                gradient.setColorAt(0.5, QColor(39, 174, 96))
                gradient.setColorAt(1, QColor(33, 150, 83))
            else:
                gradient.setColorAt(0, QColor(46, 204, 113, 200))
                gradient.setColorAt(1, QColor(33, 150, 83, 200))

            painter.setPen(Qt.NoPen)
            painter.setBrush(gradient)

            for i, amplitude in enumerate(self.waves):
                x = width * i / len(self.waves)
                bar_height = max_height * amplitude

                rect = QRectF(
                    x + bar_width / 2,
                    center_y - bar_height / 2,
                    bar_width,
                    bar_height,
                )

                if self.is_recording and amplitude > 0.1:
                    glow = QPainterPath()
                    glow.addRoundedRect(rect, bar_width / 2, bar_width / 2)
                    painter.fillPath(glow, QColor(46, 204, 113, 40))

                painter.drawRoundedRect(rect, bar_width / 2, bar_width / 2)
        finally:
            painter.end()


class WhisperGUI(QMainWindow):
    update_text = Signal(str)
    add_newline = Signal()
    segment_finalized = Signal(str, float, float)

    def __init__(self) -> None:
        super().__init__()
        self.current_transcription: str = ""
        self.history_text: list[str] = []
        self.current_segment_start: float | None = None
        self.silence_threshold = 0.003
        self._latency_samples: list[float] = []
        self._ptt_active = False
        self.push_to_talk_enabled = False
        self.profile = "Custom"

        self.statusBar().showMessage("Application is starting...")
        logger.info("Starting Whisper Realtime Transcription v%s", __version__)

        self.init_ui()
        self.init_whisper()
        self.last_buffer_reset = time.time()
        self.last_audio_received = time.time()
        self.update_text.connect(self.update_display)
        self.add_newline.connect(self._add_newline)

        self.health_timer = QTimer()
        self.health_timer.timeout.connect(self.check_audio_health)
        self.health_timer.start(5000)

        self.autosave_dir = Path.home() / "whisper_realtime_autosave"
        self.autosave_dir.mkdir(parents=True, exist_ok=True)
        self.autosave_timer = QTimer()
        self.autosave_timer.timeout.connect(self._autosave_transcript)
        self.autosave_timer.start(60000)

    def init_ui(self) -> None:
        main_layout = QVBoxLayout()

        controls_frame = QFrame()
        controls_frame.setFrameStyle(QFrame.Panel | QFrame.Raised)
        controls_layout = QHBoxLayout()

        model_label = QLabel("Model:")
        self.model_combo = QComboBox()
        self.model_combo.addItems(["tiny", "base", "small", "medium", "large"])
        self.model_combo.currentTextChanged.connect(self.load_model)

        preset_label = QLabel("Preset:")
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(["Balanced", "Fast", "Accurate"])
        self.preset_combo.currentTextChanged.connect(self._on_preset_changed)

        self.record_button = QPushButton("Start Recording")
        self.record_button.clicked.connect(self.toggle_recording)

        device_label = QLabel("Mic:")
        self.device_combo = QComboBox()

        self.language_combo = QComboBox()
        self.language_combo.currentTextChanged.connect(self.load_language)
        self.supported_languages: dict[str, str | None] = {"Auto-detect": None}

        self.ptt_checkbox = QCheckBox("Push-to-talk (Space)")
        self.ptt_checkbox.toggled.connect(self._set_push_to_talk)

        self.profile_combo = QComboBox()
        self.profile_combo.addItems(["Custom", "Meeting", "Dictation", "Captions"])
        self.profile_combo.currentTextChanged.connect(self._apply_profile)

        controls_layout.addWidget(model_label)
        controls_layout.addWidget(self.model_combo)
        controls_layout.addWidget(preset_label)
        controls_layout.addWidget(self.preset_combo)
        controls_layout.addWidget(QLabel("Profile:"))
        controls_layout.addWidget(self.profile_combo)
        controls_layout.addWidget(self.record_button)
        controls_layout.addWidget(device_label)
        controls_layout.addWidget(self.device_combo)
        controls_layout.addWidget(self.language_combo)
        controls_layout.addWidget(self.ptt_checkbox)
        controls_frame.setLayout(controls_layout)

        self.text_display = QTextEdit()
        self.text_display.setReadOnly(True)
        self.text_display.setStyleSheet("QTextEdit { background-color: #2b2b2b; color: white; }")

        self.notes_edit = QTextEdit()
        self.notes_edit.setPlaceholderText("Notes (editable)...")

        buttons_layout = QHBoxLayout()
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self.clear_transcript)
        copy_btn = QPushButton("Copy")
        copy_btn.clicked.connect(self.copy_transcript)
        save_btn = QPushButton("Save...")
        save_btn.clicked.connect(self.save_transcript)
        open_autosave_btn = QPushButton("Open Autosaves")
        open_autosave_btn.clicked.connect(self.open_autosave_folder)

        buttons_layout.addWidget(clear_btn)
        buttons_layout.addWidget(copy_btn)
        buttons_layout.addWidget(save_btn)
        buttons_layout.addWidget(open_autosave_btn)

        self.waveform = WaveformWidget()

        main_layout.addWidget(controls_frame)
        main_layout.addWidget(self.waveform)
        main_layout.addWidget(self.text_display)
        main_layout.addLayout(buttons_layout)
        main_layout.addWidget(QLabel("Notes:"))
        main_layout.addWidget(self.notes_edit)

        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)

        self.setWindowTitle(f"Whisper Realtime Transcription v{__version__}")
        self.setGeometry(100, 100, 800, 600)

        self.metrics_label = QLabel("")
        self.statusBar().addPermanentWidget(self.metrics_label)

        # Shortcuts
        toggle_shortcut = QShortcut(QKeySequence("Ctrl+R"), self)
        toggle_shortcut.activated.connect(self.toggle_recording)
        copy_shortcut = QShortcut(QKeySequence("Ctrl+C"), self)
        copy_shortcut.activated.connect(self.copy_transcript)
        save_shortcut = QShortcut(QKeySequence("Ctrl+S"), self)
        save_shortcut.activated.connect(self.save_transcript)

    def init_whisper(self) -> None:
        self.recording = False
        self.audio_queue: "queue.Queue[np.ndarray]" = queue.Queue()
        self.sample_rate = 16000
        self.channels = 1
        self.blocksize = int(self.sample_rate * 0.3)
        self.model: WhisperForConditionalGeneration | None = None
        self.processor: WhisperProcessor | None = None
        self.process_thread: threading.Thread | None = None
        self.stable_tokens = None
        self.unstable_tokens = None
        self.eos_token = None

        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

        self.device = device

        self._load_settings()
        self._populate_devices()
        self.load_model()

    def _populate_devices(self) -> None:
        """Populate microphone devices into the combo box."""
        try:
            devices = sd.query_devices()
            input_devices = [
                (index, dev)
                for index, dev in enumerate(devices)
                if dev.get("max_input_channels", 0) > 0
            ]
            self.device_combo.clear()
            for index, dev in input_devices:
                label = f"{index}: {dev['name']}"
                self.device_combo.addItem(label, userData=index)

            if not input_devices:
                msg = "No input audio devices found."
                logger.warning(msg)
                self.statusBar().showMessage(msg)
                QMessageBox.warning(self, "Audio Device", msg)
        except Exception as exc:
            logger.error("Failed to query audio devices: %s", exc)
            self.statusBar().showMessage(f"Failed to query audio devices: {exc}")

    def load_model(self) -> None:
        model_key = self.model_combo.currentText()
        model_name = resolve_model_name(model_key)
        self.statusBar().showMessage(f"Loading model {model_name} on {self.device}...")
        logger.info("Loading model %s on %s", model_name, self.device)

        try:
            self.processor = WhisperProcessor.from_pretrained(model_name)
            self.model = WhisperForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
            ).to(self.device)

            self.stable_tokens = None
            self.unstable_tokens = None
            self.eos_token = None

            self.update_supported_languages()
            logger.info("Model %s loaded successfully", model_key)
            self.statusBar().showMessage(f"Loaded {model_key} model on {self.device}")
        except Exception as exc:
            logger.exception("Error loading model: %s", exc)
            self.statusBar().showMessage(f"Error loading model: {exc}")
            raise

    def process_audio(self) -> None:
        """Process audio data from the queue."""
        if self.model is None or self.processor is None:
            print("[WhisperGUI] Model not loaded. Please load the model first.")
            return

        audio_buffer = np.array([], dtype=np.float32)
        consecutive_errors = 0
        max_consecutive_errors = 10

        try:
            while self.recording and consecutive_errors < max_consecutive_errors:
                try:
                    queue_size = self.audio_queue.qsize()

                    if queue_size > 20:
                        chunks_to_read = min(5, queue_size // 4)
                    elif queue_size > 10:
                        chunks_to_read = 3
                    elif queue_size > 5:
                        chunks_to_read = 2
                    else:
                        chunks_to_read = 1

                    chunks_read = 0
                    for _ in range(chunks_to_read):
                        try:
                            audio_data = self.audio_queue.get(timeout=1.0)
                            audio_data = audio_data.flatten().astype(np.float32)
                            audio_buffer = np.concatenate([audio_buffer, audio_data])
                            chunks_read += 1
                            consecutive_errors = 0
                        except queue.Empty:
                            break

                    if chunks_read == 0:
                        continue

                    if queue_size > 15:
                        logger.info(
                            "Queue status: %s items, read %s chunks",
                            queue_size,
                            chunks_read,
                        )
                except Exception as exc:
                    consecutive_errors += 1
                    logger.warning(
                        "Error getting audio data (attempt %s): %s",
                        consecutive_errors,
                        exc,
                    )
                    if consecutive_errors >= max_consecutive_errors:
                        logger.error("Too many consecutive errors, stopping audio processing")
                        break
                    time.sleep(0.01)
                    continue

                max_buffer_size = self.sample_rate * 15
                current_time = time.time()
                buffer_reset_time = 15

                if current_time - self.last_buffer_reset > buffer_reset_time:
                    if self.current_transcription.strip():
                        end_time = datetime.fromtimestamp(current_time)
                        start_time = datetime.fromtimestamp(
                            self.current_segment_start or (current_time - buffer_reset_time),
                        )
                        timestamp = f"[{start_time.strftime('%H:%M:%S')}-{end_time.strftime('%H:%M:%S')}]"

                        self.history_text.append(
                            f"{timestamp} {self.current_transcription.strip()}",
                        )
                        self.segment_finalized.emit(
                            self.current_transcription.strip(),
                            start_time.timestamp(),
                            end_time.timestamp(),
                        )

                    self.current_transcription = ""
                    self.current_segment_start = current_time
                    self.last_buffer_reset = current_time
                    self.add_newline.emit()
                    audio_buffer = audio_data
                elif len(audio_buffer) > max_buffer_size:
                    audio_buffer = audio_buffer[-max_buffer_size:]

                try:
                    selected_language_name = self.language_combo.currentText()
                    language_code = self.supported_languages.get(selected_language_name)

                    processor_kwargs: dict[str, object] = {
                        "sampling_rate": self.sample_rate,
                        "return_tensors": "pt",
                    }
                    if language_code is not None:
                        processor_kwargs["language"] = language_code

                    inputs = self.processor(audio_buffer, **processor_kwargs)
                    input_features = inputs.input_features.to(self.device)

                    attention_mask = torch.ones_like(
                        input_features,
                        dtype=torch.long,
                        device=self.device,
                    )

                    preset = self.preset_combo.currentText()
                    if preset == "Fast":
                        max_new_tokens = 64
                        num_beams = 1
                    elif preset == "Accurate":
                        max_new_tokens = 196
                        num_beams = 4
                    else:
                        max_new_tokens = 128
                        num_beams = 1

                    recent = audio_buffer[-self.sample_rate :] if len(audio_buffer) > self.sample_rate else audio_buffer
                    if recent.size > 0 and float(np.mean(np.abs(recent))) < self.silence_threshold:
                        continue

                    start_infer = time.time()
                    generate_kwargs: dict[str, object] = {
                        "attention_mask": attention_mask,
                        "task": "transcribe",
                        "return_timestamps": False,
                        "max_new_tokens": max_new_tokens,
                        "num_beams": num_beams,
                        "do_sample": False,
                    }
                    if language_code is not None:
                        generate_kwargs["language"] = language_code

                    predicted_ids = self.model.generate(input_features, **generate_kwargs)
                    latency = time.time() - start_infer
                    self._latency_samples.append(latency)
                    if len(self._latency_samples) > 50:
                        self._latency_samples.pop(0)
                    avg_latency = sum(self._latency_samples) / len(self._latency_samples)
                    self.metrics_label.setText(
                        f"lat: {int(avg_latency * 1000)} ms | q: {queue_size}",
                    )

                    transcription = self.processor.batch_decode(
                        predicted_ids,
                        skip_special_tokens=True,
                    )[0]

                    self.current_transcription = transcription
                    self.update_text.emit(transcription)
                except Exception as exc:
                    logger.exception("Error in transcription: %s", exc)
                    traceback.print_exc()
                    continue
        except Exception as exc:
            logger.exception("Error in process_audio: %s", exc)
            traceback.print_exc()

    def toggle_recording(self) -> None:
        if not self.recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self) -> None:
        try:
            if not self.model:
                self.load_model()

            queue_size_before = self.audio_queue.qsize()
            if queue_size_before > 0:
                logger.info("Clearing %s old audio chunks from queue", queue_size_before)
                while not self.audio_queue.empty():
                    try:
                        self.audio_queue.get_nowait()
                    except queue.Empty:
                        break

            self.recording = True
            self.record_button.setText("Stop Recording")
            self.waveform.start_animation()

            self.process_thread = threading.Thread(target=self.process_audio, daemon=True)
            self.process_thread.start()

            try:
                device_index = self.device_combo.currentData()
                self.stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=self.channels,
                    callback=self.audio_callback,
                    blocksize=self.blocksize,
                    device=device_index,
                    dtype=np.float32,
                )
                self.stream.start()
                self.statusBar().showMessage("Recording started")
                logger.info("Audio stream started successfully on device %s", device_index)
            except Exception as exc:
                logger.exception("Error starting audio stream: %s", exc)
                self.recording = False
                self.record_button.setText("Start Recording")
                self.waveform.stop_animation()
                self.statusBar().showMessage(f"Failed to start recording: {exc}")
                QMessageBox.critical(self, "Audio Error", f"Failed to start recording:\n{exc}")
        except Exception as exc:
            logger.exception("Error in start_recording: %s", exc)
            self.recording = False
            self.record_button.setText("Start Recording")
            self.statusBar().showMessage(f"Recording failed: {exc}")

    def stop_recording(self) -> None:
        try:
            logger.info("Stopping recording...")
            self.recording = False
            self.record_button.setText("Start Recording")
            self.waveform.stop_animation()

            if hasattr(self, "stream") and self.stream:
                try:
                    if self.stream.active:
                        self.stream.stop()
                    self.stream.close()
                    logger.info("Audio stream stopped")
                except Exception as exc:
                    logger.warning("Error stopping audio stream: %s", exc)

            if (
                hasattr(self, "process_thread")
                and self.process_thread
                and self.process_thread.is_alive()
            ):
                try:
                    self.process_thread.join(timeout=3.0)
                    if self.process_thread.is_alive():
                        logger.warning("Processing thread did not stop within timeout")
                    else:
                        logger.info("Processing thread stopped")
                except Exception as exc:
                    logger.warning("Error stopping processing thread: %s", exc)

            while not self.audio_queue.empty():
                try:
                    self.audio_queue.get_nowait()
                except queue.Empty:
                    break

            self.statusBar().showMessage("Recording stopped")
            logger.info("Recording stopped successfully")
        except Exception as exc:
            logger.exception("Error in stop_recording: %s", exc)
            self.statusBar().showMessage(f"Error stopping recording: {exc}")

    def audio_callback(self, indata, _frames, _c_time, status) -> None:
        """Callback for audio input."""
        try:
            if status:
                logger.info("Audio status: %s", status)
                if status.input_underflow or status.input_overflow:
                    logger.warning("Audio input issue detected: %s", status)

            data = indata.copy()
            data[np.abs(data) < self.silence_threshold] = 0.0

            self.audio_queue.put_nowait(data)
            self.waveform.update_audio_data(data)
            self.last_audio_received = time.time()
        except Exception as exc:
            logger.exception("Error in audio callback: %s", exc)

    def merge_text(self, text1: str, text2: str) -> str:
        """
        Merge two texts intelligently, keeping the context and avoiding duplicates.
        """
        return merge_text(text1, text2)

    def clear_transcript(self) -> None:
        """Clear current and historical transcript text."""
        self.history_text.clear()
        self.current_transcription = ""
        self.current_segment_start = None
        self.text_display.clear()
        self.statusBar().showMessage("Transcript cleared")

    def copy_transcript(self) -> None:
        """Copy the full transcript to the clipboard."""
        text = self.text_display.toPlainText()
        if not text.strip():
            return
        QApplication.clipboard().setText(text)
        self.statusBar().showMessage("Transcript copied to clipboard")

    def save_transcript(self) -> None:
        """Save the full transcript to a text file."""
        text = self.text_display.toPlainText()
        if not text.strip():
            QMessageBox.information(self, "Save Transcript", "Nothing to save yet.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save Transcript",
            "transcript.txt",
            "Text Files (*.txt);;Markdown Files (*.md);;JSON Files (*.json);;All Files (*)",
        )
        if not filename:
            return
        try:
            path = Path(filename)
            ext = path.suffix.lower()
            if ext == ".md":
                content = self._build_markdown_export()
            elif ext == ".json":
                content = json.dumps(self._build_json_export(), indent=2, ensure_ascii=False)
            else:
                content = text

            path.write_text(content, encoding="utf-8")
            self.statusBar().showMessage(f"Transcript saved to {filename}")
        except Exception as exc:
            logger.exception("Failed to save transcript: %s", exc)
            QMessageBox.critical(self, "Save Error", f"Failed to save transcript:\n{exc}")

    def open_autosave_folder(self) -> None:
        """Open the autosave directory in the OS file browser."""
        folder = str(self.autosave_dir)
        try:
            if sys.platform.startswith("win"):
                os.startfile(folder)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", folder])
            else:
                subprocess.Popen(["xdg-open", folder])
        except Exception as exc:
            logger.exception("Failed to open autosave folder: %s", exc)
            QMessageBox.critical(self, "Open Autosaves", f"Failed to open folder:\n{exc}")

    def _collect_segments(self) -> list[dict]:
        segments: list[dict] = []
        for line in self.history_text:
            if not line.startswith("[") or "]" not in line:
                continue
            ts, text = line.split("]", 1)
            ts = ts.strip("[]")
            if "-" not in ts:
                continue
            start_str, end_str = ts.split("-", 1)
            segments.append(
                {
                    "start": start_str,
                    "end": end_str,
                    "text": text.strip(),
                },
            )

        if self.current_transcription.strip() and self.current_segment_start:
            start_time = datetime.fromtimestamp(self.current_segment_start)
            end_time = datetime.now()
            segments.append(
                {
                    "start": start_time.strftime("%H:%M:%S"),
                    "end": end_time.strftime("%H:%M:%S"),
                    "text": self.current_transcription.strip(),
                },
            )
        return segments

    def _build_markdown_export(self) -> str:
        segments = self._collect_segments()
        lines: list[str] = ["# Transcript", ""]
        for seg in segments:
            lines.append(f"## {seg['start']}–{seg['end']}")
            lines.append(seg["text"])
            lines.append("")

        notes = self.notes_edit.toPlainText().strip()
        if notes:
            lines.append("## Notes")
            lines.append("")
            lines.append(notes)
            lines.append("")

        return "\n".join(lines)

    def _build_json_export(self) -> dict:
        return {
            "segments": self._collect_segments(),
            "notes": self.notes_edit.toPlainText(),
        }

    def _autosave_transcript(self) -> None:
        """Periodically autosave transcript and notes for crash safety."""
        transcript = self.text_display.toPlainText().strip()
        notes = self.notes_edit.toPlainText().strip()
        if not transcript and not notes:
            return
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = self.autosave_dir / f"autosave-{ts}.txt"
        content_lines = [
            "Transcript:",
            transcript,
            "",
            "Notes:",
            notes,
        ]
        try:
            path.write_text("\n".join(content_lines), encoding="utf-8")
        except Exception as exc:
            logger.warning("Autosave failed: %s", exc)

    def _set_push_to_talk(self, enabled: bool) -> None:
        self.push_to_talk_enabled = enabled
        msg = "Push-to-talk enabled" if enabled else "Push-to-talk disabled"
        self.statusBar().showMessage(msg)

    def _add_newline(self) -> None:
        if len(self.text_display.toPlainText().strip()) > 0:
            self.text_display.append("")

    def update_display(self, text: str) -> None:
        display_text = ""
        if self.history_text:
            display_text = "\n".join(self.history_text) + "\n\n"

        if self.current_segment_start and text.strip():
            current_time = time.time()
            start_time = datetime.fromtimestamp(self.current_segment_start)
            end_time = datetime.fromtimestamp(current_time)
            timestamp = f"[{start_time.strftime('%H:%M:%S')}-{end_time.strftime('%H:%M:%S')}]"
            display_text += f"Current: {timestamp} {text}"
        else:
            display_text += f"Current: {text}"

        self.text_display.setPlainText(display_text)
        cursor = self.text_display.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.text_display.setTextCursor(cursor)

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if self.push_to_talk_enabled and event.key() == Qt.Key_Space and not self._ptt_active:
            self._ptt_active = True
            if not self.recording:
                self.start_recording()
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # type: ignore[override]
        if self.push_to_talk_enabled and event.key() == Qt.Key_Space and self._ptt_active:
            self._ptt_active = False
            if self.recording:
                self.stop_recording()
        super().keyReleaseEvent(event)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self.recording:
            self.stop_recording()

        if hasattr(self, "health_timer"):
            self.health_timer.stop()

        self._save_settings()
        logger.info("Application is closing...")
        event.accept()

    def update_supported_languages(self) -> None:
        """Update the language dropdown with supported languages from the current model."""
        if self.processor is None:
            return

        current_selection = self.language_combo.currentText()

        self.supported_languages = get_whisper_languages(self.processor)

        self.language_combo.clear()
        sorted_languages = sorted(self.supported_languages.keys())
        if "Auto-detect" in sorted_languages:
            sorted_languages.remove("Auto-detect")
            sorted_languages.insert(0, "Auto-detect")

        self.language_combo.addItems(sorted_languages)

        if current_selection in self.supported_languages:
            index = self.language_combo.findText(current_selection)
            if index >= 0:
                self.language_combo.setCurrentIndex(index)
        else:
            self.language_combo.setCurrentText("Auto-detect")

        self.statusBar().showMessage(
            f"Model supports {len(self.supported_languages) - 1} languages",
        )

    def load_language(self) -> None:
        """Handle language selection change."""
        selected_language_name = self.language_combo.currentText()
        language_code = self.supported_languages.get(selected_language_name)

        if language_code is None:
            self.statusBar().showMessage("Language set to Auto-detect")
        else:
            self.statusBar().showMessage(
                f"Language set to {selected_language_name} ({language_code})",
            )

        logger.info("Language selection changed to: %s (%s)", selected_language_name, language_code)

    def check_audio_health(self) -> None:
        """Check if audio system is working properly and restart if needed."""
        if not self.recording:
            return

        try:
            current_time = time.time()
            time_since_last_audio = current_time - self.last_audio_received
            queue_size = self.audio_queue.qsize()

            if queue_size > 50:
                logger.warning(
                    "Audio queue very large (%s items) - processing may be too slow",
                    queue_size,
                )
                self.statusBar().showMessage(f"Audio queue backlog: {queue_size} items")
            elif queue_size > 30:
                logger.info("Audio queue growing (%s items)", queue_size)
                self.statusBar().showMessage(f"Processing queue: {queue_size} items")
            elif queue_size < 3 and time_since_last_audio < 5.0:
                self.statusBar().showMessage(f"Recording - Queue: {queue_size}")

            if time_since_last_audio > 10.0:
                logger.warning(
                    "No audio received for %.1f seconds",
                    time_since_last_audio,
                )
                self.statusBar().showMessage("Audio connection lost, restarting...")
                self.restart_audio_stream()

            if hasattr(self, "stream") and self.stream and not self.stream.active:
                logger.warning("Audio stream is not active")
                self.restart_audio_stream()
        except Exception as exc:
            logger.exception("Error in audio health check: %s", exc)

    def restart_audio_stream(self) -> None:
        """Restart the audio stream without stopping the entire recording."""
        try:
            queue_size_before = self.audio_queue.qsize()
            logger.info(
                "Attempting to restart audio stream... (queue size: %s)",
                queue_size_before,
            )

            if hasattr(self, "stream") and self.stream:
                try:
                    self.stream.stop()
                    self.stream.close()
                except Exception:
                    pass

            logger.info(
                "Preserving %s audio chunks in queue during restart",
                queue_size_before,
            )

            self.stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                callback=self.audio_callback,
                blocksize=self.blocksize,
                device=self.device_combo.currentData(),
                dtype=np.float32,
            )
            self.stream.start()

            self.last_audio_received = time.time()

            logger.info("Audio stream restarted successfully")
            self.statusBar().showMessage("Audio stream restarted")
        except Exception as exc:
            logger.exception("Failed to restart audio stream: %s", exc)
            self.statusBar().showMessage(f"Failed to restart audio: {exc}")
            self.stop_recording()

    def _load_settings(self) -> None:
        """Load persisted user settings if available."""
        self._settings = {}
        if not CONFIG_PATH.exists():
            return
        try:
            self._settings = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to load settings file %s: %s", CONFIG_PATH, exc)
            self._settings = {}

        model = self._settings.get("model")
        if model and model in [self.model_combo.itemText(i) for i in range(self.model_combo.count())]:
            index = self.model_combo.findText(model)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)

        preset = self._settings.get("preset")
        if preset and preset in [self.preset_combo.itemText(i) for i in range(self.preset_combo.count())]:
            index = self.preset_combo.findText(preset)
            if index >= 0:
                self.preset_combo.setCurrentIndex(index)

        size = self._settings.get("window_size")
        if isinstance(size, dict):
            w = size.get("width")
            h = size.get("height")
            if isinstance(w, int) and isinstance(h, int):
                self.resize(w, h)

        profile = self._settings.get("profile")
        if profile and profile in [self.profile_combo.itemText(i) for i in range(self.profile_combo.count())]:
            index = self.profile_combo.findText(profile)
            if index >= 0:
                self.profile_combo.setCurrentIndex(index)

    def _save_settings(self) -> None:
        """Persist basic user preferences to disk."""
        try:
            settings = {
                "model": self.model_combo.currentText(),
                "preset": self.preset_combo.currentText(),
                "window_size": {
                    "width": self.width(),
                    "height": self.height(),
                },
                "device_index": self.device_combo.currentData(),
                "language": self.language_combo.currentText(),
                "profile": self.profile_combo.currentText(),
            }
            CONFIG_PATH.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("Failed to save settings to %s: %s", CONFIG_PATH, exc)

    def _apply_profile(self, profile_name: str) -> None:
        """Apply a high-level profile that tweaks model/preset/VAD."""
        self.profile = profile_name
        if profile_name == "Meeting":
            self.silence_threshold = 0.003
            self._set_combo_if_exists(self.model_combo, "small")
            self._set_combo_if_exists(self.preset_combo, "Balanced")
        elif profile_name == "Dictation":
            self.silence_threshold = 0.001
            self._set_combo_if_exists(self.model_combo, "base")
            self._set_combo_if_exists(self.preset_combo, "Accurate")
        elif profile_name == "Captions":
            self.silence_threshold = 0.005
            self._set_combo_if_exists(self.model_combo, "tiny")
            self._set_combo_if_exists(self.preset_combo, "Fast")
        self.statusBar().showMessage(f"Profile set to {profile_name}")

    def _set_combo_if_exists(self, combo: QComboBox, value: str) -> None:
        index = combo.findText(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    def _on_preset_changed(self, _text: str) -> None:
        """Mark profile as custom when user manually changes preset."""
        if self.profile_combo.currentText() != "Custom":
            self.profile_combo.setCurrentText("Custom")


def main() -> None:
    app = QApplication(sys.argv)
    window = WhisperGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

