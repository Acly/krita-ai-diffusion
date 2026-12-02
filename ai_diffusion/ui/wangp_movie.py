import json
import shutil
from collections import deque
from fractions import Fraction
from pathlib import Path
from time import monotonic

from PyQt5.QtCore import QObject, QProcess, Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices, QPixmap, QResizeEvent
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..backend.wangp import WanGPClient
from ..backend.wangp_audio import PreviewAudio
from ..backend.wangp_movie import MovieClip, ffmpeg_executable
from ..image import Image
from ..localization import translate as _


class MovieProject(QObject):
    changed = pyqtSignal()
    limit = 10

    def __init__(self):
        super().__init__()
        self.clips: list[MovieClip] = []
        self.merged: MovieClip | None = None
        self.client: WanGPClient | None = None
        self.installation = ""
        self.busy = False
        self.dialog: QDialog | None = None
        self.status = ""
        self.source: tuple[str, Image, str] | None = None
        self.draft: tuple[MovieClip, str, MovieClip | None] | None = None
        self.initial_prompt: str | None = None

    def set_busy(self, busy: bool):
        self.busy = busy
        self.changed.emit()

    def clear(self):
        self.clips.clear()
        self.merged = None
        self.client = None
        self.installation = ""
        self.status = ""
        self.draft = None
        self.initial_prompt = None

        self.changed.emit()

    def last_continuation(self):
        for clip in reversed(self.clips):
            if clip.continued_from:
                source = next(
                    (item for item in self.clips if item.media_id == clip.continued_from), None
                )
                if source is not None:
                    return source, clip
        return None

    def save_video(self, clip: MovieClip, source: MovieClip | None, retry: MovieClip | None):
        if retry is None:
            if source is not None:
                del self.clips[self.clips.index(source) + 1 :]
            self.clips.append(clip)
        else:
            self.clips[self.clips.index(retry)] = clip
        self.merged = None
        if source is not None:
            self.draft = (source, clip.prompt, clip)

    def can_continue(self, clip: MovieClip | None):
        return clip is not None and self.clips.index(clip) + 1 < self.limit


movie_project = MovieProject()


class FramePlayer(QWidget):
    def __init__(self, parent: QWidget, *, poster_only: bool = False):
        super().__init__(parent)
        self._poster_only = poster_only
        layout = QVBoxLayout(self)
        self.surface = QLabel(self)
        self.surface.setMinimumHeight(210)
        self.surface.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.surface.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.surface)
        self.timeline = QSlider(Qt.Orientation.Horizontal, self)
        self.timeline.setRange(0, 0)
        self.timeline.sliderPressed.connect(self._begin_seek)
        self.timeline.sliderReleased.connect(self._end_seek)
        self.timeline.valueChanged.connect(self._timeline_changed)
        layout.addWidget(self.timeline)

        controls = QHBoxLayout()
        self.play = QPushButton(_("Play"), self)
        self.play.clicked.connect(self._toggle)
        controls.addWidget(self.play)
        self.time_label = QLabel("0:00 / 0:00", self)
        controls.addWidget(self.time_label, 1)
        self.mute = QPushButton(_("Mute"), self)
        self.mute.setCheckable(True)
        self.mute.toggled.connect(self._set_volume)
        controls.addWidget(self.mute)
        self.volume = QSlider(Qt.Orientation.Horizontal, self)
        self.volume.setRange(0, 100)
        self.volume.setValue(80)
        self.volume.setMaximumWidth(105)
        self.volume.setToolTip(_("Volume"))
        self.volume.valueChanged.connect(self._set_volume)
        controls.addWidget(self.volume)
        layout.addLayout(controls)
        self.message = QLabel(self)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        for widget in (self.play, self.timeline, self.time_label, self.mute, self.volume):
            widget.setVisible(not poster_only)

        self._process = QProcess(self)
        self._process.setStandardInputFile(QProcess.nullDevice())
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.readyReadStandardError.connect(self._read_audio)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._error)
        self._probe = QProcess(self)
        self._probe.setStandardErrorFile(QProcess.nullDevice())
        self._probe.finished.connect(self._read_metadata)
        self._probe.errorOccurred.connect(lambda _: self._probe_failed())
        self._timer = QTimer(self)
        self._timer.setInterval(12)
        self._timer.timeout.connect(self._tick)
        self._scrub = QTimer(self)
        self._scrub.setSingleShot(True)
        self._scrub.timeout.connect(lambda: self._seek(self.timeline.sliderPosition(), False))
        self._buffer = bytearray()
        self._pcm = bytearray()
        self._frames: deque[tuple[float, bytes]] = deque()
        self._audio: PreviewAudio | None = None
        self._path: Path | None = None
        self._pixmap = QPixmap()
        self._duration = self._position = self._origin = 0.0
        self._picture_duration = 0.0
        self._poster_received = False
        self._clock = 0.0
        self._index = 0
        self._fps = 24.0
        self._has_audio = self._playing = self._poster = self._done = self._resume = False
        self._update_controls()

    def load(self, path: Path | None):
        self.stop()
        self._path = path
        self._duration = 0.0
        self._picture_duration = 0.0
        self._fps = 24.0
        self._has_audio = False
        self._pixmap = QPixmap()
        self.surface.clear()
        self.message.clear()
        self._update_controls()
        if path is None:
            return
        self._start(poster=True)
        if not self._poster_only:
            ffmpeg = ffmpeg_executable(movie_project.installation)
            sibling = Path(ffmpeg).with_name("ffprobe" + Path(ffmpeg).suffix) if ffmpeg else None
            probe = str(sibling) if sibling and sibling.is_file() else shutil.which("ffprobe")
            if probe:
                self._probe.start(
                    probe,
                    [
                        "-v",
                        "error",
                        "-show_entries",
                        "stream=codec_type,avg_frame_rate,duration:format=duration",
                        "-of",
                        "json",
                        str(path),
                    ],
                )
            else:
                self._probe_failed()

    def _read_metadata(self, code, exit_status):
        if exit_status != QProcess.ExitStatus.NormalExit:
            return
        try:
            if code:
                raise ValueError("ffprobe failed")
            data = json.loads(bytes(self._probe.readAllStandardOutput()))
            streams = data["streams"]
            video = next(stream for stream in streams if stream["codec_type"] == "video")
            self._duration = max(
                0.0, float(data.get("format", {}).get("duration") or video["duration"])
            )
            video_duration = video.get("duration")
            self._picture_duration = (
                float(video_duration) if video_duration not in (None, "N/A") else self._duration
            )
            fps = float(Fraction(video.get("avg_frame_rate", "24")))
            if fps > 0:
                self._fps = max(1.0, min(60.0, fps))
            self._has_audio = any(stream["codec_type"] == "audio" for stream in streams)
        except (ValueError, KeyError, StopIteration, ZeroDivisionError):
            self._probe_failed()
        self._update_controls()

    def _probe_failed(self):
        if self._path is not None:
            self.message.setText(_("Video metadata is unavailable."))

    @staticmethod
    def _stop_process(process: QProcess):
        if process.state() != QProcess.ProcessState.NotRunning:
            process.kill()
            process.waitForFinished(1000)

    def stop(self):
        self._scrub.stop()
        self._pause()
        self._stop_process(self._probe)
        self._position = 0.0
        self._resume = False
        self._update_controls()

    def _pause(self):
        self._playing = self._poster = False
        self._timer.stop()
        self._stop_process(self._process)
        self._close_audio()
        self._frames.clear()
        self._buffer.clear()
        self._pcm.clear()
        self._update_controls()

    def _toggle(self):
        if self._playing:
            self._pause()
        else:
            if self._duration and self._position >= self._duration - 0.02:
                self._position = 0.0
            self._start(poster=False)

    def _start(self, *, poster: bool, fallback_seek: float | None = None):
        self._pause()
        if self._path is None:
            return
        ffmpeg = ffmpeg_executable(movie_project.installation)
        if ffmpeg is None:
            self.message.setText(_("FFmpeg is required for video preview."))
            return
        self.message.clear()
        self._poster, self._playing = poster, not poster
        self._poster_received = False
        self._origin = self._position
        self._clock = 0.0
        self._done = False
        self._index = 0
        if not poster and self._has_audio:
            try:
                self._audio = PreviewAudio()
                self._set_volume()
            except (OSError, RuntimeError) as e:
                self._audio_failed(e)
        filters = r"scale=min(960\,iw):min(960\,ih):force_original_aspect_ratio=decrease"
        if not poster:
            filters = f"fps={self._fps},{filters}"
        seek = self._position
        if poster and self._picture_duration:
            seek = min(seek, max(0.0, self._picture_duration - 2 / self._fps))
        if fallback_seek is not None:
            seek = fallback_seek
        self._poster_seek = seek
        self._poster_retried = fallback_seek is not None
        arguments = [
            "-nostdin",
            "-v",
            "quiet",
            "-ss",
            str(seek),
            *([] if poster else ["-re"]),
            "-i",
            str(self._path),
            "-map",
            "0:V:0",
            "-an",
            "-vf",
            filters,
            *(["-frames:v", "1"] if poster else []),
            "-threads",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "3",
            "-flush_packets",
            "1",
            "pipe:1",
        ]
        if self._audio:
            arguments += [
                "-map",
                "0:a:0",
                "-vn",
                "-af",
                "aresample=async=1:first_pts=0",
                "-ar",
                str(PreviewAudio.rate),
                "-ac",
                "2",
                "-f",
                "s16le",
                "-flush_packets",
                "1",
                "pipe:2",
            ]
        self._process.start(ffmpeg, arguments)
        if not poster:
            self._timer.start()
        self._update_controls()

    def _read(self):
        data = bytes(self._process.readAllStandardOutput())
        if not (self._playing or self._poster):
            return
        self._buffer.extend(data)
        while (end := self._buffer.find(b"\xff\xd9")) >= 0:
            image = bytes(self._buffer[: end + 2])
            del self._buffer[: end + 2]
            if self._poster:
                self._poster_received = self._show_image(image) or self._poster_received
            else:
                self._frames.append((self._index / self._fps, image))
                self._index += 1

    def _read_audio(self):
        data = bytes(self._process.readAllStandardError())
        if not self._audio:
            return
        self._pcm.extend(data)
        size = len(self._pcm) // PreviewAudio.alignment * PreviewAudio.alignment
        if size:
            try:
                self._audio.write(bytes(self._pcm[:size]))
            except RuntimeError as e:
                self._audio_failed(e)
            del self._pcm[:size]

    def _tick(self):
        if not self._clock and (self._frames or self._index or self._done):
            self._clock = monotonic()
        if not self._clock:
            return
        elapsed = monotonic() - self._clock
        audio_pending = False
        if self._audio:
            try:
                audio_pending = self._audio.reap()
                audio_time = self._audio.position()
                if audio_pending or audio_time > 0 and not self._done:
                    elapsed = audio_time
                    self._clock = monotonic() - elapsed
            except RuntimeError as e:
                self._audio_failed(e)
        frame = None
        while self._frames and self._frames[0][0] <= elapsed + 0.015:
            _, frame = self._frames.popleft()
        if frame is not None:
            self._show_image(frame)
        self._position = min(self._origin + elapsed, self._duration or float("inf"))
        self._update_controls()
        if self._done and not self._frames and not audio_pending:
            self._position = self._duration or self._position
            self._pause()

    def _close_audio(self):
        if self._audio:
            audio, self._audio = self._audio, None
            try:
                audio.close()
            except RuntimeError:
                self.message.setText(_("Could not close the audio output."))

    def _audio_failed(self, error: Exception):
        self._close_audio()
        self.message.setText(_("Audio playback is unavailable.") + f" {error}")

    def _set_volume(self):
        self.mute.setText(_("Unmute") if self.mute.isChecked() else _("Mute"))
        if self._audio:
            try:
                self._audio.volume(0 if self.mute.isChecked() else self.volume.value())
            except RuntimeError as e:
                self._audio_failed(e)

    def _begin_seek(self):
        self._resume = self._playing
        self._pause()

    def _end_seek(self):
        self._scrub.stop()
        self._seek(self.timeline.sliderPosition(), self._resume)
        self._resume = False

    def _timeline_changed(self, value: int):
        if self.timeline.isSliderDown():
            self._set_time_label(value)
            self._scrub.start(120)
        elif value != round(self._position * 1000):
            self._seek(value, self._playing)

    def _seek(self, value: int, resume: bool):
        self._position = value / 1000
        self._start(poster=not resume)

    def _set_time_label(self, position: int):
        def display(ms: int):
            minutes, seconds = divmod(ms // 1000, 60)
            return f"{minutes}:{seconds:02d}"

        self.time_label.setText(f"{display(position)} / {display(round(self._duration * 1000))}")

    def _update_controls(self):
        self.play.setText(_("Pause") if self._playing else _("Play"))
        self.mute.setEnabled(self._has_audio)
        self.volume.setEnabled(self._has_audio)
        self.timeline.blockSignals(True)
        self.timeline.setMaximum(min(round(self._duration * 1000), 2**31 - 1))
        if not self.timeline.isSliderDown():
            self.timeline.setValue(min(round(self._position * 1000), 2**31 - 1))
        self.timeline.blockSignals(False)
        self._set_time_label(self.timeline.value())

    def _show_image(self, image: bytes):
        pixmap = QPixmap()
        if pixmap.loadFromData(image, "JPEG"):
            self._pixmap = pixmap
            self._fit_frame()
            return True
        return False

    def resizeEvent(self, a0: QResizeEvent | None):
        super().resizeEvent(a0)
        self._fit_frame()

    def _fit_frame(self):
        if not self._pixmap.isNull():
            self.surface.setPixmap(
                self._pixmap.scaled(
                    self.surface.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def _finished(self, code, exit_status):
        self._read()
        self._read_audio()
        if not (self._playing or self._poster):
            return
        if self._poster:
            self._poster = False
            if self._poster_received:
                return
            if not self._poster_retried and self._poster_seek > 0:
                self._start(poster=True, fallback_seek=max(0.0, self._poster_seek - 0.5))
            else:
                self.message.setText(_("Could not display a frame at this position."))
            return
        self._done = True
        if code or exit_status != QProcess.ExitStatus.NormalExit:
            self.message.setText(_("Could not play the WanGP video."))
            self._pause()

    def _error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._pause()
            self.message.setText(_("Could not start FFmpeg for video preview."))


class MoviePreview(QWidget):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.clips = QComboBox(self)
        self.clips.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        files = QHBoxLayout()
        files.addWidget(self.clips, 1)
        self.open_folder = QPushButton(_("Open Video Folder"), self)
        self.open_folder.setEnabled(False)
        self.open_folder.clicked.connect(self._open_folder)
        files.addWidget(self.open_folder)
        layout.addLayout(files)
        self.setMinimumWidth(280)
        self.message = QLabel(self)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self._path: Path | None = None
        self._player = None
        self._fallback: FramePlayer | None = None
        self._poster: FramePlayer | None = None
        try:
            from PyQt5.QtMultimedia import QMediaContent, QMediaPlayer
            from PyQt5.QtMultimediaWidgets import QVideoWidget
        except ImportError:
            self._fallback = FramePlayer(self)
            layout.addWidget(self._fallback)
        else:
            player = QMediaPlayer(self, QMediaPlayer.Flag.VideoSurface)
            surface = QVideoWidget(self)
            surface.setMinimumHeight(210)
            player.setVideoOutput(surface)
            self._stack = QStackedWidget(self)
            self._poster = FramePlayer(self._stack, poster_only=True)
            self._stack.addWidget(self._poster)
            self._stack.addWidget(surface)
            layout.addWidget(self._stack)
            controls = QHBoxLayout()
            play = QPushButton(_("Play"), self)
            position = QSlider(Qt.Orientation.Horizontal, self)
            position.setRange(0, 0)
            controls.addWidget(play)
            controls.addWidget(position, 1)
            mute = QPushButton(_("Mute"), self)
            mute.setCheckable(True)
            volume = QSlider(Qt.Orientation.Horizontal, self)
            volume.setRange(0, 100)
            volume.setValue(80)
            volume.setMaximumWidth(105)
            volume.setToolTip(_("Volume"))
            player.setVolume(volume.value())
            volume.valueChanged.connect(player.setVolume)
            mute.toggled.connect(player.setMuted)
            mute.toggled.connect(lambda muted: mute.setText(_("Unmute") if muted else _("Mute")))
            controls.addWidget(mute)
            controls.addWidget(volume)
            layout.addLayout(controls)
            play.clicked.connect(
                lambda: (
                    player.pause()
                    if player.state() == QMediaPlayer.State.PlayingState
                    else player.play()
                )
            )
            player.stateChanged.connect(
                lambda state: play.setText(
                    _("Pause") if state == QMediaPlayer.State.PlayingState else _("Play")
                )
            )
            player.stateChanged.connect(
                lambda state: (
                    self._stack.setCurrentIndex(1)
                    if state == QMediaPlayer.State.PlayingState
                    else None
                )
            )
            player.durationChanged.connect(
                lambda duration: position.setMaximum(min(duration, 2**31 - 1))
            )
            player.positionChanged.connect(lambda value: position.setValue(min(value, 2**31 - 1)))
            position.sliderMoved.connect(player.setPosition)
            player.error.connect(lambda _error: self.message.setText(player.errorString()))
            self._player = player
            self._media_content = QMediaContent
        self.clips.currentIndexChanged.connect(self._select)
        self.hide()

    def selected_clip(self):
        index = self.clips.currentIndex()
        return movie_project.clips[index] if 0 <= index < len(movie_project.clips) else None

    def refresh(self):
        project = movie_project
        paths = [clip.path for clip in project.clips]
        if project.merged:
            paths.append(project.merged.path)
        old_paths = [self.clips.itemData(i) for i in range(self.clips.count())]
        if old_paths == paths:
            return
        selected = len(paths) - 1
        if len(old_paths) == len(paths):
            selected = next(i for i, (old, new) in enumerate(zip(old_paths, paths)) if old != new)
        self.clips.blockSignals(True)
        self.clips.clear()
        for index, clip in enumerate(project.clips, 1):
            self.clips.addItem(_("Clip {index}", index=index), clip.path)
            self.clips.setItemData(index - 1, clip.path.name, Qt.ItemDataRole.ToolTipRole)
        if project.merged:
            self.clips.addItem(_("Merged video"), project.merged.path)
        self.clips.setCurrentIndex(selected)
        self.clips.blockSignals(False)
        self._select()
        self.setVisible(bool(paths))

    def _select(self):
        self._path = self.clips.currentData()
        self.clips.setToolTip(self._path.name if self._path else "")
        self.open_folder.setEnabled(self._path is not None)
        self.message.clear()
        if self._fallback is not None:
            self._fallback.load(self._path)
        if self._poster is not None:
            self._stack.setCurrentIndex(0)
            self._poster.load(self._path)
        if self._player is not None:
            self._player.stop()
            media = (
                self._media_content(QUrl.fromLocalFile(str(self._path)))
                if self._path
                else self._media_content()
            )
            self._player.setMedia(media)

    def _open_folder(self):
        if self._path is not None:
            folder = self._path.parent
            if not folder.is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
                self.message.setText(_("Could not open the video folder."))

    def stop(self):
        if self._poster is not None:
            self._poster.stop()
        if self._fallback is not None:
            self._fallback.stop()
        if self._player is not None:
            self._player.stop()
