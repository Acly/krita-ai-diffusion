from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, cast

from krita import Krita
from PyQt5.QtCore import QEvent, QMetaObject, QSize, Qt, QTimer, QUrl, pyqtSignal, pyqtSlot
from PyQt5.QtGui import (
    QCloseEvent,
    QColor,
    QDesktopServices,
    QFontMetrics,
    QGuiApplication,
    QIcon,
    QKeyEvent,
    QMouseEvent,
    QPaintDevice,
    QPainter,
    QPaintEvent,
    QPalette,
    QShowEvent,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
)
from PyQt5.QtWidgets import (
    QAction,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollBar,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOption,
    QToolButton,
    QWidget,
    QWidgetAction,
)

from ..backend.client import resolve_arch
from ..backend.resources import Arch
from ..backend.workflow import apply_strength, snap_to_percent
from ..localization import translate as _
from ..model.jobs import JobKind, JobState
from ..model.model import (
    DocumentModel,
    Error,
    ErrorKind,
    ProgressKind,
    QueueMode,
    SamplingQuality,
    Workspace,
    no_error,
)
from ..model.properties import Bind, Binding, bind, bind_combo
from ..model.root import root
from ..settings import Settings, settings
from ..style import Style, Styles
from ..text import (
    char16_index_to_str_index,
    char16_len,
    edit_attention,
    pattern_comment,
    pattern_layer,
    pattern_lora,
    pattern_seq_combined,
    pattern_weight_expr,
    pattern_wildcard,
    select_on_cursor_pos,
    str_index_to_char16_index,
)
from ..util import ensure
from ..wildcards import WildcardLibrary
from . import actions, theme
from .autocomplete import PromptAutoComplete
from .theme import SignalBlocker

if TYPE_CHECKING:
    from .style_picker import StylePickerDialog


def wildcard_combination_count(model: DocumentModel) -> int:
    """Number of sequential wildcard combinations in the active prompt (0 if none), capped at 1000."""
    prompt = model.regions.active_or_root.positive
    matches = list(pattern_seq_combined.finditer(prompt))
    if not matches:
        return 0
    library = WildcardLibrary.instance()
    product = 1
    for match in matches:
        if match.group(1) is not None:
            count = len(match.group(1).split("|"))
        else:
            count = len(library.get(match.group(2)) or [])
        product *= max(1, count)
    return min(product, 1000)


class SeedSpinBox(QDoubleSpinBox):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setDecimals(0)
        self.setRange(0, 2**32 - 1)

    @pyqtSlot()
    def update_seed(self):
        # Read the full seed from the model because the signal carries a signed int.
        self.setValue(cast(DocumentModel, self.sender()).seed)


class QueuePopup(QMenu):
    _model: DocumentModel
    _connections: list[QMetaObject.Connection]

    def __init__(self, supports_batch=True, parent: QWidget | None = None):
        super().__init__(parent)
        self._connections = []

        palette = self.palette()
        self.setObjectName("QueuePopup")
        self.setStyleSheet(
            f"""
            QWidget#QueuePopup {{
                background-color: {palette.window().color().name()}; 
                border: 1px solid {palette.dark().color().name()};
            }}"""
        )

        self._layout = QGridLayout()
        self.setLayout(self._layout)

        counts_label = QLabel(_("Jobs"), self)
        counts_layout = QHBoxLayout()
        counts_layout.setContentsMargins(0, 0, 0, 0)
        counts_layout.addWidget(QLabel(_("Document:"), self))
        self._counts_document = QLabel("0", self)
        self._counts_document.setStyleSheet(f"color: {theme.highlight}; font-weight: bold;")
        counts_layout.addWidget(self._counts_document)
        counts_layout.addWidget(QLabel(_("Total:"), self))
        counts_layout.addSpacing(4)
        self._counts_total = QLabel("0", self)
        self._counts_total.setStyleSheet(f"color: {theme.highlight}; font-weight: bold;")
        counts_layout.addWidget(self._counts_total)
        counts_layout.addStretch()
        self._layout.addWidget(counts_label, 0, 0)
        self._layout.addLayout(counts_layout, 0, 1)

        batch_label = QLabel(_("Batches"), self)
        batch_label.setVisible(supports_batch)
        self._layout.addWidget(batch_label, 1, 0)
        batch_layout = QHBoxLayout()
        self._batch_slider = QSlider(Qt.Orientation.Horizontal, self)
        self._batch_slider.setMinimum(1)
        self._batch_slider.setMaximum(1000)
        self._batch_slider.setSingleStep(1)
        self._batch_slider.setPageStep(10)
        self._batch_slider.setVisible(supports_batch)
        self._batch_slider.setToolTip(_("Number of jobs to enqueue at once"))
        self._batch_spinbox = QSpinBox(self)
        self._batch_spinbox.setMinimum(1)
        self._batch_spinbox.setMaximum(1000)
        self._batch_spinbox.setFixedWidth(52)
        self._batch_spinbox.setVisible(supports_batch)
        self._batch_spinbox.setToolTip(_("Number of jobs to enqueue at once"))
        self._batch_combo_button = QToolButton(self)
        self._batch_combo_button.setIcon(theme.icon("combinations"))
        self._batch_combo_button.setToolTip(
            _("Set batch count to the number of sequential wildcard combinations in the prompt")
        )
        self._batch_combo_button.setVisible(supports_batch)
        self._batch_combo_button.clicked.connect(self._set_batch_from_combinations)
        batch_layout.addWidget(self._batch_slider)
        batch_layout.addWidget(self._batch_spinbox)
        batch_layout.addWidget(self._batch_combo_button)
        self._layout.addLayout(batch_layout, 1, 1)

        self._seed_label = QLabel(_("Seed"), self)
        self._layout.addWidget(self._seed_label, 2, 0)
        self._seed_input = SeedSpinBox(self)
        self._seed_check = QCheckBox(self)
        self._seed_check.setText(_("Fixed"))
        self._seed_input.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._seed_input.setToolTip(
            _(
                "The seed controls the random part of the output. A fixed seed value will always produce the same result for the same inputs."
            )
        )
        self._seed_increment_check = QCheckBox(self)
        self._seed_increment_check.setText(_("Increment"))
        self._seed_increment_check.setToolTip(
            _(
                "Increment the seed by one after each generation, producing a sequence of consecutive seeds instead of a random or fixed one."
            )
        )
        self._randomize_seed = QToolButton(self)
        self._randomize_seed.setIcon(theme.icon("random"))
        seed_layout = QHBoxLayout()
        seed_layout.addWidget(self._seed_check)
        seed_layout.addWidget(self._seed_increment_check)
        seed_layout.addWidget(self._seed_input)
        seed_layout.addWidget(self._randomize_seed)
        self._layout.addLayout(seed_layout, 2, 1)

        resolution_multiplier_label = QLabel(_("Resolution"), self)
        self._resolution_multiplier_slider = QSlider(Qt.Orientation.Horizontal, self)
        self._resolution_multiplier_slider.setRange(3, 15)
        self._resolution_multiplier_slider.setValue(10)
        self._resolution_multiplier_slider.setSingleStep(1)
        self._resolution_multiplier_slider.setPageStep(1)
        self._resolution_multiplier_slider.setToolTip(Settings._resolution_multiplier.desc)
        self._resolution_multiplier_slider.valueChanged.connect(self._set_resolution_multiplier)
        self._resolution_multiplier_display = QLabel("1.0 x", self)
        self._resolution_multiplier_display.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._resolution_multiplier_display.setMinimumWidth(20)
        resolution_multiplier_layout = QHBoxLayout()
        resolution_multiplier_layout.addWidget(self._resolution_multiplier_slider)
        resolution_multiplier_layout.addWidget(self._resolution_multiplier_display)
        self._layout.addWidget(resolution_multiplier_label, 3, 0)
        self._layout.addLayout(resolution_multiplier_layout, 3, 1)

        self._live_resolution_label = QLabel(_("Live Resolution"), self)
        self._live_resolution_slider = QSlider(Qt.Orientation.Horizontal, self)
        self._live_resolution_slider.setRange(4, 8)
        self._live_resolution_slider.setToolTip(Settings._krea2_live_resolution.desc)
        self._live_resolution_slider.valueChanged.connect(self._set_live_resolution)
        self._live_resolution_display = QLabel(self)
        self._live_resolution_display.setAlignment(Qt.AlignmentFlag.AlignRight)
        live_resolution_layout = QHBoxLayout()
        live_resolution_layout.addWidget(self._live_resolution_slider)
        live_resolution_layout.addWidget(self._live_resolution_display)
        self._layout.addWidget(self._live_resolution_label, 4, 0)
        self._layout.addLayout(live_resolution_layout, 4, 1)

        enqueue_label = QLabel(_("Enqueue"), self)
        self._queue_mode_combo = QComboBox(self)
        self._queue_mode_combo.addItem(_("at the Back"), QueueMode.back)
        self._queue_mode_combo.addItem(_("in Front (new jobs first)"), QueueMode.front)
        self._queue_mode_combo.addItem(_("Replace Queue"), QueueMode.replace)
        self._layout.addWidget(enqueue_label, 5, 0)
        self._layout.addWidget(self._queue_mode_combo, 5, 1)

        cancel_label = QLabel(_("Cancel"), self)
        self._layout.addWidget(cancel_label, 6, 0)
        self._cancel_active = self._create_cancel_button(_("Active"), actions.cancel_active)
        self._cancel_queued = self._create_cancel_button(_("Queued"), actions.cancel_queued)
        self._cancel_all = self._create_cancel_button(_("All"), actions.cancel_all)
        cancel_layout = QHBoxLayout()
        cancel_layout.addWidget(self._cancel_active)
        cancel_layout.addWidget(self._cancel_queued)
        cancel_layout.addWidget(self._cancel_all)
        self._layout.addLayout(cancel_layout, 6, 1)

        memory_label = QLabel(_("Memory"), self)
        self._unload_models = QToolButton(self)
        self._unload_models.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._unload_models.setText(_("Unload Models"))
        self._unload_models.setIcon(theme.icon("discard"))
        self._unload_models.setToolTip(
            _(
                "Unload all models from VRAM and RAM on the ComfyUI server."
                " A running generation finishes first, the next one loads its models again."
            )
        )
        self._unload_models.clicked.connect(self._free_memory)
        self._vram_bar = QProgressBar(self)
        self._vram_bar.setRange(0, 1000)
        self._vram_bar.setTextVisible(True)
        self._vram_bar.setFixedHeight(self._unload_models.sizeHint().height())
        self._vram_bar.setToolTip(
            _("GPU memory in use on the ComfyUI server (includes other applications)")
        )
        self._update_vram(None)
        root.connection.vram_changed.connect(self._update_vram)
        unload_layout = QHBoxLayout()
        unload_layout.addWidget(self._vram_bar, 1)
        unload_layout.addWidget(self._unload_models)
        self._layout.addWidget(memory_label, 7, 0)
        self._layout.addLayout(unload_layout, 7, 1)

        self.model = root.active_model

    def _update_seed_input_enabled(self, *_args):
        enabled = self._model.fixed_seed or self._model.seed_increment
        self._seed_input.setEnabled(enabled)
        self._randomize_seed.setEnabled(enabled)
        live = self._model.live_generation.is_active
        self._seed_check.setEnabled(not live)
        self._seed_increment_check.setEnabled(not live)

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model: DocumentModel):
        Binding.disconnect_all(self._connections)
        self._model = model
        self._update_seed_input_enabled()
        self._seed_input.setValue(model.seed)
        self._batch_spinbox.setValue(model.batch_count)
        self._connections = [
            bind(model, "batch_count", self._batch_slider, "value"),
            model.batch_count_changed.connect(self._batch_spinbox.setValue),
            self._batch_spinbox.valueChanged.connect(self._batch_slider.setValue),
            self._batch_slider.valueChanged.connect(self._batch_spinbox.setValue),
            model.seed_changed.connect(self._seed_input.update_seed),
            self._seed_input.valueChanged.connect(lambda v: setattr(self._model, "seed", int(v))),
            bind(model, "fixed_seed", self._seed_check, "checked", Bind.one_way),
            self._seed_check.toggled.connect(lambda v: setattr(self._model, "fixed_seed", v)),
            bind(model, "seed_increment", self._seed_increment_check, "checked", Bind.one_way),
            self._seed_increment_check.toggled.connect(
                lambda v: setattr(self._model, "seed_increment", v)
            ),
            model.fixed_seed_changed.connect(self._update_seed_input_enabled),
            model.seed_increment_changed.connect(self._update_seed_input_enabled),
            model.live_generation.is_active_changed.connect(self._update_seed_input_enabled),
            self._randomize_seed.clicked.connect(model.generate_seed),
            model.resolution_multiplier_changed.connect(self._update_resolution_multiplier),
            model.style_changed.connect(self._update_live_resolution),
            model.edit_mode_changed.connect(self._update_live_resolution),
            model.workspace_changed.connect(self._update_live_resolution),
            bind_combo(model, "queue_mode", self._queue_mode_combo),
            model.jobs.count_changed.connect(self._update_job_count),
        ]
        self._update_resolution_multiplier()
        self._update_live_resolution()
        self._update_job_count()

    def _create_cancel_button(self, name: str, action: Callable[[], None]):
        button = QToolButton(self)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setText(name)
        button.setIcon(theme.icon("cancel"))
        button.setEnabled(False)
        button.clicked.connect(action)
        return button

    def _update_job_count(self):
        has_active = self._model.jobs.any_executing()
        n_queued = self._model.jobs.count(JobState.queued)
        n_total = sum(m.jobs.count(JobState.queued) for m in root.models)
        self._counts_document.setText(str(n_queued + (1 if has_active else 0)))
        self._counts_total.setText(str(n_total + (1 if has_active else 0)))
        self._cancel_active.setEnabled(has_active)
        self._cancel_queued.setEnabled(n_queued > 0)
        self._cancel_all.setEnabled(has_active or n_queued > 0)

    def _free_memory(self):
        root.connection.free_memory()
        QTimer.singleShot(1000, root.connection.update_vram)

    def _update_vram(self, usage: tuple[int, int] | None):
        if usage is None:
            self._vram_bar.setValue(0)
            self._vram_bar.setFormat(_("VRAM: unknown"))
            return
        used, total = usage
        gb = 1024**3
        self._vram_bar.setValue(round(used / total * 1000))
        self._vram_bar.setFormat(f"VRAM {used / gb:.1f} / {total / gb:.1f} GB")

    def showEvent(self, a0: QShowEvent | None) -> None:
        self._update_live_resolution()
        super().showEvent(a0)
        root.connection.update_vram()

    def _update_resolution_multiplier(self):
        multiplier = self.model.resolution_multiplier
        slider_value = round(multiplier * 10)
        with SignalBlocker(self._resolution_multiplier_slider):
            self._resolution_multiplier_slider.setValue(slider_value)
        self._resolution_multiplier_display.setText(f"{multiplier:.1f} x")

    def _set_resolution_multiplier(self, value: int):
        self.model.resolution_multiplier = value / 10

    def _live_resolution_setting(self):
        if self.model:
            return {
                Arch.krea2: "krea2_live_resolution",
                Arch.minimax_h3_image: "h3_live_resolution",
            }.get(self.model.arch)

    def _update_live_resolution(self):
        key = self._live_resolution_setting()
        for widget in (
            self._live_resolution_label,
            self._live_resolution_slider,
            self._live_resolution_display,
        ):
            widget.setVisible(key is not None)
        if key:
            size = getattr(settings, key)
            with SignalBlocker(self._live_resolution_slider):
                self._live_resolution_slider.setValue(size // 128)
            self._live_resolution_display.setText(f"{size} px")

    def _set_live_resolution(self, value: int):
        if key := self._live_resolution_setting():
            size = value * 128
            setattr(settings, key, size)
            settings.save()
            self._live_resolution_display.setText(f"{size} px")

    def _set_batch_from_combinations(self):
        if count := wildcard_combination_count(self._model):
            self._model.batch_count = count

    def closeEvent(self, a0: QCloseEvent | None) -> None:
        if parent := cast(QWidget, self.parent()):
            parent.close()
        return super().closeEvent(a0)


class QueueButton(QToolButton):
    def __init__(self, supports_batch=True, parent: QWidget | None = None):
        super().__init__(parent)
        self._model = root.active_model

        self._popup = QueuePopup(supports_batch)
        popup_action = QWidgetAction(self)
        popup_action.setDefaultWidget(self._popup)
        self.addAction(popup_action)

        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._vram_color = QColor(125, 125, 125, 160)
        root.connection.vram_changed.connect(self._update_vram_indicator)
        self._vram_timer = QTimer(self)
        self._vram_timer.setInterval(2000)
        self._vram_timer.timeout.connect(root.connection.update_vram)
        self._connect_model()

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model: DocumentModel):
        if self._model != model:
            Binding.disconnect_all(self._connections)
            self._model = model
            self._popup.model = model
            self._connect_model()

    def _connect_model(self):
        self._connections = [
            self._model.jobs.count_changed.connect(self._update),
            self._model.progress_kind_changed.connect(self._update),
        ]
        self._update()

    def _update(self):
        count = self._model.jobs.count(JobState.queued)
        queued_msg = _("{count} jobs queued.", count=count)
        cancel_msg = _("Click to cancel.")

        if self._model.progress_kind is ProgressKind.upload:
            self.setIcon(theme.icon("queue-upload"))
            self.setToolTip(_("Uploading models.") + f" {queued_msg} {cancel_msg}")
            count += 1
        elif self._model.jobs.any_executing():
            self.setIcon(theme.icon("queue-active"))
            if count > 0:
                self.setToolTip(_("Generating image.") + f" {queued_msg} {cancel_msg}")
            else:
                self.setToolTip(_("Generating image.") + f" {cancel_msg}")
            count += 1
        elif count > 0:
            self.setIcon(theme.icon("queue-waiting"))
            self.setToolTip(f"{queued_msg} {cancel_msg}")
        else:
            self.setIcon(theme.icon("queue-inactive"))
            self.setToolTip(_("Idle."))

        self.setText(f"{count} ")

    def sizeHint(self) -> QSize:
        original = super().sizeHint()
        width = original.height() * 0.75 + self.fontMetrics().width(" 99 ") + 31
        return QSize(int(width), original.height())

    def _update_vram_indicator(self, usage: tuple[int, int] | None):
        ratio = usage[0] / usage[1] if usage is not None and usage[1] > 0 else 0
        if ratio > 0.85:
            color = QColor(192, 101, 101, 180)
        elif ratio > 0.10:
            color = QColor(108, 165, 119, 180)
        else:
            color = QColor(125, 125, 125, 160)
        if color != self._vram_color:
            self._vram_color = color
            self.update()

    def showEvent(self, a0):
        super().showEvent(a0)
        root.connection.update_vram()
        self._vram_timer.start()

    def hideEvent(self, a0):
        self._vram_timer.stop()
        super().hideEvent(a0)

    def paintEvent(self, a0):
        _paint_tool_drop_down(self, self.text())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._vram_color)
        painter.drawEllipse(self.width() - 25, (self.height() - 6) // 2, 6, 6)
        painter.end()


class StyleSelectWidget(QWidget):
    value_changed = pyqtSignal(Style)
    quality_changed = pyqtSignal(SamplingQuality)

    def __init__(self, parent: QWidget | None, show_quality=False):
        super().__init__(parent)
        self._value = Styles.list().default
        self._picker: StylePickerDialog | None = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        self._button = QPushButton(self)
        self._button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._button.clicked.connect(self.open_picker)
        self._update_button()
        layout.addWidget(self._button, 3)

        if show_quality:
            self._quality_combo = QComboBox(self)
            self._quality_combo.addItem(_("Fast"), SamplingQuality.fast.value)
            self._quality_combo.addItem(_("Quality"), SamplingQuality.quality.value)
            self._quality_combo.currentIndexChanged.connect(self.change_quality)
            layout.addWidget(self._quality_combo, 1)

        settings_btn = QToolButton(self)
        settings_btn.setIcon(theme.icon("settings"))
        settings_btn.setAutoRaise(True)
        settings_btn.clicked.connect(self.show_settings)
        layout.addWidget(settings_btn)

        Styles.list().name_changed.connect(self._update_button)
        root.connection.state_changed.connect(self._update_button)

    def _update_button(self):
        client = root.connection.client_if_connected
        icon = theme.checkpoint_icon(resolve_arch(self._value, client))
        self._button.setIcon(icon)
        width = max(40, self._button.width() - self._button.iconSize().width() - 24)
        self._button.setText(
            self._button.fontMetrics().elidedText(
                self._value.name, Qt.TextElideMode.ElideRight, width
            )
        )
        self._button.setToolTip(self._value.name)

    def resizeEvent(self, a0):
        super().resizeEvent(a0)
        self._update_button()

    def open_picker(self):
        from .style_picker import StylePickerDialog

        if self._picker is None:
            self._picker = StylePickerDialog(self._value, parent=self)
            self._picker.style_selected.connect(self._on_style_picked)
        else:
            self._picker.set_current(self._value)
        self._picker.show()
        self._picker.raise_()
        self._picker.activateWindow()

    def _on_style_picked(self, style: Style):
        if style != self._value:
            self._value = style
            self._update_button()
            self.value_changed.emit(style)

    def change_quality(self):
        quality = SamplingQuality(self._quality_combo.currentData())
        self.quality_changed.emit(quality)

    def show_settings(self):
        from .settings import SettingsDialog

        SettingsDialog.instance().show(self._value)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, style: Style):
        if style != self._value:
            self._value = style
            self._update_button()


class PromptHighlighter(QSyntaxHighlighter):
    def __init__(self, parent):
        super().__init__(parent)

        self._comment_fmt = QTextCharFormat()
        self._comment_fmt.setForeground(QColor(theme.grey))
        self._comment_fmt.setFontItalic(True)

        self._weight_fmt = QTextCharFormat()
        self._weight_fmt.setForeground(QColor(theme.red))

        self._keyword_fmt = QTextCharFormat()
        self._keyword_fmt.setForeground(QColor(theme.strong_highlight))

        self._seq_wildcard_fmt = QTextCharFormat()
        self._seq_wildcard_fmt.setForeground(QColor(theme.red))

        self._grey_fmt = QTextCharFormat()
        self._grey_fmt.setForeground(QColor(theme.grey))

    def highlightBlock(self, text: str | None):
        if text is None:
            return
        comment_start = len(text)
        m = pattern_comment.search(text)
        if m:
            comment_start = m.start()
            self.setFormat(m.start(), m.end() - m.start(), self._comment_fmt)

        for m in pattern_weight_expr.finditer(text):
            if m.start(1) < comment_start:
                self.setFormat(m.start(), 1, self._grey_fmt)
                self.setFormat(m.start(1), m.end(1) - m.start(1), self._weight_fmt)
                self.setFormat(m.end(1), 1, self._grey_fmt)

        for m in pattern_lora.finditer(text):
            if m.start() < comment_start:
                # keyword "lora" starts at m.start()+1 (after '<'), length 4
                self.setFormat(m.start(), 1, self._grey_fmt)
                self.setFormat(m.start() + 1, 4, self._keyword_fmt)
                self.setFormat(m.end(1), 1, self._grey_fmt)
                if m.group(2):
                    self.setFormat(m.start(2), m.end(2) - m.start(2), self._weight_fmt)
                    self.setFormat(m.end(2), 1, self._grey_fmt)

        for m in pattern_layer.finditer(text):
            if m.start() < comment_start:
                # keyword "layer" starts at m.start()+1 (after '<'), length 5
                self.setFormat(m.start(), 1, self._grey_fmt)
                self.setFormat(m.start() + 1, 5, self._keyword_fmt)
                self.setFormat(m.end(1), 1, self._grey_fmt)

        for m in pattern_wildcard.finditer(text):
            if m.start() < comment_start:
                wildcard_text = m.group(0)
                wildcard_start = m.start()
                self.setFormat(wildcard_start, 1, self._keyword_fmt)
                for i, char in enumerate(wildcard_text):
                    if char == "|":
                        self.setFormat(wildcard_start + i, 1, self._keyword_fmt)
                self.setFormat(wildcard_start + len(wildcard_text) - 1, 1, self._keyword_fmt)

        # sequential wildcard [[...]] spans multiple lines — mark opening/closing brackets only
        if "[[" in text:
            m_start = text.find("[[")
            if m_start < comment_start:
                self.setFormat(m_start, 2, self._seq_wildcard_fmt)
        if "]]" in text:
            m_end = text.rfind("]]")
            if m_end < comment_start:
                self.setFormat(m_end, 2, self._seq_wildcard_fmt)


class ResizeHandle(QWidget):
    """A small resize handle that appears at the bottom of the prompt widget."""

    handle_dragged = pyqtSignal(int)

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setFixedSize(22, 8)
        self._dragging = False

    def mousePressEvent(self, a0: QMouseEvent | None) -> None:
        if ensure(a0).button() == Qt.MouseButton.LeftButton:
            self._dragging = True

    def mouseReleaseEvent(self, a0: QMouseEvent | None) -> None:
        self._dragging = False

    def mouseMoveEvent(self, a0: QMouseEvent | None) -> None:
        if not self._dragging:
            return
        y_pos = self.mapToParent(ensure(a0).pos()).y()
        self.handle_dragged.emit(y_pos)

    def paintEvent(self, a0: QPaintEvent | None) -> None:
        if not self.isVisible():
            return
        painter = QPainter(self)
        painter.setPen(self.palette().color(QPalette.ColorRole.PlaceholderText).lighter(100))
        painter.setBrush(painter.pen().color())
        w, h = self.width(), self.height()
        for i, x in enumerate(range(2, w - 1, 3)):
            y = 2 * h // 3 if i % 2 == 0 else h // 3
            painter.drawEllipse(x - 1, y - 1, 2, 2)


class TextPromptWidget(QPlainTextEdit):
    activated = pyqtSignal()
    text_changed = pyqtSignal(str)
    handle_dragged = pyqtSignal(int)

    def __init__(self, line_count=2, is_negative=False, parent=None):
        super().__init__(parent)
        self._line_count = line_count
        self._is_negative = is_negative

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTabChangesFocus(True)
        self.setFrameStyle(QFrame.Shape.NoFrame)

        self._completer = PromptAutoComplete(self)
        self.textChanged.connect(self.notify_text_changed)

        self._highlighter = PromptHighlighter(self.document())
        self._resize_handle: ResizeHandle | None = None

        palette: QPalette = self.palette()
        self._base_color = palette.color(QPalette.ColorRole.Base)
        self.is_negative = is_negative
        self.line_count = line_count

    def event(self, e: QEvent | None):
        assert e is not None
        # Krita binds a lot of single-key/Ctrl shortcuts globally (brush size
        # [ ], opacity { }, Ctrl+Backspace for a tool, etc.), which otherwise
        # steal keys before they ever reach this field - needed for prompt
        # syntax like [[a|b]], {a|b}, attention weights, and normal editing.
        # Accept every ShortcutOverride while focused so Qt delivers a plain
        # key event here instead of firing the global action.
        if e.type() == QEvent.Type.ShortcutOverride:
            e.accept()
        return super().event(e)

    def keyPressEvent(self, e: QKeyEvent | None):
        assert e is not None
        if self._completer.is_active and e.key() in PromptAutoComplete.action_keys:
            e.ignore()
            return

        self.handle_weight_adjustment(e)

        if e.key() == Qt.Key.Key_Return and e.modifiers() == Qt.KeyboardModifier.ShiftModifier:
            self.activated.emit()
        else:
            super().keyPressEvent(e)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._resize_handle:
            self._place_resize_handle()

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        if scroll := self.verticalScrollBar():
            scroll.triggerAction(QScrollBar.SliderAction.SliderToMinimum)

    def focusNextPrevChild(self, next):
        if self._completer.is_active:
            return False
        return super().focusNextPrevChild(next)

    def notify_text_changed(self):
        self._completer.check_completion()
        self.text_changed.emit(self.text)

    @property
    def text(self):
        return self.toPlainText()

    @text.setter
    def text(self, value: str):
        if value == self.text:
            return
        with SignalBlocker(self):  # avoid auto-completion on non-user input
            self.setPlainText(value)

    def replace_text(self, value: str):
        if value == self.text:
            return
        with SignalBlocker(self):
            cursor = self.textCursor()
            cursor.beginEditBlock()
            cursor.select(QTextCursor.SelectionType.Document)
            cursor.insertText(value)
            cursor.endEditBlock()
            self.setTextCursor(cursor)

    @property
    def is_resizable(self):
        return self._resize_handle is not None

    @is_resizable.setter
    def is_resizable(self, value: bool):
        if value and self._resize_handle is None:
            self._resize_handle = ResizeHandle(self)
            self._resize_handle.handle_dragged.connect(self.handle_dragged)
            self._place_resize_handle()
            self._resize_handle.show()
        if not value and self._resize_handle is not None:
            self._resize_handle.handle_dragged.disconnect(self.handle_dragged)
            self._resize_handle.deleteLater()
            self._resize_handle = None

    def _place_resize_handle(self):
        if self._resize_handle:
            rect = self.geometry()
            self._resize_handle.move(
                (rect.width() - self._resize_handle.width()) // 2,
                rect.height() - self._resize_handle.height(),
            )

    @property
    def line_count(self):
        return self._line_count

    @line_count.setter
    def line_count(self, value: int):
        self._line_count = value
        fm = QFontMetrics(ensure(self.document()).defaultFont())
        self.setFixedHeight(fm.lineSpacing() * value + 10)

    @property
    def is_negative(self):
        return self._is_negative

    @is_negative.setter
    def is_negative(self, value: bool):
        self._is_negative = value
        if not value:
            self.setPlaceholderText(_("Describe the content you want to see, or leave empty."))
        else:
            self.setPlaceholderText(_("Describe content you want to avoid."))

        if value:
            self.setContentsMargins(0, 2, 0, 2)
            self.setFrameStyle(QFrame.Shape.StyledPanel)
            self.setStyleSheet("QFrame { background: rgba(255, 0, 0, 15); }")
        else:
            self.setFrameStyle(QFrame.Shape.NoFrame)

    @property
    def has_focus(self):
        return self.hasFocus()

    @has_focus.setter
    def has_focus(self, value: bool):
        if value:
            self.setFocus()

    def move_cursor_to_end(self):
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.setTextCursor(cursor)

    def handle_weight_adjustment(self, event: QKeyEvent):
        """Handles Ctrl + (arrow key up / arrow key down) attention weight adjustment."""
        if event.key() in [Qt.Key.Key_Up, Qt.Key.Key_Down] and (
            event.modifiers() & Qt.Modifier.CTRL
        ):
            cursor = self.textCursor()
            text = self.toPlainText()

            if cursor.hasSelection():
                start = char16_index_to_str_index(text, cursor.selectionStart())
                end = char16_index_to_str_index(text, cursor.selectionEnd())
            else:
                pos = char16_index_to_str_index(text, cursor.position())
                start, end = select_on_cursor_pos(text, pos)

            target_text = text[start:end]
            text_after_edit = edit_attention(target_text, event.key() == Qt.Key.Key_Up)
            text = text[:start] + text_after_edit + text[end:]
            self.setPlainText(text)
            start_c16 = str_index_to_char16_index(text, start)
            cursor = self.textCursor()
            cursor.setPosition(min(start_c16 + char16_len(text_after_edit), char16_len(text)))
            cursor.setPosition(min(start_c16, char16_len(text)), QTextCursor.KeepAnchor)
            self.setTextCursor(cursor)


class StrengthSnapping:
    model: DocumentModel

    def __init__(self, model: DocumentModel):
        self.model = model

    def get_steps(self) -> tuple[int, int]:
        is_live = self.model.workspace is Workspace.live
        if self.model.workspace is Workspace.animation:
            is_live = self.model.animation.sampling_quality is SamplingQuality.fast
        return self.model.active_style.get_steps(is_live=is_live)

    def nearest_percent(self, value: int) -> int | None:
        _, max_steps = self.get_steps()
        steps, start_at_step = self.apply_strength(value)
        return snap_to_percent(steps, start_at_step, max_steps=max_steps)

    def apply_strength(self, value: int) -> tuple[int, int]:
        min_steps, max_steps = self.get_steps()
        strength = value / 100
        return apply_strength(strength, steps=max_steps, min_steps=min_steps)


# SpinBox variant that allows manually entering strength values,
# but snaps to model_steps on step actions (scrolling, arrows, arrow keys).
class StrengthSpinBox(QSpinBox):
    snapping: StrengthSnapping | None

    def __init__(self, parent=None):
        super().__init__(parent)
        self.snapping = None
        # for manual input
        self.setMinimum(1)
        self.setMaximum(100)

    def stepBy(self, steps):
        value = max(self.minimum(), min(self.maximum(), self.value() + steps))
        if self.snapping is not None:
            # keep going until we hit a new snap point
            current_point = self.nearest_snap_point(self.value())
            while self.nearest_snap_point(value) == current_point and value > 1:
                value += 1 if steps > 0 else -1
            value = self.nearest_snap_point(value)
        self.setValue(value)

    def nearest_snap_point(self, value: int) -> int:
        assert self.snapping
        return self.snapping.nearest_percent(value) or (int(value / 5) * 5)


class StrengthWidget(QWidget):
    _model: DocumentModel | None = None
    _value: int = 100

    value_changed = pyqtSignal(float)

    def __init__(self, slider_range: tuple[int, int] = (1, 100), prefix=True, parent=None):
        super().__init__(parent)
        self._layout = QHBoxLayout()
        self._layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(self._layout)

        self._slider = QSlider(Qt.Orientation.Horizontal, self)
        self._slider.setMinimum(slider_range[0])
        self._slider.setMaximum(slider_range[1])
        self._slider.setValue(self._value)
        self._slider.setSingleStep(5)
        self._slider.valueChanged.connect(self.slider_changed)

        self._input = StrengthSpinBox(self)
        self._input.setValue(self._value)
        if prefix:
            self._input.setPrefix(_("Strength") + ": ")
        self._input.setSuffix("%")
        self._input.setSpecialValueText(_("Off"))
        self._input.valueChanged.connect(self.notify_changed)

        settings.changed.connect(self.update_suffix)

        self._layout.addWidget(self._slider)
        self._layout.addWidget(self._input)

    def slider_changed(self, value: int):
        if self._input.snapping is not None:
            value = self._input.snapping.nearest_percent(value) or value
        self.notify_changed(value)

    def notify_changed(self, value: int):
        if self._update_value(value):
            self.value_changed.emit(self.value)

    def _update_value(self, value: int):
        with SignalBlocker(self._slider), SignalBlocker(self._input):
            self._slider.setValue(value)
            self._input.setValue(value)
        if value != self._value:
            self._value = value
            self.update_suffix()
            return True
        return False

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model: DocumentModel):
        if self._model:
            self._model.style_changed.disconnect(self.update_suffix)
            self._model.edit_mode_changed.disconnect(self.update_suffix)
            self._model.animation.sampling_quality_changed.disconnect(self.update_suffix)
        self._model = model
        self._model.style_changed.connect(self.update_suffix)
        self._model.edit_mode_changed.connect(self.update_suffix)
        self._model.animation.sampling_quality_changed.connect(self.update_suffix)
        self._input.snapping = StrengthSnapping(self._model)
        self.update_suffix()

    @property
    def value(self):
        return self._value / 100

    @value.setter
    def value(self, value: float):
        if value == self.value:
            return
        self._update_value(round(value * 100))

    def update_suffix(self):
        if not self._input.snapping or not settings.show_steps:
            self._input.setSuffix("%")
            return

        steps, start_at_step = self._input.snapping.apply_strength(self._value)
        self._input.setSuffix(f"% ({steps - start_at_step}/{steps})")


class LayerCountWidget(QWidget):
    value_changed = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._value = 4

        self._layout = QHBoxLayout()
        self._layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(self._layout)

        self._slider = QSlider(Qt.Orientation.Horizontal, self)
        self._slider.setMinimum(1)
        self._slider.setMaximum(10)
        self._slider.setValue(self._value)
        self._slider.setSingleStep(1)
        self._slider.valueChanged.connect(self._notify_changed)

        self._input = QSpinBox(self)
        self._input.setPrefix(_("Layers") + ": ")
        self._input.setMinimum(1)
        self._input.setMaximum(10)
        self._input.setValue(self._value)
        self._input.valueChanged.connect(self._notify_changed)

        self._layout.addWidget(self._slider)
        self._layout.addWidget(self._input)

    def _notify_changed(self, value: int):
        if value != self._value:
            self._value = value
            self._update()
            self.value_changed.emit(self._value)

    def _update(self):
        with SignalBlocker(self._slider), SignalBlocker(self._input):
            self._slider.setValue(self._value)
            self._input.setValue(self._value)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value: int):
        if value == self._value:
            return
        self._value = value
        self._update()


class WorkspaceSelectWidget(QToolButton):
    _icons: ClassVar[dict[Workspace, QIcon]] = {
        Workspace.generation: theme.icon("workspace-generation"),
        Workspace.upscaling: theme.icon("workspace-upscaling"),
        Workspace.live: theme.icon("workspace-live"),
        Workspace.animation: theme.icon("workspace-animation"),
        Workspace.custom: theme.icon("workspace-custom"),
    }

    _value = Workspace.generation

    def __init__(self, parent):
        super().__init__(parent)

        menu = QMenu(self)
        menu.addAction(self._create_action(_("Generate"), Workspace.generation))
        menu.addAction(self._create_action(_("Upscale"), Workspace.upscaling))
        menu.addAction(self._create_action(_("Live"), Workspace.live))
        menu.addAction(self._create_action(_("Animation"), Workspace.animation))
        menu.addAction(self._create_action(_("Graph"), Workspace.custom))

        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.setMenu(menu)
        self.setPopupMode(QToolButton.InstantPopup)
        self.setToolTip(
            _("Switch between workspaces: image generation, upscaling, live preview and animation.")
        )
        self.setMinimumWidth(int(self.sizeHint().width() * 1.6))
        self.value = Workspace.generation

    def paintEvent(self, a0):
        _paint_tool_drop_down(self)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, workspace: Workspace):
        self._value = workspace
        self.setIcon(self._icons[workspace])

    def _create_action(self, name: str, workspace: Workspace):
        action = QAction(name, self)
        action.setIcon(self._icons[workspace])
        action.setIconVisibleInMenu(True)
        action.triggered.connect(actions.set_workspace(workspace))
        return action


def _get_width_dip(s: QPaintDevice):
    # get device-indpendent width for things like QPixmap, which report their size in physical pixels
    if ratio := s.devicePixelRatioF():
        return int(s.width() / ratio)
    return s.width()


class GenerateButton(QPushButton):
    ctrl_clicked = pyqtSignal()

    def __init__(self, kind: JobKind, parent: QWidget):
        super().__init__(parent)
        self.model = root.active_model
        self._operation = _("Generate")
        self._kind = kind
        self._cost = 0
        self._cost_icon = theme.icon("interstice")
        self._seed_icon = theme.icon("seed")
        self._resolution_icon = theme.icon("resolution-multiplier")
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)

    @property
    def operation(self):
        return self._operation

    @operation.setter
    def operation(self, value: str):
        self._operation = value
        self.update()

    def minimumSizeHint(self):
        fm = self.fontMetrics()
        return QSize(fm.width(self._operation) + 40, 12 + int(1.3 * fm.height()))

    def enterEvent(self, a0: QEvent | None):
        if (client := root.connection.client_if_connected) and client.user:
            self._cost = self.model.estimate_cost(self._kind)

    def leaveEvent(self, a0: QEvent | None):
        self._cost = 0

    def mouseReleaseEvent(self, e: QMouseEvent | None):
        if (
            e
            and e.button() == Qt.MouseButton.LeftButton
            and bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)
        ):
            self.ctrl_clicked.emit()
            e.accept()
            self.setDown(False)
        else:
            super().mouseReleaseEvent(e)

    def paintEvent(self, a0: QPaintEvent | None) -> None:
        opt = QStyleOption()
        opt.initFrom(self)
        opt.state |= QStyle.StateFlag.State_Sunken if self.isDown() else 0
        painter = QPainter(self)
        fm = self.fontMetrics()
        style = ensure(self.style())
        align = (
            Qt.AlignmentFlag.AlignLeft
            | Qt.AlignmentFlag.AlignVCenter
            | Qt.AlignmentFlag.AlignAbsolute
        )
        rect = self.rect()
        pixmap = self.icon().pixmap(int(fm.height() * 1.3))
        pixmap_width = _get_width_dip(pixmap)
        is_hover = int(opt.state) & QStyle.StateFlag.State_MouseOver
        element = QStyle.PrimitiveElement.PE_PanelButtonCommand
        content_width = fm.width(self._operation) + 5 + pixmap_width
        content_rect = rect.adjusted(int(0.5 * (rect.width() - content_width)), 0, 0, 0)
        style.drawPrimitive(element, opt, painter, self)
        style.drawItemPixmap(painter, content_rect, align, pixmap)
        content_rect = content_rect.adjusted(pixmap_width + 5, 0, 0, 0)
        style.drawItemText(painter, content_rect, align, self.palette(), True, self._operation)

        cost_width = 0
        if is_hover and self._cost > 0:
            pixmap = self._cost_icon.pixmap(fm.height())
            text_width = fm.width(str(self._cost))
            cost_width = text_width + 16 + pixmap_width
            cost_rect = rect.adjusted(rect.width() - cost_width, 0, 0, 0)
            painter.setOpacity(0.3)
            painter.drawLine(
                cost_rect.left(), cost_rect.top() + 6, cost_rect.left(), cost_rect.bottom() - 6
            )
            painter.setOpacity(0.7)
            cost_rect = cost_rect.adjusted(6, 0, 0, 0)
            style.drawItemText(painter, cost_rect, align, self.palette(), True, str(self._cost))
            cost_rect = cost_rect.adjusted(text_width + 4, 0, 0, 0)
            style.drawItemPixmap(painter, cost_rect, align, pixmap)

        seed_width = 0
        if is_hover and self.model.fixed_seed:
            pixmap = self._seed_icon.pixmap(fm.height())
            seed_width = pixmap_width + 4
            seed_rect = rect.adjusted(rect.width() - cost_width - seed_width, 0, 0, 0)
            style.drawItemPixmap(painter, seed_rect, align, pixmap)

        if is_hover and self.model.resolution_multiplier != 1.0:
            pixmap = self._resolution_icon.pixmap(fm.height())
            resolution_rect = rect.adjusted(
                rect.width() - cost_width - seed_width - pixmap_width - 4, 0, 0, 0
            )
            style.drawItemPixmap(painter, resolution_rect, align, pixmap)


class ErrorBox(QFrame):
    dismissed = pyqtSignal()

    def __init__(self, parent=None, *, dismissible=False):
        super().__init__(parent)
        self._error = no_error
        self._original_error = ""

        self.setObjectName("errorBox")
        self.setFrameStyle(QFrame.Shape.StyledPanel)

        self._label = QLabel(self)
        self._label.setWordWrap(True)
        self._label.setOpenExternalLinks(True)
        self._label.setTextFormat(Qt.TextFormat.RichText)

        self._copy_button = QToolButton(self)
        self._copy_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self._copy_button.setIcon(Krita.instance().icon("edit-copy"))
        self._copy_button.setToolTip(_("Copy error message to clipboard"))
        self._copy_button.setAutoRaise(True)
        self._copy_button.clicked.connect(self._copy_error)

        self._retry_button = QToolButton(self)
        self._retry_button.setText(_("Retry"))
        self._retry_button.clicked.connect(self._retry)

        self._recharge_button = QToolButton(self)
        self._recharge_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._recharge_button.setText(_("Charge"))
        self._recharge_button.setIcon(theme.icon("interstice"))
        self._recharge_button.clicked.connect(self._recharge)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(self._label)
        layout.addWidget(self._copy_button)
        layout.addWidget(self._retry_button)
        layout.addWidget(self._recharge_button)
        if dismissible:
            close = QToolButton(self)
            close.setIcon(theme.icon("remove"))
            close.setToolTip(_("Dismiss warning"))
            close.setAutoRaise(True)
            close.clicked.connect(self.dismissed.emit)
            layout.addWidget(close)

        self.reset()

    def reset(self, color: str = theme.red):
        self._copy_button.setVisible(False)
        self._retry_button.setVisible(False)
        self._recharge_button.setVisible(False)
        self._label.setStyleSheet(f"color: {color};")
        if color == theme.red:
            self.setStyleSheet("QFrame#errorBox { border: 1px solid #a01020; }")
        else:
            self.setStyleSheet(None)
        self.setVisible(False)

    @property
    def error(self):
        return self._error

    @error.setter
    def error(self, error: Error):
        self.reset()
        self._error = error
        self._original_error = error.message if error else ""
        if error.kind is ErrorKind.insufficient_funds:
            self._show_payment_error(error.data)
        elif error.kind.is_warning:
            self._show_warning(error.kind, error.message)
        elif error:
            self._show_error(error.message)
        self._retry_button.setVisible(callable((error.data or {}).get("retry")))

    def _retry(self):
        retry = (self._error.data or {}).get("retry")
        if callable(retry):
            self._retry_button.hide()
            retry()

    def _show_error(self, text: str):
        server_error_prefix = _("Server error")
        if text.startswith(f"{server_error_prefix}: Validation error:"):
            text = text[len(server_error_prefix) + 1 :]
        if text.count("\n") > 3:
            lines = text.split("\n")
            n = 1
            text = lines[-n]
            while n < len(lines) and text.strip() == "":
                n += 1
                text = lines[-n]
        if len(text) > 60 * 3:
            text = text[: 60 * 2] + " [...] " + text[-60:]
        self._label.setText(text)
        if text != self._original_error:
            self._label.setToolTip(self._original_error)
        self._copy_button.setVisible(True)
        self.setVisible(True)

    def _show_warning(self, kind: ErrorKind, text: str):
        self.reset(theme.yellow)
        if kind is ErrorKind.incompatible_lora:
            text = (
                _(
                    "Selected LoRA model could not be applied. Please make sure it is compatible with the checkpoint base model you are using."
                )
                + " <a href='https://docs.interstice.cloud/base-models'>"
                + _("Learn more")
                + "</a>"
            )
        self._label.setText(text)
        self.setVisible(True)

    def _show_payment_error(self, data: dict[str, Any] | None):
        self.reset(theme.yellow)
        message = "Insufficient funds"
        if data:
            message = _(
                "Insufficient funds - generation would cost {cost} tokens. Remaining tokens: {tokens}",
                cost=data["cost"],
                tokens=data["credits"],
            )
        self._label.setText(message)
        self._recharge_button.setVisible(True)
        self.setVisible(True)

    def _copy_error(self):
        if clipboard := QGuiApplication.clipboard():
            clipboard.setText(self._original_error)

    def _recharge(self):
        QDesktopServices.openUrl(QUrl("https://www.interstice.cloud/user"))


def create_wide_tool_button(icon_name: str, text: str, parent=None):
    button = QToolButton(parent)
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
    button.setIcon(theme.icon(icon_name))
    button.setToolTip(text)
    button.setAutoRaise(True)
    icon_height = button.iconSize().height()
    button.setIconSize(QSize(int(icon_height * 1.25), icon_height))
    return button


def create_framed_label(text: str, parent=None):
    frame = QFrame(parent)
    frame.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Plain)
    label = QLabel(parent=frame)
    label.setText(text)
    frame_layout = QHBoxLayout()
    frame_layout.setContentsMargins(4, 2, 4, 2)
    frame_layout.addWidget(label)
    frame.setLayout(frame_layout)
    return frame, label


def _paint_tool_drop_down(widget: QToolButton, text: str | None = None):
    opt = QStyleOption()
    opt.initFrom(widget)
    painter = QPainter(widget)
    style = ensure(widget.style())
    align = (
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignAbsolute
    )
    rect = widget.rect()
    pixmap = widget.icon().pixmap(int(rect.height() * 0.75))
    element = QStyle.PrimitiveElement.PE_Widget
    if int(opt.state) & QStyle.StateFlag.State_MouseOver:
        element = QStyle.PrimitiveElement.PE_PanelButtonCommand
    style.drawPrimitive(element, opt, painter, widget)
    style.drawItemPixmap(painter, rect.adjusted(4, 0, 0, 0), align, pixmap)
    if text:
        text_rect = rect.adjusted(_get_width_dip(pixmap) + 4, 0, 0, 0)
        style.drawItemText(painter, text_rect, align, widget.palette(), True, text)
    painter.translate(int(0.5 * rect.width() - 10), 0)
    style.drawPrimitive(QStyle.PrimitiveElement.PE_IndicatorArrowDown, opt, painter)
