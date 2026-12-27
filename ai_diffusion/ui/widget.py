from __future__ import annotations

from itertools import chain
from typing import Any, ClassVar

from krita import DoubleSliderSpinBox, Krita, SliderSpinBox
from PyQt6.QtCore import QEvent, QMetaObject, QSize, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QColor,
    QDesktopServices,
    QEnterEvent,
    QFontMetrics,
    QGuiApplication,
    QIcon,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPaintDevice,
    QPainter,
    QPaintEvent,
    QPalette,
    QResizeEvent,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
)
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QScrollBar,
    QSizePolicy,
    QStyle,
    QStyleOption,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..backend.client import filter_supported_styles, resolve_arch
from ..backend.workflow import apply_strength, snap_to_percent
from ..localization import translate as _
from ..model.connection import ConnectionState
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
from ..model.properties import Binding, bind, bind_combo, bind_toggle
from ..model.root import root
from ..settings import Settings, settings
from ..style import Style, Styles, sort_recent_styles
from ..text import (
    char16_index_to_str_index,
    char16_len,
    edit_attention,
    pattern_comment,
    pattern_layer,
    pattern_lora,
    pattern_weight_expr,
    pattern_wildcard,
    select_on_cursor_pos,
    str_index_to_char16_index,
)
from ..util import ensure, is_one
from . import actions, theme
from .autocomplete import PromptAutoComplete
from .settings_widgets import ExpanderButton
from .theme import SignalBlocker


class AdvancedSettingsWidget(QWidget):
    def __init__(self, parent: QWidget | None = None, supports_batch=True, show_seamless=True):
        super().__init__(parent)
        self._model = root.active_model
        self._bindings: list[QMetaObject.Connection | Binding] = []
        self._supports_batch = supports_batch

        self.expander = ExpanderButton(_("Advanced settings"), self)
        self.seed_indicator = QLabel(self)
        self.seed_indicator.setPixmap(theme.icon("seed").pixmap(self.fontMetrics().height()))
        self.resolution_indicator = QLabel(self)
        self.resolution_indicator.setPixmap(
            theme.icon("resolution-multiplier").pixmap(self.fontMetrics().height())
        )
        self.batch_indicator = QLabel(self)
        self.batch_indicator.setStyleSheet(f"color: {theme.highlight}; font-weight: bold;")

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(self.expander)
        header.addWidget(self.batch_indicator)
        header.addWidget(self.seed_indicator)
        header.addWidget(self.resolution_indicator)
        header.addStretch()

        self.controls = QWidget(self)
        grid = QGridLayout(self.controls)
        grid.setContentsMargins(18, 0, 0, 0)
        grid.setColumnStretch(1, 1)

        self.batch_input = SliderSpinBox()
        self.batch_input.setRange(1, 100)
        self.batch_input.setSoftRange(1, 10)
        self.batch_input.widget().setPrefix(_("Batches") + ": ")
        self.batch_input.widget().setToolTip(_("Number of jobs to enqueue at once"))
        self.batch_input.widget().setVisible(supports_batch)
        self.queue_mode_combo = QComboBox(self)
        self.queue_mode_combo.addItem(_("at the Back"), QueueMode.back)
        self.queue_mode_combo.addItem(_("in Front"), QueueMode.front)
        self.queue_mode_combo.addItem(_("Replace Queue"), QueueMode.replace)
        grid.addWidget(QLabel(_("Enqueue"), self), 0, 0)
        grid.addWidget(self.batch_input.widget(), 0, 1)
        grid.addWidget(self.queue_mode_combo, 0, 2)

        self.seed_controls = SeedWidget(self, fixed=True)
        grid.addWidget(QLabel(_("Seed"), self), 1, 0)
        grid.addWidget(self.seed_controls, 1, 1, 1, 2)

        self.resolution_input = DoubleSliderSpinBox()
        self.resolution_input.setRange(0.3, 1.5, 1)
        self.resolution_input.widget().setPrefix(_("Multiplier") + ": x ")
        self.resolution_input.widget().setToolTip(Settings._resolution_multiplier.desc)
        grid.addWidget(QLabel(_("Resolution"), self), 2, 0)
        grid.addWidget(self.resolution_input.widget(), 2, 1, 1, 2)

        self.seamless_combo = QComboBox(self)
        self.seamless_combo.addItem(_("Automatic"), None)
        self.seamless_combo.addItem(_("Always use inpaint model"), True)
        self.seamless_combo.addItem(_("Never use inpaint model"), False)
        self.seamless_combo.setVisible(show_seamless)
        self.seamless_label = QLabel(_("Seamless"), self)
        self.seamless_label.setVisible(show_seamless)
        grid.addWidget(self.seamless_label, 3, 0)
        grid.addWidget(self.seamless_combo, 3, 1, 1, 2)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(header)
        layout.addWidget(self.controls)
        self.controls.setVisible(False)
        self.expander.toggled.connect(self.controls.setVisible)
        self.expander.toggled.connect(self._update_indicators)
        self._update_indicators()

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model: DocumentModel):
        Binding.disconnect_all(self._bindings)
        self._model = model
        self.seed_controls.model = model
        batch_spin = self.batch_input.widget()
        resolution_spin = self.resolution_input.widget()
        self._bindings = [
            bind(model, "batch_count", batch_spin, "value"),
            bind_combo(model, "queue_mode", self.queue_mode_combo),
            bind(model, "resolution_multiplier", resolution_spin, "value"),
            bind_combo(model.inpaint, "use_inpaint", self.seamless_combo),
            model.batch_count_changed.connect(self._update_indicators),
            model.fixed_seed_changed.connect(self._update_indicators),
            model.resolution_multiplier_changed.connect(self._update_indicators),
        ]
        self._update_indicators()

    def _update_indicators(self):
        visible = not self.expander.isChecked()
        self.seed_indicator.setVisible(visible and self.model.fixed_seed)
        self.resolution_indicator.setVisible(
            visible and not is_one(self.model.resolution_multiplier)
        )
        self.batch_indicator.setText(f"{self.model.batch_count}x")
        self.batch_indicator.setVisible(
            visible and self._supports_batch and self.model.batch_count != 1
        )


class StyleSelectWidget(QWidget):
    value_changed = pyqtSignal(Style)
    quality_changed = pyqtSignal(SamplingQuality)

    def __init__(self, parent: QWidget | None, show_quality=False):
        super().__init__(parent)
        self._styles: list[Style] = []
        self._value = Styles.list().default

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        self._combo = QComboBox(self)
        self.update_styles()
        self._combo.currentIndexChanged.connect(self.change_style)
        layout.addWidget(self._combo, 3)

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

        Styles.list().changed.connect(self.update_styles)
        Styles.list().name_changed.connect(self.update_styles)
        root.connection.state_changed.connect(self.update_styles)
        settings.changed.connect(self._on_settings_changed)

    def update_styles(self):
        if root.connection.state is not ConnectionState.connected:
            return
        client = root.connection.client_if_connected
        filtered = filter_supported_styles(Styles.list().filtered(), client)
        recent, remaining = sort_recent_styles(
            filtered, settings.recent_styles, settings.recent_styles_count
        )
        if self._value not in chain(recent, remaining):
            recent.insert(0, self._value)
        self._styles = recent + remaining
        with SignalBlocker(self._combo):
            self._combo.clear()
            for style in recent:
                icon = theme.checkpoint_icon(resolve_arch(style, client))
                self._combo.addItem(icon, f"{style.name} ★", style.filename)
            if recent and remaining:
                self._combo.insertSeparator(len(recent))
            for style in remaining:
                icon = theme.checkpoint_icon(resolve_arch(style, client))
                self._combo.addItem(icon, style.name, style.filename)
            self._combo.setCurrentIndex(self._combo.findData(self._value.filename))

    def change_style(self):
        filename = self._combo.currentData()
        if filename is None:
            return  # separator item selected
        style = next((s for s in self._styles if s.filename == filename), None)
        if style is None or style == self._value:
            return
        self._value = style
        self.value_changed.emit(style)

    def change_quality(self):
        quality = SamplingQuality(self._quality_combo.currentData())
        self.quality_changed.emit(quality)

    def _on_settings_changed(self, name: str, value: object):
        if "recent_styles" in name:
            self.update_styles()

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
            if style not in self._styles:
                self.update_styles()
            else:
                idx = self._combo.findData(style.filename)
                self._combo.setCurrentIndex(idx)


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


class ElidedLabel(QLabel):
    """A label which clips its text to the available width without enforcing a minimum width."""

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self._full_text = text
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._update_text()

    def setText(self, a0: str | None):
        self._full_text = a0 or ""
        self._update_text()

    def resizeEvent(self, a0: QResizeEvent | None):
        self._update_text()
        return super().resizeEvent(a0)

    def _update_text(self):
        metrics = QFontMetrics(self.font())
        elided = metrics.elidedText(
            self._full_text, Qt.TextElideMode.ElideRight, max(0, self.width() - 4)
        )
        if elided != super().text():
            super().setText(elided)


class TextPromptWidget(QPlainTextEdit):
    activated = pyqtSignal()
    text_changed = pyqtSignal(str)
    handle_dragged = pyqtSignal(int)

    def __init__(self, line_count=2, is_negative=False, parent=None):
        super().__init__(parent)
        self._line_count = line_count
        self._is_negative = is_negative
        self._is_edit_mode = False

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
        # Ctrl+Backspace should be handled by QPlainTextEdit, not Krita.
        if e.type() == QEvent.Type.ShortcutOverride:
            assert isinstance(e, QKeyEvent)
            if e.matches(QKeySequence.StandardKey.DeleteStartOfWord):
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
        self._update_placeholder()
        if value:
            self.setContentsMargins(0, 2, 0, 2)
            self.setFrameStyle(QFrame.Shape.StyledPanel)
            self.setStyleSheet("QFrame { background: rgba(255, 0, 0, 15); }")
        else:
            self.setFrameStyle(QFrame.Shape.NoFrame)

    @property
    def is_edit_mode(self):
        return self._is_edit_mode

    @is_edit_mode.setter
    def is_edit_mode(self, value: bool):
        self._is_edit_mode = value
        self._update_placeholder()

    def _update_placeholder(self):
        if self._is_negative:
            self.setPlaceholderText(_("Describe content you want to avoid."))
        elif self._is_edit_mode:
            self.setPlaceholderText(_("Provide instructions on what to change in the image."))
        else:
            self.setPlaceholderText(_("Describe the content you want to see, or leave empty."))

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
            event.modifiers() & Qt.KeyboardModifier.ControlModifier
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
            cursor.setPosition(min(start_c16, char16_len(text)), QTextCursor.MoveMode.KeepAnchor)
            self.setTextCursor(cursor)


class StrengthWidget(DoubleSliderSpinBox):
    value_changed = pyqtSignal(float)

    def __init__(self, range: tuple[float, float] = (0.01, 1.0), prefix=True):
        super().__init__()
        self._model: DocumentModel | None = None
        self._value = 100
        self._range = (range[0] * 100, range[1] * 100)

        self.setSoftMinimum(self._range[0])
        self.setSoftMaximum(self._range[1])
        self.setRange(min(self._range[0], 1), 100, 0)
        super().setValue(self._value)

        w = self.widget()  # the internal QDoubleSpinBox
        w.setSingleStep(5)
        if prefix:
            w.setPrefix(_("Strength") + ": ")
        w.setSuffix("%")
        if range[0] == 0:
            w.setSpecialValueText(_("Off"))

        w.valueChanged.connect(self.notify_changed)
        self.draggingFinished.connect(self._complete_drag)
        settings.changed.connect(self._update_suffix)

    def notify_changed(self, value: float):
        value = int(value)
        if self.isDragging():
            self._change_suffix(value)
            return

        step = 1 if value - self._value > 0 else -1
        if not self.isDragging() and self._model is not None:
            # keep going until we hit a new snap point
            current_point = self._nearest_snap_point(self._value)
            while self._nearest_snap_point(value) == current_point and value > 1:
                value += step
            value = self._nearest_snap_point(value)
        if self._update_value(value):
            self.value_changed.emit(self.value)

    def _complete_drag(self):
        value = int(self.widget().value())
        if settings.show_steps:
            value = self._nearest_snap_point(value)
        if self._update_value(value):
            self.value_changed.emit(self.value)

    def _nearest_snap_point(self, value: int) -> int:
        if self._model and (snap := _nearest_percent(self._model, value)):
            return snap
        return max(round(value / 5) * 5, int(self._range[0]))

    def _update_value(self, value: int):
        if value != self._value:
            self._value = value
            with SignalBlocker(self.widget()):
                super().setValue(value)
            self._update_suffix()
            return True
        return False

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model: DocumentModel):
        if self._model:
            self._model.active_style_changed.disconnect(self._update_suffix)
            self._model.edit_mode_changed.disconnect(self._update_suffix)
            self._model.animation.sampling_quality_changed.disconnect(self._update_suffix)
            self._model.live.is_active_changed.disconnect(self._update_suffix)
        self._model = model
        self._model.active_style_changed.connect(self._update_suffix)
        self._model.edit_mode_changed.connect(self._update_suffix)
        self._model.animation.sampling_quality_changed.connect(self._update_suffix)
        self._model.live.is_active_changed.connect(self._update_suffix)
        self._update_suffix()

    @property
    def value(self):
        return self._value / 100

    @value.setter
    def value(self, value: float):
        self.setValue(value)

    def _change_suffix(self, value: int):
        if not self._model or not settings.show_steps:
            self.widget().setSuffix("%")
            return

        steps, start_at_step = _apply_strength(self._model, value)
        self.widget().setSuffix(f"% - {steps - start_at_step}/{steps} steps")

    def _update_suffix(self):
        self._change_suffix(self._value)

    def setValue(self, value: float):
        self._update_value(round(value * 100))

    def setVisible(self, visible: bool):
        self.widget().setVisible(visible)

    def setEnabled(self, enabled: bool):
        self.widget().setEnabled(enabled)

    def setToolTip(self, tooltip: str):
        self.widget().setToolTip(tooltip)


def _get_steps(model: DocumentModel):
    is_live = model.live.is_active
    if model.workspace is Workspace.animation:
        is_live = model.animation.sampling_quality is SamplingQuality.fast
    return model.active_style.get_steps(is_live=is_live)


def _apply_strength(model: DocumentModel, strength_percent: int):
    if strength_percent <= 0:
        return 0, 0
    min_steps, max_steps = _get_steps(model)
    strength = strength_percent / 100
    return apply_strength(strength, steps=max_steps, min_steps=min_steps)


def _nearest_percent(model: DocumentModel, strength_percent: int) -> int | None:
    _, max_steps = _get_steps(model)
    steps, start_at_step = _apply_strength(model, strength_percent)
    return snap_to_percent(steps, start_at_step, max_steps=max_steps)


class SeedWidget(QWidget):
    def __init__(self, parent: QWidget, fixed=False):
        super().__init__(parent)
        self._model: DocumentModel | None = None
        self._bindings: list[QMetaObject.Connection | Binding] = []
        self.fixed = QCheckBox(_("Fixed"), self) if fixed else None
        self.input = QDoubleSpinBox(self)
        self.input.setRange(0, 2**32 - 1)
        self.input.setDecimals(0)
        self.input.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.input.setToolTip(
            _(
                "The seed controls the random part of the output. The same seed value will always produce the same result."
            )
        )
        self.randomize = QToolButton(self)
        self.randomize.setIcon(theme.icon("random"))
        self.randomize.setToolTip(
            _("Generate a random seed value to get a variation of the image.")
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if self.fixed:
            layout.addWidget(self.fixed)
        else:
            self.input.setPrefix(_("Seed") + ": ")
        layout.addWidget(self.input)
        layout.addWidget(self.randomize)

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model: DocumentModel):
        Binding.disconnect_all(self._bindings)
        self._model = model
        self._bindings = [
            model.seed_changed.connect(lambda: self.input.setValue(model.seed)),
            self.input.valueChanged.connect(lambda value: setattr(model, "seed", int(value))),
            self.randomize.clicked.connect(model.generate_seed),
        ]
        if self.fixed:
            self._bindings += [
                bind_toggle(model, "fixed_seed", self.fixed),
                model.fixed_seed_changed.connect(self.input.setEnabled),
                model.fixed_seed_changed.connect(self.randomize.setEnabled),
            ]
            self.input.setEnabled(model.fixed_seed)
            self.randomize.setEnabled(model.fixed_seed)
        self.input.setValue(model.seed)


class WorkspaceSelectWidget(QToolButton):
    _icons: ClassVar[dict[Workspace, QIcon]] = {
        Workspace.generation: theme.icon("workspace-generation"),
        Workspace.upscaling: theme.icon("workspace-upscaling"),
        Workspace.animation: theme.icon("workspace-animation"),
        Workspace.custom: theme.icon("workspace-custom"),
    }

    _value = Workspace.generation

    def __init__(self, parent):
        super().__init__(parent)

        menu = QMenu(self)
        menu.addAction(self._create_action(_("Generate"), Workspace.generation))
        menu.addAction(self._create_action(_("Upscale"), Workspace.upscaling))
        menu.addAction(self._create_action(_("Animation"), Workspace.animation))
        menu.addAction(self._create_action(_("Graph"), Workspace.custom))

        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.setMenu(menu)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setToolTip(
            _("Switch between workspaces: image generation, upscaling, animation and graph.")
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
    activated = pyqtSignal(QueueMode)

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
        return QSize(fm.horizontalAdvance(self._operation) + 40, 12 + int(1.3 * fm.height()))

    def enterEvent(self, event: QEnterEvent | None):
        if (client := root.connection.client_if_connected) and client.user:
            self._cost = self.model.estimate_cost(self._kind)

    def leaveEvent(self, a0: QEvent | None):
        self._cost = 0

    def mouseReleaseEvent(self, e: QMouseEvent | None):
        if e and e.button() == Qt.MouseButton.LeftButton:
            mode = QueueMode.none
            if bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier):
                mode = QueueMode.replace
            if bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                mode = mode | QueueMode.batch
            self.activated.emit(mode)
            e.accept()
            self.setDown(False)
        else:
            super().mouseReleaseEvent(e)

    def paintEvent(self, a0: QPaintEvent | None) -> None:
        opt = QStyleOption()
        opt.initFrom(self)
        opt.state |= QStyle.StateFlag.State_Sunken if self.isDown() else QStyle.StateFlag(0)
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
        icon_gap = 5 if pixmap_width > 0 else 0
        is_hover = opt.state & QStyle.StateFlag.State_MouseOver
        element = QStyle.PrimitiveElement.PE_PanelButtonCommand
        content_width = fm.horizontalAdvance(self._operation) + icon_gap + pixmap_width
        content_rect = rect.adjusted(int(0.5 * (rect.width() - content_width)), 0, 0, 0)
        style.drawPrimitive(element, opt, painter, self)
        style.drawItemPixmap(painter, content_rect, align, pixmap)
        content_rect = content_rect.adjusted(pixmap_width + icon_gap, 0, 0, 0)
        style.drawItemText(painter, content_rect, align, self.palette(), True, self._operation)

        cost_width = 0
        if is_hover and self._cost > 0:
            pixmap = self._cost_icon.pixmap(fm.height())
            cost_icon_width = _get_width_dip(pixmap)
            text_width = fm.horizontalAdvance(str(self._cost))
            cost_width = text_width + 16 + cost_icon_width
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
            seed_width = _get_width_dip(pixmap) + 4
            seed_rect = rect.adjusted(rect.width() - cost_width - seed_width, 0, 0, 0)
            style.drawItemPixmap(painter, seed_rect, align, pixmap)

        if is_hover and self.model.resolution_multiplier != 1:
            pixmap = self._resolution_icon.pixmap(fm.height())
            resolution_width = _get_width_dip(pixmap) + 4
            resolution_rect = rect.adjusted(
                rect.width() - cost_width - seed_width - resolution_width, 0, 0, 0
            )
            style.drawItemPixmap(painter, resolution_rect, align, pixmap)


class QueueButton(QToolButton):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._model = root.active_model
        self._hovered = False
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.clicked.connect(self._cancel)
        self._connect_model()

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model: DocumentModel):
        if self._model != model:
            Binding.disconnect_all(self._connections)
            self._model = model
            self._connect_model()

    def _connect_model(self):
        self._connections = [
            self._model.jobs.count_changed.connect(self._update),
            self._model.progress_kind_changed.connect(self._update),
        ]
        self._update()

    def enterEvent(self, event: QEnterEvent | None):
        self._hovered = True
        self._update()
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent | None):
        self._hovered = False
        self._update()
        super().leaveEvent(event)

    def _cancel(self):
        ctrl_down = QGuiApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier
        self._model.cancel(active=not ctrl_down, queued=bool(ctrl_down))

    def _update(self):
        count = self._model.jobs.count(JobState.queued)
        queued_msg = _("{count} jobs queued.", count=count)

        if self._model.progress_kind is ProgressKind.upload:
            icon = "cancel" if self._hovered else "queue-upload"
            status = _("Uploading models.") + f" {queued_msg}"
            count += 1
        elif self._model.jobs.any_executing():
            icon = "cancel" if self._hovered else "queue-active"
            status = _("Generating image.")
            if count > 0:
                status += f" {queued_msg}"
            count += 1
        elif count > 0:
            icon = "cancel" if self._hovered else "queue-waiting"
            status = queued_msg
        else:
            icon = "queue-inactive"
            status = _("Idle.")

        self.setIcon(theme.icon(icon))
        self.setText(f"{count} ")
        self.setToolTip(
            status
            + "\n"
            + _("Click to cancel the currently running job.")
            + "\n"
            + _("Ctrl/Cmd+Click to cancel all queued jobs.")
        )

    def sizeHint(self):
        original = super().sizeHint()
        fm = self.fontMetrics()
        width = original.height() * 0.75 + fm.horizontalAdvance(" 99 ") + 10
        return QSize(int(width), 12 + int(1.3 * fm.height()))


class LiveToggleButton(QPushButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setText(_("Live"))
        self.setCheckable(True)
        self.setIcon(theme.icon("play"))
        self.setToolTip(_("Start/stop live preview"))

    def minimumSizeHint(self):
        fm = self.fontMetrics()
        return QSize(fm.horizontalAdvance(self.text()) + 12, 12 + int(1.3 * fm.height()))


class ErrorBox(QFrame):
    def __init__(self, parent=None):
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

        self._recharge_button = QToolButton(self)
        self._recharge_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._recharge_button.setText(_("Charge"))
        self._recharge_button.setIcon(theme.icon("interstice"))
        self._recharge_button.clicked.connect(self._recharge)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(self._label)
        layout.addWidget(self._copy_button)
        layout.addWidget(self._recharge_button)

        self.reset()

    def reset(self, color: str = theme.red):
        self._copy_button.setVisible(False)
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
    if opt.state & QStyle.StateFlag.State_MouseOver:
        element = QStyle.PrimitiveElement.PE_PanelButtonCommand
    style.drawPrimitive(element, opt, painter, widget)
    style.drawItemPixmap(painter, rect.adjusted(4, 0, 0, 0), align, pixmap)
    if text:
        text_rect = rect.adjusted(_get_width_dip(pixmap) + 4, 0, 0, 0)
        style.drawItemText(painter, text_rect, align, widget.palette(), True, text)
    painter.translate(int(0.5 * rect.width() - 10), 0)
    style.drawPrimitive(QStyle.PrimitiveElement.PE_IndicatorArrowDown, opt, painter)
