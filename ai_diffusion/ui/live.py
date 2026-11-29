from __future__ import annotations

from PyQt5.QtCore import QMetaObject, QRectF, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..backend.resources import Arch
from ..image import Extent, Image
from ..localization import translate as _
from ..model.model import DocumentModel
from ..model.properties import Bind, Binding, bind
from ..model.root import root
from . import theme
from .control import ControlListWidget
from .region import ActiveRegionWidget, PromptHeader
from .widget import (
    ErrorBox,
    SeedSpinBox,
    StrengthWidget,
    StyleSelectWidget,
    WorkspaceSelectWidget,
    create_wide_tool_button,
)


class SpinnerWidget(QWidget):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setFixedSize(48, 20)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.progress = 0
        self.rotation = 0
        self.brightness = 0
        self.brightness_v = 5

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_rotation)
        self.timer.setInterval(50)  # 20 FPS animation

    def start_animation(self):
        if not self.timer.isActive():
            self.brightness = 0
            self.brightness_v = 5
            self.timer.start()
            self.show()

    def stop_animation(self):
        self.timer.stop()
        self.hide()

    def set_progress(self, progress: float):
        self.progress = progress
        self.update()

    def _update_rotation(self):
        self.rotation = (self.rotation + 20) % 360
        self.brightness = self.brightness + self.brightness_v
        if self.brightness >= 40:
            self.brightness_v = -5
        elif self.brightness <= -40:
            self.brightness_v = 5
        self.update()

    def paintEvent(self, a0):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(theme.grey)
        color = color.lighter(100 + self.brightness)

        rect = QRectF(30, 2, 16, 16)
        painter.setPen(QPen(color, 2))
        painter.drawArc(rect, self.rotation * 16, 120 * 16)  # 120 degree arc

        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)
        text = f"{int(self.progress * 100)}%"
        painter.drawText(
            2, 2, 24, 16, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text
        )


class LivePreviewArea(QLabel):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAlignment(Qt.AlignmentFlag(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft))

    def show_image(self, image: Image):
        target = Extent.from_qsize(self.size())
        img = Image.scale_to_fit(image, target)
        self.setPixmap(img.to_pixmap())
        self.setMinimumSize(256, 256)


class LiveWidget(QWidget):
    _play_icon = theme.icon("play")
    _pause_icon = theme.icon("pause")

    _record_icon = theme.icon("record")
    _record_active_icon = theme.icon("record-active")

    _model: DocumentModel
    _model_bindings: list[QMetaObject.Connection | Binding]

    def __init__(self):
        super().__init__()
        self._model = root.active_model
        self._model_bindings = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 4, 0)
        self.setLayout(layout)

        self.workspace_select = WorkspaceSelectWidget(self)

        self.active_button = QToolButton(self)
        self.active_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.active_button.setIcon(self._play_icon)
        self.active_button.setAutoRaise(True)
        self.active_button.setToolTip(_("Start/stop live preview"))
        self.active_button.clicked.connect(self.toggle_active)

        self.record_button = QToolButton(self)
        self.record_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.record_button.setIcon(self._record_icon)
        self.record_button.setAutoRaise(True)
        self.record_button.setToolTip(
            _("Start live generation and insert images as keyframes into an animation")
        )
        self.record_button.clicked.connect(self.toggle_record)

        self.apply_button = QToolButton(self)
        self.apply_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.apply_button.setIcon(theme.icon("apply"))
        self.apply_button.setAutoRaise(True)
        self.apply_button.setEnabled(False)
        self.apply_button.setToolTip(_("Copy the current result to the active layer"))
        self.apply_button.clicked.connect(self.apply_result)

        self.apply_layer_button = QToolButton(self)
        self.apply_layer_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.apply_layer_button.setIcon(theme.icon("apply-layer"))
        self.apply_layer_button.setAutoRaise(True)
        self.apply_layer_button.setEnabled(False)
        self.apply_layer_button.setToolTip(_("Create a new layer with the current result"))
        self.apply_layer_button.clicked.connect(self.apply_result_layer)

        self.style_select = StyleSelectWidget(self)

        controls_layout = QHBoxLayout()
        controls_layout.addWidget(self.workspace_select)
        controls_layout.addWidget(self.active_button)
        controls_layout.addWidget(self.record_button)
        controls_layout.addWidget(self.apply_button)
        controls_layout.addWidget(self.apply_layer_button)
        controls_layout.addWidget(self.style_select)
        layout.addLayout(controls_layout)

        self.strength_slider = StrengthWidget(parent=self)

        self.seed_input = SeedSpinBox(self)
        self.seed_input.setPrefix(_("Seed") + ": ")
        self.seed_input.setToolTip(
            _(
                "The seed controls the random part of the output. The same seed value will always produce the same result."
            )
        )

        self.random_seed_button = QToolButton(self)
        self.random_seed_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.random_seed_button.setIcon(theme.icon("random"))
        self.random_seed_button.setAutoRaise(True)
        self.random_seed_button.setToolTip(
            _("Generate a random seed value to get a variation of the image.")
        )

        self.edit_toggle = QToolButton(parent=self)
        self.edit_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.edit_toggle.setAutoRaise(True)
        self.edit_toggle.clicked.connect(self.toggle_edit)

        params_layout = QHBoxLayout()
        params_layout.addWidget(self.strength_slider)
        params_layout.addWidget(self.seed_input)
        params_layout.addWidget(self.random_seed_button)
        params_layout.addWidget(self.edit_toggle)
        layout.addLayout(params_layout)

        self.control_list = ControlListWidget(self)
        self.add_control_button = create_wide_tool_button(
            "control-add", _("Add Control Layer"), self
        )
        self.add_control_button.clicked.connect(self.create_control)
        self.add_region_button = create_wide_tool_button("region-add", _("Add Region"), self)
        self.add_region_button.clicked.connect(self.create_region)
        prompt_buttons_layout = QVBoxLayout()
        prompt_buttons_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        prompt_buttons_layout.setSpacing(2)
        prompt_buttons_layout.addWidget(self.add_region_button)
        prompt_buttons_layout.addWidget(self.add_control_button)

        self.region_widget = ActiveRegionWidget(self._model.regions, self, header=PromptHeader.icon)
        self.region_widget.is_slim = True
        self.region_widget.focused.connect(self.focus_active_region)

        self.prompt_widget = ActiveRegionWidget(self._model.regions, self, header=PromptHeader.icon)
        self.prompt_widget.is_slim = True
        self.prompt_widget.focused.connect(self.focus_root_region)

        prompt_text_layout = QVBoxLayout()
        prompt_text_layout.setSpacing(2)
        prompt_text_layout.addWidget(self.region_widget)
        prompt_text_layout.addWidget(self.prompt_widget)

        cond_layout = QHBoxLayout()
        cond_layout.addLayout(prompt_text_layout)
        cond_layout.addLayout(prompt_buttons_layout)
        layout.addLayout(cond_layout)
        layout.addWidget(self.control_list)

        self.error_box = ErrorBox(self)
        layout.addWidget(self.error_box)

        self.preview_area = LivePreviewArea(self)
        layout.addWidget(self.preview_area)

        self.spinner = SpinnerWidget(self.preview_area)
        self.spinner.hide()

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model: DocumentModel):
        if self._model != model:
            Binding.disconnect_all(self._model_bindings)
            self._model = model
            self.seed_input.setValue(model.seed)
            self._model_bindings = [
                bind(model, "workspace", self.workspace_select, "value", Bind.one_way),
                bind(model, "style", self.style_select, "value"),
                bind(model.live, "strength", self.strength_slider, "value"),
                model.seed_changed.connect(self.seed_input.update_seed),
                self.seed_input.valueChanged.connect(
                    lambda v: setattr(self._model, "seed", int(v))
                ),
                bind(model, "error", self.error_box, "error", Bind.one_way),
                model.live.is_active_changed.connect(self.update_is_active),
                model.live.is_recording_changed.connect(self.update_is_recording),
                model.live.has_result_changed.connect(self.apply_button.setEnabled),
                model.live.has_result_changed.connect(self.apply_layer_button.setEnabled),
                self.random_seed_button.clicked.connect(model.generate_seed),
                model.edit_mode_changed.connect(self.update_edit_mode),
                model.style_changed.connect(self._update_strength_visibility),
                model.progress_changed.connect(self.update_progress),
                model.live.result_available.connect(self.show_result),
                model.active_regions.active_changed.connect(self.update_region),
                model.layers.active_changed.connect(self.update_region),
            ]
            self.apply_button.setEnabled(model.live.has_result)
            self.apply_layer_button.setEnabled(model.live.has_result)
            self.prompt_widget.region = model.active_regions
            self.region_widget.root = model.active_regions
            self.strength_slider.model = model
            self._update_strength_visibility()
            self.update_edit_mode()
            self.update_region()
            self.update_is_active()
            self.update_is_recording()
            self.preview_area.clear()

    def _update_strength_visibility(self, *_args):
        self.strength_slider.setVisible(self.model.arch is not Arch.minimax_h3_image)

    def toggle_active(self):
        self.model.live.is_active = not self.model.live.is_active

    def toggle_record(self):
        self.model.live.is_recording = not self.model.live.is_recording

    def toggle_edit(self):
        self.model.edit_mode = not self.model.edit_mode

    def update_edit_mode(self):
        self.prompt_widget.region = self.model.active_regions
        self.region_widget.root = self.model.active_regions
        self.update_region()
        if self.model.edit_mode:
            self.edit_toggle.setIcon(theme.icon("workspace-generation"))
            self.edit_toggle.setToolTip(_("Switch to generate mode"))
        else:
            self.edit_toggle.setIcon(theme.icon("edit"))
            self.edit_toggle.setToolTip(_("Switch to edit mode"))

    def update_is_active(self):
        self.active_button.setIcon(
            self._pause_icon if self.model.live.is_active else self._play_icon
        )

    def update_region(self):
        regions = self.model.active_regions
        has_regions = len(regions) > 0
        self.region_widget.setVisible(has_regions)
        self.region_widget.region = regions.region_for_active_layer
        self.prompt_widget.header_style = PromptHeader.icon if has_regions else PromptHeader.none
        self.control_list.model = regions.active_or_root.control

    def focus_root_region(self):
        regions = self.model.active_regions
        if len(regions) > 0:
            regions.active = regions

    def focus_active_region(self):
        self.model.active_regions.active = self.model.active_regions.region_for_active_layer

    def create_control(self):
        self.model.active_regions.add_control()

    def create_region(self):
        self.model.active_regions.create_region_layer()

    def update_is_recording(self):
        self.record_button.setIcon(
            self._record_active_icon if self.model.live.is_recording else self._record_icon
        )

    def update_progress(self):
        if self.model.progress >= 0:
            self.spinner.set_progress(self.model.progress)
        if self.model.progress < 1:
            self.spinner.start_animation()

    def show_result(self, image: Image):
        self.spinner.stop_animation()
        self.preview_area.show_image(image)

    def resizeEvent(self, a0):
        super().resizeEvent(a0)

        # Position spinner in top-right corner of preview area
        preview_rect = self.preview_area.geometry()
        spinner_x = preview_rect.right() - self.spinner.width() - 4
        self.spinner.move(spinner_x, 4)

    def apply_result(self):
        self.model.live.apply_result()

    def apply_result_layer(self):
        self.model.live.apply_result(layer_only=True)
