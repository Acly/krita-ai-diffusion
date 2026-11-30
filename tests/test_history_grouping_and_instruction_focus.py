from dataclasses import replace
from unittest.mock import Mock

import pytest
from krita import Krita
from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtGui import QKeyEvent, QTextCursor
from PyQt5.QtWidgets import QApplication, QWidget

from ai_diffusion.document import KritaDocument
from ai_diffusion.files import FileCollection, FileLibrary
from ai_diffusion.image import Bounds
from ai_diffusion.model.jobs import JobParams
from ai_diffusion.ui.generation import GenerationWidget, HistoryWidget
from ai_diffusion.ui.region import InstructionDialog
from ai_diffusion.ui.widget import TextPromptWidget


def test_generate_options_ignore_closing_document(monkeypatch):
    native = Krita.instance().openDocument("")
    document = KritaDocument.active()
    assert document is not None and document.is_valid
    monkeypatch.setattr(native, "activeNode", lambda: None)
    monkeypatch.setattr(native, "rootNode", lambda: None)

    widget = Mock()
    widget.model.has_document = True
    widget.model.document = document
    widget.model.layers = document.layers
    GenerationWidget.update_generate_options(widget)

    widget._update_pose_studio.assert_not_called()


def test_history_groups_matching_runs_and_wildcard_batch():
    first = JobParams(
        Bounds(0, 0, 64, 64),
        "prompt",
        metadata={"steps": 20, "duration": 41.2},
        seed=1,
        batch_id="a",
    )
    same = replace(first, metadata={"steps": 20, "duration": 8.3}, seed=2, batch_id="b")
    different = replace(same, metadata={"steps": 30, "duration": 8.3})
    wildcard = replace(first, name="different evaluated prompt", batch_id="a")
    assert HistoryWidget._same_batch(first, same)
    assert HistoryWidget._same_batch(first, replace(same, metadata={"steps": 20}))
    assert not HistoryWidget._same_batch(first, different)
    assert HistoryWidget._same_batch(first, wildcard)
    assert HistoryWidget._same_batch(first, replace(same, batch_id=""))


def test_instruction_dialog_focuses_input():
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        pytest.skip("Requires QApplication")
    parent = QWidget()
    parent.show()
    dialog = InstructionDialog("previous instruction", parent)
    dialog.show()
    dialog.activateWindow()
    app.processEvents()
    assert dialog._edit.hasFocus()
    assert dialog._edit.textCursor().selectedText() == "previous instruction"
    dialog.close()
    parent.close()


def test_prompt_undo_preserves_typing_and_programmatic_replacements(monkeypatch):
    from ai_diffusion.model.root import root

    if not isinstance(QApplication.instance(), QApplication):
        pytest.skip("Requires QApplication")
    monkeypatch.setattr(
        root, "_files", FileLibrary(FileCollection(), FileCollection()), raising=False
    )
    editor = TextPromptWidget()
    changed = []
    editor.text_changed.connect(changed.append)
    editor.text = "синяя роза"
    editor.moveCursor(QTextCursor.MoveOperation.End)
    QApplication.sendEvent(
        editor,
        QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Period, Qt.KeyboardModifier.NoModifier, "."),
    )
    editor.replace_text("blue rose.")
    editor.replace_text("a blue rose in soft light.")

    for text in ["blue rose.", "синяя роза.", "синяя роза"]:
        QApplication.sendEvent(
            editor,
            QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier),
        )
        assert editor.text == changed[-1] == text
    editor.redo()
    editor.redo()
    editor.redo()
    assert editor.text == changed[-1] == "a blue rose in soft light."
    editor.close()
