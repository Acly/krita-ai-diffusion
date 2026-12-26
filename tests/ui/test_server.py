from unittest.mock import AsyncMock

from ai_diffusion.backend import resources
from ai_diffusion.backend.resources import Arch
from ai_diffusion.backend.server import Server, ServerState
from ai_diffusion.model.root import root
from ai_diffusion.ui.server import ServerWidget

from ..conftest import qtapp


@qtapp
async def test_install_missing_resources_without_selecting_a_workload(tmp_path, monkeypatch):
    root.init()
    server = Server(str(tmp_path))
    server.comfy_dir = tmp_path / "ComfyUI"
    server.state = ServerState.missing_resources
    widget = ServerWidget(server)
    download = AsyncMock()
    monkeypatch.setattr(server, "install", AsyncMock())
    monkeypatch.setattr(server, "download", download)
    monkeypatch.setattr(widget, "_start", AsyncMock())

    assert widget._launch_button.isEnabled()
    await widget._install()

    required = [m.id.string for m in resources.required_models if m.arch is Arch.all]
    download.assert_awaited_once_with(required, widget._handle_progress)
