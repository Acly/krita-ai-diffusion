from __future__ import annotations

import json
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

from PyQt5.QtCore import QObject, pyqtSignal

from .localization import translate as _
from .platform_tools import is_macos, is_windows
from .util import client_logger as log
from .util import encode_json, read_json_with_comments, user_data_dir


class ServerMode(Enum):
    undefined = -1
    managed = 0
    external = 1
    cloud = 2


class ServerBackend(Enum):
    cpu = (_("Run on CPU"), True)
    cuda = (_("Use CUDA (NVIDIA GPU)"), not is_macos)
    mps = (_("Use MPS (Metal Performance Shader)"), is_macos)
    directml = (_("Use DirectML (GPU)"), is_windows)
    xpu = (_("Use XPU (Intel GPU)"), not is_macos)
    rocm = (_("Use ROCm (AMD GPU)"), not is_macos)

    @staticmethod
    def supported():
        return [b for b in ServerBackend if b.value[1]]

    @staticmethod
    def default():
        if is_macos:
            return ServerBackend.mps
        else:
            return ServerBackend.cuda


class GenerationFinishedAction(Enum):
    none = _("Do Nothing")
    preview = _("Preview")
    apply = _("Apply")


class ApplyBehavior(Enum):
    replace = _("Modify active layer")
    layer = _("New layer on top")
    layer_active = _("New layer above active")


class ApplyRegionBehavior(Enum):
    none = _("Do not update regions")
    replace = _("Modify region layers")
    layer_group = _("Layer group")
    transparency_mask = _("Layer group + mask")
    no_hide = _("Layer group (don't hide)")


class PerformancePreset(Enum):
    auto = _("Automatic")
    cpu = _("CPU")
    low = _("GPU low (up to 6GB)")
    medium = _("GPU medium (6GB to 12GB)")
    high = _("GPU high (more than 12GB)")
    cloud = _("Cloud")
    custom = _("Custom")


class ImageFileFormat(Enum):
    png = "PNG (fast)"  # fast, large files
    png_small = "PNG"  # slow, smaller files
    webp = "WebP"
    webp_lossless = "WebP (lossless)"
    jpeg = "JPEG"

    @staticmethod
    def from_extension(filepath: str | Path):
        extension = Path(filepath).suffix.lower()
        if extension == ".png":
            return ImageFileFormat.png_small
        if extension == ".webp":
            return ImageFileFormat.webp
        if extension in {".jpg", ".jpeg"}:
            return ImageFileFormat.jpeg
        raise ValueError(f"Unsupported image extension: {extension}")

    @property
    def extension(self):
        if self in [ImageFileFormat.png, ImageFileFormat.png_small]:
            return "png"
        elif self in [ImageFileFormat.webp, ImageFileFormat.webp_lossless]:
            return "webp"
        else:
            return "jpg"

    @property
    def quality(self):
        if self in [ImageFileFormat.png]:
            return 85
        elif self in [ImageFileFormat.png_small]:
            return 50
        elif self in [ImageFileFormat.webp]:
            return 80
        elif self in [ImageFileFormat.webp_lossless]:
            return 100
        elif self in [ImageFileFormat.jpeg]:
            return 85
        else:
            return 85

    @property
    def no_webp_fallback(self):
        if self is ImageFileFormat.webp_lossless:
            return ImageFileFormat.png
        if self is ImageFileFormat.webp:
            return ImageFileFormat.jpeg
        return self


class PerformancePresetSettings(NamedTuple):
    batch_size: int = 4
    resolution_multiplier: float = 1.0
    max_pixel_count: int = 6
    tiled_vae: bool = False


@dataclass
class PerformanceSettings:
    batch_size: int = 4
    resolution_multiplier: float = 1.0
    max_pixel_count: int = 6
    dynamic_caching: bool = False
    tiled_vae: bool = False
    krea2_live_resolution: int = 768
    h3_live_resolution: int = 1024


class Setting:
    def __init__(self, name: str, default, desc="", help="", items=None):
        self.name = name
        self.desc = desc
        self.default = default
        self.help = help
        self.items = items

    def str_to_enum(self, s: str):
        assert isinstance(self.default, Enum)
        EnumType = type(self.default)
        try:
            return EnumType[s]
        except KeyError:
            log.warning(
                f"Invalid value '{s}' for setting '{self.name}', using default '{self.default.name}'"
            )
            log.info(f"Available options are: {', '.join(EnumType.__members__.keys())}")
            return self.default


class Settings(QObject):
    default_path = user_data_dir / "settings.json"

    language: str
    _language = Setting(
        _("Language"),
        "en",
        _("Interface language used by the plugin - requires restart!"),
    )

    auto_update: bool
    _auto_update = Setting(
        _("Enable Automatic Updates"), True, _("Check for new versions of the plugin on startup")
    )

    server_mode: ServerMode
    _server_mode = Setting(
        _("Server Management"),
        ServerMode.undefined,
        _("To generate images, the plugin connects to a ComfyUI server"),
    )

    access_token: str
    _access_token = Setting(_("Cloud Access Token"), "")

    server_path: str
    _server_path = Setting(
        _("Server Path"),
        str(user_data_dir / "server"),
        _(
            "Directory where ComfyUI will be installed. At least {size} GB of free disk space is required for a minimal installation."
        ).format(size=16),
    )

    server_components: list[str]
    _server_components = Setting("Additional server components", [])

    krea2_v2_license_revision: str
    _krea2_v2_license_revision = Setting("Accepted Krea 2 Edit V2 terms revision", "")

    krea2_v2_license_accepted_at: str
    _krea2_v2_license_accepted_at = Setting("Krea 2 Edit V2 terms acknowledgement date", "")

    server_url: str
    _server_url = Setting(
        _("Server URL"),
        "127.0.0.1:8188",
        _("URL used to connect to a running ComfyUI server. Default is 127.0.0.1:8188 (local)."),
    )

    server_backend: ServerBackend
    _server_backend = Setting(_("Server Backend"), ServerBackend.default())

    server_arguments: str
    _server_arguments = Setting(
        _("Server Arguments"), "", _("Additional command line arguments passed to the server")
    )

    server_authorization: str
    _server_authorization = Setting("ComfyUI Authorization Token", "")

    check_server_resources: bool
    _check_server_resources = Setting("Refuse connection if nodes or models are missing", True)

    selection_feather: int
    _selection_feather = Setting(
        _("Selection Feather"),
        10,
        _("The border is expanded and blurred by a fraction of selection size"),
    )

    selection_min_transition: int
    _selection_min_transition = Setting(
        "Selection minimum feather", 32, "Minimum smooth grow (feathering) in pixels for denoising"
    )

    selection_grow_offset: int
    _selection_grow_offset = Setting(
        "Selection Grow Offset",
        4,
        "Apply binary grow/dilation in pixels to denoise mask before smooth grow (feathering)",
    )

    selection_blend: int
    _selection_blend = Setting(
        _("Selection Blend"), 25, _("Transition area for alpha blending the result image")
    )

    selection_padding: int
    _selection_padding = Setting(
        _("Selection Padding"), 6, _("Minimum additional padding around the selection area")
    )

    color_match: bool
    _color_match = Setting(
        _("Color Match"),
        True,
        _("Match peripheral colors and brightness with existing content. Requires a selection."),
    )

    nsfw_filter: float
    _nsfw_filter = Setting(
        _("NSFW Filter"), 0.0, _("Attempt to filter out images with explicit content")
    )

    civitai_host: str
    _civitai_host = Setting(
        _("CivitAI Site"),
        "civitai.red",
        _(
            "Which CivitAI domain the browser talks to. Both serve the same API and"
            " the same models; civitai.red is the alternative front end."
        ),
        items=[("civitai.red", "civitai.red"), ("civitai.com", "civitai.com")],
    )

    civitai_api_key: str
    _civitai_api_key = Setting(
        _("CivitAI API Key"),
        "",
        _(
            "Personal API key from civitai.com (Account settings -> API Keys). Optional:"
            " without it the CivitAI browser still searches, but preview images of"
            " models rated R and above stay hidden."
        ),
    )

    animadex_enabled: bool
    _animadex_enabled = Setting(
        _("AnimaDex Browser"),
        True,
        _(
            "Show a button which browses the AnimaDex character and artist catalogue"
            " while an Anima style is selected"
        ),
    )

    animadex_host: str
    _animadex_host = Setting(
        _("AnimaDex Site"),
        "animadex.net",
        _(
            "Where the catalogue is read from. The site is open source - point this at a"
            " self-hosted instance (e.g. 127.0.0.1:5000) to browse it locally."
        ),
    )

    lora_preload: bool
    _lora_preload = Setting(
        _("Preload LoRA List"),
        True,
        _(
            "Load the LoRA list from Lora Manager in the background after connecting,"
            " so the LoRA browser opens without waiting"
        ),
    )

    civitai_download_root: str
    _civitai_download_root = Setting(
        _("CivitAI Download Folder"),
        "",
        _(
            "Model root that CivitAI downloads are written to. Empty means whatever"
            " Lora Manager has configured as its default."
        ),
    )

    civitai_download_subfolder: str
    _civitai_download_subfolder = Setting(
        _("CivitAI Download Subfolder"),
        "",
        _("Subfolder below the download folder, e.g. Illustrious/character"),
    )

    layer_name_model_prefix: bool
    _layer_name_model_prefix = Setting(
        _("Model Name in Layer Names"),
        True,
        _("Start the name of applied result layers with the model, e.g. [flux1-dev] prompt"),
    )

    new_seed_after_apply: bool
    _new_seed_after_apply = Setting(
        _("Live: New Seed after Apply"),
        False,
        _("Pick a new seed after copying the result to the canvas in Live mode"),
    )

    prompt_translation: str
    _prompt_translation = Setting(
        _("Prompt Translation"),
        "",
        _(
            "Translate prompts from a supported language to English on the ComfyUI CPU with QuickMT."
        ),
    )

    dictation_enabled: bool
    _dictation_enabled = Setting(
        _("Enable Dictation"), False, _("Recognize speech locally with Whisper on Windows x64")
    )

    dictation_language: str
    _dictation_language = Setting(
        _("Speech Language"), "auto", _("Use auto or a language code such as ru or en")
    )

    dictation_record_limit: int
    _dictation_record_limit = Setting(
        _("Recording Limit"), 90, _("Automatically stop and transcribe when this limit is reached")
    )

    ollama_enabled: bool
    _ollama_enabled = Setting(
        _("Prompt Enhancement"),
        False,
        _("Show a button which rewrites the prompt with a local Ollama language model"),
    )

    wangp_mcp_url: str
    _wangp_mcp_url = Setting(
        _("WanGP MCP URL"),
        "http://127.0.0.1:8000/mcp",
        _("WanGP address with Enable MCP with Web UI turned on"),
    )
    wangp_video_profiles_folder: str
    _wangp_video_profiles_folder = Setting(
        _("WanGP video profiles folder"),
        "",
        _("Folder containing the video settings saved in WanGP."),
    )
    wangp_last_video_profile: str
    _wangp_last_video_profile = Setting("Last WanGP video profile", "")
    wangp_installation_path: str
    _wangp_installation_path = Setting("WanGP installation folder", "")

    ollama_url: str
    _ollama_url = Setting(
        _("Ollama Server URL"),
        "127.0.0.1:11434",
        _("Address of the Ollama server which runs the language model"),
    )

    ollama_model: str
    _ollama_model = Setting(
        _("Language Model"),
        "",
        _("Ollama model used to generate prompts"),
    )

    ollama_keep_alive: int
    _ollama_keep_alive = Setting(
        _("Keep Model Loaded"),
        0,
        _(
            "Seconds the language model stays in VRAM after use. 0 unloads it immediately,"
            " which frees memory for image generation but costs a few seconds on the next"
            " enhancement."
        ),
    )

    ollama_free_comfy_vram: bool
    _ollama_free_comfy_vram = Setting(
        _("Free Image Model First"),
        False,
        _(
            "Unload diffusion models from VRAM before running the language model."
            " Only useful if both run on the same GPU."
        ),
    )

    ollama_temperature: float
    _ollama_temperature = Setting(
        _("Creativity"),
        0.9,
        _("Sampling temperature. Lower stays close to the input, higher invents more."),
    )

    ollama_max_tokens: int
    _ollama_max_tokens = Setting(
        _("Response Length"),
        512,
        _("Maximum number of tokens the language model may produce"),
    )

    ollama_timeout: int
    _ollama_timeout = Setting(
        _("Timeout"),
        180,
        _("Seconds to wait for a response before giving up"),
    )

    ollama_variation_count: int
    _ollama_variation_count = Setting(
        _("Variation Count"),
        4,
        _("Number of alternatives generated by the 'Variations' action"),
    )

    save_image_metadata: bool
    _save_image_metadata = Setting(
        _("Save Image Metadata"),
        False,
        _("When saving generated images from thumbnails, include metadata in the PNG"),
    )

    save_image_format: ImageFileFormat
    _save_image_format = Setting(
        _("Save Image Format"),
        ImageFileFormat.png_small,
        _("File format for saved images from thumbnails."),
    )

    save_image_quality_webp: int
    _save_image_quality_webp = Setting(
        "Save Image Quality (WebP)",
        80,
        "Quality for WebP encoding (0-100)",
    )

    save_image_quality_jpeg: int
    _save_image_quality_jpeg = Setting(
        "Save Image Quality (JPEG)",
        85,
        "Quality for JPEG encoding (0-100)",
    )

    save_image_file_name_format: str
    _save_image_file_name_format = Setting(
        _("Save Image File Name Template"),
        "{document_name}-generated-{job_timestamp}-{job_index}-{prompt}",
        "Template for naming saved images (without extension). Available keys: {keys}.".format(
            keys="{document_name}, {job_timestamp}, {current_timestamp}, {job_index}, {prompt}"
        ),
    )

    confirm_discard_image: bool
    _confirm_discard_image = Setting("Ask for confirmation when discarding images", True)

    prompt_line_count: int
    _prompt_line_count = Setting(
        _("Prompt Line Count"), 2, _("Size of the text editor for image descriptions")
    )

    prompt_line_count_live: int
    _prompt_line_count_live = Setting("Prompt Line Count (Live)", 2)

    negative_prompt_line_count: int
    _negative_prompt_line_count = Setting(
        _("Negative Prompt Line Count"), 1, _("Size of the text editor for negative prompts")
    )

    negative_prompt_line_count_live: int
    _negative_prompt_line_count_live = Setting("Negative Prompt Line Count (Live)", 1)

    show_negative_prompt: bool
    _show_negative_prompt = Setting(
        _("Negative Prompt"), False, _("Show text editor to describe things to avoid")
    )

    generation_finished_action: GenerationFinishedAction
    _generation_finished_action = Setting(
        _("Finished Generation"),
        GenerationFinishedAction.preview,
        _("Action to take when an image generation job finishes"),
    )

    show_generation_preview: bool
    krea2_live_resolution: int
    _krea2_live_resolution = Setting(
        _("Live Resolution"), 768, _("Maximum length of the long side of the Live preview.")
    )
    h3_live_resolution: int
    _h3_live_resolution = Setting(
        _("Live Resolution"), 1024, _("Maximum length of the long side of the Live preview.")
    )
    keep_live_models_loaded: bool
    _keep_live_models_loaded = Setting(
        _("Keep Krea 2 and Qwen3-VL in VRAM (experimental)"),
        False,
        _("Applies to Live Generation. Restart Managed Server after enabling this option."),
    )
    _show_generation_preview = Setting(
        _("Preview While Generating"),
        True,
        _(
            "Show intermediate results on the canvas while an image is being generated "
            "(ComfyUI previews, low resolution)"
        ),
    )

    generation_preview_interval: float
    _generation_preview_interval = Setting(
        _("Preview Update Interval"),
        0.3,
        _(
            "Minimum time between canvas updates of the preview while generating, "
            "0.1 to 5.0 seconds. Lower is smoother but costs more time per image, "
            "especially at large sizes."
        ),
    )

    show_steps: bool
    _show_steps = Setting(
        _("Show Steps"), False, _("Display the number of steps to be evaluated in the weights box.")
    )

    tag_files: list[str]
    _tag_files = Setting(
        _("Tag Auto-Completion"),
        [],
        _("Enable text completion for tags from the selected files"),
    )

    apply_behavior: ApplyBehavior
    _apply_behavior = Setting(
        _("Apply Behavior"),
        ApplyBehavior.layer,
        _("Choose how result images are applied to the canvas (generation workspaces)"),
    )

    apply_region_behavior: ApplyRegionBehavior
    _apply_region_behavior = Setting("Apply Region Behavior", ApplyRegionBehavior.layer_group)

    apply_behavior_live: ApplyBehavior
    _apply_behavior_live = Setting(
        _("Apply Behavior (Live)"),
        ApplyBehavior.replace,
        _("Choose how result images are applied to the canvas in Live mode"),
    )

    apply_region_behavior_live: ApplyRegionBehavior
    _apply_region_behavior_live = Setting(
        "Apply Region Behavior (Live)", ApplyRegionBehavior.replace
    )

    show_builtin_styles: bool
    _show_builtin_styles = Setting(_("Show pre-installed styles"), True)

    recent_styles_count: int
    _recent_styles_count = Setting(
        _("Recent Styles"),
        4,
        _("Number of most recently used styles to show at the top of the style list"),
    )

    recent_styles: list[str]
    _recent_styles = Setting(
        "Recent Styles",
        [
            "built-in/edit-flux2.json",
            "built-in/anime-illustrious.json",
            "built-in/cinematic-photo-zimage.json",
            "built-in/digital-artwork-xl.json",
        ],
    )

    favorite_styles: list[str]
    _favorite_styles = Setting("Favorite Styles", [])

    # named selections for "Generate across": name -> style filenames / checkpoint names
    style_sets: dict[str, list[str]]
    _style_sets = Setting("Style Sets", {})

    checkpoint_sets: dict[str, list[str]]
    _checkpoint_sets = Setting("Checkpoint Sets", {})

    history_size: int
    _history_size = Setting(
        _("Active History Size"),
        1000,
        _("Main memory (RAM) used for the history of generated images"),
    )

    history_storage: int
    _history_storage = Setting(
        _("Stored History Size"),
        20,
        _("Memory used to store generated images in .kra files on disk"),
    )

    history_format: ImageFileFormat
    _history_format = Setting(
        _("History Format"),
        ImageFileFormat.webp,
        _("File format for saving generated images in history"),
    )

    multi_threading: bool
    _multi_threading = Setting(
        _("Multi-Threading"),
        True,
        _("Perform certain plugin operations in background threads"),
    )

    performance_preset: PerformancePreset
    _performance_preset = Setting(
        _("Performance Preset"),
        PerformancePreset.auto,
        _("Configures performance settings to match available hardware."),
    )

    batch_size: int
    _batch_size = Setting(
        _("Maximum Batch Size"),
        4,
        _("Increase efficiency by generating multiple images at once"),
    )

    resolution_multiplier: float
    _resolution_multiplier = Setting(
        _("Resolution Multiplier"),
        1.0,
        _(
            "Scaling factor for generation. Values below 1.0 improve performance for high resolution canvas."
        ),
    )

    max_pixel_count: int
    _max_pixel_count = Setting(
        _("Maximum Pixel Count"),
        6,
        _("Maximum resolution to generate images at, in megapixels (FullHD ~ 2MP, 4k ~ 8MP)."),
    )

    dynamic_caching: bool
    _dynamic_caching = Setting(
        _("Dynamic Caching"),
        False,
        _("Re-use outputs of previous steps (First Block Cache) to speed up generation."),
    )

    tiled_vae: bool
    _tiled_vae = Setting(
        _("Tiled VAE"),
        False,
        _("Conserve memory by processing output images in smaller tiles."),
    )

    _performance_presets: ClassVar[dict[PerformancePreset, PerformancePresetSettings]] = {
        PerformancePreset.cpu: PerformancePresetSettings(
            batch_size=1,
            resolution_multiplier=1.0,
            max_pixel_count=2,
        ),
        PerformancePreset.low: PerformancePresetSettings(
            batch_size=2,
            resolution_multiplier=1.0,
            max_pixel_count=2,
            tiled_vae=True,
        ),
        PerformancePreset.medium: PerformancePresetSettings(
            batch_size=4,
            resolution_multiplier=1.0,
            max_pixel_count=6,
        ),
        PerformancePreset.high: PerformancePresetSettings(
            batch_size=6,
            resolution_multiplier=1.0,
            max_pixel_count=8,
        ),
        PerformancePreset.cloud: PerformancePresetSettings(
            batch_size=8,
            resolution_multiplier=1.0,
            max_pixel_count=6,
        ),
    }

    debug_dump_workflow: bool
    _debug_dump_workflow = Setting(
        _("Dump Workflow"),
        False,
        _("Write latest ComfyUI prompt to the log folder for test & debug"),
    )

    document_defaults: dict[str, Any]
    _document_defaults = Setting(_("Document Defaults"), {}, _("Recently used document settings"))

    last_news: str
    _last_news = Setting("Last seen news digest", "")

    # Remembered view state (thumbnail size / list-vs-grid / sort order) for the
    # browser dialogs, so they reopen the way the user last left them.
    lora_browser_size: int
    _lora_browser_size = Setting("LoRA Browser Thumbnail Size", 96)
    lora_browser_sort: str
    _lora_browser_sort = Setting("LoRA Browser Sort", "name")

    recipe_browser_size: int
    _recipe_browser_size = Setting("Recipe Browser Thumbnail Size", 128)
    recipe_browser_sort: str
    _recipe_browser_sort = Setting("Recipe Browser Sort", "name")

    style_browser_size: int
    _style_browser_size = Setting("Style Browser Thumbnail Size", 64)
    style_browser_sort: str
    _style_browser_sort = Setting("Style Browser Sort", "name")
    style_browser_view: str
    _style_browser_view = Setting("Style Browser View Mode", "list")

    checkpoint_browser_size: int
    _checkpoint_browser_size = Setting("Checkpoint Browser Thumbnail Size", 128)
    checkpoint_browser_sort: str
    _checkpoint_browser_sort = Setting("Checkpoint Browser Sort", "name")

    animadex_browser_size: int
    _animadex_browser_size = Setting("AnimaDex Browser Thumbnail Size", 128)
    animadex_browser_sort: str
    _animadex_browser_sort = Setting("AnimaDex Browser Sort", "count")
    animadex_browser_mode: str
    _animadex_browser_mode = Setting("AnimaDex Browser Mode", "characters")
    animadex_browser_source: str
    _animadex_browser_source = Setting("AnimaDex Browser Source", "auto")
    animadex_multi_format: str
    _animadex_multi_format = Setting("AnimaDex Multi-Select Format", "random")
    animadex_with_tags: bool
    _animadex_with_tags = Setting("AnimaDex Insert Tags", False)

    wildcard_browser_sort: str
    _wildcard_browser_sort = Setting("Wildcard Browser Sort", "name")

    prompt_browser_sort: str
    _prompt_browser_sort = Setting("Prompt Browser Sort", "name")

    # Folder where intermediate images are stored for debug purposes (default: None)
    debug_image_folder = os.environ.get("KRITA_AI_DIFFUSION_DEBUG_IMAGE")

    changed = pyqtSignal(str, object)

    _values: dict[str, Any]

    def __init__(self):
        super().__init__()
        self.restore(init=True)

    def __getattr__(self, name: str):
        if name in self._values:
            return self._values[name]
        return object.__getattribute__(self, name)

    def __setattr__(self, name: str, value):
        if name in self._values:
            if self._values[name] != value:
                self._values[name] = value
                if name != "document_defaults":
                    self.changed.emit(name, value)
                if name == "performance_preset":
                    self.apply_performance_preset(value)
        else:
            object.__setattr__(self, name, value)

    def restore(self, init=False):
        self.__dict__["_values"] = {
            k[1:]: v.default for k, v in Settings.__dict__.items() if isinstance(v, Setting)
        }
        if not init:
            self.server_mode = ServerMode.managed

    def save(self, path: Path | None = None):
        path = self.default_path or path
        with open(path, "w") as file:
            file.write(json.dumps(self._values, default=encode_json, indent=4))

    def load(self, path: Path | None = None):
        path = self.default_path or path
        self._migrate_legacy_settings(path)
        if not path.exists():
            self.save()  # create new file with defaults
            return

        log.info(f"Loading settings from {path}")
        try:
            contents = read_json_with_comments(path)
            legacy_profile = contents.pop("wangp_video_settings_path", "")
            if (
                "wangp_video_profiles_folder" not in contents
                and isinstance(legacy_profile, str)
                and legacy_profile.strip()
            ):
                profile = Path(legacy_profile)
                contents["wangp_video_profiles_folder"] = str(profile.parent)
                contents["wangp_last_video_profile"] = profile.name
            for k, v in contents.items():
                setting: Setting | None = getattr(Settings, f"_{k}", None)
                if setting is not None:
                    if isinstance(setting.default, Enum):
                        self._values[k] = setting.str_to_enum(v)
                    elif isinstance(setting.default, type(v)):
                        self._values[k] = v
                    else:
                        log.error(f"{path}: {v} is not a valid value for '{k}'")
                        self._values[k] = setting.default
        except Exception as e:
            log.error(f"Failed to load settings: {e}")

    def apply_performance_preset(self, preset: PerformancePreset):
        if preset not in [PerformancePreset.custom, PerformancePreset.auto]:
            for k, v in self._performance_presets[preset]._asdict().items():
                self._values[k] = v

    def __iter__(self):
        return iter(self._values.items())

    def _migrate_legacy_settings(self, path: Path):
        if path == self.default_path:
            legacy_path = Path(__file__).parent / "settings.json"
            if legacy_path.exists() and not path.exists():
                try:
                    legacy_path.rename(path)
                    log.info(f"Migrated settings from {legacy_path} to {path}")
                except Exception as e:
                    log.warning(f"Failed to migrate settings from {legacy_path} to {path}: {e}")


settings = Settings()
