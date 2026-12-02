from __future__ import annotations

import asyncio
import re
import time
import uuid
import weakref
from collections import deque
from collections.abc import Callable
from copy import copy
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, NamedTuple

from PyQt5.QtCore import QMetaObject, QObject, Qt, QUuid, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QImage, QPainter

from .. import eventloop, media_storage, util
from ..backend import model_licenses, moss_layout, pov, resolution, workflow
from ..backend.api import (
    CheckpointInput,
    ConditioningInput,
    ControlInput,
    CustomWorkflowInput,
    FillMode,
    ImageInput,
    InpaintContext,
    InpaintMode,
    InpaintParams,
    LoraInput,
    SamplingInput,
    SegmentInput,
    SegmentMode,
    UpscaleInput,
    WorkflowInput,
    WorkflowKind,
)
from ..backend.client import (
    Client,
    ClientEvent,
    ClientMessage,
    ClientOutput,
    filter_supported_styles,
    is_style_supported,
    resolve_arch,
)
from ..backend.comfy_client import ComfyClient
from ..backend.dictation import dictation
from ..backend.network import NetworkError
from ..backend.resolution import compute_bounds, compute_relative_bounds
from ..backend.resources import ControlMode
from ..document import Document, KritaDocument, SelectionModifiers
from ..files import FileLibrary
from ..image import BlendMode, Bounds, DummyImage, Extent, Image, ImageCollection, Mask
from ..layer import Layer, LayerType, RestoreActiveLayer
from ..localization import translate as _
from ..pose import Pose
from ..pose_studio import PoseScene
from ..settings import (
    ApplyBehavior,
    ApplyRegionBehavior,
    GenerationFinishedAction,
    ImageFileFormat,
    ServerBackend,
    ServerMode,
    settings,
)
from ..style import Arch, Style, Styles
from ..text import (
    create_ai_generated_xmp,
    create_img_metadata,
    eval_wildcards,
    extract_layers,
    extract_reference_mentions,
    pattern_lora,
    sanitize_reference_name,
    strip_prompt_comments,
)
from ..util import PluginError, clamp, ensure, trim_text, unique
from ..util import client_logger as log
from ..vnccs_pose import render_vnccs_pose
from .connection import Connection, ConnectionState
from .control import ControlLayer
from .custom_workflow import (
    CustomGenerationMode,
    CustomWorkspace,
    WorkflowCollection,
    get_inpaint_context,
)
from .jobs import Job, JobKind, JobParams, JobQueue, JobRegion, JobState
from .properties import ObservableProperties, Property
from .region import Region, RegionLink, RootRegion, get_region_inpaint_mask, process_regions

_inpaint_context_text = {
    InpaintContext.automatic: "Automatic Context",
    InpaintContext.mask_bounds: "Selection Bounds",
    InpaintContext.entire_image: "Entire Image",
}


class QueueMode(Enum):
    back = 0
    front = 1
    replace = 2


class Workspace(Enum):
    generation = 0
    upscaling = 1
    live = 2
    animation = 3
    custom = 4


class ProgressKind(Enum):
    generation = 0
    upload = 1


class ErrorKind(Enum):
    none = 0
    plugin_error = 100
    server_error = 200
    insufficient_funds = 201
    warning = 300
    incompatible_lora = 301
    validation_warning = 302
    resolution_warning = 303

    @property
    def is_warning(self):
        return self.value >= ErrorKind.warning.value


class Error(NamedTuple):
    kind: ErrorKind
    message: str
    data: dict[str, Any] | None = None

    def __bool__(self):
        return self.kind is not ErrorKind.none

    @staticmethod
    def from_string(s: str, fallback: ErrorKind | None = None):
        kind = ErrorKind[s] if s in ErrorKind.__members__ else fallback or ErrorKind.warning
        return Error(kind, s)


no_error = Error(ErrorKind.none, "")


class DocumentModel(QObject, ObservableProperties):
    """Represents diffusion workflows for a specific Krita document. Stores all inputs related to
    image generation. Launches generation jobs. Listens to server messages and keeps a
    list of finished, currently running and enqueued jobs.
    """

    workspace = Property(Workspace.generation, setter="set_workspace", persist=True)
    style = Property(Styles.list().default, setter="set_style", persist=True)
    strength = Property(1.0, persist=True)
    region_only = Property(False, persist=True)
    edit_mode = Property(False, persist=True)
    edit_source_layer_id = Property("", persist=True)
    batch_count = Property(1, persist=True)
    loop_generate = Property(False, setter="set_loop_generate")
    seed = Property(0, persist=True)
    fixed_seed = Property(False, setter="set_fixed_seed", persist=True)
    seed_increment = Property(False, setter="set_seed_increment", persist=True)
    resolution_multiplier = Property(1.0, persist=True)
    pose_studio_state = Property("", persist=True)
    pose_studio_enabled = Property(False, persist=True)
    pose_studio_upscale = Property(False, persist=True)
    queue_mode = Property(QueueMode.back, persist=True)
    translation_enabled = Property(True, persist=True)
    layer_count = Property(4, persist=True)
    progress_kind = Property(ProgressKind.generation)
    progress = Property(0.0)
    progress_status = Property("")  # what the server is working on, eg. "Step 12/30"
    error = Property(no_error)

    workspace_changed = pyqtSignal(Workspace)
    style_changed = pyqtSignal(Style)
    strength_changed = pyqtSignal(float)
    region_only_changed = pyqtSignal(bool)
    edit_mode_changed = pyqtSignal(bool)
    edit_source_layer_id_changed = pyqtSignal(str)
    batch_count_changed = pyqtSignal(int)
    loop_generate_changed = pyqtSignal(bool)
    seed_changed = pyqtSignal(int)
    fixed_seed_changed = pyqtSignal(bool)
    seed_increment_changed = pyqtSignal(bool)
    resolution_multiplier_changed = pyqtSignal(float)
    pose_studio_state_changed = pyqtSignal(str)
    pose_studio_enabled_changed = pyqtSignal(bool)
    pose_studio_upscale_changed = pyqtSignal(bool)
    queue_mode_changed = pyqtSignal(QueueMode)
    translation_enabled_changed = pyqtSignal(bool)
    layer_count_changed = pyqtSignal(int)
    progress_kind_changed = pyqtSignal(ProgressKind)
    progress_changed = pyqtSignal(float)
    progress_status_changed = pyqtSignal(str)
    error_changed = pyqtSignal(Error)
    modified = pyqtSignal(QObject, str)

    def __init__(self, document: Document, connection: Connection, workflows: WorkflowCollection):
        super().__init__()
        self._doc = document
        self._connection = connection
        self._layer: Layer | None = None
        self._layer_is_live_preview = False
        self._live_preview_autosave: bool | None = None
        self._preview_job_id: str | None = None  # job whose sampler preview is on the canvas
        self._auto_select = False  # selection is being changed by the model, not the user
        self._browsing = False  # user picked a result, don't take over the canvas
        # set while comparing models: drops LoRAs that don't fit the checkpoint under test
        self.lora_filter: Callable[[str], bool] | None = None
        self.generate_seed()
        self.jobs = JobQueue()
        self.regions = RootRegion(self)
        self.edit_regions = RootRegion(self)
        self.inpaint = CustomInpaint()
        self.upscale = UpscaleWorkspace(self)
        self.live = LiveWorkspace(self)
        self.live_generation = LiveGeneration(self)
        self.animation = AnimationWorkspace(self)
        self.custom = CustomWorkspace(workflows, self._generate_custom, self.jobs)
        self._style_connection: QMetaObject.Connection | None = None

        self.jobs.selection_changed.connect(self._on_selection_changed)
        self.jobs.job_finished.connect(self._continue_loop_generate)
        connection.state_changed.connect(self._init_on_connect)
        connection.error_changed.connect(self._forward_error)
        self.custom.validation_error_changed.connect(self._forward_validation_error)
        Styles.list().changed.connect(self._init_on_connect)
        self._init_on_connect()

    def _init_on_connect(self):
        if self._connection.state is not ConnectionState.connected:
            return
        if client := self._connection.client_if_connected:
            styles = filter_supported_styles(Styles.list().filtered(), client)
            if self.style not in styles and len(styles) > 0:
                self.style = styles[0]
            if self.upscale.upscaler == "":
                self.upscale.upscaler = client.models.default_upscaler

    def _forward_error(self, error: str):
        self.report_error(error or no_error)

    def _forward_validation_error(self, error: str):
        if error:
            self.report_error(Error(ErrorKind.validation_warning, error))
        elif self.error.kind is ErrorKind.validation_warning:
            self.clear_error()

    def generate(self):
        client = self._connection.client_if_connected
        if isinstance(client, ComfyClient) and (token := client.video_pause_token) is not None:
            if (
                self.error.kind is ErrorKind.warning
                and (self.error.data or {}).get("wangp") is token
            ):
                client.resume_during_video()
            else:
                self.error = Error(
                    ErrorKind.warning,
                    _(
                        "WanGP is generating video. Running image generation at the same time may slow it down. Click Generate again to proceed."
                    ),
                    {"wangp": token},
                )
                return
        self._browsing = False  # user wants to see the new generation
        self._generate(self.queue_mode, allow_resolution_retry=True)

    @property
    def pov_available(self):
        client = self._connection.client_if_connected
        if not self.has_document or client is None:
            return False
        if self.arch is Arch.minimax_h3_image:
            return (
                settings.server_mode is not ServerMode.cloud
                and pov.h3_checkpoint(client.models) is not None
            )
        return (
            pov.pov_component in settings.server_components
            and settings.server_mode is ServerMode.managed
            and settings.server_backend is ServerBackend.cuda
            and self.arch is Arch.krea2
            and pov.available_models(client.models) is not None
        )

    @property
    def pov_in_progress(self):
        return any(
            job.params.workflow_kind is WorkflowKind.pov
            and job.state in (JobState.queued, JobState.executing)
            for job in self.jobs
        )

    def make_povs(self, vertical: bool = False):
        if not self.pov_available or self.pov_in_progress:
            return
        models = self._connection.client.models
        arch = self.arch
        lora = ""
        try:
            bounds = Bounds.from_extent(self._doc.extent)
            source = self._get_current_image(bounds)
            extent = (
                source.extent.scale_keep_aspect(Extent(1280, 1280))
                if (source.extent.longest_side > 1280)
                else source.extent
            )
            extent = extent.at_least(16).multiple_of(16)
            images = ImageInput.from_extent(extent)
            images.initial_image = Image.scale(source, extent)
            images.extent.target = bounds.extent
            if arch is Arch.minimax_h3_image:
                checkpoint = ensure(pov.h3_checkpoint(models))
            else:
                checkpoint, lora = ensure(pov.available_models(models))
        except (ValueError, util.PluginError) as error:
            self.report_error(str(error))
            return

        self.clear_error()
        self._browsing = False
        batch_id = uuid.uuid4().hex
        seed = self.seed if self.fixed_seed else workflow.generate_seed()
        regions = self.active_regions
        positive = regions.active_or_root.positive
        negative = regions.negative if regions.negative_enabled else ""
        loras = []
        steps = 6
        try:
            if arch is Arch.minimax_h3_image:
                description, loras = workflow.prepare_h3_pov_prompt(
                    positive, seed, self.active_style, models, FileLibrary.instance()
                )
            else:
                description, prompt_loras = workflow.prepare_pov_prompt(
                    positive, seed, lora, models
                )
                loras = [LoraInput(lora, 1.0), *prompt_loras]
                steps = 8
        except (ValueError, PluginError, OSError) as error:
            self.report_error(str(error))
            return
        context = ConditioningInput(
            description,
            pattern_lora.sub("", eval_wildcards(strip_prompt_comments(negative), seed)).strip(),
            language=self.prompt_translation_language,
        )
        model = CheckpointInput(checkpoint, arch, loras=loras)
        sampling = SamplingInput("euler", "simple", 1.0, steps, seed=seed)
        jobs = []
        views = pov.pov_vertical_views if vertical else pov.pov_views
        for name, view in views:
            params = JobParams(
                bounds,
                f"Make POVs · {name}",
                seed=seed,
                batch_id=batch_id,
                workflow_kind=WorkflowKind.pov,
            )
            params.set_style(self.active_style, checkpoint)
            params.metadata.update(
                camera=asdict(view),
                steps=sampling.total_steps,
                cfg=sampling.cfg_scale,
                sampler=sampling.sampler,
                scheduler=sampling.scheduler,
                loras=[{"name": item.name, "weight": item.strength} for item in model.loras],
                prompt=positive,
                negative_prompt=negative,
            )
            request = WorkflowInput(
                WorkflowKind.pov,
                images=images,
                models=model,
                sampling=sampling,
                conditioning=context,
                camera_view=view,
                nsfw_filter=settings.nsfw_filter,
            )
            jobs.append((self.jobs.add(JobKind.diffusion, params), request))
        eventloop.run(self._enqueue_povs(jobs))

    async def _enqueue_povs(self, jobs: list[tuple[Job, WorkflowInput]]):
        for job, request in jobs:
            if job not in self.jobs:
                continue
            try:
                await self._enqueue_job(job, request)
            except Exception as error:
                if job in self.jobs:
                    self.jobs.remove(job)
                self.report_error(str(error))

    def generate_across(self, apply_each: list, seed: int, restore):
        """Run the current prompt/settings once per configuration, all with the same
        seed so the config is the only variable (used for style/checkpoint sweeps).
        `apply_each` is a list of callables, each mutating the setup before a generate;
        `restore` puts the mutated state back afterwards."""
        original_fixed, original_increment, original_seed = (
            self.fixed_seed,
            self.seed_increment,
            self.seed,
        )
        self.fixed_seed = True
        self.seed = seed
        try:
            for apply in apply_each:
                apply()
                # generate() reads the config synchronously before enqueuing, so
                # mutating it between calls queues one batch per configuration
                self._browsing = False
                self._generate(self.queue_mode)
        finally:
            restore()
            self.fixed_seed = original_fixed
            self.seed_increment = original_increment
            self.seed = original_seed

    def generate_replace(self):
        self._browsing = False
        self._generate(QueueMode.replace, allow_resolution_retry=True)

    def set_loop_generate(self, value: bool):
        was_active = self._loop_generate
        self._loop_generate = value
        self.loop_generate_changed.emit(value)
        if value and not was_active:
            self._generate(self.queue_mode)

    def _continue_loop_generate(self, job: Job):
        if not self._loop_generate or job.kind is not JobKind.diffusion:
            return
        pending = self.jobs.count(JobState.queued) + self.jobs.count(JobState.executing)
        if pending == 0:
            self._generate(self.queue_mode)

    def _generate(self, queue_mode: QueueMode, allow_resolution_retry=False):
        """Enqueue image generation for the current setup."""
        ok, msg = self._doc.check_color_mode()
        if not ok and msg:
            self.report_error(msg)
            self.loop_generate = False
            return

        try:
            input, job_params, cond_orig, prompt_loras_0 = self._prepare_workflow()
        except Exception as e:
            self.report_error(util.log_error(e))
            self.loop_generate = False
            return
        if self._warn_edit_resolution(input, queue_mode, allow_resolution_retry):
            self.loop_generate = False
            return
        self.clear_error()
        if self.live_generation.is_active:
            self.live_generation.suspend()
        jobs = self.enqueue_jobs(
            input,
            JobKind.diffusion,
            job_params,
            cond_orig,
            self.batch_count,
            queue_mode,
            prompt_loras_0=prompt_loras_0,
        )
        eventloop.run(_report_errors(self, jobs))
        self._advance_seed_increment(self.batch_count)

    def _warn_edit_resolution(self, input: WorkflowInput, mode: QueueMode, allow_retry: bool):
        if (
            input.models is None
            or input.models.version is not Arch.moss
            or input.conditioning is None
            or not input.conditioning.edit_reference
            or input.kind not in (WorkflowKind.refine, WorkflowKind.refine_region)
        ):
            return False
        client = self._connection.client
        vram = client.device_info.vram
        extent = input.extent.initial
        multiplier = self._performance_settings(client).resolution_multiplier
        suggestion = resolution.suggested_edit_resolution(
            input.models.version, extent, vram, multiplier, input.batch_count
        )
        if suggestion is None:
            return False
        details = {
            "checkpoint": input.models.checkpoint,
            "extent": extent,
            "vram": vram,
            "batch_size": input.batch_count,
            "multiplier": multiplier,
            "queue_mode": mode,
        }
        if (
            allow_retry
            and self.error.kind is ErrorKind.resolution_warning
            and self.error.data == details
        ):
            return False
        if suggestion == 1.0 and client.performance_settings.resolution_multiplier > 1.0:
            suggestion = 0.9
        hint = (
            _("Try setting Resolution to {multiplier}×.", multiplier=f"{suggestion:.1f}")
            if suggestion < multiplier
            else _("Try lowering the batch size or using a smaller source image.")
        )
        message = _(
            "MOSS Edit at {width} × {height} with {vram} GB VRAM may be slow or run out of memory.",
            width=extent.width,
            height=extent.height,
            vram=vram,
        )
        message = " ".join((message, hint, _("Click the generation button again to continue.")))
        self.report_error(Error(ErrorKind.resolution_warning, message, details))
        return True

    def _prepare_workflow(self, dryrun=False, *, seed: int | None = None, fast_preview=False):
        arch = self.arch
        use_pose = (
            not dryrun
            and self.pose_studio_available
            and self.pose_studio_enabled
            and bool(self.pose_studio_state)
        )
        workflow_kind = WorkflowKind.generate
        strength = self.strength
        if arch in (Arch.qwen_l, Arch.minimax_h3_image) or (
            arch in (Arch.krea2, Arch.moss) and use_pose
        ):
            strength = 1.0
        if strength < 1.0 or self.is_editing:
            workflow_kind = WorkflowKind.refine
        client = self._connection.client
        image = None
        inpaint_mode: InpaintMode | None = None
        inpaint = None
        extent = self._doc.extent
        regions = self.active_regions
        region_layer = None

        smod = get_selection_modifiers(arch, self.inpaint.mode, strength)
        moss_box_edit = (
            arch is Arch.moss and self.is_editing and moss_layout.has_boxes(regions.positive)
        )
        mask, selection_bounds = (
            (None, None) if moss_box_edit else self._doc.create_mask_from_selection(smod)
        )
        bounds = Bounds(0, 0, *extent)
        if not moss_box_edit and mask is None:  # Check for region inpaint
            region_layer = regions.get_active_region_layer(use_parent=not self.region_only)
            if not region_layer.is_root:
                mask = get_region_inpaint_mask(region_layer, extent)
                bounds = mask.bounds
                inpaint_mode = InpaintMode.add_object
        elif mask is not None:  # Selection inpaint or refine
            bounds = compute_bounds(extent, mask.bounds if mask else None, workflow_kind)
            bounds = self.inpaint.get_context(self, mask) or bounds
            inpaint_mode = self.resolve_inpaint_mode()

        if not dryrun:
            if moss_box_edit:
                conditioning = ConditioningInput(
                    regions.positive, regions.negative, control=regions.control.to_api(bounds)
                )
                job_regions = []
            else:
                conditioning, job_regions = process_regions(regions, bounds, region_layer)
            conditioning.language = self.prompt_translation_language
        else:
            conditioning, job_regions = ConditioningInput("", ""), []

        if seed is None:
            seed = (
                self.seed if (self.fixed_seed or self.seed_increment) else workflow.generate_seed()
            )
        ref_layers: dict[str, int] | None = None
        if not dryrun:
            if use_pose and arch is Arch.krea2:
                if mask is not None:
                    raise PluginError(
                        _(
                            "Krea 2 Pose Studio requires full-frame generation or editing. Clear the selection or turn off Pose Studio."
                        )
                    )
                nodes = client.models.node_inputs
                if nodes and not all(
                    node in nodes for node in ("Krea2EditGroundedEncode", "Krea2EditModelPatch")
                ):
                    raise PluginError(
                        _("Install the Krea 2 Edit nodes to use Pose Studio with Krea 2.")
                    )
            conditioning, ref_layers = self._add_reference_layers(
                conditioning,
                use_source=arch is Arch.minimax_h3_image and mask is not None,
            )
            if use_pose:
                conditioning.pose_guide = render_vnccs_pose(
                    self.pose_studio_state
                ) or PoseScene.load(self.pose_studio_state).render(
                    extent if mask is None else bounds.extent
                )
                conditioning.pose_upscale = arch is Arch.krea2 and self.pose_studio_upscale

        original_conditioning = conditioning
        inpaint_instruction = inpaint_mode if strength == 1.0 else None
        conditioning, loras, prompt_meta = workflow.prepare_prompts(
            conditioning, self.style, seed, arch, inpaint_instruction, ref_layers
        )

        if mask is not None or workflow_kind is WorkflowKind.refine:
            image = (
                (
                    self._get_edit_image(bounds)
                    if self.is_editing
                    else self._get_current_image(bounds)
                )
                if not dryrun
                else DummyImage(bounds.extent)
            )

        if mask is not None:
            if workflow_kind is WorkflowKind.generate:
                workflow_kind = WorkflowKind.inpaint
            elif workflow_kind is WorkflowKind.refine:
                workflow_kind = WorkflowKind.refine_region

            bounds, mask.bounds = compute_relative_bounds(bounds, mask.bounds)

            assert inpaint_mode is not None
            if inpaint_mode is InpaintMode.custom:
                inpaint = self.inpaint.get_params(mask, self.is_editing)
            else:
                inpaint = workflow.detect_inpaint(
                    inpaint_mode, mask.bounds, arch, conditioning, strength
                )
            inpaint = calc_selection_pre_process(inpaint, selection_bounds, smod)

        custom_inpaint_meta = None
        if inpaint_mode is InpaintMode.custom:
            ctx = self.inpaint.context
            if ctx is InpaintContext.layer_bounds:
                layer = self.layers.find(self.inpaint.context_layer_id)
                context_label = layer.name if layer else "Layer"
            else:
                context_label = _inpaint_context_text.get(ctx, ctx.name)
            custom_inpaint_meta = {
                "seamless": self.inpaint.use_inpaint,
                "focus": self.inpaint.use_prompt_focus,
                "fill": self.inpaint.fill.name,
                "context": context_label,
                "edit": self.is_editing,
            }

        input = workflow.prepare(
            workflow_kind,
            image or extent,
            conditioning,
            self.active_style,
            seed,
            client.models,
            FileLibrary.instance(),
            self._performance_settings(client),
            mask=mask,
            strength=strength,
            loras=self._edit_loras(loras),
            inpaint=inpaint,
            layer_count=self.layer_count,
            fast_preview=fast_preview,
        )
        if self.lora_filter is not None and input.models:
            adapter = workflow.find_live_lora(client.models, arch) if fast_preview else None
            input.models.loras = [
                lora
                for lora in input.models.loras
                if lora.name == adapter
                or (
                    fast_preview
                    and arch is Arch.moss
                    and self.is_editing
                    and moss_layout.is_edit_lora(lora.name)
                )
                or self.lora_filter(lora.name)
            ]
        loras = input.models.loras if input.models else []
        job_name = prompt_meta.get("prompt_eval", prompt_meta["prompt"])
        job_params = JobParams(bounds, job_name, regions=job_regions)
        job_params.set_style(self.active_style, ensure(input.models).checkpoint)
        job_params.set_control(regions.control)
        job_params.inpaint_mode = inpaint_mode
        # workflow_kind is set centrally in enqueue_jobs() (params.workflow_kind = input.kind)
        job_params.ref_layers = ref_layers
        job_params.is_layered = arch is Arch.qwen_l
        job_params.metadata.update(prompt_meta)
        job_params.metadata["loras"] = [{"name": l.name, "weight": l.strength} for l in loras]
        job_params.metadata["strength"] = strength
        if custom_inpaint_meta is not None:
            job_params.metadata["custom_inpaint"] = custom_inpaint_meta
        return input, job_params, original_conditioning, loras

    async def enqueue_jobs(
        self,
        input: WorkflowInput,
        kind: JobKind,
        params: JobParams,
        original_cond: ConditioningInput | None = None,
        count: int = 1,
        queue_mode: QueueMode | None = None,
        prompt_loras_0: list | None = None,
    ):
        if kind is not JobKind.live_preview:
            dictation.cancel()
        sampling = ensure(input.sampling)
        params.has_mask = input.images is not None and input.images.hires_mask is not None
        params.batch_id = uuid.uuid4().hex
        params.workflow_kind = input.kind
        queue_mode = queue_mode or self.queue_mode

        if queue_mode is QueueMode.replace:
            if to_cancel := self.clear_queued():
                await self._connection.client.cancel(to_cancel)
            queue_mode = QueueMode.back

        prompt_lora_names_0 = {l.name for l in (prompt_loras_0 or [])}
        base_loras = [
            l
            for l in (input.models.loras if input.models else [])
            if l.name not in prompt_lora_names_0
        ]

        for i in range(count):
            seed = sampling.seed + i * settings.batch_size
            params.seed = seed
            if i > 0:
                input = replace(input, sampling=replace(sampling, seed=seed))
                if original_cond:  # re-evaluate wildcards in prompts after the seed change
                    next_prompt = workflow.prepare_prompts(
                        original_cond,
                        self.style,
                        seed,
                        self.arch,
                        params.inpaint_mode,
                        params.ref_layers,
                        batch_index=i,
                    )
                    input.conditioning = next_prompt.conditioning
                    params.metadata = params.metadata | next_prompt.metadata
                    params.name = params.metadata.get("prompt_eval", params.name)
                    if prompt_loras_0 is not None:
                        job_loras = unique(base_loras + next_prompt.loras, key=lambda l: l.name)
                        params.metadata["loras"] = [
                            {"name": l.name, "weight": l.strength} for l in job_loras
                        ]
                        job_models = copy(ensure(input.models))
                        job_models.loras = job_loras
                        input = replace(input, models=job_models)
            job = self.jobs.add(kind, copy(params))
            await self._enqueue_job(job, input, front=queue_mode is QueueMode.front)

        if self.workspace is not Workspace.custom:
            self._track_style_usage(self.style)

    async def _enqueue_job(self, job: Job, input: WorkflowInput, front: bool = False):
        try:
            if input.models is not None and any(
                Path(lora.name.replace("\\", "/")).name.lower() in model_licenses.model_filenames
                for lora in input.models.loras
            ):
                from ..ui.model_licenses import confirm_krea2_terms

                if not confirm_krea2_terms():
                    raise util.PluginError("Krea 2 Edit V2 model terms were not accepted.")
                if settings.server_mode is ServerMode.managed:
                    model_licenses.install_documents(
                        Path(settings.server_path),
                        accepted_at=settings.krea2_v2_license_accepted_at,
                    )
            if settings.server_mode in (ServerMode.external, ServerMode.cloud):
                media_storage.require_external_acceptance(
                    settings.server_url if settings.server_mode is ServerMode.external else "cloud"
                )
            if input.custom_workflow is not None:
                media_storage.require_workflow_acceptance(input.custom_workflow.workflow)
        except util.PluginError:
            self.jobs.remove(job)
            raise
        if not self.jobs.any_executing():
            self.progress = 0.0
        client = self._connection.client
        job.id = await client.enqueue(input, front)

    def _prepare_upscale_image(self, dryrun=False):
        client = self._connection.client
        extent = self._doc.extent
        image = self._doc.get_image(Bounds(0, 0, *extent)) if not dryrun else DummyImage(extent)
        params = self.upscale.params
        params.upscale.model = params.upscale.model or client.models.default_upscaler
        if params.upscale.model not in client.models.upscalers:
            msg = _("The upscale model used by the document is not available on the server")
            self.report_error(Error(ErrorKind.warning, msg + f": {params.upscale.model}"))
            self.upscale.upscaler = params.upscale.model = client.models.default_upscaler
        bounds = Bounds(0, 0, *self._doc.extent)
        sys_prompt = "4k uhd"
        if self.arch.is_edit:
            sys_prompt = "Enhance image quality. Preserve original content."

        if params.use_prompt and not dryrun:
            conditioning, job_regions = process_regions(self.regions, bounds, min_coverage=0)
            conditioning.language = self.prompt_translation_language
            for region in job_regions:
                region.bounds = Bounds.scale(region.bounds, params.factor)
        else:
            conditioning, job_regions = ConditioningInput(sys_prompt), []
        models = client.models.for_arch(self.arch)
        has_unblur = models.find_control(ControlMode.blur) is not None
        if has_unblur and params.unblur_strength > 0.0:
            control = ControlInput(ControlMode.blur, None, params.unblur_strength)
            conditioning.control.append(control)

        if params.use_diffusion:
            input = workflow.prepare(
                WorkflowKind.upscale_tiled,
                image,
                conditioning,
                self.style,
                params.seed,
                client.models,
                FileLibrary.instance(),
                self._performance_settings(client),
                strength=params.strength,
                upscale_factor=params.factor,
                upscale=params.upscale,
            )
        else:
            input = workflow.prepare_upscale_simple(image, params.upscale.model, params.factor)

        target_bounds = Bounds(0, 0, *params.target_extent)
        name = f"{target_bounds.width}x{target_bounds.height}"
        job_params = JobParams(target_bounds, name, seed=params.seed, regions=job_regions)
        job_params.workflow_kind = (
            WorkflowKind.upscale_tiled if params.use_diffusion else WorkflowKind.upscale_simple
        )
        return input, job_params

    def upscale_image(self):
        try:
            self.clear_error()
            inputs, job_params = self._prepare_upscale_image()
            job = self.jobs.add(JobKind.upscaling, job_params)
        except Exception as e:
            self.report_error(util.log_error(e))
            return

        self.upscale.set_in_progress(True)
        eventloop.run(_report_errors(self, self._enqueue_job(job, inputs)))

        self._doc.resize(job.params.bounds.extent)
        self.upscale.target_extent_changed.emit(self.upscale.target_extent)

    def estimate_cost(self, kind=JobKind.diffusion):
        try:
            if kind is JobKind.diffusion:
                input, _, _, _ = self._prepare_workflow(dryrun=True)
            elif kind is JobKind.upscaling:
                input, _ = self._prepare_upscale_image(dryrun=True)
            else:
                return 0
            return input.cost * self.batch_count
        except Exception as e:
            util.client_logger.warning(f"Failed to estimate workflow cost: {type(e)} {e!s}")
            return 0

    def generate_live(self):
        input, job_params = self._prepare_live_workflow()
        eventloop.run(_report_errors(self, self._generate_live(input, job_params)))

    def _prepare_live_workflow(self):
        is_h3_image = self.arch is Arch.minimax_h3_image
        strength = 1.0 if is_h3_image else self.live.strength
        workflow_kind = WorkflowKind.generate
        if strength < 1.0 or self.is_editing:
            workflow_kind = WorkflowKind.refine
        client = self._connection.client
        min_mask_size = 512 if self.arch is Arch.sd15 else 800
        extent = self._doc.extent
        regions = self.active_regions
        region_layer = None
        job_regions: list[JobRegion] = []
        inpaint = InpaintParams(InpaintMode.fill, Bounds(0, 0, *extent))

        image = None
        smod = get_selection_modifiers(self.arch, inpaint.mode, strength, min_mask_size)
        mask, selection_bounds = self._doc.create_mask_from_selection(smod)
        inpaint = calc_selection_pre_process(inpaint, selection_bounds, smod)

        bounds = Bounds(0, 0, *self._doc.extent)
        region_layer = regions.get_active_region_layer(use_parent=False)
        if mask is None and region_layer.bounds != bounds:
            mask = get_region_inpaint_mask(region_layer, extent, min_size=min_mask_size)
            free_space = mask.bounds.extent - region_layer.compute_bounds().extent
            inpaint.grow = clamp(free_space.shortest_side // 2, 8, 128)
            inpaint.feather = inpaint.grow // 2
            inpaint.blend = max(inpaint.feather // 2, 15)

        if mask is not None:
            workflow_kind = WorkflowKind.refine_region
            bounds, mask.bounds = compute_relative_bounds(mask.bounds, mask.bounds)
            if is_h3_image:
                inpaint.target_bounds = mask.bounds
        if mask is not None or workflow_kind is WorkflowKind.refine:
            if is_h3_image and self.is_editing:
                image = self._get_edit_image(bounds)
            else:
                image = self._get_current_image(bounds, exclude_internal=False)

        conditioning, job_regions = process_regions(regions, bounds)
        conditioning.language = self.prompt_translation_language
        conditioning, ref_layers = self._add_reference_layers(
            conditioning, use_source=is_h3_image and mask is not None
        )
        conditioning, loras, _ = workflow.prepare_prompts(
            conditioning, self.style, self.seed, self.arch, None, ref_layers, is_live=True
        )

        input = workflow.prepare(
            workflow_kind,
            image or bounds.extent,
            conditioning,
            self.style,
            self.seed,
            client.models,
            FileLibrary.instance(),
            self._performance_settings(client),
            mask=mask,
            strength=strength,
            loras=loras,
            inpaint=inpaint if mask else None,
            is_live=True,
        )
        params = JobParams(bounds, conditioning.positive, regions=job_regions)
        # workflow_kind is set centrally in enqueue_jobs() (params.workflow_kind = input.kind)
        return input, params

    async def _generate_live(self, input: WorkflowInput, job_params: JobParams):
        self.clear_error()
        await self.enqueue_jobs(input, JobKind.live_preview, job_params)

    async def _generate_custom(self, previous_input: WorkflowInput | None):
        if self.workspace is not Workspace.custom or not self.document.is_active:
            return False

        try:
            wf = ensure(self.custom.graph)
            client = self._connection.client
            is_live = self.custom.mode is CustomGenerationMode.live
            is_anim = self.custom.mode is CustomGenerationMode.animation
            seed = self.seed if is_live or self.fixed_seed else workflow.generate_seed()
            canvas_bounds = Bounds(0, 0, *self._doc.extent)
            bounds = canvas_bounds
            mask = None

            if selection_node := next(wf.find(type="ETN_KritaSelection"), None):
                ctx = get_inpaint_context(selection_node)
                mods = get_selection_modifiers(ctx, InpaintMode.fill, self.strength)
                mask, select_bounds = self._doc.create_mask_from_selection(mods)
                mask, bounds = self.custom.prepare_mask(selection_node, mask, select_bounds, bounds)

            img_input = ImageInput.from_extent(bounds.extent)
            img_input.initial_image = self._get_current_image(bounds, exclude_internal=not is_live)
            img_input.hires_mask = mask.to_image(bounds.extent) if mask else None

            params = self.custom.collect_parameters(
                self.layers, canvas_bounds, client.models, is_live, is_anim
            )

            custom_input = CustomWorkflowInput(wf.root, params)
            metadata: dict[str, Any] = dict(self.custom.params)
            job_params = JobParams(bounds, self.custom.job_name, metadata=metadata)
            # workflow_kind is set centrally in enqueue_jobs() (params.workflow_kind = input.kind)

            style_node = next(wf.find(type="ETN_KritaStyleAndPrompt"), None)
            if style_node is not None:
                style = self.style
                is_live = style_node.input("sampler_preset", "auto") == "live"
                custom_input.models = style.get_models(client.models.checkpoints)
                custom_input.sampling = workflow.sampling_from_style(style, 1.0, is_live)

                cond = ConditioningInput(self.regions.positive, self.regions.negative)
                arch = resolve_arch(style, client)
                prepared = workflow.prepare_prompts(cond, style, seed, arch)
                custom_input.positive_evaluated = prepared.metadata["prompt_final"]
                custom_input.negative_evaluated = prepared.metadata["negative_prompt_final"]
                custom_input.models.loras = unique(
                    custom_input.models.loras + prepared.loras, key=lambda l: l.name
                )

                job_params.set_style(self.style, custom_input.models.checkpoint)
                metadata.update(prepared.metadata)
                metadata["loras"] = [
                    {"name": l.name, "weight": l.strength} for l in custom_input.models.loras
                ]

            input = WorkflowInput(
                WorkflowKind.custom,
                img_input,
                sampling=SamplingInput("custom", "custom", 1, 1000, seed=seed),
                inpaint=InpaintParams(InpaintMode.fill, bounds),
                custom_workflow=custom_input,
            )
            job_kind = {
                CustomGenerationMode.regular: JobKind.diffusion,
                CustomGenerationMode.live: JobKind.live_preview,
                CustomGenerationMode.animation: JobKind.animation,
            }[self.custom.mode]

            if input == previous_input:
                return None

            self.clear_error()
            await self.enqueue_jobs(input, job_kind, job_params, count=self.batch_count)

        except Exception as e:
            self.report_error(util.log_error(e))
            return False
        else:
            return input

    def set_editing(self, enabled: bool, previous: RootRegion | Region | None = None):
        previous = self.active_regions.active_or_root if previous is None else previous
        self.edit_mode = enabled
        current = self.active_regions.active_or_root
        if current is not previous and not current.positive:
            if len(current.control) == 0:
                for source in previous.control:
                    if source.mode is ControlMode.reference:
                        target = current.control.emplace()
                        for field in (
                            "layer_id",
                            "mode",
                            "preset_value",
                            "use_custom_strength",
                            "strength",
                            "start",
                            "end",
                            "name",
                        ):
                            setattr(target, field, getattr(source, field))
            current.positive = previous.positive
            if isinstance(current, RootRegion) and isinstance(previous, RootRegion):
                current.negative = previous.negative

    def _edit_loras(self, prompt_loras):
        if (
            self.is_editing
            and self.active_style is not self.style
            and resolve_arch(self.style, self._connection.client_if_connected) is self.arch
        ):
            return self.style.get_models([]).loras + prompt_loras
        return prompt_loras

    def _get_edit_image(self, bounds: Bounds):
        if not self.edit_source_layer_id:
            return self._get_current_image(bounds)
        layer = self.layers.updated().find(QUuid(self.edit_source_layer_id))
        if layer is None:
            raise PluginError(_("The edit source layer was removed. Choose another source."))
        if not layer.type.is_image or layer.bounds.is_zero:
            raise PluginError(_("The edit source must be a non-empty image layer or group."))
        return layer.get_pixels(bounds)

    def edit_layer(self, layer: Layer):
        if not layer.type.is_image or layer.bounds.is_zero:
            raise PluginError(_("Choose a non-empty image layer or group."))
        if not self.can_edit:
            raise PluginError(_("Choose an edit-capable style and install its edit models first."))
        if self._layer is not None and layer.id == self._layer.id:
            layer = self.layers.create(
                "[Input] " + trim_text(layer.name, 80), layer.get_pixels(), layer.bounds
            )
        self.set_editing(True)
        self.edit_source_layer_id = layer.id_string

    def add_layer_reference(self, layer: Layer, region: RootRegion | Region | None = None):
        if not layer.type.is_image or layer.bounds.is_zero:
            raise PluginError(_("Choose a non-empty image layer or group for the reference."))
        if self._layer is not None and layer.id == self._layer.id:
            layer = self.layers.create(
                "[Reference] " + trim_text(layer.name, 80), layer.get_pixels(), layer.bounds
            )
        region = self.active_regions.active_or_root if region is None else region
        control = next(
            (
                c
                for c in region.control
                if c.layer_id == layer.id and c.mode is ControlMode.reference
            ),
            None,
        )
        if control is None:
            control = region.control.emplace()
            control.layer_id = layer.id
            control.mode = ControlMode.reference
        if not control.name:
            base = sanitize_reference_name(layer.name)[:32] or "reference"
            existing = {c.name.lower() for c in region.control if c is not control}
            name, index = base, 2
            while name.lower() in existing:
                name = f"{base}-{index}"
                index += 1
            control.name = name
        token = f"@{control.name}"
        if control.name.lower() not in {
            m.lower() for m in extract_reference_mentions(region.positive)
        }:
            region.positive = (region.positive.rstrip() + " " + token).strip()
        return token

    def history_result_to_layer(self, job_id: str, index: int, reference=False):
        job = self.jobs.find(job_id)
        if job is None or not 0 <= index < len(job.results):
            raise PluginError(_("The generated image is no longer available."))
        region = self.active_regions.active_or_root
        prompt = region.positive
        image = job.results[index]
        bounds = Bounds(*job.params.bounds.offset, *image.extent)
        layer = self.layers.create(
            ("[Reference] " if reference else "[Input] ") + trim_text(job.params.name, 80),
            image,
            bounds,
        )
        self.hide_preview(delete_layer=True)
        self.jobs.selection = []
        self.jobs.notify_used(job_id, index)
        if reference:
            self.add_layer_reference(layer, region)
        else:
            self.edit_layer(layer)
            if not self.active_regions.active_or_root.positive:
                self.active_regions.active_or_root.positive = prompt
        return layer

    def _get_current_image(self, bounds: Bounds, exclude_internal=True):
        exclude = []
        if exclude_internal:
            exclude = [  # exclude control layers from projection
                c.layer for c in self.regions.control if not c.mode.is_part_of_image
            ]
            if self._layer:  # exclude preview layer
                exclude.append(self._layer)

        if not any(l.is_visible and l not in exclude for l in self.layers.images):
            warning = _(
                "Tried to capture the current image, but there are no visible layers! Preview and control layers are not considered to be part of the input image."
            )
            raise ValueError(warning)

        return self._doc.get_image(bounds, exclude_layers=exclude)

    def generate_control_layer(self, control: ControlLayer):
        doc = self.document
        ok, msg = doc.check_color_mode()
        if not ok and msg:
            self.report_error(msg)
            return

        try:
            image = doc.get_image(Bounds(0, 0, *self._doc.extent))
            mask, _ = doc.create_mask_from_selection(SelectionModifiers(pad_rel=0.25, multiple=64))
            bounds = mask.bounds if mask else None
            perf = self._performance_settings(self._connection.client)
            input = workflow.prepare_create_control_image(image, control.mode, perf, bounds)
            job = self.jobs.add_control(control, Bounds(0, 0, *image.extent))
        except Exception as e:
            self.report_error(util.log_error(e))
            return

        self.clear_error()
        eventloop.run(_report_errors(self, self._enqueue_job(job, input)))
        return job

    def cancel(self, active=False, queued=False):
        if queued and self.live_generation.is_active:
            self.live_generation.suspend()
        if queued and (to_cancel := self.clear_queued()):
            self._connection.cancel(to_cancel)
        if active and self.jobs.any_executing():
            self._connection.interrupt()

    def clear_queued(self):
        to_remove = [
            job
            for job in self.jobs
            if job.state is JobState.queued and job.kind is not JobKind.live_generation
        ]
        for job in to_remove:
            self.jobs.remove(job)
        return [job.id for job in to_remove if job.id is not None]

    def report_error(self, error: Error | str):
        if isinstance(error, str):
            error = Error.from_string(error, ErrorKind.server_error)
        self.error = error
        self.live.is_active = False
        self.custom.is_live = False

    def clear_error(self):
        if self.error:
            self.error = no_error

    def handle_message(self, message: ClientMessage):
        job = self.jobs.find(message.job_id)
        if job is None:
            util.client_logger.error(f"Received message {message} for unknown job.")
            return

        if message.event is ClientEvent.queued:
            self.jobs.notify_started(job, executing=False)
            self.progress = -1
            self.progress_changed.emit(-1)
            self.progress_status = _("Waiting for server")
        elif message.event is ClientEvent.progress:
            self.jobs.notify_started(job)
            self.progress_kind = ProgressKind.generation
            self.progress = message.progress
            self.progress_status = message.status or _("Generating")
        elif message.event is ClientEvent.upload:
            self.jobs.notify_started(job, executing=False)
            self.progress_kind = ProgressKind.upload
            self.progress = message.progress
            self.progress_status = _("Uploading")
        elif message.event is ClientEvent.preview:
            self._show_sampling_preview(job, message.images)
        elif message.event is ClientEvent.output:
            self.custom.handle_output(job, message.result)
        elif message.event is ClientEvent.finished:
            if message.error:  # successful jobs may have encountered some warnings
                self.report_error(Error.from_string(message.error, ErrorKind.warning))
            if message.images:
                self.jobs.set_results(job, message.images)
            if job.kind is JobKind.control_layer:
                assert job.control is not None
                job.control.layer_id = self.add_control_layer(job, message.result).id
            elif job.kind is JobKind.upscaling:
                self.add_upscale_layer(job)
            elif job.kind is JobKind.segmentation:
                self._apply_segmentation(job)
            self._finish_job(job, message.event)
        elif message.event is ClientEvent.interrupted:
            self._finish_job(job, message.event)
        elif message.event is ClientEvent.error:
            if job.kind is JobKind.live_generation and job.params.metadata.get("keep_live_models"):
                job.params.metadata["keep_live_models_failed"] = True
                reason = (message.error or "").casefold()
                if (
                    "krita live vram has insufficient capacity" in reason
                    or "cuda out of memory" in reason
                ):
                    self.live_generation.disable_vram_experiment()
                self._finish_job(job, ClientEvent.error)
                log.warning(
                    "Live VRAM experiment failed, using the standard graph: %s", message.error
                )
                return
            self._finish_job(job, message.event)
            self.report_error(_("Server error") + f": {message.error}")
        elif message.event is ClientEvent.payment_required:
            self._finish_job(job, ClientEvent.error)
            assert isinstance(message.error, str) and isinstance(message.result, dict)
            self.report_error(Error(ErrorKind.insufficient_funds, message.error, message.result))

    def _finish_job(self, job: Job, event: ClientEvent):
        if job.kind is JobKind.upscaling:
            self.upscale.set_in_progress(False)
        self.progress_status = ""
        had_preview = self._preview_job_id == job.id
        self._preview_job_id = None

        if event is ClientEvent.finished:
            self.jobs.notify_finished(job)
            self.progress = 1

            if job.id and job.kind in [JobKind.diffusion, JobKind.animation]:
                action = settings.generation_finished_action
                if (
                    action is GenerationFinishedAction.preview
                    and (self._layer is None or had_preview)
                    and not self._browsing
                ):
                    self._auto_select = True
                    try:
                        self.jobs.select(job.id, 0)
                    finally:
                        self._auto_select = False
                elif (
                    action is GenerationFinishedAction.apply
                    and job.params.workflow_kind is not WorkflowKind.pov
                ):
                    self.apply_generated_result(job.id, 0)
        else:
            self.jobs.notify_cancelled(job)
            self.progress = 0

        if had_preview:  # replace the sampling preview with the result, or hide it
            if event is ClientEvent.finished and job.results and self._layer is not None:
                if selection := self.jobs.selection:
                    self.show_preview(selection[0].job, selection[0].image)
                else:
                    self.hide_preview()
            else:
                self.update_preview()

    def _show_sampling_preview(self, job: Job, images: ImageCollection | None):
        if job.kind is not JobKind.diffusion or not images or len(images) == 0:
            return
        if self._browsing:
            return  # user is looking at a result, keep it on the canvas
        if job.state in (JobState.finished, JobState.cancelled):
            return  # late frame of a job that is already done, would overwrite its result
        image = images[0]
        bounds = job.params.bounds
        if image.extent != bounds.extent:  # sampler previews are low resolution
            image = Image.scale(image, bounds.extent)
        self._preview_job_id = job.id
        self._write_preview_layer(f"[Preview] {trim_text(job.params.name, 77)}", image, bounds)

    def _on_selection_changed(self):
        if not self._auto_select:
            self._browsing = bool(self.jobs.selection)
        self.update_preview()

    def update_preview(self):
        if selection := self.jobs.selection:
            self.show_preview(selection[0].job, selection[0].image)
        else:
            self.hide_preview()

    def show_preview(self, job_id: str, index: int, name_prefix="Preview"):
        job = self.jobs.find(job_id)
        assert job is not None, "Cannot show preview, invalid job id"
        if job.kind is JobKind.animation:
            return  # don't show animation preview on canvas (it's slow and clumsy)

        name = f"[{name_prefix}] {trim_text(job.params.name, 77)}"
        image = job.results[index]
        bounds = Bounds(*job.params.bounds.offset, *image.extent)
        self._write_preview_layer(name, image, bounds)

    def _write_preview_layer(self, name: str, image: Image, bounds: Bounds, *, live=False):
        if live and not self._layer_is_live_preview:
            self._live_preview_autosave = self._doc.set_autosave(False)
        was_live = self._layer_is_live_preview
        self._layer_is_live_preview = live or was_live
        if self._layer and self._layer.was_removed:
            self._layer = None  # layer was removed by user
        if self._layer is not None:
            self._layer.name = name
            self._layer.write_pixels(image, bounds)
            self._layer.move_to_top()
        else:
            self._layer = self.layers.create(name, image, bounds, make_active=False)
            self._layer.is_locked = True
        self._layer_is_live_preview = live
        if was_live and not live:
            self._restore_preview_autosave()

    def hide_preview(self, delete_layer=False):
        delete_layer = delete_layer or self._layer_is_live_preview
        if self._layer is not None:
            if delete_layer:
                if self._doc.is_valid and not self._layer.was_removed:
                    self._layer.remove()
                self._layer = None
            else:
                self._layer.hide()
        if delete_layer:
            self._layer_is_live_preview = False
            self._restore_preview_autosave()

    def _restore_preview_autosave(self):
        if self._live_preview_autosave is not None:
            self._doc.set_autosave(self._live_preview_autosave)
            self._live_preview_autosave = None

    def apply_result(
        self,
        image: Image,
        params: JobParams,
        behavior=ApplyBehavior.layer,
        region_behavior=ApplyRegionBehavior.layer_group,
        prefix="",
    ):
        if params.resize_canvas and self.document.extent != image.extent:
            self.document.resize_canvas(*image.extent)

        bounds = Bounds(*params.bounds.offset, *image.extent)
        if len(params.regions) == 0 or region_behavior is ApplyRegionBehavior.none:
            if behavior is ApplyBehavior.replace:
                self.layers.update_layer_image(self.layers.active, image, bounds)
            else:
                prefix = _model_name_prefix(params) + prefix
                name = f"{prefix}{trim_text(params.name, 200)} ({params.seed})"
                pos = self.layers.active if behavior is ApplyBehavior.layer_active else None
                self.layers.create(name, image, bounds, above=pos)
        else:  # apply to regions
            with RestoreActiveLayer(self.layers) as restore:
                active_id = Region.link_target(self.layers.active).id_string
                for job_region in params.regions:
                    result = self.create_result_layer(
                        image, params, job_region, region_behavior, prefix
                    )
                    if job_region.layer_id == active_id:
                        restore.target = result

    def create_result_layer(
        self,
        image: Image,
        params: JobParams,
        job_region: JobRegion,
        behavior: ApplyRegionBehavior,
        prefix="",
    ):
        name = f"{_model_name_prefix(params)}{prefix}{job_region.prompt} ({params.seed})"
        region_layer = self.layers.find(QUuid(job_region.layer_id)) or self.layers.root
        # a previous apply from the same batch may have already created groups and re-linked
        region_layer = Region.link_target(region_layer)

        # Replace content if requested and not a group layer
        if behavior is ApplyRegionBehavior.replace and region_layer.type is not LayerType.group:
            region = self.regions.find_linked(region_layer)
            new_layer = self.layers.update_layer_image(
                region_layer, image, params.bounds, blend=BlendMode.keep
            )
            if region is not None:
                region.link(new_layer)
            return new_layer

        # Promote layer to group if needed
        if region_layer.type is not LayerType.group:
            paint_layer = region_layer
            region_layer = self.layers.create_group_for(paint_layer)
            if region := self.regions.find_linked(paint_layer, RegionLink.direct):
                region.unlink(paint_layer)
                region.link(region_layer)

        # Crop the full image to the region bounds (+ padding for some flexibility)
        region_image = image
        region_bounds = params.bounds
        if job_region.bounds != params.bounds:
            padding = int(0.1 * job_region.bounds.extent.average_side)
            region_bounds = Bounds.pad(job_region.bounds, padding)
            region_bounds = Bounds.intersection(region_bounds, params.bounds)
            region_image = Image.crop(image, region_bounds.relative_to(params.bounds))

        # Restrict the image to the alpha mask of the region layer
        has_layers = len(region_layer.child_layers) > 0
        has_mask = any(l.type.is_mask for l in region_layer.child_layers)
        if not region_layer.is_root and has_layers and not has_mask:
            layer_bounds = region_layer.bounds
            if behavior is ApplyRegionBehavior.transparency_mask:
                mask = region_layer.get_mask(layer_bounds)
                self.layers.create_mask("Transparency Mask", mask, layer_bounds, region_layer)
            else:
                layer_image = region_layer.get_pixels(region_bounds)
                layer_image.draw_image(region_image, blend=BlendMode.keep)
                region_image = layer_image
                if not (behavior is ApplyRegionBehavior.no_hide or params.has_mask):
                    for layer in region_layer.child_layers:
                        layer.is_visible = False

        # Handle auto-generated background region (not linked to any layers)
        insert_pos = None
        if job_region.is_background:
            insert_pos = self.regions.last_unlinked_layer(region_layer)

        return self.layers.create(
            name, region_image, region_bounds, parent=region_layer, above=insert_pos
        )

    def apply_generated_result(self, job_id: str, index: int):
        job = self.jobs.find(job_id)
        assert job is not None, "Cannot apply result, invalid job id"

        if job.kind is JobKind.animation and len(job.results) > 1:
            self.apply_animation(job)
        elif job.params.is_layered and len(job.results) > 1:
            for i, image in enumerate(job.results):
                self.apply_result(image, job.params, prefix=f"[Layer {i + 1}] ")
        else:
            self.apply_result(
                job.results[index],
                job.params,
                settings.apply_behavior,
                settings.apply_region_behavior,
                "[Generated] ",
            )
        self.hide_preview(delete_layer=True)
        self.jobs.selection = []
        self.jobs.notify_used(job_id, index)

    def apply_animation(self, job: Job):
        assert job.kind is JobKind.animation
        with media_storage.temporary_directory(prefix="animation-") as temp_dir:
            frames = []
            for i, image in enumerate(job.results):
                filename = Path(temp_dir) / f"{i:03}.png"
                image.save(filename)
                frames.append(filename)
            self.document.import_animation(frames, self.document.playback_time_range[0])

        async def _set_layer_name():
            self.layers.active.name = f"[Animation] {trim_text(job.params.name, 200)}"

        eventloop.run(_set_layer_name())

    def add_control_layer(self, job: Job, result: ClientOutput | None):
        assert job.kind is JobKind.control_layer and job.control
        if job.control.mode is ControlMode.pose and isinstance(result, (dict, list)):
            pose = Pose.from_open_pose_json(result)
            pose.scale(job.params.bounds.extent)
            return self.layers.create_vector(job.params.name, pose.to_svg())
        elif len(job.results) > 0:
            return self.layers.create(job.params.name, job.results[0], job.params.bounds)
        return self.layers.active  # Execution was cached and no image was produced

    def add_upscale_layer(self, job: Job):
        assert job.kind is JobKind.upscaling
        assert len(job.results) > 0, "Upscaling job did not produce an image"
        self.hide_preview(delete_layer=True)
        self.apply_result(
            job.results[0],
            job.params,
            settings.apply_behavior,
            settings.apply_region_behavior,
            "[Upscale] ",
        )

    def set_workspace(self, workspace: Workspace):
        if workspace is not Workspace.generation:
            self.live_generation.is_active = False
        if self.workspace is Workspace.live:
            self.live.is_active = False
        self._workspace = workspace
        self.workspace_changed.emit(workspace)
        self.modified.emit(self, "workspace")

    def set_style(self, style: Style):
        if style is not self._style:
            previous = self.active_regions.active_or_root
            if self._style_connection:
                QObject.disconnect(self._style_connection)
            self._style = style
            self._style_connection = style.changed.connect(self._handle_style_changed)
            self.style_changed.emit(style)
            self.modified.emit(self, "style")
            self.set_editing(
                bool(style.edit_kind)
                or resolve_arch(style, self._connection.client_if_connected).is_edit,
                previous,
            )

    def _handle_style_changed(self):
        self.style_changed.emit(self.style)
        self.edit_mode = self.is_editing

    def generate_seed(self):
        self.seed = workflow.generate_seed()

    def set_fixed_seed(self, value: bool):
        if not value and self.live_generation.is_active:
            return
        if self._fixed_seed == value:
            return
        self._fixed_seed = value
        self.fixed_seed_changed.emit(value)
        if value and self._seed_increment:
            self.seed_increment = False
        self.modified.emit(self, "fixed_seed")

    def set_seed_increment(self, value: bool):
        if value and self.live_generation.is_active:
            return
        if self._seed_increment == value:
            return
        self._seed_increment = value
        self.seed_increment_changed.emit(value)
        if value and self._fixed_seed:
            self.fixed_seed = False
        self.modified.emit(self, "seed_increment")

    def _advance_seed_increment(self, count: int):
        if self.seed_increment and not self.fixed_seed:
            self.seed = (self.seed + count * settings.batch_size) % (2**32)

    def save_result(self, job_id: str, index: int):
        _save_job_result(self, self.jobs.find(job_id), index)

    def send_result_to_eagle(self, job_id: str, index: int):
        from ..eagle import send_image_to_eagle

        job = self.jobs.find(job_id)
        assert job is not None, "Cannot send result, invalid job id"
        assert len(job.results) > index, "Cannot send result, invalid result index"
        base_image = self._get_current_image(Bounds(0, 0, *self.document.extent))
        base_image.draw_image(job.results[index], job.params.bounds.offset)

        async def _send():
            error = await send_image_to_eagle(base_image, job, index)
            if error:
                self.report_error(error)
            else:
                self.jobs.notify_sent_to_eagle(job_id, index)

        eventloop.run(_report_errors(self, _send()))

    @property
    def dlss5_available(self):
        client = self._connection.client_if_connected
        return client is not None and workflow.dlss5_node in client.models.node_inputs

    def enhance_result_dlss5(self, job_id: str, index: int, style: str):
        job = self.jobs.find(job_id)
        assert job is not None, "Cannot enhance result, invalid job id"
        assert len(job.results) > index, "Cannot enhance result, invalid result index"
        if not self.dlss5_available:
            self.report_error(_("DLSS5 Enhance nodes are not installed on the server"))
            return
        input = workflow.prepare_dlss5_enhance(job.results[index], style)
        # Same bounds, prompt and metadata as the source image so it applies to the
        # same place and keeps its info, but its own batch in the history.
        params = copy(job.params)
        params.metadata = job.params.metadata | _dlss5_metadata(input, "history")
        params.name = f"{_dlss5_name_prefix(params.metadata)} {job.params.name}"
        params.workflow_kind = WorkflowKind.dlss5_enhance
        params.batch_id = uuid.uuid4().hex
        new_job = self.jobs.add(JobKind.diffusion, params)
        eventloop.run(_report_errors(self, self._enqueue_job(new_job, input)))

    def enhance_canvas_dlss5(self, style: str, use_selection: bool):
        """The whole visible image, or the area around the selection with the result
        blended in through the selection mask, same as a custom graph with a Krita
        Selection node in "automatic" context."""
        if not self.dlss5_available:
            self.report_error(_("DLSS5 Enhance nodes are not installed on the server"))
            return
        try:
            self.clear_error()
            extent = self._doc.extent
            bounds = Bounds(0, 0, *extent)
            mask = None
            if use_selection:
                mods = get_selection_modifiers(InpaintContext.automatic, InpaintMode.fill, 1.0)
                mask, _selection = self._doc.create_mask_from_selection(mods)
                if mask is None:
                    raise ValueError(_("No selection on the canvas"))
            if mask is not None:
                bounds = Bounds.clamp(mask.bounds, extent)
                mask.bounds = mask.bounds.relative_to(bounds)
            image = self._get_current_image(bounds)
            mask_image = mask.to_image(bounds.extent) if mask else None
            input = workflow.prepare_dlss5_enhance(image, style, mask_image)
        except Exception as e:
            self.report_error(util.log_error(e))
            return

        name = _("Selection") if mask else _("Canvas")
        metadata = _dlss5_metadata(input, "selection" if mask else "canvas")
        params = JobParams(bounds, f"{_dlss5_name_prefix(metadata)} {name}", metadata=metadata)
        params.has_mask = mask is not None
        params.workflow_kind = WorkflowKind.dlss5_enhance
        params.batch_id = uuid.uuid4().hex
        job = self.jobs.add(JobKind.diffusion, params)
        eventloop.run(_report_errors(self, self._enqueue_job(job, input)))

    def segment_available(self, mode: SegmentMode):
        client = self._connection.client_if_connected
        if client is None:
            return False
        nodes = client.models.node_inputs
        if mode is SegmentMode.text:
            return workflow.segment_text_node in nodes
        return workflow.segment_easy_node in nodes or _segment_core_model(nodes) != ""

    def select_subject(self):
        self._segment(SegmentInput(SegmentMode.subject), _("Select Subject"))

    def select_by_text(self, prompt: str):
        prompt = prompt.strip()
        if prompt:
            self._segment(SegmentInput(SegmentMode.text, prompt), f"{_('Select')}: {prompt}")

    def remove_background(self):
        layer = self.layers.active
        if layer.type.is_mask or layer.type is LayerType.filtermask:
            layer = layer.parent_layer or layer
        if layer.is_root:
            self.report_error(_("Select the layer to remove the background from"))
            return
        self._segment(SegmentInput(SegmentMode.subject), _("Remove Background"), layer)

    def _segment(self, params: SegmentInput, name: str, layer: Layer | None = None):
        """Runs a segmentation model on the canvas (or one layer) and turns the mask into a
        selection, or into a transparency mask on that layer once the job finishes."""
        if not self.segment_available(params.mode):
            self.report_error(_missing_segment_nodes[params.mode])
            return
        doc = self._doc
        ok, msg = doc.check_color_mode()
        if not ok and msg:
            self.report_error(msg)
            return
        try:
            self.clear_error()
            if layer is None:
                bounds = Bounds(0, 0, *doc.extent)
                image = self._get_current_image(bounds)
            else:
                # Not clipped to the canvas: the mask must cover the whole layer, or the
                # parts outside would vanish once the layer is moved.
                bounds = layer.compute_bounds()
                if bounds.is_zero:
                    raise ValueError(_("The active layer is empty"))
                image = layer.get_pixels(bounds)
            client = self._connection.client
            params.model = _segment_core_model(client.models.node_inputs)
            input = workflow.prepare_segment(image, params)
        except Exception as e:
            self.report_error(util.log_error(e))
            return

        metadata = {
            "segment": {
                "mode": params.mode.name,
                "prompt": params.prompt,
                "layer": layer.id_string if layer else "",
            }
        }
        job_params = JobParams(bounds, name, metadata=metadata)
        job_params.workflow_kind = WorkflowKind.segment
        job = self.jobs.add(JobKind.segmentation, job_params)
        eventloop.run(_report_errors(self, self._enqueue_job(job, input)))

    def _apply_segmentation(self, job: Job):
        if len(job.results) == 0:
            return
        bounds = job.params.bounds
        result = job.results[0]
        if result.extent != bounds.extent:
            result = Image.scale(result, bounds.extent)
        mask = Image(result._qimage.convertToFormat(QImage.Format.Format_Grayscale8))
        if mask.average() == 0:
            self.report_error(Error(ErrorKind.warning, _("Nothing was found to select")))
            return

        layer_id = job.params.metadata.get("segment", {}).get("layer", "")
        if not layer_id:
            self._doc.set_selection(mask, bounds)
            return
        layer = self.layers.find(QUuid(layer_id))
        if layer is None:
            self.report_error(_("The layer to remove the background from no longer exists"))
            return
        # A transparency mask keeps the layer's pixels: paint on the mask to fix edges,
        # or delete it to get the background back.
        self.layers.create_mask(_("Background removed"), mask, bounds, parent=layer)

    def send_result_to_recipe(self, job_id: str, index: int):
        from ..backend.lora_manager import save_recipe

        job = self.jobs.find(job_id)
        assert job is not None, "Cannot save recipe, invalid job id"
        assert len(job.results) > index, "Cannot save recipe, invalid result index"
        client = self._connection.client_if_connected
        if client is None:
            self.report_error(_("Not connected to a server"))
            return
        base_image = self._get_current_image(Bounds(0, 0, *self.document.extent))
        base_image.draw_image(job.results[index], job.params.bounds.offset)

        tags = ["krita-ai"]
        if style := job.params.metadata.get("style"):
            tags.append(str(style))

        async def _send():
            image_bytes = bytes(base_image.to_bytes(ImageFileFormat.png))
            error = await save_recipe(
                client._requests, client.url, job.params.name, tags, image_bytes, job.params
            )
            if error:
                self.report_error(error)

        eventloop.run(_report_errors(self, _send()))

    def resolve_inpaint_mode(self):
        if self.inpaint.mode is InpaintMode.automatic:
            if bounds := self.document.selection_bounds:
                return workflow.detect_inpaint_mode(self.document.extent, bounds)
            return InpaintMode.fill
        return self.inpaint.mode

    def _add_reference_layers(self, cond: ConditioningInput, use_source=False):
        def add_refs(control: list[ControlInput], layer_names: dict[str, int]):
            layers_sorted = sorted(layer_names.items(), key=lambda x: x[1])
            for layer_name, __ in layers_sorted:
                uid = next((l.id for l in self._doc.layers.images if l.name == layer_name), None)
                if uid is None:
                    raise PluginError(_("Layer not found") + f' "{layer_name}"')
                ctrl = ControlLayer(self, ControlMode.reference, uid, 0)
                control.append(ctrl.to_api())

        cond.edit_reference = self.is_editing or use_source
        layers = extract_layers(cond)
        add_refs(cond.control, layers)

        for region in cond.regions:
            region_layers = extract_layers(cond, region)
            add_refs(region.control, region_layers)
            layers.update(region_layers)

        if self.arch.supports_edit:
            self._add_mentioned_layers(cond)
        if self.arch is Arch.krea2:
            references = sum(c.mode.is_ip_adapter for c in cond.control)
            references += sum(c.mode.is_ip_adapter for r in cond.regions for c in r.control)
            if references + int(cond.edit_reference) > 2:
                raise PluginError(
                    _(
                        "Krea 2 accepts at most two input images: the edit source and one additional reference. Remove extra references."
                    )
                )
        return cond, layers

    def _add_mentioned_layers(self, cond: ConditioningInput):
        # @Name that isn't a named reference control falls back to the Krita layer with that
        # name. Appended last, so the image numbers of <layer:...> references stay valid.
        controls = cond.control + [c for r in cond.regions for c in r.control]
        named = {c.name.lower() for c in controls if c.name}
        prompt = "\n".join([cond.positive] + [r.positive for r in cond.regions])
        for mention in extract_reference_mentions(prompt):
            if mention.lower() in named:
                continue
            key = mention.lower()
            layer = next(
                (
                    l
                    for l in self._doc.layers.images
                    if sanitize_reference_name(l.name).lower() == key
                ),
                None,
            )
            if layer is not None:
                ctrl = ControlLayer(self, ControlMode.reference, layer.id, 0)
                ctrl.name = mention
                cond.control.append(ctrl.to_api())
                named.add(key)

    def _performance_settings(self, client: Client):
        result = client.performance_settings
        if self.resolution_multiplier != 1.0:
            result.resolution_multiplier = self.resolution_multiplier
        return result

    def try_set_preview_layer(self, uid: str):
        if uid:
            try:
                self._layer = self.layers.find(QUuid(uid))
            except Exception:
                log.warning(f"Failed to set preview layer {uid}")
                self._layer = None

    @property
    def active_regions(self):
        is_edit = self.workspace in (Workspace.generation, Workspace.live) and self.is_editing
        return self.edit_regions if is_edit else self.regions

    @property
    def active_style(self):
        if (
            self.workspace in (Workspace.generation, Workspace.live)
            and self.edit_mode
            and self.edit_style
        ):
            return self.edit_style
        return self.style

    def _track_style_usage(self, style: Style):
        if count := settings.recent_styles_count:
            recent = [f for f in settings.recent_styles if f != style.filename]
            recent.insert(0, style.filename)
            settings.recent_styles = recent[:count]
            settings.save()

    @property
    def preview_layer_id(self):
        return self._layer.id_string if self._layer and not self._layer_is_live_preview else ""

    @property
    def prompt_translation_language(self):
        client = self._connection.client_if_connected
        language = settings.prompt_translation
        if isinstance(client, ComfyClient) and not any(
            entry.code == language for entry in client.features.languages
        ):
            return ""
        return language if self.translation_enabled else ""

    @property
    def arch(self):
        return resolve_arch(self.active_style, self._connection.client_if_connected)

    @property
    def history(self):
        return (job for job in self.jobs if job.state is JobState.finished)

    @property
    def has_document(self):
        return isinstance(self._doc, KritaDocument)

    @property
    def document(self):
        return self._doc

    @document.setter
    def document(self, doc: Document):
        # Note: for some reason Krita sometimes creates a new object for an existing document.
        # The old object is deleted and unusable. This method is used to update the object,
        # but doesn't actually change the document identity.
        # TODO: 04/02/2024 is this still necessary? check log.
        assert doc == self._doc, "Cannot change document of model"
        if self._doc is not doc:
            log.warning(f"Document instance changed {self._doc} -> {doc}")
            self._doc = doc

    @property
    def layers(self):
        return self._doc.layers

    @property
    def pose_studio_available(self):
        if self.arch is Arch.moss:
            client = self._connection.client_if_connected
            return bool(
                not self.is_editing
                and client
                and workflow.supports_moss_pose(self.active_style, client.models)
            )
        return self.arch in (Arch.krea2, Arch.minimax_h3_image)

    @property
    def name(self):
        return Path(self._doc.filename).stem

    @property
    def edit_style(self) -> Style | None:
        client = self._connection.client_if_connected
        style_arch = resolve_arch(self.style, client)
        if self.style.edit_kind or style_arch.is_edit:
            return self.style
        styles = Styles.list()
        linked = styles.find(self.style.linked_edit_style) if self.style.linked_edit_style else None
        if linked is None and self.style.linked_edit_style:
            linked = next((s for s in styles if s.name == self.style.linked_edit_style), None)
        if linked is None and style_arch is Arch.krea2:
            linked = styles.find("built-in/krea2-identity-edit.json")
        if linked is not None and is_style_supported(linked, client):
            return linked
        if style_arch.supports_edit and style_arch is not Arch.krea2:
            return self.style
        return None

    @property
    def can_edit(self):
        return self.edit_style is not None

    @property
    def can_toggle_edit(self):
        style_arch = resolve_arch(self.style, self._connection.client_if_connected)
        return not style_arch.is_edit and not self.style.edit_kind and self.can_edit

    @property
    def is_editing(self):
        return bool(self.style.edit_kind) or self.arch.is_edit or (self.can_edit and self.edit_mode)


class CustomInpaint(QObject, ObservableProperties):
    mode = Property(InpaintMode.automatic, persist=True)
    fill = Property(FillMode.neutral, persist=True)
    use_inpaint = Property(True, persist=True)
    use_prompt_focus = Property(False, persist=True)
    context = Property(InpaintContext.automatic, persist=True)
    context_layer_id = Property(QUuid(), persist=True)

    mode_changed = pyqtSignal(InpaintMode)
    fill_changed = pyqtSignal(FillMode)
    use_inpaint_changed = pyqtSignal(bool)
    use_prompt_focus_changed = pyqtSignal(bool)
    context_changed = pyqtSignal(InpaintContext)
    context_layer_id_changed = pyqtSignal(QUuid)
    modified = pyqtSignal(QObject, str)

    def get_params(self, mask: Mask, is_editing: bool):
        fill = FillMode.none if is_editing else self.fill
        params = InpaintParams(self.mode, mask.bounds, fill)
        params.use_inpaint_model = self.use_inpaint
        params.use_condition_mask = self.use_prompt_focus
        return params

    def get_context(self, model: DocumentModel, mask: Mask | None):
        if mask is None or self.mode is not InpaintMode.custom:
            return None
        if self.context is InpaintContext.mask_bounds:
            return mask.bounds
        if self.context is InpaintContext.entire_image:
            return Bounds(0, 0, *model.document.extent)
        if self.context is InpaintContext.layer_bounds:
            if layer := model.layers.find(self.context_layer_id):
                layer_bounds = layer.compute_bounds()
                return Bounds.expand(layer_bounds, include=mask.bounds)
        return None


@dataclass(frozen=True)
class UpscaleParams:
    upscale: UpscaleInput
    factor: float
    use_diffusion: bool
    unblur_strength: float
    use_prompt: bool
    strength: float
    target_extent: Extent
    seed: int


class TileOverlapMode(Enum):
    auto = 0
    custom = 1


class UpscaleWorkspace(QObject, ObservableProperties):
    upscaler = Property("", persist=True)
    factor = Property(2.0, persist=True, setter="_set_factor")
    use_diffusion = Property(True, persist=True)
    strength = Property(0.3, persist=True)
    unblur_strength = Property(0.5, persist=True)
    tile_overlap_mode = Property(TileOverlapMode.auto, persist=True)
    tile_overlap = Property(48, persist=True)
    use_prompt = Property(False, persist=True)
    can_generate = Property(True)

    upscaler_changed = pyqtSignal(str)
    factor_changed = pyqtSignal(float)
    use_diffusion_changed = pyqtSignal(bool)
    strength_changed = pyqtSignal(float)
    unblur_strength_changed = pyqtSignal(float)
    tile_overlap_mode_changed = pyqtSignal(TileOverlapMode)
    tile_overlap_changed = pyqtSignal(int)
    use_prompt_changed = pyqtSignal(bool)
    target_extent_changed = pyqtSignal(Extent)
    can_generate_changed = pyqtSignal(bool)
    modified = pyqtSignal(QObject, str)

    def __init__(self, model: DocumentModel):
        super().__init__()
        self._model = weakref.ref(model)
        self._in_progress = False
        self.use_diffusion_changed.connect(self._update_can_generate)
        self._init_model()
        model._connection.models_changed.connect(self._init_model)

    def _init_model(self):
        model = ensure(self._model())
        if client := model._connection.client_if_connected:
            if self.upscaler not in client.models.upscalers:
                self.upscaler = client.models.default_upscaler

    def set_in_progress(self, in_progress: bool):
        self._in_progress = in_progress
        self._update_can_generate()

    def _set_factor(self, value: float):
        if self._factor != value:
            self._factor = value
            self.factor_changed.emit(value)
            self.target_extent_changed.emit(self.target_extent)
            self._update_can_generate()

    def _update_can_generate(self):
        self.can_generate = not self._in_progress

    @property
    def target_extent(self):
        return ensure(self._model()).document.extent * self.factor

    @property
    def params(self):
        model = ensure(self._model())
        overlap = self.tile_overlap if self.tile_overlap_mode is TileOverlapMode.custom else -1
        return UpscaleParams(
            upscale=UpscaleInput(self.upscaler, overlap),
            factor=self.factor,
            use_diffusion=self.use_diffusion,
            unblur_strength=self.unblur_strength,
            use_prompt=self.use_prompt,
            strength=1.0 if model.arch.is_edit else self.strength,
            target_extent=self.target_extent,
            seed=model.seed if model.fixed_seed else workflow.generate_seed(),
        )


class SeedSettings(NamedTuple):
    seed: int
    fixed_seed: bool
    seed_increment: bool


class LiveGeneration(QObject, ObservableProperties):
    is_active = Property(False, setter="toggle")
    vram_warning = Property(no_error)
    is_active_changed = pyqtSignal(bool)
    vram_warning_changed = pyqtSignal(Error)
    debounce = 0.4
    poll_interval = 0.1

    def __init__(self, model: DocumentModel):
        super().__init__()
        self._model = weakref.ref(model)
        self._task: asyncio.Task | None = None
        self._revision = 0
        self._session = 0
        self._preview_visible = False
        self.seed_settings_before_live: SeedSettings | None = None

    def dismiss_vram_warning(self):
        self.vram_warning = no_error

    def randomize_seed(self):
        if self.is_active:
            model = ensure(self._model())
            seed = workflow.generate_seed()
            model.seed = seed if seed != model.seed else (seed + 1) % (2**32)

    def disable_vram_experiment(self):
        settings.keep_live_models_loaded = False
        try:
            settings.save()
        except OSError:
            log.exception("Could not save the disabled Live VRAM setting")
        self.vram_warning = Error(
            ErrorKind.warning,
            _("Live VRAM experiment disabled: not enough GPU memory. Live continues normally."),
        )

    @property
    def available(self):
        model = ensure(self._model())
        client = model._connection.client_if_connected
        return (
            model.has_document
            and model.workspace is Workspace.generation
            and isinstance(client, ComfyClient)
            and workflow.supports_live_preview(model.active_style, client.models, model.is_editing)
        )

    def toggle(self, active: bool):
        model = ensure(self._model())
        if active == self.is_active or (active and not self.available):
            return
        if active:
            ok, message = model.document.check_color_mode()
            if not ok and message:
                model.report_error(message)
                return
            self.seed_settings_before_live = SeedSettings(
                model.seed, model.fixed_seed, model.seed_increment
            )
            model.seed = (
                model.seed
                if (model.fixed_seed or model.seed_increment)
                else workflow.generate_seed()
            )
            model.fixed_seed = True
            self._session += 1
            model.loop_generate = False
        else:
            self._is_active = False
            if previous := self.seed_settings_before_live:
                model.seed = previous.seed
                model.fixed_seed = previous.fixed_seed
                model.seed_increment = previous.seed_increment
                self.seed_settings_before_live = None
            self.suspend()
        self._is_active = active
        self.is_active_changed.emit(active)
        if active and (self._task is None or self._task.done()):
            self._task = eventloop.run(_report_errors(model, self._run()))

    def suspend(self):
        self._revision += 1
        model = self._model()
        if model and (self._preview_visible or model._layer_is_live_preview):
            self._preview_visible = False
            if model._layer_is_live_preview:
                model.hide_preview(delete_layer=True)
            model.update_preview()

    async def _run(self):
        model = ensure(self._model())
        client = model._connection.client_if_connected
        if not isinstance(client, ComfyClient):
            self.is_active = False
            return
        current: WorkflowInput | None = None
        submitted: WorkflowInput | None = None
        job: Job | None = None
        revision = self._revision
        session = self._session
        changed_at = 0.0
        prompt: tuple[str, ...] | None = None
        prepared_prompt: tuple[str, ...] | None = None
        prompt_changed_at = 0.0
        cancel_requested = False
        keep_live_models_failed = False
        try:
            while (
                (self.is_active or job)
                and model.document.is_valid
                and model._connection.client_if_connected is client
            ):
                if session != self._session:
                    current = submitted = None
                    session = self._session
                    keep_live_models_failed = False
                if self.is_active and not self.available:
                    self.is_active = False
                if self._preview_visible and not model.document.is_active:
                    self.suspend()
                ready = (
                    self.is_active
                    and model.document.is_active
                    and not any(
                        other is not job and other.state in (JobState.queued, JobState.executing)
                        for other in model.jobs
                    )
                )
                prepared: tuple[WorkflowInput, JobParams] | None = None
                if ready:
                    now = time.monotonic()
                    regions = model.active_regions
                    new_prompt = (
                        regions.positive,
                        regions.negative,
                        *(r.positive for r in regions),
                    )
                    if new_prompt != prompt:
                        prompt_changed_at = now if prompt is not None else 0.0
                        prompt = new_prompt
                    if now - prompt_changed_at >= self.debounce:
                        new_input, params, _conditioning, _loras = model._prepare_workflow(
                            seed=model.seed, fast_preview=True
                        )
                        prepared = (new_input, params)
                        if current != new_input:
                            if current and ensure(current.sampling).seed != model.seed:
                                changed_at = 0.0
                            else:
                                changed_at = prompt_changed_at if prompt != prepared_prompt else now
                            current = new_input
                        prepared_prompt = prompt
                if job is not None:
                    stale = prepared is None or current != submitted or revision != self._revision
                    if job.state in (JobState.finished, JobState.cancelled):
                        if job.params.metadata.get("keep_live_models_failed"):
                            keep_live_models_failed = True
                            if revision == self._revision:
                                submitted = None
                        if not stale and not cancel_requested and job.results:
                            image = job.results[0]
                            bounds = Bounds(*job.params.bounds.offset, *image.extent)
                            model._write_preview_layer(
                                _("[Live] Preview"), image, bounds, live=True
                            )
                            self._preview_visible = True
                        if job in model.jobs:
                            model.jobs.remove(job)
                        if (stale or cancel_requested) and revision == self._revision:
                            submitted = None
                        job = None
                    elif stale and not cancel_requested and job.id:
                        cancel_requested = True
                        await client.cancel_preview(job.id)
                elif (
                    prepared
                    and current != submitted
                    and time.monotonic() - changed_at >= self.debounce
                ):
                    new_input, params = prepared
                    model.clear_error()
                    params.seed = ensure(new_input.sampling).seed
                    params.workflow_kind = new_input.kind
                    if (
                        settings.keep_live_models_loaded
                        and model.arch is Arch.krea2
                        and not keep_live_models_failed
                        and "KritaKeepLiveModelsLoaded" in client.models.node_inputs
                    ):
                        self.vram_warning = no_error
                        new_input = replace(
                            new_input,
                            models=replace(ensure(new_input.models), keep_live_models_loaded=True),
                        )
                        params.metadata["keep_live_models"] = True
                    job = model.jobs.add(JobKind.live_generation, params)
                    submitted, revision = current, self._revision
                    cancel_requested = False
                    await model._enqueue_job(job, new_input)
                await asyncio.sleep(self.poll_interval)
        finally:
            self.is_active = False
            if job is not None and job in model.jobs:
                try:
                    if job.id and model._connection.client_if_connected is client:
                        await client.cancel_preview(job.id)
                finally:
                    if job in model.jobs:
                        model.jobs.remove(job)


class LiveScheduler:
    poll_rate = 0.1
    default_grace_period = 0.25  # seconds to delay after most recent document edit
    max_wait_time = 3.0  # maximum seconds to delay over total editing time
    delay_threshold = 1.5  # use delay only if average generation time exceeds this value

    def __init__(self):
        self._last_input: WorkflowInput | None = None
        self._last_change = 0.0
        self._oldest_change = 0.0
        self._has_changes = True
        self._generation_start_time = 0.0
        self._generation_times: deque[float] = deque(maxlen=10)

    def should_generate(self, input: WorkflowInput):
        now = time.monotonic()
        if self._last_input != input:
            self._last_input = input
            self._last_change = now
            if not self._has_changes:
                self._oldest_change = now
            self._has_changes = True

        time_since_last_change = now - self._last_change
        time_since_oldest_change = now - self._oldest_change
        return self._has_changes and (
            time_since_last_change >= self.grace_period
            or time_since_oldest_change >= self.max_wait_time
        )

    def notify_generation_started(self):
        self._generation_start_time = time.monotonic()
        self._has_changes = False

    def notify_generation_finished(self):
        self._generation_times.append(time.monotonic() - self._generation_start_time)

    @property
    def average_generation_time(self):
        return sum(self._generation_times) / max(1, len(self._generation_times))

    @property
    def grace_period(self):
        if self.average_generation_time > self.delay_threshold:
            return self.default_grace_period
        return 0.0


class LiveWorkspace(QObject, ObservableProperties):
    is_active = Property(False, setter="toggle")
    is_recording = Property(False, setter="toggle_record")
    strength = Property(0.3, persist=True)
    has_result = Property(False)

    is_active_changed = pyqtSignal(bool)
    is_recording_changed = pyqtSignal(bool)
    strength_changed = pyqtSignal(float)
    seed_changed = pyqtSignal(int)
    has_result_changed = pyqtSignal(bool)
    result_available = pyqtSignal(Image)
    modified = pyqtSignal(QObject, str)

    def __init__(self, model: DocumentModel):
        super().__init__()
        self._model = weakref.ref(model)
        self._scheduler = LiveScheduler()
        self._result: Image | None = None
        self._result_composition: Image | None = None
        self._result_params: JobParams | None = None
        self._keyframes_folder: Path | None = None
        self._keyframe_start = 0
        self._keyframe_index = 0
        self._keyframes: list[Path] = []
        model.jobs.job_finished.connect(self.handle_job_finished)

    @property
    def model(self):
        return ensure(self._model())

    def toggle(self, active: bool):
        if self.is_active != active:
            self._is_active = active
            self.is_active_changed.emit(active)
            if active:
                eventloop.run(_report_errors(self.model, self._continue_generating()))
            else:
                self.is_recording = False

    def toggle_record(self, active: bool):
        if self.is_recording != active:
            if active and not self._start_recording():
                self.model.report_error(
                    _("Cannot save recorded frames, document must be saved first!")
                )
                return
            self._is_recording = active
            self.is_active = active
            self.is_recording_changed.emit(active)
            if not active:
                self._import_animation()

    def handle_job_finished(self, job: Job):
        if job.kind is JobKind.live_preview:
            if len(job.results) > 0:
                self.set_result(job.results[0], job.params)
            self.is_active = self._is_active and self.model.document.is_active
            self._scheduler.notify_generation_finished()
            eventloop.run(_report_errors(self.model, self._continue_generating()))

    async def _continue_generating(self):
        while self.is_active:
            if self.model.document.is_active:
                new_input, job_params = self.model._prepare_live_workflow()
                if self._scheduler.should_generate(new_input):
                    await self.model._generate_live(new_input, job_params)
                    self._scheduler.notify_generation_started()
                    return
            await asyncio.sleep(self._scheduler.poll_rate)

    def apply_result(self, layer_only=False):
        assert self.result is not None and self._result_params is not None
        params = copy(self._result_params)
        if layer_only and len(self._result_params.regions) > 0:
            active = Region.link_target(self.model.layers.active).id_string
            if region := next((r for r in params.regions if r.layer_id == active), None):
                params.regions = [region]

        behavior = settings.apply_behavior_live
        region_behavior = settings.apply_region_behavior_live
        if layer_only:
            behavior = ApplyBehavior.layer
            region_behavior = ApplyRegionBehavior.layer_group
        self.model.apply_result(self.result, params, behavior, region_behavior)

        if settings.new_seed_after_apply:
            self.model.generate_seed()

    @property
    def result(self):
        return self._result

    @property
    def result_composition(self):
        return self._result_composition

    def set_result(self, value: Image, params: JobParams):
        canvas = self.model._get_current_image(params.bounds, exclude_internal=False)
        painter = QPainter(canvas._qimage)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Multiply)
        painter.setBrush(QBrush(QColor(0, 0, 96, 192), Qt.BrushStyle.DiagCrossPattern))
        painter.drawRect(0, 0, canvas.width, canvas.height)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.drawImage(0, 0, value._qimage)
        painter.end()
        self._result = value
        self._result_composition = canvas
        self._result_params = params
        self.result_available.emit(canvas)
        self.has_result = True

        if self.is_recording:
            self._save_frame(value, params.bounds)

    def _start_recording(self):
        doc_filename = self.model.document.filename
        if doc_filename:
            folder = media_storage.session().folder("live-frames") / uuid.uuid4().hex
            folder.mkdir(exist_ok=True)
            self._keyframes_folder = folder
            while (self._keyframes_folder / f"frame-{self._keyframe_index}.webp").exists():
                self._keyframe_index += 1
            self._keyframe_start = self._keyframe_index
        else:
            self._keyframes_folder = None
        return self._keyframes_folder

    def _save_frame(self, image: Image, bounds: Bounds):
        assert self._keyframes_folder is not None
        filename = self._keyframes_folder / f"frame-{self._keyframe_index}.webp"
        self._keyframe_index += 1

        extent = self.model.document.extent
        if bounds is not None and bounds.extent != extent:
            image = Image.crop(image, bounds)
        image.save(filename)
        self._keyframes.append(filename)

    def _import_animation(self):
        if len(self._keyframes) == 0:
            return  # button toggled without recording a frame in between
        self.model.document.import_animation(self._keyframes, self._keyframe_start)
        start, end = self._keyframe_start, self._keyframe_start + len(self._keyframes)
        prompt = self.model.regions.active_or_root.positive
        self.model.layers.active.name = f"[Rec] {start}-{end}: {prompt}"
        self._keyframes = []


class SamplingQuality(Enum):
    fast = 0
    quality = 1


class AnimationWorkspace(QObject, ObservableProperties):
    sampling_quality = Property(SamplingQuality.fast, persist=True)
    target_layer = Property(QUuid(), persist=True)
    batch_mode = Property(True, persist=True)

    sampling_quality_changed = pyqtSignal(SamplingQuality)
    target_layer_changed = pyqtSignal(QUuid)
    batch_mode_changed = pyqtSignal(bool)
    target_image_changed = pyqtSignal(Image)
    modified = pyqtSignal(QObject, str)

    _model: DocumentModel
    _keyframes_folder: Path | None = None
    _keyframes: dict[str, list[Path]]

    def __init__(self, model: DocumentModel):
        super().__init__()
        self._model = model
        self._keyframes = {}
        self.target_layer_changed.connect(self._update_target_image)
        model.document.current_time_changed.connect(self._update_target_image)
        model.jobs.job_finished.connect(self.handle_job_finished)

    def generate(self):
        if self.batch_mode:
            self.generate_batch()
        else:
            self.generate_frame()

    def generate_frame(self):
        self._model.clear_error()
        eventloop.run(_report_errors(self._model, self._generate_frame()))

    def _prepare_input(self, canvas: Image | Extent, seed: int, time: int):
        m = self._model

        kind = WorkflowKind.generate
        if m.strength < 1.0 or m.is_editing:
            kind = WorkflowKind.refine
        bounds = Bounds(0, 0, *m.document.extent)
        is_live = self.sampling_quality is SamplingQuality.fast
        conditioning, _ = process_regions(m.regions, bounds, self._model.layers.root, time=time)
        conditioning.language = m.prompt_translation_language
        conditioning, ref_layers = m._add_reference_layers(conditioning)
        conditioning, loras, _prompt_meta = workflow.prepare_prompts(
            conditioning, m.style, seed, m.arch, None, ref_layers, is_live=is_live
        )

        return workflow.prepare(
            kind,
            canvas,
            conditioning,
            style=m.style,
            seed=seed,
            loras=loras,
            perf=m._performance_settings(m._connection.client),
            models=m._connection.client.models,
            files=FileLibrary.instance(),
            strength=m.strength,
            is_live=is_live,
        )

    async def _generate_frame(self):
        m = self._model
        requires_image = m.strength < 1.0 or m.is_editing
        bounds = Bounds(0, 0, *m.document.extent)
        canvas = m._get_current_image(bounds) if requires_image else bounds.extent
        seed = m.seed if m.fixed_seed else workflow.generate_seed()
        inputs = self._prepare_input(canvas, seed, m.document.current_time)
        params = JobParams(bounds, m.regions.positive, frame=(m.document.current_time, 0, 0))
        await m.enqueue_jobs(inputs, JobKind.animation_frame, params)

    def generate_batch(self):
        m = self._model
        doc = m.document
        requires_image = m.strength < 1.0 or m.is_editing
        if requires_image and not m.layers.active.is_animated:
            m.report_error(_("The active layer does not contain an animation."))
            return

        if doc.filename:
            folder = media_storage.session().folder("animation-frames") / uuid.uuid4().hex
            folder.mkdir(exist_ok=True)
            self._keyframes_folder = folder
        else:
            m.report_error(_("Document must be saved before generating an animation."))
            return

        m.clear_error()
        eventloop.run(_report_errors(m, self._generate_batch()))

    async def _generate_batch(self):
        m = self._model
        doc = m.document
        layer = m.layers.active
        start_frame, end_frame = doc.playback_time_range
        extent = doc.extent
        bounds = Bounds(0, 0, *extent)
        seed = m.seed if m.fixed_seed else workflow.generate_seed()
        animation_id = str(uuid.uuid4())

        for frame in range(start_frame, end_frame + 1):
            if layer.node.hasKeyframeAtTime(frame) or m.strength == 1.0:
                canvas: Image | Extent = extent
                if m.strength < 1.0 or m.is_editing:
                    canvas = layer.get_pixels(time=frame)

                inputs = self._prepare_input(canvas, seed, frame)
                params = JobParams(bounds, self._model.regions.active_or_root.positive)
                params.frame = (frame, start_frame, end_frame)
                params.animation_id = animation_id
                await self._model.enqueue_jobs(inputs, JobKind.animation_batch, params)

    def handle_job_finished(self, job: Job):
        if job.kind is JobKind.animation_batch:
            assert self._keyframes_folder is not None
            frame, __, end = job.params.frame
            keyframes = self._keyframes.setdefault(job.params.animation_id, [])
            if len(job.results) > 0:
                image = job.results[0]
                filename = self._keyframes_folder / f"frame-{frame}.png"
                image.save(filename)
                keyframes.append(filename)
                self.target_image_changed.emit(image)
            elif len(keyframes) > 0:
                # Execution was cached because image content is the same as previous frame
                keyframes.append(keyframes[-1])
            if frame == end:
                self._import_animation(job)

        elif job.kind is JobKind.animation_frame:
            if len(job.results) > 0:
                doc = self._model.document
                if job.params.frame[0] != doc.current_time:
                    self._model.report_error(_("Generated frame does not match current time"))
                    return
                if layer := self._model.layers.find(self.target_layer):
                    image = job.results[0]
                    layer.write_pixels(image, job.params.bounds, make_visible=False)
                    self.target_image_changed.emit(image)
                else:
                    self._model.report_error(_("Target layer not found"))

    def _import_animation(self, job: Job):
        doc = self._model.document
        keyframes = self._keyframes.pop(job.params.animation_id)
        _, start, end = job.params.frame
        doc.import_animation(keyframes, start)
        eventloop.run(self._update_layer_name(f"[Generated] {start}-{end}: {job.params.name}"))

    async def _update_layer_name(self, name: str):
        doc = self._model.document
        doc.layers.active.name = name
        self.target_layer = doc.layers.active.id

    def _update_target_image(self):
        if self.batch_mode:
            return
        if layer := self._model.layers.find(self.target_layer):
            bounds = Bounds(0, 0, *self._model.document.extent)
            image = layer.get_pixels(bounds)
            self.target_image_changed.emit(image)


_missing_segment_nodes = {
    SegmentMode.subject: _(
        "Select Subject needs a background removal model on the server: the"
        " ComfyUI-Easy-Use node pack, or a model in ComfyUI's models/background_removal"
    ),
    SegmentMode.text: _("Select by Text needs the ComfyUI-KJNodes node pack on the server"),
}


def _segment_core_model(nodes) -> str:
    if workflow.segment_core_node not in nodes or workflow.segment_core_loader not in nodes:
        return ""
    models = nodes.options(workflow.segment_core_loader, "bg_removal_name")
    return models[0] if models else ""


def _dlss5_metadata(input: WorkflowInput, area: str):
    """The DLSS5 settings a result was made with, stored with the job so saved images,
    Eagle exports and "Info to Clipboard" record them. `tiles` is 0 for a single pass."""
    tiles = workflow.dlss5_tile_count(input.extent.input)
    return {"dlss5": asdict(ensure(input.dlss5)) | {"area": area, "tiles": tiles}}


_model_file_extensions = (".safetensors", ".ckpt", ".gguf", ".sft", ".pt", ".pth", ".bin")
_model_file_suffix = re.compile(
    r"[-_.](fp8|fp16|bf16|fp32|e4m3fn|e5m2|nf4|q\d(_k)?(_[sml01])?|pruned|emaonly|ema)$",
    re.IGNORECASE,
)


def _short_model_name(checkpoint: str):
    """Eg. "flux1-dev" for "flux/flux1-dev-Q8_0.gguf" - folder, extension and precision dropped."""
    stem = checkpoint.replace("\\", "/").rsplit("/", 1)[-1]
    if (dot := stem.rfind(".")) > 0 and stem[dot:].lower() in _model_file_extensions:
        stem = stem[:dot]
    while (shorter := _model_file_suffix.sub("", stem)) != stem and shorter:
        stem = shorter
    return trim_text(stem, 40)


def _model_name_prefix(params: JobParams):
    checkpoint = params.metadata.get("checkpoint")
    if not settings.layer_name_model_prefix or not isinstance(checkpoint, str) or not checkpoint:
        return ""
    return f"[{_short_model_name(checkpoint)}] "


def _dlss5_name_prefix(metadata: dict[str, Any]):
    """Eg. "[DLSS5 Natural, M, 1.0, 18 tiles]" - history entry and layer name."""
    d = metadata["dlss5"]
    parts = [d["style"], d["model_preset"], str(d["intensity"])]
    if d["tiles"]:
        parts.append(_("{count} tiles").format(count=d["tiles"]))
    return f"[DLSS5 {', '.join(parts)}]"


def get_selection_modifiers(
    arch: Arch | InpaintContext, inpaint_mode: InpaintMode, strength: float, min_size=256
):
    if arch is Arch.minimax_h3_image:
        return SelectionModifiers(pad_rel=settings.selection_padding / 100, size_min_px=min_size)
    if arch is InpaintContext.mask_bounds:  # use exact bounds, no padding
        return SelectionModifiers(multiple=1)

    feather = settings.selection_feather / 100
    invert = False

    if inpaint_mode is InpaintMode.replace_background and strength == 1.0:
        # only minimal grow/feather as there is often no desired transition between
        # forground object and background (to be replaced by something else entirely)
        feather = min(feather, 0.01)
        invert = True

    return SelectionModifiers(
        feather_rel=feather * strength,
        feather_min_px=round(settings.selection_min_transition * strength),
        pad_rel=settings.selection_padding / 100,
        pad_offset_px=settings.selection_grow_offset,
        size_min_px=min_size,
        multiple=resolution.diffusion_multiple,
        invert=invert,
    )


def calc_selection_pre_process(
    inpaint: InpaintParams, bounds: Bounds | None, mods: SelectionModifiers
):
    """
    Computes the parameters grow, feather and blend for mask processing in the workflow:
    * denoise_mask = selection -> dilate(size=grow) -> blur(size=feather)
    * composite_mask = denoise_mask -> erode(size=blend/2) -> blur(size=blend)
    Both masks should always be fully opaque inside the original selection mask.
    """
    inpaint = copy(inpaint)
    if bounds is None or settings.selection_feather == 0:
        inpaint.feather = 0
        inpaint.grow = 0
        inpaint.blend = 0
        return inpaint

    size_factor = bounds.extent.diagonal
    inpaint.feather = int(mods.feather_rel * size_factor)
    if not mods.invert:
        inpaint.feather = max(inpaint.feather, mods.feather_min_px)
    inpaint.grow = settings.selection_grow_offset + inpaint.feather // 2
    inpaint.blend = min(settings.selection_blend, inpaint.grow + inpaint.feather // 2)
    return inpaint


async def _report_errors(parent: DocumentModel, coro):
    try:
        return await coro
    except NetworkError as e:
        parent.report_error(f"{util.log_error(e)} [url={e.url}, code={e.code}]")
    except Exception as e:
        parent.report_error(util.log_error(e))


def _save_job_result(model: DocumentModel, job: Job | None, index: int):
    assert job is not None, "Cannot save result, invalid job id"
    assert len(job.results) > index, "Cannot save result, invalid result index"
    assert model.document.filename, "Cannot save result, document is not saved"
    timestamp = job.timestamp.astimezone().strftime("%Y%m%d-%H%M%S")
    cur_timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    prompt = util.sanitize_prompt(job.params.name)
    path = Path(model.document.filename)
    name_template = (
        settings.save_image_file_name_format
        or "{document_name}-generated-{job_timestamp}-{job_index}-{prompt}"
    )
    try:
        image_name = name_template.format(
            document_name=path.stem,
            job_timestamp=timestamp,
            current_timestamp=cur_timestamp,
            job_index=index,
            prompt=prompt,
        )
    except Exception:
        image_name = f"{path.stem}-generated-{timestamp}-{index}-{prompt}"

    ext = "." + settings.save_image_format.extension
    path = path.parent / f"{image_name}{ext}"
    path = util.find_unused_path(path)
    base_image = model._get_current_image(Bounds(0, 0, *model.document.extent))
    result_image = job.results[index]
    base_image.draw_image(result_image, job.params.bounds.offset)

    if settings.save_image_metadata and ext == ".png":
        metadata_text = create_img_metadata(job.params)
        base_image.save_png_with_metadata(
            filepath=path, metadata_text=metadata_text, format=settings.save_image_format
        )
    else:
        quality = None
        if settings.save_image_format is ImageFileFormat.webp:
            quality = settings.save_image_quality_webp
        elif settings.save_image_format is ImageFileFormat.jpeg:
            quality = settings.save_image_quality_jpeg

        base_image.save(path, settings.save_image_format, quality)

    if settings.server_mode is ServerMode.cloud:
        xmp = create_ai_generated_xmp(job.params.workflow_kind)
        base_image.write_xmp_metadata(path, xmp)
