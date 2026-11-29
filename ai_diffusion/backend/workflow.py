from __future__ import annotations

import math
import random
from copy import copy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple

from ..files import FileFormat, FileLibrary
from ..image import Bounds, Extent, Image, ImageCollection, Mask, multiple_of
from ..localization import translate as _
from ..settings import PerformanceSettings, settings
from ..style import SamplerPresets, Style, StyleSettings
from ..text import (
    eval_wildcards,
    extract_loras,
    merge_prompt,
    reference_name_mapping,
    replace_layers,
    replace_reference_names,
    strip_prompt_comments,
)
from ..util import ensure, median_or_zero, unique
from . import moss_layout, resolution, resources
from .api import (
    CameraView,
    CheckpointInput,
    ConditioningInput,
    ControlInput,
    CustomStyleInput,
    CustomWorkflowInput,
    Dlss5Input,
    ExtentInput,
    FillMode,
    ImageInput,
    InpaintMode,
    InpaintParams,
    LoraInput,
    RegionInput,
    SamplingInput,
    SegmentInput,
    SegmentMode,
    UpscaleInput,
    WorkflowInput,
    WorkflowKind,
)
from .client import ClientModels, ModelDict, resolve_arch
from .comfy_workflow import (
    ComfyNode,
    ComfyRunMode,
    ComfyWorkflow,
    ConditioningOutput,
    Input,
    Output,
)
from .resolution import ScaledExtent, ScaleMode, TileLayout, get_inpaint_reference
from .resources import Arch, ControlMode, ResourceId, ResourceKind, UpscalerName


def detect_inpaint_mode(extent: Extent, area: Bounds):
    if area.width >= extent.width or area.height >= extent.height:
        return InpaintMode.expand
    return InpaintMode.fill


def generate_seed():
    # Currently only using 32 bit because Qt widgets don't support int64
    return random.randint(0, 2**32 - 1)


def sampling_from_style(style: Style, strength: float, is_live: bool):
    sampler_name = style.live_sampler if is_live else style.sampler
    cfg = style.live_cfg_scale if is_live else style.cfg_scale
    min_steps, max_steps = style.get_steps(is_live=is_live)
    preset = SamplerPresets.instance()[sampler_name]
    result = SamplingInput(
        sampler=preset.sampler,
        scheduler=preset.scheduler,
        cfg_scale=cfg or preset.cfg,
        total_steps=max_steps,
    )
    if strength < 1.0:
        result.total_steps, result.start_step = apply_strength(strength, max_steps, min_steps)
    return result


def apply_strength(strength: float, steps: int, min_steps: int = 0) -> tuple[int, int]:
    start_at_step = round(steps * (1 - strength))

    if min_steps and steps - start_at_step < min_steps:
        steps = math.floor(min_steps / strength)
        start_at_step = steps - min_steps

    return steps, start_at_step


# Given the pair we got from `apply_strength`, reconstruct a weight (in percent).
# representing a natural midpoint of the range.
# For example, if the pair is 4/8, return 50.
# This is used for snapping the strength widget.
# If the resulting step-count is adjusted upward as per above, no such
# midpoint can be reliably determined. In that case, we return None.
def snap_to_percent(steps: int, start_at_step: int, max_steps: int) -> int | None:
    if steps != max_steps:
        return None
    return round((steps - start_at_step) * 100 / steps)


def _sampler_params(sampling: SamplingInput, extent: Extent, strength: float | None = None):
    params: dict[str, Any] = {
        "sampler": sampling.sampler,
        "scheduler": sampling.scheduler,
        "steps": sampling.total_steps,
        "start_at_step": sampling.start_step,
        "cfg": sampling.cfg_scale,
        "seed": sampling.seed,
        "extent": extent,
    }
    if strength is not None:
        params["steps"], params["start_at_step"] = apply_strength(strength, sampling.total_steps)
    return params


def load_checkpoint_with_lora(
    w: ComfyWorkflow, checkpoint: CheckpointInput, models: ClientModels, *, h3_pose=False
):
    arch = checkpoint.version
    model_info = models.checkpoints.get(checkpoint.checkpoint)
    if model_info is None:
        raise RuntimeError(f"Style checkpoint {checkpoint.checkpoint} not found")

    clip, vae = None, None
    match model_info.format:
        case FileFormat.checkpoint:
            model, clip, vae = w.load_checkpoint(model_info.filename)
        case FileFormat.diffusion:
            model = w.load_diffusion_model(model_info.filename)
        case _:
            raise RuntimeError(
                f"Style checkpoint {checkpoint.checkpoint} has an unsupported format {model_info.format.name}"
            )

    if clip is None or arch is Arch.sd3:
        te = models.for_arch(arch).text_encoder
        match arch:
            case Arch.sd15:
                clip = w.load_clip(te["clip_l"], "stable_diffusion")
            case Arch.sdxl | Arch.illu | Arch.illu_v:
                clip = w.load_dual_clip(te["clip_g"], te["clip_l"], type="sdxl")
            case Arch.sd3:
                if te.find("t5"):
                    clip = w.load_triple_clip(te["clip_l"], te["clip_g"], te["t5"])
                else:
                    clip = w.load_dual_clip(te["clip_g"], te["clip_l"], type="sd3")
            case Arch.flux | Arch.flux_k:
                clip = w.load_dual_clip(te["clip_l"], te["t5"], type="flux")
            case Arch.flux2_4b:
                clip = w.load_clip(te["qwen_3_4b"], type="flux2")
            case Arch.flux2_9b:
                clip = w.load_clip(te["qwen_3_8b"], type="flux2")
            case Arch.chroma:
                clip = w.load_clip(te["t5"], type="chroma")
                clip = w.t5_tokenizer_options(clip, min_padding=1, min_length=0)
            case Arch.qwen | Arch.qwen_e | Arch.qwen_e_p | Arch.qwen_l:
                clip = w.load_clip(te["qwen"], type="qwen_image")
            case Arch.anima:
                clip = w.load_clip(te["qwen_3_06b"], type="omnigen2")
            case Arch.zimage:
                clip = w.load_clip(te["qwen_3_4b"], type="lumina2")
            case Arch.ernie:
                clip = w.load_clip(te["ministral"], type="flux2")
            case Arch.krea2:
                clip = w.load_clip(te["qwen_3vl_4b"], type="krea2")
            case Arch.minimax_h3_image:
                encoder = te.find("h3_qwen3vl") if h3_pose else te.find("h3_heretic")
                clip = w.load_clip(encoder or te.find("h3_heretic") or te["h3_qwen3vl"], "minimax")
            case Arch.moss:
                clip = w.load_clip(te["qwen_3.5_9b"], type="moss_image")
            case _:
                raise RuntimeError(f"No text encoder for model architecture {arch.name}")

    if arch.supports_clip_skip and checkpoint.clip_skip != StyleSettings.clip_skip.default:
        clip = w.clip_set_last_layer(clip, (checkpoint.clip_skip * -1))

    if checkpoint.vae and checkpoint.vae != StyleSettings.vae.default:
        vae = w.load_vae(checkpoint.vae)
    if vae is None:
        vae = w.load_vae(models.for_arch(arch).vae)

    support_fbc = arch in [Arch.flux, Arch.sd3] or arch.is_sdxl_like
    if checkpoint.dynamic_caching and support_fbc:
        model = w.easy_cache(model, arch)

    for lora in checkpoint.loras:
        filename = lora.name.replace("\\", "/").rsplit("/", 1)[-1].lower()
        if (arch, filename) in (
            (Arch.moss, moss_live_lora),
            (Arch.moss, moss_pose_lora),
            (Arch.minimax_h3_image, h3_live_lora),
        ):
            model = w.load_lora_model(model, lora.name, lora.strength)
        else:
            model, clip = w.load_lora(model, clip, lora.name, lora.strength, lora.strength)

    if checkpoint.keep_live_models_loaded and arch is Arch.krea2:
        model, clip = w.add_cached("KritaKeepLiveModelsLoaded", 2, model=model, clip=clip)

    if arch is Arch.sd3:
        model = w.model_sampling_sd3(model)

    if checkpoint.v_prediction_zsnr and arch is not Arch.minimax_h3_image:
        model = w.model_sampling_discrete(model, "v_prediction", zsnr=True)

    is_zsnr = (
        checkpoint.v_prediction_zsnr or arch is Arch.illu_v
    ) and arch is not Arch.minimax_h3_image
    if is_zsnr and checkpoint.rescale_cfg > 0:
        model = w.rescale_cfg(model, checkpoint.rescale_cfg)

    if arch.supports_lcm:
        lcm_lora = models.for_arch(arch).lora.find("lcm")
        if lcm_lora and any(l.name == lcm_lora for l in checkpoint.loras):
            model = w.model_sampling_discrete(model, "lcm")

    if arch.supports_attention_guidance and checkpoint.self_attention_guidance:
        model = w.apply_self_attention_guidance(model)

    return model, Clip(clip, arch), vae


def vae_encode(w: ComfyWorkflow, vae: Output, image: Output, tiled: bool):
    if tiled:
        return w.vae_encode_tiled(vae, image)
    return w.vae_encode(vae, image)


def vae_decode(w: ComfyWorkflow, vae: Output, latent: Output, tiled: bool):
    if tiled:
        return w.vae_decode_tiled(vae, latent)
    return w.vae_decode(vae, latent)


def setup_latent_layers(w: ComfyWorkflow, latent: Output, extent: Extent, layer_count: int):
    if layer_count > 1:
        latent = w.empty_latent_layers(extent, layer_count)
    return latent


def pack_latent_layers(w: ComfyWorkflow, latent: Output, params: MiscParams):
    if params.layer_count > 1:
        latent = w.cut_latent_to_batch(latent, dim="t", slice=params.batch_count)
    return latent


class ImageReshape(NamedTuple):
    """Instructions to optionally crop and/or resize an image.
    The crop is done first. A crop is only performed if the image matches the trigger extent."""

    target_extent: Extent | None
    crop: tuple[Extent, Bounds] | None = None


no_reshape = ImageReshape(None, None)


class ImageOutput:
    """Wraps an image/mask or the output of a loaded image/mask.
    Allows to consume the image with optional resizing and cropping.
    Resize and crop operations are cached to avoid duplicating nodes in the workflow."""

    def __init__(self, image: Image | Output | None, is_mask: bool = False):
        if isinstance(image, Output):
            self.image = None
            self._output = image
        else:
            self.image = image
            self._output = None
        self.is_mask = is_mask
        self._scaled: Output | None = None
        self._cropped: Output | None = None
        self._scale: Extent | None = None
        self._bounds: Bounds | None = None

    def load(
        self,
        w: ComfyWorkflow,
        reshape: Extent | ImageReshape = no_reshape,
        default_image: Output | None = None,
    ):
        if isinstance(reshape, Extent):
            reshape = ImageReshape(reshape)

        if self._output is None:
            if self.image is None:
                self._output = ensure(default_image)
                if reshape.target_extent is not None:
                    self._output = w.scale_image(self._output, reshape.target_extent)
            elif self.is_mask:
                self._output = w.load_mask(self.image)
            else:
                self._output = w.load_image(self.image)

        result = self._output
        if self.image is None:
            return result  # default image
        extent = self.image.extent

        if reshape.crop is not None:
            trigger_extent, crop_bounds = reshape.crop
            if extent == trigger_extent:
                if self._cropped is None or self._bounds != crop_bounds:
                    if self.is_mask:
                        self._cropped = w.crop_mask(result, crop_bounds)
                    else:
                        self._cropped = w.crop_image(result, crop_bounds)
                    self._bounds = crop_bounds
                result = self._cropped
                extent = crop_bounds.extent

        if reshape.target_extent is not None and extent != reshape.target_extent:
            if self._scaled is None or self._scale != reshape.target_extent:
                if self.is_mask:
                    self._scaled = w.scale_mask(result, reshape.target_extent)
                else:
                    self._scaled = w.scale_control_image(result, reshape.target_extent)
                self._scale = reshape.target_extent
            result = self._scaled

        return result

    def __bool__(self):
        return self.image is not None


@dataclass
class Control:
    mode: ControlMode
    image: ImageOutput
    mask: ImageOutput | None = None
    strength: float = 1.0
    range: tuple[float, float] = (0.0, 1.0)

    @staticmethod
    def from_input(i: ControlInput):
        return Control(i.mode, ImageOutput(i.image), None, i.strength, i.range)


class Clip(NamedTuple):
    model: Output
    arch: Arch


class TextPrompt:
    text: str
    language: str
    # Cached values to avoid re-encoding the same text for multiple regions and passes
    _output: Output | None = None
    _clip: Clip | None = None  # can be different due to Lora hooks

    def __init__(self, text: str, language: str):
        self.text = text
        self.language = language

    def encode(
        self,
        w: ComfyWorkflow,
        clip: Clip,
        style_prompt: str | None = None,
        images: list[Output] | None = None,
    ):
        text = self.text
        if text != "" and style_prompt is not None:
            text = merge_prompt(text, style_prompt, self.language)

        if self._output is None or self._clip != clip:
            if text and self.language:
                text = w.translate(text)

            if clip.arch is Arch.qwen_e and images:
                image = w.image_stitch(images)
                self._output = w.text_encode_qwen_image_edit(clip.model, None, image, text)
            elif clip.arch is Arch.qwen_e_p and images:
                self._output = w.text_encode_qwen_image_edit_plus(clip.model, None, images, text)
            elif clip.arch is Arch.krea2 and images:
                image_a = images[0]
                image_b = images[1] if len(images) > 1 else None
                self._output = w.krea2_edit_grounded_encode(clip.model, text, image_a, image_b)
            else:
                self._output = w.clip_text_encode(clip.model, text)

            if text == "" and clip.arch.is_sdxl_like:
                self._output = w.conditioning_zero_out(self._output)
            self._clip = clip
        return self._output


@dataclass
class Region:
    mask: ImageOutput
    bounds: Bounds
    positive: TextPrompt
    control: list[Control] = field(default_factory=list)
    loras: list[LoraInput] = field(default_factory=list)
    is_background: bool = False
    clip: Clip | None = None

    @staticmethod
    def from_input(i: RegionInput, index: int, language: str):
        control = [Control.from_input(c) for c in i.control]
        mask = ImageOutput(i.mask, is_mask=True)
        return Region(
            mask,
            i.bounds,
            TextPrompt(i.positive, language),
            control,
            i.loras,
            is_background=index == 0,
        )

    def patch_clip(self, w: ComfyWorkflow, clip: Clip):
        if self.clip is None:
            self.clip = clip
            if len(self.loras) > 0:
                hooks = w.create_hook_lora([(lora.name, lora.strength) for lora in self.loras])
                self.clip = Clip(w.set_clip_hooks(clip.model, hooks), clip.arch)
        return self.clip

    def encode_prompt(self, w: ComfyWorkflow, clip: Clip, style_prompt: str | None = None):
        return self.positive.encode(w, self.patch_clip(w, clip), style_prompt)

    def copy(self):
        control = [copy(c) for c in self.control]
        loras = copy(self.loras)
        return Region(
            self.mask, self.bounds, self.positive, control, loras, self.is_background, self.clip
        )


@dataclass
class Conditioning:
    positive: TextPrompt
    negative: TextPrompt | None
    control: list[Control] = field(default_factory=list)
    regions: list[Region] = field(default_factory=list)
    style_prompt: str = ""
    edit_reference: bool = False
    krea2_ref_boost: float = 1.0

    @staticmethod
    def from_input(
        i: ConditioningInput, sampling: SamplingInput | None, models: CheckpointInput | None = None
    ):
        has_negative = sampling and sampling.cfg_scale > 1
        ref_boost = 1.0
        if models and models.version is Arch.krea2:
            names = [lora.name.lower() for lora in models.loras if lora.strength > 0]
            if any("krea2_general_edit_v2" in name for name in names):
                ref_boost = 4.0
            elif any("krea2_identity_edit_v2" in name for name in names):
                ref_boost = 2.0
        return Conditioning(
            TextPrompt(i.positive, i.language),
            TextPrompt(i.negative, i.language) if has_negative else None,
            [Control.from_input(c) for c in i.control],
            [Region.from_input(r, idx, i.language) for idx, r in enumerate(i.regions)],
            i.style,
            i.edit_reference,
            ref_boost,
        )

    def copy(self):
        return Conditioning(
            self.positive,
            self.negative,
            [copy(c) for c in self.control],
            [r.copy() for r in self.regions],
            self.style_prompt,
            self.edit_reference,
            self.krea2_ref_boost,
        )

    def downscale(self, original: Extent, target: Extent):
        downscale_control_images(self.all_control, original, target)

    @property
    def all_control(self):
        return self.control + [c for r in self.regions for c in r.control]

    @property
    def language(self):
        return self.positive.language


def downscale_control_images(
    control_layers: list[Control] | list[ControlInput], original: Extent, target: Extent
):
    # Meant to be called during preperation, when desired generation resolution is lower than canvas size:
    # no need to encode and send the full resolution images to the server.
    if original.width > target.width and original.height > target.height:
        for control in control_layers:
            assert isinstance(control.image, Image)
            # Only scale if control image resolution matches canvas resolution
            if control.image.extent == original and control.mode is not ControlMode.canny_edge:
                if isinstance(control, ControlInput):
                    control.image = Image.scale(control.image, target)
                elif control.image.image:
                    control.image.image = Image.scale(control.image.image, target)


def downscale_all_control_images(cond: ConditioningInput, original: Extent, target: Extent):
    downscale_control_images(cond.control, original, target)
    for region in cond.regions:
        downscale_control_images(region.control, original, target)


def encode_prompt(
    w: ComfyWorkflow,
    cond: Conditioning,
    clip: Clip,
    regions: Output | None,
    image: Output | None = None,
):
    ref_images = [image] if image is not None else []
    ref_images += [c.image.load(w) for c in cond.all_control if c.mode.is_ip_adapter]

    if len(cond.regions) <= 1 or all(len(r.loras) == 0 for r in cond.regions):
        positive = cond.positive.encode(w, clip, cond.style_prompt, ref_images)
        neg_images = ref_images if clip.arch is Arch.krea2 else None
        negative = cond.negative.encode(w, clip, images=neg_images) if cond.negative else positive
        return ConditioningOutput(positive, negative)

    assert regions is not None
    positive = None
    negative = None
    region_masks = w.list_region_masks(regions)

    for i, region in enumerate(cond.regions):
        region_positive = region.encode_prompt(w, clip, cond.style_prompt)
        region_negative = (
            cond.negative.encode(w, region.patch_clip(w, clip))
            if cond.negative
            else region_positive  # placeholder, won't be used
        )
        mask = w.mask_batch_element(region_masks, i)
        positive, negative = w.combine_masked_conditioning(
            region_positive, region_negative, positive, negative, mask
        )

    assert positive is not None and negative is not None
    return ConditioningOutput(positive, negative)


def apply_attention_mask(
    w: ComfyWorkflow,
    model: Output,
    cond: Conditioning,
    clip: Clip,
    shape: Extent | ImageReshape = no_reshape,
):
    if len(cond.regions) == 0:
        return model, None

    if len(cond.regions) == 1:
        region = cond.regions[0]
        cond.positive = region.positive
        cond.control += region.control
        return model, None

    bottom_region = cond.regions[0]
    if bottom_region.is_background:
        regions = w.background_region(bottom_region.encode_prompt(w, clip, cond.style_prompt))
        remaining = cond.regions[1:]
    else:
        regions = w.background_region(cond.positive.encode(w, clip, cond.style_prompt))
        remaining = cond.regions

    for region in remaining:
        mask = region.mask.load(w, shape)
        prompt = region.encode_prompt(w, clip, cond.style_prompt)
        regions = w.define_region(regions, mask, prompt)

    model = w.attention_mask(model, regions)
    return model, regions


def apply_control(
    w: ComfyWorkflow,
    model: Output,
    prompt: ConditioningOutput,
    control_layers: list[Control],
    shape: Extent | ImageReshape,
    vae: Output,
    models: ModelDict,
):
    patches = models.model_patch
    models = models.control
    control_lora: ControlMode | None = None
    is_illu = models.arch in [Arch.illu, Arch.illu_v]

    for control in (c for c in control_layers if c.mode.is_control_net):
        image = control.image.load(w, shape)
        if control.mode is ControlMode.inpaint and (models.arch is Arch.sd15 or is_illu):
            assert control.mask is not None, "Inpaint control requires a mask"
            image = w.inpaint_preprocessor(image, control.mask.load(w), fill_black=is_illu)

        if control.mode.is_lines:  # ControlNet expects white lines on black background
            image = w.invert_image(image)

        if models.arch is Arch.anima:
            if cn_model := models.find(control.mode, allow_universal=True):
                mask = control.mask.load(w) if control.mask is not None else None
                model = w.apply_controlnet_lllite(
                    model, cn_model, image, control.strength, control.range, mask
                )
                continue
            raise RuntimeError(f"ControlNet model not found for mode {control.mode}")

        if cn_model := models.find(control.mode):
            controlnet = w.load_controlnet(cn_model)
        elif cn_model := models.find(ControlMode.universal):
            controlnet = w.load_controlnet(cn_model)
            controlnet = w.set_controlnet_type(controlnet, control.mode)
        elif cn_model := patches.find(control.mode, allow_universal=True):
            patch = w.load_model_patch(cn_model)
            args = {"image": image}
            if control.mode is ControlMode.inpaint:
                assert control.mask is not None, "Inpaint control requires a mask"
                mask = control.mask.load(w)
                mask = w.threshold_mask(mask, 0.0)
                args["mask"] = mask
            model = w.apply_zimage_fun_controlnet(model, patch, vae, control.strength, **args)
            continue
        elif cn_model := models.lora.find(control.mode):
            if control_lora is not None:
                raise RuntimeError(
                    _("The following control layers cannot be used together:")
                    + f" {control_lora.text}, {control.mode.text}"
                )
            control_lora = control.mode
            model = w.load_lora_model(model, cn_model, control.strength)
            if models.arch.is_flux_like:  # flux depth/canny control lora (to be removed?)
                prompt, __ = w.instruct_pix_to_pix_conditioning(prompt, vae, image)
            continue
        else:
            raise RuntimeError(f"ControlNet model not found for mode {control.mode}")

        if control.mode is ControlMode.inpaint and models.arch is Arch.flux:
            assert control.mask is not None, "Inpaint control requires a mask"
            mask = control.mask.load(w)
            prompt = w.apply_controlnet_inpainting(
                prompt, controlnet, vae, image, mask, control.strength, control.range
            )
        else:
            prompt = w.apply_controlnet(
                prompt, controlnet, image, vae, control.strength, control.range
            )

    positive = apply_style_models(w, prompt.positive, control_layers, models)

    return model, ConditioningOutput(positive, prompt.negative)


def apply_style_models(
    w: ComfyWorkflow, cond: Output, control_layers: list[Control], models: ModelDict
):
    if models.arch is Arch.flux:
        references: Output | None = None

        for control in (c for c in control_layers if c.mode is ControlMode.reference):
            image = control.image.load(w)
            references = w.define_reference_image(
                references, image, control.strength, control.range
            )
        if references is not None:
            clip_vision_model = models.all.resource(ResourceKind.clip_vision, "redux", Arch.flux)
            clip_vision = w.load_clip_vision(clip_vision_model)
            redux = w.load_style_model(models.ip_adapter[ControlMode.reference])
            cond = w.apply_reference_images(cond, clip_vision, redux, references)

    return cond


def apply_ip_adapter(
    w: ComfyWorkflow,
    model: Output,
    control_layers: list[Control],
    models: ModelDict,
    mask: Output | None = None,
):
    if not (models.arch is Arch.sd15 or models.arch.is_sdxl_like):
        return model

    models = models.ip_adapter

    # Create a separate embedding for each face ID (though more than 1 is questionable)
    face_layers = [c for c in control_layers if c.mode is ControlMode.face]
    if len(face_layers) > 0:
        clip_vision = w.load_clip_vision(models.clip_vision)
        ip_adapter = w.load_ip_adapter(models[ControlMode.face])
        insight_face = w.load_insight_face()
        for control in face_layers:
            model = w.apply_ip_adapter_face(
                model,
                ip_adapter,
                clip_vision,
                insight_face,
                control.image.load(w),
                control.strength,
                range=control.range,
                mask=mask,
            )

    # Encode images with their weights into a batch and apply IP-adapter to the model once
    def encode_and_apply_ip_adapter(model: Output, control_layers: list[Control], weight_type: str):
        clip_vision = w.load_clip_vision(models.clip_vision)
        ip_adapter = w.load_ip_adapter(models[ControlMode.reference])
        embeds: list[Output] = []
        range = (0.99, 0.01)

        for control in control_layers:
            if len(embeds) >= 5:
                raise RuntimeError(_("Too many control layers of type") + f" '{mode.text}' (max 5)")
            img = control.image.load(w)
            embeds.append(w.encode_ip_adapter(img, control.strength, ip_adapter, clip_vision)[0])
            range = (min(range[0], control.range[0]), max(range[1], control.range[1]))

        combined = w.combine_ip_adapter_embeds(embeds) if len(embeds) > 1 else embeds[0]
        return w.apply_ip_adapter(
            model, ip_adapter, clip_vision, combined, 1.0, weight_type, range, mask
        )

    modes = [
        (ControlMode.reference, "linear"),
        (ControlMode.style, "style transfer"),
        (ControlMode.composition, "composition"),
    ]
    # Chain together different IP-adapter weight types.
    for mode, weight_type in modes:
        ref_layers = [c for c in control_layers if c.mode is mode]
        if len(ref_layers) > 0:
            model = encode_and_apply_ip_adapter(model, ref_layers, weight_type)

    return model


def apply_regional_ip_adapter(
    w: ComfyWorkflow,
    model: Output,
    regions: list[Region],
    shape: Extent | ImageReshape,
    models: ModelDict,
):
    for region in (r for r in regions if r.mask):
        model = apply_ip_adapter(w, model, region.control, models, region.mask.load(w, shape))
    return model


def apply_reference_conditioning(
    w: ComfyWorkflow,
    prompt: ConditioningOutput,
    input_image: Output | None,
    input_latent: Output | None,
    cond: Conditioning,
    vae: Output,
    arch: Arch,
    tiled_vae: bool,
):
    if not arch.supports_edit:
        return prompt

    extra_input = (c.image for c in cond.all_control if c.mode.is_ip_adapter)
    extra_images = [i.load(w) for i in extra_input]

    def add_ref(prompt: ConditioningOutput, latent: Output):
        return ConditioningOutput(
            w.reference_latent(prompt.positive, latent),
            w.reference_latent(prompt.negative, latent),
        )

    match arch:
        case Arch.flux2_4b | Arch.flux2_9b | Arch.qwen_e_p:
            if cond.edit_reference and input_latent:
                prompt = add_ref(prompt, input_latent)
            for extra_image in extra_images:
                latent = vae_encode(w, vae, extra_image, tiled_vae)
                prompt = add_ref(prompt, latent)
        case Arch.flux_k | Arch.qwen_e:
            if len(extra_images) > 0:
                if cond.edit_reference and input_image:
                    extra_images.insert(0, input_image)
                input = w.image_stitch(extra_images)
                latent = vae_encode(w, vae, input, tiled_vae)
                prompt = add_ref(prompt, latent)
            elif cond.edit_reference and input_latent:
                prompt = add_ref(prompt, input_latent)

    return prompt


def apply_krea2_edit_patch(
    w: ComfyWorkflow,
    model: Output,
    input_image: Output | None,
    input_latent: Output | None,
    cond: Conditioning,
    vae: Output,
    target_latent: Output | None,
    tiled_vae: bool,
):
    if not cond.all_control and not (cond.edit_reference and (input_image or input_latent)):
        return model

    extra_input = [c for c in cond.all_control if c.mode.is_ip_adapter]
    images: list[Output] = []
    if cond.edit_reference and input_image:
        images.append(input_image)
    images.extend(c.image.load(w) for c in extra_input)

    if not images:
        if cond.edit_reference and input_latent:
            return w.krea2_edit_model_patch(
                model, input_latent, target_latent=target_latent, ref_boost=cond.krea2_ref_boost
            )
        return model

    image_a = images[0]
    image_b = images[1] if len(images) > 1 else None
    latent_a = vae_encode(w, vae, image_a, tiled_vae)
    latent_b = vae_encode(w, vae, image_b, tiled_vae) if image_b is not None else None

    # The node's main boost controls the last reference; boost_a controls the first.
    strengths = ([1.0] if cond.edit_reference and input_image else []) + [
        c.strength for c in extra_input
    ]
    ref_boost = strengths[len(images[:2]) - 1] * cond.krea2_ref_boost
    ref_boost_a = strengths[0] if len(images) > 1 else 1.0

    return w.krea2_edit_model_patch(
        model,
        latent_a,
        source_latent_b=latent_b,
        vae=vae,
        source_image=image_a,
        source_image_b=image_b,
        target_latent=target_latent,
        fit_mode="fit",
        ref_boost=ref_boost,
        ref_boost_a=ref_boost_a,
    )


def scale(
    extent: Extent,
    target: Extent,
    mode: ScaleMode,
    w: ComfyWorkflow,
    image: Output,
    models: ModelDict,
):
    """Handles scaling images from `extent` to `target` resolution.
    Uses either lanczos or a fast upscaling model."""

    if mode is ScaleMode.none:
        return image
    elif mode is ScaleMode.resize:
        return w.scale_image(image, target)
    else:
        assert mode is ScaleMode.upscale_fast
        ratio = target.pixel_count / extent.pixel_count
        factor = max(2, min(4, math.ceil(math.sqrt(ratio))))
        upscale_model = w.load_upscale_model(models.upscale[UpscalerName.fast_x(factor)])
        image = w.upscale_image(upscale_model, image)
        return w.scale_image(image, target)


def scale_to_initial(
    extent: ScaledExtent, w: ComfyWorkflow, image: Output, models: ModelDict, is_mask=False
):
    if is_mask and extent.target != extent.initial:
        return w.scale_mask(image, extent.initial)
    elif not is_mask:
        return scale(extent.input, extent.initial, extent.initial_scaling, w, image, models)
    else:
        assert is_mask and extent.initial_scaling is ScaleMode.none
        return image


def scale_to_target(extent: ScaledExtent, w: ComfyWorkflow, image: Output, models: ModelDict):
    return scale(extent.desired, extent.target, extent.target_scaling, w, image, models)


def scale_refine_and_decode(
    extent: ScaledExtent,
    w: ComfyWorkflow,
    cond: Conditioning,
    sampling: SamplingInput,
    latent: Output,
    model: Output,
    clip: Clip,
    vae: Output,
    models: ModelDict,
    tiled_vae: bool,
):
    """Handles scaling images from `initial` to `desired` resolution.
    If it is a substantial upscale, runs a high-res SD refinement pass.
    Takes latent as input and returns a decoded image."""

    arch = models.arch
    mode = extent.refinement_scaling
    if mode in [ScaleMode.none, ScaleMode.resize, ScaleMode.upscale_fast]:
        decoded = vae_decode(w, vae, latent, tiled_vae)
        return scale(extent.initial, extent.desired, mode, w, decoded, models)

    model, regions = apply_attention_mask(w, model, cond, clip, extent.desired)
    model = apply_regional_ip_adapter(w, model, cond.regions, extent.desired, models)

    if mode is ScaleMode.upscale_small:
        upscaler = models.upscale[UpscalerName.fast_2x]
    else:
        assert mode is ScaleMode.upscale_quality
        upscaler = models.upscale[UpscalerName.default]

    upscale_model = w.load_upscale_model(upscaler)
    decoded = vae_decode(w, vae, latent, tiled_vae)
    upscale = w.upscale_image(upscale_model, decoded)
    upscale = w.scale_image(upscale, extent.desired)
    latent = vae_encode(w, vae, upscale, tiled_vae)
    params = _sampler_params(sampling, extent.desired, strength=0.4)

    prompt = encode_prompt(w, cond, clip, regions)
    model, prompt = apply_control(w, model, prompt, cond.all_control, extent.desired, vae, models)
    if arch is Arch.krea2:
        model = apply_krea2_edit_patch(w, model, upscale, latent, cond, vae, latent, tiled_vae)
    prompt = apply_reference_conditioning(w, prompt, upscale, latent, cond, vae, arch, tiled_vae)
    result = w.sampler_custom_advanced(model, prompt, latent, arch, **params)
    return vae_decode(w, vae, result, tiled_vae)


def ensure_minimum_extent(w: ComfyWorkflow, image: Output, extent: Extent, min_extent: int):
    # For example, upscale with model requires minimum size of 32x32
    if extent.shortest_side < min_extent:
        image = w.scale_image(image, extent * (min_extent / extent.shortest_side))
    return image


class MiscParams(NamedTuple):
    batch_count: int
    layer_count: int
    color_match: float
    nsfw_filter: float


def generate(
    w: ComfyWorkflow,
    checkpoint: CheckpointInput,
    extent: ScaledExtent,
    cond: Conditioning,
    sampling: SamplingInput,
    misc: MiscParams,
    models: ModelDict,
):
    model, clip, vae = load_checkpoint_with_lora(w, checkpoint, models.all)
    model = apply_ip_adapter(w, model, cond.control, models)
    model_orig = copy(model)
    model, regions = apply_attention_mask(w, model, cond, clip, extent.initial)
    model = apply_regional_ip_adapter(w, model, cond.regions, extent.initial, models)
    if models.arch is Arch.moss:
        if not extent.fast_preview:
            model = w.skip_layer_guidance(model)
        if layout := moss_layout.compile_layout(
            cond.positive.text, extent.initial, cond.style_prompt
        ):
            cond = cond.copy()
            cond.positive = TextPrompt(layout, "")
            cond.style_prompt = ""
    latent = w.empty_latent_image(extent.initial, models.arch, misc.batch_count)
    prompt = encode_prompt(w, cond, clip, regions)
    model, prompt = apply_control(w, model, prompt, cond.all_control, extent.initial, vae, models)
    if models.arch is Arch.krea2:
        model = apply_krea2_edit_patch(
            w, model, None, None, cond, vae, latent, checkpoint.tiled_vae
        )
    prompt = apply_reference_conditioning(
        w, prompt, None, None, cond, vae, models.arch, checkpoint.tiled_vae
    )
    sample_params = _sampler_params(sampling, extent.initial)
    out_latent = w.sampler_custom_advanced(model, prompt, latent, models.arch, **sample_params)
    out_image = scale_refine_and_decode(
        extent, w, cond, sampling, out_latent, model_orig, clip, vae, models, checkpoint.tiled_vae
    )
    out_image = w.nsfw_filter(out_image, sensitivity=misc.nsfw_filter)
    out_image = scale_to_target(extent, w, out_image, models)
    w.send_image(out_image)
    return w


def fill_masked(
    w: ComfyWorkflow, image: Output, mask: Output, fill: FillMode, models: ModelDict, extent: Extent
):
    if fill is FillMode.blur:
        return w.blur_masked(image, mask, 65, falloff=9)
    elif fill is FillMode.border:
        image = w.fill_masked(image, mask, "navier-stokes")
        return w.blur_masked(image, mask, 65)
    elif fill is FillMode.neutral:
        return w.fill_masked(image, mask, "neutral", falloff=9)
    elif fill is FillMode.inpaint:
        model = w.load_inpaint_model(models.inpaint["default"])
        return w.inpaint_image(model, image, mask)
    elif fill is FillMode.replace:
        return w.fill_masked(image, mask, "neutral")
    elif fill is FillMode.green:
        green_image = w.empty_image(extent, 65280)
        mask = w.threshold_mask(mask, 0.99)
        return w.composite_image_masked(green_image, image, mask)
    return image


def apply_grow(w: ComfyWorkflow, mask: Output, inpaint: InpaintParams):
    grow = inpaint.grow - inpaint.feather // 2
    if grow > 0:
        mask = w.expand_mask(mask, grow, 0)
    return mask


def apply_grow_feather(w: ComfyWorkflow, mask: Output, inpaint: InpaintParams):
    if inpaint.grow > 0 or inpaint.feather > 0:
        mask = w.expand_mask(mask, inpaint.grow, inpaint.feather, kernel="linear")
    return mask


def denoise_to_compositing_mask(w: ComfyWorkflow, mask: Output, inpaint: InpaintParams):
    mask = w.threshold_mask(mask, 0.0)
    if inpaint.blend > 0:
        mask = w.shrink_mask(mask, inpaint.blend // 2, inpaint.blend)
    return mask


def detect_inpaint(
    mode: InpaintMode,
    bounds: Bounds,
    arch: Arch,
    cond: ConditioningInput,
    strength: float,
):
    assert mode is not InpaintMode.automatic
    result = InpaintParams(mode, bounds)
    match mode, arch, cond.edit_reference:
        case InpaintMode.fill, _, False:
            result.fill = FillMode.blur
        case InpaintMode.expand, _, False:
            result.fill = FillMode.border
        case InpaintMode.add_object, _, False:
            result.fill = FillMode.neutral
        case InpaintMode.remove_object, _, False:
            result.fill = FillMode.inpaint
        case InpaintMode.replace_background, _, False:
            result.fill = FillMode.replace
        case InpaintMode.fill | InpaintMode.expand, Arch.flux2_4b, True:
            result.fill = FillMode.green
            result.use_inpaint_model = True
        case _, _, True:
            result.fill = FillMode.none

    is_ref_mode = mode in [InpaintMode.fill, InpaintMode.expand]
    result.use_reference = is_ref_mode and cond.positive == ""

    if arch is Arch.sd15:
        result.use_inpaint_model = strength > 0.5
        result.use_condition_mask = (
            mode is InpaintMode.add_object
            and cond.positive != ""
            and not any(c.mode.is_structural for c in cond.control)
        )
    elif arch.is_sdxl_like:
        result.use_inpaint_model = strength > 0.8
    elif arch in (Arch.flux, Arch.zimage, Arch.anima):
        result.use_inpaint_model = strength == 1.0
    elif arch.is_edit:
        result.mode = InpaintMode.custom
        result.fill = FillMode.none
    return result


def inpaint_control(image: Output | ImageOutput, mask: Output | ImageOutput, arch: Arch):
    match arch:
        case Arch.flux:
            strength, range = 0.9, (0.0, 0.5)
        case Arch.zimage:
            strength, range = 0.5, (0.0, 1.0)
        case _:
            strength, range = 1.0, (0.0, 1.0)

    if isinstance(image, Output):
        image = ImageOutput(image)
    if isinstance(mask, Output):
        mask = ImageOutput(mask, is_mask=True)
    return Control(ControlMode.inpaint, image, mask, strength, range)


def inpaint(
    w: ComfyWorkflow,
    images: ImageInput,
    checkpoint: CheckpointInput,
    cond: Conditioning,
    sampling: SamplingInput,
    params: InpaintParams,
    crop_upscale_extent: Extent,
    misc: MiscParams,
    models: ModelDict,
):
    target_bounds = params.target_bounds
    extent = ScaledExtent.from_input(images.extent)  # for initial generation with large context

    is_inpaint_model = params.use_inpaint_model and models.find_control(ControlMode.inpaint) is None
    if is_inpaint_model and models.arch is Arch.flux:
        checkpoint.dynamic_caching = False  # doesn't seem to work with Flux fill model
        sampling.cfg_scale = 30  # set Flux guidance to 30 (typical values don't work well)

    model, clip, vae = load_checkpoint_with_lora(w, checkpoint, models.all)
    model = w.differential_diffusion(model)
    model_orig = copy(model)

    upscale_extent = ScaledExtent(  # after crop to the masked region
        Extent(0, 0), Extent(0, 0), crop_upscale_extent, target_bounds.extent
    )
    initial_bounds = extent.convert(target_bounds, "target", "initial")

    in_image = w.load_image(ensure(images.initial_image))
    in_image = scale_to_initial(extent, w, in_image, models)
    in_mask = w.load_mask(ensure(images.hires_mask))
    inpaint_mask = apply_grow_feather(w, in_mask, params)
    cropped_mask = w.crop_mask(inpaint_mask, target_bounds)
    inpaint_mask = scale_to_initial(extent, w, inpaint_mask, models, is_mask=True)
    inpaint_mask = w.stabilize_mask(inpaint_mask)

    cond_base = cond.copy()
    model, regions = apply_attention_mask(w, model, cond_base, clip, extent.initial)

    if params.use_reference:
        reference = get_inpaint_reference(ensure(images.initial_image), initial_bounds) or in_image
        cond_base.control.append(
            Control(ControlMode.reference, ImageOutput(reference), None, 0.5, (0.2, 0.8))
        )
    control_mask = ImageOutput(inpaint_mask, is_mask=True)
    if params.use_inpaint_model and models.find_control(ControlMode.inpaint):
        cond_base.control.append(inpaint_control(in_image, control_mask, models.arch))
    if params.use_condition_mask and len(cond_base.regions) == 0:
        base_prompt = TextPrompt(merge_prompt("", cond_base.style_prompt), cond.language)
        cond_base.regions = [
            Region(ImageOutput(None), Bounds(0, 0, *extent.initial), base_prompt, []),
            Region(control_mask, initial_bounds, cond_base.positive, []),
        ]
    fill_mask = apply_grow(w, in_mask, params)
    fill_mask = scale_to_initial(extent, w, fill_mask, models, is_mask=True)
    in_image = fill_masked(w, in_image, fill_mask, params.fill, models, extent.initial)

    model = apply_ip_adapter(w, model, cond_base.control, models)
    model = apply_regional_ip_adapter(w, model, cond_base.regions, extent.initial, models)
    prompt = encode_prompt(w, cond_base, clip, regions)
    model, prompt = apply_control(
        w, model, prompt, cond_base.all_control, extent.initial, vae, models
    )

    if params.use_inpaint_model and models.arch is Arch.sdxl:
        prompt, latent_inpaint, latent = w.vae_encode_inpaint_conditioning(
            vae, in_image, inpaint_mask, prompt
        )
        inpaint_patch = w.load_fooocus_inpaint(**models.fooocus_inpaint)
        inpaint_model = w.apply_fooocus_inpaint(model, inpaint_patch, latent_inpaint)
    elif is_inpaint_model:
        prompt, latent_inpaint, latent = w.vae_encode_inpaint_conditioning(
            vae, in_image, inpaint_mask, prompt
        )
        inpaint_model = model
    else:
        latent = vae_encode(w, vae, in_image, checkpoint.tiled_vae)
        latent = w.set_latent_noise_mask(latent, inpaint_mask)
        inpaint_model = model

    if models.arch is Arch.krea2:
        inpaint_model = apply_krea2_edit_patch(
            w, inpaint_model, in_image, latent, cond_base, vae, latent, checkpoint.tiled_vae
        )
    prompt = apply_reference_conditioning(
        w, prompt, in_image, latent, cond_base, vae, models.arch, checkpoint.tiled_vae
    )

    latent = w.batch_latent(latent, misc.batch_count)
    sampler_params = _sampler_params(sampling, extent.initial)
    out_latent = w.sampler_custom_advanced(
        inpaint_model, prompt, latent, models.arch, **sampler_params
    )

    if extent.refinement_scaling in [ScaleMode.upscale_small, ScaleMode.upscale_quality]:
        model = model_orig
        if extent.refinement_scaling is ScaleMode.upscale_small:
            upscaler = models.upscale[UpscalerName.fast_2x]
        else:
            upscaler = models.upscale[UpscalerName.default]
        upscale_mask = cropped_mask
        if crop_upscale_extent != target_bounds.extent:
            upscale_mask = w.scale_mask(cropped_mask, crop_upscale_extent)
        sampler_params = _sampler_params(sampling, upscale_extent.desired, strength=0.4)
        upscale_model = w.load_upscale_model(upscaler)
        upscale = vae_decode(w, vae, out_latent, checkpoint.tiled_vae)
        upscale = w.crop_image(upscale, initial_bounds)
        upscale = ensure_minimum_extent(w, upscale, initial_bounds.extent, 32)
        upscale = w.upscale_image(upscale_model, upscale)
        upscale = w.scale_image(upscale, upscale_extent.desired)
        latent = vae_encode(w, vae, upscale, checkpoint.tiled_vae)
        latent = w.set_latent_noise_mask(latent, upscale_mask)

        cond_upscale = cond.copy()
        shape = ImageReshape(upscale_extent.desired, crop=(extent.target, target_bounds))

        model, regions = apply_attention_mask(w, model, cond_upscale, clip, shape)
        model = apply_regional_ip_adapter(w, model, cond_upscale.regions, shape, models)
        prompt_up = encode_prompt(w, cond_upscale, clip, regions)

        if params.use_inpaint_model and models.control.find(ControlMode.inpaint) is not None:
            hires_image = ImageOutput(images.hires_image)
            cond_upscale.control.append(inpaint_control(hires_image, upscale_mask, models.arch))
        model, prompt_up = apply_control(
            w, model, prompt_up, cond_upscale.all_control, shape, vae, models
        )
        out_latent = w.sampler_custom_advanced(
            model, prompt_up, latent, models.arch, **sampler_params
        )
        out_image = vae_decode(w, vae, out_latent, checkpoint.tiled_vae)
        input_cropped = w.crop_image(in_image, initial_bounds)
        out_image = w.color_match(out_image, input_cropped, upscale_mask, misc.color_match)
        out_image = scale_to_target(upscale_extent, w, out_image, models)
    else:
        desired_bounds = extent.convert(target_bounds, "target", "desired")
        desired_extent = desired_bounds.extent
        cropped_extent = ScaledExtent(
            desired_extent,
            desired_extent,
            desired_extent,
            target_bounds.extent,
            extent.fast_preview,
        )
        out_image = vae_decode(w, vae, out_latent, checkpoint.tiled_vae)
        out_image = w.color_match(out_image, in_image, inpaint_mask, misc.color_match)
        out_image = scale(
            extent.initial, extent.desired, extent.refinement_scaling, w, out_image, models
        )
        out_image = w.crop_image(out_image, desired_bounds)
        out_image = scale_to_target(cropped_extent, w, out_image, models)

    out_image = w.nsfw_filter(out_image, sensitivity=misc.nsfw_filter)
    compositing_mask = denoise_to_compositing_mask(w, cropped_mask, params)
    out_masked = w.apply_mask(out_image, compositing_mask)
    w.send_image(out_masked)
    return w


def refine(
    w: ComfyWorkflow,
    image: Image,
    extent: ScaledExtent,
    checkpoint: CheckpointInput,
    cond: Conditioning,
    sampling: SamplingInput,
    misc: MiscParams,
    models: ModelDict,
):
    model, clip, vae = load_checkpoint_with_lora(w, checkpoint, models.all)
    model = apply_ip_adapter(w, model, cond.control, models)
    model, regions = apply_attention_mask(w, model, cond, clip, extent.initial)
    model = apply_regional_ip_adapter(w, model, cond.regions, extent.initial, models)
    in_image = w.load_image(image)
    in_image = scale_to_initial(extent, w, in_image, models)
    latent = vae_encode(w, vae, in_image, checkpoint.tiled_vae)
    latent_batch = w.batch_latent(latent, misc.batch_count)
    latent_batch = setup_latent_layers(w, latent_batch, extent.desired, misc.layer_count)
    prompt = encode_prompt(w, cond, clip, regions, in_image)
    model, prompt = apply_control(w, model, prompt, cond.all_control, extent.desired, vae, models)
    if models.arch is Arch.krea2:
        model = apply_krea2_edit_patch(
            w, model, in_image, latent, cond, vae, latent_batch, checkpoint.tiled_vae
        )
    prompt = apply_reference_conditioning(
        w, prompt, in_image, latent, cond, vae, models.arch, checkpoint.tiled_vae
    )
    sampler_params = _sampler_params(sampling, extent.desired)
    sampler = w.sampler_custom_advanced(model, prompt, latent_batch, models.arch, **sampler_params)
    sampler = pack_latent_layers(w, sampler, misc)
    out_image = vae_decode(w, vae, sampler, checkpoint.tiled_vae)
    out_image = w.nsfw_filter(out_image, sensitivity=misc.nsfw_filter)
    out_image = scale_to_target(extent, w, out_image, models)
    w.send_image(out_image)
    return w


def refine_region(
    w: ComfyWorkflow,
    images: ImageInput,
    checkpoint: CheckpointInput,
    cond: Conditioning,
    sampling: SamplingInput,
    inpaint: InpaintParams,
    misc: MiscParams,
    models: ModelDict,
):
    extent = ScaledExtent.from_input(images.extent)

    model, clip, vae = load_checkpoint_with_lora(w, checkpoint, models.all)
    model = w.differential_diffusion(model)
    model = apply_ip_adapter(w, model, cond.control, models)
    model_orig = copy(model)
    model, regions = apply_attention_mask(w, model, cond, clip, extent.initial)
    model = apply_regional_ip_adapter(w, model, cond.regions, extent.initial, models)

    in_image = w.load_image(ensure(images.initial_image))
    in_image = scale_to_initial(extent, w, in_image, models)
    in_mask = w.load_mask(ensure(images.hires_mask))
    in_mask = apply_grow_feather(w, in_mask, inpaint)
    initial_mask = scale_to_initial(extent, w, in_mask, models, is_mask=True)

    prompt = encode_prompt(w, cond, clip, regions, in_image)

    if inpaint.use_inpaint_model and models.control.find(ControlMode.inpaint) is not None:
        cond.control.append(inpaint_control(in_image, initial_mask, models.arch))
    model, prompt = apply_control(w, model, prompt, cond.all_control, extent.initial, vae, models)
    if inpaint.use_inpaint_model and models.arch is Arch.sdxl:
        prompt, latent_inpaint, latent = w.vae_encode_inpaint_conditioning(
            vae, in_image, initial_mask, prompt
        )
        inpaint_patch = w.load_fooocus_inpaint(**models.fooocus_inpaint)
        inpaint_model = w.apply_fooocus_inpaint(model, inpaint_patch, latent_inpaint)
    else:
        latent = vae_encode(w, vae, in_image, checkpoint.tiled_vae)
        prompt = apply_reference_conditioning(
            w, prompt, in_image, latent, cond, vae, models.arch, checkpoint.tiled_vae
        )
        latent = w.set_latent_noise_mask(latent, initial_mask)
        inpaint_model = model

    if models.arch is Arch.krea2:
        inpaint_model = apply_krea2_edit_patch(
            w, inpaint_model, in_image, latent, cond, vae, latent, checkpoint.tiled_vae
        )

    latent = w.batch_latent(latent, misc.batch_count)
    sampler_params = _sampler_params(sampling, extent.initial)
    out_latent = w.sampler_custom_advanced(
        inpaint_model, prompt, latent, models.arch, **sampler_params
    )
    out_image = scale_refine_and_decode(
        extent, w, cond, sampling, out_latent, model_orig, clip, vae, models, checkpoint.tiled_vae
    )
    out_image = w.color_match(out_image, in_image, initial_mask, misc.color_match)
    out_image = w.nsfw_filter(out_image, sensitivity=misc.nsfw_filter)
    out_image = scale_to_target(extent, w, out_image, models)
    if extent.target != inpaint.target_bounds.extent:
        out_image = w.crop_image(out_image, inpaint.target_bounds)
        in_mask = w.crop_mask(in_mask, inpaint.target_bounds)
    compositing_mask = denoise_to_compositing_mask(w, in_mask, inpaint)
    out_masked = w.apply_mask(out_image, compositing_mask)
    w.send_image(out_masked)
    return w


def create_control_image(
    w: ComfyWorkflow,
    image: Image,
    mode: ControlMode,
    extent: ScaledExtent,
    bounds: Bounds | None = None,
    seed: int = -1,
):
    assert mode not in [ControlMode.reference, ControlMode.face, ControlMode.inpaint]

    current_extent = extent.input
    input = w.load_image(image)
    result = None

    if mode is ControlMode.hands:
        if bounds is None:
            current_extent = current_extent.multiple_of(64)
            resolution = current_extent.shortest_side
        else:
            input = w.crop_image(input, bounds)
            resolution = bounds.extent.multiple_of(64).shortest_side
        result, _ = w.add(
            "MeshGraphormer-DepthMapPreprocessor",
            2,
            image=input,
            resolution=resolution,
            mask_type="based_on_depth",
            rand_seed=seed if seed != -1 else generate_seed(),
        )
        if bounds is not None:
            result = w.scale_image(result, bounds.extent)
            empty = w.empty_image(current_extent)
            result = w.composite_image_masked(result, empty, None, bounds.x, bounds.y)
    else:
        current_extent = current_extent.multiple_of(64).at_least(512)
        args = {"image": input, "resolution": current_extent.shortest_side}
        if mode is ControlMode.scribble:
            result = w.add("PiDiNetPreprocessor", 1, **args, safe="enable")
            result = w.add("ScribblePreprocessor", 1, image=result, resolution=args["resolution"])
        elif mode is ControlMode.line_art:
            result = w.add("LineArtPreprocessor", 1, **args, coarse="disable")
        elif mode is ControlMode.soft_edge:
            args["merge_with_lineart"] = "lineart_standard"
            args["lineart_lower_bound"] = 0.0
            args["lineart_upper_bound"] = 1.0
            args["object_min_size"] = 36
            args["object_connectivity"] = 1
            result = w.add("AnyLineArtPreprocessor_aux", 1, **args)
        elif mode is ControlMode.canny_edge:
            result = w.add("CannyEdgePreprocessor", 1, **args, low_threshold=80, high_threshold=200)
        elif mode is ControlMode.depth:
            model = "depth_anything_v2_vitb.pth"
            result = w.add("DepthAnythingV2Preprocessor", 1, **args, ckpt_name=model)
        elif mode is ControlMode.normal:
            result = w.add("BAE-NormalMapPreprocessor", 1, **args)
        elif mode is ControlMode.pose:
            result = w.estimate_pose(**args)
        elif mode is ControlMode.segmentation:
            result = w.add("OneFormer-COCO-SemSegPreprocessor", 1, **args)

        assert result is not None

    if mode.is_lines:
        result = w.invert_image(result)
    if current_extent != extent.target:
        result = w.scale_image(result, extent.target)

    w.send_image(result)
    return w


def upscale_simple(w: ComfyWorkflow, image: Image, model: str, factor: float):
    upscale_model = w.load_upscale_model(model)
    img = w.load_image(image)
    img = w.upscale_image(upscale_model, img)
    if factor != 4.0:
        img = w.scale_image(img, image.extent * factor)
    w.send_image(img)
    return w


dlss5_node = "DLSS5EnhanceImages"  # optional node pack: Blueforcer/ComfyUI-DLSS5-Enhancer
dlss5_max_extent = Extent(7680, 4320)  # node pack refuses larger output (long x short edge)
# Tiles for images over that limit. TileLayout tiles are between one and two times the
# minimum size per side; with 256 px padding, 2672 is the largest minimum that keeps every
# side <= 4320 (so fewest tiles, each tile restarts the DLSS worker). The overlap gives
# DLSS context at tile edges. The seam blend is narrower: the merge node box-blurs its
# mask on the CPU at quadratic cost (8 tiles of 9 MP: 64 px 18 s, 128 px 77 s, 256 px
# ~300 s), and taking the low frequencies from one guide removes the tone steps anyway.
dlss5_tile_size = 2672
dlss5_tile_padding = 256
dlss5_tile_blending = 64
# Tones coarser than about 1/16 of a tile come from the guide, finer detail from the tile.
dlss5_low_pass = 16


def _dlss5_fits(extent: Extent):
    long, short = max(extent.width, extent.height), min(extent.width, extent.height)
    return long <= dlss5_max_extent.width and short <= dlss5_max_extent.height


def dlss5_tile_count(extent: Extent):
    """Number of tiles dlss5_enhance splits an image of this size into, 0 if none."""
    if _dlss5_fits(extent):
        return 0
    return TileLayout(extent, dlss5_tile_size, dlss5_tile_padding, 1).total_tiles


def dlss5_enhance(w: ComfyWorkflow, images: ImageInput, params: Dlss5Input):
    # Single still images: no motion vectors, DLAA at source resolution so the result
    # lands exactly on the bounds of the image it was made from.
    settings = w.add(
        "DLSS5Settings",
        1,
        upscaling_mode="1x (DLAA / native)",
        nr_preset="Default",
        nr_style=params.style,
        nr_intensity=params.intensity,
        local_tone_strength=params.tone,
        local_structure_strength=params.structure,
        skin_structure_strength=params.skin,
        automatic_mask=True,
        dlss_model_preset=params.model_preset,
        motion="none",
        scene_change_threshold=0.24,
        warmup_frames=0,
        runtime_dir="",
    )

    def enhance(image: Output, extent: Extent):
        result = w.add(dlss5_node, 1, images=image, settings=settings, verify_neural_rendering=True)
        if extent.width % 2 or extent.height % 2:  # DLSS rounds odd sizes up to even
            result = w.scale_image(result, extent)
        return result

    image = ensure(images.initial_image)
    original = w.load_image(image)
    if _dlss5_fits(image.extent):
        img = enhance(original, image.extent)
    else:
        img = _dlss5_tiled(w, original, image.extent, enhance)
    if images.hires_mask:  # selection: keep everything outside it as it was
        mask = w.load_mask(images.hires_mask)
        img = w.composite_image_masked(img, original, mask)
    w.send_image(img)
    return w


# AI selection. Prefers ComfyUI's core background removal when a model for it is
# installed, otherwise the node from comfyui-easy-use, which brings its own RMBG models.
segment_core_loader = "LoadBackgroundRemovalModel"
segment_core_node = "RemoveBackground"
segment_easy_node = "easy imageRemBg"  # optional node pack: yolain/ComfyUI-Easy-Use
segment_text_node = "BatchCLIPSeg"  # optional node pack: kijai/ComfyUI-KJNodes
# CLIPSeg works on a 352px grid and its processor misjudges large inputs, so the image
# is shrunk first and the mask scaled back up smoothly instead of in blocks.
segment_text_extent = Extent(512, 512)


def segment(w: ComfyWorkflow, images: ImageInput, params: SegmentInput):
    image = ensure(images.initial_image)
    loaded = w.load_image(image)
    if params.mode is SegmentMode.text:
        small = image.extent.scale_keep_aspect(segment_text_extent).at_least(64)
        scaled = w.scale_image(loaded, small, method="area")
        mask = w.add(
            segment_text_node,
            2,
            images=scaled,
            text=params.prompt,
            threshold=params.threshold,
            binary_mask=False,
            combine_mask=True,
            use_cuda=True,
        )[0]
        mask = w.scale_mask(mask, image.extent)
    elif params.model:
        model = w.add(segment_core_loader, 1, bg_removal_name=params.model)
        mask = w.add(segment_core_node, 1, bg_removal_model=model, image=loaded)
    else:
        mask = w.add(
            segment_easy_node,
            2,
            images=loaded,
            rem_mode=params.easy_model,
            image_output="Hide",
            save_prefix="krita_ai_segment",
        )[1]
    w.send_image(w.mask_to_image(mask))
    return w


def _dlss5_tiled(w: ComfyWorkflow, original: Output, extent: Extent, enhance):
    # DLSS5 tone maps every tile on its own, and not uniformly within a tile either, so
    # neighbouring tiles differ in brightness and colour along their seams. A whole-image
    # pass at the largest size DLSS5 accepts is the guide for the overall look; every
    # tile keeps only its fine detail and takes its low frequencies from the guide:
    #   result = lowpass(guide) + tile - lowpass(tile)
    # The guide is never scaled back to canvas size: core nodes cap sizes at 16384 px.
    limit = dlss5_max_extent
    if extent.height > extent.width:
        limit = Extent(limit.height, limit.width)
    guide_extent = extent.scale_keep_aspect(limit).multiple_of(2)
    guide_extent = Extent(
        min(guide_extent.width, limit.width), min(guide_extent.height, limit.height)
    )
    guide = enhance(w.scale_image(original, guide_extent), guide_extent)
    guide_scale = guide_extent.width / extent.width

    # Multiple 1: the tile nodes require the image to be divisible by it, and padding or
    # cropping a canvas over 16384 px isn't possible with core nodes. Odd tile sizes are
    # handled by enhance(). One DLSS5 node per tile rather than one batch: a batch is
    # treated as video frames, and temporal accumulation would bleed tiles into each other.
    layout = TileLayout(extent, dlss5_tile_size, dlss5_tile_padding, 1)
    blending = dlss5_tile_blending
    tiles = w.create_tile_layout(original, layout.min_size, layout.padding, blending, 1)
    results = []
    for i in range(layout.total_tiles):
        bounds = layout.bounds(i)
        tile = enhance(w.extract_image_tile(original, tiles, i), bounds.extent)
        guide_bounds = Bounds.clamp(Bounds.scale(bounds, guide_scale), guide_extent)
        guide_tile = w.crop_image(guide, guide_bounds)
        results.append(_replace_low_frequencies(w, tile, guide_tile, bounds.extent))

    # Merging blended tiles one after another onto the original leaks the original into
    # every seam: two masks crossing at 0.5 leave it a weight of m * (1 - m), up to 25%.
    # Invisible when tiles barely change the image (tiled upscale), but DLSS5 shifts the
    # tone enough to show as light bands along the seams. So first lay the tiles down
    # edge to edge without blending, then blend them over that: the leaked part is then
    # a neighbouring tile, not the original. Measured exact to 1/255 on ComfyUI.
    hard = w.create_tile_layout(original, layout.min_size, layout.padding, 0, 1)
    img = original
    for i, tile in enumerate(results):
        img = w.merge_image_tile(img, hard, i, tile)
    for i, tile in enumerate(results):
        img = w.merge_image_tile(img, tiles, i, tile)
    return img


def _replace_low_frequencies(w: ComfyWorkflow, image: Output, source: Output, extent: Extent):
    """clamp(lowpass(source) + image - lowpass(image)) with core nodes only. They all clamp
    to [0, 1], so the signed detail is split into its positive and negative part:
    max(a - b, 0) = 1 - clamp((1 - a) + b). Measured exact to 1/255 on ComfyUI."""
    low = Extent(max(1, extent.width // dlss5_low_pass), max(1, extent.height // dlss5_low_pass))

    def lowpass(x: Output):
        x = w.add("ImageScale", 1, image=x, width=low.width, height=low.height,
                  upscale_method="area", crop="disabled")  # fmt: skip
        return w.add("ImageScale", 1, image=x, width=extent.width, height=extent.height,
                     upscale_method="bilinear", crop="disabled")  # fmt: skip

    opaque = w.add_cached("SolidMask", 1, value=0.0, width=1, height=1)  # mask 1 = transparent

    def plus(a: Output, b: Output):
        return w.add("PorterDuffImageComposite", 2, source=a, source_alpha=opaque,
                     destination=b, destination_alpha=opaque, mode="ADD")[0]  # fmt: skip

    def invert(x: Output):
        return w.add("ImageInvert", 1, image=x)

    image_low, source_low = lowpass(image), lowpass(source)
    detail_pos = invert(plus(invert(image), image_low))  # max(image - low, 0)
    detail_neg = invert(plus(invert(image_low), image))  # max(low - image, 0)
    return invert(plus(invert(plus(source_low, detail_pos)), detail_neg))


def upscale_tiled(
    w: ComfyWorkflow,
    image: Image,
    extent: ExtentInput,
    checkpoint: CheckpointInput,
    cond: Conditioning,
    sampling: SamplingInput,
    upscale: UpscaleInput,
    misc: MiscParams,
    models: ModelDict,
):
    upscale_factor = extent.initial.width / extent.input.width
    multiple = resolution.diffusion_multiple
    if upscale.tile_overlap >= 0:
        layout = TileLayout(extent.initial, extent.desired.width, upscale.tile_overlap, multiple)
    else:
        layout = TileLayout.from_denoise_strength(
            extent.initial, extent.desired.width, sampling.denoise_strength, multiple
        )

    model, clip, vae = load_checkpoint_with_lora(w, checkpoint, models.all)
    model = apply_ip_adapter(w, model, cond.control, models)

    in_image = w.load_image(image)
    if upscale.model:
        upscale_model = w.load_upscale_model(upscale.model)
        upscaled = w.upscale_image(upscale_model, in_image)
    else:
        upscaled = in_image
    if extent.input != extent.initial:
        upscaled = w.scale_image(upscaled, extent.initial)
    tile_layout = w.create_tile_layout(
        upscaled, layout.min_size, layout.padding, layout.blending, multiple
    )

    def tiled_control(control: Control, index: int):
        img = control.image.load(w, extent.initial, default_image=in_image)
        img = w.extract_image_tile(img, tile_layout, index)
        return Control(control.mode, ImageOutput(img), None, control.strength, control.range)

    def tiled_region(region: Region, index: int, tile_bounds: Bounds):
        region_bounds = Bounds.scale(region.bounds, upscale_factor)
        coverage = Bounds.intersection(tile_bounds, region_bounds).area / tile_bounds.area
        if coverage > 0.1:
            if region.mask:
                mask = region.mask.load(w, extent.initial)
                mask = w.extract_mask_tile(mask, tile_layout, index)
                region.mask = ImageOutput(mask, is_mask=True)
            return region
        return None

    out_image = upscaled
    for i in range(layout.total_tiles):
        bounds = layout.bounds(i)
        tile_image = w.extract_image_tile(upscaled, tile_layout, i)
        tile_mask = w.generate_tile_mask(tile_layout, i)

        tile_cond = cond.copy()
        regions = [tiled_region(r, i, bounds) for r in tile_cond.regions]
        tile_cond.regions = [r for r in regions if r is not None]
        tile_model, regions = apply_attention_mask(w, model, tile_cond, clip)
        tile_model = apply_regional_ip_adapter(w, tile_model, tile_cond.regions, no_reshape, models)
        prompt = encode_prompt(w, tile_cond, clip, regions)

        control = [tiled_control(c, i) for c in tile_cond.all_control]
        tile_model, prompt = apply_control(w, tile_model, prompt, control, no_reshape, vae, models)

        latent = vae_encode(w, vae, tile_image, checkpoint.tiled_vae)
        latent = w.set_latent_noise_mask(latent, tile_mask)
        prompt = apply_reference_conditioning(
            w, prompt, tile_image, latent, tile_cond, vae, models.arch, checkpoint.tiled_vae
        )
        sampler_params = _sampler_params(sampling, bounds.extent)
        sampler = w.sampler_custom_advanced(
            tile_model, prompt, latent, models.arch, **sampler_params
        )
        tile_result = vae_decode(w, vae, sampler, checkpoint.tiled_vae)
        out_image = w.merge_image_tile(out_image, tile_layout, i, tile_result)

    out_image = w.nsfw_filter(out_image, sensitivity=misc.nsfw_filter)
    if extent.initial != extent.target:
        out_image = scale(extent.initial, extent.target, ScaleMode.resize, w, out_image, models)
    w.send_image(out_image)
    return w


def expand_custom(
    w: ComfyWorkflow,
    input: CustomWorkflowInput,
    images: ImageInput,
    bounds: Bounds,
    seed: int,
    models: ClientModels,
):
    custom = ComfyWorkflow.from_dict(input.workflow)
    nodes: dict[int, int] = {}  # map old node IDs to new node IDs
    outputs: dict[Output, Input] = {}

    def map_input(input: Input):
        if isinstance(input, Output):
            mapped = outputs.get(input)
            if mapped is not None:
                return mapped
            elif input.node in nodes:
                return Output(nodes[input.node], input.output)
            else:
                raise RuntimeError(
                    f"Cannot map input {input.output} for node {input.node}."
                    + " Make sure the ComfyUI graph does not contain a loop!"
                )
        return input

    def get_param(node: ComfyNode, expected_type: type | tuple[type, type] | None = None):
        name = node.input("name", "")
        value = input.params.get(name)
        if value is None:
            raise RuntimeError(f"Missing required parameter '{name}' for custom workflow")
        if expected_type and not isinstance(value, expected_type):
            raise RuntimeError(f"Parameter '{name}' must be of type {expected_type}")
        return value

    for node in custom:
        match node.type:
            case "ETN_KritaCanvas":
                image = ensure(images.initial_image)
                image_out, mask_out = w.load_image_and_mask(image)
                outputs[node.output(0)] = image_out
                outputs[node.output(1)] = image.width
                outputs[node.output(2)] = image.height
                outputs[node.output(3)] = seed
                outputs[node.output(4)] = mask_out
            case "ETN_KritaSelection":
                if images.hires_mask:
                    outputs[node.output(0)] = w.load_mask(images.hires_mask)
                else:  # fully opaque mask
                    image = ensure(images.initial_image)
                    outputs[node.output(0)] = w.solid_mask(image.extent, 1.0)
                outputs[node.output(1)] = images.hires_mask is not None
                outputs[node.output(2)] = bounds.x
                outputs[node.output(3)] = bounds.y
            case "ETN_Parameter":
                outputs[node.output(0)] = get_param(node)
            case "ETN_KritaImageLayer":
                img, mask = w.load_image_and_mask(get_param(node, (Image, ImageCollection)))
                outputs[node.output(0)] = img
                outputs[node.output(1)] = mask
            case "ETN_KritaMaskLayer":
                outputs[node.output(0)] = w.load_mask(get_param(node, (Image, ImageCollection)))
            case "ETN_KritaStyle":
                style: CustomStyleInput = get_param(node, CustomStyleInput)
                model, clip, vae = load_checkpoint_with_lora(w, style.models, models)
                outputs[node.output(0)] = model
                outputs[node.output(1)] = clip.model
                outputs[node.output(2)] = vae
                outputs[node.output(3)] = style.positive_prompt
                outputs[node.output(4)] = style.negative_prompt
                outputs[node.output(5)] = style.sampling.sampler
                outputs[node.output(6)] = style.sampling.scheduler
                outputs[node.output(7)] = style.sampling.total_steps
                outputs[node.output(8)] = style.sampling.cfg_scale
            case "ETN_KritaStyleAndPrompt":
                checkpoint_input = ensure(input.models)
                sampling = ensure(input.sampling)
                model, clip, vae = load_checkpoint_with_lora(w, checkpoint_input, models)
                outputs[node.output(0)] = model
                outputs[node.output(1)] = clip.model
                outputs[node.output(2)] = vae
                outputs[node.output(3)] = input.positive_evaluated
                outputs[node.output(4)] = input.negative_evaluated
                outputs[node.output(5)] = sampling.sampler
                outputs[node.output(6)] = sampling.scheduler
                outputs[node.output(7)] = sampling.total_steps
                outputs[node.output(8)] = sampling.cfg_scale
            case _:
                mapped_inputs = {k: map_input(v) for k, v in node.inputs.items()}
                mapped = ComfyNode(node.id, node.type, mapped_inputs)
                nodes[node.id] = w.copy(mapped).node

    w.guess_sample_count()
    return w


###################################################################################################


class PreparedPrompt(NamedTuple):
    conditioning: ConditioningInput
    loras: list[LoraInput]
    metadata: dict[str, Any]


_control_instructions = {
    ControlMode.style: "Apply the style from image {}.",
    ControlMode.composition: "Maintain the structure and composition from image {}.",
    ControlMode.face: "Keep the face from image {}.",
    ControlMode.scribble: "Follow the sketch in image {}.",
    ControlMode.line_art: "Fill in colors for the line drawing in image {}.",
    ControlMode.canny_edge: "Match the edge map in image {}.",
    ControlMode.depth: "Match the depth map in image {}.",
    ControlMode.pose: "Match the pose in image {}.",
}


def build_instructions(cond: ConditioningInput, arch: Arch, inpaint: InpaintMode | None):
    instructions = ""

    if not cond.edit_reference and arch.supports_edit:
        match inpaint, arch:
            case InpaintMode.fill | InpaintMode.expand, Arch.flux2_4b:
                instructions += "Fill the green spaces according to the image.\n"
            case InpaintMode.expand, Arch.flux2_9b:
                instructions += "Expand the image to fill the empty canvas.\n"
            case InpaintMode.add_object, _:
                instructions += "Add the object to the scene.\n"
            case InpaintMode.remove_object, _:
                instructions += "Remove the object.\n"
            case InpaintMode.replace_background, _:
                instructions += "Replace the background while keeping the main subject.\n"
        if instructions != "":
            cond.edit_reference = True

    offset = 1 + int(cond.edit_reference) + int(arch is Arch.krea2 and cond.pose_guide is not None)
    for i, control in enumerate(cond.control):
        if instruction := _control_instructions.get(control.mode):
            if arch is Arch.minimax_h3_image:
                instruction = instruction.replace("image {}", "<Picture {}>")
            instructions += instruction.format(offset + i) + "\n"
            control.mode = ControlMode.reference

    if instructions != "":
        return f"{instructions}\n{cond.positive}"
    return cond.positive


def _reference_names(cond: ConditioningInput, offset=0):
    # Same order in which encode_prompt and apply_reference_conditioning pass the images
    # to the model: canvas (when editing) first, then reference controls, then regions.
    controls = cond.control + [c for r in cond.regions for c in r.control]
    names = [c.name for c in controls if c.mode.is_ip_adapter]
    return reference_name_mapping(names, start_index=1 + int(cond.edit_reference) + offset)


def _add_pose_guide(cond: ConditioningInput, arch: Arch):
    if cond.pose_guide is None or arch is not Arch.krea2:
        return
    controls = cond.control + [c for region in cond.regions for c in region.control]
    index = 1 + int(cond.edit_reference) + sum(c.mode.is_ip_adapter for c in controls)
    if index > 2:
        raise ValueError(
            _(
                "Krea 2 Pose Studio uses one of two image inputs. Remove an extra reference or turn off Pose Studio."
            )
        )
    if index == 1:
        raise ValueError(
            _(
                "Krea 2 Pose Studio requires a character reference. Add one reference layer or use Edit image."
            )
        )


def prepare_prompts(
    cond: ConditioningInput,
    style: Style,
    seed: int,
    arch: Arch,
    inpaint: InpaintMode | None = None,
    ref_layers: dict[str, int] | None = None,
    files: FileLibrary | None = None,
    is_live=False,
    batch_index: int = 0,
):
    cond = copy(cond)
    files = files or FileLibrary.instance()

    cond.regions = [copy(r) for r in cond.regions]
    meta: dict[str, Any] = {
        "prompt": cond.positive,
        "negative_prompt": cond.negative,
    }
    models = style.get_models([])
    ref_layers = ref_layers or {}
    krea_pose = arch is Arch.krea2 and cond.pose_guide is not None
    if krea_pose:
        ref_layers = {name: index + 1 for name, index in ref_layers.items()}
    layer_replace = {
        Arch.flux2_4b: "image {}",
        Arch.flux2_9b: "image {}",
        Arch.qwen_e_p: "Picture {}",
        Arch.krea2: "image {}",
        Arch.minimax_h3_image: "<Picture {}>",
    }.get(arch, "")

    cond.style = style.style_prompt
    cond.positive = strip_prompt_comments(cond.positive)
    cond.positive = eval_wildcards(cond.positive, seed, batch_index)
    if cond.positive != meta["prompt"]:
        meta["prompt_eval"] = cond.positive
    cond.positive, extra_loras = extract_loras(cond.positive, files.loras)
    if krea_pose:
        extra_loras = [lora for lora in extra_loras if not _is_krea_edit_lora(lora.name)]
    cond.positive = replace_layers(cond.positive, ref_layers, layer_replace)
    cond.positive += _collect_lora_triggers(models.loras, files)
    if arch.is_flux2 or arch is Arch.krea2:
        cond.positive = build_instructions(cond, arch, inpaint)
    elif arch is Arch.minimax_h3_image:
        cond.positive = build_instructions(cond, arch, None)
    ref_names = _reference_names(cond, int(krea_pose))
    cond.positive = replace_reference_names(cond.positive, ref_names, layer_replace)
    _add_pose_guide(cond, arch)
    if cond.positive == "" and inpaint is InpaintMode.remove_object:
        cond.positive = "background scenery"
    meta["prompt_final"] = cond.positive
    if cond.positive != "":
        meta["prompt_final"] = merge_prompt(cond.positive, cond.style, cond.language)

    cfg = style.live_cfg_scale if is_live else style.cfg_scale
    if cfg == 1.0:
        cond.negative = ""  # CFG 1 does not use negative prompt
    else:
        cond.negative = strip_prompt_comments(cond.negative)
        cond.negative = eval_wildcards(cond.negative, seed, batch_index)
        if cond.negative != meta["negative_prompt"]:
            meta["negative_prompt_eval"] = cond.negative
        cond.negative = merge_prompt(cond.negative, style.negative_prompt, cond.language)
    meta["negative_prompt_final"] = cond.negative

    meta["regions"] = []
    for idx, region in enumerate(cond.regions):
        assert region.mask or idx == 0, "Only the first/bottom region can be without a mask"
        region_meta: dict[str, Any] = {"prompt": region.positive}

        region.positive = strip_prompt_comments(region.positive)
        region.positive = eval_wildcards(region.positive, seed, batch_index)
        if region.positive != region_meta["prompt"]:
            region_meta["prompt_eval"] = region.positive
        region.positive, region.loras = extract_loras(region.positive, files.loras)
        region.loras = [l for l in region.loras if l not in extra_loras]
        region.positive = replace_layers(region.positive, ref_layers, layer_replace)
        region.positive = replace_reference_names(region.positive, ref_names, layer_replace)
        meta["regions"].append(region_meta)

    if len(cond.regions) == 1:
        meta["prompt"] = meta["regions"][0]["prompt"]

    return PreparedPrompt(cond, extra_loras, meta)


krea_live_lora = "krea2_turbo_2step_rank_64_lora_comfyui.safetensors"
moss_live_lora = "moss_image_sft_3step_v1.0.safetensors"
moss_pose_lora = "moss_image_sft_pose_control_lora.safetensors"
h3_live_lora = "minimax_h3_pdmd_2nfe_comfyui.safetensors"


def supports_moss_pose(style: Style, models: ClientModels):
    checkpoint = style.preferred_checkpoint(models.checkpoints)
    return (
        checkpoint in models.checkpoints
        and "sft" in Path(checkpoint.replace("\\", "/")).name.lower()
        and all(
            node in models.node_inputs for node in ("DWPreprocessor", "TextEncodeMOSSImageEdit")
        )
        and any(_is_moss_pose_lora(name) for name in models.loras)
    )


def _is_moss_pose_lora(name: str):
    return name.replace("\\", "/").rsplit("/", 1)[-1].lower() == moss_pose_lora


def supports_live_preview(style: Style, models: ClientModels, editing=False):
    checkpoint = style.preferred_checkpoint(models.checkpoints)
    filename = Path(checkpoint.replace("\\", "/")).name.lower()
    if checkpoint not in models.checkpoints:
        return False
    arch = resolve_arch(style, models)
    if arch is Arch.minimax_h3_image:
        return all(
            node in models.node_inputs
            for node in ("MiniMaxH3ImageConditioning", "MiniMaxH3SigmaShift")
        ) and (_h3_steps(checkpoint) == 2 or find_live_lora(models, arch) is not None)
    if arch is Arch.moss and editing:
        return "TextEncodeMOSSImageEdit" in models.node_inputs and any(
            moss_layout.is_edit_lora(name) for name in models.loras
        )
    if arch is Arch.moss:
        return "sft" in filename and find_live_lora(models, arch) is not None
    return arch is Arch.krea2 and "turbo" in filename and find_live_lora(models) is not None


def find_live_lora(models: ClientModels, arch: Arch = Arch.krea2):
    filename = {
        Arch.moss: moss_live_lora,
        Arch.minimax_h3_image: h3_live_lora,
    }.get(arch, krea_live_lora)
    return next(
        (
            name
            for name in models.loras
            if name.replace("\\", "/").split("/")[-1].lower() == filename
        ),
        None,
    )


def _preview_extent(extent: Extent, longest_side: int):
    if extent.longest_side > longest_side:
        extent = extent.scale_keep_aspect(Extent(longest_side, longest_side))
    return extent.at_least(32).multiple_of(32)


def prepare(
    kind: WorkflowKind,
    canvas: Image | Extent,
    cond: ConditioningInput,
    style: Style,
    seed: int,
    models: ClientModels,
    files: FileLibrary,
    perf: PerformanceSettings,
    mask: Mask | None = None,
    strength: float = 1.0,
    loras: list[LoraInput] | None = None,
    inpaint: InpaintParams | None = None,
    upscale_factor: float = 1.0,
    upscale: UpscaleInput | None = None,
    is_live: bool = False,
    layer_count: int = 1,
    fast_preview: bool = False,
) -> WorkflowInput:
    """
    Takes UI model state, prepares images, normalizes inputs, and returns a WorkflowInput object
    which can be compared and serialized.
    """
    i = WorkflowInput(kind)
    i.conditioning = cond
    if fast_preview:
        i.sampling = SamplingInput("euler", "simple", 1.0, 2, seed=seed)
    else:
        i.sampling = sampling_from_style(style, strength, is_live)
        i.sampling.seed = seed
    i.models = style.get_models(models.checkpoints)
    i.models.loras = unique(i.models.loras + (loras or []), key=lambda l: l.name)
    i.models.dynamic_caching = perf.dynamic_caching
    i.models.tiled_vae = perf.tiled_vae
    arch = i.models.version = resolve_arch(style, models)

    is_moss_pose = arch is Arch.moss and cond.pose_guide is not None
    if is_moss_pose:
        if not supports_moss_pose(style, models):
            raise ValueError(_("Install MOSS Image SFT and its Pose Studio adapter."))
        if kind is not WorkflowKind.generate or mask is not None or cond.edit_reference:
            raise ValueError(_("MOSS Pose Studio requires full-frame generation."))
        if cond.control or cond.regions or moss_layout.has_boxes(cond.positive):
            raise ValueError(
                _("MOSS Pose Studio requires clearing extra controls and Prompt Boxes.")
            )
        adapter = next(name for name in models.loras if _is_moss_pose_lora(name))
        i.models.loras = [
            lora
            for lora in i.models.loras
            if not (
                _is_moss_pose_lora(lora.name)
                or moss_layout.is_edit_lora(lora.name)
                or lora.name.replace("\\", "/").rsplit("/", 1)[-1].lower() == moss_live_lora
            )
        ] + [LoraInput(adapter, 1.0)]
        i.sampling = SamplingInput("euler", "simple", 4.0, 30, seed=seed)

    is_moss_edit = (
        arch is Arch.moss
        and not is_moss_pose
        and cond.edit_reference
        and kind in (WorkflowKind.refine, WorkflowKind.refine_region)
    )
    if is_moss_edit:
        if "TextEncodeMOSSImageEdit" not in models.node_inputs:
            raise ValueError(_("Update ComfyUI to use native MOSS image editing."))
        adapter = next((name for name in models.loras if moss_layout.is_edit_lora(name)), None)
        if adapter is None:
            raise ValueError(_("Install the MOSS Image Edit LoRA to edit an image."))
        if not any(moss_layout.is_edit_lora(lora.name) for lora in i.models.loras):
            i.models.loras.append(LoraInput(adapter, 1.0))
        steps = 10 if fast_preview else 30
        i.sampling = SamplingInput("euler", "normal", 4.0, steps, seed=seed)
        if moss_layout.has_boxes(cond.positive):
            i.sampling.start_step = min(steps - 1, max(0, round(steps * (1 - strength))))

    if arch is Arch.krea2 and cond.pose_guide is not None:
        i.models.dynamic_caching = i.models.tiled_vae = False
        identity = next((name for name in models.loras if _is_krea_pose_lora(name)), None)
        if identity is None:
            raise ValueError(_("Install Krea 2 Identity Edit V2 to use Pose Studio."))
        i.models.loras = [lora for lora in i.models.loras if not _is_krea_edit_lora(lora.name)] + [
            LoraInput(identity, 1.0)
        ]
        if not fast_preview:
            i.sampling = SamplingInput("euler_ancestral", "beta", 1.0, 8, seed=seed)

    if fast_preview:
        if not supports_live_preview(style, models, editing=is_moss_edit):
            raise ValueError(_("The selected model or adapter does not support Live Generation."))
        if not is_moss_edit and not (
            arch is Arch.minimax_h3_image and _h3_steps(i.models.checkpoint) == 2
        ):
            adapter = ensure(find_live_lora(models, arch))
            i.models.loras = [lora for lora in i.models.loras if lora.name != adapter]
            i.models.loras.append(LoraInput(adapter, 1.0))
            if arch is Arch.moss:
                i.sampling = SamplingInput("euler", "simple", 1.0, 3, seed=seed)

    _check_server_has_models(i.models, i.conditioning.regions, models, files, style.name)
    _check_inpaint_model(inpaint, arch, models)

    model_set = models.for_arch(arch)
    has_ip_adapter = model_set.ip_adapter.find(ControlMode.reference) is not None
    if (
        not is_moss_edit
        and not is_moss_pose
        and arch is not Arch.minimax_h3_image
        and not (arch is Arch.krea2 and cond.pose_guide is not None)
    ):
        if not fast_preview:
            i.models.loras += _get_sampling_lora(style, is_live, model_set, models)
        all_control = cond.control + [c for r in cond.regions for c in r.control]
        face_weight = median_or_zero(c.strength for c in all_control if c.mode is ControlMode.face)
        if face_weight > 0:
            i.models.loras.append(LoraInput(model_set.lora["face"], 0.65 * face_weight))

    if fast_preview:
        target = canvas if isinstance(canvas, Extent) else canvas.extent
        preview_limit = {
            Arch.krea2: perf.krea2_live_resolution,
            Arch.minimax_h3_image: perf.h3_live_resolution,
        }.get(arch, 512)
        render = _preview_extent(target, preview_limit)
        source = Image.scale(canvas, render) if isinstance(canvas, Image) else None
        i.images = ImageInput(
            ExtentInput(render, render, render, target, fast_preview=True),
            initial_image=source,
            hires_image=canvas
            if is_moss_edit and moss_layout.has_boxes(cond.positive) and isinstance(canvas, Image)
            else None,
            hires_mask=mask.to_image(target) if mask else None,
        )
        if inpaint is not None:
            i.inpaint = InpaintParams.clamped(inpaint)
            i.inpaint.use_inpaint_model = i.inpaint.use_reference = False
            i.crop_upscale_extent = render
        if cond.pose_guide is not None:
            render = _preview_extent(cond.pose_guide.extent, preview_limit)
            cond.pose_guide = Image.scale(cond.pose_guide, render)
            i.images.extent = ExtentInput(render, render, render, target, fast_preview=True)
            cond.pose_upscale = False
        downscale_all_control_images(cond, target, render)
        for control in cond.control + [c for r in cond.regions for c in r.control]:
            if (
                control.mode.is_ip_adapter
                and control.image
                and control.image.extent.longest_side > preview_limit
            ):
                control.image = Image.scale(
                    control.image, _preview_extent(control.image.extent, preview_limit)
                )
        i.batch_count = 1
    elif arch is Arch.krea2 and cond.pose_guide is not None:
        target = canvas if isinstance(canvas, Extent) else canvas.extent
        render = cond.pose_guide.extent
        i.images = ImageInput(
            ExtentInput(target, render, render, target),
            initial_image=canvas if isinstance(canvas, Image) else None,
        )
        i.batch_count = 1
    elif arch is Arch.minimax_h3_image and kind in _h3_image_kinds:
        i.sampling = SamplingInput(
            "euler", "simple", 1.0, _h3_steps(i.models.checkpoint), seed=seed
        )
        target = canvas if isinstance(canvas, Extent) else canvas.extent
        render = resolution.apply_resolution_settings(target, perf)
        if style.preferred_resolution:
            pixels = style.preferred_resolution**2
            if perf.max_pixel_count > 0:
                pixels = min(pixels, int(perf.max_pixel_count * 10**6))
            render = render.scale_to_pixel_count(pixels)
        render = render.multiple_of(32)
        i.images = ImageInput(
            ExtentInput(target, render, render, target),
            initial_image=canvas if isinstance(canvas, Image) else None,
            hires_mask=mask.to_image(target) if mask else None,
        )
        i.inpaint = InpaintParams.clamped(inpaint) if inpaint else None
        i.batch_count = 1

    elif kind is WorkflowKind.generate:
        assert isinstance(canvas, Extent)
        i.images, i.batch_count = resolution.prepare_extent(
            canvas, arch, ensure(style), perf, downscale=not is_live
        )
        downscale_all_control_images(i.conditioning, canvas, i.images.extent.desired)

    elif kind is WorkflowKind.inpaint:
        assert isinstance(canvas, Image) and mask and inpaint and style
        i.images, _batch_count = resolution.prepare_image(
            canvas, arch, style, perf, inpaint=inpaint.use_inpaint_model
        )
        i.images.hires_mask = mask.to_image(canvas.extent)
        upscale_extent, _upscale_batch_count = resolution.prepare_extent(
            mask.bounds.extent, arch, style, perf, downscale=False
        )
        i.inpaint = InpaintParams.clamped(inpaint)
        i.inpaint.use_reference = inpaint.use_reference and has_ip_adapter
        i.crop_upscale_extent = upscale_extent.extent.desired
        largest_extent = Extent.largest(i.images.extent.initial, upscale_extent.extent.desired)
        i.batch_count = resolution.compute_batch_size(largest_extent, 512, perf.batch_size)
        scaling = ScaledExtent.from_input(i.images.extent).refinement_scaling
        if scaling in [ScaleMode.upscale_small, ScaleMode.upscale_quality]:
            i.images.hires_image = Image.crop(canvas, i.inpaint.target_bounds)

    elif kind is WorkflowKind.refine:
        assert isinstance(canvas, Image) and style
        i.images, i.batch_count = resolution.prepare_image(
            canvas, arch, style, perf, downscale=False
        )
        if is_moss_edit and moss_layout.has_boxes(i.conditioning.positive):
            if ensure(i.images.initial_image).extent != canvas.extent:
                i.images.hires_image = canvas
        downscale_all_control_images(i.conditioning, canvas.extent, i.images.extent.desired)

    elif kind is WorkflowKind.refine_region:
        assert isinstance(canvas, Image) and mask and inpaint and style
        allow_2pass = strength >= 0.7
        i.images, i.batch_count = resolution.prepare_image(
            canvas, arch, style, perf, downscale=allow_2pass
        )
        i.images.hires_mask = mask.to_image(canvas.extent)
        i.inpaint = InpaintParams.clamped(inpaint)
        downscale_all_control_images(i.conditioning, canvas.extent, i.images.extent.desired)

    elif kind is WorkflowKind.upscale_tiled:
        assert isinstance(canvas, Image) and style
        target_extent = canvas.extent * upscale_factor
        if style.preferred_resolution > 0:
            tile_size = style.preferred_resolution
        elif arch is Arch.sd15:
            tile_size = 800
        else:
            tile_size = 1024
        tile_size = max(tile_size, target_extent.longest_side // 12)  # max 12x12 tiles total
        tile_size = multiple_of(tile_size - 128, resolution.diffusion_multiple)
        tile_size = Extent(tile_size, tile_size)
        initial_extent = target_extent.multiple_of(resolution.diffusion_multiple)
        extent = ExtentInput(canvas.extent, initial_extent, tile_size, target_extent)
        i.images = ImageInput(extent, canvas)
        assert upscale is not None
        i.upscale = upscale
        i.upscale.model = i.upscale.model if upscale_factor > 1 else ""
        i.batch_count = 1

    else:
        raise ValueError(f"Workflow {kind.name} not supported by this constructor")

    if arch is Arch.sdxl and i.inpaint and i.inpaint.use_inpaint_model:
        i.models.dynamic_caching = False  # inpaint model incompatible with dynamic caching

    if is_live or is_moss_pose or (arch is Arch.krea2 and cond.pose_guide is not None):
        i.batch_count = 1
    i.images.layer_count = layer_count if arch is Arch.qwen_l else 1
    i.color_match = 1.0 if settings.color_match else 0.0
    i.nsfw_filter = settings.nsfw_filter
    return i


def prepare_upscale_simple(image: Image, model: str, factor: float):
    target_extent = image.extent * factor
    extent = ExtentInput(image.extent, image.extent, target_extent, target_extent)
    i = WorkflowInput(WorkflowKind.upscale_simple, ImageInput(extent, image))
    i.upscale = UpscaleInput(model)
    return i


def prepare_dlss5_enhance(image: Image, style: str, mask: Image | None = None):
    i = WorkflowInput(WorkflowKind.dlss5_enhance, ImageInput.from_extent(image.extent))
    ensure(i.images).initial_image = image
    ensure(i.images).hires_mask = mask
    i.dlss5 = Dlss5Input(style)
    return i


def prepare_segment(image: Image, params: SegmentInput):
    i = WorkflowInput(WorkflowKind.segment, ImageInput.from_extent(image.extent))
    ensure(i.images).initial_image = image
    i.segment = params
    return i


def prepare_create_control_image(
    image: Image,
    mode: ControlMode,
    performance_settings: PerformanceSettings,
    bounds: Bounds | None = None,
    seed: int = -1,
) -> WorkflowInput:
    i = WorkflowInput(WorkflowKind.control_image)
    i.control_mode = mode
    i.images = resolution.prepare_control(image, performance_settings)
    if bounds:
        seed = generate_seed() if seed == -1 else seed
        i.inpaint = InpaintParams(InpaintMode.fill, bounds)
        i.sampling = SamplingInput("", "", 1, 1, seed=seed)  # ignored apart from seed
    return i


_h3_image_kinds = (
    WorkflowKind.generate,
    WorkflowKind.refine,
    WorkflowKind.inpaint,
    WorkflowKind.refine_region,
)


def _h3_steps(checkpoint: str):
    filename = checkpoint.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return 2 if filename == "minimax_h3_image_pdmd_2step_bf16.safetensors" else 6


def _h3_pov_prompt(view: CameraView, description: str, avoid: str):
    azimuth = (view.azimuth + 180) % 360 - 180
    direction = (
        "front view",
        "front-right quarter view",
        "right side view",
        "back-right quarter view",
        "back view",
        "back-left quarter view",
        "left side view",
        "front-left quarter view",
    )[int((azimuth % 360 + 22.5) // 45) % 8]

    elevation = round(view.elevation)
    if elevation < -15:
        angle = "low-angle shot"
    elif elevation < 15:
        angle = "eye-level shot"
    elif elevation < 45:
        angle = "elevated shot"
    else:
        angle = "high-angle shot"

    if azimuth == 0:
        bearing = "0 degrees at the reference viewpoint"
    elif azimuth == -180:
        bearing = "180 degrees from the reference viewpoint"
    else:
        side = "right" if azimuth > 0 else "left"
        bearing = f"{abs(azimuth)} degrees to the {side} of the reference viewpoint"

    tilt = "Keep the camera level."
    if elevation:
        tilt_direction = "downward" if elevation > 0 else "upward"
        tilt = f"Camera tilt: {abs(elevation)} degrees {tilt_direction}."

    instruction = f"Camera azimuth: {bearing}. {tilt}"
    if 75 <= abs(azimuth) <= 105:
        instruction += (
            " Use a near-profile camera view, showing mainly the side of the subject "
            "and only a narrow view of the front."
        )
    parts = [
        f"<sks> {direction} {angle} medium shot",
        instruction,
        (
            "Show the existing background from the new camera position, with perspective and "
            "visibility consistent with that viewpoint."
        ),
    ]
    if description:
        parts.append(f"Subject and scene description: {description}")
    if avoid:
        parts.append(f"Avoid these changes or details: {avoid}")
    return "\n".join(parts)


def minimax_h3_image(w: ComfyWorkflow, i: WorkflowInput, models: ClientModels):
    if models.node_inputs and "MiniMaxH3ImageConditioning" not in models.node_inputs:
        raise ValueError(_("Update ComfyUI to a version with MiniMaxH3ImageConditioning."))

    checkpoint, images = ensure(i.models), ensure(i.images)
    cond, sampling = ensure(i.conditioning), ensure(i.sampling)
    pose_guide = cond.pose_guide
    model, clip, vae = load_checkpoint_with_lora(
        w, checkpoint, models, h3_pose=pose_guide is not None
    )
    steps = 2 if images.extent.fast_preview else _h3_steps(checkpoint.checkpoint)
    if steps == 2:
        if models.node_inputs and "MiniMaxH3SigmaShift" not in models.node_inputs:
            raise ValueError(_("MiniMax H3 Image pDMD requires MiniMaxH3SigmaShift in ComfyUI."))
        model = w.add("MiniMaxH3SigmaShift", 1, model=model, shift_video=12.0, shift_audio=3.0)
    source = w.load_image(images.initial_image) if images.initial_image is not None else None
    references = [source] if source is not None else []
    controls = cond.control + [c for region in cond.regions for c in region.control]
    for control in controls:
        if control.mode.is_ip_adapter and control.image is not None:
            references.append(w.load_image(control.image))

    prompt = merge_prompt(cond.positive, cond.style, cond.language)
    if pose_guide is not None:
        pose = w.add("ImageBlur", 1, image=w.load_image(pose_guide), blur_radius=5, sigma=5.0)
        subject = (
            "the single character in <Picture 1>" if references else "the character described below"
        )
        pose_index = len(references) + 1
        instruction = (
            f"Generate a new shot of {subject} with the body pose, camera angle, and framing "
            f"depicted in <Picture {pose_index}>."
        )
        if references:
            instruction += (
                " Preserve the exact facial identity, appearance, outfit, colors, and body "
                "proportions of the character in <Picture 1>."
            )
        instruction += (
            f" Use <Picture {pose_index}> only for pose and camera. "
            "Do not render the mannequin or copy its appearance or background."
        )
        prompt = f"{instruction}\n\n{prompt}"
        references.append(pose)
    mask = w.load_mask(images.hires_mask) if images.hires_mask is not None else None
    if mask is not None:
        assert source is not None
        mask_reference = w.mask_to_image(mask)
        if images.extent.fast_preview and images.extent.target != images.extent.initial:
            mask_reference = w.scale_image(mask_reference, images.extent.initial, "nearest-exact")
        references.append(mask_reference)
        prompt = (
            f"Edit <Picture 1> only where the corresponding pixels in "
            f"<Picture {len(references)}> are white. Keep the rest of <Picture 1> unchanged. "
            f"Do not render the mask. {prompt}"
        )
    elif i.kind is WorkflowKind.pov:
        prompt = _h3_pov_prompt(
            ensure(i.camera_view), prompt, merge_prompt(cond.negative, "", cond.language)
        )
    elif source is not None and pose_guide is None:
        prompt = f"Edit <Picture 1>. {prompt}"

    if len(references) > 100:
        raise ValueError(
            _("MiniMax H3 Image accepts up to 100 input pictures, including the selection guide.")
        )
    extent = images.extent.initial
    positive, latent = w.add(
        "MiniMaxH3ImageConditioning",
        2,
        clip=clip.model,
        vae=vae,
        prompt=w.translate(prompt)
        if cond.language and (cond.positive or (i.kind is WorkflowKind.pov and cond.negative))
        else prompt,
        width=extent.width,
        height=extent.height,
        **{f"images.image_{n}": image for n, image in enumerate(references)},
    )
    latent = w.ksampler(
        model,
        ConditioningOutput(positive, w.conditioning_zero_out(positive) if pose_guide else positive),
        latent,
        sampler="euler",
        scheduler="simple",
        steps=steps,
        cfg=1.0,
        seed=sampling.seed,
    )
    result = w.vae_decode(vae, latent)
    result = w.nsfw_filter(result, sensitivity=i.nsfw_filter)
    if extent != images.extent.target:
        result = w.scale_image(result, images.extent.target)
    if mask is not None:
        bounds = ensure(i.inpaint).target_bounds
        if bounds != Bounds(0, 0, *images.extent.target):
            result = w.crop_image(result, bounds)
            mask = w.crop_mask(mask, bounds)
        result = w.apply_mask(result, mask)
    w.send_image(result)
    return w


def _is_krea_pose_lora(name: str):
    return Path(name.replace("\\", "/")).name.lower() == "krea2_identity_edit_v2.safetensors"


def _is_krea_edit_lora(name: str):
    return (
        Path(name.replace("\\", "/"))
        .name.lower()
        .startswith(("krea2_identity_edit", "krea2_general_edit"))
    )


def krea2_pose_studio(w: ComfyWorkflow, i: WorkflowInput, models: ClientModels):
    if models.node_inputs and "ref_position" not in (
        models.node_inputs.inputs("Krea2EditModelPatch") or {}
    ):
        raise ValueError(_("Update Krea 2 Edit nodes to use Pose Studio."))
    checkpoint, cond, sampling = ensure(i.models), ensure(i.conditioning), ensure(i.sampling)
    identity = next((lora for lora in checkpoint.loras if _is_krea_pose_lora(lora.name)), None)
    if identity is None:
        raise ValueError(_("Install Krea 2 Identity Edit V2 to use Pose Studio."))
    base = replace(checkpoint, loras=[lora for lora in checkpoint.loras if lora is not identity])
    base_model, clip, vae = load_checkpoint_with_lora(w, base, models)

    controls = cond.control + [c for region in cond.regions for c in region.control]
    references = [c.image for c in controls if c.mode.is_ip_adapter and c.image is not None]
    if cond.edit_reference and ensure(i.images).initial_image is not None:
        references.insert(0, i.image)
    if len(references) != 1:
        raise ValueError(_("Krea 2 Pose Studio requires exactly one character reference."))
    guide = ensure(cond.pose_guide)
    pose = w.load_image(guide)
    extent = guide.extent
    latent = w.empty_latent_image(extent, Arch.krea2, i.batch_count)
    text = "\n".join(
        dict.fromkeys(p for p in [cond.positive, *(r.positive for r in cond.regions)] if p)
    )
    character = w.load_image(references[0])

    model = w.add(
        "LoraLoaderModelOnly", 1, model=base_model, lora_name=identity.name, strength_model=1.0
    )
    pose_latent = vae_encode(w, vae, pose, checkpoint.tiled_vae)
    character_latent = vae_encode(w, vae, character, checkpoint.tiled_vae)
    model = w.krea2_edit_model_patch(
        model,
        pose_latent,
        source_latent_b=character_latent,
        vae=vae,
        source_image=pose,
        source_image_b=character,
        target_latent=latent,
        ref_boost=4.0,
        ref_boost_a=1.0,
        ref_position="beside (right of target)",
    )
    pose_instruction = (
        "Draw character from image2. Preserve the character's identity and visible outfit. "
        "Use image1 only for the body pose and camera framing. Match the positions of the "
        "arms and legs on the same sides of the frame as image1. Do not mirror the pose."
    )
    description = merge_prompt(text, cond.style, cond.language)
    if not cond.style:
        style = "generate a high quality realistic color photograph of the single character"
        description = f"{style}. {description}" if description else style
    prompt = TextPrompt(f"{pose_instruction}\n\n{description}", cond.language).encode(
        w, clip, images=[pose, character]
    )
    negative = w.krea2_edit_grounded_encode(clip.model, "", pose, character)
    result = w.ksampler_advanced(
        model,
        ConditioningOutput(prompt, negative),
        latent,
        sampler=sampling.sampler,
        scheduler=sampling.scheduler,
        steps=sampling.total_steps,
        cfg=sampling.cfg_scale,
        seed=sampling.seed,
        end_at_step=10000,
    )
    if cond.pose_upscale:
        required = ("LatentPixelScale", "ClownsharKSampler_Beta")
        if models.node_inputs and not all(n in models.node_inputs for n in required):
            raise ValueError(
                _("Install the complete VNCCS Pose Studio package to use the Krea 2 second pass.")
            )
        upscaled, _upscaled_preview = w.add(
            "LatentPixelScale",
            2,
            samples=result,
            vae=vae,
            scale_method="lanczos",
            scale_factor=1.5,
            use_tiled_vae=False,
        )
        result, _denoised, _options = w.add(
            "ClownsharKSampler_Beta",
            3,
            model=model,
            positive=prompt,
            negative=negative,
            latent_image=upscaled,
            eta=0.9,
            sampler_name="exponential/res_2s",
            scheduler="bong_tangent",
            steps=2,
            steps_to_run=-1,
            denoise=0.3,
            cfg=1.0,
            seed=42,
            sampler_mode="standard",
            bongmath=True,
        )
        w.sample_count += 2
    image = vae_decode(w, vae, result, checkpoint.tiled_vae)
    if cond.pose_upscale or extent != i.extent.target:
        image = w.scale_image(image, i.extent.target)
    w.send_image(w.nsfw_filter(image, sensitivity=i.nsfw_filter))
    return w


def prepare_h3_pov_prompt(
    prompt: str, seed: int, style: Style, models: ClientModels, files: FileLibrary
):
    text = eval_wildcards(strip_prompt_comments(prompt), seed)
    text, tagged = extract_loras(text, files.loras)
    loras = unique(style.get_models(models.checkpoints).loras + tagged, key=lambda lora: lora.name)
    _check_server_has_loras(loras, models, files, style.name, Arch.minimax_h3_image)
    return (text + _collect_lora_triggers(loras, files)).strip(), loras


def prepare_pov_prompt(prompt: str, seed: int, camera_lora: str, models: ClientModels):
    files = FileLibrary.instance()
    text = eval_wildcards(strip_prompt_comments(prompt), seed)
    text, tagged = extract_loras(text, files.loras)
    loras = [lora for lora in tagged if lora.name != camera_lora]
    _check_server_has_loras(loras, models, files, "Make POVs", Arch.krea2)
    return (text + _collect_lora_triggers(loras, files)).strip(), loras


def make_pov(w: ComfyWorkflow, i: WorkflowInput, models: ClientModels):
    checkpoint = ensure(i.models)
    view = ensure(i.camera_view)
    sampling = ensure(i.sampling)
    camera_lora, *prompt_loras = checkpoint.loras
    model, clip, vae = load_checkpoint_with_lora(w, replace(checkpoint, loras=prompt_loras), models)
    source = w.load_image(i.image)
    geometry = w.add("KritaPOVGeometry", 1, image=source)
    context = ""
    if cond := i.conditioning:
        parts = []
        if cond.positive:
            parts.append(
                "Subject and scene description: " + merge_prompt(cond.positive, "", cond.language)
            )
        if cond.negative:
            parts.append(
                "Avoid these changes or details: " + merge_prompt(cond.negative, "", cond.language)
            )
        context = "\n".join(parts)
    normal, prompt = w.add(
        "KritaPOVNormal",
        2,
        geometry=geometry,
        azimuth=view.azimuth,
        elevation=view.elevation,
        distance=view.distance,
        subject_context=w.translate(context)
        if context and i.conditioning and i.conditioning.language
        else context,
    )
    positive, control = w.add(
        "Krea2AnyglesEncode",
        2,
        clip=clip.model,
        vae=vae,
        source=source,
        target_normal=normal,
        prompt=prompt,
        reference_max_edge=768,
        vlm_reference=True,
    )
    model, projection = w.add(
        "Krea2AnyglesLoadLoRA",
        2,
        model=model,
        lora_name=camera_lora.name,
        strength=camera_lora.strength,
    )
    model = w.add(
        "Krea2AnyglesModelPatch",
        1,
        model=model,
        anygles_control=control,
        anygles_projection=projection,
        kv_cache=True,
    )
    latent = w.empty_latent_image(i.image.extent, Arch.krea2, 1)
    samples = w.add(
        "KSampler",
        1,
        model=model,
        seed=sampling.seed,
        steps=sampling.total_steps,
        cfg=sampling.cfg_scale,
        sampler_name=sampling.sampler,
        scheduler=sampling.scheduler,
        positive=positive,
        negative=positive,
        latent_image=latent,
        denoise=1.0,
    )
    output = w.nsfw_filter(w.vae_decode(vae, samples), i.nsfw_filter)
    if i.image.extent != i.extent.target:
        output = w.scale_image(output, i.extent.target)
    w.send_image(output)
    return w


def moss_pose_studio(w: ComfyWorkflow, i: WorkflowInput, models: ClientModels):
    checkpoint, cond, sampling = ensure(i.models), ensure(i.conditioning), ensure(i.sampling)
    model, clip, vae = load_checkpoint_with_lora(w, checkpoint, models)
    extent = ScaledExtent.from_input(i.extent)
    guide = w.estimate_pose(w.load_image(ensure(cond.pose_guide)), resolution=1024)
    guide = w.scale_image(guide, extent.initial)
    inputs = {
        "clip": clip.model,
        "vae": vae,
        "edit_format": "ai-toolkit",
        "images.image_0": guide,
        "image_strength": 1.0,
    }
    positive = merge_prompt(cond.positive, cond.style, cond.language)
    negative = merge_prompt(cond.negative, "", cond.language)
    positive_cond = w.add(
        "TextEncodeMOSSImageEdit",
        1,
        prompt=w.translate(positive) if cond.language and cond.positive else positive,
        **inputs,
    )
    conditioning = ConditioningOutput(
        positive_cond,
        w.add(
            "TextEncodeMOSSImageEdit",
            1,
            prompt=w.translate(negative) if cond.language and cond.negative else negative,
            **inputs,
        ),
    )
    latent = w.empty_latent_image(extent.initial, Arch.moss, i.batch_count)
    result = w.ksampler(
        model,
        conditioning,
        latent,
        sampling.sampler,
        sampling.scheduler,
        sampling.total_steps,
        sampling.cfg_scale,
        seed=sampling.seed,
    )
    result = w.nsfw_filter(w.vae_decode(vae, result), i.nsfw_filter)
    if extent.initial != extent.target:
        result = w.scale_image(result, extent.target)
    w.send_image(result)
    return w


def moss_edit(w: ComfyWorkflow, i: WorkflowInput, models: ClientModels):
    checkpoint = ensure(i.models)
    conditioning = ensure(i.conditioning)
    sampling = ensure(i.sampling)
    model, clip, vae = load_checkpoint_with_lora(w, checkpoint, models)
    extent = ScaledExtent.from_input(i.extent)
    family = models.for_arch(Arch.moss)
    original = w.load_image(i.image)
    source = scale_to_initial(extent, w, original, family)
    inputs = {
        "clip": clip.model,
        "vae": vae,
        "edit_format": "Moss-Image-Edit",
        "images.image_0": source,
        "image_strength": 1.0,
    }
    references = [
        control.image
        for control in conditioning.control
        if control.mode.is_ip_adapter and control.image is not None
    ]
    if len(references) > 3:
        raise ValueError(_("MOSS Image Edit supports the source and up to three extra references."))
    for index, image in enumerate(references, 1):
        inputs[f"images.image_{index}"] = w.load_image(image)
    negative: str | Output = merge_prompt(conditioning.negative, "", conditioning.language)
    if conditioning.language and conditioning.negative:
        negative = w.translate(negative)
    negative_cond = w.add("TextEncodeMOSSImageEdit", 1, prompt=negative, **inputs)
    model = w.skip_layer_guidance(model)

    def render(prompt: str, latent: Output, denoise=1.0):
        positive: str | Output = merge_prompt(prompt, conditioning.style)
        if conditioning.language and prompt:
            positive = w.translate(positive)
        cond = ConditioningOutput(
            w.add("TextEncodeMOSSImageEdit", 1, prompt=positive, **inputs), negative_cond
        )
        samples = w.ksampler(
            model,
            cond,
            latent,
            sampling.sampler,
            sampling.scheduler,
            sampling.total_steps,
            sampling.cfg_scale,
            denoise=denoise,
            seed=sampling.seed,
        )
        return w.vae_decode(vae, samples)

    summary, boxes = moss_layout.split_prompt(conditioning.positive)
    if boxes:
        summary = merge_prompt(summary, "", conditioning.language)
        width, height = extent.target
        source_latent = w.batch_latent(
            vae_encode(w, vae, source, checkpoint.tiled_vae), i.batch_count
        )
        canvas_mask = w.solid_mask(extent.target, 0.0)
        full_size = ensure(i.images).hires_image
        output = w.load_image(full_size) if full_size is not None else original
        if (full_size if full_size is not None else i.image).extent != extent.target:
            output = w.scale_image(output, extent.target)
        if i.batch_count > 1:
            output = w.add("RepeatImageBatch", 1, image=output, amount=i.batch_count)
        for (top, left, bottom, right), caption in boxes:
            x = min(width - 1, round(left * width / 10000))
            y = min(height - 1, round(top * height / 10000))
            bounds = Bounds(
                x,
                y,
                max(1, round(right * width / 10000) - x),
                max(1, round(bottom * height / 10000) - y),
            )
            prompt = (
                f"Change only the area {left / 100:g}% to {right / 100:g}% from the left "
                f"and {top / 100:g}% to {bottom / 100:g}% from the top. "
                f"{merge_prompt(caption, '', conditioning.language)}\n"
                "Keep the rest of the image unchanged."
            )
            box_mask = w.solid_mask(bounds.extent)
            sampling_mask = w.add(
                "MaskComposite",
                1,
                destination=canvas_mask,
                source=box_mask,
                x=x,
                y=y,
                operation="add",
            )
            sampling_mask = w.scale_mask(sampling_mask, extent.initial)
            latent = w.set_latent_noise_mask(source_latent, sampling_mask)
            candidate = scale_to_target(
                extent,
                w,
                render(
                    "\n".join(filter(None, (summary, prompt))), latent, sampling.denoise_strength
                ),
                family,
            )
            patch = w.crop_image(candidate, bounds)
            feather = min(16, min(bounds.width, bounds.height) // 12)
            if feather:
                box_mask = w.add(
                    "FeatherMask",
                    1,
                    mask=box_mask,
                    left=feather if x else 0,
                    top=feather if y else 0,
                    right=feather if x + bounds.width < width else 0,
                    bottom=feather if y + bounds.height < height else 0,
                )
            output = w.composite_image_masked(patch, output, box_mask, x, y)
        output = w.nsfw_filter(output, i.nsfw_filter)
    else:
        latent = w.empty_latent_image(extent.initial, Arch.moss, i.batch_count)
        prompt = merge_prompt(conditioning.positive, "", conditioning.language)
        output = w.nsfw_filter(render(prompt, latent), i.nsfw_filter)
        output = scale_to_target(extent, w, output, family)
    if i.kind is WorkflowKind.refine_region:
        params = ensure(i.inpaint)
        mask = w.load_mask(ensure(ensure(i.images).hires_mask))
        if extent.target != params.target_bounds.extent:
            output = w.crop_image(output, params.target_bounds)
            mask = w.crop_mask(mask, params.target_bounds)
        output = w.apply_mask(output, mask)
    w.send_image(output)
    return w


def create(i: WorkflowInput, models: ClientModels, comfy_mode=ComfyRunMode.server) -> ComfyWorkflow:
    """
    Takes a WorkflowInput object and creates the corresponding ComfyUI workflow prompt.
    This should be a pure function, the workflow is entirely defined by the input.
    """
    workflow = ComfyWorkflow(models.node_inputs, comfy_mode)
    if i.conditioning:
        workflow.protected_lora_triggers = i.conditioning.protected_lora_triggers
    if i.kind is WorkflowKind.pov:
        if i.models and i.models.version is Arch.minimax_h3_image:
            return minimax_h3_image(workflow, i, models)
        return make_pov(workflow, i, models)
    if (
        i.models
        and i.models.version is Arch.moss
        and i.conditioning
        and i.conditioning.pose_guide is not None
    ):
        return moss_pose_studio(workflow, i, models)
    if (
        i.models
        and i.models.version is Arch.moss
        and i.conditioning
        and i.conditioning.edit_reference
        and i.kind in (WorkflowKind.refine, WorkflowKind.refine_region)
        and any(moss_layout.is_edit_lora(lora.name) for lora in i.models.loras)
    ):
        return moss_edit(workflow, i, models)
    layer_count = i.images.layer_count if i.images else 1
    misc = MiscParams(i.batch_count, layer_count, i.color_match, i.nsfw_filter)

    if (
        i.models
        and i.models.version is Arch.krea2
        and i.conditioning
        and i.conditioning.pose_guide is not None
    ):
        if i.kind not in (WorkflowKind.generate, WorkflowKind.refine):
            raise ValueError(_("Krea 2 Pose Studio requires a full-frame job."))
        return krea2_pose_studio(workflow, i, models)

    if i.models and i.models.version is Arch.minimax_h3_image:
        if i.kind in _h3_image_kinds:
            return minimax_h3_image(workflow, i, models)
        if i.kind is WorkflowKind.upscale_tiled:
            raise ValueError(_("MiniMax H3 Image does not support tiled diffusion upscale."))

    if i.kind is WorkflowKind.generate:
        return generate(
            workflow,
            ensure(i.models),
            ScaledExtent.from_input(i.extent),
            Conditioning.from_input(ensure(i.conditioning), i.sampling, i.models),
            ensure(i.sampling),
            misc,
            models.for_arch(ensure(i.models).version),
        )
    elif i.kind is WorkflowKind.inpaint:
        return inpaint(
            workflow,
            ensure(i.images),
            ensure(i.models),
            Conditioning.from_input(ensure(i.conditioning), i.sampling, i.models),
            ensure(i.sampling),
            ensure(i.inpaint),
            ensure(i.crop_upscale_extent),
            misc,
            models.for_arch(ensure(i.models).version),
        )
    elif i.kind is WorkflowKind.refine:
        return refine(
            workflow,
            i.image,
            ScaledExtent.from_input(i.extent),
            ensure(i.models),
            Conditioning.from_input(ensure(i.conditioning), i.sampling, i.models),
            ensure(i.sampling),
            misc,
            models.for_arch(ensure(i.models).version),
        )
    elif i.kind is WorkflowKind.refine_region:
        return refine_region(
            workflow,
            ensure(i.images),
            ensure(i.models),
            Conditioning.from_input(ensure(i.conditioning), i.sampling, i.models),
            ensure(i.sampling),
            ensure(i.inpaint),
            misc,
            models.for_arch(ensure(i.models).version),
        )
    elif i.kind is WorkflowKind.upscale_simple:
        return upscale_simple(workflow, i.image, ensure(i.upscale).model, i.upscale_factor)
    elif i.kind is WorkflowKind.dlss5_enhance:
        return dlss5_enhance(workflow, ensure(i.images), ensure(i.dlss5))
    elif i.kind is WorkflowKind.segment:
        return segment(workflow, ensure(i.images), ensure(i.segment))
    elif i.kind is WorkflowKind.upscale_tiled:
        return upscale_tiled(
            workflow,
            i.image,
            i.extent,
            ensure(i.models),
            Conditioning.from_input(ensure(i.conditioning), i.sampling, i.models),
            ensure(i.sampling),
            ensure(i.upscale),
            misc,
            models.for_arch(ensure(i.models).version),
        )
    elif i.kind is WorkflowKind.control_image:
        return create_control_image(
            workflow,
            image=i.image,
            mode=i.control_mode,
            extent=ScaledExtent.from_input(i.extent),
            bounds=i.inpaint.target_bounds if i.inpaint else None,
            seed=i.sampling.seed if i.sampling else -1,
        )
    elif i.kind is WorkflowKind.custom:
        seed = ensure(i.sampling).seed
        return expand_custom(
            workflow,
            ensure(i.custom_workflow),
            ensure(i.images),
            ensure(i.inpaint).target_bounds,
            seed,
            models,
        )
    else:
        raise ValueError(f"Unsupported workflow kind: {i.kind}")


def _get_sampling_lora(style: Style, is_live: bool, model_set: ModelDict, models: ClientModels):
    sampler_name = style.live_sampler if is_live else style.sampler
    preset = SamplerPresets.instance()[sampler_name]
    if preset.lora:
        file = model_set.lora.find(preset.lora)
        if file is None and preset.lora not in models.loras:
            res = resources.search_path(ResourceKind.lora, model_set.arch, preset.lora)
            if res is None and preset.lora == "lightning":
                raise ValueError(
                    f"The chosen sampler preset '{sampler_name}' requires LoRA "
                    f"'{preset.lora}', which is not supported by {model_set.arch.value}."
                    " Please choose a different sampler."
                )
            elif res is None:
                raise ValueError(
                    _(
                        "Could not find LoRA '{lora}' used by sampler preset '{name}'",
                        lora=preset.lora,
                        name=sampler_name,
                    )
                )
            else:
                raise ValueError(
                    _(
                        "Could not find LoRA '{lora}' ({models}) used by sampler preset '{name}'",
                        lora=preset.lora,
                        name=sampler_name,
                        models=", ".join(res),
                    )
                )
        return [LoraInput(file or preset.lora, 1.0)]
    return []


def _collect_lora_triggers(loras: list[LoraInput], files: FileLibrary):
    def trigger_words(lora: LoraInput) -> str:
        if file := files.loras.find(lora.name):
            return file.meta("lora_triggers", "")
        return ""

    result = " ".join(trigger_words(lora) for lora in loras)
    return " " + result if result else ""


def _check_server_has_loras(
    loras: list[LoraInput], models: ClientModels, files: FileLibrary, style_name: str, arch: Arch
):
    for lora in loras:
        if lora.name not in models.loras:
            if lora_info := files.loras.find_local(lora.name):
                lora.storage_id = lora_info.compute_hash()
                continue  # local file available, can be uploaded to server
            raise ValueError(
                _(
                    "The LoRA '{lora}' used by style '{style}' is not available on the server",
                    lora=lora.name,
                    style=style_name,
                )
            )
        for id, res in models.resources.items():
            lora_arch = ResourceId.parse(id).arch
            if lora.name == res and arch is not lora_arch:
                raise ValueError(
                    _(
                        "Model architecture mismatch for LoRA '{lora}': Cannot use {lora_arch} LoRA with a {checkpoint_arch} checkpoint.",
                        lora=lora.name,
                        lora_arch=lora_arch.value,
                        checkpoint_arch=arch.value,
                    )
                )


def _check_server_has_models(
    input: CheckpointInput,
    regions: list[RegionInput],
    models: ClientModels,
    files: FileLibrary,
    style_name: str,
):
    if input.checkpoint not in models.checkpoints:
        raise ValueError(
            _(
                "The checkpoint '{checkpoint}' used by style '{style}' is not available on the server",
                checkpoint=input.checkpoint,
                style=style_name,
            )
        )

    _check_server_has_loras(input.loras, models, files, style_name, input.version)
    for region in regions:
        _check_server_has_loras(region.loras, models, files, style_name, input.version)

    if input.vae != StyleSettings.vae.default and input.vae not in models.vae:
        raise ValueError(
            _(
                "The VAE '{vae}' used by style '{style}' is not available on the server",
                vae=input.vae,
                style=style_name,
            )
        )


def _check_inpaint_model(inpaint: InpaintParams | None, arch: Arch, models: ClientModels):
    if inpaint and inpaint.use_inpaint_model:
        res_id: ResourceId | None = None
        if arch.has_controlnet_inpaint:
            if arch in (Arch.flux, Arch.zimage):
                return  # Optional for now
            if models.for_arch(arch).control.find(ControlMode.inpaint) is None:
                res_id = ResourceId(ResourceKind.controlnet, arch, ControlMode.inpaint)
        elif arch is Arch.flux2_4b:
            if models.for_arch(arch).lora.find(ControlMode.inpaint) is None:
                res_id = ResourceId(ResourceKind.lora, arch, ControlMode.inpaint)
        if res_id:
            msg = f"No inpaint model found for {arch.value}."
            if res := resources.find_resource(res_id):
                msg += f" Missing '{res.filename}' in folder '{res.folder}'."
            raise ValueError(msg)
