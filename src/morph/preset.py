"""Export and apply editor presets from Morph recipes.

Cube LUTs preserve pointwise global tone and colour operations up to lattice
interpolation. Spatial operations (clarity, texture, noise reduction, dehaze,
sharpen, grain, vignette) and region edits are excluded.
"""

from __future__ import annotations

import colorsys
import hashlib
import json
import math
import uuid
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import cv2
import numpy as np

from .album import WORK_SIDE
from .export import verify
from .filters import upsample_mask
from .imageio import load_rgb, save_image
from .recipe import GRADE_ZONES, HSL_BANDS, Recipe
from .render import _MINV, add_grain, render_recipe
from .segment import Segmenter

UNSUPPORTED_IN_XMP: tuple[str, ...] = ("hue",)

_CRS = "http://ns.adobe.com/camera-raw-settings/1.0/"
_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_HSL_TAGS = {"hue": "HueAdjustment", "sat": "SaturationAdjustment", "lum": "LuminanceAdjustment"}
_GRADE_TAGS = {
    "shadows": ("SplitToningShadowHue", "SplitToningShadowSaturation"),
    "midtones": ("ColorGradeMidtoneHue", "ColorGradeMidtoneSat"),
    "highlights": ("SplitToningHighlightHue", "SplitToningHighlightSaturation"),
}
_SPATIAL_CUBE_KEYS = {"clarity", "texture", "noise_reduction", "dehaze", "sharpen", "grain", "vignette"}


def _signed_slider(value: float) -> str:
    number = int(np.clip(round(value * 100), -100, 100))
    return f"+{number}" if number > 0 else str(number)


def _unsigned_slider(value: float, maximum: int = 100) -> str:
    return str(int(np.clip(round(value * maximum), 0, maximum)))


def _grade_values(recipe: Recipe, zone: str) -> tuple[str, str] | None:
    x = recipe.global_.get(f"grade_{zone}_x", 0.0)
    y = recipe.global_.get(f"grade_{zone}_y", 0.0)
    if math.hypot(x, y) < 1e-3:
        return None
    d = _MINV.numpy() @ np.array([0.0, x, y])
    r, g, b = np.clip(0.5 + 0.5 * d / max(1e-6, float(np.abs(d).max())), 0, 1)
    hue = round(colorsys.rgb_to_hsv(float(r), float(g), float(b))[0] * 360) % 360
    saturation = int(np.clip(round(math.hypot(x, y) * 100), 0, 100))
    return str(hue), str(saturation)


def _xmp_settings(recipe: Recipe) -> dict[str, str]:
    values = recipe.pruned(1e-3).global_
    settings: dict[str, str] = {}
    slider_tags = {
        "contrast": "Contrast2012",
        "highlights": "Highlights2012",
        "shadows": "Shadows2012",
        "whites": "Whites2012",
        "blacks": "Blacks2012",
        "clarity": "Clarity2012",
        "texture": "Texture",
        "dehaze": "Dehaze",
        "saturation": "Saturation",
        "vibrance": "Vibrance",
        "temperature": "IncrementalTemperature",
        "tint": "IncrementalTint",
    }
    if "exposure" in values:
        settings["Exposure2012"] = f"{np.clip(values['exposure'], -5, 5):+.2f}"
    for key, tag in slider_tags.items():
        if key in values:
            settings[tag] = _signed_slider(values[key])
    if "temperature" in values or "tint" in values:
        settings["WhiteBalance"] = "Custom"

    curve_tags = {
        "curve_shadows": "ParametricShadows",
        "curve_darks": "ParametricDarks",
        "curve_lights": "ParametricLights",
        "curve_highlights": "ParametricHighlights",
    }
    curve_present = any(key in values for key in curve_tags)
    for key, tag in curve_tags.items():
        if key in values:
            settings[tag] = _signed_slider(values[key])
    if curve_present:
        settings.update(
            ParametricShadowSplit="25",
            ParametricMidtoneSplit="50",
            ParametricHighlightSplit="75",
        )

    band_tags = {band: band.capitalize() for band in HSL_BANDS}
    for band in HSL_BANDS:
        for channel, prefix in _HSL_TAGS.items():
            key = f"hsl_{band}_{channel}"
            if key in values:
                settings[f"{prefix}{band_tags[band]}"] = _signed_slider(values[key])

    if "noise_reduction" in values:
        settings["LuminanceSmoothing"] = _unsigned_slider(values["noise_reduction"])
    if "sharpen" in values:
        settings["Sharpness"] = _unsigned_slider(values["sharpen"], 150)
    if "grain" in values:
        settings.update(
            GrainAmount=_unsigned_slider(values["grain"]),
            GrainSize="25",
            GrainFrequency="50",
        )
    if "vignette" in values:
        settings.update(
            PostCropVignetteAmount=_signed_slider(values["vignette"]),
            PostCropVignetteStyle="1",
            PostCropVignetteMidpoint="50",
            PostCropVignetteFeather="50",
            PostCropVignetteRoundness="0",
        )

    grade_present = any(key.startswith("grade_") for key in values)
    for zone in GRADE_ZONES:
        grade = _grade_values(Recipe(dict(values)), zone)
        if grade is not None:
            hue_tag, saturation_tag = _GRADE_TAGS[zone]
            settings[hue_tag], settings[saturation_tag] = grade
    if grade_present:
        settings["ColorGradeBlending"] = "50"
    return settings


def xmp_omissions(recipe: Recipe) -> list[str]:
    """Describe active recipe values that a Lightroom preset cannot represent."""
    pruned = recipe.pruned(1e-3)
    omissions = [f"global {key}" for key in UNSUPPORTED_IN_XMP if key in pruned.global_]
    for region, values in sorted(pruned.local.items()):
        keys = ", ".join(sorted(values))
        if keys:
            omissions.append(f"local: {region} ({keys})")
    return omissions


def recipe_to_xmp(recipe: Recipe, name: str) -> str:
    """Serialize a recipe as a Lightroom Classic / Camera Raw PV 11 preset."""
    identity = uuid.uuid5(
        uuid.NAMESPACE_URL,
        "morph:" + name + json.dumps(recipe.to_json(), sort_keys=True),
    ).hex.upper()
    attrs = {
        "rdf:about": "",
        "xmlns:crs": _CRS,
        "crs:PresetType": "Normal",
        "crs:Cluster": "",
        "crs:UUID": identity,
        "crs:SupportsAmount": "False",
        "crs:SupportsColor": "True",
        "crs:SupportsMonochrome": "True",
        "crs:SupportsHighDynamicRange": "True",
        "crs:SupportsNormalDynamicRange": "True",
        "crs:SupportsSceneReferred": "True",
        "crs:SupportsOutputReferred": "True",
        "crs:CameraModelRestriction": "",
        "crs:Copyright": "",
        "crs:ContactInfo": "",
        "crs:Version": "15.0",
        "crs:ProcessVersion": "11.0",
        **{f"crs:{key}": value for key, value in _xmp_settings(recipe).items()},
        "crs:HasSettings": "True",
    }
    attributes = " ".join(f"{key}={quoteattr(value)}" for key, value in attrs.items())
    name_text = escape(name)
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0-c000">\n'
        f' <rdf:RDF xmlns:rdf="{_RDF}">\n'
        f"  <rdf:Description {attributes}>\n"
        f'   <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">{name_text}</rdf:li></rdf:Alt></crs:Name>\n'
        '   <crs:ShortName><rdf:Alt><rdf:li xml:lang="x-default"/></rdf:Alt></crs:ShortName>\n'
        '   <crs:SortName><rdf:Alt><rdf:li xml:lang="x-default"/></rdf:Alt></crs:SortName>\n'
        '   <crs:Group><rdf:Alt><rdf:li xml:lang="x-default">morph</rdf:li></rdf:Alt></crs:Group>\n'
        '   <crs:Description><rdf:Alt><rdf:li xml:lang="x-default">exported by morph. approximate: morph renders differently from adobe.</rdf:li></rdf:Alt></crs:Description>\n'
        "  </rdf:Description>\n"
        " </rdf:RDF>\n"
        "</x:xmpmeta>\n"
    )


def recipe_to_cube(recipe: Recipe, title: str, size: int = 33) -> str:
    """Export pointwise globals; clarity, texture, nr, dehaze, sharpen, grain, vignette, and regions are excluded."""
    if size < 2:
        raise ValueError("cube size must be at least 2")
    clean_title = title.replace('"', "")
    globals_only = {
        key: value for key, value in recipe.global_.items() if key not in _SPATIAL_CUBE_KEYS
    }
    pointwise = Recipe(globals_only, meta=dict(recipe.meta))
    axis = np.linspace(0, 1, size, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    lattice = np.stack((r, g, b), axis=-1).reshape(size * size, size, 3)
    rendered = render_recipe(lattice, None, pointwise)
    rows = "\n".join(
        f"{np.clip(red, 0, 1):.6f} {np.clip(green, 0, 1):.6f} {np.clip(blue, 0, 1):.6f}"
        for red, green, blue in rendered.reshape(-1, 3)
    )
    return (
        f'TITLE "{clean_title}"\n'
        "# exported by morph — tone and colour only; local and detail adjustments are not included\n"
        f"LUT_3D_SIZE {size}\n"
        "DOMAIN_MIN 0.0 0.0 0.0\n"
        "DOMAIN_MAX 1.0 1.0 1.0\n"
        f"{rows}\n"
    )


def scene_recipe(recipes: list[Recipe]) -> Recipe:
    """Return the equal-weight per-key mean, treating missing keys as zero."""
    count = len(recipes)
    global_keys = {key for recipe in recipes for key in recipe.global_}
    global_values = {
        key: sum(recipe.global_.get(key, 0.0) for recipe in recipes) / count
        for key in global_keys
    } if count else {}
    regions = {region for recipe in recipes for region in recipe.local}
    local_values = {}
    for region in regions:
        keys = {key for recipe in recipes for key in recipe.local.get(region, {})}
        values = {
            key: sum(recipe.local.get(region, {}).get(key, 0.0) for recipe in recipes) / count
            for key in keys
        } if count else {}
        if values:
            local_values[region] = values
    return Recipe(global_values, local_values, {"role": "scene-average", "photos": count})


def apply_preset(
    src: str | Path,
    recipe: Recipe,
    out: str | Path,
    segmenter: Segmenter | None = None,
    quality: int = 95,
) -> Path:
    """Render a full-resolution preset while preserving geometry and source metadata."""
    src = Path(src)
    recipe = recipe.clamped()
    img = load_rgb(src)
    regions = [region for region, values in recipe.local.items() if any(abs(v) > 1e-4 for v in values.values())]
    masks = None
    if regions:
        seg = segmenter or Segmenter()
        work = load_rgb(src, max_side=WORK_SIDE)
        u8 = (work * 255 + 0.5).astype(np.uint8)
        rm = seg.segment(u8)
        h, w = work.shape[:2]
        if rm.shape != (h, w):
            rm = rm.resized((w, h))
        guide = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
        masks = {
            region: upsample_mask(rm.masks[region], guide, refine=region not in ("eyes", "lips"))
            for region in regions
            if region in rm.masks
        }

    seed = int(hashlib.sha256(src.read_bytes()).hexdigest()[:8], 16) % (2**31)
    no_grain = Recipe(dict(recipe.global_), recipe.local, dict(recipe.meta))
    no_grain.global_.pop("grain", None)
    rendered = render_recipe(img, masks, no_grain, seed=seed)
    result = verify(img, rendered)
    if not result["ok"]:
        raise RuntimeError("preset failed the structure check")
    rendered = add_grain(rendered, recipe.g("grain"), seed)
    return save_image(rendered, out, source=src, quality=quality)
