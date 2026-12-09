import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from morph.imageio import load_rgb
from morph.preset import apply_preset, recipe_to_cube, recipe_to_xmp, scene_recipe, xmp_omissions
from morph.recipe import Recipe
from morph.render import render_recipe

RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
CRS = "{http://ns.adobe.com/camera-raw-settings/1.0/}"


def _description(xml: str):
    root = ET.fromstring(xml)
    return root, root.find(f".//{RDF}Description")


def _cube_rows(cube: str) -> list[list[float]]:
    return [
        [float(value) for value in line.split()]
        for line in cube.splitlines()
        if line and not line.startswith(("#", "TITLE", "LUT_3D_SIZE", "DOMAIN_"))
    ]


def test_xmp_mappings_omissions_escaping_and_deterministic_uuid():
    recipe = Recipe(
        {
            "exposure": 0.5,
            "contrast": -0.2,
            "hsl_blue_hue": 0.3,
            "hue": 0.2,
        },
        {"sky": {"exposure": 0.4, "saturation": -0.1}},
    )
    name = 'Warm & <soft" light'
    xml = recipe_to_xmp(recipe, name)
    root, description = _description(xml)

    assert description is not None
    assert description.attrib[f"{CRS}Exposure2012"] == "+0.50"
    assert description.attrib[f"{CRS}Contrast2012"] == "-20"
    assert description.attrib[f"{CRS}HueAdjustmentBlue"] == "+30"
    assert f"{CRS}Hue" not in description.attrib
    parsed_name = root.find(f".//{CRS}Name/{RDF}Alt/{RDF}li")
    assert parsed_name is not None and parsed_name.text == name
    assert recipe_to_xmp(recipe, name) == xml
    assert xmp_omissions(recipe) == ["global hue", "local: sky (exposure, saturation)"]


def test_xmp_grade_conversion():
    recipe = Recipe({"grade_shadows_x": 0.3, "grade_shadows_y": 0.4})
    _, description = _description(recipe_to_xmp(recipe, "grade"))

    assert description is not None
    hue = int(description.attrib[f"{CRS}SplitToningShadowHue"])
    saturation = int(description.attrib[f"{CRS}SplitToningShadowSaturation"])
    assert 0 <= hue < 360
    assert saturation == round(np.hypot(0.3, 0.4) * 100)


def test_cube_identity_header_rows_and_red_fastest_order():
    size = 5
    cube = recipe_to_cube(Recipe(), 'identity "look"', size=size)
    lines = cube.splitlines()
    rows = np.asarray(_cube_rows(cube))
    assert lines[:5] == [
        'TITLE "identity look"',
        "# exported by morph — tone and colour only; local and detail adjustments are not included",
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    assert len(rows) == size**3
    b, g, r = np.meshgrid(
        np.linspace(0, 1, size),
        np.linspace(0, 1, size),
        np.linspace(0, 1, size),
        indexing="ij",
    )
    expected = np.stack((r, g, b), axis=-1).reshape(-1, 3)
    np.testing.assert_allclose(rows, expected, atol=1e-4)

    recipe = Recipe({"exposure": 0.5})
    exposed = np.asarray(_cube_rows(recipe_to_cube(recipe, "exposure", size=size)))
    assert exposed[0].tolist() == [0.0, 0.0, 0.0]
    point = np.array([[[1 / (size - 1), 0, 0]]], dtype=np.float32)
    expected_second = render_recipe(point, None, recipe)
    np.testing.assert_allclose(exposed[1], expected_second[0, 0], atol=1e-6)


def _cube_lookup(cube: str, image: np.ndarray, size: int) -> np.ndarray:
    table = np.asarray(_cube_rows(cube), dtype=np.float32).reshape(size, size, size, 3)
    coords = image * (size - 1)
    lower = np.floor(coords).astype(int)
    upper = np.minimum(lower + 1, size - 1)
    fraction = coords - lower
    out = np.zeros_like(image)
    for blue in (0, 1):
        for green in (0, 1):
            for red in (0, 1):
                ri = upper[..., 0] if red else lower[..., 0]
                gi = upper[..., 1] if green else lower[..., 1]
                bi = upper[..., 2] if blue else lower[..., 2]
                weight = (
                    (fraction[..., 0] if red else 1 - fraction[..., 0])
                    * (fraction[..., 1] if green else 1 - fraction[..., 1])
                    * (fraction[..., 2] if blue else 1 - fraction[..., 2])
                )
                out += table[bi, gi, ri] * weight[..., None]
    return out


def test_cube_matches_pointwise_render_with_trilinear_interpolation():
    recipe = Recipe({"exposure": 0.25, "contrast": -0.1, "temperature": 0.08, "vibrance": 0.12})
    size = 33
    cube = recipe_to_cube(recipe, "exactness", size=size)
    rng = np.random.default_rng(42)
    image = rng.random((64, 64, 3), dtype=np.float32)
    expected = render_recipe(image, None, recipe)
    actual = _cube_lookup(cube, image, size)

    assert float(np.mean(np.abs(expected - actual))) < 0.01


def test_scene_recipe_averages_keys_with_missing_values_as_zero():
    recipe = scene_recipe(
        [
            Recipe({"exposure": 0.5, "contrast": -0.2}, {"sky": {"saturation": 0.4}}),
            Recipe({"exposure": -0.5}, {"sky": {"exposure": 0.3}}),
        ]
    )

    assert recipe.global_ == {"exposure": 0.0, "contrast": -0.1}
    assert recipe.local == {"sky": {"saturation": 0.2, "exposure": 0.15}}
    assert recipe.meta == {"role": "scene-average", "photos": 2}


def test_apply_global_preset_saves_full_resolution_without_segmenter(tmp_path):
    src = tmp_path / "source.jpg"
    out = tmp_path / "edited.jpg"
    h, w = 80, 112
    yy, xx = np.mgrid[:h, :w]
    pixels = np.stack(
        (
            35 + xx,
            45 + yy,
            70 + (xx + yy) // 2,
        ),
        axis=-1,
    ).clip(0, 255).astype(np.uint8)
    Image.fromarray(pixels).save(src, quality=95)

    class NeverSegment:
        def segment(self, image):
            raise AssertionError("global-only recipes must not segment")

    result = apply_preset(src, Recipe({"exposure": 0.4}), out, segmenter=NeverSegment())
    with Image.open(result) as edited:
        assert edited.size == (w, h)
    assert not np.array_equal(load_rgb(src), load_rgb(result))
