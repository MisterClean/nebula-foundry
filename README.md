# Nebula Foundry

Nebula Foundry turns large astronomical TIFF mosaics into colour-graded desktop,
phone, and social wallpapers. Define the source image, grading presets, and
crop coordinates in a TOML file. The renderer separates stars from the nebula
so each can be graded independently.

The included Carina Nebula project uses a 45,680 × 28,406 pixel TIFF from NASA’s
Nancy Grace Roman Space Telescope.

## Quick start

With Python 3.11 or later, run these commands from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
nebula-foundry render projects/carina.toml --only phone/cosmic-cliffs
```

On Windows, use the executables under `.venv\Scripts`. The module entry point
`python -m astrowall` is also available in the activated environment.

Allow about 7 GB of disk space for the Carina download and its memory-mapped
cache. The first run downloads and decodes the TIFF. Later runs reuse the
cache and read the region needed for each crop. Set `ASTROWALL_CACHE` or pass
`--cache` to place the cache outside the default `.cache/` directory.

For perceptual JPEG sizing, install the JPEG XL command-line tools and make
`ssimulacra2` available on your PATH. On macOS, `brew install jpeg-xl` provides
it. The pipeline also works with a fixed JPEG quality when the scorer is absent.

## Usage

```bash
nebula-foundry render projects/carina.toml                       # everything
nebula-foundry render projects/carina.toml --only phone          # one kind
nebula-foundry render projects/carina.toml --only cosmic-cliffs  # one view, every kind
nebula-foundry render projects/carina.toml --only desktop/dust-braid --review review/
nebula-foundry render projects/carina.toml --supersample 1       # fast preview
nebula-foundry sheet projects/carina.toml                       # contact sheet of all renders
```

Output goes to `output/<project>/{desktop,phone,instagram}/`. `--review DIR` also writes
a before/after comparison for each view. Each render prints its size, JPEG quality,
SSIMULACRA2 score, time and the black/white levels it found.

On an Apple Silicon Mac, the Carina desktop renders took about 10–60 seconds
per image and phone renders took 5–20 seconds. Peak memory reached about 6 GB.

## Adding a new image

1. Choose a rendered 8-bit RGB TIFF in sRGB. NASA asset pages that offer a
   **Full-Res-For-Print** TIFF are one source. To use a TIFF already on disk,
   supply its absolute `file://` URL.
2. Copy `projects/carina.toml` and change `[source]` (`name`, `url`, `page`, `credit`). Delete the jobs.
3. Make an overview with a coordinate grid labelled in master pixels:
   `nebula-foundry scout projects/new.toml`
4. Compose views with ungraded peeks. Peeks are fast, and each one reports how much of
   the frame falls outside the image or in black mosaic padding:
   `nebula-foundry peek projects/new.toml --center 21300 15800 --scale 18 --size 1080 1350`
5. Add `[[job]]` entries. Then tune presets with `--supersample 1 --review review/`.

### View geometry

| key | meaning |
|---|---|
| `center` | `[x, y]` in master pixels |
| `scale` | master pixels per output pixel. 1.0 is native detail. Above 1 the view is downsampled from more data, which is cleaner. Below 1 it is upsampled, so avoid that. |
| `rotate` | degrees **counter-clockwise**; −90 turns a landscape region into a portrait phone view |
| `kind` | `desktop` 3840×2160, `desktop-5k` 5120×2880, `ultrawide` 5120×2160, `phone` 1320×2868, `instagram` 1080×1350 |
| `size` | optional `[w, h]` override |
| `grade` | preset name; any grade key can also be set on the job itself |

The renderer rejects views with more than 0.05% padding or out-of-image area.

## What the pipeline does

All grading is done in float32 linear light, and colour work in OKLab/OKLCh, so hue stays
stable while lightness and chroma change.

1. **Extract.** The view is block-averaged from the master in linear light at 2× the output
   size (supersampled), then rotated with Lanczos if needed.
2. **Split stars from nebula.** A multi-scale morphological top-hat finds stars. Bright cores
   get larger masks sized by their area. The holes are filled by normalised convolution.
   The two layers always sum back to the original image (`starless + stars = image`), so
   splitting adds no artifacts; it only lets each layer be graded separately.
   In dense star fields, such as wide views where most pixels are stars, the starless layer
   is smoothed in proportion to how dense the stars are (`star_dense_*`). Without this,
   the dark gaps between stars turn into speckles once local contrast is applied.
3. **Denoise the nebula.** Starlet (à trous) wavelets with soft thresholds. The noise level
   is measured on the darkest star-free pixels. Luma is smoothed more in the shadows;
   chroma noise is smoothed more strongly.
4. **Local contrast.** Band-pass "structure" layers of the starless lightness, soft-limited.
   Because stars are removed first, this creates no halos around them.
5. **Tone.** Each crop gets auto levels: a percentile of the nebula maps to `black_level`
   and another to `white_level`, so the whole series has consistent depth. Then a filmic
   S-curve with a shoulder. Chroma scales with lightness.
6. **Colour.** Saturation and vibrance, cleaner shadows, hue bands, and split-tone tints
   for shadows and highlights. Then **gamut-relative chroma compression**: each pixel's
   chroma is soft-limited to `gamut_fill` (90%) of the sRGB boundary for its own hue and
   lightness. Colours stay vivid but never hit the gamut wall, where texture flattens
   into neon.
7. **Stars.** Gently shrunk, chroma boosted (jewel colours), added back in linear light.
8. **Finish.** Hue-safe gamut map with a highlight shoulder. Vignette, plus phone fades
   at the top and bottom so the clock and dock stay readable. Light sharpening.
9. **Encode.** For each image, the lowest JPEG quality from 82, 85, 88, 91 that reaches
   the target SSIMULACRA2 score of 82. It uses quality 91 if none of the four
   candidates reach the target, and quality 90 when the scorer is unavailable.
   JPEGs use 4:4:4 chroma and embed an sRGB profile and the configured EXIF credit.

## Grade presets

In the project file, `[grades.base]` applies to every view. A view's `grade = "name"`
layers that preset on top; presets can `inherit = "other"`. Kind-specific finishes,
such as the phone fades, come next, then any keys set on the job. Defaults and
one-line descriptions of every key are in `astrowall/grade.py` (`DEFAULTS`).

The keys that matter most:

| key | effect |
|---|---|
| `black_level`, `white_level` | where the nebula's darkest and brightest land (OKLab L). Raise `black_level` for airier images. |
| `black_percentile`, `white_percentile` | which nebula pixels define those points. Lower `white_percentile` if a giant star's glare is setting the white point. |
| `min_range` | stops flat, hazy crops from being over-stretched |
| `gamma`, `contrast`, `pivot` | midtone brightness and S-curve |
| `saturation`, `vibrance` | global chroma; vibrance boosts muted colours more than strong ones |
| `gamut_fill` | how close colours may get to the sRGB limit (0.9 = vivid but safe, 1 = off) |
| `hue_bands` | `[center°, width°, shift°, sat×, light×]`. OKLab hues: red 29, orange 58, yellow 110, green 142, cyan 195, azure 240, blue 264, violet 295, magenta 328. |
| `shadow_tint`, `highlight_tint` | OKLab `[a, b]` added in shadows and highlights (e.g. `[-0.004, -0.022]` = navy) |
| `glow` | bloom on bright nebulosity; keep low on views dominated by one bright star |
| `star_gain`, `star_shrink`, `star_saturation` | star layer brightness, size and colour |
| `structure` | `[[fine σ, coarse σ, amount], ...]` local-contrast bands, in output pixels |

**Carina palette.** One complementary pair runs through the series: azure (~240°) against
ember/copper (~55°), with crimson dust, navy blacks and jewel-coloured stars. Per-region
presets bend it. Regions that are already strongly coloured (forge, braid) push their
small complementary accent instead of their dominant hue.

## Layout

```
astrowall/
  source.py    download (resumable), TIFF -> memory-mapped .npy, padding mask, thumbnails
  geometry.py  supersampled extraction, rotation, padding checks
  color.py     sRGB <-> linear <-> OKLab, gamut mapping, gamut-relative chroma compression
  filters.py   blurs, unsharp mask, starlet transform
  stars.py     star mask, infill, star/nebula separation
  denoise.py   wavelet denoise in OKLab
  grade.py     the look (DEFAULTS documents every parameter)
  encode.py    perceptually-sized JPEG with ICC + EXIF credit
  render.py    project files, jobs, scout and peek
projects/      one TOML per source image
output/        renders (ignored by git)
```

## License and image credits

The software is available under the [MIT License](LICENSE). The Carina example
links to the source mosaic from NASA, STScI, and Caltech/IPAC. See the
[original release](https://science.nasa.gov/asset/roman/carina-nebula-complex/)
for the full credit.
