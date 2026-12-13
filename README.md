# Counting objects with OpenCV

Two small Python pipelines count dark pips on a die and separated objects of a chosen color. I wanted to see how far simple image geometry could go before a counting task needed a trained model.

| Die face | Orange targets |
| --- | --- |
| ![Five pips detected on a rotated die](examples/dice-result.png) | ![Four orange objects isolated from blue and green distractors](examples/color-result.png) |
| [Input](examples/dice-input.png) · 5 expected, 5 found | [Input](examples/color-input.png) · 4 expected, 4 found |

## Results

A fresh run of [evaluate.py](evaluate.py) matched **17 of 17 synthetic counts**. The two example commands also reproduced the stored annotated images byte for byte.

| Test set | Cases | What varies |
| --- | ---: | --- |
| Die faces | 12 | One through six pips at 0° and 17°, with an illumination gradient and noise in the rotated cases |
| Colored objects | 5 | Orange, red, green, blue and an empty target class, with distractors and small specks |

The [per-case CSV](examples/results.csv) records expected and detected counts. A correct count alone cannot show whether each detected contour is correct. Real camera performance remains unmeasured.

## How it works

```mermaid
flowchart TD
    I["Still image"] --> M{"Counting mode"}
    M -->|"Dice"| D["Grayscale and Otsu threshold"]
    D --> F["Mask the die face and erode its border"]
    F --> P["Filter dark contours by area and circularity"]
    M -->|"Color"| H["HSV mask for the selected hue"]
    H --> A["Filter external contours by area"]
    P --> O["Print count and optionally draw contours"]
    A --> O
```

The die detector assumes one light face against a darker background. The color detector treats connected regions as single objects. Two touching orange discs can therefore count as one.

## Run locally

Tested with Python 3.14, OpenCV 4.13.0.92 (headless package) and NumPy 2.5.5 on a CPU. No camera, GPU or model weights are required.

```sh
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Then run from the project root.

```sh
python -m pip install -r requirements.txt
python count_objects.py dice examples/dice-input.png --out output/dice.png
python count_objects.py color examples/color-input.png --color orange --out output/color.png
python evaluate.py --out output/evaluation
```

The first two commands after installation print `5` and `4`. The evaluation returns a nonzero exit code on a count mismatch. Omit `--out` to print only the count. Color mode accepts `orange`, `red`, `green` and `blue`. Set `--min-area` in square pixels to reject small contours.

## What I learned

Eroding the face mask keeps the die edge out of the pip count. Color segmentation has a different failure mode. Increasing the area cutoff removes specks but cannot split touching objects.

- [TODO: Add a labeled camera set with shadows, reflections and touching objects. Report count error and contour-level precision and recall.]
- [TODO: Add a short GIF comparing the mask and final contours on a real scene.]

I rebuilt these two school exercises with newly written code and generated test images. [MIT license](LICENSE).
