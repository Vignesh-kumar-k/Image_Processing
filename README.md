# Product Photo Checker

This tool does two things:

1. **Saves a photo** of a product together with details about it (what it is, which batch, which station).
2. **Checks the photo** and tells you if it **passes** or **fails**.

It works for any product.

## One-time setup

1. Install Python from python.org.
2. Open a terminal in this folder and run:

```
pip install opencv-python numpy
```

## Every time you use it

**Step 1: Save the photo**

Use a photo you already have:

```
python collector.py file my_photo.jpg --item-type bottle --batch-id b001 --station-id s1 --out data
```

Or save **all photos in a folder** at once (put photos of one product type in one folder):

```
python collector.py folder photos/bottle-1l --item-type bottle-1l --batch-id b003 --station-id s1 --out data
```

It tells you how many photos were saved. Don't run the same folder twice, or the photos will be saved twice.

Or take a new photo with the camera:

```
python collector.py camera --item-type bottle --batch-id b001 --station-id s1 --out data
```

It prints a file path, something like `data/3f9a...png`. Copy it.

**Step 2: Check the photo**

```
python inspector.py data/3f9a...png
```

## Reading the result

Look for the line that says `"verdict"`:

- `"pass"`: the photo looks good.
- `"fail"`: something is wrong. Look for the entries with `"passed": false` to see which check failed. For example, `sharpness` means the photo is blurry, and `brightness` means it is too dark or too bright. Retake the photo and try again.

## Rules for the three labels

`--item-type`, `--batch-id` and `--station-id` must use only **lowercase letters, numbers, `-` or `_`**, with **no spaces**.

- Good: `bottle`, `batch-12`, `station_1`
- Not allowed: `Bottle`, `batch 12`

## If something goes wrong

| Message | What to do |
|---|---|
| `must match ...` | A label has capital letters, spaces or symbols. Fix it and run again |
| `sha256 mismatch` | The photo was edited after saving. Take or save it again |
| `missing sidecar` | The matching `.json` file is not next to the photo. Keep both files together |
| `could not read from camera` | Check the camera is connected and not used by another program |

