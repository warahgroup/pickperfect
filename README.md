# PickPerfect

A free, open-source, fully offline photo culling tool for Windows. It goes through a shoot of RAW
files and sorts every photo into **Keep**, **Review** or **Reject**, with a plain-language reason.
It never deletes anything.

## Status

| What | State |
|---|---|
| RAW previews, blur / shake / focus / exposure checks, XMP ratings, folders mode with undo | done |
| Faces (RetinaFace + YuNet), closed eyes, eye focus; main subject when there is no face | done |
| Duplicates and bursts, best-of-group pick, "Keep best N" | done |
| Windows app, offline client gallery export | done |
| Teach me: learns your taste from past kept / rejected photos, and asks why for rejects it cannot explain | done |
| Arrange: camera clock fix, moments, people, story / time / best order, renaming, album picks, coverage check | done |
| Windows installer (.exe), built and self-tested on GitHub Actions | done |
| Benchmark on real shoots | next |

### Arrange

After a cull, **Arrange…** puts the chosen photos in order. Nothing is ever copied:

- **Camera clocks**: photos of the same moment from different cameras are matched, and each camera's clock
  difference is measured (you can correct it).
- **Moments**: the shoot is split where time jumps or the scene changes; names such as Haldi, Ceremony or
  Reception are guessed from the photos and can be changed.
- **People**: faces are grouped by person (most photographed first); you name the key people.
- **Order**: by time, story order, or best first inside each moment. New names like `Wedding_0001.CR3`
  (optionally keeping the camera's name at the end); .xmp sidecars follow their photo.
- **How**: rename in place, or move into a folder per moment (same drive, so instant and no extra space).
- **Album picks** (best N, every moment and key person included) and **people folders** are hard links in
  `PickPerfect links`: the same files under a second name, no extra space. On drives without hard links
  (FAT/exFAT) lists are written instead.
- **Coverage**: warns when a key person has no photo among the ones you keep.
- Every step is logged as it happens; **Put photos back** on the start screen undoes sorting and arranging.

### Teach me

1. Add folders of photos you kept and photos you rejected in past shoots.
2. PickPerfect explains each reject by itself when it can (blur, closed eyes, soft face, exposure, duplicate).
3. For rejects it cannot explain, it asks "Why did you reject this one?". Answer with a button
   (bad expression, looking away, bad pose, something blocking, framing, background, no moment) or in your own words.
4. Each reason becomes a check. In a normal cull there are no questions: photos that look like your rejects
   for a reason go to Review (or Reject, once it has seen 30+ examples and is very sure), with the reason shown.

## The app

Download `PickPerfect-Setup-x.y.z.exe` from the latest **Build Windows installer** run on GitHub
(Actions tab, artifact "PickPerfect-Setup"), run it, and open PickPerfect from the Start menu.

1. Drop a shoot folder on the window (or click **Choose folder…**).
2. Pick the type of shoot and how strict to be, then **Start culling**.
3. Go through **Keep / Review / Reject**. Change any decision with **P**, **R**, **X**; arrow keys move.
4. **Save ratings for Lightroom** writes XMP sidecars, or **Sort into folders** moves files into
   `1_Keep`, `2_Review`, `3_Reject` (nothing is deleted; `pickperfect undo <folder>` moves them back).

Windows shows "Windows protected your PC" for unsigned apps: click **More info → Run anyway**.

Run from source: `pip install -e . && python tools/fetch_models.py && pickperfect-app`.

## How it stays fast with 30 MB+ RAW files

Every camera RAW file contains a full-size JPEG preview. PickPerfect reads only that preview,
never the full RAW, and analyses it at 2048 px on the long side. Results are cached in
`<shoot>\.pickperfect\cache.db` and saved every 25 photos, so a run of 10,000+ photos can be stopped
and resumed, and a second run on the same folder is instant.

Supported: Canon CR2/CR3/CRW, Nikon NEF/NRW, Sony ARW/SRF/SR2, Fujifilm RAF, Olympus/OM ORF,
Panasonic RW2, Pentax PEF, DNG, Leica RWL, Samsung SRW, Sigma X3F, Hasselblad 3FR/FFF,
Phase One IIQ and more (anything LibRaw reads), plus JPEG, TIFF, PNG, HEIC (`pip install .[heic]`).
In RAW+JPEG shoots only the RAW is judged; the JPEG moves with it.

## What it checks (phase 1)

- **Focus / blur**: the frame is split into tiles and only the sharpest 10% are judged, so a
  blurry background (bokeh) does not count against a sharp subject. Sensor noise is estimated
  and removed from the measure, so a noisy high-ISO frame that missed focus does not look sharp.
- **Camera shake / motion blur**: shake smears edges in one direction; PickPerfect measures that
  and names the reason "motion blur / camera shake" instead of "out of focus".
- **Compared with the rest of the shoot**: a photo much softer than its siblings is flagged even
  if it would pass on its own.
- **Exposure**: blown highlights and very dark frames go to Review (RAW can often rescue them).

## Use (phase 1, command line)

```
pip install .
pickperfect scan "D:\Shoots\2026-12-20 Wedding" --shoot wedding
```

Options:

- `--shoot` wedding | event | sports | wildlife | landscape | general
- `--strictness` gentle | normal | strict
- `--output xmp` (default): writes star rating + colour label sidecars that Lightroom,
  Capture One, Bridge, darktable and digiKam read. Keep = 3 stars Green, Review = 2 stars Yellow,
  Reject = Rejected flag Red. Existing sidecars keep all your edits; only rating and label change.
- `--output folders`: moves photos (with their sidecars and JPEG twins) into `1_Keep`,
  `2_Review`, `3_Reject`. `pickperfect undo <folder>` puts everything back.
- `--output report`: only writes `.pickperfect\report.csv`.
- `--xmp-style darktable|both`, `--recursive`, `--workers N`

## Tests

```
pip install .[dev]
pytest
# optional, with a real RAW file:
set PICKPERFECT_SAMPLE_RAW=C:\path\to\photo.NEF
pytest
```

## Licence

Proprietary. Copyright (c) 2026 warahgroup. All rights reserved. See LICENSE and THIRD_PARTY_NOTICES.md.
