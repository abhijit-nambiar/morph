# Morph Local Demo Kit

A compact 4-photo demo album (~1.4 MB total) from two completely different lighting environments, pre-verified against Morph's scene grouping and reference fitting so a live local demo finishes in ~1–2 minutes on CPU.

## Folder layout

- `01-album-originals/` — select this folder in **choose album** (4 unedited JPEGs across 2 scenes)
- `02-edited-references/` — clearly labeled edited reference JPEGs to upload for each scene

## Step-by-step demo flow

1. Start Morph locally (`cd studio-web && npm run dev`) and open `http://127.0.0.1:5173`.
2. Click **open studio** → **choose album** → select `demo/01-album-originals/`.
3. Click **group album**. Morph groups the 4 photos into **2 scenes**:

| Scene | Photos in scene | Photo Morph asks you to edit | File to upload from `demo/02-edited-references/` | Look |
| --- | --- | --- | --- | --- |
| **Scene 01** (Neon Night Street) | `night-street-01.jpg`, `night-street-02.jpg` | `night-street-02.jpg` | `scene-01-upload-for-night-street-02.jpg` | Crisp cool moody neon editorial grade |
| **Scene 02** (Outdoor Portrait) | `outdoor-portrait-01.jpg`, `outdoor-portrait-02.jpg` | `outdoor-portrait-01.jpg` | `scene-02-upload-for-outdoor-portrait-01.jpg` | Warm golden-hour film portrait grade |

4. In **references**, upload the matching edited file for each scene (or just one scene to also demonstrate cross-scene / skipped-scene behavior) and click **confirm**.
5. Click **apply to album** (~17s on CPU).
6. In **review**, compare before/after on the non-reference photos (`night-street-01.jpg` and `outdoor-portrait-02.jpg`), open the **applied preset** panel (`.xmp`, `.cube`, `.json`), and export the full-resolution ZIP.

## Photo credits

All source photos are from Wikimedia Commons under **CC BY-SA 4.0**:
- `night-street-01.jpg` (`DFC 0505`) and `night-street-02.jpg` (`DFC 0506`) — PattayaPatrol, CC BY-SA 4.0.
- `outdoor-portrait-01.jpg` (`... 19.jpg`) and `outdoor-portrait-02.jpg` (`... 21.jpg`) — Mostafa Meraji (performer: Aydin Karbalaei, Alamut Mountains), CC BY-SA 4.0.
