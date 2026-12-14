# Conveyor Belt Counter

A real-time system that watches a conveyor belt through one camera and reports three numbers:

1. **How many objects have passed** a counting line
2. **The speed of each object**
3. **The speed of the belt itself**

It uses only classical computer vision (OpenCV + NumPy). There is no neural network, so it runs on a plain laptop CPU, which is the kind of hardware edge devices have.

## The set-up I recorded

- **Belt:** ruled A4 notebook sheets taped end to end, pulled by hand under a fixed phone camera (slightly off-angle, 478x850, about 30 fps).
- **Objects (8):** drawing compass, sketch pen, paint bottle, pencil, stapler, tape roll, wooden peg, small blue box.
- **Clips** (22 to 29 seconds each) built to test the hard cases from the brief:

| Clip | What it tests |
|---|---|
| `01_normal` | plain run, plus a hand placing an object |
| `02_touching` | objects that already touch when they appear |
| `03_uneven` | uneven spacing |
| `04_stop` | belt slowing and a full stop of several seconds |
| `05_light` | change in lighting |

## How it works

1. **Find objects by colour, not by a fixed background.** Every frame, the program learns the colour of the paper (the most common colour in the frame). Anything that differs in colour is an object. Shadows keep the paper colour, so they are ignored. Because the reference is relearned each frame, it follows slow light changes.
2. **Belt speed from optical flow.** Feature points on the paper texture are tracked from frame to frame (objects are masked out). The median movement is the belt speed. It is measured, not assumed, so it drops to about 0 when the belt stops, and the program shows **STOPPED**.
3. **Track every object.** Objects ride the belt, so each track is moved forward by the belt motion every frame. When two objects touch and merge into one blob, their tracks keep moving with the belt instead of being lost.
4. **Count once per object.** Each object ID is counted a single time when it crosses the line in the belt direction. This avoids double counts when the belt stops or jitters. An object that does not move with the belt (like a hand) is not counted.
5. **Speed in cm/s.** One A4 sheet lying on the belt is used for a 4-corner calibration (a homography). It converts pixels to centimetres on the belt plane, which also handles the off-angle view.
6. **Splitting objects that touch on arrival.** Coloured parts (pen, pencil) are separated from neutral parts (bottle, tape, metal) by colour, then a watershed grows the pieces back.

## Setup

Python 3 with two packages:

```
python -m pip install -r requirements.txt
```

## Run it

1. **Calibrate once** (click the 4 corners of one full A4 sheet: top-left, top-right, bottom-right, bottom-left; press `s` to save):
   ```
   python calibrate.py video/01_normal.mp4 --frame 346
   ```
2. **Run on a clip:**
   ```
   python belt_counter.py video/01_normal.mp4 --calib calib.json --out out_01.mp4 --csv log_01.csv --events ev_01.csv
   ```
   Useful options: `--line 0.35` (counting line position from the top), `--direction up|down|left|right`, `--show` (live window), and a camera number such as `0` instead of a file for a webcam.
3. **Output:** an annotated video (count, belt speed, RUNNING/STOPPED, FPS, a box and ID with the speed for every object), a per-frame CSV, and one CSV row for each counted object.

`check_video.py` is a small helper that checks the resolution, fps, brightness and sharpness of a clip.

## Results

I checked each output video by looking at the frames and writing down which objects really cross the yellow line (going up) and when.

| Clip | True count | System count | What happened |
|---|---|---|---|
| 01_normal | 3 | 3 | Correct. The hand placing the pencil was not counted. |
| 02_touching | 6 | 0 | **Fails.** The six objects start touching and stay one blob. |
| 03_uneven | 4 | 2 | Compass and box correct; peg and tape missed (they were merged with a neighbour). |
| 04_stop | 6 | 5 | The stops were handled with no double counts. One object missed (the pen was placed by hand already touching the pencil). |
| 05_light | 2 | 2 | Correct. I saw no failure from the light change. |

Overall: **12 of 21** crossings counted correctly. Clips without touching objects (01 and 05) were counted correctly. Where objects were already touching on arrival (02, 03, 04), the count was too low.

**Belt stop detection** matched the true stops in the clips (about 85 to 92 percent of frames agree), with a lag of about 0.1 to 0.2 seconds from the 5-frame stop rule. There were a few short false stops of 0.1 to 0.2 seconds, and a few wrong RUNNING/STOPPED moments around long stops.

**Speed on my laptop** (Intel i5-8350U, no GPU, including drawing and saving the video): about **9 to 14 FPS**.

Belt speed while moving was about 1 to 3 cm/s in my clips (the paper is pulled by hand, so it is not constant).

## Known limitations (honest list)

- **Touching objects that arrive already touching.** If objects are already merged the first time they are seen, the program cannot tell how many there are, and they are undercounted. Objects that touch *after* being seen separately are handled by the tracker. This is the biggest weakness.
- **Per-object speed is less reliable than belt speed.** For touching or hidden objects it is assumed equal to the belt speed, and the numbers in the events file can be inconsistent with the belt speed. Only the belt speed was checked against the video, and the calibration itself was not independently verified.
- **Short wrong moments in stop detection** (a false stop of about 0.1 to 0.2 seconds, and a late stop of up to about 0.9 seconds in one clip).
- **Objects placed by hand while the camera is running** can appear already touching another object and be missed.
- **Flat-belt assumption.** Tall objects are measured at their centre, which sits above the belt plane, so their speed is slightly off.
- The settings (colour threshold, minimum size, line position) were tuned on these five clips only.

## What I would do next

- Train a small detector (for example a nano YOLO model) on frames from the belt, using pasted-together images of overlapping objects as training data. A detector separates touching objects directly, which the colour method cannot.
- Use the object tracks to measure each object's speed over a longer time window and reject outliers.
- Smooth the belt speed so short flicker does not cause a wrong STOPPED label.

## Files

| File | What it is |
|---|---|
| `belt_counter.py` | main program |
| `calibrate.py` | 4-corner calibration (pixels to cm) |
| `check_video.py` | clip health check |
| `requirements.txt` | `opencv-python`, `numpy` |
| `calib.json` | my calibration |
| `out_*.mp4` | annotated demo outputs |
| `log_*.csv`, `ev_*.csv` | per-frame logs and per-count events |
