# Task 2: finding every item in one photo (classical CV only)

**Photo:** 5 red onions and 5 sweet potatoes on a pale cloth, with some items touching.
**Rule followed:** no YOLO, no pre-trained detector, no training data. Only OpenCV and NumPy.

## Result
`python find_items.py photo.jpg --names "onion,sweet potato" --out result.jpg`
found **5 onions and 5 sweet potatoes**, which matches the photo. The labelled picture is `result.jpg`.

## How it works (search, describe, decide)
1. **Search.** The cloth is pale and colourless, the vegetables are coloured. I blur the image and threshold the colour saturation (Otsu's automatic threshold), then clean the mask with morphology and fill holes.
2. **Split touching items.** Touching items form one blob, so I cut them in three steps:
   - Two touching items are usually divided by a thin dark seam. I drop the darkest pixels inside the mask, so every item becomes its own "core", then a watershed grows each core back to its full outline.
   - Two round items that touch pinch in the middle. A region that is much bigger than the others and not convex is cut at its neck (each pixel goes to the nearest body centre).
   - A very small piece sitting next to a bigger one is a fragment of it (for example a twisted sweet potato cut at a crease), so it is merged back.
3. **Describe.** Each region gets two numbers: colour (the LAB a* minus b* value: onions are magenta, sweet potatoes are brown) and elongation (long side divided by short side).
4. **Decide.** Two-group k-means on those numbers. The rounder group is called the first name, the more elongated group the second name. No labelled data and no training set.

It works on a photo reduced to 1000 pixels, uses no model, and runs in well under a second on a laptop CPU, so it is light enough for an edge device.

## Limits (honest list)
- Tuned and checked on this one photo. I did not test other photos.
- It needs a pale, plain background and two kinds of items in the photo, because the two-group split needs both. Giving it only one kind would split it into two false groups.
- Items must have some dark seam or neck between them. Items that touch along a long smooth side without any shadow may be merged.
- The boxes are slightly tight on a few sweet potato tails, because the seam cut removes dark pixels near the edges.
- The two groups are separated by colour and shape, not by recognising the vegetable. The names are given by me (the first name goes to the rounder group).

## Files
`find_items.py` (code), `photo.jpg` (input), `result.jpg` (output).
