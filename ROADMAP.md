# Holocube plan

Where the work on holocube and the magnetic tether stands, and what comes
next. The README says how to use what is built; this file is only the plan.

On 2026-12-26 the rest of the plan was built as far as it could be without
you, to be reviewed in one go. Whatever needs a choice, a number or a piece
of hardware from you is marked in the files with the words
`PLACEHOLDER(user)`. Searching for them finds every one:

```
git grep -n "PLACEHOLDER(user)"        (after the files are added to git)
findstr /s /n /c:"PLACEHOLDER(user)" *.py *.ini *.bat *.js *.html
```

## Waiting for you

The list of those marks, and of the choices that have no mark in a file.

### 1. The online ledger (put off on 2026-12-28, for when you are ready)

The upload step is built (`holocore/ledger_online.py`, "A copy of the
ledger online" in the README). It sends nothing until it is told where.

- [ ] Pick where it lives. The proposal was object storage with Object Lock
  (Backblaze B2 or Amazon S3). The other option was an append-only address
  on a Google account, which is `kind = http`.
- [ ] Make the bucket with Object Lock on, and a key for the rig that can
  only upload: no overwrite, no delete, no read. A second key that can read
  is for `check`, and stays off the rig.
- [ ] Copy `holocube_settings.example.ini` to `holocube_settings.ini` on the
  rig and fill in `[ledger]`: `kind`, `endpoint`, `region`, `bucket`,
  `lock_mode` and `lock_days` (now COMPLIANCE and 3650 days, which nobody
  can undo: try it first with a bucket to throw away and 1 day).
- [ ] Put the key on the rig as the environment variables
  `HOLOCUBE_LEDGER_KEY_ID` and `HOLOCUBE_LEDGER_KEY`, or in a key file that
  the settings name. Never in the settings file, which is stored with every
  run.
- [ ] `no_overwrite = yes` sends a header that Amazon S3 understands. If the
  service you pick answers it with an error, set it to `no`.
- [ ] Run something short, then `batch\ledger.bat`: the outbox should be
  empty and `receipts.jsonl` should have a line. Then
  `python -m holocore.ledger_online check` with the key that can read.
  Nothing of this has met a real service: it ran against stand-ins.
- [ ] Not built: public timestamping (OpenTimestamps) on top. Say if you
  still want it once the bucket is there. With Object Lock in COMPLIANCE
  mode the service's own time of receipt is already out of the lab's reach.

### 2. The settings of the rig

- [ ] `holocube_settings.example.ini`, section `[run]`: the camera, the
  viewport file, the DAQ config and the port of the multiplexer, the data
  folder, and the archive folder (a share that people can add to but not
  change). Once there is a `holocube_settings.ini`, the archive is on for
  every run unless someone gives `--archive none`.
- [ ] `batch\desk.bat` and `batch\desk_video.bat`: the viewport
  (`desk_viewport.config`) and the folder `desk_data` are my choices.
- [ ] `batch\rig.bat` only starts `run_gui.py`, which reads the settings
  file. Add flags there if the rig wants more.

### 3. The camera menu, with the camera

The menu and everything behind it ran with the synthetic fly. The part that
talks to the Blackfly (`SpinnakerNodes` in `holocore/camera_settings.py`)
ran against a stand-in for PySpin only.

- [ ] Start the window on the rig and open `camera`. Each setting that the
  camera has should be there with its range. If one is missing, its node has
  another name on your model: the names are in `SETTINGS` at the top of
  `holocore/camera_settings.py`, to compare with SpinView.
- [ ] Change the exposure, then the frame rate, between experiments, and see
  that the video goes on and that the heading is still tracked.
- [ ] Say if the region of the sensor and binning should be in the menu.
  They are left out because they change the size of the frames, which the
  rings and the display would have to follow.
- [ ] The values saved by the menu are set again whenever the camera starts.
  So what SpinView left on the camera no longer counts for those settings,
  once the menu was used.

### 4. The saccade experiment

- [ ] `magno_experiments/saccade_gain_build_exp.py` is an example. Yours to
  choose: the objects and which of them changes its gain, the gains, how
  long the change lasts and how long until the next saccade can set it off,
  and what sets it off (`by='velocity'`, `'wings'` or `'either'`) with its
  thresholds. On the one recording, the wings (12 degrees) fired 7 ms after
  the start of a saccade and found 27 of 34, the velocity (300 degrees a
  second) 17 ms and all 34, and either of them 9 ms and all 34.

### 5. Body and head from a pose model

`holocore/pose_tracker.py` and `--pose` are a skeleton that ran with a
stand-in for the model.

- [ ] The exported super_fly model, and the computer with the graphics card.
  First `python -m holocore.pose_tracker benchmark <model> fly.mp4`, which
  says how many frames a second it does there. That answers whether 120 a
  second is within reach.
- [ ] The names of the model's points for the two ends of the body and of
  the head (`POINTS` at the top of the file are guesses).
- [ ] Whether the heading of the model should be able to close the loop in
  place of the rings. Now it is only measured and stored.
- [ ] Then: a plot of the head angle in the window, next to the heading and
  L-R (not built: there is nothing real to plot yet).

### 6. The stimulus on a phone

A first version is built (`run_web.py`, `holocore/web.py`, the page in
`holocore/web_client`, "Stimulus on a phone or another device" in the
README). It was tested with a synthetic fly and a browser on this
computer, not with a phone. The marks are in `holocore/web.py`, in the
text of the settings file that it writes (`web.config`), and one in
`batch/phone.bat`.

- [ ] Try it on the phone: `batch\phone.bat`, then open the second address
  that it prints on the phone. Read the frame rate that the page shows.
  That number answers whether the browser of the phone gets 120 or 240 Hz.
- [x] The phone over USB: `batch\phone_usb.bat` (2026-12-29). The page came
  up on a phone at `http://localhost:8770/`. USB tethering needs a SIM card
  on that phone, and eduroam does not let two devices reach each other.
- [ ] That phone is not the folding one: it is 1080 by 2340 (model
  SM-S937U1), so the folded layout is stretched on it. Which phone goes on
  the rig, and for a flat one its lit size in mm and the distance of the
  fly (`[screen front]`).
- [x] The phone flipped between 60 and 120 frames a second (adaptive mode).
  Its minimum refresh rate was set to 120 over adb on 2026-12-29 and the
  screen then stayed at 120 (see the README for the command and its undo).
- [ ] Still to read on the page over USB: the "network ... ms there and
  back" line, and how many frames a run reports as late.
- [ ] Which network the phone and the computer share, if not USB: the lab
  network, the hotspot of Windows or of the phone (`[server]` in `web.config`,
  `holocore/web.py` line 100). Anybody on that network can open the page.
  Set `key` if that matters.
- [ ] The folded phone (built on 2026-12-28): a page now draws the two
  halves of `phone_viewport_alt.config`, the copy of 2024-10-31 from the
  older magnocube folder on Drive, and it is the first screen of a new
  `web.config` (`[screen fold]`, the mark is in the text that
  `holocore/web.py` writes). To check on the phone itself:
  - that the page is 1768 by 2208 in full screen with the phone unfolded
    and upright. The program prints a line if the shape is another;
  - that this is still how the phone is folded and where the fly is: a
    right angle, the fly in front of the middle of each half at half the
    width of one half. Drive has seven other phone layouts
    (`phone_viewport.config`, `_2`, `_ref`, `_ref2`, `_test`, `_2_old`,
    `_ideal`); I took the newest;
  - that the black square near the bottom of the right half is where the
    photodiode sits (the reference light `ind_1` of the file).
- [ ] Or one flat screen: `[screen front]` in `web.config`. The size of the
  lit part of the screen, how far the fly is from it, pan, tilt, and
  whether it is seen in a mirror. The numbers there now (150 x 68 mm at
  40 mm) are a guess, and the picture is stretched until they are measured.
- [ ] The corner and the size of the patch for the photodiode on a flat
  screen (`[patch]` in `web.config`).
- [ ] `?desync` (the browser's short way to the screen) is off since
  2026-12-29, because the page showed static with the phone upright. Whether
  it is worth having: with the photodiode, compare the delay with and
  without it, in the way the phone will sit on the rig.
- [ ] Measure the delay from a camera frame to light on the phone with the
  photodiode on the patch. Then decide about `predict` (`[display]`,
  `holocore/web.py` line 111): 0 as now, or the measured delay in seconds,
  which turns the stimulus ahead by the angular velocity.
- [ ] `linear` or `nearest` for `texture_filter`. Linear is what the rig
  does. On a screen with many more pixels than the pattern has columns it
  makes the edges of a bar soft over about one column.
- [ ] What `batch/phone.bat` starts when nothing is given (now every
  description in `web_experiments` and two of `past_experiments`, with no
  camera).
- [ ] **A preview and full screen from the computer** (built on
  2026-12-30; "A preview, and full screen from the computer" in the
  README). `p` at the prompt of `run_web.py` opens a page on this computer
  that draws what the phone is told to show; `full` opens the page on the
  phone over USB and taps it into full screen. To check on the phone:
  `full` itself (only a stand-in for `adb` was used here). Not built: the
  preview inside the window of `run_gui.py`, and a preview that shows the
  frames the phone really drew (the page reports them every 12 frames, so
  it would lag by about 0.1 s).
- [ ] **What the fly sees** (built on 2026-12-31): the stimulus from where
  the fly is, as a map of all directions or as a fisheye, with the zones
  that both eyes and neither eye see. In the window of `run_gui.py`
  (`what the fly sees` in the display menu, also in playback) and in the
  preview of the phone page (`v`, `p fly`). The outlines of the eyes are
  measured since 2026-12-31: drawn around the optical axes of the
  ommatidia (`mi1_visual_data.csv` of flywire-tools), kept in
  `holocore/eye_field.npz` and made with `python -m holocore.eyes
  AXES.csv`, with the two eyes as mirror images of each other and the
  outline smoothed over 8 degrees (`--each-eye` and `--smooth` change
  that). To decide: the margin past the outermost axes (2.5 degrees,
  about half the angle between neighbours) is a first choice, and up and
  ahead are those of the table of axes,
  which may not be how the head is held in flight. The older outlines from
  a few angles are `shape = simple`. To check on the rig: that
  the surround is lined up with the video, since where the fly faces is
  taken from that. Not built: a picture through the ommatidia (one sample
  for each, with its acceptance angle), the angles of the rig window in a
  settings file, and a film of the panel saved with a recording.
- [x] **Playing a run on the phone back** (built on 2026-12-31):
  `python run_web.py --play FILE_web.h5`, or `batch\play.bat` with such a
  file, opens the preview page on the frames that the page of the run
  reported: the screen, or what the fly saw of it as a map or a fisheye,
  with a band to move through the tests. Not built: the video of the fly
  and the heading plots next to it, for runs with a camera.
- [ ] **Receptive fields with gratings: a subspace** (built on
  2027-01-01, for the phone): a stimulus of the kind `sphere`, a sine
  grating painted by the direction from the fly so that a cycle is as
  many degrees everywhere, and `subspace` in a test, which shows another
  grating of a set every few frames in a random order from a seed
  (`build.subspace`, after Ringach, Sapiro and Shapley 1997; the set is
  a square grid of frequencies that fit a window, at right angles over
  it). `web_experiments/subspace_gratings.json` is the experiment: 224
  gratings up to 0.2 cycles a degree, 50 times each in about 3 minutes.
  The builder has the boxes for both, and `try` shows it. The frames in
  the data file say which grating each showed; "Receptive fields with
  gratings" in the README has the few lines that work the field out.
  To do, on the phone: look at it, and check with the photodiode that
  the patch turns with every grating at 120 Hz. To decide: the window
  (30 degrees) and the highest frequency (0.2) for the cells in
  question, and `hold` for the recording (2 frames suits
  electrophysiology; imaging needs as long as one of its samples). Not
  built: the sphere in the window of the rig (a script with one says so
  when it is loaded), and a function that takes a recording and gives
  the fields.
- [ ] **Trying an experiment for the phone, without the phone** (built on
  2026-12-31): with `phone` as the set of devices, `try` in the builder
  window runs `python run_web.py description.json --try`. The browser of
  this computer opens the preview (the picture that the phone is told to
  show; `v` for what the fly sees of it), the experiment waits for it and
  runs in it, and a small window has what the program says with buttons to
  run it again, stop it and open more previews. Nothing is stored. Checked
  with a headless browser as the preview and the builder driven by a
  script. To check by hand: press `try` once on the real desktop, since
  the step that opens your own browser was not run in the tests (it is the
  same call as `p`).
- [ ] **Which colours a screen uses** (built on 2026-12-31): `channels`
  and `ref_channels` under `[screen]` of a viewport config file for the
  window of the rig; `channels` and `patch_channels` under a `[screen ...]`
  of `web.config`, or `ch` at the prompt, for the page. Stored with every
  run. Since 2027-01-01 the preview of the page has a `colours` menu with
  a tick for each of red, green and blue (the stimulus, and the patch),
  and a button that writes the choice into `web.config`. To do: look at
  it on the projector and on the phone. Not built: a choice for one
  experiment or one stimulus (a description still says its colours as gray
  values), and an entry in the display menu of `run_gui.py`.
- [ ] **The brightness of the phone screen** (built on 2026-12-30, after
  the fold looked lighter and the slanted parts dimmer): the page can dim
  a band along the crease and even out the falloff with the slant ("The
  brightness of the screen" in the README; `skew_power`, `skew_angle`,
  `crease_depth`, `crease_width`, `crease_at` under a screen in
  `web.config`, or typed as `s ...` and `c ...` while the program runs).
  A screen without the lines is left as it is. The folded phone has the
  numbers that looked right on it on 2026-12-30 (`s 1.5`, then
  `c 0.3 0.013 0.5`), in `web.config` and in the settings that
  `holocore/web.py` writes. `PLACEHOLDER(user)` there: a check of them with
  a camera at a fixed exposure or a light meter where the fly is. Open:
  - with these numbers the corners are raised to 2.9 times their light, so
    values above 159 run into white there: for experiments with white bars
    or gratings, `skew_angle = 70` or stimuli kept out of the corners;
  - the real curve of the screen against the slant, measured, in place of
    the cosine to a power (a table of angles and brightness would be a
    small change);
  - whether the spot lattice should leave out the places on the fold
    (azimuth 0) for the lowest contrasts, where the correction and the
    contrast are of the same size, or mark them in the analysis;
  - light of one half reflected in the other, which no correction of a
    place can remove.

### 7. Choices that have no mark in a file

- [ ] The wing options (`wing angles about the hinges`, the range of the L-R
  plot) are a tick box under the sliders and a line in the config. Should
  they move into the `display` menu as a group of their own?
- [ ] `get_background` is still there. The window draws the surround from
  the viewports already, so it can go once nothing of yours uses it.
- [ ] None of this work is committed to git. It waits for your review.

### 8. The blurred edge recordings of 2025

On 2026-12-28 `holocore.old_recordings` made a playback file for 62 of the
65 recordings in `postdoc\blurred_edge` (45 whole experiments of 24 tests,
17 that were stopped early), in a folder `playback` in each of the two
experiment folders. The recordings themselves were only read. What it found
that needs your eye:

- [ ] The stimulus loop ran at 60 steps a second, though the scripts set
  `hc.scheduler.freq = 120`. So a test of `DURATION = 10` took 20.3 s and
  the edge turned at 67.5 degrees a second, half of `SPEED`. The playback
  shows it that way, as the stored times say. Is that what was on the rig?
  (`PLACEHOLDER(user)` in the two scripts in `magno_experiments`.)
- [ ] The camera was asked for 200 frames a second and the videos hold 66
  (29 of the 45 whole experiments) to 165 in a second of real time. Worth
  finding the reason on the rig before the next recordings (the exposure
  time, or the loop that takes the frames).
- [ ] The layout of the screens is taken from `viewport_01_06_2025.config`
  on your Drive, by its date. Is it the one that was on the rig?
- [ ] In 20 of the 45 whole experiments the stored headings of some tests
  are not the ones measured in the video now (321 of the 1080 tests; in 10
  experiments nearly every test). Often the first test fits and the later
  ones do not, which is what a ring or threshold changed after the start
  would give. In those tests the video is placed by the clock, good to about
  0.1 s in place of 0.01 s. Each file lists them (`doubtful_tests`). The
  settings that were really used could be looked for by fitting them. Not
  built.
- Not made: `CL 2025_02_07_13_48_24` and `CL 2025_05_21_10_11_52` (3 s and
  8 s long; their videos have a name one second later, so they are not
  found), and `OL 2025_02_27_15_55_20` (its data file is cut off at 96
  bytes).

### 9. The blurred edge recordings of 2026

On 2026-12-28 the five folders `blurred_edge_blur_exp`,
`blurred_edge_blur_mseq_exp`, `blurred_edge_speed_CL_exp`,
`blurred_edge_speed_OL_exp` and `blurred_edge_speed_exp` were copied from
your Drive into `postdoc\blurred_edge`: all 88 data files and the four
scripts. The videos came from `blurred_edge_exps.zip`, which you downloaded
into that folder (it is still there, 3.2 GB): each `.mp4` was put next to
its `.h5`, and no file that was there was changed.

Playback files are made for 85 of the 88 recordings (26 `blur`, 20
`blur_mseq`, 17 `speed_CL`, 22 `speed_OL`). None has a `CHECK` line. In 84
the headings that the stimulus got are one frame behind the newest frame,
about 11 ms. Every file finds the order of its tests and draws its
stimulus, and in three `blur_mseq` files that were looked at the reference
light follows the stored sequence frame by frame.

- [ ] **One video is missing**: `2026_09_08_14_50_08.mp4` of
  `blurred_edge_speed_exp` (92 MB). It is not in the zip file, and the
  Drive connector does not pass a file over 10 MB. Put it next to its `.h5`
  and run, on one line:

      batch\old_recordings.bat "C:\Users\johnp\Desktop\postdoc\blurred_edge\blurred_edge_speed_exp" --viewport "C:\Users\johnp\Desktop\postdoc\blurred_edge\blurred_edge_blur_exp\playback\viewport_11_16_2026.config"

  Its data file was tried with a stand-in video and made-up headings: it
  finds the order of its 40 tests and draws its stimulus.
- [ ] In five recordings the headings measured from the video now are 1.5
  to 4 degrees from the stored ones, to either side, after the steady
  difference (1 to 8 degrees) is taken off: `blur 2026_07_23_14_41_03` and
  the four of 2026-10-26 from 17:38 to 17:50 (one of each script). In the
  other 80 it is 0.2 degrees in the usual recording and 1.2 at most. So the
  ring or the thresholds on those days were not the stored ones. The frames
  are still placed by their stored times, and no other number of frames
  behind fits better. The line of the measured heading in the playback is
  that much off there.
- [ ] `blur 2026_07_23_14_41_03` is the odd one: its video has no frames
  after the record (the others have about 90 more at the end), and its
  headings are 3 frames behind the newest frame. Its stimulus loop ran at
  39 steps a second with the camera at 118, so that is one step of the
  loop.
- [ ] **The speed scripts turn the edge the same way in every test.** They
  have `oris = np.arange(num_frames) * direction * velo / freq` with
  `velo = direction * speed`, so the direction cancels. The stored `velo`
  has both signs, the stimulus had one. The three scripts in
  `magno_experiments` keep it (they have to draw what was shown) and say so
  at the top (`PLACEHOLDER(user)`). Any analysis by the sign of `velo` in
  these 41 recordings is affected.
- [ ] The stimulus loop ran at 125 steps a second in most recordings (a test
  takes 9.98 s). In four whole experiments it was slow, so the tests were
  long and the edge slow by the same factor: `blur 2026_07_23_14_41_03`
  (39 a second, 32 s a test), `blur_mseq 2026_09_15_11_30_36`,
  `speed_OL 2026_09_17_11_22_37` and `speed_OL 2026_09_28_16_37_00` (59 a
  second, 20 s a test).
- [ ] The camera was asked for 522 frames a second and gave 77 to 91 (118
  in the recording of July).
- [ ] The layout is `viewport.config` from your Drive as it was on
  2026-11-16 (stored as `viewport_11_16_2026.config`). The recordings start
  in July: was it the same then?
- [ ] `blurred_edge_speed_exp` has one recording and no script, only a
  compiled file. That file shows the speed script with `rot_gain` 0 and -1
  (40 tests), and `magno_experiments/blurred_edge_speed_exp.py` is that.
- [ ] In 13 recordings, those five among them, the stored headings are a
  steady 1 to 8 degrees from the ones measured now, so the ring settings
  were not the stored ones (as in 2025). With stored frame times this does
  no harm.
- Not made: `blur 2026_11_30_15_25_41` and `speed_CL 2026_11_02_17_10_39`
  (no headings: stopped before the first test stored any).

### 10. The spot lattice, for receptive fields (LC11)

Built on 2026-12-28: a spot that the fly sees as a circle of 8 degrees, a
hexagonal lattice of places, and a jitter from an m-sequence that sets the
position or the velocity of the spot ("A spot at the places of a lattice"
in the README). The builder window has forms for all three.
`magno_experiments/spot_lattice_exp.py` and its description
`spot_lattice.json` are a first version: 84 places, 8.5 s at each, about
13 minutes with the rests.

- [ ] **The numbers are first guesses** (`PLACEHOLDER(user)` at the top of
  the script): a speed of 40 degrees a second on each axis, a new velocity
  every 2 frames, 511 steps. That takes the spot up to 8.3 degrees from its
  node. A longer hold gives motion that lasts longer and takes the spot
  further: a hold of 4 frames at the same speed reaches 17 degrees, into
  the neighbouring nodes. A shorter sequence (a power of 7) reaches half as
  far. Open the description with `batch\build.bat
  magno_experiments\spot_lattice.json` to try numbers: the form says how
  far the spot goes.
- [ ] With 2 levels the spot always moves, and always along a diagonal
  (both axes change together). With 3 levels it also moves along one axis
  or stands still, in 242 or 728 steps. Which do you want?
- [ ] The lattice covers all azimuths and the elevations of the walls less
  8 degrees. For one eye, or for where the microscope looks, give it the
  ranges. On a sphere the nodes cannot all be 16 degrees apart: here they
  are 13.9 to 16.1 from their nearest neighbour.
- [ ] A black spot on a white background, with 1 s of white between the
  tests. The window is gray before and after the experiment.
- [ ] **Which rig?** The script is a magnetic tether experiment: it reads
  the camera, and with an open gain the spot turns with the fly to stay at
  its place on the eye, as far as the tracking keeps up. For a fly that is
  held under a microscope it runs with `--camera dummy`, but nothing
  tells the microscope when a test starts. The reference lights could (a
  flash at the start of each test), or the DAQ. Say which, and I add it.
- [ ] On the rig: check where azimuth 0, elevation 0 puts the spot (the
  same question as for a bar), and that the window draws as many frames a
  second as `--freq` says, as a step of the jitter is taken on every frame
  that is drawn. On this desk it drew 33 to 57 of 120, so here the spot is
  that much slower.
- [ ] Seen while testing, in what was there before: the filter that smooths
  the heading starts afresh with every test, and once its first value was
  80 degrees off. The spot is put by the measured heading on that frame.
  Whether a stimulus can jump on the first frames of a test for this reason
  is worth a look with a real fly.
- The page for the phone draws the spot since 2026-12-29 (in a browser on
  this computer; not tried on the phone).
- [ ] **A version for the phone** (2026-12-30):
  `web_experiments/spot_lattice_phone.json`. Dark spots of 8 degrees on
  mid gray at 5 Weber contrasts on a logarithmic scale (-1/2 to -1/32, for
  the limit of the response of LC11 to low contrasts), 70 places on the two
  halves of the folded phone, 126 frames a test (1.05 s at 120 frames a
  second), 350 tests, about 12 minutes. `PLACEHOLDER(user)` in its
  "about": **the values assume a screen that follows the sRGB curve, and
  the phone has not been measured**. With a photometer: the luminance of
  the values 98, 119, 128, 132, 134 and 136. The lowest contrast is 2
  values below the background; one value is 1.7 %. Also the rest of 1 s,
  the speed and hold of the jitter and the ranges of the lattice are first
  choices. Checked on the page in a browser on this computer and in the
  window; not tried on the phone.
- [ ] **Bright spots next to the dark ones** (2027-01-01):
  `web_experiments/spot_lattice_phone_on_off.json`, for cells that answer
  to both signs of contrast (T3): the five dark spots and five bright ones
  at +1/2 to +1/32 (values 164, 151, 144, 140, 138 on 136), 700 tests,
  about 24 minutes. To decide: which contrasts to keep (the two of 1/2
  alone take about 5 minutes). The same `PLACEHOLDER(user)` for the
  luminances. Checked in the builder and its `try` in a browser on this
  computer; not tried on the phone.

### 11. The past experiments, as descriptions

Built on 2026-12-29, from the scripts in `exps`, `exps\old` and
`phone_exps` of the blurred edge folder: `past_experiments/` has a
description (`.json`) of every one of the 55 experiments in them, notes
for each (`.notes.txt`), and an index (`README.md`). `holocore.build`, the
builder window and the page for the phone learned what they needed for
this: the connected devices (camera, wings, DAQ, reference light, odor
valves, wingbeat analyzer, keys) with sets for each rig, waves, steps and
walks from m-sequences, lights and backgrounds that flicker by the frame,
blur and contrast for a test, flight through dots along any direction,
paths and tracks for a spot, grating patches, edges, masks, pictures,
tests without an end, anchors, groups of tests and a choice of stimulus
("Writing an experiment" in the README).

Every description makes a script, and every script was loaded and started
in a window with a synthetic fly. None was run on a rig, and no device
but the display was there: the DAQ, the valves, the wingbeat analyzer and
the keys ran as dummies or not at all.

- [ ] **The sets of devices** (`PRESETS` in `holocore/build.py`, the
  `PLACEHOLDER(user)` there): magnocube is the camera alone; phone is no
  camera, the DAQ and a reference light; rigid tether is no camera and the
  wingbeat analyzer. Say what each rig really has. The camera of the
  phone rig for the wingbeats is a tick box away
  (`camera` and `wings`), but the page cannot steer by the wingbeat yet.
- [ ] **Read the notes before running one for data.** Each has six parts:
  the old file, the frame rate it assumes and the number of tests, what is
  exact, what is only close, what is missing, and what looked like a
  mistake in the old script.
- [ ] **Two of the closed loop translation scripts did not do what their
  names say** (`thrust_yaw_closed`, `flow_6_degrees`; both were `.pyx`
  files that the scheduler did not load). As read from the code: the
  "closed" tests flew along a direction that was fixed in the arena, and
  the "open" tests turned the world against the fly, which is a gain of
  -2. The descriptions are of what the names say. If recordings of these
  exist, read them the other way; if you want the old behaviour, say so.
  The other three (`trans_along_azimuth`, `optic_flow_4_kinds`,
  `optic_flow_velocity_tuning`) move the dots as the old scripts do: the
  step of every frame was compared and is the same.
- [ ] **Frame rates.** Old scripts count in frames. The descriptions are
  in seconds, worked out for the rate that each script names or assumes
  (part 2 of the notes). A wave of the kind `steps`, a jitter and a
  sequence still go by the frame, so they depend on `--freq`.
- [ ] **Units of a thrust**: distance a frame, as in the old scripts, and
  not a second. At another frame rate the flight is faster or slower.
  Say if it should be a second.
- [ ] `mseq_test_phone` keeps the camera on, as the old script records
  the video. The set `phone` has no camera. Which is right for that rig?
- [ ] The wingbeat analyzer: the sign and the scale of its left less right
  signal (`wingbeat` in a motion, `scale` of the device) were taken from
  the old scripts and never tried with the arduino. `--arduino COM4`
  reads it; `holocore/arduino.py` had a line that python 3 refuses, which
  is mended, untested.
- [ ] Three old stimuli were called `light`. That is a key of a test now
  (the reference light), so in `bar`, `gain` and `microsaccade` the
  stimulus is called `bright`, and its data `bright_...`.
- [ ] Not put in: the data folder of the old scripts (`folder`, some were
  absolute paths on H:), and `male`, which the old scripts read from the
  camera window (`keep` stores such a thing if you type it in).
- [ ] Pictures: five descriptions name picture files that are not in the
  repository (the index says which). Where the old script went through
  the files of a folder, the description takes one by its place in the
  order of the names (`index`).
- [ ] Dots are drawn at the size that a script asks for now. Before,
  every dot was 2 pixels whatever `pt_size` said (`holocore/stimuli.py`).
  A script that says nothing still gets 2. A script that asks for another
  size, as the flow scripts do (4 or 5), now gets it and looks different
  from before.

What a description still cannot say, so that the notes list it as close
or missing. Each could be added:

- one argument of a stimulus or of its pattern that varies between tests
  (the contrast or the wavelength of a patch, the temporal frequency of
  a grating): the stimulus is written out once for each value, with
  `choose`;
- a patch that stands still and then drifts; a stimulus that flickers;
  a flat bar (it is a piece of a cylinder here); a bar of stripes;
- more than one reference light in a test; a pattern with rows (the ticks
  of a crosshair);
- one stimulus for each picture file of a folder; a blur in columns in
  place of degrees;
- the order of the loops (`choose` is always the outermost; groups keep
  an old order where it matters);
- a rest that depends on the test before it; new places for the dots in
  every test; a value of `data` that follows a choice;
- a direction of flight that is fixed in the arena however the fly stood
  at the start (`relative` false keeps the heading at the start of the
  test);
- the key bindings of the old flow scripts (shift ctrl up and down).

### 12. Jamie's newer holocube code (merged on 2026-12-30)

The 11 commits that Jamie's repository had after the copy this work began
from (up to `c138e06`) are merged in: shared shader programs, a point size
that works, a scheduler that the drawing of the window can drive, colour
sequences for the timing dots, the firefly experiment and several fixes.
The work lives in your magnocube repository, branch `holocube-integration`;
your account cannot write to Jamie's.

- [ ] **`holocore/launch.py` is a stand-in** (`PLACEHOLDER(user)` at its
  top). Jamie's `run.py` imports that module and it was never added to
  the repository, so `run.py` could not start. The stand-in holds the
  start-up that `run.py` had before. Ask Jamie for the real file.
- [ ] **Points are 2 pixels unless a size is given**, as they were always
  drawn before; in Jamie's code the default is now 1. Say which you want.
- [ ] **The reference light that counts the test number** keeps the
  pattern of the recordings so far (`build.number_flashes`). Jamie's
  `tools.test_num_flash` now takes its arguments the other way round,
  gives colours from 0 to 1 and no longer marks the start and end.
- [ ] **Three fixes to Jamie's code, to pass on:** `tools.test_bin_flash`
  returned two names that did not exist; `tools.mseq` with `whichSeq=None`
  called `np.rand`; `print_keypress_actions` of the control window failed
  on formatting a function.
- [ ] **Tell Jamie about this branch.** The control window there has a new,
  empty `attach_camera`, which is heading where the camera work here
  already is.
- [ ] **magno_tracker can now import this code.** `pyproject.toml` makes
  `holocore` installable without the rig (README, "Using the code from an
  analysis"). The name `holocore` and version 0.1.0 are first choices
  (`PLACEHOLDER(user)` in `pyproject.toml`).
- [ ] **magno_tracker is changed to match, and not committed** (2026-12-30,
  in your copy at `Desktop\postdoc\magno_tracker`, next to your own
  changes there): `TrackingVideo.ring_gui` imports
  `holocore.camera.Camera`, and `pyproject.toml` has the extras `holocore`
  and `rig`. They are extras and not required, because holocore needs
  Python 3.10 and magno_tracker allows 3.9: move the line into
  `dependencies` to require it. Look the changes over and commit them.
- Not taken up: Jamie's draw-driven scheduler (`draw_driven=True`) is
  there and only `run.py` uses it. `run_magno.py` already sets and draws
  each frame in one step, which comes to the same.

## On the rig, with a fly

None of this can be done at a desk.

- [ ] The reference lights ("Reference lights" in the README). They are
  drawn now: a viewport with `projection = ref`, like `ind_1` of the rig,
  shows one square for each light, and `hc.window.set_ref` sets its color.
  It was checked by reading back the pixels of the window. Look at the
  light on the projector with the layout of the rig, and read it with the
  photodiode during `blurred_edge_blur_mseq_exp`. If a line at the start
  says that the graphics card draws a light of at most so many pixels, the
  light does not fill its viewport.
- [ ] Check where `center` and `start` put a bar (see "Writing an
  experiment" in the README), and try a dot field with `thrust`: both were
  only run with the dummy camera.
- [ ] Wing tracking (see "Wing strokes and saccades" in the README). It was
  only run on a recording and on a synthetic fly.
  - Set `wing r` so that the ring crosses both strokes, and see that the
    two lines sit on the front edges.
  - Left and right: see that L-R goes up as the heading in the data goes
    down. If the optics mirror the picture they are swapped.
  - Record a few minutes with `exp.record('wing_left', 'wing_right')` and
    compare `build.saccade(by='wings')` with `by='velocity'`: how long after
    the start of a saccade each fires, how many each finds, and how many
    false ones. Then pick the thresholds (300 degrees a second and 12
    degrees are guesses from one recording).
  - Exposure: at 200 frames a second the heading has a ripple of 53 to 56
    Hz, which is the wingbeat aliased (254 Hz most likely, 146 Hz fits
    too). To know which, set the frame rate to 210 in the `camera` menu and
    record a minute: the ripple moves to 44 Hz for 254 and to 64 Hz for 146.
    Then try an exposure of a whole wingbeat (4 to 5 ms), which may blur it
    away.
- [ ] The phone on the rig, in closed loop with a real fly and the real
  camera. `run_web.py` has only run with `--camera dummy-saccades`.
- [ ] The delay to the phone over the network that is used, from the
  numbers that the program prints after a run (time there and back, age
  of the heading when a frame was drawn, late frames).
- [ ] The photodiode on the patch, against the `flashes` and the frames of
  the page in the data file. This gives the time from a frame being drawn
  to the light changing, which the page cannot know.
- [ ] Two phones as two screens of one experiment (`?screen=name`).
- [ ] The GPU path (cupy) of the tracking has not run at all.
- [ ] The display of `run_magno.py` without `run_gui.py` got the hinge
  markers and wing lines, but was only started, not driven through a test.

## Not built, and why

- A preview of the stimulus inside the builder window, drawn by the
  playback engine. `try` runs it in a window of its own instead (for the
  phone: in the browser), which does the job. Say if the preview is worth
  it.
- A ring for the wings that follows the fly, and a smoothed pivot for the
  center of mass. On the one recording they found no more saccades than the
  angles about the center of the ring (see below), so they wait for a
  reason.
- Public timestamping of the ledger (see 1).
- The phone as one more viewport of `run_gui.py`, so that one program
  drives the projector and the phone together. `run_web.py` is a program
  of its own: it needs no window and no pyglet, and it left the files of
  the window alone while they were being changed. Joining them is the
  next step if the phone is used with the window.
- Stimuli of your own kinds, sprites and movies on the phone. They are
  made of pyglet objects, and each would need its own drawing code in the
  page.
- On the phone: steering by the wingbeat analyzer, the arrow keys, tests
  without an end, and a DAQ output that follows a sequence frame by frame
  (the page draws the frames, and the DAQ is on the computer).
- https. A page over http cannot keep the screen of a phone awake or use
  some newer browser features. It needs a certificate that the phone
  trusts, which is a choice about the lab network.
- Sending the stimulus as a video stream (what an extended display does).
  It would bring back the delay and the frame rate limit of the stream,
  which drawing on the phone avoids.
- The plot of the head angle (see 5).

## What was found about the wings (2026-12-26)

Kept here because it decides what to try on the rig.

- **The times below are too short by a fifth.** They were worked out as if
  the one recording (`2025_02_03_15_09_58`, the same as `test.mp4`) had 200
  frames a second, which is what its file says. Lining its video up with
  the stored times (2026-12-27) gives 165 frames in a second of real time.
  So a frame is 6 ms and not 5, "10 ms sooner" is about 12 ms, and the
  velocities of 300 and 200 degrees a second were about 250 and 165. The
  counts of saccades and the degrees of the wings stay as they are.
- A wider ring for the wings (`wing_thickness`, 9 pixels as before) was
  tried on three recordings at 5 to 40 pixels: both wings were found in the
  same share of frames (97 to 98%), the frame to frame scatter of left less
  right fell by 2 to 4% from 9 to 40 pixels, and the saccade trigger did no
  better (worse at 25 and 40 in one recording). It takes 1 ms a frame at 40
  pixels in place of 0.5. Not tried on a recording at 60 to 120 frames a
  second with the wings blurred, where it may matter more.
- `wing_left` and `wing_right` are angles about the center of the wing ring.
  With the tick box `wing angles about the hinges` (`wing_about_hinges` in
  the config) they are angles about the hinge markers, which are dragged in
  the subjective view and counted from the center of mass. Each data file
  says which it holds. The center stays the one in use: about the hinges no
  more saccades were found in the one recording.
- The ring is around the center of the frame. In the one recording the fly
  turned about a point 14 pixels from it, with its center of mass 55 pixels
  behind that point. A ring that follows the fly found no more saccades (15
  of 34 against 18, measured from the mean of the last second).
- The center of mass is used as measured in each frame, with no filter
  (only the heading has a Kalman filter). It jumps by about 3 pixels from
  frame to frame. A filter on it made the wing trigger no better, because
  the center of mass swings around the pivot in a saccade and the filter
  trails behind. Smoothing the pivot and turning the offset of the center of
  mass by the heading found 27 of 34 saccades in place of 24, as many as the
  angles about the center. Not built: it needs that offset learned for each
  fly.
- The wings do not lead the body. Left less right and the angular velocity
  both leave their baseline within one frame (5 ms) of the start of a
  saccade. A trigger on the wings at 12 degrees fires about 10 ms sooner
  than one on the velocity at 300 degrees a second, but no sooner than the
  velocity at 200, and misses a fifth of the saccades.
- After a saccade left less right settles on the other side of where it
  went in the turn, by 0.1 degrees for every degree turned, and most of
  that is still there a second later. It is the same for turns to the left
  (18) and to the right (16): quiet left less right goes with where the fly
  points. Is it the fly (holding against the magnet, or against something it
  sees) or the lighting? A recording with the light from the other side, or
  one in which the fly covers the whole circle, would tell: this one only
  covers headings 22 to 165.
- `build.saccade(by='wings')` measures from the mean of the last quarter
  second because of that. About the center, 11 degrees gave one false alarm
  in 10 s and found 27 of 34 saccades, 8.5 gave one in 2 s and found 32.

## The plan, by number

0. **Speed and tracking.** The heading tracking runs on the CPU. A skeleton
   is there for body and head from the super_fly DeepLabCut model through
   DeepLabCut-live, in a thread of its own (`--pose`, signals `head_angle`
   and `pose_heading`). It waits for the model (see 5 above).
1. **One window.** Built: `run_gui.py`, with the objective and subjective
   views, the stimulus around the video as a cube or a ring, the heading
   plots (horizontal or vertical, fixed or relative axis, 0 to 360 or
   unwrapped), the ring histogram of the heading, the `display` menu and
   the `camera` menu (exposure, frame rate, gain, gamma, black level; saved,
   set again at the start, and stored with every run). Options are
   remembered and can be set from an experiment. With `--wings` it shows the
   wing edges and the plots of L-R and L+R. A video file can play at its own
   frame rate (`--video-rate own`). Not yet: the head angle.
2. **Playback and proof.** Built: the record of every video frame, the
   stored seeds and script, seals and the chained ledger, the database of
   runs, `--replay`, playback of a recording in the window
   (`run_gui.py --play`, with the wing lines and plots if the recording has
   the strokes), a settings file for the rig, batch files, and the step that
   sends each ledger line to a place online. Open: where that place is (see
   1 above). Recordings that magnocube made get a playback file from
   `holocore.old_recordings` (`batch/old_recordings.bat`), which finds the
   time of each video frame and the order of the tests from what was stored
   (see 8 above).
3. **Stimulus builder.** Built: `holocore.build`, an API for writing
   experiment scripts (cylinders with patterns, dot fields, gains and
   motions, rests, your own stimuli and functions), and scripts from a
   description in a json file. Signals and triggers: tests that change a
   gain, or show or hide a stimulus, when the fly makes a saccade (found by
   the angular velocity or by the wing strokes) or when any signal passes a
   value. Kinds of stimulus, pattern, signal and trigger can be added from a
   file of your own. The builder window (`run_gui.py --build`) makes the
   descriptions from forms. The wing strokes are tracked again (`--wings`).
   The surround is drawn in the window from the viewports; `get_background`
   is still there. Since 2026-12-29 an experiment names its connected
   devices, and `past_experiments/` holds the 55 older scripts as
   descriptions (see 11 above). `BUILDER_TUTORIAL.md` walks a student
   through the builder window at a desk. PLACEHOLDER(user): the two
   experiments that it builds (a revolving bar with a change of gain on
   saccades, a spot on a lattice) and its wording are my choices.
4. **Stimulus on another device.** Built, a first version: `run_web.py` tracks the fly and serves a page that
   draws the stimulus with WebGL in any browser. The experiments are the same
   descriptions that `holocore.build` and the builder window make (cylinders
   with any pattern, points, gains, velocities, triggers). The computer makes
   the patterns from the seeds of the run and sends every heading as it is
   measured; the page applies the closed loop in each frame of its screen and
   reports every frame, with a time on the clock of the computer. The run is
   stored, sealed and put in the ledger like any other. There is a patch for
   a photodiode and an optional prediction of the heading. On one computer:
   3 to 6 ms from a camera frame to its heading being sent, under 1 ms to the
   page and back, clocks steady to 0.1 ms, every frame reported. Opened on
   one phone over USB; not tried over Wi-Fi or with a photodiode (see 6
   above). Since 2026-12-29 the page also draws spots and grating patches,
   waves, lists by the frame, blur and contrast, and flight through dots
   in any direction. Not built: stimuli of other kinds, the experiments of
   the page inside the window of `run_gui.py`, https.
