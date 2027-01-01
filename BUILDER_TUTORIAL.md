# Building an experiment: a tutorial

This walks you through the window that builds experiments, one step at a
time. Do it at a desk, with the window open next to this page. You need no
fly, no camera and no rig: a synthetic fly stands in.

It takes about 45 minutes. By the end you will have built two experiments:

- a bar that revolves in front of stripes, with a change of gain every time
  the fly makes a saccade
- a dark spot that is shown at 33 places, one after the other

Lines that start with **You should see** tell you what the window shows if
the step went well. If you see something else, go to
[When something is wrong](#when-something-is-wrong).

## Contents

1. [Open the window](#1-open-the-window)
2. [Stripes that stay put](#2-stripes-that-stay-put)
3. [Try it](#3-try-it)
4. [Several values make several tests](#4-several-values-make-several-tests)
5. [A bar in front of the stripes](#5-a-bar-in-front-of-the-stripes)
6. [Rests and devices](#6-rests-and-devices)
7. [More about a stimulus, and about a test](#7-more-about-a-stimulus-and-about-a-test)
8. [A change when the fly turns](#8-a-change-when-the-fly-turns)
9. [Save it and run it](#9-save-it-and-run-it)
10. [Tests in groups](#10-tests-in-groups)
11. [A second experiment: a spot at many places](#11-a-second-experiment-a-spot-at-many-places)
12. [Start from an older experiment](#12-start-from-an-older-experiment)
13. [What the forms cannot say](#13-what-the-forms-cannot-say)

Then: [When something is wrong](#when-something-is-wrong),
[Answers](#answers) and [Words used here](#words-used-here).

## 1. Open the window

Double click `batch\desk.bat`. The main window opens, with a synthetic fly
that turns in saccades. Click `build` in its toolbar.

(On the rig you would click `build` in the main window there. Without the
main window, `batch\build.bat` or `python run_gui.py --build` opens the same
builder.)

![The builder window when it opens](images/builder_tutorial/window.png)

Find these parts before going on:

| Part | Where | What it is for |
|---|---|---|
| Toolbar | top | `new`, `open`, `save`, `try`, `adding your own` |
| Tabs | left | `experiment`, `stimuli`, `tests`, `triggers`, `as text`: the forms you fill in |
| Count line | top right | how many tests there are, how long each is, and which devices are used |
| Total line | under the count line | how long the whole experiment takes: every test once, and a rest before each. Rest the mouse on it to see what is counted |
| Script | right | the Python script that your forms make. It changes as you type. You cannot type in it |
| Red words | under the script | what is wrong, when something is. While there are red words there is no script |
| Help line | bottom left | a reminder of the next point |

**Hover help.** Rest the mouse on any box, or on the name beside it, and a
note appears. It says what the box is, what to type into it, an example,
and what happens if you leave it empty. Use it all the time. This tutorial
does not repeat what the notes say.

**Gray text in a box** is not a value. It shows what the box counts as when
it is empty.

## 2. Stripes that stay put

An experiment has **stimuli** (what is drawn) and **tests** (what the
stimuli do, for a few seconds each). You make the stimuli first.

1. On the `experiment` tab, type into these boxes:

   | Box | Type |
   |---|---|
   | name | `striped room` |
   | about | `Stripes that stay put while the fly turns.` |
   | duration | `5` |

   **You should see** the count line say `1 test, each 5 s; devices: camera`.

2. Go to the `stimuli` tab. Click `add a stimulus` and pick `cylinder`.

   **You should see** a box called `bg: cylinder`. A cylinder is a pattern
   wrapped around the fly. Its pattern is `random_stripes`, and the strip
   under the pattern boxes shows the stripes all the way around, from
   azimuth 0 to 360.

   ![The stimuli tab with one cylinder](images/builder_tutorial/stimuli.png)

3. Go to the `tests` tab. Find the box called `bg`.

   **You should see** `-1` in its `gain` box. The builder put it there.

The **gain** says how a stimulus follows the fly:

| Gain | You can type | What it does |
|---|---|---|
| -1 | `closed` | The stimulus stays where it is in the room while the fly turns, like a real wall. This is closed loop |
| 0 | `open` | The stimulus turns with the fly, so the fly's own turns do not change what it sees. This is open loop |
| any other number | the number | Something in between or beyond. With `-2`, a turn of the fly moves the stimulus twice as far across its eye as a real wall would |

A stimulus is only in the tests if it has a gain on this tab.

Now look at the script on the right. Near its end is the line
`exp.test(bg=-1)`: one test, with the stripes in closed loop.

## 3. Try it

Click `try` in the toolbar. A second main window opens after a few seconds,
with the synthetic fly and your experiment.

![The main window, running the bar experiment of step 8](images/builder_tutorial/try.png)

1. Press `1` on the keyboard, or click the button `1 striped room`.

   **You should see** stripes around the fly in both views, and the line
   `striped room, test 1 of 1: bg gain -1` in the console at the bottom.

2. Watch the right view, which is drawn from the fly's side. When the fly
   turns, the stripes sweep past it. In the left view, drawn from the room's
   side, the stripes stand still and the fly turns.

3. Press `backspace` to stop the experiment early, and `escape` to close
   the window.

Things to know about `try`:

- Nothing is kept. If the status line says `recording`, that goes to a
  temporary folder, which is deleted when you close the builder.
- Close the try window when you have seen enough, before you press `try`
  again.
- Experiments count frames, and expect a display that shows 120 of them a
  second. On a screen that shows 60, as many laptops do, everything in the
  try window takes twice as long and moves at half the speed. On the rig it
  is as you typed it.
- If you opened the builder with `batch\build.bat` on a computer without the
  projector, a line that starts with `WARNING` says that the stimulus is in a
  window in place of the projector. That is fine for trying things.
- For an experiment on the phone, `try` works in another way. When
  `start from` on the `experiment` tab says `phone` (section 6), no second
  main window opens. Your web browser opens a page with the picture that
  the phone will show, in the shape of its screen, and the experiment
  starts in it by itself. Press `v` in that page to see what the fly sees
  of the screen, as a map of all directions; `v` again for a fisheye, and
  once more for the screen. A small window next to the builder shows what
  the program says, with the buttons `run again` and `abort`. Close that
  small window when you have seen enough: that ends the program. You do
  not need the phone for this.

## 4. Several values make several tests

This is the main idea of the builder. A box on the `tests` tab takes one
value, or several with commas between them. With several, there is a test
for every combination.

1. On the `tests` tab, in the box `bg`, change `gain` to `closed, open`.

   **You should see** `2 tests, each 5 s` in the count line.

2. Type `-90, 90` into `velocity`. A velocity makes the stimulus revolve, in
   degrees a second, on top of what the gain does.

   **You should see** `4 tests, each 5 s`. In the script there are now two
   `for` loops, one inside the other, around `exp.test(...)`.

   ![Two boxes with two values each make four tests](images/builder_tutorial/combinations.png)

3. Type `0, 180` into `start`.

   **You should see** `8 tests`.

**Check yourself 1.** How many tests would there be with the gain
`closed, open, -2` and the velocity `-90, 0, 90`, and an empty `start`? Work
it out, then type it in and read the count line.

**Check yourself 2.** Type `fast` into `velocity`. What happens to the count
line and to the script? Read the red words, then mend it.

Before going on, set the boxes of `bg` back: `gain` to `closed`, and
`velocity` and `start` empty.

**You should see** `1 test, each 5 s`.

Numbers of tests grow fast. Four boxes with three values each are 81 tests.
Keep an eye on the count line.

## 5. A bar in front of the stripes

1. On the `experiment` tab, change `name` to `revolving bar` and `about` to
   `A bar that revolves in front of stripes.`

2. On the `stimuli` tab, in the box `bg: cylinder`, type `2` into `dist`.
   This moves the stripes to twice the distance, so that there is room in
   front of them.

3. Click `add a stimulus` and pick `cylinder` again.

   **You should see** a second box, `bg2: cylinder`.

4. In its `name` box, type `bar` in place of `bg2` and press `enter`.

   **You should see** the box is now called `bar: cylinder`. A name is made
   of letters, digits and `_`.

5. In the box `bar: cylinder`, change `pattern` to `bar`.

   **You should see** new boxes: `width`, `value`, `center`, `around`. The
   strip shows a dark bar, 30 degrees wide, and blue-gray everywhere else.
   Blue-gray means that nothing is there, so the stripes behind will show.

6. Type `1` into `order`. Cylinders with a higher order are drawn in front.

7. Go to the `tests` tab. There is now a box `bar` under the box `bg`. In
   `bar`, type `-90, 90` into `velocity`.

   **You should see** `2 tests, each 5 s`.

8. Click `try`, press `1`, and watch. A dark bar goes around the fly, one
   way in one test and the other way in the other, in front of stripes that
   stay put. Close the try window.

Now make the bar harder to see:

9. On the `stimuli` tab, in the box `bar: cylinder`, change `pattern` to
   `window`.

   **You should see** a box `of`, which says `bg`. The bar is now a piece of
   the pattern of `bg`: random stripes in front of random stripes.

   ![A bar that is a window of the background pattern](images/builder_tutorial/moving_bar.png)

10. Click `try` and press `1` again. There is no dark bar any more. Look
    for a strip of stripes that slides across the stripes behind it. You
    only see it because it moves: in one still frame it could not be found.
    Close the try window.

**Check yourself 3.** Where does the bar start? Find the two boxes that
decide it, using the hover help: one on the `stimuli` tab and one on the
`tests` tab.

## 6. Rests and devices

1. On the `experiment` tab, scroll down and tick `between the tests`.

   **You should see** three boxes: `seconds`, `bg gain` and `bar gain`.

2. Type `2` into `seconds` and `closed` into `bg gain`. Leave `bar gain`
   empty.

   **You should see** two new lines near the end of the script:
   `# between the tests` and `exp.rest(duration=2, bg=-1)`. Between the
   tests the fly now has two seconds of stripes without a bar.

3. Look at the box `connected devices`. `start from` picks a set of devices
   that belong to one rig. It says `magnocube`: the magnetic tether, with a
   camera above the fly.

4. Tick `wings`.

   **You should see** `devices: camera, wings` in the count line. The wing
   strokes that the camera sees are now stored for every frame.

   ![Rests between the tests, and the connected devices](images/builder_tutorial/devices.png)

5. To see what a set does, change `start from` to `phone` and look at the
   ticks and the count line. While it says `phone`, `try` shows the
   experiment in your web browser, as the phone will draw it (see "Things
   to know about `try`" in section 3). Then change it back to `magnocube`
   and tick `wings` again.

   **You should see** `devices: camera, wings` again.

The tick `store the video and the data` stays on for any experiment that
you want data from. Rest the mouse on it to see what it keeps.

Ask the person who runs your rig which set to start from and which devices
it really has. The sets in the list are a first guess.

## 7. More about a stimulus, and about a test

A stimulus on the `tests` tab shows only its most used boxes. The list
`more...` under them has the rest.

1. On the `tests` tab, in the box `bar`, open `more...` and pick `delay`.

   **You should see** a new box, `delay`.

2. Type `1` into it. The bar now waits one second before it starts to
   revolve.

3. Open `more...` again and rest the mouse on each entry to read what it
   does. Do not pick any.

The box `the test itself`, at the top of the tab, holds what belongs to a
test and not to one stimulus.

4. Type `5, 10` into its `duration`.

   **You should see** `4 tests, of 5 to 10 s`: every test now comes in a
   short and a long version.

5. Empty that `duration` box again.

   **You should see** `2 tests, each 5 s; devices: camera, wings`.

## 8. A change when the fly turns

A **trigger** is something that is true or false on every frame. When it
turns true, stimuli can get another gain, or be shown or hidden, for a
while.

1. Go to the `triggers` tab. Click `add a trigger` and pick `saccade`.

   **You should see** a box `turn: saccade`. A saccade is a quick turn of
   the fly. The top boxes say how a saccade is found. The boxes under
   `When it turns true:` say what happens then.

2. `duration` says `0.2`: the change lasts 0.2 seconds. Leave it.

3. Type `open` into `bg gain`.

   **You should see** `when=build.when(turn, duration=0.2, bg=0)` in the
   script. During every saccade, and for 0.2 seconds, the stripes turn with
   the fly.

4. Scroll down to `store for every frame` and tick `angular_velocity`.

   ![A saccade trigger that changes the gain of the background](images/builder_tutorial/trigger.png)

5. Click `try` and press `1`. The synthetic fly makes a saccade every so
   often: the heading trace under the views steps up or down. Close the try
   window when you have seen a few.

The boxes under `When it turns true:` also take several values.

**Check yourself 4.** Type `open, -2` into `bg gain` on the `triggers` tab.
How many tests are there now, and why? Set it back to `open` after.

## 9. Save it and run it

1. Click `save`. A file box opens in the folder of the experiments, with
   the name `revolving_bar_exp.py`. Click `Save`.

   **You should see** a line at the bottom of the window that says which
   two files it wrote:

   | File | What it is |
   |---|---|
   | `revolving_bar_exp.py` | the script. The main window runs it |
   | `revolving_bar_exp.json` | the description: what you filled in. `open` reads it back into the forms |

2. Go to the `as text` tab. This is the description, as it is in the json
   file. Find your bar velocities and your trigger in it.

3. Close the main window that you started from, and start it again
   (`batch\desk.bat`).

   **You should see** a button `revolving bar` with a number in front of
   it. That number key starts it.

A name for a script has to end in `exp.py`, or the main window does not
load it. The builder adds the ending if you leave it out.

Open the builder again with `build`, click `open` and pick
`revolving_bar_exp.json` to go on.

## 10. Tests in groups

So far the tests were every combination of the values. Sometimes you want
tests that are not: here, two tests with the bar, and two control tests in
which the stripes revolve and there is no bar.

1. On the `tests` tab, click `split the tests into groups`.

   **You should see** a list that says `group 2 of 2`, and
   `3 tests in 2 groups` in the count line. Your two tests are now group 1.
   Group 2 is new and has one test, in which nothing moves.

2. You are looking at group 2. In the box `bg`, type `-90, 90` into
   `velocity`.

   **You should see** `4 tests in 2 groups`.

3. In the box `bar`, type `true` into `hidden`.

   ![Two groups of tests](images/builder_tutorial/groups.png)

4. Change the list from `group 2 of 2` to `group 1 of 2`, and then to
   `in every group`. Look at which boxes are filled in each. The gains are
   under `in every group`, because they are the same in all four tests. The
   velocities are in the groups.

5. Click `try`, press `1` and watch all four tests. Then click `save` to
   write the files again.

## 11. A second experiment: a spot at many places

1. Click `new`. Fill in the `experiment` tab:

   | Box | Type |
   |---|---|
   | name | `spot map` |
   | about | `A dark spot at many places.` |
   | duration | `2` |
   | background | `0.5, 0.5, 0.5, 1` |

   The background is a colour: red, green and blue from 0 to 1, and a last
   1. This one is a middle gray. The spot will be black, and a black spot
   on the black background that you get without this would not show.

2. On the `stimuli` tab, click `add a stimulus` and pick `spot`. Read the
   hover help of `size` and `value`.

3. On the `tests` tab, look at the box `spot`.

   **You should see** `0` in its `gain`. A spot starts in open loop, so
   that it stays at one place on the fly's eye while the fly turns.

4. Type `-45, 45` into `azimuth` and `0, 20` into `elevation`.

   **You should see** `4 tests, each 2 s`: the spot at four places.

Four places are easy to type. For a map of the whole visual field, let the
builder lay out the places.

5. Tick `a test at every place of a lattice`.

   **You should see** `103 tests`. The `azimuth` and `elevation` boxes of
   the spot are gone, and the lattice has its own. A line under them says
   `103 places in 5 rows`, and how far apart they are for the fly.

6. In the lattice, type `-60, 60` into `azimuth` and `-20, 40` into
   `elevation`.

   **You should see** `33 tests`, and `33 places in 5 rows` under the
   boxes.

7. Tick `jitter: random steps about its place`.

   **You should see** a line that says `One round is 511 frames: 4.3 s at
   120 frames a second`. At each place the spot now jumps about by 4
   degrees, in a random order that is the same in every run.

8. In the jitter, type `7` into `power`.

   **You should see** `One round is 127 frames: 1.1 s`.

9. On the `experiment` tab, type the word `jitter` into `duration`.

   **You should see** `33 tests, each one round of its jitter`. Every test
   now lasts exactly as long as one round.

   ![A spot on a lattice of places, with a jitter](images/builder_tutorial/spot.png)

10. Click `try`, press `1` and watch the spot go from place to place. The
    whole experiment takes about 40 seconds on the rig, and about twice
    that on a laptop screen. Then `save` it.

**Check yourself 5.** Set the `spacing` of the lattice to `8`. How many
tests are there, and about how long would the experiment take? Set it back
to empty after.

## 12. Start from an older experiment

The folder `past_experiments` has the descriptions of 55 older experiments:
bars, edges, gratings, optic flow in open and closed loop, odor. Each has
notes next to it, and `past_experiments\README.md` lists them all.

1. Click `open`, go to the folder `past_experiments`, and pick
   `motion_bar_revolving.json`.

2. Go through the tabs and find what you now know: the stimuli, the values
   that vary, the count line.

3. Read `motion_bar_revolving.notes.txt` in the same folder. The notes say
   how close the description is to the old script.

If you change one of these and click `save`, the file box opens in
`past_experiments`. Go to the folder of your experiments
(`magno_experiments`) before you click `Save`, and give your version its
own name on the `experiment` tab first.

None of the older experiments was run with a fly in this form. Read the
notes of one, and try it, before you take data with it.

## 13. What the forms cannot say

- **The `as text` tab.** The description can say a few things that have no
  box. Type them into the text and click `use this text`. Red words under
  the text say if it cannot be read.
- **`adding your own`** in the toolbar shows how to add a kind of stimulus,
  a pattern, a signal or a trigger in a Python file of your own. You then
  put the name of the file into `extras` on the `experiment` tab.
- **By hand.** The script is ordinary Python. You can save it and change
  it in an editor. After that, do not save over it from the builder: the
  builder writes the script again from the description, and your changes
  would be gone.

The README has the rest, under "Writing an experiment" and "Building an
experiment in a window".

## When something is wrong

| What you see | What to do |
|---|---|
| Red words under the script, and the script and the count line are stale or empty | Read the red words. They name the box, as in `bg.velocity is a number, and not 'fast'`. Mend that box |
| `cannot try it` or `not saved` | The same: there are red words. Mend them first |
| A stimulus does not show in the try window | Give it a gain on the `tests` tab. Check its `order` and `dist` if another cylinder may be in front. Check that `hidden` is empty |
| A black spot does not show | Give the experiment a `background` that is not black (step 11) |
| The count line shows far more tests than you meant | Look for a box with several values that should have one |
| A new name for a stimulus does not take | Press `enter` after typing it. Use letters, digits and `_`, and a name that nothing else has. `duration`, `background`, `light`, `odor` and `data` cannot be names |
| `try` opens a window but there is no button for the experiment | Look in the console of that window for a line with `Error`. Tell whoever looks after the rig software what it says |
| The saved experiment has no button in the main window | Close the main window and start it again. Check that the file is in the folder of the experiments and ends in `exp.py` |
| A line with `WARNING` about a screen in the try window | The projector is not connected. The stimulus is in a window instead. This is fine at a desk |

## Answers

1. 9 tests: 3 gains times 3 velocities.
2. The count line goes empty and the script stops changing. Red words say
   `bg.velocity is a number, and not 'fast'`. They go away when the box
   holds a number again, or is empty.
3. `center` on the `stimuli` tab says where the bar is on its own cylinder.
   `start` on the `tests` tab says how far that cylinder is turned when a
   test begins. Check on the rig where the two together put the bar.
4. 4 tests: the 2 bar velocities, each with the 2 gains that the stripes
   can get during a saccade.
5. 123 tests, at 123 places in 9 rows. Each test is one round of the
   jitter, 1.1 seconds, so the experiment takes a little over 2 minutes on
   the rig.

## Words used here

| Word | Meaning |
|---|---|
| stimulus | something that is drawn: a cylinder, points, a spot or a patch |
| pattern | what is on a cylinder: stripes, a bar, a grating, a picture |
| test | a few seconds in which the stimuli do one thing |
| experiment | a set of tests, shown in a random order, with a name and a button |
| rest | what is shown between two tests |
| gain | how a stimulus follows the fly: closed (-1), open (0), or another number |
| closed loop | the fly's turns change what it sees |
| open loop | the fly's turns do not change what it sees |
| azimuth | degrees to the right of straight ahead |
| elevation | degrees up |
| trigger | something that is true or false on every frame, like "the fly is in a saccade" |
| description | everything you filled in, as a json file next to the script |
