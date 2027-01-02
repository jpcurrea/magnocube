# Holocube

Holocube is a python module to display arbitrary, perspective-corrected, 
rapidly updating visual scenes. We have developed it primarily for behavior 
experiments in back-projection flight arenas (Fig. 1), but use it now in 
many other situations. It allows you to coordinate 3-dimensional immersive 
displays, precisely timed visual stimuli, closed loop visual feedback, and 
probably more things we haven’t thought of.

![projection arena](images/projection_arena.png)
Figure 1. : (A) the holocube software displays a moving dot field onto a 
back-projection flight arena, (B) so an insect tethered in the center views 
perspective-corrected optic flow.

## Some terms here have specific meanings
Opengl is a programming interface for interacting with your computer’s GPU, 
which we can access with python. Some important terms from opengl are 
**screen**, which refers to the physical display device, such as a computer 
screen or a projector, and **window**, which is the rectangle that opengl is 
rendering in. The window can take the whole screen, such as when we use the 
projector, or part of it, such as when we test a script on a laptop. A 
**viewport** is a rectangular area of the window that renders a view from a 
hypothetical camera in the virtual world, such as the projection onto the 
left facing side of the holocube arena (Fig. 2). So **screen**, **window**, 
and **viewport** are standard terms in opengl, and all of them are set up in 
the configuration file.
![viewports](images/viewports.png)
Figure 2. In opengl, screens, windows and viewports are different things.

For the holocube software, I settled on some terms that are somewhat 
arbitrary just to keep track of what different parts of a stimulus mean. I 
usually display a series of visual scenes that vary in some way, like a 
sinusoidal grating that, with each subsequent viewing, shows a different 
spacing between the bars, or a moving field of dots that shows progressively 
more dots with each appearance. The goal is usually to change one variable 
and check for behavioral differences, like strength of steering responses. I 
call a series of visual stimuli an **experiment**, and a single experiment 
is usually coded with a python script in a single file. Each of the 
presentations in an experiment, like the dot field with 200 dots/steradian, 
or the one with 100 dots/steradian, is called a **test**. In between tests 
we often display something else, like a vertical bar that responds to 
steering feedback in closed loop, and this presentation is called a **rest** 
(a rest can display nothing, if you like). A presentation of all the 
different tests, interrupted by the rests, constitute a **trial** of an 
experiment. We often use just one fly per trial (we don't rep flies), 
meaning that one trial corresponds to a single fly responding to all the 
tests in an experiment.  The rest is actually optional, and multiple tests 
are also optional---an experiment can be made of only a single test, if you 
like. So, **experiment**, **test**, **rest**, and **trial**, we use in a 
specific way just for this software, which you need to know in order to 
write experiment scripts.

## Files follow a simple structure

Holocube experiments can run from any folder as long as it contains a run 
script, a configuration file, a folder with the experiment scripts, and a 
folder with the holocube module. The run script, `run.py`, is what you 
actually execute to start the display and experiments. It needs to import holocube from the 
holocube folder, read a configuration file from `viewport.config`, and read
the experiment scripts you’ve written from `experiments` (Fig 3). Most of the 
names can be changed, and you can have multiple run scripts or configuration 
files to control different experimental setups. You will also add and delete 
experiment scripts, or use a set of experiment folders, to control which 
experiments are available when you run holocube.

One small note is that when you first run python files they generate 
bytecode, a process that only needs to happen the first time they are run. 
To avoid redoing this step, python generates bytecode files, which have the 
extension `.pyc`. So after you successfully run holocube, there will be more 
files with similar names in your directories, such as `windows.py` and `windows.pyc`. These are all taken care of automatically, so you never need to worry 
about them. If they are accidentally deleted, they will simply be remade on 
the next run.
![files](images/hc_files.png)

## the run script is short
```
#! /usr/bin/env python
import pyglet
import holocore.hc as hc

hc.control.start()
hc.window.start(config_file='test_viewport.config')
hc.scheduler.start(hc.window, hc.control,
                   randomize=False, default_rest_time=.1)
hc.scheduler.load_dir('experiments', suffix=('exp.py', 'rest.py'))
print('ready')

pyglet.app.run()
```

Holocube is launched with a run script, usually named 'run.py', but it could be named anything at
all. It has only a few essential lines of code. The first line, with #! (called shebang) looks like a
comment, and it is a comment from python’s point of view, but when executing a script without
knowing the language, this first line details which command to use (the default python, in this
case). So leave this as the first line of the script. It won’t matter if you run it right from python,
but if you want to run by double-clicking, this has to be in place.

### Imports
First we `import pyglet`, which allows python to interact with the GPU, and 
the `holocube` module itself, which I always abbreviate as `hc`:

```
import pyglet
import holocore.hc as hc
```

Now we can use the hc. prefix to reference all the functions and objects the 
module created.

### Window and control
`hc` initializes a few different objects (`control`, `window`, and
`scheduler`), which we now need to start running by calling their
.start methods. We start the control window, which displays buttons
and accepts keystroke commands, then the display, which requires the
name of a config file. This file only needs to be generated once,
usually by running the config scripts when you build a new arena. I’ll
cover the config file generation separately, but the file is specific
to a display, and you don't need to redo it unless you move something
or bump the projector.

```
hc.control.start()
hc.window.start(config_file='viewport.config')```
```

### Scheduler

Then start the scheduler, which manages all the tests of all the experiments,
frame by frame to send each to the window display manager. The only 
parameter it actually needs is the window it  will control, `hc.window`. The 
others are optional, such as whether the order of tests in an  experiment 
will be random, how long is the rest time between tests if the experiment 
script  doesn't specify (irrelevant if it does specify). 

```
hc.scheduler.start (hc.window, randomize=True, default_rest_time=.1)
```
Everything will work now, but there are no experiments to run. To load 
experiments we execute the scheduler function `.load_dir` and specify the 
directory that has experiments in it (`experiments`, `tests`, `my_experiments`...).
Normally, we specify experiment files by ending  them with `exp.py`,such as 
`spatial_grating_exp.py`, or `dot_flow_speeds_exp.py`, but really we
can use any ending we want, if we specify it here as the suffix parameter. 
If you choose something besides `exp.py`, such as `test.py`, the scheduler
will only load scripts that end with that suffix. We can also specify rest
scripts that play when no experiment is running, between experiments or 
between the tests of an experiment doesn't specify its own rest script. The
default suffix is 'rest.py'. If you want to use the defaults, you can omit 
all the arguments.
```
hc.scheduler.load_dir('experiments', suffix=('exp.py', 'rest.py'))
```

### Running it all
You can do other things, (I usually print('ready'), so I know the experiments have loaded),
but that is all the setup required. To actually set it all in motion, the last line of the run script is:
```
pyglet.app.run()
```

## An experiment script: moving dots
The run script is only useful if there is something in the experiments directory. 
One of the points of this program was to keep all the utility of python while 
coding visual displays. Let's walk through the experiment script `wide_field_exp.py`.
It begins by importing holocore and numpy. 
```
import holocore.hc as hc
import numpy as np
```
`holocore` starts the main and control windows, and the scheduler, and gives you 
access to the stimuli and other tools. `numpy` is useful for controlling the 
behavior of your stimuli.

Then we set some variables:
```
# frames in a test
num_frames = 360
# motion cycles in a test
num_cycles = 6

# magnitude of translational and rotational motions
t_magnitude = 1
r_magnitude = 30
```
`num_frames` The number of frames is the most important---it determines the frames displayed 
for each test. In actuality, tests can be different lengths, but I rarely need 
that, so I declare `num_frames` up top. The others are parameters you can tweak.

### Create a stimulus object
Next is the actual stimulus to display, and its behavior. `pts` is now a `Points` 
object from the stim module. It takes a number of point (1000 here) and an 'extent',
which is the radius of the sphere through which they are randomly distributed.
```
# declare the stimulus, a field of points
pts = hc.stim.Points(hc.window, 1000, extent=5)
# and how to move it in translation
trans_motion = t_magnitude*np.sin(np.linspace(0,num_cycles*2*np.pi, num_frames))
rot_motion = r_magnitude*np.sin(np.linspace(0,num_cycles*2*np.pi, num_frames))
```
After this are the frame by frame motions the points will travel along in our 
experiment. This is when it's handy to have numpy, as we can simply get 
sinusoidal sequences of positions.

### Tell the scheduler it has a new experiment 
The next section of code gives commands to execute at the start and end of 
the whole experiment, then adds the experiment, with these lists to the 
scheduler, which will now wait to add tests to it.
```
exp_starts = [
    [hc.window.set_far, 3],
    [hc.window.set_bg, [0.1, 0.1, 0.1, 1.0]],
    [pts.switch, True],
    ]
# reset to black background when experiment is done, turn off points
exp_ends = [[hc.window.set_far, 1],
         [hc.window.set_bg, [0.0, 0.0, 0.0, 1.0]],
         [pts.switch, False]
         ]
# add the exp
hc.scheduler.add_exp(starts=exp_starts, ends=exp_ends)
```
Commands are in the form of a list, with each entry as a command name 
followed by its arguments. So, the list `exp_starts` begins with the entry
`[hc.window.set_far, 3]`. This is a command to the window, and how distantly 
it will render points. A value of 3, in arbitrary units, is below size of the 
point sphere, which had a radius of 5. We also set the background color, and
turn on the points. Finally, we add the experiment to the scheduler with these
lists. The scheduler executes each command once, starts before the experiment
begins, and ends when it is complete or canceled.

### Add each test to the experiment
Finally, we add the tests which make up the segments of the experiment. These
actually do things. 
```# now add each test (without a for loop)
starts = []
ends = []

middles = [[pts.set_px, trans_motion]]
hc.scheduler.add_test(num_frames, starts, middles, ends)
```
Adding a test to the scheduler requires 4 arguments, the number of frames it 
will display, and lists of commands for the start, middle, and end of the test.
The `starts` and `ends` lists work just like the experiment starts and ends, but
at the beginning and end of each test---they are executed in frame 0 of the test. 

The middles however, execute in every frame through the test. In this example we 
have no commands for the start and end frames, and just one, `pts.set_px`, for 
the middles. This sets the x (left and right) position of the point field. The
argument to this is our `trans_motion` array, set earlier. If the argument were
a number or a string, that value would be applied for each frame. But in the 
case of a numpy array, holocube will use the sequential entries of the array
for the arguments---the first entry as the argument to the first frame, the 
second for the second, and so on, repeating if necessary.

The last part of this code adds the test to the experiment, then adds 5 more
tests, each with a different command in the `middles` list, with points moving 
side to side, up and down, then forward and back, then  rotating in pitch, yaw, 
and roll. When run, they will each present either in the order we added them 
here, or a random order, depending on the run script.

And that's a simple experiment script. When this file sits in the `experiments` 
folder, and is saved with the proper suffix (usually 'exp.py), it will load
and become available to run.

## Another example, drifting sinusoidal gratings with timing dots
A slightly more nuanced example is the spatial frequency grating experiment. This 
presents a series of drifting sinusoidal grating in front of the viewer, moving 
left then right, and running over a range of frequencies. This is only accurate 
if you calibrated the viewports correctly, and the viewer is the right distance
from the screen, and you render the grating at a distance of 1 in the virtual 
world. If you set the temporal frequency to 0, and put it on screen for a long 
interval, you can measure it to make sure. 

This experiment also includes the useful addition of a timing dots object, a 
visual structure you can display on a separate screen, or an unimportant location,
that displays flashing dots. If you monitor the experiment with a camera, or 
a photodiode, this can give the precise times for the start and end of tests, or 
the onset of a stimulus event, or the number of the current test.

### set the grating parameters
After the usual imports and frame constants, we set up descriptions of the 
gratings:
```
# inverted sfs, how many degrees for a cycle (assuming a square will
# cover 90 degrees). These are good frequencies for a fruit fly.
isfs = np.array([10, 12, 15, 20, 25, 32, 40, 50, 65, 80.])*np.pi/180
# sf, cycles/degree
sfs = 1./isfs
# one tf in Hz. Stripes should pass a point at this rate
tf = 1.
contrast = 1.
# test left and right
orientations = [0, 180]

sd = 0.25
pos = [0,0,-1]
iori = [0,0,1]
```
First we choose spatial frequencies, which is a bit simpler if we begin with the
spatial periods (deg/cycle), then invert them to get the frequencies (cycles/deg).
We'll only use one temporal frequency, and one contrast, so we define those, but 
we'll show 2 different orientations of the grating, meaning it will drift one way,
then the other. You could make any one of these a list, and combine all variants
in all ways. `sd` is the standard deviation, in radians, of the gaussian window
that shows the grating---you don't have to use this. `pos` is the point in 
virtual space to put this grating. It can be anywhere, but the frequencies are
only correct if the viewport calibrations are right, the virtual viewer position
is at (0,0,0), the viewer is the correct  distance from the screen, and the 
absolute distance of grating in virtual space is 1. If any of these is not true,
you'll have to measure the grating and calibrate. Probably you should do that 
anyway. `iori` is direction the grating faces, in this case opposite of its 
position, or back to the viewer. A note about openGL is that the default is for `x`
to refer to left and right, `y` up and down, and `z` is in and out of the screen, 
with the initial view being along the negative `z` direction.

### Make the gratings
```commandline
# this list will hold all the
gratings = []
# We use nested loops to generate gratings at each spatial frequency,
# and each of those at each orientation
for sf in sfs:
    for orientation in orientations:
        grating = hc.stim.Grating(hc.window, rate=frame_rate,
                                  sf=sf, tf=tf, c=contrast, o=orientation,
                                  sd=sd, init_pos=pos, init_ori=iori, edge_size=2,
                                )
        gratings.append(grating)
```
Now we make a series of grating stimuli, each with a different spatial frequency
and drift orientation. First, we declare an empty list to add them to, then we
use nested loops to generate each combination of spatial frequency and orientation.
`hc.stim.Grating` takes the arguments shown, and some more in the documentation. 
Then we just append it to our experiment list.

### Timing is everything
```commandline
td = hc.stim.Timing_Dots(hc.window, 2, side_len=.3, dot_side=.05, pos=(-1,-0.5,-0.5), ori=(1,0,0))
```
Timing dots are squares that flash to a new color in a given frame. You can 
experiment with the parameters, but they provide a way to record, with a 
camera or photodiode, on which frame some event occurred. By turing the dots
from black to white, for example, when a test begins, you can monitor other 
changes relative to this. Here we are setting a square with 2 addresable dots.
It's best if they are displayed somewhere the subject can't see.

### Starting up
```commandline
estarts = [[hc.window.set_far, 2],
           [hc.window.reset_pos_rot],
           [hc.window.set_bg, [0.5, 0.5, 0.5, 1.0]],
           [td.switch, True],
           ]

eends = [[hc.window.set_far, 5],
         [hc.window.set_bg, [0.0, 0.0, 0.0, 1.0]],
         [td.switch, False],
         ]
hc.scheduler.add_exp(starts=estarts, ends=eends)
```
We make the experiment starts and ends in the same way as before, this time 
turning on the dots, but not the gratings.

### Adding the tests
```commandline
for test_ind, grating in enumerate(gratings):
    # here we generate the flashes for the timing dots structure
    # this one signals the beginning and end of the test
    test_ends_flashes = hc.tools.test_ends_flash(num_frames)
    # this one signals the number, starting with 1, in the order
    # we added them. Be careful that you have enough frames to
    # display all the flashes
    test_num_flashes = hc.tools.test_num_flash(num_frames, test_ind+1)

    # turn on the correct grating
    starts = [
            [grating.switch, True],
              ]

    # flash the dots
    middles = [
        [td.flash, 1, test_ends_flashes],
        [td.flash, 2, test_num_flashes],
        ]

    # turn off the current grating
    ends = [
        [grating.switch, False],
        ]

    # add the test
    hc.scheduler.add_test(num_frames, starts, middles, ends)
```
Finally, we add the tests by iterating over the list of gratings we made before.
The `start` and `end` lists just switch on the correct grating, which then plays
automatically. The `middle` commands control the dots with sequences we created
via `hc.tools` functions. `test_ends_flashes` gets assigned to 
`hc.tools.test_ends_flash(num_frames)`, which just creates a sequence that marks
the start and end of the num_frames, and `test_num_flashes` gets 
`hc.tools.test_num_flash(num_frames, test_ind+1)`, which flashes depending on 
which test this is---once for the first test, twice for the second, and so on.
These get fed, in the `middles` list, to `td` the timing dots, slots 1 and 2. As 
a result, the dots flash, one dot marks the start and end of the test, and 
the other flashes out which test is running. Together this information lets you
know which grating is running and when.

### Take a rest
```commandline
# add a blank rest screen. starts, middles and ends are all empty
hc.scheduler.add_rest(num_rest_frames, [], [], [])
```
The other addition from the first sample script is a rest, which plays between 
each test. All the arguments are empty lists, so the rest gives to visual stimulation,
other than the timing dots that are already turned on. It's just a pause.

## Calibration
You can run experiments with the test script and they will appear all on the 
primary monitor. But to run them on another monitor, a projector, or LED panels,
you will need to set up the viewports properly. The `calibrate.py` run script
is for this purpose. With it you can move the locations of the viewports, their 
sizes, and their camera views. Sometimes this is more conveniently done by editing
the text file itself, but in other cases the calibrate script makes it much 
easier.



It can output a `viewport.config` file that is later 
referenced in you `run.py` script. 

### Reference lights
A reference light is a small square of the window that an experiment sets
to a color in any frame, for a photodiode or a camera to read: when a test
starts, or the step of a sequence in every frame, as in
`magno_experiments/blurred_edge_blur_mseq_exp.py`. It is not part of the
scene, as timing dots are. It has a viewport of its own, so it stays where
it is when the viewpoint moves.

A viewport with `projection = ref` holds the lights:
```
[ind_1]
left = 411
bottom = 116
width = 19
height = 29
projection = ref
ref_pt_size = 300
ref_coords = 50.0 50.0 0.0
```
- `ref_coords` has three numbers for each light: x, y and z. x and y go from
  0 to 100 across the viewport, so `50 50` is its middle. z is not used. Six
  numbers make two lights, and so on.
- `ref_pt_size` is the side of each square, in pixels. A light is cut off at
  the edges of its viewport, so 300 in a viewport of 19 by 29 fills it.
- `scale_x = -1` and `scale_y = -1` mirror the places of the lights, as they
  do for the other viewports.

In a script:
```python
hc.window.set_ref(0, (255, 255, 255))    # light 0 white: red, green, blue from 0 to 255
hc.window.set_ref(0, 128)                 # one number is a green light
hc.window.unset_refs()                    # all lights dark

# in a test, with one color for each frame (an array of frames by 3)
middles = [[hc.window.set_ref, 0, colors]]
ends = [[hc.window.unset_refs]]
```
`hc.window.set_flash_pattern(values, ref_ind=0)` gives a light an array of
values that is played by the frame number of the window, around and around,
until `hc.window.set_flash_pattern(None, ref_ind=0)` takes it away.

- The lights start dark.
- A layout without such a viewport ignores all of these calls, so the same
  script runs on a desk.
- A graphics card draws these squares up to some size (255 pixels on the
  computer this was written on). If a light is asked to be larger than that
  and would then not fill its viewport, a line says so at the start. Use a
  smaller viewport, or several lights side by side.
- This was checked by reading back the pixels of the window: place, size and
  color, frame by frame. It has not been seen on a projector or read with a
  photodiode yet.

## Closed loop on a magnetic tether
Holocube can also run the rigs that used
[magnocube](https://github.com/jpcurrea/magnocube), where a fly on a magnetic
tether turns freely and a camera measures its heading. The parts of magnocube
that did this now belong to `holocore`, and `import holocore.hc as hc` makes
them along with the window and the scheduler:

- `hc.camera` reads the camera (or a video, or a synthetic fly), tracks the
  heading of the fly, stores videos, and opens the live video display.
- `hc.daq` is a National Instruments DAQ and `hc.multiplexer` is the Sable
  Systems multiplexer.
- `hc.stim.Quad_image` is an image wrapped around the fly, for bars and
  panoramas.
- `holocore.camera.TrackingTrial` keeps the headings, the virtual objects and
  the parameters of each test, and saves them as an h5 file.

None of them touch any hardware until they are started, so `run.py` and the
experiments above work as they did.

### Running it
A second run script, `run_magno.py`, starts the camera along with the windows
and loads the experiments in the folder `magno_experiments`:

```
python run_magno.py                     the first camera that PySpin finds
python run_magno.py --camera dummy      a synthetic fly, no hardware needed
python run_magno.py --camera fly.mp4    a recorded video of a fly
python run_magno.py --camera dummy-saccades     a synthetic fly with wings, that turns in saccades
```

It uses `magno_viewport.config`, the layout for the projector of the magnetic
tether rig. To try an experiment at a desk, in a window:

```
python run_magno.py --camera dummy --viewport test_viewport.config
```

When the screen that a viewport file asks for is not connected (the projector
is screen 1 in `magno_viewport.config`, and a laptop on its own has only
screen 0), the stimulus is drawn in an ordinary window, and a line that begins
with WARNING says so. The window has the size in the file, or more where a
viewport would otherwise lie outside it. The file is not changed.

**Which colours the window uses.** Two lines under `[screen]` of a viewport
config file say which of red, green and blue are lit, as letters:

```
[screen]
channels = gb
ref_channels = b
```

`channels` is for the stimulus with its background, and `ref_channels` for
the reference lights (what the photodiode reads). `gb` leaves red dark, `b`
is blue alone. Without these lines all three are used, as before. A colour
that is left out stays at 0 everywhere, whatever a stimulus is made of; the
ones that are kept show the values they had, so a contrast stays what it
was. The data file of a run has both as `channels` and `ref_channels`, the
ledger of the runs has them under `display`, and the viewport file itself
is kept with the run like the other settings.

`python run_magno.py --help` lists the other options: the config file of the
DAQ, the port of the multiplexer, the folder of experiments, and the frame
rate. Without them the DAQ and the multiplexer are dummies that do nothing.

A video file is handed out at 30 frames a second, whatever its own frame
rate, as in magnocube. To get it at its own rate, which is closer to the
rig for a video taken at 200 frames a second, or at any other rate:
```
python run_magno.py --camera fly.mp4 --video-rate own
python run_magno.py --camera fly.mp4 --video-rate 100
```

The control window plots the heading of the fly. A second program shows the
video of the fly with the tracking drawn on it, where you set the threshold
and the rings that find the fly. Those settings are kept in
`video_player.config`, which is made in the folder you start from.

The example experiment, `magno_experiments/revolving_fbar_exp.py`, saves an
h5 file and an mp4 of the fly for each run in `data/revolving_fbar`.

### One window for the video, the stimulus and the experiments
```
python run_gui.py                                                   on the rig
python run_gui.py --camera dummy --viewport desk_viewport.config    at a desk
```
`run_gui.py` takes the same options as `run_magno.py`, and starts it as a
program of its own, so that nothing in the window can hold up a frame of the
stimulus. `desk_viewport.config` puts four walls side by side in a window, to
try things without the projector. The window has

- the video of the fly with the rings and the tracking settings, as in the
  video display of `run_magno.py`
- the stimulus around the video. It is made from small pictures of the
  viewports themselves, so what you see around the fly is what is on the
  walls
- a ring around the fly, in both views, that shows where it has been heading
  in the test that is running. It is the ring histogram of
  [magno_tracker](https://github.com/jpcurrea/magno_tracker): each wedge is a
  range of headings and lies where the head of the fly points at that
  heading, and the more often the fly pointed there, the more colour the
  wedge has. The dot on the ring is the mean direction and the arc reaches
  one circular standard deviation to each side of it. The numbers are under
  the tracking settings: how many headings, the mean, the vector strength `r`
  and the standard deviation
- the plots of the heading
- what the fly sees of the stimulus, in a panel at the side, when it is
  chosen in the display menu (see "What the fly sees" below)
- what the stimulus program prints, in the console at the bottom
- a small button for each experiment. The keys do the same, with this window
  in front: `1` to `9` start an experiment, backspace aborts it, and escape
  quits

The same window plays a recording back, see
[Playing a recording back](#playing-a-recording-back).

The display options are in the `display` menu, at the left of the bar at the
top. Each line of the menu is an option, and the ones with a choice say what
is chosen now:

| option | values | what it does |
|---|---|---|
| `objective` | `True`, `False` | the video as the camera sees it |
| `subjective` | `True`, `False` | the video turned so that the fly always points up |
| `surround` | `'cube'`, `'ring'`, `'off'` | the stimulus as the walls of a box seen from below, or wrapped on a ring |
| `traces` | `'horizontal'`, `'vertical'` | which way time runs in the plots |
| `anchor` | `'objective'`, `'relative'` | plots on a fixed axis, or on one that follows the fly |
| `wrap` | `True`, `False` | angles from 0 to 360, or unwrapped |
| `histogram` | `True`, `False` | the ring histogram of the heading around the fly |
| `histogram_bins` | a number, 100 at first | how many wedges the ring has. The menu offers 24 to 360, and a script can set any number |
| `fly_eye` | `'off'`, `'map'`, `'fisheye'` | what the fly sees of the stimulus, in a panel at the side |
| `surround_turns`, `surround_mirror` | 0 to 3, `True` or `False` | turn or mirror the surround, if the camera is mounted another way |

The window remembers them in `holocube_gui.json`, in the folder you start
from. An experiment can set them too, when it is loaded or as one of its
starts, and that wins over what was remembered:
```python
hc.gui.set(surround='ring', subjective=False)        # when the script is loaded
exp_starts = [[lambda: hc.gui.set(traces='vertical')],   # when the experiment starts
              [hc.window.set_far, 5]]
```
Without the window, `hc.gui.set` does nothing, so a script that uses it still
runs under `run_magno.py`.

**What the fly sees.** `what the fly sees` in the display menu opens a panel
at the right of the window with the stimulus as it is from where the fly is,
turned to where the fly faces. It is made for every frame from the same small
pictures of the viewports as the surround, and from the heading that the
camera measured. So in closed loop a picture that stays in the room slides
through the panel as the fly turns, and a stimulus that turns with the fly
stays put in it. The panel can be dragged out of the window by its title, and
it works the same when a recording is played back.

- `map` is all directions at once in an oval, twice as wide as high (the
  Hammer projection, which keeps areas): straight ahead is in the middle,
  the horizon is the long axis, and straight back is at both ends. The fly's
  right is on the right.
- `fisheye` is a disc with straight ahead in the middle. How far a point is
  from the middle is how far that direction is from straight ahead, so the
  rim is straight back.
- Black is where neither eye looks, and the dark gray is where an eye looks
  and no viewport shows anything. Between the two red lines both eyes see.
  The green line is where the right eye stops seeing, and the blue line
  where the left eye does. The faint grid is every 30 degrees.

Where the eyes look is measured: the outlines are drawn around the optical
axes of the ommatidia, the direction in which each one looks (786 of a left
eye and 796 of a right eye, from `mi1_visual_data.csv` of flywire-tools).
They are kept in `holocore/eye_field.npz`, and
```
python -m holocore.eyes                 what that file holds
python -m holocore.eyes AXES.csv        make it again from a table of axes
```
The table of axes is a csv file with a line for each ommatidium and the
columns `side` (left or right) and `optical_x`, `optical_y`, `optical_z`:
x ahead of the fly, y to its left, z up. The two eyes are taken to be mirror
images of each other: the outline of the left eye is drawn around its own
axes and those of the right eye in a mirror, and the right eye gets the same
outline in a mirror. So the field is the same to the left and to the right,
and what differs between the two eyes of the one fly is averaged out
(`--each-eye` draws each eye around its own axes instead). An outline is
drawn in three steps (`outline` in `holocore/eyes.py`), each with a number
that can be given:

| | default | |
|---|---|---|
| `--reach` | 10 | a direction with no axis within so many degrees is outside the eye. More than the widest gap between neighbours, so that no hole opens inside |
| `--margin` | 2.5 | how far past its outermost axes an eye sees: about half the angle between neighbours |
| `--smooth` | 8 | the outline is smoothed over so many degrees: bumps and dents smaller than about twice that go, and a straight edge stays where it is. 0 follows the single ommatidia at the edge, 12 and more makes the zone of both eyes a nearly straight strip |

With these each eye sees 44 percent of all directions, both see 7 and
neither 19. The zone of both eyes is not the lens shape that was drawn here
before: it is a strip that is narrowest just below the horizon and widest
high up and low down. It reaches so far to either side of straight ahead:

| elevation | to either side | wide |
|---|---|---|
| 75 | 17.4 | 34.8 |
| 60 | 17.4 | 34.8 |
| 45 | 14.6 | 29.2 |
| 30 | 11.4 | 22.9 |
| 15 | 10.4 | 20.7 |
| 0 | 10.0 | 20.0 |
| -15 | 8.3 | 16.5 |
| -30 | 10.7 | 21.4 |
| -45 | 16.7 | 33.4 |
| -60 | 16.3 | 32.7 |

It reaches from 71 degrees below the horizon to straight up. Behind the fly
neither eye sees: at the horizon from 158 degrees to either side, and lower
down much more (from 126 degrees at 60 below). Of the axes, 99.8 percent lie
inside the outline of their own eye (three of the right eye are up to 1
degree outside, where the smoothing rounds a corner), and of the 327
ommatidia that have an axis of the other eye within 3.5 degrees, 98 percent
lie in the zone of both. The axes are directions only, as for a screen that
is far away next to the 0.7 mm between the eyes. Up and ahead are those of
the table of axes.

The outlines that were here before are still there as `shape = simple`: a
handful of angles (`FIELD` at the top of `holocore/eyes.py`) that were read
off two renderings of the same ommatidia with their axes drawn as rays, with
the zones narrowing like a cosine above and below the horizon. That shape
was a guess, and the axes do not bear it out. It is what is drawn if
`eye_field.npz` is not there.

What it is not: it takes the fly to be upright in the middle of the
viewports and only to turn, as on the tether. It shows which part of the
stimulus falls where in the field of view, and not what the eye makes of it:
there is no blur and no sampling by the ommatidia in it. It is as sharp as
the small pictures of the viewports (192 pixels each) and a table in steps of
a quarter of a degree. Where the fly faces among the viewports is taken from
how the surround is lined up with the video (`surround_turns` and
`surround_mirror`): the fly faces what the surround shows on the side of the
video that its head points to. If the surround is lined up wrongly, so is
this.

**The settings of the camera** are in the `camera` menu, next to `display`:
exposure, frame rate, gain, gamma and black level, each with its automatic
mode or its switch where the camera has one. The menu shows what the camera
says it has, with the range of each as it is now: the longest exposure, for
one, follows the frame rate. A setting that cannot be changed now is gray
(an exposure while the automatic exposure is on, a gamma while gamma is
switched off).

- A change goes to the camera right away, between experiments. During an
  experiment the settings stay as they are, and the console says so.
- A change of the frame rate stops the camera for a moment and starts it
  again, and the tracking is set up for the new rate (the window of the wing
  strokes and of the angular velocity are times, so they hold more or fewer
  frames).
- The values are kept in `camera_settings.json`, next to
  `video_player.config`, and set again whenever the camera starts.
- Every data file says how the camera was set: `camera_exposure` (ms),
  `camera_frame_rate`, `camera_gain` (dB), `camera_gamma` and so on are among
  its attributes, and in the record of the run.
- The synthetic fly has the same menu, with values of its own in the same
  file, so the menu can be tried at a desk: a short exposure shows its wings
  where they were, a long one blurs them, gain and gamma change how bright
  its frames are. With wings it takes 10 ms to draw, so it does not get
  beyond about 100 frames a second on a laptop. A video file has no settings.

The part for the real camera (PySpin) has not run yet: there was no camera
at hand when it was written. It was only tried against a stand-in. Which
settings the menu offers is a list at the top of
`holocore/camera_settings.py`. The region of the sensor and binning are not
in it, because they change the size of the frames.

### Settings that stay, and batch files
Options that are the same every time can go into a settings file. Copy
`holocube_settings.example.ini` to `holocube_settings.ini`, in the folder
you start from, and fill it in:
```
[run]
camera = auto
viewport = magno_viewport.config
daq = DAQ.ini
archive = \\labserver\holocube_archive
wings = yes
```
Each line under `[run]` is an option of `run_magno.py` without its dashes,
and `run_gui.py` reads the same file. What you give on the command line
counts over the file, `--archive none` switches off an archive that the file
names, and `--no-settings` leaves the file out for one run. The file is kept
with every run, like the other config files, so no password belongs in it.
Without a `holocube_settings.ini` everything is as before.

The folder `batch` has files to double click, or to drag a file onto:

| file | what it does |
|---|---|
| `rig.bat` | the window on the rig, with the settings file |
| `desk.bat` | the window at a desk: a synthetic fly with wings, no settings file, data in `desk_data` |
| `desk_video.bat fly.mp4` | the same with a video of a fly, at its own frame rate |
| `play.bat` | play a recording (drag an h5 file onto it, or it asks) |
| `old_recordings.bat FOLDER` | make playback files for recordings that magnocube made (see below) |
| `check.bat` | check a data file, a video or a seal (drag it onto it) |
| `runs.bat` | the 20 newest runs in the database. `runs.bat --user sam --since 2026-12-01` looks for some |
| `ledger.bat` | check the chain of the ledger, and say what waits to go online |
| `build.bat` | the window that builds experiments |
| `phone.bat` | the stimulus on a phone or another device (see below) |

They use the Python of `.venv` if there is one, and whatever follows on a
command line goes to the program.

### What it needs
```
pip install -r requirements-magno.txt
```
and `ffmpeg` on the path, to read and store videos. The camera needs PySpin,
which comes with FLIR's Spinnaker SDK, and the DAQ needs `nidaqmx`. Neither is
needed with `--camera dummy`. The live video display and `run_gui.py` need
`pyqtgraph` and `PyQt5`, and `run_magno.py` runs the experiments without
them.

### Using the code from an analysis
The `holocore` package can also be installed, so that an analysis reads
the recordings with the code that made them, on a computer that has
nothing of the rig. From a copy of this folder:
```
pip install .
```
or from another project, without a copy:
```
pip install "holocore @ git+https://github.com/jpcurrea/magnocube@holocube-integration"
```
This installs `numpy`, `scipy` and `h5py` and nothing that opens a window.
It needs Python 3.10 or later, and works with numpy 1.26 as well as 2.2.
These parts can then be imported:

| module | what an analysis gets from it |
| --- | --- |
| `holocore.playback` | `Recording(file.h5)`: the tests of a recording, their values, the heading, the wings and the events of every video frame (see [Playing a recording back](#playing-a-recording-back)) |
| `holocore.provenance` | `python -m holocore.provenance verify file.h5` checks a recording against its seal |
| `holocore.build` | the descriptions of experiments, and what each test of one shows |
| `holocore.camera` | the tracking itself: `PixelRing`, `WingTracker`, `KalmanAngle`, `TrackingTrial`, and `Camera` to track a video file again (with `ffmpeg` on the path) |
| `holocore.old_recordings` | the recordings that magnocube made |
| `holocore.tools` | m-sequences and the flash sequences |

The stimulus window, the GUI and the devices are extras:
```
pip install ".[rig]"        pyglet, pyserial, numpy-stl, pillow, pyqtgraph, PyQt5
pip install ".[stimulus]"   the stimulus window alone
pip install ".[gui]"        the window of run_gui.py and the builder
pip install ".[daq]"        nidaqmx
```
`pip install -e ".[rig]"` on the computer of the rig makes edits in this
folder take effect at once. Nothing has to be installed to run from this
folder: the two requirements files work as before. A pattern from a
picture file needs `pillow` in `holocore.build` too.

### A record of every run
`run_magno.py` keeps what is needed to show a stimulus again, and to check
later that the data are the data that were recorded. Nothing has to be added
to an experiment for this. Each data file that `TrackingTrial` saves gets
three more groups, and the datasets that were there before stay as they were:

- `video_frames` has one entry for every frame of the video. `time` is when
  the frame arrived, `event` marks the start and stop of each test and of the
  experiment, `test` is the row of that test in the other datasets (-1
  between tests), and `sample` is the column in that row that the frame went
  into. So the heading measured in video frame `i` is
  `camera_heading[test[i], sample[i]]`. The codes of the events are in the
  attribute `event_codes`: 1 start of the experiment, 2 start of a test,
  4 end of a test, 8 end of the experiment, 16 aborted. They add up when two
  fall on one frame. `[hc.camera.mark_event, 32]` in an experiment adds a
  code of your own.
- `events` has the exact time of each of those events.
- `provenance` has the seeds, the order the tests ran in, the text of the
  experiment script, and the hash of every file of code and every config
  file that was used.

Random patterns and test orders come from seeds. Each script is loaded with
the random number generators of numpy and python seeded from the session
seed, and each run of an experiment starts from its own seed. So draw random
numbers with `np.random` or `random`, as the example does, and the same
seeds give the same stimulus:
```
python run_magno.py --replay data/revolving_fbar/2026_12_24_13_30_21.h5
```
loads the experiments with the seeds of that file, and runs the tests in the
order they had. It warns if the script has changed since. To get the code
back as it was for that run, every version of every file that ever ran is
kept in `data/provenance/objects`:
```
python -m holocore.provenance show data/revolving_fbar/2026_12_24_13_30_21.h5
python -m holocore.provenance restore data/revolving_fbar/2026_12_24_13_30_21.h5 old_code
```

When an experiment ends, or is aborted, the data file and the video are
hashed. The hashes go into a seal, a small json file next to the data, and
into one more line of `data/provenance/ledger.jsonl`. Each line holds the
hash of the line before it, so a run cannot be changed, removed or put in
another place without breaking the chain:
```
python -m holocore.provenance verify data/revolving_fbar/2026_12_24_13_30_21.h5
python -m holocore.provenance ledger
```
A seal shows that the files have not changed since the experiment ended. It
cannot show that by itself to someone who doubts the whole computer, because
whoever can rewrite the data can rewrite the ledger next to it. For that,
give a folder that the people who run experiments cannot change:
```
python run_magno.py --archive Z:/lab_archive
python -m holocore.provenance verify data/revolving_fbar/2026_12_24_13_30_21.h5 --ledger Z:/lab_archive/ledger-RIG1.jsonl
```
Every sealed file and every ledger line is copied there as well, and nothing
there is ever overwritten. `--seed` sets the session seed, `--data` the data
folder, and `--no-record` turns all of this off.

**A copy of the ledger online.** The videos and the data can stay in the
lab and still be trusted if one thing is out of everyone's reach: the
ledger lines, a few hundred bytes for each run. The section `[ledger]` of
the settings file names a place for them:

```
[ledger]
kind = s3
endpoint = https://s3.us-west-004.backblazeb2.com
region = us-west-004
bucket = my-lab-ledger
lock_mode = COMPLIANCE
lock_days = 3650
```
`kind` is `s3` for object storage with Object Lock (Amazon S3, Backblaze B2
and others that speak the same protocol), `http` for an address that takes
each line as a POST, `folder` for a folder, or `none`, which is how it
starts. The key is not written in the file: it comes from two environment
variables, or from a file that the settings name. Give the rig a key that
can write and do nothing else.

- When a run is sealed, its line goes into an outbox
  (`data/provenance/outbox`) and from there to the place online. If the rig
  is offline the line waits, and is tried again after 5 s, 15 s, a minute, 5
  minutes and then every 15 minutes, also the next time the program starts.
- Nothing is sent while a test is recorded.
- For every line that arrived there is a receipt in
  `data/provenance/receipts.jsonl`, with the time that the other side gave.
- `python -m holocore.ledger_online status` says what waits, `send` sends it
  now, and `check` compares a ledger with what is online, line by line, and
  also says if something is online that is not in the ledger. With `s3`,
  `check` needs a key that can read, which is not the key of the rig.

Only the signing of the requests was checked against the outside world (the
two worked examples of the S3 documentation). The rest ran against stand-ins
on one computer: no line has gone to a real service yet.

### Finding runs
Every sealed run is also a row in a database, `data/provenance/runs.sqlite`:
who ran it (the user that was logged in), on which computer, when, which
experiment, the version of its script, the whole configuration, and the data
file and the video with their hashes.
```
python -m holocore.provenance query
python -m holocore.provenance query --user maria --since 2026-12-01
python -m holocore.provenance query --experiment "revolving fbar" --aborted
python -m holocore.provenance query --config tracking.experiment_parameters.genotype=CS
python -m holocore.provenance query --script revolving_fbar --settings
python -m holocore.provenance query --file 2026_12_24_13_30_21.mp4
```
Each line of the answer is a run:
```
2026-12-24T13:40:39-0800  maria  RIG1  revolving fbar  script 707ef7a80c5f  config 7854b83a7474  2026_12_24_13_30_21.h5, 2026_12_24_13_30_21.mp4
```
`script` is the version of the experiment script: the start of its hash,
which is also its name in `data/provenance/objects`. The same number means
the same text, and
```
python -m holocore.provenance cat 707ef7a80c5f
```
prints it. `config` is the same kind of number for the configuration. That
is the options `run_magno.py` was started with (`run.camera`, `run.freq`
...) and everything in the config file of the tracking as it was when the
experiment started (`tracking.video_parameters.thresh`,
`tracking.experiment_parameters.genotype` ...). `--settings` lists them, and
`--config KEY=VALUE` finds the runs that had a setting.

It is an ordinary SQLite file, with the tables `runs`, `files`, `sources`
and `config`, so anything that reads SQLite can open it, and so can
```
python -m holocore.provenance query --sql "SELECT user, experiment, count(*) FROM runs GROUP BY user, experiment"
```
The database is an index and not the proof. It can be deleted, and made
again from the ledgers, also from the ledgers of several rigs into one file:
```
python -m holocore.provenance db-import data/provenance/ledger.jsonl
python -m holocore.provenance db-import --database lab.sqlite Z:/lab_archive/ledger-RIG1.jsonl Z:/lab_archive/ledger-RIG2.jsonl
```
A ledger with a broken chain is not imported. `run_magno.py --database` puts
the database somewhere else, and with `--archive` a copy goes to the archive
with everything else.

### Playing a recording back
```
python run_gui.py --play data/revolving_fbar/2026_12_24_13_30_21.h5
python run_gui.py --play                                             asks for the file
```
opens the same window on a recording in place of the rig. It shows the video
frame by frame, each with the heading that was measured in it and with the
stimulus that the heading led to, drawn again around the fly. Nothing is
written to the recording, and no camera, projector or DAQ is needed, so this
works on any computer that has the data folder. With `what the fly sees` of
the display menu, the panel at the side shows that stimulus from where the
fly was, frame by frame.

The data file of a run on a phone (`..._web.h5`) is played in the browser
instead, by the page that drew it: `--play` and `batch\play.bat` see which
kind a file is and start that player (see "Playing a run back" under
"Stimulus on a phone or another device").

- The bar under the video is the whole recording, with a block for each
  test in the order they ran, and a red mark where a run was aborted. Click
  or drag in it to go to a moment.
- The line under it says where you are: the time, the video frame, the test
  and the parameters of that test (the single values that the script gave
  to `add_test_data`, like `bar_gain`).
- The ring histogram and the plots show the headings of the test up to the
  frame you are on, and the display options work as they do on the rig.
- The corner at the bottom right says whether the data and the video still
  match their seal: `seal: verified`, `seal: NOT VERIFIED` if a file has
  changed, or `seal: none` if there is no seal next to the file. The console
  has the details. This is the check of
  `python -m holocore.provenance verify`.
- `open`, in the bar at the top, plays another recording.

| key | what it does |
|---|---|
| space | play or pause. At the end, it starts again from the start |
| left, right | one video frame back or on. With shift, ten |
| up, down | the start of the next test, or of the one before |
| home, end | the first and the last frame |
| `[`, `]` | slower or faster, from a tenth of the speed to four times |
| escape | quit |

How the stimulus comes back: a second program loads the text of the
experiment script that is stored in the recording, with the seeds that are
stored with it, so random patterns come out as they were. It then runs the
test you are in from its start up to the frame you are on, with the stored
headings in place of the camera and the stored angles for the virtual
objects of `TrackingTrial`, and draws the walls into a picture in memory. On
the test recordings the picture differs from what the walls showed by less
than a tenth of one grey level out of 255, on average.

What to know about it:

- The script is the one in the recording, but holocore is the code as it is
  now. If a file of holocore that draws has changed since the recording, the
  console names it. `python -m holocore.provenance restore` gets the old
  code back if it matters.
- Each test is played from its own start. A script that carries something
  over from one test to the next in a variable of its own, and not in a
  virtual object, only comes out right when played through.
- The stimulus shown with a video frame is the one that was set from the
  heading of that frame. On the rig the walls show it one refresh of the
  projector later.
- The viewports are the ones of the recording. `--viewport` draws with
  another layout, like `desk_viewport.config` for a recording from the rig:
  `python run_gui.py --play FILE --viewport desk_viewport.config`. If the
  script reads other files from its folder, `--experiments` says where that
  folder is.
- The video is looked for next to the data file, where `run_magno.py` put
  it. Without the video, the data and the stimulus still play. A recording
  made with `--no-record` has no stored script, so its video and data play
  without the stimulus.
- A data file from before `run_magno.py` (from magnocube) has no
  `video_frames` group, so it does not play as it is. A playback file can be
  made for it (see *Playing recordings that magnocube made* below).
- The tracking settings on the right are the ones of the recording. Moving
  them changes the rings that are drawn, not the headings, which are the
  stored ones.
- A recording that has the wing strokes (one whose experiment used them, or
  stored them with `exp.record('wing_left', 'wing_right')`) plays with the
  wing lines in both views and the plots of L-R and L+R, drawn from the
  stored strokes. The center of mass is not in the data file, so it is
  measured again from each video frame: the subjective view and the hinge
  markers go by it, as they do live.

### Playing recordings that magnocube made
A recording from magnocube has no script and no seeds, its tests ran in a
random order that was not stored, and before 2026 it has no record of when
each video frame arrived. So it does not play as it is. `holocore.old_recordings` finds these
things from what is there, and writes a playback file for each recording:

    batch\old_recordings.bat C:\data\blurred_edge_CL_exp
    batch\play.bat C:\data\blurred_edge_CL_exp\playback\2025_06_03_15_29_31.h5

The first line takes h5 files or folders of them (each with its mp4 next to
it). The recordings are only read. The new files go in a folder `playback`
next to them, with the names of the recordings. A file that is there is
left as it is; `--again` makes the files that this program made again.

- **The script.** A recording in the folder `NAME` uses
  `magno_experiments/NAME.py`: a version of the script for holocore (see
  *Moving an experiment over from magnocube* below). `--scripts DIR` looks
  in another folder, `--script FILE` gives one script for all. If the old
  script is in the folder of the recordings, its text is kept in the
  playback file too (`provenance/original_script_source`).
- **The video.** The heading is measured again in every frame of the video,
  with the ring and threshold of the recording. The stored headings are the
  headings of some of those frames, in order, and their times are stored.
  The best fit of the one to the other, with the frames going at the pace of
  the clock, says when each frame was taken. It also gives the real frames a
  second of the video: `framerate` in the file is what the camera was asked
  for (the recordings of 2025 asked for 200 and hold 66 to 165).
- **The video, with stored frame times.** The recordings of 2026 store when
  each frame arrived (`camera_image_frame_arrival_timestamps`). Those times
  are used as they are, and no fit is needed. The video has about 90 more
  frames than there are times: they come after the last one, and go on at
  the same pace. The measured headings are still used, for two things: to
  find which frame each stored heading came from (in the recordings that
  were looked at, the frame before the newest one that had arrived, since a
  heading takes a moment to measure), and to check that the video and the
  times belong together.
- **The order of the tests.** Each test's stored values (`rot_gain`, `std`,
  `stim`, `velo` ...) are matched to the tests of the script.
- **The layout.** `--viewport FILE` is the viewport file to draw the
  stimulus with. It is copied next to the playback files. Without it the
  desk layout is used.
- `--freq` is what `hc.scheduler.freq` was (120). `--cache DIR` keeps the
  measured headings of each video, so that a second run is quick.

The playback file holds all that the recording holds, and `video_frames` and
`provenance` as a new recording has them. `camera_heading_smooth` is put back
in step with `camera_heading` (magnocube stored no smoothed value when there
was no new frame; the rows as they were are in `as_stored`).

How well the frames are placed was checked with recordings from
`run_magno.py`, where the true frame of each heading is known. With a real
fly at 143 frames a second: 76% of the headings on the right frame, 98%
within 2 frames, the worst 6 frames off; the time of a frame within about
10 ms of the true one (5% to 95%: -8 to +12 ms, worst 39 ms). It is less
good when the camera is slower than the stimulus loop.

A line with `CHECK` says that in some tests the stored headings are not the
ones measured now (more than 1.5 degrees apart in 5% of them, or more than
2% of them with no frame to go with). This is what a ring or threshold
that was changed after the start gives, since they are stored once, at the
start. In those tests the frames go by the clock and the headings only place
the test as a whole. In the same check with the video measured with other
settings, that kept the frames within about 0.1 s (0.7 s with headings 7
degrees off). The tests are listed in the file (`doubtful_tests`, with the
numbers of every test, in the attribute `alignment` of `video_frames`).

For a recording with stored frame times, `CHECK` means something else: the
headings do not agree with those times. Either the fly turned a lot and the
stored headings follow the measured ones at no number of frames behind, or
at an unusual one, or one test differs from the rest. Usual is 0 to 2 frames
behind the newest one, or up to the frames of two steps of the stimulus loop
where that loop ran slower than the camera. That is
what frames missing from the video, or a video of another recording, would
give. The times of the frames are then not to be trusted. A ring or
threshold that was changed does not cause it: the usual difference between
stored and measured headings is taken off first (`heading_offset` in
`alignment`). With a fly that hardly turned there is nothing to check, and
the line says so.

The scripts in `magno_experiments` for this are `blurred_edge_CL_exp.py` and
`blurred_edge_OL_exp.py` (2025), and `blurred_edge_blur_exp.py`,
`blurred_edge_blur_mseq_exp.py`, `blurred_edge_speed_CL_exp.py`,
`blurred_edge_speed_OL_exp.py` and `blurred_edge_speed_exp.py` (2026). They
draw what the recordings showed, also where that was not what was meant: in
the speed scripts the edge turns the same way in every test (see the note at
the top of each).

What a playback file is not:

- It is not a record of the day. It is marked `reconstructed`, it has no
  seal and it is not in the ledger or the database.
- The stimulus is what today's version of the script draws. A script that
  draws random patterns gets new ones, as no seed was stored.
- The stimulus is drawn at the times of the stored headings. If the rig
  showed it late or at another rate than `--freq`, the file cannot tell.
- The reference lights are set as the script sets them and drawn in the
  stimulus window. The small pictures of the viewports in the main window
  show the scene only, so the lights are not seen there.

### Wing strokes and saccades
```
python run_gui.py --wings
```
also measures the stroke of each wing in every camera frame. An experiment
that uses a wing signal (below) turns this on by itself.

**What is measured.** A ring around the fly crosses both strokes. Where a
wing passes, the picture on that ring is a little darker than the
background, which is learned while the camera runs: the brightest value
that each pixel had in about the last 20 minutes. On each side, going from the
head towards the tail, the first lasting step into the dark is the front
edge of the stroke. The amplitude of a wing is the angle of that edge
counted from straight back: 0 points at the tail, 90 straight out to the
side and 180 at the head, so a wing that reaches further forwards has a
larger one. It is an angle about the center of the ring, which is the
center of the frame, and not about the hinge of the wing (for that, see
below). A leg or a bristle is too narrow to count, and where there is no
edge (the fly is not flying, or the ring misses the wings) the amplitude is
not a number. That is also so for many frames in the first seconds after the
camera starts, while there is no background yet: with the synthetic fly,
about half of the frames for 3 s.

**Angles about the wing hinges** are there if you want them. An angle about
the center of the ring is smaller than the angle of the wing about its
hinge, and it changes by about four fifths of what the stroke changes by at
the hinge. To measure about the hinges, tick `wing angles about the hinges`
under the markers in the panel beside the video, or set it in
`video_player.config`:
```
[video_parameters]
wing_about_hinges = True
```
In the one recording that there is, this did not find saccades any better
(see "How well it does"), which is why it is not what you get to start
with. Every data file says which it holds: the attribute
`wing_angles_about` is `center` or `hinges`, and `wing_hinge_left`,
`wing_hinge_right` and `wing_r` are stored beside it.

The tracker cannot see the hinges: you show it where they are. With wing
tracking on, the panel beside the video lists three markers under the
sliders (wing hinge left, wing hinge right and neck), and the subjective
view, in which the fly keeps still with its head up, shows each as a dot of
the color beside its name. The lines of the two strokes start at the hinge
markers either way.

- Drag a hinge marker with the mouse onto the base of its wing. The boxes
  beside the name follow, and you can type into them instead.
- The numbers are pixels in the frame of the fly: from its center of mass
  (from the center of the frame if the center of mass correction is off),
  x towards the fly's left wing, which is to the right in that view, and y
  towards its head. So the markers stay on the fly while it turns and
  shakes on its pin. The center of mass is used as it is found in each
  frame: only the heading has a Kalman filter.
- A marker is saved to `video_player.config` (`[fly_markers]`) when you
  let go of it. Between experiments the camera measures about the new
  place within a second. It never changes in the middle of a test that is
  being recorded: then the new place counts from the next test.
- From each hinge a line goes to where the edge was found on the ring. In
  the subjective view the hinges keep still. The objective view shows the
  same hinges and lines where they are in the picture, so there they turn
  and shake with the fly. A gray line is the last edge that was found,
  while there is none.
- The strokes are measured between experiments too, so the lines and the
  plots are there to set things up before anything runs.

**Setting the ring.** With `--wings` the video display has a fourth slider,
`wing r`. Move it until the ring crosses both strokes clear of the body and
the legs, and the two lines sit on the front edges of the strokes. One
plot shows the difference and the sum, in degrees: left less right is the
blue line, with its numbers on the blue axis, and left plus right is the red
line, with its numbers on the red axis across from it. With the time
running up the plots, the blue axis is at the bottom and the red one at the
top.

**Frame rate and exposure.** What matters is the exposure, and not the
frame rate. With a long exposure, as at 60 to 120 frames a second, every
frame holds whole wingbeats blurred into a wedge, and the edge of the wedge
is the amplitude. With a short exposure at a high frame rate, every frame
catches the wing somewhere in its stroke, and the amplitude is how far
forwards the edge came in the last wingbeats. Both are the same measurement
with a different window: the furthest edge of the last `wing_window`
milliseconds, and never of less than one frame. The default of 10 ms is
about two wingbeats: one frame at 60 or 120 frames a second, two at 200 and
five at 500. For a slower wingbeat, or a noisy picture, make it longer in
`video_player.config`:
```
[video_parameters]
wing_window = 20
velocity_window = 25
```
`velocity_window` is for the angular velocity of the fly, `angular_velocity`
in radians a second, which is the slope of the raw headings of the last 25
ms (and of at least three camera frames).

The ring that the wings are looked for on is 9 pixels wide. `wing_thickness`
in `video_player.config` changes that, in pixels:
```
[video_parameters]
wing_thickness = 15
```
The ring stays centred on `wing_r`, so a wider one reaches as far inwards
as outwards, and it may leave the frame: the part outside is left out. The
value used is stored with the recording (`wing_thickness`, next to
`wing_r`). A wider ring makes little difference. On three recordings of the
blurred edge experiments, rings of 5, 9, 15, 25 and 40 pixels found both
wings in the same share of the frames, and the scatter of left less right
from frame to frame fell by a few percent at most from 9 to 40 pixels: the
rings see the same scatter (their changes from frame to frame correlate
0.95 and more in two of the three recordings), because it is in where the
wing is when the frame is taken and not in the pixels. A wing trigger found
the same saccades with the same delay. In one recording the 25 and 40
pixel rings were worse, with more frames far from the rest. The cost grows
with the width, from 0.5 ms a frame at 9 pixels to 1 ms at 40. To make the
strokes steadier, lengthen `wing_window` instead.

**Left and right** are those of the fly as the video display shows it, seen
from below. A fly turns away from the wing with the larger stroke, so left
less right is positive when it steers to its right, which is towards
smaller headings in the data file. If the optics of a rig mirror the
picture, left and right are swapped: check once with a fly that turns, and
see that L-R goes up as the heading in the data goes down.

Left less right shows 20 degrees either side of 0, over the same stretch
of time as the plot of the heading, and a time is at the same place in both
plots. Left plus right fits whatever is there: the red line is moved and
stretched to fill the plot, which is why it needs numbers of its own. With
the time running up, the plots stand beside the views and take a third of
the width of the display at most. For another range of left less right, or 0
for a range that fits whatever is there, set it under `[video_parameters]`
in `video_player.config`:
```
wing_diff_pad = 30
```

**How well it does**, as far as it could be measured without the rig:

- It costs 0.3 to 0.45 ms for each camera frame on a laptop, with no GPU.
  Finding the heading costs about 0.6 ms.
- On a recording of a fly at 200 frames a second, both edges were found in
  99% of the frames once the background was learned, and left less right
  was steady to about 2.5 degrees between saccades as angles about the
  center, and a third more than that about the hinges.
- In the same recording the wings come first. The cross correlation of
  left less right with the angular velocity is largest with the wings 6 ms
  ahead (4 to 8 ms over the 34 saccades of one minute), and left less right
  is half way up 8 ms before the velocity is. It always had the right sign.
- That lead only shows once the wingbeat is filtered out of both. At 200
  frames a second the heading has a ripple of 53 to 56 Hz, and left less
  right, which is measured from the body axis, has it too. It is the
  wingbeat seen at the wrong frequency (aliased): 254 Hz most likely, since
  an older recording at 480 frames a second has its wingbeat at 234 or 246
  Hz, though 146 Hz fits the ripple as well. An exposure as long as a
  wingbeat (4 to 5 ms) may blur it away. That is not tried.
- In real time the lead is worth about one frame. With thresholds that
  each give one false alarm in 10 s of quiet flight, and angles about the
  center, 13 degrees on left less right found 25 of the 34 saccades, 5 ms
  sooner than 174 degrees a second on the velocity, which found all 34. So
  `build.saccade(by='either')` is the one to start with (below), and 300
  degrees a second, the default, is on the safe side.
- None of that is before the saccade begins. Counted from the onset of
  the turn (where the velocity, smoothed both ways, passes a quarter of its
  peak: 22 ms before the peak), the wing trigger at 12 degrees fired 7 ms
  after it (the median of the 27 it found; 2 of them before the onset),
  with the body 6 degrees into a turn of 37. The velocity trigger at 300
  degrees a second fired 17 ms after the onset, 11 degrees into the turn.
  Saccade by saccade the wings fired first in 19 of the 27, by 10 ms. The
  mean of left less right and the mean velocity both leave their levels
  within one frame (5 ms) of the onset, so the wings are ahead in how soon
  they are clear of the noise and not in when they start. A lower
  threshold on the velocity gets most of that: 200 degrees a second fired
  14 ms after the onset, found all 34 and gave no false alarm in 40 s of
  quiet flight.
- About the hinges, in that recording, a saccade shows more (18 degrees in
  left less right against 15.5) but so does everything else, and it finds
  no more saccades than about the center. What matters more is how long a
  mean the trigger measures from, because left less right drifts with
  where the fly points (next point). Saccades found of the 34, with the
  threshold that gives one false alarm in 10 s, and in brackets one in 2 s:

  | measured from the mean of the last | about the hinges | about the center |
  |---|---|---|
  | second | 18 at 19.5 degrees (24 at 15.5) | 25 at 13 (28 at 10.5) |
  | quarter second | 24 at 14.5 (31 at 11) | 27 at 11 (32 at 8.5) |
  | tenth of a second | 27 at 13 (32 at 9.5) | not tried |

  So `build.saccade(by='wings')` measures from the last quarter second
  (`baseline=.25`), and its 12 degrees is a little over what gave one
  false alarm in 10 s about the center. About the hinges, 15 is the
  number to start from.
- Left less right does not come back to where it was after a saccade. It
  settles on the other side of where it went in the turn: 3.8 degrees
  (give or take 0.7) higher after the 18 turns to the left, 3.5 (1.1)
  lower after the 16 to the right, about the center, and twice that about
  the hinges. So it is the same for both directions, 0.1 degrees for every
  degree turned, and most of it is still there a second later. Said
  another way, quiet left less right goes with where the fly points. It
  does so about the fly's own pivot too, so it is not from where the ring
  sits. Whether the fly does that or the lighting does is not known.
- A filter on the center of mass does not help the hinge angles. It jumps
  by about 3 pixels from frame to frame in that recording, but in a
  saccade it swings around the pivot, and a Kalman filter or a trailing
  mean trails behind it: no more saccades found, or fewer.
- The body is steadier seen from its center of mass, which is why the
  hinges are counted from there: the thorax moved 2 to 5 times less than
  seen from the center of the frame. That fly is large in the picture (360
  pixels long), it turns about a point 14 pixels from the center of the
  frame, and its center of mass is 55 pixels behind that point.
- Against a synthetic fly whose wings turn about the same hinges, a stroke
  that grows by 40 degrees measures 40 to 41 about the hinges and 32 about
  the center. With that fly 12 pixels off the center, a wing that keeps
  still reads the same within 0.3 degrees about the hinges at every
  heading, and wanders over 5.7 degrees about the center. This checks the
  arithmetic, and not that a real wing turns about the marker.
- The recording is compressed so that three frames of every four hold
  almost nothing new. The camera gives the tracker whole frames, so the
  rig may do better than this.
- Against a synthetic fly with known strokes, the amplitudes come out 4 to
  6 degrees small with a long exposure, because the edge of a blurred
  stroke is found at half its height. Both wings have the same error, so
  it is not in their difference.
- On an old, heavily compressed recording at 480 frames a second it worked
  with a window of 20 ms or more, with gaps, and with a noise of 10 to 20
  degrees in left less right.

### Head angle from a pose model: a skeleton
`holocore/pose_tracker.py` is the start of tracking the body and the head
with a DeepLabCut model (super_fly) through DeepLabCut-live. The model runs
in a thread of its own on the newest frame, so the closed loop, which stays
on the rings, never waits for it. It gives two signals for scripts,
`head_angle` and `pose_heading`, that can be stored
(`exp.record('head_angle')`) or used in a trigger; without a model they are
nan.

```
python run_magno.py --pose path/to/exported_model
python run_magno.py --camera dummy --pose fake
```
The second line is a stand-in for the model that only knows the synthetic
fly, whose head it swings by 10 degrees, to try a script that uses the head
angle at a desk.

It is a skeleton: it ran with that stand-in, and the part that calls
DeepLabCut-live has never run. It needs the exported model, the names of its
points (a list at the top of the file) and a computer with the graphics
card. To find out first how fast the model is there:
```
python -m holocore.pose_tracker benchmark path/to/exported_model fly.mp4
```
The window does not plot the head angle yet.

### Writing an experiment
`holocore.build` writes the parts that every experiment on the tether has, so
that a script only says what is different about it: the stimuli and the
tests. This is the whole of `magno_experiments/revolving_fbar_build_exp.py`,
which shows the same stimuli and stores the same data as the 176 lines of
`revolving_fbar_exp.py`:
```python
from holocore import build

exp = build.Experiment('revolving fbar build', duration=10)

# two cylinders around the fly, the bar in front of the background
stripes = build.random_stripes(512)
exp.cylinder('bg', stripes, dist=2)
exp.cylinder('bar', stripes.window(width=30, center=90), order=1)

# 2 background gains x 2 bar gains x 2 bar velocities = 8 tests
for bg_gain in (build.CLOSED, build.OPEN):
    for bar_gain in (build.CLOSED, build.OPEN):
        for velocity in (-180, 180):
            exp.test(bg=bg_gain,
                     bar=build.motion(bar_gain, velocity=velocity, start=180))

exp.add()
```
The `Experiment` starts and stops the video, makes the data file, reads the
heading on every frame, turns each stimulus with a virtual object of the
same name, and stores the parameters and the angles of every test. The
script ends with `exp.add()`, which gives it all to the scheduler. If that
line is missing, the experiment has no button and the console says so.

Angles are in degrees here, and velocities in degrees a second. The data
file holds radians, as the files of magnocube always did.

**Stimuli.** Each one gets a name, which is also the name of its data.

| | |
|---|---|
| `exp.cylinder(name, pattern)` | a pattern wrapped around the fly. `order=1` draws it in front of one with `order=0`, `dist` is its radius, and `bottom` and `top` its elevations |
| `exp.points(name, num, extent)` | a cloud of dots in a ball of radius `extent`, for optic flow. `size` is the size of a dot in pixels (2), and `color` a gray from 0 to 1, a name, or red, green and blue |
| `exp.spot(name, size=8)` | a disk that the fly sees as a circle of `size` degrees wherever it is put, of the brightness `value` (0 to 255). A test gives it a place and a jitter (below) |
| `exp.patch(name, wavelength=25, tf=1)` | a grating that drifts, `tf` stripes a second, and fades out from its middle (`window` is the standard deviation in degrees). It has a `contrast` and an `orientation`, and is straight ahead unless a test gives it an `azimuth` and an `elevation` |
| `exp.stimulus(name, stim)` | any holocore stimulus that you made yourself (see below) |

**Patterns**, for cylinders. A pattern is a brightness from 0 to 255 for each
column around the fly.

| | |
|---|---|
| `build.random_stripes(512)` | light and dark stripes in a random order (an m-sequence) |
| `build.grating(period=30, kind='square')` | stripes that repeat every `period` degrees, `'square'` or `'sine'`, between `low` and `high` |
| `build.bar(width=30, value=0)` | one bar, with nothing around it so that a cylinder behind it shows, or on a cylinder of the brightness `around` |
| `build.edge('off', at=180)` | one sharp edge, and a ramp all the way around from its one side to its other. Moving to the right, an `'off'` edge darkens what it passes and an `'on'` edge lightens it |
| `build.mask(value=0, center=180, std=30)` | one brightness all around but for a window with soft sides, through which a cylinder behind it shows |
| `build.uniform(128)` | the same brightness all around |
| `build.image('trees.jpg')` | a picture file in grays, looked for next to the script and then in the folder that the program was started in. `mirror=True` swaps left and right. `build.image('natural_images/*.jpg', index=3)` is the fourth file of that pattern, in the order of the names |
| `build.pattern(array)` | your own values, one for each column, or rows of them |
| `a.window(width=30, center=90)` | a piece of the pattern `a`, picked at random, with nothing around it: a bar that only shows when it moves against `a` |

**Tests.** A test shows the stimuli that it names. Each gets a gain, or a
`build.motion` for more:
```python
exp.test(bg=build.CLOSED, bar=build.motion(build.OPEN, velocity=90))
exp.test(bg=True, duration=30)                 # the gain bg was made with, for 30 s
exp.test(dots=build.motion(build.CLOSED, thrust=.02))
exp.rest(duration=3, bg=build.CLOSED)          # what shows between the tests
```
| in a motion | what it does |
|---|---|
| `gain` | `build.CLOSED` (-1): the stimulus stays where it is while the fly turns. `build.OPEN` (0): it turns with the fly, so it stays put on the eye. Any other number works too |
| `velocity` | it revolves this fast on top of that, in degrees a second |
| `start` | where it starts from, in degrees from where the gain alone would put it. `'random'` draws an angle for each test when the script loads, and stores it |
| `anchor` | what `start` is counted from. `'test'` (the default): the heading of the fly as the test starts, so every test starts with the stimulus at the same place on the eye. `'experiment'`: the heading when the experiment started, so a closed loop stimulus is at the same place in the room in every test. `'arena'`: the camera, so `start` is an angle in the room |
| `delay` | the velocity starts this many seconds into the test |
| `wave` | a motion that repeats or wanders, from `build.wave(...)` (below) |
| `angles` | any other motion: an angle for each frame of the test, added to the rest, as in `angles=20 * np.sin(...)` to wag |
| `thrust`, `slip`, `lift` | for points: how far the fly travels through them on each frame, forwards, to its right and up (below) |
| `direction` | for points: turns that travel, in degrees to the right of where the fly faces. With 90 a thrust is a flight to the right |
| `relative` | for points: `False` keeps the direction of travel that the test started with, whatever the fly does |
| `pitch`, `roll` | for points: they turn about the other two axes of the fly, in degrees a second. Not closed loop: a fly on the tether only turns in yaw |
| `azimuth`, `elevation` | for a spot or a patch: its place, in degrees to the right of straight ahead and degrees up |
| `jitter` | for a spot: random steps about its place, from `build.jitter(...)` |
| `path` | for a spot: where it goes during the test, from `build.tracks(...)` or `build.path(azimuths, elevations)` |
| `blur`, `contrast` | for a cylinder: its pattern is blurred by a gaussian of `blur` degrees and brought to this `contrast` (0 to 1) for the test. The contrast can also be a `build.wave('dip', ...)` that goes down and comes back during the test |
| `wingbeat` | for a fly on a rigid tether: the stimulus is turned on each frame by this many times the left less right signal of the wingbeat analyzer |
| `hidden` | it moves but is not drawn, until a `when` of the test shows it |

**Flying through dots in closed loop.** Give the dots a gain and a thrust:
```python
exp = build.Experiment('flow', duration=10)
exp.points('dots', 2000, extent=5)
exp.test(dots=build.motion(build.CLOSED, thrust=.02))             # flight forwards
exp.test(dots=build.motion(build.CLOSED, thrust=.02, slip=.01))   # and to the right
exp.test(dots=build.motion(build.OPEN, thrust=.02))               # the same flow whatever the fly does
exp.test(dots=build.motion(build.CLOSED, thrust=.02, relative=False))
exp.add()
```
The gain says what a turn of the fly does to the dots, as for any stimulus:
with `CLOSED` they stay where they are in the room. The thrust, slip and
lift say how far the fly travels on each frame, along its own axes:
forwards, to its right and up. Forwards is where the fly faces on that
frame, so it steers its way through the dots by turning. With
`relative=False` forwards stays where it was when the test started, and
the fly travels one way through the room whatever it does. With a gain of
`OPEN` the dots turn with the fly, so the flow on the eye is the same
whatever the fly does. The distances are in the units of `extent`: a thrust
of .02 at 120 frames a second is 2.4 a second, through a ball of radius 5.
The dots do not come back, so a long flight comes to the end of them: make
the ball larger or the test shorter.

The work is done by `update_position` of a `VirtualObject` in
`holocore/camera.py`, whose docstring has the sums. A script of your own
can use it without `build`: `vo.add_motion(position_offsets=[0, 0, .02])`
gives the object its step for every frame (how far the world slides past
the fly, x to its right, y up and z to its back, so a flight forwards is a
step along z), and `[vo.update_position]` in the middles takes it. The
stimulus has to be made with `observer_frame=True`, so that it is moved
first and then turned about the fly.

**Waves.** `build.wave` is a motion that repeats or wanders, added to the
angle of the stimulus:
```python
swing = build.wave('triangle', amplitude=15, frequency=2, delay=1)
exp.test(bg=build.CLOSED, bar=build.motion(build.OPEN, wave=swing))
```
| kind | what it does |
|---|---|
| `'sine'`, `'triangle'` | from 0 up to the amplitude, down to minus the amplitude and back, `frequency` times a second |
| `'sweep'` | from 0 to the amplitude and back to 0, at an even speed |
| `'sawtooth'` | from minus the amplitude to the amplitude, and a jump back (`rising=False` for the other way) |
| `'step'` | the amplitude, from the `delay` on |
| `'steps'` | a step of the amplitude on every frame, to one side or the other as an m-sequence says: a velocity that is white noise. `hold` is the number of frames that a step lasts, `power` the length of the sequence (2 ** power - 1 steps), and `shift` where in it to start |
| `'walk'` | the same, brought to reach as far as the amplitude |
| `'dip'` | for a contrast: 1, down by the amplitude over `ramp` seconds, there for `pause` seconds, and up again |

**What else a test has.**

| in a test | what it does |
|---|---|
| `duration` | seconds. `'endless'`: until the experiment is stopped by hand. `'jitter'`, `'path'` or `'light'`: once through the jitter or the path of its spot, or the sequence of its light |
| `background` | the colour behind the stimuli in this test (red, green, blue and 1), or a `build.sequence(...)` for a flicker of the whole field |
| `light` | what the reference light does, with the device `light`: a `build.sequence('mseq', power=10)` for white noise by the frame, the name of a stimulus whose wave takes steps (on for a step one way, off for the other), a level from 0 to 1, or `False` |
| `odor` | with the device `odor`: `True` for the odor all through the test, or `(on, off)` in seconds into the test. Air the rest of the time |
| `data` | a dict of more to store with the test |

`build.Experiment(..., end_background=(0, 0, 0, 1))` is the colour that is
left when the experiment is over (mid gray without it), and
`exp.keep('male', True)` stores something about the whole experiment.

**Devices.** An experiment says what is connected, and `build` does what
each device needs. There are sets that go together, and each device can be
switched on or off, or given its options:
```python
exp = build.Experiment('flow', devices='phone')
exp = build.Experiment('plume', devices=build.devices('magnocube', odor=True))
exp = build.Experiment('noise', devices=build.devices('phone', light={'mode': 'off'}))
```
| set | what is in it |
|---|---|
| `'magnocube'` (the default) | the camera |
| `'phone'` | no camera, the DAQ and a reference light |
| `'rigid tether'` | no camera, the wingbeat analyzer |
| `'display only'` | nothing |

| device | what it does, and its options |
|---|---|
| `camera` | the heading of the fly, and the video. Without it the heading is 0 all the time, so a stimulus stays where its test puts it, and there is no video |
| `wings` | the wing strokes, from the same video (needs the camera) |
| `daq` | `record`: what it reads is stored in the data file. `pulse`: a digital output (`channel`, `value`) is high during every test. `sequence`: and follows the light of a test that has a sequence |
| `light` | a reference light of the viewport config file, for a photodiode. `index`: which one. `mode`: `'on'` lit during every test, `'number'` it flashes the number of the test, `'off'` only what a test says with `light=` |
| `odor` | the valves of the multiplexer: the channel of the `odor`, and of the `air` that is open the rest of the time |
| `wingbeat` | the wingbeat analyzer on the arduino. `scale`: what its left less right signal is multiplied by |
| `keys` | the arrow keys move the view, for looking around in a stimulus without a fly: `turn` degrees and `move` a frame. `thrust`: the view also flies forwards this far on every frame of a test |

The sets are in `PRESETS` in `holocore/build.py`, and are a first guess at
what each rig has: change them there. The camera of the phone rig, for the
wingbeats, is not there yet: switch it on with
`build.devices('phone', camera=True, wings=True)` when it is. A device that
the program was started without is a dummy that does nothing (the DAQ
without `--daq`, the valves without `--multiplexer`), so the experiment
still runs; the dummy of the wingbeat analyzer reads random numbers. Start
the program with `--camera none` if there is no camera at all, and with
`--arduino COM4` for the wingbeat analyzer.

**A spot at the places of a lattice.** To map receptive fields, a spot is
shown at one place after another and moves at random about each of them:
```python
exp = build.Experiment('spot lattice', duration='jitter', background=(1, 1, 1, 1))
exp.spot('spot', size=8, value=0)
steps = build.jitter(sets='velocity', speed=40, hold=2)
for azimuth, elevation in build.hex_lattice(spacing=16, margin=8):
    exp.test(spot=build.motion(build.OPEN, azimuth=azimuth, elevation=elevation, jitter=steps))
exp.rest(duration=1)
exp.add()
```
This is `magno_experiments/spot_lattice_exp.py`. The tests run in a random
order, as always (`--no-randomize` keeps the order of the script).

`build.hex_lattice` gives the places: the nodes of a lattice of triangles,
row by row.

| in a lattice | what it does |
|---|---|
| `spacing` | degrees from a node to its nearest neighbours |
| `azimuth`, `elevation` | the ranges that it covers, as `(from, to)`. Without them: all the way around, and all that the walls show |
| `margin` | keep this far from the ends of the ranges, so that the spot and its jitter stay inside |
| `on` | `'sphere'`: the spacing is in degrees as the fly sees them, so a higher row has fewer nodes. `'angles'`: in degrees of azimuth, the same number of nodes in every row |

A sphere cannot be covered by a lattice with the same distance everywhere.
With `'sphere'` the nodes of a row are `spacing` apart and the rows are
0.87 times `spacing` apart, but the rows do not stay in step: with 16
degrees a node is 13.9 to 16 degrees from its nearest neighbour.
`build.nearest(places)` gives that distance for every node.

`build.jitter` gives the random steps, from an m-sequence. Left and right,
and up and down, follow the same sequence a quarter of its length apart, so
that one does not tell the other.

| in a jitter | what it does |
|---|---|
| `sets` | `'position'`: each step puts the spot at `amplitude` degrees to one side of its place or the other, so it jumps. `'velocity'`: on each step the spot moves one way or the other at `speed`, so it wanders about its place without a jump |
| `amplitude` | for `'position'`: degrees from the place |
| `speed` | for `'velocity'`: degrees a second along each axis. With both axes the spot moves along a diagonal, at 1.4 times this |
| `hold` | the number of frames that a step lasts |
| `power`, `levels` | the sequence has `levels ** power - 1` steps: 511 with 2 levels and a power of 9. With 3 levels a step can also be 0: the spot at its place, or not moving along that axis |
| `which` | which of the sequences of that length |
| `axes` | `'both'`, `'azimuth'` or `'elevation'` |

With `'velocity'` the spot stays near its place because the sum of an
m-sequence does: over 511 steps it spans about 25 of them, over 127 about
13, over 2047 about 54. A step is `speed * hold / freq` degrees, so the
spot goes about 12.5 steps to each side with a power of 9: 8.3 degrees at
40 degrees a second with a hold of 2 and 120 frames a second. A longer
hold or a higher speed takes it further. `steps.reach(120)` gives how far,
and the builder window shows it as you type.

`duration='jitter'` makes a test last one round of its jitter. The steps
are in degrees as the fly sees them: a step to the side is as large high
up as it is at the horizon. A speed is right if the window really draws
`--freq` frames a second, as a step is taken on every frame that is drawn.

With `build.OPEN`, the default for a spot, the spot turns with the fly and
so stays at its place on the eye. Where azimuth 0 is on the rig is the same
question as for a bar (see "What to know about it" below): check it once.

**What is stored.** For each stimulus and each test: `<name>_gain` and
`<name>_orientation` (its angle on every frame), and `<name>_velocity`,
`<name>_start`, `<name>_thrust` and `<name>_position` if some test uses them.
The same goes for whatever else a motion says (`<name>_slip`, `_lift`,
`_direction`, `_relative`, `_pitch`, `_roll`, `_delay`, `_anchor`, `_blur`,
`_contrast`, `_wingbeat`, and `_wave` and `_path` as the text of their
arguments), and for the `background` and the `light` of a test, and its
odor as `odor_on` and `odor_off` (seconds into the test). The attribute
`devices` says which devices the experiment ran with.
For a spot there is `<name>_azimuth` and `<name>_elevation` (its place), and
with a jitter `<name>_jitter_amplitude` or `<name>_jitter_speed`,
`<name>_jitter_hold`, and `<name>_azimuths` and `<name>_elevations`: where
the spot was on each frame, to the right of straight ahead of the fly and
up, as planned (radians, like the other angles).
If a stimulus is not in every test there is `<name>_shown`, and its gain is
not a number in the tests without it. `start_test` and `stop_test` are the
times of each test. The values of each pattern are in the attribute
`<name>_vals`. A rest stores a row like a test does, and `is_test` says
which rows are tests. More can be stored with a test, as a number or a word:
```python
exp.test(bg=build.CLOSED, data={'odor': 'vinegar', 'flow': 1.5})
```

**Tests that change when something happens.** A test can change the gain
of a stimulus, or show or hide it, at the moment the fly does something.
This is `magno_experiments/saccade_gain_build_exp.py`, where the bar gets
another gain for 0.2 s each time the fly makes a saccade:
```python
turn = build.saccade(by='velocity', threshold=300)

for gain in (build.CLOSED, build.OPEN, -2):
    exp.test(bg=build.CLOSED, bar=build.CLOSED,
             when=build.when(turn, duration=.2, refractory=.3, bar=gain))
```
A **signal** is a number that is read on every frame: `heading`,
`angular_velocity`, `wing_left`, `wing_right`, `wing_diff` (left less right)
and `wing_sum`, in degrees and degrees a second. A **trigger** is true or
false on every frame:

| | |
|---|---|
| `build.saccade(by='velocity', threshold=300)` | the heading changes faster than this many degrees a second |
| `build.saccade(by='wings', threshold=12)` | the stroke of one wing is this many degrees over that of the other, measured from the mean of the last quarter second (`baseline=.25`), since no fly is quite symmetric and the difference drifts with where the fly points |
| `build.saccade(by='either', threshold=(300, 12))` | whichever of the two happens first |
| `build.threshold('wing_sum', below=200)` | any signal past a value: `above`, `below`, or `beyond` for either side of 0. `above=-20, below=20` is the band between them. `baseline` takes the mean of the last so many seconds away first, and `sustain` asks that it lasts |
| `build.either(a, b)`, `build.every(a, b)` | one of several triggers, or all of them at once |
| `build.trigger(function, name)` | a function of your own: it gets `read`, and `read('wing_diff')` is the value of a signal now |

`build.saccade(..., direction='left')` counts the turns to one side only.
`build.when(trigger, ...)` says what happens when the trigger turns true:

| in a when | what it does |
|---|---|
| `bar=build.OPEN` | the stimulus `bar` gets this gain. `bar=False` hides it, `bar=True` shows it, and `bar=build.change(gain=0, shown=True)` does both |
| `duration` | how long the change lasts, in seconds. Without it, for as long as the trigger stays true |
| `delay` | the time from the trigger to the change |
| `refractory` | after a change is over, the trigger is ignored for this long. It also has to turn false before it counts again |

A stimulus keeps its place when its gain changes: it carries on from where
it is, and it does so again when it gets the gain of the test back. To show
something only at a saccade, start it hidden:
`exp.test(bg=build.CLOSED, flash=build.motion(build.CLOSED, hidden=True),
when=build.when(turn, duration=.1, flash=True))`. A test takes a list of
whens too.

For every frame of every test the data file then has `<trigger>_on`
(whether its change was on) and the signals that the trigger read. For
every test it has `<trigger>_duration`, `_delay` and `_refractory`, the
threshold (as `<trigger>_beyond`, `_above` or `_below`, in radians like
every angle in the file), and `<trigger>_<stimulus>_gain` or `_shown`.
`exp.record('wing_left', 'wing_right')` stores more signals for every frame.
The playback turns the changes on at the frames where they were on, from
these data, so it does not depend on finding the saccades again.

A trigger is looked at once for every frame of the display. So a change
begins on the frame after the camera frame that gave it away: about one
frame of the display plus the delay of the camera.

**Kinds of your own.** A stimulus, a pattern, a signal or a trigger that is
not here goes in a file of your own next to the experiments, say
`magno_experiments/my_kinds.py`:
```python
import numpy as np
from holocore import build

@build.stimulus_kind
def disk(exp, name, sides=40, radius=.2, gain=build.CLOSED):
    """A disk in front of the fly."""
    stim = exp.hc.stim.Regular_Polygon(exp.hc.window, sides, rad=radius, init_pos=[0, 0, -1])
    return exp.stimulus(name, stim, gain=gain)

@build.pattern_kind
def checks(size=10, length=720):
    """Light and dark stripes of this many degrees."""
    azimuth = np.arange(length) * 360. / length
    return build.Pattern(np.where((azimuth // size) % 2 == 0, 255, 0).astype('uint8'))

@build.signal('wing_ratio', needs=['wings'])
def wing_ratio(exp):
    """The left stroke over the right one."""
    return exp.hc.camera.wing_left / exp.hc.camera.wing_right

@build.trigger_kind
def slow(limit=20, name='slow'):
    """True while the fly turns slower than limit (degrees a second)."""
    return build.threshold('angular_velocity', above=-limit, below=limit, name=name)
```
A script that has `import my_kinds` can then say `exp.disk('target')`,
`my_kinds.checks(15)`, `exp.record('wing_ratio')` and `my_kinds.slow(30)`.
The same names work as kinds in a description and show up in the builder
window, with a form made from the arguments of each function and from what
its docstring says about them. The file is kept with the data of every run
that used it, like the script, and the playback uses that copy. A new way
of tracking is added the same way: whatever it measures becomes a signal,
and triggers and `exp.record` can use it like the ones that are built in.

**Anything that is not here.** An `Experiment` takes the same lists of
`[function, arguments...]` as the scheduler does: `starts` and `ends` for
the experiment, and `starts`, `middles` and `ends` for a test. They run
after the ones that `build` makes. So a valve of the multiplexer opens for
one test like this:
```python
import numpy as np
import holocore.hc as hc

odor_on = np.array([False, True, False, False, False, False, False, False])
exp.test(bg=build.CLOSED, data={'valve': 1},
         starts=[[hc.multiplexer.set_channels, odor_on]],
         ends=[[hc.multiplexer.all_off]])
```
A stimulus of your own gets a virtual object with `exp.stimulus`:
```python
disk = hc.stim.Regular_Polygon(hc.window, num_sides=32, init_pos=[0, 0, -1])
exp.stimulus('disk', disk)                     # turned around the fly like a cylinder
exp.stimulus('thing', other, follow=None)      # or moved by your own middles
```
`follow` is `'ry'` (the turn around the fly), `'pos_rot'` (position and all
three turns, as points have) or `None`. And since the script is python, a
pattern can be worked out with numpy first and given to `build.pattern`.

**A script from a description.** The same experiment as plain data, in a
json file:
```json
{"name": "revolving fbar",
 "about": "A motion defined bar that revolves on a background of random stripes.",
 "duration": 10,
 "stimuli": [
    {"name": "bg", "kind": "cylinder", "dist": 2,
     "pattern": {"kind": "random_stripes", "length": 512}},
    {"name": "bar", "kind": "cylinder", "order": 1,
     "pattern": {"kind": "window", "of": "bg", "width": 30, "center": 90}}],
 "vary": {"bg.gain": [-1, 0], "bar.gain": [-1, 0], "bar.velocity": [-180, 180]},
 "fixed": {"bar.start": 180}}
```
```
python -m holocore.build fbar.json magno_experiments/fbar_exp.py
```
How long an experiment takes is worked out from its description:
```
python -m holocore.build web_experiments\spot_lattice_phone.json --length
spot lattice phone: 350 tests, about 12 min 6 s in all: 6 min 16 s of tests and 5 min 50 s of rests, at 120 frames a second (up to 18 min 9 s on a page that drops frames)
```
The builder window shows the same line under its count of the tests, and
`build.estimate(description)` gives the numbers. Every test runs once,
with a rest before it, and nothing in a test changes its length, so the
total is the same on every run. What can move it:

- A test that lasts one round of something (the durations `jitter`,
  `path` and `light`) is counted in frames, so its seconds go with the
  frames a second: `--length --freq 60` for a screen at 60. Tests in
  seconds do not change.
- On the phone such a test ends when the page has drawn all its frames.
  The server waits for that half the time of the test and half a second
  more at the most, which is the `up to` of the line. A description with
  the devices of the phone is counted this way.
- In the window of `run_magno.py` every test is a number of frames, so
  frames that come late make the experiment longer. That is not in the
  line. Without a rest, the window has 0.1 s between two tests.

Starting and saving are not counted, and a test that is `endless` has no
total.
A spot can have places and a jitter, as in
`magno_experiments/spot_lattice.json`:
```json
 "duration": "jitter",
 "stimuli": [{"name": "spot", "kind": "spot", "size": 8}],
 "fixed": {"spot.gain": 0, "spot.jitter": {"sets": "velocity", "speed": 40, "hold": 2}},
 "places": {"spot": {"spacing": 16, "margin": 8}}
```
`places` makes a test at every place, times the combinations of `vary`. It
holds the arguments of `build.hex_lattice`, or a list of
`[azimuth, elevation]` pairs.

The name in `places` can also be that of a choice, so that each of several
spots is shown at every place. `web_experiments/spot_lattice_phone.json`
does this for the folded phone, where the fly is held still:
```json
 "devices": {"preset": "phone"},
 "duration": "jitter",
 "background": [0.5333, 0.5333, 0.5333, 1.0],
 "stimuli": [{"name": "spot_c2", "kind": "spot", "size": 8, "value": 98},
             {"name": "spot_c4", "kind": "spot", "size": 8, "value": 119}, ...],
 "choose": {"spot": ["spot_c2", "spot_c4", "spot_c8", "spot_c16", "spot_c32"]},
 "fixed": {"spot.gain": 0, "spot.jitter": {"sets": "velocity", "speed": 40, "hold": 2, "power": 6}},
 "places": {"spot": {"spacing": 16, "azimuth": [-90, 90], "elevation": [-60, 60], "margin": 8}}
```
A dark spot of 8 degrees on a mid gray background, at 5 Weber contrasts
on a logarithmic scale: -1/2, -1/4, -1/8, -1/16 and -1/32.

| spot | value sent to the screen | darker than the background, in luminance |
|---|---|---|
| background | 136 | |
| `spot_c2` | 98 | 50.4 % |
| `spot_c4` | 119 | 25.1 % |
| `spot_c8` | 128 | 12.3 % |
| `spot_c16` | 132 | 6.3 % |
| `spot_c32` | 134 | 3.2 % |

The luminances are worked out for a screen that follows the sRGB curve,
and nobody has measured this phone: measure it with a photometer and put
the values right before trusting the contrasts, and switch off whatever
changes the picture by itself (adaptive brightness, the eye comfort
filter, vivid colours). A screen shows whole values only, and near this
background one value is 1.7 % of luminance, so the lowest contrast is two
values below the background and nothing lower than 1.7 % can be shown
this way. A background of 136 is used, and not 128, because these five
contrasts come out closest there (within 1.4 %).

Each spot is shown at 70 places for 126 frames each, which is 1.05 s when the
screen draws 120 frames a second and twice that at 60: 350 tests, about 12
minutes with the rests of 1 s. The lattice stays inside the two halves of
`phone_viewport_alt.config`, with room for the jitter (3.7 degrees). To
run it on the phone over USB:
```
batch\phone_usb.bat web_experiments\spot_lattice_phone.json
```

`web_experiments/spot_lattice_phone_on_off.json` is the same lattice for
cells that answer to both signs of contrast (T3, for one): next to the
five dark spots (`dark_c2` to `dark_c32`, with the values above) it has
five bright ones, so that the field for lighter and the field for darker
come out apart.

| spot | value sent to the screen | lighter than the background, in luminance |
|---|---|---|
| `bright_c2` | 164 | 50.8 % |
| `bright_c4` | 151 | 25.7 % |
| `bright_c8` | 144 | 13.3 % |
| `bright_c16` | 140 | 6.5 % |
| `bright_c32` | 138 | 3.2 % |

With 10 spots it is 700 tests, about 24 minutes. For a shorter one take
spots out in the builder: `dark_c2` and `bright_c2` alone take about 5
minutes. The same caution holds for the values (an sRGB curve that nobody
has measured), and one more: the brightness correction of the fold raises
the corners of the screen, and the value 164 runs into white where the
screen is seen at more than about 68 degrees of slant, which is only the
outermost corners.

The command above writes the script, which reads like the one at the top of
this section and can be changed by hand afterwards. There is one test for every
combination of the values in `vary`, and what is in `fixed` is the same in
all of them. `"rest": {"duration": 3, "fixed": {"bg.gain": -1}}` adds a
rest.

A key is `stimulus.what`, with `what` any of the things that a motion can
say. A wave, a jitter, a path and a sequence are written as their
arguments, and one argument can vary by itself with a third part to the
key. What belongs to the test and not to a stimulus has a key of one part
(`duration`, `background`, `light`, `odor`, `data`):
```json
 "devices": {"preset": "phone", "light": {"mode": "off"}},
 "fixed": {"bar.gain": 0, "bar.wave": {"kind": "triangle", "amplitude": 15},
           "light": {"kind": "mseq", "power": 10}, "duration": "light"},
 "vary": {"bar.wave.frequency": [1, 2, 4], "bar.start": [0, 90]}
```
`choose` makes a test for each of several stimuli in turn, for stimuli that
differ in what they are made of (an on and an off edge, patches of two
wavelengths). The name of the choice then stands for the stimulus:
```json
 "choose": {"edge": ["edge_on", "edge_off"]},
 "vary": {"edge.velocity": [-135, 135], "edge.blur": [0, 2.8, 11.2]}
```
What a test says about these stimuli is said about the choice: a key like
`edge_on.velocity` next to this choice is refused, since `edge_on` would
then be in the tests twice. In the builder window the boxes of such
stimuli are those of the choice.
Tests that are not one set of combinations go in groups. Each group has
its own `vary`, `fixed`, `places` and `choose`, and the `fixed` of the
description is in every group:
```json
 "fixed": {"bg.gain": -1},
 "tests": [{"about": "the bar", "vary": {"bar.start": [0, 90, 180, 270]}},
           {"about": "the background alone", "fixed": {"bg.wave": {"kind": "sine"}}}]
```
The docstring of `build.script` has the whole list of keys. Triggers go in
like this:
```json
 "triggers": [{"name": "turn", "kind": "saccade", "by": "wings", "threshold": 12}],
 "when": [{"trigger": "turn", "duration": 0.2, "set": {"bar.gain": 0}}],
 "vary": {"turn.bar.gain": [-1, 0, -2]},
 "signals": ["wing_left", "wing_right"],
 "extras": ["my_kinds"]
```
A trigger has a name, a kind and the arguments of that kind. Each entry of
`when` names its trigger and says what to set: `stimulus.gain` or
`stimulus.shown`. In `vary` and `fixed`, the keys for these are
`trigger.duration` and `trigger.stimulus.gain`. `signals` are stored for
every frame, and `extras` are the files of your own to import.

### Building an experiment in a window
```
python run_gui.py --build
python run_gui.py --build web_experiments/revolving_bar.json
```
or the button `build` of the main window. It makes the descriptions above
from forms, and shows the script that comes of them as you type.

New to it? [BUILDER_TUTORIAL.md](BUILDER_TUTORIAL.md) walks through the
window step by step, at a desk and without a fly: about 45 minutes, and two
experiments at the end of it.

Rest the mouse on any box, or on its name, and it says what the box is,
what to type into it, an example, and what an empty box means. The words
come from the docstrings of `holocore.build`, so a kind of your own gets
them too, from the docstring that you write for it.

- **experiment**: its name, the length of a test, the background during
  and after the experiment, what shows between the tests, the files of
  your own to load (`extras`), and the **connected devices**: pick a set
  to start from (magnocube, phone, rigid tether, display only), tick the
  devices that this experiment uses, and fill in the options of each. The
  description keeps the set and what differs from it.
- **stimuli**: add a cylinder, points, a spot, a patch, or a kind of your
  own. A cylinder gets a pattern, and a strip shows the pattern all the
  way around.
- **tests**: the gain, velocity and start of each stimulus. A stimulus is
  in the tests if it has a gain. Every box takes several values with commas
  between them, as in `closed, open, -2`, and then there is a test for
  every combination. The number of tests shows over the script, and under
  it how long the experiment takes in all (the line of `--length`, above). A spot
  also has an azimuth and an elevation, or, with a tick, a test at every
  place of a lattice. Another tick gives it a jitter. Under each form a
  line says what the numbers come to: how many places, how far apart, how
  long a round of the jitter is and how far it takes the spot. Type
  `jitter` as the duration of the experiment for tests of one round.
  `more...` under a stimulus adds a box for anything else that a motion
  can say (a delay, a thrust, a blur, an anchor...), and a wave or a path
  gets a form of its own. The box at the top holds what belongs to the
  test itself: its duration, background, light, odor and data. `choose`
  makes a test for each of several stimuli, and `split the tests into
  groups` makes groups of tests that each have their own boxes.
- **triggers**: add a saccade or a threshold, say how long its change lasts
  and what it sets for each stimulus, and tick the signals to store.
- **as text**: the whole description as json. Anything that the forms have
  no box for can be typed here, and `use this text` reads it back into the
  forms.

`save` writes the script, which gets a button in the main window the next
time that starts, and next to it the description as a json file, which
`open` reads again. `try` runs the experiment at once in a window of its
own, with a synthetic fly that turns in saccades, and keeps nothing. It uses
the layout of the rig, `magno_viewport.config`: without the projector that is
an ordinary window that holds the same viewports.

With `phone` under `start from` (the connected devices on the experiment
tab), `try` shows the experiment as the page of the phone draws it
instead, with no phone: it runs `python run_web.py description.json --try`
(see "Trying an experiment without the phone" under "Stimulus on a phone or
another device"), the browser of this computer opens the preview, and the
experiment starts in it. The preview is the picture that the phone is told
to show, in the shape of its screen; `v` in it goes on to what the fly sees
of that screen. A small window next to the builder has what the program
says and four buttons: `run again`, `abort`, and `the screen` and
`what the fly sees`, which each open one more preview. Closing that window,
pressing `try` again or closing the builder ends the program. Nothing is
stored. If the camera is ticked for the phone, a synthetic fly that turns
in saccades stands in for it, so that what follows the heading moves.

`adding your own` shows how to add kinds, as above. What the forms cannot
say can still be written: save the script and change it by hand. The
description is then no longer the same as the script, so opening it again
and saving would write over the changes.

What to know about it:

- Where a bar is at the start comes from two numbers: `center`, where the
  window or the bar is on its own cylinder, and `start`, how far the
  cylinder is turned. The example has the numbers of the magnocube script
  (90 and 180). Check on the rig where that puts the bar before trusting
  other numbers.
- The stimuli follow the smoothed heading, `camera_heading_smooth`, as they
  did in magnocube, and not the raw `camera_heading`.
- A test with `duration=np.inf` only ends when the experiment is aborted.
  It cannot have a `velocity`; give it the `angles` of one cycle.
- Random patterns come from the seeds that are stored with a run, so `--replay` and the
  playback make them again.
- In the playback, the frames of a rest are shown without a stimulus.

### The older experiments, as descriptions
`past_experiments/` has a description of each of 55 older hand written
experiments (bars, edges, gratings, optic flow in open and closed loop,
odor, the m-sequence tests of the phone), with notes for each on how close
it is to the old script, and an index in its `README.md`. They are a place
to start from: open one in the builder window, change it, and save it as
an experiment of your own.
```
python run_gui.py --build past_experiments\trans_along_azimuth.json
python -m holocore.build past_experiments\trans_along_azimuth.json magno_experiments\trans_along_azimuth_exp.py
```
None of them was run with a fly, and some old scripts did not do what
their names say: read the notes of one before taking data with it.

### Stimulus on a phone or another device

The stimulus can be drawn by a web page, on a phone or on anything else
with a browser. The computer keeps the camera. It tracks the fly, serves
the page, and sends the page every heading as soon as it is measured. The
page draws the stimulus with WebGL and applies the closed loop in every
frame of its screen, from the newest heading that it has. Nothing has to
be installed on the phone, and nothing new on the computer.

`run_web.py` starts without a camera unless `--camera` names one: the fly
is then held still, the heading is 0 all through, and no video is stored.

A page draws one flat screen, or several views side by side: the two
halves of a folded phone, each with the frustum and the pan that it has in
a viewport config file (see "The folded phone" below).

This is a first version. It was tested with a synthetic fly and a browser
on the same computer, and the page was opened on one Android phone over
the USB cable. It has not been tried on a rig, with a fly, or with a
photodiode (see "Limits" below).

#### Starting it

```
python run_web.py web_experiments/revolving_bar.json --camera dummy-saccades
```

or `batch\phone.bat`. It prints the addresses of the page and the list of
experiments:

```
camera      - dummy-saccades, 60 frames a second
page        - http://127.0.0.1:8765/
page        - http://192.168.1.20:8765/
screen      - fold (the first: a page gets it unless it asks): right, left of phone_viewport_alt.config, for 1768 by 2208 pixels
screen      - front: flat, 150 by 68 mm at 40 mm, pan 0   add ?screen=front to the address
1           - web revolving bar: 4 tests
ready
type the number of an experiment to run it, a to abort, f to flash the patch, q to quit
```

Type `1` to run the first experiment, `a` to stop it, `f` to flash the
patch for the photodiode, `q` to quit. `s` and `c` with numbers set the
brightness corrections of the screen (see "The brightness of the screen"
below), `p` opens a preview on this computer and `full` puts the page of
the phone in full screen (see "A preview, and full screen from the
computer" below). Several descriptions can be given;
each gets a number. A folder stands for every json file in it, and one
of those that a page cannot show is left out with a line that says why:
```
python run_web.py web_experiments past_experiments\facilitation_phone.json
```
`batch\phone.bat` and `batch\phone_usb.bat`, started without a
description, load every experiment for the phone this way: those of
`web_experiments`, and `facilitation_phone` and `mseq_test_phone` of
`past_experiments`, the two that were run on the phone before.

The experiments are descriptions: the json files that `holocore.build`
reads and that the builder window (`run_gui.py --build`) writes. Those
in `web_experiments` are for the phone: three examples
(`revolving_bar.json`, `saccade_gain.json`, `starfield.json`) and
`spot_lattice_phone.json`, `spot_lattice_phone_on_off.json` and `subspace_gratings.json` (see "Receptive
fields with gratings: a subspace" below). A description that you save into that folder
is in the list the next time a batch file is started.

| option | what it does |
|---|---|
| `--camera` | `none` unless you give one: the fly is held still, the heading is 0 and no video is stored. Otherwise as for `run_gui.py`: `auto`, a camera, a video file, `dummy`, `dummy-saccades` |
| `--config web.config` | the settings of the page (below) |
| `--tracking video_player.config` | the tracking settings, the same file as the window uses |
| `--data data` | the data folder |
| `--seed N`, `--replay file.h5` | a session seed, or the seeds and the order of an earlier run |
| `--archive folder` | a second folder for sealed files and ledger lines |
| `--wings` | measure the wing strokes from the start (a description that uses them turns this on by itself) |
| `--no-randomize` | run the tests in the order of the description |
| `--no-video`, `--no-record` | do not store the video of the fly; do not seed, store or seal anything |
| `--port N`, `--local` | another port; only this computer can open the page |
| `--auto N` | wait for N pages, run the first experiment, and quit |
| `--try` | try the first experiment without a phone, in the preview (see "Trying an experiment without the phone" below) |

#### Opening it on the phone

1. Put the phone and the computer on the same network (the lab network,
   the hotspot of the phone, or a USB tether).
2. Open the second address that the program printed in the browser of
   the phone. Windows may ask once whether Python may accept connections:
   allow it for private networks.
3. The page is gray and shows a few lines: whether it is connected, which
   screen it draws, the frame rate of the screen as measured, the time to
   the computer and back, and the newest heading. The patch for the
   photodiode is a black square. Press `full screen`.
4. Start an experiment on the computer. The words and the button are
   hidden for as long as it runs, and come back when it ends. Between
   experiments a tap hides or shows the words.

If the page does not come up, look at the terminal of the program. It
prints a line when a device is sent the page, and one when a browser asks
for `https`, which this server does not speak: type the address with
`http://` at the front. If nothing is printed, the network does not let
the phone reach the computer. Many campus networks do not. Use the
hotspot of Windows (Settings, Network & internet, Mobile hotspot) or the
USB cable.

**Over the USB cable.** `batch\phone_usb.bat` needs no network and no SIM
card. It uses `adb`, the Android tool (`winget install
Google.PlatformTools`), to hand port 8770 of the phone to this computer
through the cable, and starts the program with `--port 8770 --local`. The
phone then opens `http://localhost:8770/`. Once, on the phone: Settings,
About phone, Software information, tap "Build number" seven times; then
Settings, Developer options, turn on "USB debugging", plug the phone in,
and allow this computer when the phone asks. The batch file has to be
started again after the cable was unplugged. At `localhost` a page may
also keep the screen awake by itself.

**A phone that changes its frame rate.** A Samsung phone in its adaptive
mode picks the rate of its screen itself, and the page then flips between
60 and 120 frames a second. With the phone on the cable,

```
adb shell settings put system min_refresh_rate 120.0
```

holds it at 120 (`adb shell settings delete system min_refresh_rate`
undoes it). The phone keeps the setting. This worked on a Galaxy with
model number SM-S937U1; other phones may ignore it.

Things to add to the end of the address: `?screen=name` picks one of the
screens of `web.config` (two phones can show two screens of one
experiment), `?quiet` never shows the words, `?debug` keeps them on while
an experiment runs (not with a fly: it would see them), `?desync` asks the
browser for its short way to the screen (below). Join several with `&`:
`?screen=front&quiet`.

`?desync` is off unless asked for. With it a browser that can do so draws
straight onto what the screen is showing and skips one of its own steps,
which can save about a frame of delay. But a frame that is half drawn can
then be seen. On a phone held upright this showed as static over the
picture, and not when the phone was on its side. Only use it if the
picture is clean and a photodiode shows that it helps. The data file says
for each page whether it was asked for and whether the browser gave it.

On an iPhone a page cannot ask for the full screen: use "Add to Home
Screen" and open it from there. A page can only keep the screen awake
when it is served from the same computer or over https, so on a phone set
the screen timeout of the phone to never.

#### Settings

`web.config` is written the first time, with a comment on every line.
Lines marked `PLACEHOLDER(user)` are guesses.

- `[server]`: `host`, `port`, and `key`. With a key the page is only
  served to an address that ends in `?key=...`. Without one, anybody on
  the same network can open the page.
- `[display]`: `heading` (`smooth`, the Kalman filter, or `raw`),
  `predict` (seconds to look ahead by the angular velocity; 0 is off),
  `predict_limit`, `texture_filter` (`linear` as on the rig, `nearest`
  for hard edges), `report_every`.
- `[patch]`: the square for a photodiode: `corner`, `size`, how many
  `frames` a flash lasts, and `every` so many seconds. It flashes at the
  start of every test and at every change that a trigger makes.
- `[screen name]`, one for each device. A page gets the first one unless
  its address ends in `?screen=name`. A screen is one of two things:
  - one flat screen: `pan`, `tilt` and `dutch` as for a viewport, the size
    of the lit part of the screen (`width_mm`, `height_mm`), how far the
    fly is from it (`distance_mm`), where the point nearest to the fly is
    from the middle of the screen (`center_x_mm`, `center_y_mm`), and
    `scale_x = -1` for a mirror. The picture is only right if these are
    measured: the page fills the screen whatever its shape is.
  - the viewports of a viewport config file: `viewports = file`, and
    nothing else (next heading).

#### The folded phone

`web.config` starts with

```
[screen fold]
viewports = phone_viewport_alt.config
```

`phone_viewport_alt.config` is the layout that magnocube used for the
folding phone as a second display (the copy of 2024-10-31). It is a
viewport config file, the kind that the window of the rig reads. The page
draws what the window would draw from it:

- every viewport with `projection = perspective` is a view, drawn in its
  part of the page: `left`, `bottom`, `width` and `height` are taken as
  parts of `w_size` and `h_size`, so the page can have more or fewer
  pixels than the file was made for. Each view has the frustum, `pan`,
  `tilt`, `dutch` and scale factors of the file. The matrices are the
  same as those of `holocore.windows`, number for number;
- the first reference light of the file (`projection = ref`) is where the
  patch for the photodiode is drawn, at its size in pixels, in place of
  the corner of `[patch]`. `corner = off` still turns the patch off. The
  patch is white when it flashes. Other lights of the file are not drawn:
  a page has one patch;
- `far` comes from the description of the experiment, as it does in the
  window. The background also comes from the description, and not from
  `bg_color`;
- a viewport with another projection is not drawn. The program says so
  when it starts.

In this file the phone is unfolded to a right angle, upright, with the
fold in front of the fly:

| view | part of the page | looks | shows, for the fly |
|---|---|---|---|
| `left` | the left half | 45 degrees to the left (`pan = 45`) | azimuth -90 to 0, 68 degrees up and down |
| `right` | the right half | 45 degrees to the right (`pan = -45`) | azimuth 0 to 90, 68 degrees up and down |

The fly is in front of the middle of each half, at a distance of half the
width of one half (the frustum is 0.1 to each side at a distance of 0.1).
The reference light is a square of 50 pixels near the bottom of the right
half.

The page must have the shape of the layout, 1768 by 2208 here, for the
picture to be in the right place: the phone unfolded and upright, and the
page in full screen. If a page has another shape the program prints by how
much its picture is stretched. A layout file next to `web.config` is used
before the one in the folder of holocube, and the file is stored with
every run.

To use a layout with a `web.config` from before, add the two lines above
as its first screen. To go back to one flat screen, open the page with
`?screen=front` or put `[screen front]` first.

#### A preview, and full screen from the computer

**A preview.** The program prints an address like
`http://127.0.0.1:8770/?preview`, and `p` at its prompt opens it in the
browser of this computer. That page draws what the screen of the phone is
told to show, in the shape of that screen (the two halves of the folded
phone side by side, as on the unfolded phone), with the name of the test
in its words. It only watches: the experiment does not wait for it, it is
not counted as a page, and nothing of it goes into the data file. So it
can be opened and closed at any time. `?preview&screen=front` is the
preview of another screen.

It is a drawing of the same commands, not a picture of the phone:

- it goes by the clock, so it shows where a phone that keeps its frame
  rate is by now. If the phone drops frames, the preview does not show
  it: the report at the end of a run and the data file do;
- it shows the plain picture, without the brightness corrections, which
  are there for the eye of the fly at its place;
- the fly sees the two halves at a right angle, and the preview lays them
  flat.

**What the fly sees.** `v` in the preview goes from that picture of the
screen to what the fly sees of it as a map of all directions, then to the
same as a fisheye, and back. `p fly` at the prompt of the program opens a
preview that starts with the map (`p fisheye` with the fisheye;
`?preview&view=map` in the address does the same). The screen is drawn first
as the phone draws it, and each direction from the fly then shows the point
of the screen that lies that way, by the place of each half that the layout
gives. The two pictures, their colours and their lines are those of the rig
window (see "What the fly sees" under "One window for the video, the
stimulus and the experiments"), and so are their limits. With a camera, the
view turns with the heading of the fly; without one, the fly faces the
middle of the screen. The outlines of the eyes are the measured ones of
`holocore/eye_field.npz`, which the page fetches from the program;
`shape = simple` under `[eyes]` in `web.config` draws them from the angles
of that section instead. The patch for the photodiode is in the picture
where it is on the screen.

**Trying an experiment without the phone.**

```
python run_web.py web_experiments\spot_lattice_phone.json --try
```

opens the preview in the browser of this computer, waits until it is
there, and runs the first experiment in it. This is what `try` in the
builder window does for an experiment with the devices of the phone. It is
for looking at an experiment before a fly is in front of the screen:

- nothing is stored, as with `--no-record`;
- only this computer can open the page, and any free port is used, so it
  does not get in the way of a program that is running for the phone
  (`--port N` names the port);
- `--view map` or `--view fisheye` starts the preview with what the fly
  sees, and `v` in the preview changes it at any time;
- at its prompt, `1` runs the experiment again, `a` stops it, `p` and
  `p fly` open one more preview, `q` quits. If no preview is open when `1`
  is typed, one is opened first; it gives up after a minute without one
  (`--wait SECONDS`);
- `--no-browser` leaves the opening of the address to you;
- `--camera dummy-saccades` gives it a synthetic fly, for what follows the
  heading.

What the preview is and is not is said above: it goes by the clock, at the
frame rate of this computer's screen, and does not show frames that a
phone would drop, nor the brightness corrections.

**Full screen.** A browser lets a page fill the screen only when someone
touches the page. So a tap anywhere on the page of the phone now does it
(the button is still there), and `full` at the prompt of the program does
that tap from here, through the USB cable with `adb`:

1. if the page is not open on the phone, or is behind something, it asks
   the phone to open it (in one tab, time after time);
2. it taps the middle of the phone screen once;
3. it says whether the page is in full screen now, and at what size.

The tap is sent only when the phone reports that the page is in front and
not in full screen, so it does not land on anything else. The screen of
the phone must be on and unlocked. `batch\phone_usb.bat` hands the
program its `adb`; started another way, the program looks for it on the
path and where winget puts it, or takes `--adb FILE`. The parts on this
computer were checked with a stand-in for `adb`, and the tap of a finger
in a browser here. `full` was not tried on the phone.

#### The brightness of the screen

A phone screen does not look equally bright from every side. Two things
follow for a fly in front of a folded phone, and the page can make up for
both. A screen without numbers for them is left as it is. The folded
phone has the numbers that were found on it on 2026-12-30.

**The slant.** A flat screen is seen head on only at the point nearest to
the fly, and at a slant everywhere else, where it is dimmer. In the folded
layout the slant is 0 in the middle of each half, 45 degrees at the fold
and at the outer edges (at the height of the fly) and 70 degrees in the
corners. The page takes the light of the screen to fall with the cosine of
the slant to a power, and lets each pixel keep

    (cos(skew_angle) / cos(its slant)) ^ skew_power

of its light. So the whole picture is brought to what the part at
`skew_angle` shows: parts that are less slanted are dimmed, and parts that
are more slanted are made lighter, as far as white goes.

**The crease.** Where the phone folds the screen bends, so a narrow strip
of it faces the fly while the flat parts next to it are at 45 degrees. The
strip looks lighter. The page takes away light in a band along it, a bell
curve across the page: `crease_depth` is the part taken away in the middle
(0.3 leaves 70 %; less than 0 adds light), `crease_width` its standard
deviation and `crease_at` its middle, both as parts of the width of the
page (0.01 is 18 pixels of the folded layout, about 1.2 degrees there).
If the slant is all there is to it, the depth that fits is
1 - cos(45 degrees) ^ skew_power: 0.29 for a power of 1, 0.5 for 2.

The 5 numbers go under the screen in `web.config`:

```
[screen fold]
viewports = phone_viewport_alt.config
skew_power = 1.5
skew_angle = 45
crease_depth = 0.3
crease_width = 0.013
crease_at = 0.5
```

These are the numbers that looked right on the folding phone (SM-F926U1)
on 2026-12-30, and `web.config` has them. The depth of the crease is close
to what the slant alone gives for that power (0.41), which fits the two
being one effect. A `web.config` of your own from before has no such
lines, and then nothing is corrected. To find the numbers of another
screen, or to check these, start the program with no experiment running,
so the page is plain gray (tap the page to hide its words), and type at
the prompt of the program:

| typed | does |
|---|---|
| `s 1.5` | slant: power 1.5 |
| `s 1.5 60` | and all brought to the part at 60 degrees |
| `c 0.3` | crease: 30 % of the light taken away in its middle |
| `c 0.3 0.008 0.502` | and its width and where it is |
| `s 0`, `c 0` | off |
| `s` or `c` alone | says what is set |

The page changes at once, and the program prints the 5 lines to put in
`web.config`. Nothing can be changed while an experiment runs, so a run
has one setting. The data file keeps it (`settings`, under the screen, as
`shade`), and `info` of each page says whether the page drew with it
(`shade`: `on`, `off`, or `failed` on a device that cannot).

What to know before trusting it:

- **Look from where the fly is.** From anywhere else the slants are
  others. A camera with a fixed exposure, or the sensor of a light meter,
  at the place of the fly shows what to even out. Your eye next to the rig
  does not.
- A screen shows whole values only, and one value near mid gray is 1.7 %
  of the light. So that a slope has no stripes, the page rounds each pixel
  up or down by a pattern that is fixed for each pixel and does not change
  in time: over a few pixels the light is right. An ommatidium of a fly
  takes in thousands of these pixels. A contrast of a few percent is kept
  in the mean (checked for the 5 spots of `spot_lattice_phone.json`).
- White cannot get lighter. With `skew_angle = 45` the corners of the
  folded layout ask for twice the light at a power of 1: fine for a mid
  gray background, not for a white bar, which then stays as it is there
  while the gray next to it is raised. For pictures with white in them use
  the largest slant of the screen (`skew_angle = 70` here), which dims
  all the rest, or keep the stimuli out of the corners.
- The cosine to a power is a stand-in for the real curve of the screen,
  and the bell curve for the real shape of the crease. Light that one half
  throws onto the other depends on the picture, and no setting of a place
  makes up for that. The colour of a slanted screen also shifts a little,
  which is left alone.
- The patch for the photodiode is drawn as it is, with no correction.
- With these numbers the corners of the folded layout are raised to 2.9
  times their light. Mid gray has that room; anything above the value 159
  runs into white there.
- Checked in a browser on this computer against the numbers that the
  formulas give, pixel by pixel. On the phone it was judged by looking,
  on 2026-12-30; nothing was measured.

#### The colours of the screen

Which of red, green and blue a screen uses is set in three ways: with the
`colours` menu of the preview, with two lines under its `[screen ...]` in
the settings file, or with `ch` at the prompt.

**The menu.** The preview (`p` at the prompt) has `colours` at its top
right. It opens to a tick for each of red, green and blue, in one row for
the stimulus and one for the patch of the photodiode. A tick changes the
page of the phone and every preview of that screen at once; the last tick
of a row stays, since a screen with no colour shows nothing. `save in the
settings file` writes the two lines below into the section of that screen
in `web.config`, so that the next start has them; without it the choice
lasts until the program ends. The ticks are gray while an experiment runs.
Only a preview that is open on this computer has the menu: the page of the
phone has none, and neither has a recording that is played back.

**The settings file.**

```
channels = gb
patch_channels = b
```

`channels` is for the stimulus, its background and the gray between
experiments; `patch_channels` for the patch of the photodiode. They are
letters: `gb` leaves red dark, `b` is blue alone. At the prompt,
`ch gb` sets the first, `ch gb b` both, and `ch` alone says what is set.
The page and its preview change at once, and the program prints the two
lines to put into the settings file to keep it. It is refused while an
experiment runs: a run has one setting, and its data file keeps it (in
`settings`, and for each page in `screen_settings` and `info`).

A screen that takes its views from a viewport config file, and has no such
lines of its own, uses `channels` and `ref_channels` of that file. So one
file can say it for the window of the rig and for the page.

Checked in a browser on this computer (no red anywhere in the picture, the
other two unchanged, the patch in its own colour; the menu with a page and
a preview side by side) and in the window of `run_magno.py`. Not looked at
on the phone or the projector.

#### Receptive fields with gratings: a subspace

`web_experiments/subspace_gratings.json` maps receptive fields in space
and time by reverse correlation with gratings (the subspace method of
Ringach, Sapiro and Shapley, 1997). A sine grating is replaced every few
frames by another one, drawn at random from a finite set of orientations,
spatial frequencies and phases. The response is then averaged after each
grating of the set, for each delay, and the receptive field at a delay is
the sum of the gratings, each times its average.

The description is for cells of the right eye: `"gratings.azimuth": 45`
puts the middle of the sphere 45 degrees to the right of the midline,
which is the middle of the right half of the folded phone. For the left
eye make it -45, and leave the line out for straight ahead.

To look at it before a fly is there: open the description in the builder
window (`python run_gui.py --build web_experiments\subspace_gratings.json`)
and press `try`, or

```
python run_web.py web_experiments\subspace_gratings.json --try
```

To run it, start `batch\phone_usb.bat` (or `batch\phone.bat`) and type its
number.

**The grating is on a sphere.** The stimulus is of the kind `sphere`: a
sine grating that is painted by the direction from the fly, and not on a
flat square as a `patch` is. So one cycle is the same number of degrees
wherever the fly looks, on both halves of the folded phone. Its stripes
are the circles at the same angle from an axis that lies across them, as
the parallels of a globe are about its poles: straight and evenly spaced
where the grating is put (straight ahead, or the `azimuth` and `elevation`
of its test), and bent far from there, with rings around the two points
90 degrees to the sides along its orientation.

| of a sphere | what it is |
|---|---|
| `wavelength` | degrees of one cycle (20), for a sphere without a subspace |
| `orientation` | the way across the stripes: 0 for upright stripes, 90 for level ones |
| `phase` | where the stripes are, in degrees of a cycle |
| `contrast` | 0 to 1, about a middle gray (1) |
| `tf` | cycles that pass a second (0: it stands still) |
| `window` | it fades out from its middle as a gaussian of this many degrees; nothing for the whole field |
| `dist` | how far it is from the fly (1) |

**The set.** `subspace` in a test gives the sequence. Its gratings are
those whose stripes fit a whole number of times into a square `window`, up
to a `highest` frequency: a square grid of frequencies with steps of
1 / window cycles a degree. Over the window these are at right angles to
each other, as the terms of a Fourier series are, which is what makes the
receptive field a plain sum. The orientation and the frequency of each
grating follow from its place on the grid.

| of a subspace | what it is |
|---|---|
| `window` | degrees (30): wider than the largest receptive field with its surround |
| `highest` | the highest spatial frequency, in cycles a degree (0.2) |
| `phases` | how many phases of each (4: a sine and a cosine, each with both signs) |
| `hold` | the frames that each grating lasts (2) |
| `repeats` | how many times every grating is shown in the test (10) |
| `seed` | the random order comes from this number (0) |
| `frequencies`, `orientations` | in place of the grid: these frequencies, each at so many orientations over 180 degrees (8). For tuning and its course in time: this set is not at right angles |

Each round shows every grating once in a new random order, so all are
shown equally often. A test with the duration `"subspace"` lasts once
through the sequence, and `"light": "gratings"` makes the patch of the
photodiode turn with every new grating. The description gives ten tests
with the seeds 0 to 9, each with every grating 5 times, so 50 times in
all. How large the set is, and how long 50 showings take:

| window | highest | gratings | 2 frames each at 120 Hz | 12 frames each (10 a second) |
|---|---|---|---|---|
| 30 | 0.12 | 72 | 1 min | 6 min |
| 30 | 0.2 | 224 | 3 min | 19 min |
| 30 | 0.5 | 1416 | 20 min | 118 min |
| 20 | 0.5 | 632 | 9 min | 53 min |

`hold` sets the resolution in time. For a signal that is slower than the
screen, as with calcium imaging, give it as many frames as one sample of
the recording lasts. Give `--freq` the frame rate of the screen.

The eye of Drosophila samples at about 0.1 cycles a degree (an angle of
4.6 to 5 degrees between ommatidia), and a grating above that is seen as a
coarser one (aliasing). So the description stops at 0.2. To look for
responses above that, a short run with `frequencies` such as
`[0.03, 0.06, 0.12, 0.25, 0.5]` says more than a grid up to 0.5, which
spends most of its time there.

**What is stored.** For every frame that the page drew, next to the
numbers of any stimulus: `gratings_image` (the number of the grating in
the set, nothing while none is shown), `gratings_sf` (cycles a degree),
`gratings_orientation` and `gratings_phase` (radians). The tests keep the
arguments of their subspace, and `build.subspace(**arguments)` gives the
set (`.images`) and the order (`.order`) again.

**Working it out.** With `response` as one value for each of those frames
(your recording, brought to the times in `frame_time`):

```python
import json, h5py, numpy as np
from holocore import build

with h5py.File(fn, 'r') as file:
    cols = json.loads(file['pages/1'].attrs['columns'])
    frames = np.asarray(file['pages/1/frames'])
image = frames[:, cols.index('gratings_image')]
images = build.subspace_images(window=30, highest=0.2)   # cycles a degree, orientation, phase

lags = np.arange(12)                                      # frames after a grating
mean = np.zeros((len(lags), len(images)))
for k in range(len(images)):
    at = np.nonzero(image == k)[0]
    for num, lag in enumerate(lags):
        ok = at[at + lag < len(response)]
        mean[num, k] = response[ok + lag].mean()
mean -= np.nanmean(response)

# the receptive field at each lag, over 30 by 30 degrees about the middle of the sphere
x = np.linspace(-15, 15, 61)
azimuth, elevation = np.meshgrid(x, x)
f, o, p = images.T
gratings = build.grating_on_sphere(f[:, None, None], o[:, None, None], p[:, None, None], azimuth, elevation)
field = np.tensordot(mean, gratings, axes=1)              # lags by 61 by 61
```

`build.grating_on_sphere` is the formula that the page draws by. A test
with a make believe cell (a Gabor patch off the middle, answering three
frames late, with noise) finds its field again this way, at its delay.
The field is found modulo the window: a cell further than half a window
from the middle of the sphere shows up shifted by a whole window, which
its place on the retina tells apart. The azimuth here is from the middle
of the sphere: with `"gratings.azimuth": 45`, 0 in the field is 45
degrees to the right of the midline.

The window of the rig does not draw a sphere yet: a script with one says
so when it is loaded. Checked in browsers on this computer (the pictures
against the same gratings worked out in numpy, the sequence in the data
file, the playback, and `try` in the builder). Not looked at on the phone.

#### What a description can hold

Supported:

- `cylinder` stimuli with every kind of pattern (`bar`, `grating`,
  `random_stripes`, `edge`, `mask`, `uniform`, `image`, `window` of
  another cylinder, and pattern kinds of your own), with `dist`, `bottom`,
  `top`, `divisions`, `order`;
- `points`, `spot`, `patch` and `sphere` stimuli;
- for each stimulus in a test: `gain`, `velocity`, `start`, `anchor`,
  `delay`, `wave`, `angles`, `hidden`; for a cylinder `blur` and
  `contrast`; for points `thrust`, `slip`, `lift`, `direction`,
  `relative`, `pitch` and `roll`; for a spot, a patch or a sphere
  `azimuth` and `elevation`, for a spot `jitter` and `path`, and for a
  sphere `subspace`;
- `vary`, `fixed`, `places`, `choose`, groups of `tests`, `rest`, `far`,
  `background` (a colour or a sequence), and a `duration` in seconds or
  `"jitter"`, `"path"`, `"light"` or `"subspace"`;
- the devices `camera` (none unless `--camera` names one), `wings`, `light` (the
  patch in the corner of the page is the reference light, and follows the
  `light` of a test frame by frame), `odor` (the computer opens the
  valves, by its own clock) and `daq` (it records, and its output is high
  during a test; it does not follow a sequence frame by frame);
- `triggers` and `when` (a saccade by the angular velocity or by the
  wings, any signal passing a value): a change of a gain, or showing or
  hiding a stimulus, for a `duration`, with `delay` and `refractory`;
- `signals`, stored with every heading.

Not supported, and refused with a message that says so:

- stimuli of kinds of your own, sprites, movies: anything that is not a
  cylinder, points, a spot, a patch or a sphere;
- functions of your own that move a stimulus (a description cannot hold
  them either);
- the devices `wingbeat` and `keys`, and a `wingbeat` gain: the analyzer
  steers a stimulus frame by frame on the computer that draws it;
- a test with the duration `"endless"`;
- `angles` together with a `wave` for the same stimulus;
- `thrust` for a cylinder.

Different from the rig:

- a trigger is checked on the computer once for each camera frame, not
  once for each frame of the screen;
- a velocity and a smooth wave turn the stimulus by the clock, not by
  counting frames, so they are the same at any frame rate. What is a list
  by the frame (the steps of a wave of the kind `steps` or `walk`, a
  jitter, a path, `angles`, a sequence of the light or the background) is
  made for the rate given with `--freq`, and the page takes one entry for
  each frame that it draws. So give `--freq` the rate of the screen. A
  test that goes once through such a list ends when every page has drawn
  all of it (and at the latest after one and a half times its length);
- `display` options of a description are ignored: there is no window;
- the random patterns of a run come from its own stored seeds and can be
  made again with `--replay`, but they are not the patterns that
  `run_gui.py` makes from the same description.

#### What is stored

In `data/<experiment>/`, as for the window: the video of the fly (`.mp4`),
a data file `<time>_web.h5`, and a seal of both, with a line in the
ledger. `python -m holocore.provenance verify` checks them. The data file
holds:

- the description, the settings, the seeds, a copy of the code and of the
  page;
- `stimuli`: every picture and every set of points as they were sent;
- `tests`: the order, the values, and when each started and stopped;
- `samples`: every heading (raw and smooth), the angular velocity, the
  wing strokes, when its camera frame arrived and when it was sent;
- `changes` and `flashes`: what the triggers did and when;
- `pages/<n>/frames`: one row for every frame that a page drew: its time
  on the clock of the page and on the clock of the computer, which
  heading it used, the angle of every stimulus (and for a sphere the
  grating that it showed), and whether the patch was
  lit. All views of a page are drawn in the same frame, so they share a
  row. Also which screen the page was, with its numbers or its whole
  layout, what the page said about itself (browser, size of the screen,
  measured frame rate) and its clock offsets through the run;
- `video_frames` and `events`: the record of the video of the fly.

At the end of a run the program prints the delay from a camera frame to
its heading being sent, and for each page the frame rate, the number of
late frames, and how old the heading was when a frame was drawn.

#### Playing a run back

```
python run_web.py --play data/spot_lattice_phone/2026_12_30_15_51_50_web.h5
batch\play.bat data\spot_lattice_phone\2026_12_30_15_51_50_web.h5
```
opens the preview page in the browser of this computer on the frames of
that data file. No phone, camera or network is needed, and the file is only
read. Each frame is drawn from its row of `pages/<n>/frames`: the angle and
place of every stimulus as the page reported them, the heading that the
page used, and whether the patch was lit. So this is what the phone drew,
frame by frame, with the frames it dropped left out as they were on the
phone, and not what it was told to draw.

It starts as the map of what the fly sees (`--view screen` or
`--view fisheye` starts with another picture, and `v` in the page changes
it, as in the preview). With a camera in the run, the map turns with the
heading of each frame. Without one the fly is taken to face the middle of
the screen, which for the folded phone is the fold, 45 degrees from the
middle of either half.

The band under the picture is the whole recording: a block for each test
with its number, and a darker one for each rest. Click or drag in it to go
to a moment. The line under it says the time, the frame, the test and the
values of that test.

| key | |
|---|---|
| space | play or pause (also the button) |
| left, right | one frame back or on, ten with shift |
| up, down | the first frame of the next or the previous test |
| home, end | the first or the last frame |
| `[` `]` | slower or faster, from 0.1x to 4x (also the list) |
| `v` | the screen, the map, the fisheye |

Playing goes by the times of the frames, so at 1x a monitor of 60 Hz shows
every other frame of a phone that drew 120 a second: step with the arrows,
or slow it down, to see each one. `--page N` plays the frames of another
page of a run that several pages showed (without it, the page with the most
frames), and `--port` sets the port (without it, any free one). At the
prompt, `p` opens the page again and `q` quits.

Not here: the video of the fly and the plots of its heading (the window of
`run_gui.py` has those for the rig), and the brightness corrections, which
the page leaves out as the preview does. The player was checked in a
browser on this computer, on recordings of the phone and on a run made here
with a bar, dots, a spot and a grating, whose pictures it drew again pixel
for pixel.

#### Timing

The page and the computer have different clocks. The page asks the
computer for its time four times a second and keeps the answer with the
shortest way there and back, so every frame of the page has a time on the
clock of the computer. On one computer this was steady to 0.1 ms.

What was measured (one computer, a synthetic fly at 60 frames a second, a
60 Hz screen): 3 to 6 ms from a camera frame arriving to its heading being
sent; 0.4 to 0.7 ms there and back to the page; every frame of the page
reported, 0 to 3 of 1200 late; a frame was drawn with a heading that was 8
to 18 ms old (median), which is mostly the wait for the next frame of the
screen.

What was not measured: the time from the page drawing a frame to the
light changing on the screen. A browser does not know it. It is usually
one to three frames of the screen. The patch and a photodiode measure it,
and `predict` can then be set to make up for it.

#### Limits

- On one Android phone over the USB cable the page drew, at 120 frames a
  second once the lowest refresh rate of the phone was set to 120, with 3
  ms there and back. That was the first version of the page: the spot,
  the patch, the waves and the lists by the frame were only tried in a
  browser on the computer. Not tried over Wi-Fi, on an iPhone, or at 240
  Hz. A browser draws at the rate that the phone gives it, which can be
  lower than what the screen can do. The page measures its rate and shows
  it.
- The folded layout was checked in a browser on the computer, at the
  pixels of the phone: each half shows what it should, pixel by pixel, and
  a bar crosses the fold in one piece. Whether the browser of the phone
  gives the page the whole unfolded screen, and whether the numbers of the
  file still fit how the phone is folded, was not checked.
- The server has no password beyond the optional key, and no encryption.
  Use it on a network that you trust, or with `--local`.
- If the page loses the connection it tries again every second and the
  run goes on. Frames that it drew in between are not reported.
- A page that is opened in the middle of a run gets the stimuli and the
  test that is running, and draws from there (not tested).
- The walls of a cylinder are flat faces, 64 by default, as on the rig. A
  face draws a column of the pattern up to 0.45 degrees from its azimuth
  near the top of the wall. `divisions` makes more faces.

### Moving an experiment over from magnocube
A new experiment is shorter with `holocore.build` (above). To bring an old
script over as it is:

- Import `holocore.hc` and `holocore.camera` in place of `holocube.hc` and
  `holocube.camera`.
- The camera, `TrackingTrial` and its virtual objects still work in radians,
  so the h5 files hold the same numbers as before. But holocore stimuli and
  windows turn in degrees. So point a stimulus at `get_angle_deg`, not
  `get_angle`, as in
  `[bar.set_ry, tracker.virtual_objects['bar'].get_angle_deg]`. In the same
  way, use `get_rot_deg` and `get_pos_rot_deg` for `get_rot` and
  `get_pos_rot`.
- A stimulus with transparent parts, like a bar in front of a background, has
  to be drawn after what is behind it. Give it a higher order:
  `hc.stim.Quad_image(hc.window, ..., order=1)`.
- `hc.window.set_yaw(ang)` sets the yaw, in degrees. In magnocube it added
  `ang` to the current yaw.
- `[hc.camera.get_background, hc.window.get_frame]` works as before. The
  window is only read back while the video display is open, and at most 30
  times a second (`hc.window.frame_grab_rate`).
