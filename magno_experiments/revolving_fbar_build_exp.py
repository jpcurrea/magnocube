"""The revolving bar experiment of revolving_fbar_exp.py, written with
holocore.build. It shows the same stimuli and stores the same data.

Parameters:
-background: high resolution random pattern grating (an m-sequence)
-bar: a 30 degree wide window onto a second piece of that pattern, so
 that it is only visible when it moves relative to the background
-background gain: closed loop (the background stays put while the fly
 turns) or open loop (the background turns with the fly)
-bar gain: the same for the bar
-bar motion: revolves at a constant velocity of -180 or 180 degs/s
= 2 * 2 * 2 * 10 s = 80 s

The data go into data/revolving_fbar_build: an h5 file with the
headings from the camera, the orientations of the bar and the
background and the parameters of each test, and an mp4 of the fly.
"""
from holocore import build

exp = build.Experiment('revolving fbar build', duration=10)

# the stimuli: two cylinders around the fly, the bar in front of the background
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
