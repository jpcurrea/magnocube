"""Test for the effect of revolving a motion defined bar on a moving background.

Ported from experiments/revolving_fbar_exp.py of magnocube, as an
example of a closed loop experiment on a magnetic tether. Start it
with run_magno.py, which starts the camera that tracks the fly.

Parameters:
-background: high resolution random pattern grating (an m-sequence)
-bar: a 30 degree wide window onto a second random pattern, so that
 it is only visible when it moves relative to the background
-background gain: -1 (closed loop, the background stays put while the
 fly turns) or 0 (open loop, the background turns with the fly)
-bar gain: -1 or 0, the same for the bar
-bar motion: revolves at a constant velocity of -180 or 180 degs/s
= 2 * 2 * 2 * 10 s = 80 s

The data go into data/revolving_fbar, next to the experiment folder:
an h5 file with the headings from the camera, the orientations of the
bar and the background and the parameters of each test, and an mp4 of
the fly.

What changed from magnocube:
-import holocore.hc and holocore.camera in place of holocube.hc and
 holocube.camera
-the camera and its virtual objects still work in radians, so the
 data are the same as before, but holocore stimuli turn in degrees.
 So the stimuli follow get_angle_deg and not get_angle
-the bar has order=1, so that it is drawn in front of the background
-the start time of each test is stored when the test ends. Before,
 it was read when this file was loaded, so it was always 0
"""
import math
import os
import time

import numpy as np

import holocore.hc as hc
from holocore.camera import TrackingTrial


def set_attr_func(object, var, func):
    val = func()
    setattr(object, var, val)

# where to store the data: the folder data/revolving_fbar next to the
# folder of this file
HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = os.path.join(HOME, "data", "revolving_fbar")
DURATION = 10
num_frames = DURATION * hc.scheduler.freq

# keep track of data as we run experiments
hc.camera.update_heading()
tracker = TrackingTrial(camera=hc.camera, window=hc.window, dirname=FOLDER)
tracker.add_virtual_object(name='bar', motion_gain=-1,
                           start_angle=hc.camera.update_heading)
tracker.add_virtual_object(name='bg', motion_gain=-1,
                           start_angle=hc.camera.update_heading)

# the stimuli: two cylinders around the fly, the background behind the bar
sequence_length = 2**9
xres = sequence_length
bottom, top = -np.arctan2(1, 2*np.sqrt(2)), np.arctan2(3, 2*np.sqrt(2))
cyl = hc.stim.Quad_image(hc.window, left=0, right=2 * np.pi, bottom=bottom,
                         top=top, xres=xres,
                         yres=xres, xdivs=64, ydivs=1, dist=2)
motion_bar = hc.stim.Quad_image(hc.window, left=0, right=2 * np.pi, bottom=bottom,
                                top=top, xres=xres,
                                yres=xres, xdivs=64, ydivs=1, order=1)

# make a random period grating
width, height = xres, xres
order = math.ceil(np.log2(width))
which_seq = np.random.randint(100)
mseq = hc.tools.mseq(2, order, whichSeq=which_seq)
mseq = mseq[:width]

arr = np.zeros((height, width, 4), dtype='uint8')
arr[:, 1:][:, mseq == 1] = 255
arr[..., -1] = 255
# grab a random 30 degrees of arr as the bar texture
# width corresponds to 360 degrees
# bar_width/heading = width/360 => bar_width = heading * width / 360
bar_angle = 30 * np.pi / 180.                  # rads
bar_width = int(round(bar_angle * width / (2 * np.pi)))
# make the bar width even so that it's symmetrical about the origin
if bar_width % 2 == 1:
    bar_width += 1
# the possible starting points for the bar are 0 - (width - bar_width)
bar_starts = np.arange(width - bar_width)
bar_start = np.random.choice(bar_starts)
bar_vals = mseq[bar_start:bar_start + bar_width]
bar_arr = np.zeros((height, width, 4), dtype='uint8')
# add values for the lower bound
lower_bound = int(-bar_width/2)
upper_bound = int(bar_width/2)
# rotate by 3/4 revolution
dist = int(round(.25 * xres))
lower_bound += dist
upper_bound += dist
bar_arr[:, lower_bound:upper_bound, :3][:, bar_vals == 1] = 255
bar_arr[:, lower_bound:upper_bound, 3] = 255                                  # alpha
motion_bar.set_image(bar_arr)
cyl.set_image(arr)

# define test parameters
bg_gains = np.array([-1, 0])                     # closed and open loop
bar_gains = np.array([-1, 0])                    # closed and open loop
bar_velocities = np.array([-np.pi, np.pi])       # rads/s
# => 2 bg gains x 2 bar gains x 2 bar vel.
# = 8 tests * 10 s = 80 s

exp_starts = [[hc.window.set_far, 5],
              [hc.window.set_bg, [0., 0., 0., 0.]],
              [hc.camera.storing_start, -1, FOLDER, None, True],
              [tracker.h5_setup],
              [tracker.store_camera_settings],
              [tracker.virtual_objects['fly_heading'].set_motion_parameters, -1, hc.camera.update_heading],
              [tracker.virtual_objects['bar'].set_motion_parameters, 0, hc.camera.update_heading],
              [hc.camera.clear_headings],
              [tracker.add_exp_attr, 'video_fn', hc.camera.get_save_fn],
              [tracker.add_exp_attr, 'experiment', FOLDER],
              [tracker.add_exp_attr, 'bar_vals', bar_vals],
              [tracker.add_exp_attr, 'bg_vals', mseq],
              [tracker.add_exp_attr, 'start_exp', time.time],
              ]
exp_ends = [[hc.window.set_far,     1],
            [hc.window.set_bg, [.5, .5, .5, 1.0]],
            [tracker.add_exp_attr, 'stop_exp', time.time],
            [tracker.save],
            [hc.camera.storing_stop],
            ]
hc.scheduler.add_exp(name=os.path.basename(FOLDER).replace("_", " "), starts=exp_starts, ends=exp_ends)

tracker.start_time = 0
for bg_gain in bg_gains:
    for bar_gain in bar_gains:
        for bar_velocity in bar_velocities:
            # calculate the necessary orientations based on the bar velocity
            bar_oris = np.arange(num_frames) * bar_velocity / hc.scheduler.freq
            bar_oris += np.pi
            starts = [[motion_bar.switch, True],
                      [print, f"bg gain: {bg_gain}, bar gain: {bar_gain}, bar velocity: {bar_velocity/np.pi} pi/s"],
                      [cyl.switch, True],
                      [hc.camera.import_config],
                      [tracker.virtual_objects['bg'].set_motion_parameters, bg_gain, hc.camera.update_heading],
                      [tracker.virtual_objects['bar'].set_motion_parameters, bar_gain, hc.camera.update_heading],
                      [tracker.virtual_objects['bar'].add_motion, bar_oris],
                      [hc.camera.clear_headings],
                      [hc.window.record_start],
                      [set_attr_func, tracker, 'start_time', time.time]
                      ]
            middles = [
                       # show the stimulus around the fly in the video display
                       [hc.camera.get_background, hc.window.get_frame],
                       # get the newest heading and turn the virtual objects with it (radians)
                       [tracker.update_objects, hc.camera.update_heading],
                       # and turn the stimuli to match (degrees)
                       [motion_bar.set_ry, tracker.virtual_objects['bar'].get_angle_deg],
                       [cyl.set_ry, tracker.virtual_objects['bg'].get_angle_deg],
                       [hc.window.record_frame]
                       ]
            ends = [[cyl.switch, False],
                    [motion_bar.switch, False],
                    [tracker.virtual_objects['bar'].clear_motion],
                    [tracker.virtual_objects['bg'].clear_motion],
                    [tracker.add_test_data, hc.window.record_stop,
                     {'bar_gain': bar_gain, 'bg_gain': bg_gain, 'bar_velocity': bar_velocity,
                      'bar_orientation': tracker.virtual_objects['bar'].get_angles,
                      'bg_orientation': tracker.virtual_objects['bg'].get_angles,
                      'start_test': lambda: tracker.start_time,
                      'stop_test': time.time}, True],
                    [hc.window.reset_rot],
                    ]
            hc.scheduler.add_test(num_frames, starts, middles, ends)
