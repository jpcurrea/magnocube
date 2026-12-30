"""Measure responses to a revolving 'edge' at different speeds.

Ported from blurred_edge_speed_exp of magnocube (2026). Its source was
not kept: this is blurred_edge_speed_OL_exp.py with both rotational
gains, which is what the compiled file of it (__pycache__) has. The edge
stimulus has one maximum contrast edge followed by a continuous
gradient. For instance, an ON edge goes from black to white and then
gradually darkens until it wraps around and becomes black at the edge
again. The edge is not blurred here (std is stored as 0).

Parameters:
1) edge polarity: ON or OFF edge
2) direction: -1 or 1 (but see below)
3) speed: a quarter, a half, 1, 2 and 4 times SPEED
4) rotational gain: 0 (open loop) and -1 (closed loop)
= 2 * 2 * 5 * 2 tests of DURATION seconds each

The data go into data/blurred_edge_speed_exp, next to the experiment
folder. This file is also what draws the stimulus when a recording
that magnocube made of this experiment is played back (see
holocore/old_recordings.py), so the stimuli and the order of the
loops below are kept as they were.

What changed from magnocube:
-import holocore.hc and holocore.camera in place of holocube.hc and
 holocube.camera, and no imports or helpers that were not used
-the camera and its virtual objects still work in radians, but
 holocore stimuli turn in degrees. So the edge follows get_angle_deg
 and not get_angle
-the folder of the data is next to the experiment folder, and
 TrackingTrial makes it when the experiment starts

The line that shows the stimulus around the fly in the video display
(hc.camera.get_background) was commented out in the script of 2026,
and is here too: take the # away to see it while an experiment runs.

PLACEHOLDER(user): the orientations are np.arange(num_frames) *
direction * velo / freq, and velo is direction * speed already. So the
two directions cancel and the edge turns the same way in every test,
whatever the sign of the velo that is stored. It is kept like that
here, as this file has to draw what the recordings of 2026 showed. For
new experiments you probably want np.arange(num_frames) * velo /
hc.scheduler.freq.
"""
import os
import time

import numpy as np

import holocore.hc as hc
from holocore.camera import TrackingTrial

HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = os.path.join(HOME, "data", "blurred_edge_speed_exp")
DURATION = int(10)    # seconds
SPEED = 135.0 * np.pi / 180.0
SPEEDS = [SPEED / 4, SPEED / 2, SPEED, 2*SPEED, 4*SPEED]
std = 0               # no blur

num_frames = DURATION * hc.scheduler.freq

# keep track of data as we run experiments
tracker = TrackingTrial(camera=hc.camera, window=hc.window, dirname=FOLDER)
tracker.add_virtual_object(name='bg', motion_gain=0,
                           start_angle=hc.camera.update_heading)

bottom, top = -np.arctan2(1, 2*np.sqrt(2)), np.arctan2(3, 2*np.sqrt(2))

sequence_length = 2**8
signal = np.zeros(sequence_length, dtype='uint8')
vals = np.linspace(0, 255, sequence_length)
signal[:sequence_length//2] = vals[sequence_length//2:]
signal[sequence_length//2:] = vals[:sequence_length//2]
signal_off = signal
signal_off = np.repeat(signal_off[None], sequence_length, axis=0)
# make into a 4 channel 8 bit image
signal_off = np.stack([signal_off, signal_off, signal_off, 255 * np.ones_like(signal_off)], axis=-1)
signal_on = signal[::-1]
signal_on = np.repeat(signal_on[None], sequence_length, axis=0)
# make into a 4 channel 8 bit image
signal_on = np.stack([signal_on, signal_on, signal_on, 255 * np.ones_like(signal_on)], axis=-1)

edge_off = hc.stim.Quad_image(
    hc.window, left=0, right=2*np.pi, bottom=bottom, top=top, xres=sequence_length,
    yres=sequence_length, xdivs=64, ydivs=1, dist=2)
edge_off.set_image(signal_off)
edge_on = hc.stim.Quad_image(
    hc.window, left=0, right=2*np.pi, bottom=bottom, top=top, xres=sequence_length,
    yres=sequence_length, xdivs=64, ydivs=1, dist=2)
edge_on.set_image(signal_on)

# define test parameters
exp_starts = [[hc.window.set_far, 3],
              [hc.window.set_bg, [0.0, 0.0, 0.0, 0.0]],  # 0-1
              [tracker.h5_setup],
              [hc.camera.storing_start, -1, FOLDER, None, True],
              [tracker.store_camera_settings],
              [tracker.virtual_objects['bg'].set_motion_parameters, 0, hc.camera.update_heading],
              [hc.camera.clear_headings],
              [tracker.add_exp_attr, 'video_fn', hc.camera.get_save_fn],
              [tracker.add_exp_attr, 'experiment', os.path.basename(FOLDER)],
              [tracker.add_exp_attr, 'start_exp', time.time],
              ]
exp_ends = [[hc.window.set_far,     1],
            [hc.window.set_bg, [.5, .5, .5, 1.0]],
            [tracker.add_exp_attr, 'stop_exp', time.time],
            [tracker.save],
            [hc.camera.storing_stop],
            ]
hc.scheduler.add_exp(name=os.path.basename(FOLDER), starts=exp_starts, ends=exp_ends)

for lbl, stim in zip(['edge_on', 'edge_off'], [edge_on, edge_off]):
    for direction in [-1, 1]:
        for speed in SPEEDS:
            velo = direction * speed
            for rot_gain in [0, -1]:
                # as it was: direction is in velo already, so this is always a turn the same way
                oris = np.arange(num_frames) * direction * velo / hc.scheduler.freq
                starts = [
                    # [stim.blur_image, std],
                    [stim.switch, True],
                    [hc.camera.import_config],
                    [tracker.virtual_objects['bg'].set_motion_parameters, rot_gain, hc.camera.update_heading],
                    [tracker.virtual_objects['bg'].add_motion, oris],
                    [hc.camera.clear_headings],
                    [hc.window.record_start],
                    [print, f"stim: {lbl},\tvelo: {velo},\tstd: {std}"]
                ]
                middles = [
                    # [hc.camera.get_background, hc.window.get_frame],
                    # get the newest heading and turn the virtual object with it (radians)
                    [tracker.update_objects, hc.camera.update_heading],
                    # and turn the edge to match (degrees)
                    [stim.set_ry, tracker.virtual_objects['bg'].get_angle_deg],
                    [hc.window.record_frame]
                ]
                ends = [
                    [stim.switch, False],
                    [tracker.reset_virtual_object_motion],
                    [tracker.add_test_data, hc.window.record_stop,
                        {'stop_test': time.time, 'stim': lbl,
                         'velo': velo, 'std': std, 'rot_gain': rot_gain}, True],
                    [hc.window.reset_rot],
                ]
                hc.scheduler.add_test(num_frames, starts, middles, ends)
