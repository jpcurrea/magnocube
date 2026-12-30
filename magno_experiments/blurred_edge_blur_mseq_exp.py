"""Measure responses to an 'edge' that jumps left and right by an m-sequence,
with different degrees of gaussian blur.

Ported from blurred_edge_blur_mseq_exp.py of magnocube (2026). The
edge stimulus has one maximum contrast edge followed by a continuous
gradient. For instance, an ON edge goes from black to white and then
gradually darkens until it wraps around and becomes black at the edge
again. In each frame the edge steps SCALE degrees to one side or the
other, as a maximum length sequence of 2**11 - 1 values says (its
first num_frames values). The ON edge has sequence 0 and the OFF edge
sequence 1, and every blur of an edge has the same sequence. The
reference light shows the sequence: on for a step one way, off for
the other.

Parameters:
1) blur spread: the standard deviation of the gaussian (0, 1, 2, 4, 8
   or 16 texels of 256 around the fly)
2) edge polarity: ON or OFF edge
3) rotational gain: 0 (open loop)
= 2 * 6 tests of DURATION seconds each

The data go into data/blurred_edge_blur_mseq_exp, next to the
experiment folder. Each test stores its sequence (mseq, the step of
each frame in radians) and the orientations (orientation, radians).
This file is also what draws the stimulus when a recording that
magnocube made of this experiment is played back (see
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
-on a layout without a viewport for the reference lights (projection
 ref, like ind_1 on the rig) hc.window.set_ref does nothing, so the
 script also runs on a desk
-math.ceil(np.log2(...)) is int(np.ceil(np.log2(...))): the same number

The line that shows the stimulus around the fly in the video display
(hc.camera.get_background) was commented out in the script of 2026,
and is here too: take the # away to see it while an experiment runs.
"""
import os
import time

import numpy as np

import holocore.hc as hc
from holocore.camera import TrackingTrial

HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = os.path.join(HOME, "data", "blurred_edge_blur_mseq_exp")
DURATION = int(10)    # seconds
SPEED = 135.0 * np.pi / 180.0
SCALE = 5             # degrees that the edge steps in each frame

num_frames = DURATION * hc.scheduler.freq
power_val = int(np.ceil(np.log2(num_frames + 1)))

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

stds = [0, 1, 2, 4, 8, 16]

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

i = 0
for lbl, stim in zip(['edge_on', 'edge_off'], [edge_on, edge_off]):
    for rot_gain in [0]:
        which_seq = i % 63
        i += 1
        mseq = hc.tools.mseq(2, power_val, whichSeq=which_seq)
        mseq = mseq[:num_frames]
        # convert mseq to binary sequence
        mseq_binary = 255 * (mseq > 0).astype(int)
        mseq_rgb = np.stack([mseq_binary, mseq_binary, mseq_binary], axis=-1)
        mseq = mseq * (np.pi / 180) * SCALE
        oris = np.cumsum(mseq)
        oris += np.pi

        for std in stds:
            starts = [
                [stim.blur_image, std],
                [stim.switch, True],
                [hc.camera.import_config],
                [tracker.virtual_objects['bg'].set_motion_parameters, rot_gain, hc.camera.update_heading],
                [tracker.virtual_objects['bg'].add_motion, oris],
                [hc.camera.clear_headings],
                [hc.window.record_start],
                [print, f"stim: {lbl},\tstd: {std}"]
            ]
            middles = [
                # [hc.camera.get_background, hc.window.get_frame],
                # get the newest heading and turn the virtual object with it (radians)
                [tracker.update_objects, hc.camera.update_heading],
                # and turn the edge to match (degrees)
                [stim.set_ry, tracker.virtual_objects['bg'].get_angle_deg],
                [hc.window.set_ref, 0, mseq_rgb],
                [hc.window.record_frame]
            ]
            ends = [
                [stim.switch, False],
                [tracker.reset_virtual_object_motion],
                [tracker.add_test_data, hc.window.record_stop,
                    {'stop_test': time.time, 'stim': lbl,
                     'std': std, 'rot_gain': rot_gain,
                     'power_val': power_val, 'which_seq': which_seq,
                     'mseq': mseq, 'orientation': oris}, True],
                [hc.window.reset_rot],
            ]
            hc.scheduler.add_test(num_frames, starts, middles, ends)
