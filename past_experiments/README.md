# Past experiments, as descriptions

Each `<name>.json` here is a description that `holocore.build` turns into an experiment
script, written from one of the older hand written scripts. The old scripts themselves are
not in this folder. Each `<name>.notes.txt` says which old file the description is of, line
by line what is the same, what is only close, what is missing, and what looked like a
mistake in the old script. Read the notes of an experiment before running it for data.

```
python -m holocore.build past_experiments\trans_along_azimuth.json magno_experiments\trans_along_azimuth_exp.py
python run_gui.py --build past_experiments\trans_along_azimuth.json
python run_web.py past_experiments\facilitation_phone.json --camera none
```
The first writes the script, the second opens the description in the builder window, and
the third shows it on the page for a phone (for the descriptions that a page can show).

Nothing here was run with a fly. What was checked: every description makes a script; every
script loads and starts in a window with a synthetic fly; and where the notes say "checked",
the numbers of the old script were worked out again from reading it and compared.

## Flying through dots in closed loop

These five are the closed loop translation experiments. In all of them the fly travels
through a layer of dots and steers by turning ("Flying through dots in closed loop" in the
main README).

- `optic_flow_4_kinds.json`: Four kinds of optic flow from a layer of dots.
- `optic_flow_velocity_tuning.json`: Closed loop translation through a layer of dots.
- `trans_along_azimuth.json`: Closed loop translation through a layer of dots along an azimuth.
- `thrust_yaw_closed.json`: Thrust speed tuning in a layer of dots, with the yaw closed (-1) or open (0).
- `flow_6_degrees.json`: What is left switched on of a test of optic flow in six degrees of freedom.

Two of them are written as what the old script evidently means, which is not what its code
did: `thrust_yaw_closed` and `flow_6_degrees`. Their notes say how the old code differs
(the old "closed" tests flew along a fixed direction of the arena, and the old "open" tests
turned the world against the fly). Decide which one you want before using them.

They have 5 000 000 dots, as the old scripts do. On the laptop that they were tried on, the
window drew about 10 frames a second with that many. A thrust is a distance a frame, so the
speed of the flight depends on the frame rate: check on the rig that the window keeps up,
or take fewer dots.

## Where the old scripts are

The notes name the old files by short labels:

| label | where the file is |
|---|---|
| `cur_1` | `exps\drive-download-20261229T212120Z-1-001.zip` |
| `cur_2` | `exps\drive-download-20261229T212720Z-1-001.zip` |
| `old_3` | `exps\old\drive-download-20261229T212212Z-1-001.zip` |
| `old_4` | `exps\old\drive-download-20261229T212613Z-1-001.zip` |
| `old_5` | `exps\old\drive-download-20261229T212748Z-1-001.zip` |
| `old_6` | `exps\old\drive-download-20261229T212832Z-1-001.zip` |
| `old_7` | `exps\old\drive-download-20261229T212904Z-1-001.zip` |
| `phone` | `phone_exps` |

## All of them

| description | old script | what it shows | devices | tests | a test lasts |
|---|---|---|---|---|---|
| `bar` | `old_4\bar_exp.py` | A dark or a light bar, 30 degrees wide, on gray | camera | 32 | 10 s |
| `bar_on_wf_feedback` | `old_4\bar_on_wf_feedback_exp.py` | A dark bar in open loop on a background of random stripes, whose gain varies | camera | 56 | 6 s |
| `bg_contrast_on_bar_tracking` | `old_4\bg_contrast_on_bar_tracking_exp.pyx` | As written, the same as WF feedback OL dark bar | camera | 56 | 6 s |
| `bit_plane_test` | `cur_1\bit_plane_test_exp.py` | Bit-plane diagnostic for the 5-bit DLP encoding | none | 11 | 3 s |
| `blurred_edge` | `cur_2\blurred_edge_exp.py` | Open loop responses to a revolving edge with different degrees of gaussian blur | camera | 24 | 10 s |
| `blurred_edge_blur` | `cur_1\blurred_edge_blur_exp.py` | Open loop responses to a revolving edge with different degrees of gaussian blur | camera | 24 | 10 s |
| `blurred_edge_blur_mseq` | `cur_1\blurred_edge_blur_mseq_exp.py` | Open loop responses to an edge that steps 5 degrees left or right on every frame as an m-sequence says, with different degrees of gaussian blur | camera, light | 12 | 10 s |
| `blurred_edge_CL` | `cur_2\blurred_edge_CL_exp.py` | Closed loop responses to a still edge with different degrees of gaussian blur | camera | 12 | 10 s |
| `blurred_edge_CL_old3` | `old_3\blurred_edge_CL_exp.pyx` | Closed loop responses to an edge that also revolves, with different degrees of gaussian blur (the older design of blurred_edge_CL) | camera | 24 | 10 s |
| `blurred_edge_OL` | `old_3\blurred_edge_OL_exp.py` | Open loop responses to a revolving edge with different degrees of gaussian blur | camera | 24 | 10 s |
| `blurred_edge_speed_CL` | `cur_1\blurred_edge_speed_CL_exp.py` | Closed loop responses to an edge that revolves at different speeds, both ways | camera | 20 | 10 s |
| `blurred_edge_speed_OL` | `cur_1\blurred_edge_speed_OL_exp.py` | Open loop responses to an edge that revolves at different speeds, both ways | camera | 20 | 10 s |
| `compass` | `old_3\compass_exp.pyx` | A picture of a compass around the fly, still in the arena, for 75 s | camera | 1 | 75 s |
| `contrast_grating` | `old_4\contrast_grating_exp.py` | A grating straight ahead (25 degrees a cycle, 10 Hz) at 10 contrasts from 0 to 1, drifting to either side | light, wingbeat | 20 | 2.75 s |
| `coordinate_test` | `old_4\coordinate_test_exp.py` | One white line on black, to check the directions | camera | 5 | 5 s |
| `edges_blurred` | `old_3\edges_blurred_exp.py` | Closed loop responses to a single edge (a ramp of brightness all the way around, 1024 columns, blue, -36 to 36 degrees) at three blurs | camera | 6 | 10 s |
| `edges_open_loop` | `old_5\edges_open_loop_exp.py` | Open loop responses to a single edge (a ramp of brightness all the way around, 1024 columns, blue, -36 to 36 degrees) at 8 places around the fly | camera | 32 | 1.2 s |
| `facilitation` | `cur_2\facilitation_exp.py` | Pat Shoemaker's test of facilitation | daq, light | 25 | path |
| `facilitation_phone` | `phone\facilitation_exp.py` | Pat Shoemaker's test of facilitation, as run on the phone | daq, light | 25 | path |
| `flicker` | `old_3\flicker_exp.py` | A flicker at 60 Hz for 5 s, with the video of the fly stored | camera | 1 | 5 s |
| `flow` | `cur_2\flow_exp.pyx` | Look around in a cloud of dots with the arrow keys, with a fly on the magnetic tether | camera, keys | 1 | endless |
| `flow_6_degrees` | `cur_2\flow_6_degrees_exp.pyx` | What is left switched on of a test of optic flow in six degrees of freedom | camera | 2 | 20 s |
| `flow_old3` | `old_3\flow_exp.py` | Fly through a cloud of dots with the arrow keys, on the rigid tether, with a white bar; the view starts turned 45 degrees to the right | wingbeat, keys | 1 | endless |
| `flow_old5` | `old_5\flow_exp.py` | Fly forwards through a cloud of dots at 0.02 a frame, steering with the arrow keys, on the rigid tether, with a white bar; the view starts turned 45 degrees to the right | wingbeat, keys | 1 | endless |
| `fly_tuning` | `cur_1\fly_tuning_exp.py` | A cloud of dots that swings 600 degrees around the fly and back, without an end | camera | 1 | endless |
| `fourier_feedback_HD` | `old_4\fourier_feedback_HD_exp.py` | A bar that is a piece of the background of random stripes (512 stripes), so that it only shows when one of them moves | camera | 50 | 6 s |
| `fourier_feedback_LD` | `old_4\fourier_feedback_LD_exp.py` | A bar that is a piece of the background of random stripes (128 stripes), so that it only shows when one of them moves | camera | 50 | 6 s |
| `gain` | `old_6\gain_exp.pyx` | The effect of the gain on the response to a field of dots, dark or light | camera | 22 | 3 s |
| `grating_series` | `old_6\grating_series_exp.py` | A grating straight ahead that drifts at 3 Hz, at 10 wavelengths from 10 to 80 degrees, in front of a field of dots | wingbeat | 10 | 1 s |
| `grating_sf_tuning` | `old_6\grating_sf_tuning_exp.py` | A grating that drifts at 3 Hz (11.5 degrees a cycle) at 11 azimuths from 90 degrees on one side to 90 on the other, in front of a field of dots | wingbeat | 11 | 1 s |
| `microsaccade` | `old_6\microsaccade_exp.pyx` | An older form of the gain experiment (nothing in it is about saccades) | camera | 22 | 2 s |
| `motion_bar_revolving` | `old_6\motion_bar_revolving_exp.pyx` | A bar that is a piece of a pattern of random stripes revolves at 180 degrees a second, to either side, from one of 12 azimuths, on a background of random stripes in closed or open loop that stands still or revolves at 135 degrees a second | camera | 144 | 3 s |
| `motion_bar_revolving_starts` | `old_6\motion_bar_revolving_starts_exp.py` | A bar that is a piece of the background of random stripes, in blue where the background is white, revolves at 180 degrees a second, to either side, from one of 12 azimuths | camera | 144 | 10 s |
| `motion_vs_luma_bar_wagging` | `cur_2\motion_vs_luma_bar_wagging_exp.py` | A motion defined bar (a 30 degree window onto random stripes) that stays still for a second and then wags 135 degrees to the back and again to the front, twice a second, on the right or on the left of the fly; on random stripes in closed or open loop, or on gray | camera | 6 | 10 s |
| `motion_vs_luma_bar_wagging_old5` | `old_5\motion_vs_luma_bar_wagging_exp.py` | A bar that stays still for a second and then wags 180 degrees to the back and again to the front, twice a second, on the right or on the left of the fly | camera | 12 | 10 s |
| `mseq_test` | `cur_1\mseq_test_exp.py` | The reference light flickers as an m-sequence of 2 ** 11 - 1 frames, and the DAQ gets the same sequence on a digital output | camera, daq, light | 1 | 10 s |
| `mseq_test_phone` | `phone\mseq_test_exp.py` | The reference light flickers as an m-sequence of 2 ** 10 - 1 frames, and the DAQ gets the same sequence on a digital output | camera, daq, light | 1 | 10 s |
| `natural_images` | `old_3\natural_images_exp.pyx` | Each picture of a folder around the fly in open loop for 75 s | camera | 1 | 75 s |
| `natural_images_blurred` | `old_3\natural_images_blurred_exp.pyx` | One natural picture around the fly (the second .jpg of experiments/natural_images), mirrored, still in the arena, at 6 blurs, 15 s each | camera | 6 | 15 s |
| `odor_test` | `cur_2\odor_test_exp.py` | A test of the odor valves | camera, odor | 1 | endless |
| `optic_flow_4_kinds` | `cur_2\optic_flow_4_kinds_exp.py` | Four kinds of optic flow from a layer of dots | camera | 5 | 10 s |
| `optic_flow_velocity_tuning` | `cur_2\optic_flow_velocity_tuning_exp.py` | Closed loop translation through a layer of dots | camera | 8 | 2 s |
| `pt_flow` | `old_6\pt_flow_exp.py` | Open loop optic flow on the rigid tether | wingbeat | 2 | 2 s |
| `pt_flow_series` | `old_6\pt_flow_series_exp.py` | Open loop optic flow on the rigid tether | wingbeat | 11 | 1 s |
| `revolving_fbar` | `cur_2\revolving_fbar_exp.py` | A motion defined bar (a 30 degree window onto a piece of the background's own random stripes) that revolves on a background of random stripes, each in closed or in open loop | camera | 8 | 10 s |
| `revolving_fbar_old5` | `old_5\revolving_fbar_exp.py` | A motion defined bar in open loop that revolves on a background of random stripes, which revolves too (the older design of revolving fbar) | camera | 12 | 10 s |
| `simple_test` | `old_6\simple_test_exp.py` | A field of dots that revolves twice around the fly in 10 s, whatever the fly does | camera | 1 | 10 s |
| `simple_texture` | `old_3\simple_texture_exp.pyx` | A grating of dark bars 30 degrees wide, 60 degrees apart, still in the arena, with the odor on, until the experiment is stopped | camera, odor | 1 | endless |
| `spatiotemporal_tuning` | `old_6\spatiotemporal_tuning_exp.py` | The optomotor response to sine gratings around the fly | camera | 120 | 2.5 s |
| `thrust_yaw_closed` | `old_3\thrust_yaw_closed_exp.pyx` | Thrust speed tuning in a layer of dots, with the yaw closed (-1) or open (0) | camera | 22 | 5 s |
| `trans_along_azimuth` | `cur_2\trans_along_azimuth_exp.py` | Closed loop translation through a layer of dots along an azimuth | camera | 11 | 10 s |
| `visuo_olfactory_clamp` | `cur_2\visuo_olfactory_clamp_exp.py` | Odor and a visual clamp | camera, odor | 4 | 25 s |
| `visuo_olfactory_tracking` | `old_3\visuo_olfactory_tracking_exp.py` | Does tracking an odor depend on visual texture? 15 seconds of a 30 degree grating that stays put in the arena, then 15 seconds in which either the grating goes (all dark) or a dark mask comes on that leaves a soft window on the grating behind the fly, with and without the odor | camera, odor | 4 | 30 s |
| `wf_feedback` | `old_6\wf_feedback_exp.py` | A background of random stripes at 9 gains from -4 to 4 | camera | 36 | 6 s |
| `wf_velocity_tuning` | `old_6\wf_velocity_tuning_exp.py` | A background of random stripes, of 128 or of 512 stripes, in closed loop | camera | 50 | 4 s |

"a test lasts" is the duration of the experiment; some tests have their own. `endless` is
a test that runs until it is stopped by hand, and `light`, `jitter` and `path` are once
through that list.

On the page for a phone (`run_web.py`): 44 of the 55 are taken. The other 11 are refused
with a line that says why. Seven are steered by the wingbeat analyzer, which only the
window can do (`contrast_grating`, `grating_series`, `grating_sf_tuning`, `pt_flow`,
`pt_flow_series`, `flow_old3`, `flow_old5`), one needs the arrow keys (`flow`), and three
have a test without an end (`fly_tuning`, `odor_test`, `simple_texture`).

Pictures: `compass`, `natural_images`, `natural_images_blurred`, `odor_test` and
`visuo_olfactory_clamp` name picture files (`calibrations/compass.png`,
`experiments/natural_images/*.jpg`) that are not in this repository. The magnocube
repository has them, in `experiments/calibrations` and `experiments/natural_images`. A name
like that is looked for next to the script and then in the folder that the program is
started in. So with those two folders copied to `experiments\` in the folder that the
program is started in, four of the five find their pictures; `compass` looks for
`calibrations\compass.png` there, one folder higher, as its old script did.
