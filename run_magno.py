#! /usr/bin/env python
"""Run holocore on a magnetic tether rig (ported from magnocube).

Like run.py, but a camera also tracks the heading of the fly, so
that the experiments in magno_experiments can run in closed loop.

    python run_magno.py                     the first camera PySpin finds
    python run_magno.py --camera dummy      a synthetic fly, no hardware
    python run_magno.py --camera dummy-saccades --wings
                                            one that turns in saccades, with wings
    python run_magno.py --camera fly.mp4    a recorded video of a fly
    python run_magno.py --camera none       a rig without a camera (the phone)

Add  --viewport test_viewport.config  to try it in a window on a desk
instead of on the projector of the rig.

Options that are the same every time can go into a settings file,
holocube_settings.ini in the folder this is started from (see
holocube_settings.example.ini). What is given here counts over what
the file says, and  --no-settings  leaves the file out.
"""
import argparse
import configparser
import importlib.util
import os
import sys

SETTINGS_FN = 'holocube_settings.ini'

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument(
    '--camera', default='auto',
    help="where the frames of the fly come from: 'auto' for the first camera "
         "that PySpin finds (the default), 'dummy' for a synthetic fly "
         "('dummy-saccades' for one with wings that turns in saccades), the "
         "path to a video file, or 'none' for a rig without a camera: the "
         "heading is then 0 in every experiment, and no video is stored")
parser.add_argument(
    '--video-rate', default=None, metavar='RATE',
    help="how fast a video file is handed out, in frames a second: 'own' "
         "for the frame rate of the file, or a number (default: 30, as in "
         "magnocube)")
parser.add_argument(
    '--viewport', default='magno_viewport.config',
    help="the viewport config file (default: magno_viewport.config)")
parser.add_argument(
    '--experiments', default='magno_experiments',
    help="the folder of experiments to load (default: magno_experiments)")
parser.add_argument(
    '--freq', type=int, default=120,
    help="frames per second of the experiments and the display (default: 120)")
parser.add_argument(
    '--no-randomize', action='store_true',
    help="run the tests of an experiment in the order they were added")
parser.add_argument(
    '--no-display', action='store_true',
    help="do not open the live video display of the fly")
parser.add_argument(
    '--daq', default='dummy',
    help="the config file of a National Instruments DAQ, like DAQ.ini "
         "(default: 'dummy', no DAQ)")
parser.add_argument(
    '--multiplexer', default='dummy',
    help="the serial port of the multiplexer, like COM3 "
         "(default: 'dummy', no multiplexer)")
parser.add_argument(
    '--arduino', default='dummy',
    help="the serial port of the wingbeat analyzer of a rigid tether, like "
         "COM4 (default: 'dummy', one that reads random numbers)")
parser.add_argument(
    '--gui', default=None, metavar='HOST:PORT',
    help="send the video, the tracking data and the stimulus to the GUI "
         "that listens there, and take commands from it. run_gui.py "
         "starts this program with that option")
parser.add_argument(
    '--data', default=None,
    help="the data folder, which also gets the folder provenance with the "
         "ledger of sealed files (default: the folder data next to the "
         "folder of experiments)")
parser.add_argument(
    '--seed', type=int, default=None,
    help="the session seed for the random patterns and test orders "
         "(default: a new one each time; it is stored with the data)")
parser.add_argument(
    '--replay', default=None, metavar='H5_FILE',
    help="use the seeds and the test order stored in this data file, to "
         "show the same stimulus again")
parser.add_argument(
    '--archive', default=None,
    help="a second folder that gets a copy of every sealed file and "
         "ledger line, like a share that only the head of the lab can change")
parser.add_argument(
    '--database', default=None,
    help="the sqlite file that gets a row for every run: who, when, the "
         "configuration and the version of the script (default: "
         "provenance/runs.sqlite in the data folder)")
parser.add_argument(
    '--wings', action='store_true',
    help="measure the stroke amplitude of each wing, on the wing ring of "
         "the video display (an experiment that uses the wings turns this "
         "on by itself)")
parser.add_argument(
    '--pose', default=None, metavar='MODEL',
    help="also find the body and the head with a pose model, in a thread "
         "of its own: the folder of a model exported from DeepLabCut (it "
         "needs DeepLabCut-live, and has not run yet), or 'fake' for a "
         "stand-in that only works with the synthetic fly. The signals "
         "head_angle and pose_heading then have values")
parser.add_argument(
    '--no-record', action='store_true',
    help="do not seed, store the scripts or seal the data")
parser.add_argument(
    '--settings', default=None, metavar='FILE',
    help=f"the settings file: its section [run] gives the options above "
         f"their values, and its section [ledger] says where a copy of the "
         f"ledger goes (default: {SETTINGS_FN} in this folder, if it is there)")
parser.add_argument(
    '--no-settings', action='store_true',
    help="do not read a settings file")


def read_run_settings(parser, argv):
    """Make the values in the section [run] of the settings file the
    defaults of the options. Returns the file that was read, or None."""
    first = argparse.ArgumentParser(add_help=False)
    first.add_argument('--settings', default=None)
    first.add_argument('--no-settings', action='store_true')
    known, _ = first.parse_known_args(argv)
    if known.no_settings:
        return None
    fn = known.settings or SETTINGS_FN
    if not os.path.isfile(fn):
        if known.settings:
            parser.error(f"cannot find the settings file {fn}")
        return None
    info = configparser.ConfigParser(inline_comment_prefixes=(';',))
    try:
        info.read(fn, encoding='utf-8')
    except configparser.Error as err:
        parser.error(f"cannot read the settings file {fn}: {err}")
    actions = {action.dest: action for action in parser._actions}
    defaults = {}
    for key, text in (info['run'].items() if info.has_section('run') else ()):
        dest = key.strip().replace('-', '_')
        action = actions.get(dest)
        if action is None or dest in ('settings', 'no_settings', 'help', 'gui', 'replay'):
            parser.error(f"{fn}: [run] has '{key}', which is not an option that a settings file can set")
        text = text.strip()
        if isinstance(action, argparse._StoreTrueAction):
            if text.lower() not in ('yes', 'no', 'true', 'false', 'on', 'off', '1', '0'):
                parser.error(f"{fn}: {key} = {text}: it is yes or no")
            defaults[dest] = text.lower() in ('yes', 'true', 'on', '1')
        elif text == '':
            continue
        else:
            try:
                defaults[dest] = action.type(text) if action.type else text
            except ValueError:
                parser.error(f"{fn}: {key} = {text}: not a value for --{key}")
    parser.set_defaults(**defaults)
    return os.path.abspath(fn)


settings_fn = read_run_settings(parser, sys.argv[1:])
args = parser.parse_args()
# 'none' in the settings file or on the command line switches these off
for name in ('archive', 'database', 'data', 'seed', 'video_rate', 'pose'):
    if isinstance(getattr(args, name), str) and getattr(args, name).lower() == 'none':
        setattr(args, name, None)

# the windows open as soon as hc is imported, so this comes after the
# arguments are read
import pyglet
import holocore.hc as hc

# find the fly first, so that a missing camera stops this right away
if args.wings:
    hc.camera.set_wing_analysis(True)
if args.video_rate is not None:
    hc.camera.video_rate = args.video_rate if args.video_rate == 'own' else float(args.video_rate)
try:
    hc.camera.setup(args.camera)
except (RuntimeError, FileNotFoundError) as err:
    sys.exit(f"\n{err}\nFor example: python run_magno.py --camera dummy\n")

# a pose model next to the rings, for the angle of the head. It is made
# here, so that a missing model stops this before the windows are set up
pose_model = None
if args.pose is not None:
    from holocore import pose_tracker
    try:
        if args.pose == 'fake':
            if not hasattr(hc.camera.video, 'tail_length'):
                raise RuntimeError("--pose fake only knows the synthetic fly (--camera dummy)")
            pose_model = pose_tracker.FakePose(hc.camera.video)
        else:
            pose_model = pose_tracker.DLCPose(args.pose)
    except Exception as err:
        sys.exit(f"\nNo pose model: {err}\n")

hc.control.start()
hc.window.start(config_file=args.viewport)
hc.arduino.start(args.arduino)
hc.multiplexer.start(args.multiplexer)
hc.daq.start(args.daq, show=False)

# the live video display runs as its own process and needs Qt. The GUI
# shows the video itself, and takes the place of the control window
display = not args.no_display and args.gui is None
if args.gui is not None:
    hc.control.set_visible(False)
if display:
    missing = [name for name in ('PyQt5', 'pyqtgraph')
               if importlib.util.find_spec(name) is None]
    if missing:
        print(f"No video display, because {' and '.join(missing)} "
              "could not be found. The heading is still tracked.")
        display = False
if display:
    hc.camera.display_start()
hc.camera.capture_start()
if pose_model is not None:
    hc.camera.pose = pose_tracker.PoseThread(hc.camera, pose_model)
    hc.camera.pose.start()

# keep the seeds and the scripts with the data of each run, and seal
# the files when it ends. This comes before the experiments are loaded,
# because loading them is when their random patterns are made
if not args.no_record:
    data_dir = args.data
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(os.path.abspath(args.experiments)), 'data')
    sources = [os.path.abspath(__file__), args.viewport, hc.camera.config_fn]
    if args.daq != 'dummy':
        sources.append(args.daq)
    if settings_fn is not None:
        sources.append(settings_fn)
    hc.recorder.start(root=data_dir, seed=args.seed, archive=args.archive, sources=sources,
                      database=args.database)
    # the configuration that goes with each run into the database: the
    # options above, and the tracking parameters and whatever was typed
    # into the video display, as they are when the experiment starts
    settings = {key: val for key, val in vars(args).items()
                if key not in ('replay', 'archive', 'database', 'data', 'gui', 'settings', 'no_settings')}
    settings['gui'] = args.gui is not None
    settings['settings_file'] = settings_fn is not None
    hc.recorder.add_config('run', settings)
    hc.recorder.add_config('tracking', hc.camera.config_fn)
    # which of red, green and blue the window uses (channels and
    # ref_channels of the viewport config file)
    hc.recorder.add_config('display', lambda: {'channels': hc.window.channels,
                                               'ref_channels': hc.window.ref_channels})
    # exposure, frame rate, gain and gamma of the camera, if it has them
    hc.recorder.add_config('camera', lambda: hc.camera.settings.values())
    if args.replay:
        hc.recorder.replay_from(args.replay)
    # a copy of every ledger line to a place online, if the settings file
    # names one. Nothing is sent while a test is recorded
    if settings_fn is not None:
        hc.recorder.start_online(settings_fn, busy=lambda: bool(hc.camera.storing))

# with a camera, the scheduler plots the heading in the control window
hc.scheduler.start(hc.window, hc.control,
                   randomize=not args.no_randomize, default_rest_time=.1,
                   freq=args.freq, camera=hc.camera)


def close_devices():
    """Stop the threads, the video display and any devices"""
    for name, device in (('camera', hc.camera), ('daq', hc.daq),
                         ('multiplexer', hc.multiplexer)):
        try:
            device.close()
        except Exception as err:
            print(f"problem closing the {name}: {err}")


try:
    hc.scheduler.load_dir(args.experiments, suffix=('exp.py', 'rest.py'))
except BaseException:
    # a script that fails to load should not leave the camera running
    close_devices()
    raise
if args.gui is not None:
    hc.gui.start(args.gui, hc.camera, hc.window, hc.scheduler)

print('')
print(f"camera      - {hc.camera.get_source_name()}")
print(f"daq         - {args.daq}")
print(f"multiplexer - {args.multiplexer}")
if args.arduino != 'dummy':
    print(f"arduino     - {args.arduino}")
print('ready')


# closing the control window is the same as the Quit button
@hc.control.event
def on_close():
    hc.scheduler.quit_all()


def draw(dt, window):
    """Redraw a window, unless it has been closed"""
    if window in pyglet.app.windows:
        window.draw(dt)


def frame(dt):
    """One frame of the experiment: set the stimuli, then draw them"""
    hc.scheduler.show_frame(dt)
    draw(dt, hc.window)


# The scheduler and pyglet each keep their own clock for setting and
# for drawing the stimuli, so a frame of an experiment can be drawn
# twice or not at all. In closed loop every frame should be seen once,
# as in magnocube, so here each frame is set and then drawn right away,
# in step with the display. The control window is drawn less often and
# does not wait for its display, so it cannot hold up the stimulus.
pyglet.clock.unschedule(hc.scheduler.show_frame)
pyglet.clock.schedule_interval(frame, 1. / args.freq)
hc.control.set_vsync(False)
if args.gui is None:
    pyglet.clock.schedule_interval(draw, 1. / 30, hc.control)

try:
    pyglet.app.run(None)
finally:
    # finish sealing the last data files
    hc.recorder.wait()
    close_devices()
