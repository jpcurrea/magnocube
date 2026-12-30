"""The start-up that run.py shares: a stand-in.

run.py takes its start-up from holocore.launch since the upstream
commit b3a429b ("Extract shared launch setup from run script"), and the
module itself was not added to the upstream repository, so run.py could
not start. This file holds the start-up that run.py had before that
commit, behind the two functions that run.py calls, with the scheduler
driven by the drawing of the window as the later upstream commits allow.

PLACEHOLDER(user): replace this file with Jamie's own launch.py when it
is in the repository. What --camera should do there is not known here.

run_magno.py, run_gui.py and run_web.py do not use this module.
"""

import pyglet


def add_arguments(parser):
    """Add the options of run.py to an argparse parser."""
    parser.add_argument('--config', default='test_viewport.config',
                        help="the viewport config file of the stimulus window (default: test_viewport.config)")
    parser.add_argument('--camera', default=None,
                        help="kept for run.py, and not used by this stand-in: "
                             "run_magno.py and run_gui.py track a fly with a camera")
    parser.add_argument('--experiments', default='experiments',
                        help="the folder of the experiment scripts (default: experiments)")


def draw(dt, window):
    """Redraw a window, unless it has been closed."""
    if window in pyglet.app.windows:
        window.draw(dt)


def start_holocube(hc, config_file='test_viewport.config', camera=None, frame_rate=120,
                   experiments='experiments'):
    """Start the windows, the arduino and the scheduler, and load the
    experiments. hc is the holocore.hc module.

    run.py starts pyglet without a redraw interval, so the windows are
    drawn from here: the stimulus window frame_rate times a second, and
    it runs one frame of the scheduler each time it draws; the control
    window 30 times a second.
    """
    if camera is not None:
        print(f"--camera {camera} is not used by this start-up: see holocore/launch.py")
    hc.control.start()
    hc.window.start(config_file=config_file)
    hc.window.configure_frame_timing(frame_rate)
    hc.arduino.start('dummy')
    hc.scheduler.start(hc.window, hc.control, randomize=False, default_rest_time=.1,
                       freq=frame_rate, draw_driven=True)
    hc.scheduler.load_dir(experiments, suffix=('exp.py', 'rest.py'))
    pyglet.clock.schedule_interval(draw, 1. / frame_rate, hc.window)
    pyglet.clock.schedule_interval(draw, 1. / 30, hc.control)
