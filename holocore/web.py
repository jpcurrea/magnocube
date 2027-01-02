"""Show the stimulus on a phone, or on anything else with a browser.

One computer has the camera. It tracks the fly as always, and it is
also a small web server. A phone (or a tablet, or another computer)
opens the page of that server and draws the stimulus with WebGL. The
computer sends the page every heading as soon as it is measured, and
the page turns the stimulus with the newest one each time its screen
is redrawn. Nothing is installed on the phone.

    python run_web.py bar.json --camera dummy-saccades

A screen is one flat rectangle, given by its size and its place, or
the viewports of a viewport config file, each drawn in its own part
of the page: the two halves of a folded phone, for one (see
read_layout and phone_viewport_alt.config).

and then, on the phone, the address that this prints, like
http://192.168.1.20:8765/

The experiment is a description: the same json file that
holocore.build and the builder window (run_gui.py --build) make. The
work is done here and not in the page. This module makes the patterns
and the dots from the seeds of the run, reads the triggers at the rate
of the camera, and tells the page what to draw: the page only draws.

What it does and does not do
----------------------------
It draws what a description can hold: cylinders with every kind of
pattern (also your own kinds) in any colour, clouds of points, spots,
grating patches and gratings on a sphere (with a random sequence of
them, a subspace). A test can give each stimulus all that
holocore.build.motion has but a wingbeat gain: a gain, a velocity
with a delay, a start, a wave, the travel of points (thrust, slip,
lift, direction, relative, pitch and roll), a blur and a contrast for
a cylinder, a place with a jitter or a path for a spot, and hidden.
A test has its own background (also a flicker), light and odor. The
groups of tests, the choices and the places of a description are
made into tests as holocore.build.expand makes them. Triggers and
when (saccade, threshold, after, your own) change a gain or show and
hide a stimulus, as in holocore.build.

The devices of a description: without the camera the heading is 0
and no video is stored. That is how run_web.py starts unless --camera
names one (auto, dummy, dummy-saccades or a video file). The light is the patch of the page, which then shows what
the light of each test says, for a photodiode. The DAQ records into a
file of its own and its digital output is high during every test (it
cannot follow a sequence frame by frame: the page draws those frames,
and the photodiode on the patch is what tells when). The odor valves
open and close here, by the clock of this computer. The wingbeat
analyzer and the keys are not for a page.

What is given by the frame (the steps of a wave, a jitter, a path, a
sequence of the light or of the background) is shown one value for
each frame that the page draws, so it runs at the rate of that
screen: every frame that was drawn is in the data file with what it
showed. Smooth motions go by the clock.

It does not draw kinds of stimulus of your own (they are made of
pyglet), nor the starts, middles and ends that a script can add by
hand, nor motion(angles=...), which a description cannot hold anyway.
The display options of a description are ignored.

What is stored
--------------
For every run, a data file <time>_web.h5 in the folder of the
experiment, with the description, the seeds, every heading with the
time its camera frame arrived, and for every frame that every page
drew: when, which heading it used and where it put each stimulus. The
video of the fly is stored next to it and both are sealed and put in
the ledger, like any other run (see holocore.provenance).

Timing
------
The page and this computer have different clocks. The page asks for
the time over and over and keeps the answer that came back fastest,
which gives the difference to within about half of that round trip.
So the time of every drawn frame is known on the clock of this
computer. What the page cannot know is how long its screen takes to
show a frame after it was drawn. For that there is a patch in a
corner that flashes at the start of every test, on every change and
whenever asked: a photodiode on it measures the rest.

Things that need a decision or a measurement of yours are marked
PLACEHOLDER(user) in this file.
"""
import ast
import base64
import configparser
import hashlib
import json
import os
import queue
import re
import shutil
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
import types
import webbrowser

import numpy as np

from holocore import build
from holocore import eyes
from holocore import provenance

FORMAT = 'holocube-web-1'
GUID = b'258EAFA5-E914-47DA-95CA-C5AB0DC85B11'
CLIENT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web_client')
MIME = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
        '.css': 'text/css; charset=utf-8', '.png': 'image/png', '.ico': 'image/x-icon'}
# the codes that start a binary message, in both directions
SAMPLE, FRAMES = 1., 2.
# what the page reports for every frame that it draws, before the
# numbers of each stimulus (see Show.columns)
FRAME_COLUMNS = ('frame_time_page', 'frame_time', 'sample', 'heading', 'test', 'patch', 'count', 'ground')

DEFAULT_CONFIG = """\
# Settings of the stimulus on a phone (holocore.web, run_web.py).
# Lines that say PLACEHOLDER(user) are guesses that need your numbers.

[server]
# 0.0.0.0 lets other devices on the network open the page.
# 127.0.0.1 only lets this computer.
# PLACEHOLDER(user): which network the phone and this computer share
# (the lab network, the phone's own hotspot, or a USB tether). Anyone
# on that network can open the page: give a key to ask for one.
host = 0.0.0.0
port = 8765
key =

[display]
# the heading that the stimuli follow: smooth (the Kalman filter, as
# the stimulus on the rig does) or raw (as measured)
heading = smooth
# PLACEHOLDER(user): seconds to look ahead, by the angular velocity, to
# make up for the delay from the camera to the screen. 0 for none.
# Set it to the delay that the photodiode measures.
predict = 0
# the most that a prediction may move a stimulus, in degrees
predict_limit = 20
# linear, as the stimulus on the rig is drawn, or nearest for hard edges
texture_filter = linear
# how many frames the page gathers before it reports them
report_every = 12

[patch]
# A square in a corner for a photodiode: bottom_left, bottom_right,
# top_left, top_right or off.
# PLACEHOLDER(user): the corner and the size that the photodiode covers.
corner = bottom_left
# its side, as a part of the height of the screen
size = 0.12
# how many frames it stays light when it flashes
frames = 2
# seconds between flashes of their own, besides those at the start of
# a test and at a change. 0 for none.
every = 0

# One [screen ...] for each device. The page picks one with
# ?screen=front at the end of its address, or gets the first.

# A screen can take its views from a viewport config file, the kind
# that the window of holocube reads. The page draws every perspective
# viewport of that file in its own part of the screen, with the
# frustum, pan, tilt, dutch and scale factors that the file gives it.
# The first reference light of the file (projection = ref) is where
# the patch for the photodiode is drawn, in place of the corner above.
# This one is the folded phone: two halves, 45 degrees to each side.
# PLACEHOLDER(user): whether this is still how the phone is folded and
# where the fly is (phone_viewport_alt.config, from 2024-10-31).
[screen fold]
viewports = phone_viewport_alt.config
# The brightness of the screen itself, made even. Any screen can have
# these 5 lines, and one without them is left as it is. The numbers here
# were found on the folding phone (SM-F926U1) on 2026-12-30, on the plain
# gray page: s 1.5, then c 0.3 0.013 0.5.
# PLACEHOLDER(user): a check of them with a light meter, or a camera at
# a fixed exposure, where the fly is (see the README).
# A screen is dimmer where it is seen at a slant. skew_power says how
# much: its light goes with the cosine of the slant to that power. 0
# is for a screen that looks the same from every side, and leaves the
# picture as it is. Every part of the picture is brought to what the
# part at a slant of skew_angle degrees shows: less slanted parts are
# dimmed, more slanted ones made lighter, as far as white goes.
skew_power = 1.5
skew_angle = 45
# A band along the fold, which is seen head on and so looks lighter.
# crease_depth is the part of the light that is taken away in the
# middle of the band (0 for no band, less than 0 to add light),
# crease_width how wide it is (the standard deviation of a bell curve)
# and crease_at where its middle is, both as parts of the width of the
# page.
crease_depth = 0.3
crease_width = 0.013
crease_at = 0.5
# Which of red, green and blue this screen uses, as letters: channels
# for the stimulus (with its background, and the gray between
# experiments), patch_channels for the patch of the photodiode. gb
# leaves red dark, b is blue alone. Any screen can have these 2 lines.
# Without them a screen with viewports uses what its viewport config
# file says under [screen] (channels and ref_channels, as the window of
# the rig reads them), and otherwise all three.
# channels = rgb
# patch_channels = rgb

# Or one flat screen, given by its size and its place.
# pan, tilt and dutch are those of a viewport in the viewport config
# file: where the middle of the screen is, seen from the fly.
# PLACEHOLDER(user): all of these, for where the phone sits on the rig.
[screen front]
pan = 0
tilt = 0
dutch = 0
# the size of the lit part of the screen and how far the fly is from it
width_mm = 150
height_mm = 68
distance_mm = 40
# where the point of the screen nearest to the fly is, from its middle
center_x_mm = 0
center_y_mm = 0
# -1 if the fly sees the screen in a mirror
scale_x = 1

[eyes]
# The field of view of the fly, for the preview: v in the preview goes
# from the picture of the screen to what the fly sees of it.
# shape = measured: the outlines of holocore/eye_field.npz, which were
# made from the optical axes of the ommatidia of a fly (see
# holocore/eyes.py, and python -m holocore.eyes for what it holds).
# shape = simple: outlines from the angles below.
shape = measured
# The angles of the simple shape, in degrees, left and right as the fly
# has them. Read off two renderings of the same ommatidia with their
# axes drawn as rays (2026-12-31).
# How far the right eye sees to the left of straight ahead, at the
# horizon, and the left eye to the right: between them both eyes see.
binocular_left = 17
binocular_right = 18.8
# how far above and below the horizon that zone of both eyes reaches
binocular_up = 87
binocular_down = 75
# from straight back to where the left eye, and the right eye, starts
# to see, at the horizon: between them neither eye sees
blind_left = 15
blind_right = 23
# PLACEHOLDER(user): how far above and below the horizon that blind
# zone reaches. The renderings do not say.
blind_up = 60
blind_down = 60
"""


# ------------------------------------------------------------- settings
# which of red, green and blue a screen uses, when its section says
# nothing: channels for the stimulus (with its background and the gray
# between experiments), patch_channels for the patch of the photodiode
COLOR_DEFAULTS = {'channels': 'rgb', 'patch_channels': 'rgb'}


def as_channels(text, what='channels'):
    """Which of red, green and blue are used, from what a settings
    file says: the letters r, g and b in any order, with or without
    spaces or commas, as in  gb  or  g, b . Gives them as 'rgb',
    'gb', 'b'... (the same as as_channels of holocore.windows)."""
    letters = ''.join(str(text).lower().replace(',', ' ').split())
    if not letters or any(letter not in 'rgb' for letter in letters):
        raise ValueError(f"{what} is one or more of the letters r, g and b (as in gb), and not {text!r}")
    return ''.join(letter for letter in 'rgb' if letter in letters)


def check_colors(colors, where='the colours of a screen'):
    """channels and patch_channels of a screen, checked: both, as
    'rgb', 'gb'... What is not given is 'rgb'."""
    unknown = sorted(key for key in colors if key not in COLOR_DEFAULTS)
    if unknown:
        raise ValueError(f"{where}: there is no {', '.join(unknown)}, only {', '.join(COLOR_DEFAULTS)}")
    out = dict(COLOR_DEFAULTS)
    for key, val in colors.items():
        out[key] = as_channels(val, f"{where}: {key}")
    return out


def keep_colors(fn, screen, colors):
    """Write the colours of a screen into the settings file, as the
    lines channels and patch_channels of its section, so that the next
    start has them. The rest of the file stays as it is: a line that
    is there is changed, one that is commented out (as in a new file)
    is put to use, and otherwise the lines go to the end of the section.

    Parameters
    ----------
    fn : str
        The settings file, like web.config.
    screen : str
        The name of the screen: its section is [screen NAME].
    colors : dict
        channels and patch_channels, as 'rgb', 'gb'...
    """
    colors = check_colors(colors)
    with open(fn, 'r', encoding='utf-8', newline='') as file:
        text = file.read()
    ending = '\r\n' if '\r\n' in text else '\n'
    lines = text.split(ending)
    starts = [num for num, line in enumerate(lines)
              if re.match(r'\[\s*screen\s+' + re.escape(screen) + r'\s*\]\s*$', line.strip(), re.IGNORECASE)]
    if not starts:
        raise ValueError(f"{fn} has no section [screen {screen}] to write the colours into")
    first = starts[0] + 1
    last = next((num for num in range(first, len(lines)) if lines[num].lstrip().startswith('[')), len(lines))
    for key in COLOR_DEFAULTS:
        line = f"{key} = {colors[key]}"
        used = [num for num in range(first, last) if re.match(rf'\s*{key}\s*[=:]', lines[num])]
        spare = [num for num in range(first, last) if re.match(rf'\s*[#;]\s*{key}\s*=\s*[rgb, ]+$', lines[num])]
        if used or spare:
            lines[(used or spare)[0]] = line
        else:
            # after the last line of the section that says something
            at = max((num for num in range(first, last) if lines[num].strip()), default=first - 1) + 1
            lines.insert(at, line)
            last += 1
    with open(fn, 'w', encoding='utf-8', newline='') as file:
        file.write(ending.join(lines))


def on_this_computer(address):
    """Whether a page was opened on the computer that runs the program."""
    host = str(address[0]) if address else ''
    return host.startswith('127.') or host in ('::1', '::ffff:127.0.0.1', 'localhost')


# what a screen has for its own brightness, when its section says nothing
SHADE_DEFAULTS = {'skew_power': 0., 'skew_angle': 45., 'crease_depth': 0., 'crease_width': .01, 'crease_at': .5}


def check_shade(shade, where='the brightness of a screen'):
    """The numbers for the brightness of a screen, checked.

    Parameters
    ----------
    shade : dict
        Any of skew_power, skew_angle, crease_depth, crease_width and
        crease_at (see the settings file). The others get the values
        that leave the picture as it is.
    where : str
        What to call it in an error.

    Returns
    -------
    shade : dict
        All 5, as floats.
    """
    unknown = sorted(key for key in shade if key not in SHADE_DEFAULTS)
    if unknown:
        raise ValueError(f"{where}: there is no {', '.join(unknown)}, only {', '.join(SHADE_DEFAULTS)}")
    out = dict(SHADE_DEFAULTS)
    for key, val in shade.items():
        try:
            out[key] = float(val)
        except (TypeError, ValueError):
            raise ValueError(f"{where}: {key} is a number, not {val!r}") from None
        if not np.isfinite(out[key]):
            raise ValueError(f"{where}: {key} is a number, not {val!r}")
    if not 0. <= out['skew_power'] <= 10.:
        raise ValueError(f"{where}: skew_power is from 0 (the picture as it is) to 10")
    if not 0. <= out['skew_angle'] < 90.:
        raise ValueError(f"{where}: skew_angle is in degrees, from 0 to less than 90")
    if not -1. <= out['crease_depth'] < 1.:
        raise ValueError(f"{where}: crease_depth is a part of the light, from -1 to less than 1 (0 for no band)")
    if not 0. < out['crease_width'] <= 1.:
        raise ValueError(f"{where}: crease_width is a part of the width of the page, more than 0")
    if not 0. <= out['crease_at'] <= 1.:
        raise ValueError(f"{where}: crease_at is a part of the width of the page, from 0 to 1")
    return out


def read_settings(fn):
    """Read the settings file, making it with the defaults if there is none.

    Parameters
    ----------
    fn : str
        The file, like web.config.

    Returns
    -------
    settings : dict
        With 'server', 'display' and 'patch' (dicts), and 'screens': a
        dict of the screens by name, in the order of the file. A
        screen is a dict of the numbers of one flat screen, or, with
        viewports = a file, {'viewports': the file, 'layout': what
        read_layout made of it}. Either kind also has 'shade': the
        numbers for its own brightness (see check_shade).
    """
    if not os.path.exists(fn):
        with open(fn, 'w', encoding='utf-8', newline='\n') as file:
            file.write(DEFAULT_CONFIG)
        print(f"web         - wrote the settings file {fn}: its flat screen is a guess")
    folder = os.path.dirname(os.path.abspath(fn))
    defaults = configparser.ConfigParser()
    defaults.read_string(DEFAULT_CONFIG)
    default_screen = dict(defaults['screen front'])
    parser = configparser.ConfigParser()
    parser.read_string(DEFAULT_CONFIG)
    for section in parser.sections():
        if section.startswith('screen'):
            parser.remove_section(section)
    parser.read(fn, encoding='utf-8')
    out = {'server': {'host': parser.get('server', 'host').strip(),
                      'port': parser.getint('server', 'port'),
                      'key': parser.get('server', 'key').strip()},
           'display': {'heading': parser.get('display', 'heading').strip(),
                       'predict': parser.getfloat('display', 'predict'),
                       'predict_limit': parser.getfloat('display', 'predict_limit'),
                       'texture_filter': parser.get('display', 'texture_filter').strip(),
                       'report_every': max(parser.getint('display', 'report_every'), 1)},
           'patch': {'corner': parser.get('patch', 'corner').strip(),
                     'size': parser.getfloat('patch', 'size'),
                     'frames': max(parser.getint('patch', 'frames'), 1),
                     'every': parser.getfloat('patch', 'every')},
           'screens': {}}
    # the field of view of the fly, for the preview
    out['eyes'] = eyes.check({key: parser.get('eyes', key) for key in eyes.FIELD}, f"{fn}: [eyes]")
    if out['display']['heading'] not in ('smooth', 'raw'):
        raise ValueError(f"{fn}: heading is smooth or raw, not {out['display']['heading']!r}")
    if out['display']['texture_filter'] not in ('linear', 'nearest'):
        raise ValueError(f"{fn}: texture_filter is linear or nearest")
    for section in parser.sections():
        if section.startswith('screen'):
            name = section[len('screen'):].strip() or 'screen'
            given = dict(parser[section])
            shade = check_shade({key: given.pop(key) for key in SHADE_DEFAULTS if key in given},
                                f"{fn}: [{section}]")
            colors = {key: given.pop(key) for key in COLOR_DEFAULTS if key in given}
            if given.get('viewports', '').strip():
                # the views of a viewport config file
                others = sorted(key for key in given if key != 'viewports')
                if others:
                    raise ValueError(f"{fn}: [{section}] takes its views from a file, so it cannot also have "
                                     f"{', '.join(others)}")
                layout_fn = find_file(given['viewports'].strip(), folder)
                layout = read_layout(layout_fn)
                # what the layout says about its colours holds, unless this section says otherwise
                colors = {**layout['colors'], **colors}
                out['screens'][name] = {'viewports': layout_fn, 'layout': layout, 'shade': shade,
                                        'colors': check_colors(colors, f"{fn}: [{section}]")}
                continue
            vals = dict(default_screen)
            vals.update(given)
            vals.pop('viewports', None)
            unknown = sorted(key for key in vals if key not in default_screen)
            if unknown:
                raise ValueError(f"{fn}: [{section}] has {', '.join(unknown)}, and a screen has "
                                 f"{', '.join(default_screen)} or viewports, and "
                                 f"{', '.join(list(SHADE_DEFAULTS) + list(COLOR_DEFAULTS))}")
            out['screens'][name] = {key: float(val) for key, val in vals.items()}
            out['screens'][name]['shade'] = shade
            out['screens'][name]['colors'] = check_colors(colors, f"{fn}: [{section}]")
    if not out['screens']:
        out['screens']['front'] = {key: float(val) for key, val in default_screen.items()}
        out['screens']['front']['shade'] = dict(SHADE_DEFAULTS)
        out['screens']['front']['colors'] = dict(COLOR_DEFAULTS)
    return out


def find_file(name, folder):
    """Where a file is that the settings name: as given if that is a
    whole path, else next to the settings file, in the folder that the
    program runs in, or in the folder of holocube, whichever has it."""
    if os.path.isabs(name):
        return name
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for where in (folder, os.getcwd(), root):
        if os.path.exists(os.path.join(where, name)):
            return os.path.abspath(os.path.join(where, name))
    return os.path.abspath(os.path.join(folder, name))


def read_layout(fn):
    """The viewports of a viewport config file, for a page to draw.

    The file is the kind that holocore.windows reads: a [screen] with
    the size of the window in pixels, and a section for each viewport.
    A perspective viewport becomes a view: its part of the window, and
    the frustum, pan, tilt, dutch and scale factors that it has in the
    file. Each reference light of a viewport with projection = ref
    becomes the place of a patch.

    Parameters
    ----------
    fn : str
        The file, like phone_viewport_alt.config.

    Returns
    -------
    layout : dict
        width, height: the size in pixels of the window that the file
        is for. bg_color: its background (not used: the description of
        an experiment gives the background). views: a list of dicts
        with name, rect (left, bottom, width and height as parts of
        the window, 0 to 1), frustum (left, right, bottom, top, near,
        far), pan, tilt, dutch (degrees) and scale (x, y, z). lights:
        a list of dicts with name and rect, one for each reference
        light. skipped: the viewports that a page does not draw.
    """
    if not os.path.exists(fn):
        raise FileNotFoundError(f"the viewport config file {fn} is not there")
    parser = configparser.ConfigParser()
    parser.read(fn, encoding='utf-8')
    width = parser.getfloat('screen', 'w_size', fallback=640.)
    height = parser.getfloat('screen', 'h_size', fallback=320.)
    if width <= 0 or height <= 0:
        raise ValueError(f"{fn}: w_size and h_size are the size of the window in pixels")
    background = ast.literal_eval(parser.get('screen', 'bg_color', fallback='[0., 0., 0., 1.]'))
    out = {'width': width, 'height': height, 'bg_color': [float(val) for val in background],
           'views': [], 'lights': [], 'skipped': []}
    # the colours that the window of the rig uses with this file: channels
    # for the stimulus and ref_channels for the reference lights, which
    # are the patch of a page
    out['colors'] = {}
    for key, mine in (('channels', 'channels'), ('ref_channels', 'patch_channels')):
        if parser.has_option('screen', key):
            out['colors'][mine] = as_channels(parser.get('screen', key), f"{fn}: {key}")
    for name in parser.sections():
        if name == 'screen':
            continue
        cfg = parser[name]
        # the same keys and the same values for a missing one as holocore.windows
        left, bottom = cfg.getfloat('left', 0.), cfg.getfloat('bottom', 0.)
        wide, high = cfg.getfloat('width', 100.), cfg.getfloat('height', 100.)
        scale = [cfg.getfloat('scale_x', 1.), cfg.getfloat('scale_y', 1.), cfg.getfloat('scale_z', 1.)]
        projection = cfg.get('projection', 'perspective').strip()
        if projection.startswith('persp'):
            frustum = [cfg.getfloat('frustum_left', -.1), cfg.getfloat('frustum_right', .1),
                       cfg.getfloat('frustum_bottom', -.1), cfg.getfloat('frustum_top', .1),
                       cfg.getfloat('frustum_near', .1), cfg.getfloat('frustum_far', 1.)]
            if wide <= 0 or high <= 0 or frustum[0] == frustum[1] or frustum[2] == frustum[3] or frustum[4] <= 0:
                raise ValueError(f"{fn}: the viewport {name} has no size, or a frustum without one")
            out['views'].append({'name': name, 'rect': [left / width, bottom / height, wide / width, high / height],
                                 'frustum': frustum, 'pan': cfg.getfloat('pan', 0.), 'tilt': cfg.getfloat('tilt', 0.),
                                 'dutch': cfg.getfloat('dutch', 0.), 'scale': scale})
        elif projection.startswith('ref'):
            # a light is a square of ref_pt_size pixels around a place that is
            # given in hundredths of its viewport, mirrored as the viewport is
            size = cfg.getfloat('ref_pt_size', 5.)
            coords = [float(val) for val in cfg.get('ref_coords', '50. 50. 0.').split()]
            for num in range(len(coords) // 3):
                across, up = coords[3 * num] / 100., coords[3 * num + 1] / 100.
                if scale[0] < 0:
                    across = 1. - across
                if scale[1] < 0:
                    up = 1. - up
                mid_x, mid_y = left + across * wide, bottom + up * high
                out['lights'].append({'name': f"{name} {num}",
                                      'rect': [(mid_x - size / 2.) / width, (mid_y - size / 2.) / height,
                                               size / width, size / height]})
        else:
            out['skipped'].append(name)
    if not out['views']:
        raise ValueError(f"{fn} has no perspective viewport for a page to draw")
    return out


def frustum_matrix(frustum, scale=(1., 1., 1.), far=None):
    """The projection of a viewport of holocore.windows: its frustum
    (left, right, bottom, top, near, far), then its scale factors,
    which are -1 where it is seen in a mirror. far replaces the one of
    the frustum."""
    left, right, bottom, top, near = [float(val) for val in frustum[:5]]
    far = float(frustum[5] if far is None else far)
    proj = np.array([[2 * near / (right - left), 0, (right + left) / (right - left), 0],
                     [0, 2 * near / (top - bottom), (top + bottom) / (top - bottom), 0],
                     [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
                     [0, 0, -1, 0]], dtype=float)
    return proj @ np.diag([float(scale[0]), float(scale[1]), float(scale[2]), 1.])


def view_matrix(pan, tilt, dutch):
    """The camera of a viewport: dutch, tilt and pan in degrees, as in
    windows.Viewport. A viewport with a pan looks to the left by it."""
    pan, tilt, dutch = np.radians([pan, tilt, dutch])
    sint, cost = np.sin(pan), np.cos(pan)
    pan_mat = np.array([[cost, 0, sint], [0, 1, 0], [-sint, 0, cost]])
    sint, cost = np.sin(tilt), np.cos(tilt)
    tilt_mat = np.array([[1, 0, 0], [0, cost, -sint], [0, sint, cost]])
    sint, cost = np.sin(dutch), np.cos(dutch)
    dutch_mat = np.array([[cost, -sint, 0], [sint, cost, 0], [0, 0, 1]])
    rot = dutch_mat @ tilt_mat @ pan_mat
    forward, up = rot @ np.array([0., 0., -1.]), rot @ np.array([0., 1., 0.])
    side = np.cross(forward, up)
    side /= np.linalg.norm(side)
    up = np.cross(side, forward)
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = side, up, -forward
    return view


def screen_matrix(screen, far=5., near=.1):
    """The projection and the view of a screen, as one matrix.

    It is the matrix of a viewport of holocore.windows with the same
    pan, tilt and dutch, and with the frustum that the size and the
    place of the screen give.

    Parameters
    ----------
    screen : dict
        pan, tilt, dutch (degrees), width_mm, height_mm, distance_mm,
        center_x_mm, center_y_mm and scale_x.
    far, near : float
        How far and how near it draws.

    Returns
    -------
    matrix : np.ndarray, shape (4, 4)
        Clip coordinates = matrix @ world coordinates.
    """
    dist = float(screen['distance_mm'])
    half_w, half_h = screen['width_mm'] / 2., screen['height_mm'] / 2.
    # the edges of the screen, seen from the point on it nearest to the fly
    left = (-half_w - screen['center_x_mm']) / dist * near
    right = (half_w - screen['center_x_mm']) / dist * near
    bottom = (-half_h - screen['center_y_mm']) / dist * near
    top = (half_h - screen['center_y_mm']) / dist * near
    proj = frustum_matrix([left, right, bottom, top, near, far], [float(screen.get('scale_x', 1.)), 1., 1.])
    return proj @ view_matrix(screen['pan'], screen['tilt'], screen['dutch'])


def screen_views(screen, far=5.):
    """What a page draws for a screen: one view for a flat screen, and
    one for each perspective viewport of a layout.

    Parameters
    ----------
    screen : dict
        A screen of the settings (see read_settings).
    far : float
        How far it draws. As in the window of holocube, where an
        experiment sets it, this replaces the far of a viewport.

    Returns
    -------
    views : list of dict
        Each with name, rect (left, bottom, width and height as parts
        of the page, 0 to 1) and matrix (4 by 4: clip coordinates =
        matrix @ world coordinates).
    """
    if 'layout' not in screen:
        return [{'name': 'screen', 'rect': [0., 0., 1., 1.], 'matrix': screen_matrix(screen, far=far)}]
    views = []
    for view in screen['layout']['views']:
        matrix = frustum_matrix(view['frustum'], view['scale'], far=far) @ view_matrix(
            view['pan'], view['tilt'], view['dutch'])
        views.append({'name': view['name'], 'rect': list(view['rect']), 'matrix': matrix})
    return views


def screen_shade(screen):
    """The brightness corrections of a screen, for its page.

    A flat screen is seen head on at the point nearest to the fly, and
    at a slant everywhere else: at the tangents (x, y) from that point
    the cosine of the slant is 1 / sqrt(1 + x^2 + y^2). The page works
    that out for each pixel from the tangents at the edges of a view.

    Parameters
    ----------
    screen : dict
        A screen of the settings (see read_settings).

    Returns
    -------
    shade : dict
        crease: at, width and depth of the band. skew: power, and
        cosine, that of the slant that all is brought to. views: for
        each view its rect (parts of the page) and tan: the tangents
        at its left, right, bottom and top edge, as the page shows it.
    """
    vals = screen.get('shade', SHADE_DEFAULTS)
    views = []
    if 'layout' in screen:
        for view in screen['layout']['views']:
            left, right, bottom, top, near = [float(val) for val in view['frustum'][:5]]
            # a mirrored view shows its right edge on the left
            if view['scale'][0] < 0:
                left, right = right, left
            if view['scale'][1] < 0:
                bottom, top = top, bottom
            views.append({'rect': list(view['rect']), 'tan': [left / near, right / near, bottom / near, top / near]})
    else:
        dist = float(screen['distance_mm'])
        half_w, half_h = screen['width_mm'] / 2., screen['height_mm'] / 2.
        left, right = (-half_w - screen['center_x_mm']) / dist, (half_w - screen['center_x_mm']) / dist
        if screen.get('scale_x', 1.) < 0:
            left, right = right, left
        views.append({'rect': [0., 0., 1., 1.],
                      'tan': [left, right, (-half_h - screen['center_y_mm']) / dist,
                              (half_h - screen['center_y_mm']) / dist]})
    return {'crease': {'at': vals['crease_at'], 'width': vals['crease_width'], 'depth': vals['crease_depth']},
            'skew': {'power': vals['skew_power'], 'cosine': float(np.cos(np.radians(vals['skew_angle'])))},
            'views': views}


def screen_shape(screen):
    """The width and the height of a screen, in any unit: a preview
    keeps that shape in a window of another one."""
    if 'layout' in screen:
        return [float(screen['layout']['width']), float(screen['layout']['height'])]
    return [float(screen['width_mm']), float(screen['height_mm'])]


def find_adb():
    """The Android tool adb, which talks to a phone on a USB cable: on
    the path, or where winget puts it. None if it is not there."""
    found = shutil.which('adb')
    if found:
        return found
    base = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Microsoft', 'WinGet', 'Packages')
    if os.path.isdir(base):
        for name in sorted(os.listdir(base)):
            fn = os.path.join(base, name, 'platform-tools', 'adb.exe')
            if name.startswith('Google.PlatformTools') and os.path.isfile(fn):
                return fn
    return None


def shade_words(vals):
    """The brightness corrections of a screen in a few words."""
    parts = []
    if vals['skew_power'] > 0:
        parts.append(f"slant power {vals['skew_power']:g}, all brought to {vals['skew_angle']:g} degrees")
    if vals['crease_depth'] != 0:
        parts.append(f"crease {'dimmed' if vals['crease_depth'] > 0 else 'lit'} by "
                     f"{100 * abs(vals['crease_depth']):g}% at {vals['crease_at']:g}, width {vals['crease_width']:g}")
    return '; '.join(parts) or 'none'


def screen_patch(screen, patch):
    """The patch of a screen, for its page: the settings of the patch,
    and for a layout with a reference light the place of the first
    one as rect (left, bottom, width and height as parts of the page).
    corner = off still turns the patch off."""
    out = dict(patch)
    lights = screen.get('layout', {}).get('lights', [])
    if lights and out['corner'] != 'off':
        out['rect'] = list(lights[0]['rect'])
    return out


# --------------------------------------------------- the experiment to show
def points_verts(num, extent):
    """The places of the dots of a cloud, drawn as holocore.stimuli.Points
    draws them (the same numbers from the same seed)."""
    if extent is None:
        extent = 1
    if isinstance(extent, (int, float, np.integer, np.floating)):
        r = np.random.uniform(0, 1, num) ** (1 / 3) * extent
        phi = np.random.uniform(-np.pi, np.pi, num)
        theta = np.arccos(np.random.uniform(-1, 1, num))
        x = r * np.sin(theta) * np.cos(phi)
        y = r * np.sin(theta) * np.sin(phi)
        z = r * np.cos(theta) + 0 * phi
        return np.array([x, -z, y], dtype='f4')
    extent = [list(part) if isinstance(part, (list, tuple)) else part for part in extent]
    if len(extent) == 2 and all(isinstance(val, (int, float)) for val in extent):
        return np.random.uniform(extent[0], extent[1], [3, num]).astype('f4')
    if len(extent) == 3 and all(isinstance(part, list) and len(part) == 2 for part in extent):
        lows, highs = [part[0] for part in extent], [part[1] for part in extent]
        return np.random.uniform(lows, highs, [num, 3]).T.astype('f4')
    raise ValueError("the extent of points is a radius, or [(x1, x2), (y1, y2), (z1, z2)]")


def cylinder_mesh(dist=1., bottom=None, top=None, divisions=64):
    """The corners of a cylinder, as holocore.stimuli.Quad_image makes
    them: flat faces around the fly, from the bottom to the top
    elevation.

    Returns
    -------
    verts : np.ndarray, shape (N, 3)
    coords : np.ndarray, shape (N, 2)
        Where each corner is in the picture, from 0 to 1.
    inds : np.ndarray
        Three corners for each triangle.
    """
    bottom = build.BOTTOM if bottom is None else np.radians(bottom)
    top = build.TOP if top is None else np.radians(top)
    xangs = np.linspace(0, 2 * np.pi, divisions + 1)
    yangs = np.linspace(bottom, top, 2)
    xgrid, ygrid = np.meshgrid(xangs, yangs, indexing='ij')
    verts = np.array([dist * np.sin(xgrid) * np.cos(ygrid),
                      dist * np.sin(ygrid),
                      -dist * np.cos(xgrid) * np.cos(ygrid)]).reshape(3, -1).T
    ugrid, vgrid = np.meshgrid(np.linspace(0, 1, divisions + 1), np.linspace(0, 1, 2), indexing='ij')
    coords = np.array([ugrid, vgrid]).reshape(2, -1).T
    inds = []
    for xi in range(divisions):
        v00 = xi * 2
        v01, v10, v11 = v00 + 1, v00 + 2, v00 + 3
        inds.extend([v00, v01, v11, v11, v10, v00])
    return verts.astype('f4'), coords.astype('f4'), np.array(inds, dtype='u2')


def spot_verts(size=8., dist=1., sides=64):
    """The corners of a disk straight ahead that the fly sees as a
    circle of `size` degrees: its middle, then its rim (a fan)."""
    rad = dist * np.tan(np.radians(size) / 2)
    turn = np.linspace(0, 2 * np.pi, int(sides) + 1)
    rim = np.array([rad * np.cos(turn), rad * np.sin(turn), np.full(len(turn), -dist)]).T
    return np.vstack([[0., 0., -dist], rim]).astype('f4')


def patch_verts(dist=1.):
    """The corners of the flat square of a grating patch, straight
    ahead and 90 degrees wide (a strip of two triangles), and where
    each is in the picture."""
    verts = np.array([[-dist, -dist, -dist], [dist, -dist, -dist], [-dist, dist, -dist], [dist, dist, -dist]], dtype='f4')
    coords = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype='f4')
    return verts, coords


def sphere_verts(dist=1., rows=12, cols=24):
    """The corners of a sphere about the fly, as triangles (three
    corners each), for a stimulus that is painted by the direction
    from the fly, like the gratings of a sphere."""
    rise = np.linspace(-np.pi / 2, np.pi / 2, int(rows) + 1)
    turn = np.linspace(0, 2 * np.pi, int(cols) + 1)

    def corner(i, j):
        return [dist * np.cos(rise[i]) * np.sin(turn[j]), dist * np.sin(rise[i]), -dist * np.cos(rise[i]) * np.cos(turn[j])]
    out = []
    for i in range(int(rows)):
        for j in range(int(cols)):
            a, b, c, d = corner(i, j), corner(i, j + 1), corner(i + 1, j + 1), corner(i + 1, j)
            out += [a, b, c, a, c, d]
    return np.array(out, dtype='f4')


def sphere_grating(args):
    """The grating of a sphere for the page, from what its description
    says: cycles in a radian, and radians."""
    window = args.get('window')
    return {'sf': 1. / np.radians(float(args.get('wavelength', 20.))), 'tf': float(args.get('tf', 0.)),
            'contrast': float(args.get('contrast', 1.)),
            'orientation': float(np.radians(args.get('orientation', 0.))),
            'phase': float(np.radians(args.get('phase', 0.))),
            'window': float(np.radians(window)) if window else 0.}


# the kinds that have a place (an azimuth and an elevation), and the numbers
# that the page reports of each kind for a frame, after its angle and shown
PLACED = ('spot', 'patch', 'sphere')


def stimulus_columns(name, kind):
    """The names of the numbers that a page reports of a stimulus for
    a frame. A sphere: its elevation, the grating that it shows
    (its number in the set of its subspace, -1 for its own), and the
    cycles a degree, the orientation and the phase of that grating
    (radians)."""
    cols = [f"{name}_angle", f"{name}_shown"]
    if kind == 'points':
        return cols + [f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_pitch", f"{name}_roll"]
    if kind == 'sphere':
        return cols + [f"{name}_rise", f"{name}_image", f"{name}_sf", f"{name}_orientation", f"{name}_phase"]
    if kind in PLACED:
        return cols + [f"{name}_rise"]
    return cols + [f"{name}_contrast"]


def numbers(values):
    """An array as a list that json takes, without the digits that nobody sees."""
    return np.round(np.asarray(values, dtype=float), 6).tolist()


# a test that lasts one round of something gets this many frames more
# on a page, which starts it a few ms after it was told to
PAGE_MARGIN = build.PAGE_MARGIN


class Show():
    """An experiment for the page to draw, made from a description.

    Parameters
    ----------
    spec : dict
        The description, as holocore.build.script takes it.
    fn : str, default=None
        The file it came from. Files of your own that it lists in
        extras, and pictures, are looked for next to it.
    freq : float, default=120
        The frame rate that the description is written for: a thrust
        is how far the points move in one frame at this rate, and
        what is given by the frame (the steps of a wave, a jitter, a
        path, a sequence of the light) has one value for each frame
        at this rate.

    Attributes
    ----------
    stimuli : dict
        By name: kind, gain, order and what to draw.
    tests, rests : list of dict
        Each with seconds (how long it lasts), shown (the motion of
        each stimulus that shows), rules (the changes that a trigger
        sets off) and page (what the page is told).
    devices : dict
        As holocore.build.devices gives them.
    used_signals : list of str
        The signals to read on every sample of the camera.
    """

    def __init__(self, spec, fn=None, freq=120.):
        self.spec = json.loads(json.dumps(spec))
        self.fn = None if fn is None else os.path.abspath(fn)
        folder = os.path.dirname(self.fn) if self.fn else os.getcwd()
        spec = dict(self.spec)
        self.name = spec.pop('name')
        self.about = spec.pop('about', '')
        self.duration = spec.pop('duration', 10.)
        if not isinstance(self.duration, str):
            self.duration = float(self.duration)
        self.far = float(spec.pop('far', 5.))
        self.background = [float(val) for val in spec.pop('background', (0., 0., 0., 0.))]
        self.store = bool(spec.pop('record', True))
        # the options of the window of run_gui.py, and what else is only for the computer of the rig
        for key in ('display', 'end_background', 'folder', 'keep'):
            spec.pop(key, None)
        self.devices = build.as_devices(spec.pop('devices', None))
        for device, why in (('wingbeat', "the wingbeat analyzer steers a stimulus frame by frame, on the computer that draws it"),
                            ('keys', "a page has no keys")):
            if self.devices[device]:
                raise ValueError(f"{self.name}: a page cannot use the device {device!r} ({why}). "
                                 f"Run it in the window of run_magno.py")
        self.freq = float(freq)
        if spec.get('extras'):
            build.load_extras(spec['extras'], folder)
        spec.pop('extras', None)
        stimuli = spec.pop('stimuli')
        # the tests of every group: one for every combination of what varies, at every place, for every choice
        build.groups_of(spec)
        combos = build.expanded(spec)
        for key in ('vary', 'fixed', 'places', 'choose', 'tests'):
            spec.pop(key, None)
        rest = spec.pop('rest', None)
        triggers, rules = spec.pop('triggers', []), spec.pop('when', [])
        recorded = list(spec.pop('signals', []))
        if spec:
            raise ValueError(f"a description has no {', '.join(sorted(spec))}")
        # ---- the stimuli, in the order of the description
        self.stimuli, patterns = {}, {}
        for stim in stimuli:
            stim = dict(stim)
            name, kind = stim.pop('name'), stim.pop('kind')
            if name in self.stimuli:
                raise ValueError(f"there are two stimuli called {name}")
            if name in build.NOT_A_STIMULUS:
                raise ValueError(f"{name!r} is something that a test has: give the stimulus another name")
            if kind == 'cylinder':
                gain = float(stim.pop('gain', build.CLOSED))
                pat = dict(stim.pop('pattern'))
                pat_kind = pat.pop('kind')
                if pat_kind == 'window':
                    source = pat.pop('of')
                    if source not in patterns:
                        raise ValueError(f"the window is of {source!r}, which is not a cylinder made before it")
                    pattern = patterns[source].window(**pat)
                elif pat_kind not in build.kinds['pattern']:
                    raise ValueError(f"there is no pattern of the kind {pat_kind!r}. There is "
                                     f"{', '.join(build.kinds['pattern'])}")
                else:
                    if pat_kind == 'image' and not os.path.isabs(pat.get('fn', '')):
                        pat['fn'] = os.path.join(folder, pat['fn'])
                    pattern = build.kinds['pattern'][pat_kind](**pat)
                patterns[name] = pattern
                order = int(stim.pop('order', 0))
                color = stim.pop('color', None)
                mesh_args = {key: stim.pop(key) for key in ('dist', 'bottom', 'top', 'divisions') if key in stim}
                if stim:
                    raise ValueError(f"{name}: a cylinder has no {', '.join(sorted(stim))}")
                verts, coords, inds = cylinder_mesh(**mesh_args)
                image = pattern.rgba(color=color)
                # the picture as it was made, and one more for every blur that a test asks for
                self.stimuli[name] = {'kind': 'cylinder', 'gain': gain, 'order': order, 'image': image,
                                      'images': [image], 'blurs': {0.: 0},
                                      'verts': verts, 'coords': coords, 'inds': inds,
                                      'args': dict(mesh_args, color=color), 'kept': pattern.kept}
            elif kind == 'points':
                gain = float(stim.pop('gain', build.CLOSED))
                num, extent = int(stim.pop('num', 1000)), stim.pop('extent', 5.)
                size = float(stim.pop('size', 2))
                color = stim.pop('color', 1.)
                if stim:
                    raise ValueError(f"{name}: points have no {', '.join(sorted(stim))}")
                self.stimuli[name] = {'kind': 'points', 'gain': gain, 'order': 0, 'size': size,
                                      'color': [float(val) for val in build.as_color(color)],
                                      'verts': points_verts(num, extent).T.copy(),
                                      'args': {'num': num, 'extent': extent, 'size': size, 'color': color}}
            elif kind == 'spot':
                gain = float(stim.pop('gain', build.OPEN))
                args = {key: stim.pop(key) for key in ('size', 'value', 'dist', 'sides') if key in stim}
                if stim:
                    raise ValueError(f"{name}: a spot has no {', '.join(sorted(stim))}")
                size, value = float(args.get('size', 8.)), float(args.get('value', 0))
                if not 0 < size < 180:
                    raise ValueError("the size of a spot is between 0 and 180 degrees")
                self.stimuli[name] = {'kind': 'spot', 'gain': gain, 'order': 0, 'color': [value / 255.] * 3,
                                      'verts': spot_verts(size, float(args.get('dist', 1.)), int(args.get('sides', 64))),
                                      'args': args, 'kept': np.array([size, value], dtype=float)}
            elif kind == 'patch':
                gain = float(stim.pop('gain', build.OPEN))
                args = {key: stim.pop(key) for key in ('wavelength', 'tf', 'contrast', 'orientation', 'window', 'dist',
                                                       'resolution') if key in stim}
                if stim:
                    raise ValueError(f"{name}: a patch has no {', '.join(sorted(stim))}")
                wavelength = float(args.get('wavelength', 25.))
                if not wavelength > 0:
                    raise ValueError("the wavelength of a patch is more than 0")
                verts, coords = patch_verts(float(args.get('dist', 1.)))
                # as holocore.stimuli.Grating has them: cycles in a radian, and radians
                self.stimuli[name] = {'kind': 'patch', 'gain': gain, 'order': 0, 'verts': verts, 'coords': coords,
                                      'grating': grating_of(args), 'args': args,
                                      'kept': np.array([wavelength, args.get('tf', 1.), args.get('contrast', 1.),
                                                        args.get('orientation', 0.)], dtype=float)}
            elif kind == 'sphere':
                gain = float(stim.pop('gain', build.OPEN))
                args = {key: stim.pop(key) for key in ('wavelength', 'orientation', 'phase', 'contrast', 'tf',
                                                       'window', 'dist') if key in stim}
                if stim:
                    raise ValueError(f"{name}: a sphere has no {', '.join(sorted(stim))}")
                wavelength, contrast = float(args.get('wavelength', 20.)), float(args.get('contrast', 1.))
                if not wavelength > 0:
                    raise ValueError("the wavelength of a sphere is more than 0")
                if not 0 <= contrast <= 1:
                    raise ValueError("the contrast of a sphere is from 0 to 1")
                self.stimuli[name] = {'kind': 'sphere', 'gain': gain, 'order': 0,
                                      'verts': sphere_verts(float(args.get('dist', 1.))),
                                      'grating': sphere_grating(args), 'args': args,
                                      'kept': np.array([wavelength, args.get('orientation', 0.), args.get('phase', 0.),
                                                        contrast, args.get('tf', 0.)], dtype=float)}
            else:
                raise ValueError(f"{name}: a page can draw a cylinder, points, a spot, a patch and a sphere, and not a {kind!r}. "
                                 f"Kinds of stimulus of your own are made of pyglet, which a browser does not have")
        # ---- the triggers
        self.triggers = {}
        for trig in triggers:
            trig = dict(trig)
            name, kind = trig.pop('name'), trig.pop('kind')
            if kind not in build.kinds['trigger']:
                raise ValueError(f"there is no trigger of the kind {kind!r}. There is "
                                 f"{', '.join(build.kinds['trigger'])}")
            self.triggers[name] = build.kinds['trigger'][kind](**trig, name=name)
        self.rule_of = build.rules_by_trigger(rules, list(self.triggers))
        # ---- the tests, each with the changes that hold for it
        self.tests = [self.describe(values, True, number, rule_map)
                      for number, (values, rule_map) in enumerate(combos)]
        self.rests = []
        if rest is not None:
            unknown = set(rest) - {'duration', 'fixed'}
            if unknown:
                raise ValueError(f"a rest has a duration and fixed, and no {', '.join(sorted(unknown))}")
            values = dict(rest.get('fixed', {}))
            values['duration'] = rest.get('duration', 3.)
            self.rests.append(self.describe(values, False))
        # ---- the signals to read on every sample
        used = recorded + [sig for trig in self.triggers.values() for sig in trig.signals]
        for sig in used:
            if sig not in build.signals:
                raise ValueError(f"there is no signal called {sig}. There is {', '.join(build.signals)}")
        self.needs_wings = any('wings' in build.signals[sig].needs for sig in used) or bool(self.devices['wings'])
        if self.needs_wings:
            used += ['wing_left', 'wing_right']
        self.used_signals = list(dict.fromkeys(used))

    def picture(self, name, columns):
        """Which picture of a cylinder has this blur (in columns of its
        pattern): its number in the list that the page gets. A new blur
        makes a new picture."""
        stim = self.stimuli[name]
        key = round(float(columns), 4)
        if key not in stim['blurs']:
            stim['blurs'][key] = len(stim['images'])
            stim['images'].append(build.blurred(stim['image'], key))
        return stim['blurs'][key]

    def describe(self, values, is_test, number=0, rule_of=None):
        """A test, from the values of its keys (stimulus.gain and so
        on) and the entries of "when" that hold for it, as
        holocore.build.expanded gives them."""
        names, freq = list(self.stimuli), self.freq
        rule_of = self.rule_of if rule_of is None else rule_of
        what = build.sorted_out(values, names, rule_of, list(self.triggers))
        own = what['test']
        duration = own.get('duration', self.duration)
        if duration == 'endless' or duration == float('inf'):
            raise ValueError("on a page a test has an end: give it a duration in seconds. "
                             "A test that is endless runs in the window of run_magno.py")
        background, light, odor = build.as_sequence(own.get('background')), build.as_sequence(own.get('light')), own.get('odor')
        if background is not None and not isinstance(background, build.Sequence):
            background = [float(val) for val in background]
            if len(background) != 4:
                raise ValueError("a background is 4 numbers: red, green, blue and 1")
        if light is not None and not self.devices['light']:
            raise ValueError("a test with a light needs the device 'light': \"devices\": {\"light\": true}")
        if odor is not None and odor is not False:
            if not self.devices['odor']:
                raise ValueError("a test with an odor needs the device 'odor': \"devices\": {\"odor\": true}")
            if odor is not True:
                odor = build.two(odor, 'odor')
        shown = {name: build.as_motion(dict(what['motions'][name]), self.stimuli[name]['gain'])
                 for name in names if name in what['motions']}
        if isinstance(light, str) and (light not in shown or (shown[light]['wave'] is None
                                                               and shown[light]['subspace'] is None)):
            raise ValueError(f"the light follows {light!r}, which has to be a stimulus of this test with a wave "
                             f"or a subspace")
        for name, mot in shown.items():
            kind = self.stimuli[name]['kind']
            if (build.travel(mot) is not None or mot['pitch'] or mot['roll']) and kind != 'points':
                raise ValueError(f"{name} cannot have a thrust, a slip, a lift, a pitch or a roll: "
                                 f"only points move past the fly")
            if ((mot['azimuth'] or mot['elevation'] or mot['jitter'] is not None or mot['path'] is not None)
                    and kind not in PLACED):
                raise ValueError(f"{name} cannot have an azimuth, an elevation, a jitter or a path: "
                                 f"only a spot has a place")
            if mot['subspace'] is not None and kind != 'sphere':
                raise ValueError(f"{name} cannot have a subspace: only a sphere of gratings has one")
            if mot['jitter'] is not None and mot['path'] is not None:
                raise ValueError(f"{name} has a jitter and a path: take one of them out")
            if (mot['blur'] or mot['contrast'] != 1) and kind != 'cylinder':
                raise ValueError(f"{name} cannot have a blur or a contrast: only a cylinder has a pattern")
            if isinstance(mot['contrast'], build.Wave) and mot['contrast'].params['kind'] != 'dip':
                raise ValueError(f"{name}: a contrast that changes is a wave of the kind 'dip'")
            if mot['wingbeat']:
                raise ValueError(f"{name} follows the wingbeat analyzer, which a page cannot")
            if not -90 <= mot['elevation'] <= 90:
                raise ValueError(f"{name}: elevations go from -90 to 90")
            if mot['angles'] is not None and mot['wave'] is not None:
                raise ValueError(f"{name} has angles and a wave: on a page it is one or the other")
        # how long it lasts: so many frames at the rate of the description
        once = isinstance(duration, str)
        if once:
            if duration not in ('jitter', 'path', 'light', 'subspace'):
                raise ValueError(f"a duration is a number of seconds, 'jitter', 'path', 'light' or 'subspace', "
                                 f"and not {duration!r}")
            if duration == 'light':
                if not isinstance(light, build.Sequence):
                    raise ValueError("a test with the duration \"light\" needs a light that is a sequence")
                frames = light.frames(freq)
            else:
                rounds = [(mot['path'].frames(freq) if duration == 'path' else mot[duration].frames)
                          for mot in shown.values() if mot[duration] is not None]
                if not rounds:
                    raise ValueError(f"a test with the duration {duration!r} needs a stimulus with a {duration}")
                frames = max(rounds)
            seconds = (frames + PAGE_MARGIN) / freq
        else:
            seconds = float(duration)
            if not np.isfinite(seconds) or seconds <= 0:
                raise ValueError("on a page a test has a length: a number of seconds, 'jitter', 'path', 'light' "
                                 "or 'subspace'")
            frames = max(int(round(seconds * freq)), 1)
        # ---- the changes that a trigger sets off
        rules = []
        if is_test:
            for trig_name, rule in rule_of.items():
                own_rule = {key: rule[key] for key in build.RULE_KEYS if key in rule}
                own_rule.update(what['rules'][trig_name])
                changes = {}
                for key, val in rule.get('set', {}).items():
                    stim, _, part = key.partition('.')
                    if stim not in self.stimuli or part not in build.CHANGE_KEYS:
                        raise ValueError(f"when {trig_name} sets {key}: that is a stimulus and "
                                         f"one of {', '.join(build.CHANGE_KEYS)}")
                    changes.setdefault(stim, {})[part] = val
                for stim, chg in what['changes'][trig_name].items():
                    changes.setdefault(stim, {}).update(chg)
                if not changes:
                    raise ValueError(f"when {trig_name} sets nothing")
                for stim in changes:
                    if stim not in shown:
                        raise ValueError(f"when {trig_name} changes {stim}, which is in no test: "
                                         f"give {stim} a gain in vary or fixed")
                rules.append(build.when(self.triggers[trig_name], **own_rule, **changes))
        # ---- what the page is told about each stimulus
        page = {}
        for name, mot in shown.items():
            stim = self.stimuli[name]
            item = {'gain': mot['gain'] + 1., 'offset': float(np.radians(mot['start'])),
                    'velocity': float(np.radians(mot['velocity'])), 'delay': mot['delay'],
                    'shown': not mot['hidden'], 'relative': bool(mot['relative']), 'anchor': mot['anchor'],
                    'step': None, 'tilt': None, 'angles': None, 'by': 'time', 'place': None}
            if mot['angles'] is not None:
                # an angle for each frame, which starts over when it runs out
                item['angles'], item['by'] = numbers(np.radians(mot['angles'])), 'frame'
            if mot['wave'] is not None:
                item['angles'] = numbers(np.radians(mot['wave'].values(freq, frames)))
                if mot['wave'].params['kind'] in ('steps', 'walk'):
                    item['by'] = 'frame'
            if mot['subspace'] is not None:
                # the set of gratings (cycles a radian, and radians), and which of them each step shows
                table = np.array(mot['subspace'].images, dtype=float)
                table[:, 0] *= 180. / np.pi
                table[:, 1:] = np.radians(table[:, 1:])
                item['images'] = {'table': numbers(table.ravel()), 'order': mot['subspace'].order.tolist(),
                                  'hold': int(mot['subspace'].hold)}
                item['by'] = 'frame'
            if stim['kind'] in PLACED:
                if mot['path'] is not None:
                    turns, rises = mot['path'].path(freq)
                    turns, rises = turns + mot['azimuth'], rises + mot['elevation']
                    if np.abs(rises).max() > 90:
                        raise ValueError(f"{name}: the path goes past an elevation of 90")
                    item['by'] = 'frame'
                else:
                    turns, rises = build.place_path(mot['azimuth'], mot['elevation'], mot['jitter'], freq)
                    if mot['jitter'] is not None:
                        item['by'] = 'frame'
                # azimuths count to the right, and a stimulus is turned to the left
                item['place'] = {'az': numbers(np.radians(turns)), 'el': numbers(np.radians(rises))}
            step = build.travel(mot)
            if step is not None:
                # a second, along the axes of the fly: to its right, up and to its back
                item['step'] = numbers(step * freq)
            if mot['pitch'] or mot['roll']:
                # the world turns the other way: down when the fly pitches up (radians a second)
                item['tilt'] = [float(-np.radians(mot['pitch'])), float(np.radians(mot['roll']))]
            if stim['kind'] == 'cylinder':
                item['picture'] = self.picture(name, mot['blur'] * stim['image'].shape[1] / 360.)
                level = mot['contrast']
                if isinstance(level, build.Wave):
                    item['contrasts'] = numbers(np.round(level.values(freq, frames), 2))
                    item['contrast'] = item['contrasts'][0]
                else:
                    item['contrasts'], item['contrast'] = None, float(level)
            page[name] = item
        # ---- what the test has of its own
        ground = None
        if isinstance(background, build.Sequence):
            ground = {'levels': numbers(background.values(freq, frames))}
        elif background is not None:
            ground = {'color': background[:3]}
        lit, dev = None, self.devices['light']
        if dev:
            if isinstance(light, build.Sequence):
                lit = {'levels': numbers(light.values(freq, frames))}
            elif isinstance(light, str) and shown[light]['subspace'] is not None:
                # on for one grating and off for the next, so that it turns with every new one
                sub = shown[light]['subspace']
                lit = {'levels': numbers(np.repeat(np.arange(len(sub.order)) % 2 == 0, sub.hold))}
            elif isinstance(light, str):
                # on for a step one way, off for a step the other
                lit = {'levels': numbers(shown[light]['wave'].steps(freq, frames) > 0)}
            elif light is not None:
                lit = {'level': float(light)}
            elif dev['mode'] == 'on' and is_test:
                lit = {'level': 1.}
            elif dev['mode'] == 'number' and is_test:
                count = min(number + 1, max((frames - 3) // 10 - 1, 0))
                flashes = build.number_flashes(count, frames).astype(float)
                lit = {'levels': numbers(flashes[:, 1] / 255.)}
            else:
                lit = {'level': 0.}
        return {'duration': duration, 'seconds': float(seconds), 'frames': int(frames), 'once': once,
                'shown': shown, 'rules': rules, 'page': page, 'ground': ground, 'light': lit,
                'odor': odor if odor else None, 'is_test': bool(is_test),
                'values': {key: values[key] for key in values}}

    def columns(self):
        """The names of the numbers that the page reports for a frame."""
        cols = list(FRAME_COLUMNS)
        for name, stim in self.stimuli.items():
            cols += stimulus_columns(name, stim['kind'])
        return cols

    def scene(self):
        """What the page needs to draw the stimuli, as plain data."""
        return scene_items(self.stimuli)


def eye_message(field, screen):
    """What a page needs for a preview of what the fly sees: the field
    of view of its eyes, where each view of the screen looks, and the
    size of the table of the measured field (the page asks for its
    numbers at /eyefield.bin: see eye_table)."""
    tab = eyes.measured(field)
    return {'field': field,
            'views': [{'rect': view['rect'], 'matrix': view['matrix'].T.ravel().tolist()}
                      for view in screen_views(screen)],
            'table': None if tab is None else {'rows': int(tab['signed'].shape[1]), 'cols': int(tab['signed'].shape[2]),
                                               'span': float(tab['span'])}}


def eye_table(field):
    """The measured field of view as a page takes it: two bytes for
    each direction of its grid, the distance to the outline of the left
    and of the right eye, in rows from straight down (see
    holocore.eyes.table). None for a field that is drawn from angles."""
    tab = eyes.measured(field)
    if tab is None:
        return None
    return np.ascontiguousarray(np.moveaxis(tab['signed'], 0, -1)).tobytes()


def grating_of(args):
    """The grating of a patch for the page, from what its description
    says: as holocore.stimuli.Grating has them, cycles in a radian, and
    radians."""
    window = args.get('window', 20.)
    return {'sf': 1. / np.radians(float(args.get('wavelength', 25.))), 'tf': float(args.get('tf', 1.)),
            'contrast': float(args.get('contrast', 1.)),
            'orientation': float(np.radians(args.get('orientation', 0.))),
            'window': float(np.radians(window)) if window else 0.}


def scene_items(stimuli):
    """Stimuli as a page takes them, as plain data: those of a Show,
    or those that a data file kept (stored_stimuli)."""
    out = []
    for name, stim in stimuli.items():
        item = {'name': name, 'kind': stim['kind'], 'order': stim['order'],
                'verts': np.round(np.asarray(stim['verts']).astype(float), 6).ravel().tolist()}
        if stim['kind'] == 'cylinder':
            images = [np.ascontiguousarray(img, dtype='uint8') for img in stim['images']]
            item.update(coords=stim['coords'].astype(float).ravel().tolist(),
                        inds=stim['inds'].tolist(), rows=int(images[0].shape[0]), cols=int(images[0].shape[1]),
                        images=[base64.b64encode(img.tobytes()).decode('ascii') for img in images])
        elif stim['kind'] == 'points':
            item.update(size=stim['size'], color=stim['color'])
        elif stim['kind'] == 'spot':
            item.update(color=stim['color'])
        elif stim['kind'] == 'sphere':
            item.update(grating=stim['grating'])
        else:
            item.update(coords=stim['coords'].astype(float).ravel().tolist(), grating=stim['grating'])
        out.append(item)
    return out


def plain(value):
    """What a motion holds, as json takes it: a wave, a jitter or a
    path as its arguments."""
    if hasattr(value, 'params'):
        return dict(value.params)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def test_text(test):
    """A test as plain data, for the data file."""
    rules = []
    for rule in test['rules']:
        rules.append({'name': rule.name, 'duration': rule.duration, 'delay': rule.delay,
                      'refractory': rule.refractory, 'changes': rule.changes,
                      'trigger': {key: float(val) for key, val in rule.trigger.params().items()}})
    shown = {name: {key: plain(val) for key, val in mot.items() if key != 'angles'}
             for name, mot in test['shown'].items()}
    return {'duration': test['seconds'], 'frames': test['frames'], 'shown': shown, 'rules': rules,
            'values': test['values']}


# ------------------------------------------------------------ websockets
def ws_frame(payload, opcode):
    """One message for a websocket, from the server (not masked)."""
    size = len(payload)
    if size < 126:
        head = bytes([0x80 | opcode, size])
    elif size < 65536:
        head = bytes([0x80 | opcode, 126]) + struct.pack('>H', size)
    else:
        head = bytes([0x80 | opcode, 127]) + struct.pack('>Q', size)
    return head + payload


def read_exact(sock, count):
    parts = []
    while count > 0:
        part = sock.recv(count)
        if not part:
            raise ConnectionError("the other side went away")
        parts.append(part)
        count -= len(part)
    return b''.join(parts)


def ws_read(sock, limit=1 << 22):
    """The next whole message from a websocket.

    Returns
    -------
    opcode : int
        1 for text, 2 for binary, 8 when the other side closes, 9 and
        10 for a ping and its answer.
    payload : bytes
    """
    message, kind = b'', None
    while True:
        first, second = read_exact(sock, 2)
        opcode, size = first & 0x0f, second & 0x7f
        if size == 126:
            size = struct.unpack('>H', read_exact(sock, 2))[0]
        elif size == 127:
            size = struct.unpack('>Q', read_exact(sock, 8))[0]
        if size + len(message) > limit:
            raise ConnectionError("a message that is too long")
        mask = read_exact(sock, 4) if second & 0x80 else None
        data = read_exact(sock, size)
        if mask is not None and size:
            keys = np.frombuffer((mask * (size // 4 + 1))[:size], dtype='u1')
            data = (np.frombuffer(data, dtype='u1') ^ keys).tobytes()
        if opcode >= 8:
            # a control message, which can come between the pieces of another
            return opcode, data
        if opcode != 0:
            kind = opcode
        message += data
        if first & 0x80:
            return kind, message


class Client():
    """A page that is connected.

    What goes to it is put in a queue and sent by a thread of its own,
    so that a phone on a slow network never holds up the tracking.
    Headings that it has no time for are dropped: only the newest one
    matters.
    """

    def __init__(self, sock, address, number, screen, viewer=False):
        self.sock, self.address, self.number, self.screen = sock, address, number, screen
        # a preview: it is sent what the pages are sent, and nothing waits for it or is stored of it
        self.viewer = viewer
        self.queue = queue.Queue()
        self.alive = True
        self.dropped = 0
        self.info = {}
        self.clock = []          # (time here, offset of its clock, round trip) of each estimate
        self.frames = {}         # by run: the arrays of frames that it reported
        self.ready = -1          # the last run that it has built
        self.done = None         # the run and the row of the last list that it drew to its end
        self.told = None         # the size of its canvas that it was last warned about
        self.connected = provenance.clock()
        self.thread = threading.Thread(target=self.write, daemon=True)
        self.thread.start()

    def write(self):
        while True:
            data = self.queue.get()
            if data is None or not self.alive:
                break
            try:
                self.sock.sendall(data)
            except OSError:
                self.alive = False
                break

    def send(self, obj):
        """Send plain data, as json."""
        if self.alive:
            self.queue.put(ws_frame(json.dumps(obj, separators=(',', ':')).encode('utf-8'), 1))

    def send_raw(self, frame, droppable=False):
        """Send a message that is made already (see ws_frame)."""
        if not self.alive:
            return
        if droppable and self.queue.qsize() > 8:
            self.dropped += 1
            return
        self.queue.put(frame)

    def close(self):
        self.alive = False
        self.queue.put(None)


class Handler(socketserver.BaseRequestHandler):
    """One connection: a file of the page, or the websocket of a page."""

    def handle(self):
        sock, hub = self.request, self.server.hub
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(10)
        try:
            head = b''
            while b'\r\n\r\n' not in head:
                part = sock.recv(4096)
                if not part or len(head) > 16384:
                    return
                head += part
                if head[:1] == b'\x16':
                    # the start of an encrypted connection: the browser asked for
                    # https, which this server does not speak. Closing at once lets
                    # a browser that only tried https first go on with http
                    hub.note(self.client_address[0], 'https',
                             "asked for https, and this page is http only: type the address with http:// at "
                             "the front. If the browser still changes it to https, press 'continue to site' on "
                             "its warning, or turn off 'Always use secure connections' in its settings")
                    return
            lines = head.split(b'\r\n\r\n')[0].decode('latin-1').split('\r\n')
            method, target = lines[0].split(' ')[:2]
            headers = {}
            for line in lines[1:]:
                key, _, val = line.partition(':')
                headers[key.strip().lower()] = val.strip()
            path, _, query = target.partition('?')
            args = dict(part.partition('=')[::2] for part in query.split('&') if part)
            if method != 'GET':
                return self.answer(405, b'only GET', 'text/plain')
            if hub.settings['server']['key'] and args.get('key') != hub.settings['server']['key']:
                return self.answer(403, b'this page needs its key: add ?key=... to the address', 'text/plain')
            if headers.get('upgrade', '').lower() == 'websocket':
                accept = base64.b64encode(hashlib.sha1(headers['sec-websocket-key'].encode('ascii') + GUID).digest())
                sock.sendall(b'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n'
                             b'Connection: Upgrade\r\nSec-WebSocket-Accept: ' + accept + b'\r\n\r\n')
                sock.settimeout(None)
                self.talk(hub, args.get('screen', ''), 'preview' in args)
                return
            if path == '/eyefield.bin':
                # the measured field of view of the fly, for a preview of what it sees
                body = eye_table(getattr(hub, 'field', None) or hub.settings.get('eyes', eyes.FIELD))
                if body is None:
                    return self.answer(404, b'the field of view is drawn from its angles', 'text/plain')
                return self.answer(200, body, 'application/octet-stream')
            # what a playback answers itself: the frames of its recording
            own = hub.respond(path, args) if hasattr(hub, 'respond') else None
            if own is not None:
                return self.answer(*own)
            # a file of the page: only names of files in the folder of the page
            name = 'index.html' if path in ('/', '') else os.path.basename(path)
            fn = os.path.join(CLIENT_DIR, name)
            if name.startswith('.') or not os.path.isfile(fn):
                return self.answer(404, b'there is no such file', 'text/plain')
            with open(fn, 'rb') as file:
                self.answer(200, file.read(), MIME.get(os.path.splitext(name)[1], 'application/octet-stream'))
            if name == 'index.html':
                hub.note(self.client_address[0], 'page', "was sent the page")
        except (OSError, ValueError, KeyError, ConnectionError):
            return

    def answer(self, code, body, mime, headers=None):
        words = {200: 'OK', 302: 'Found', 403: 'Forbidden', 404: 'Not Found', 405: 'Method Not Allowed'}[code]
        more = ''.join(f"{key}: {val}\r\n" for key, val in (headers or {}).items())
        self.request.sendall(f"HTTP/1.1 {code} {words}\r\nContent-Type: {mime}\r\n"
                             f"Content-Length: {len(body)}\r\nCache-Control: no-store\r\n{more}"
                             f"Connection: close\r\n\r\n".encode('ascii') + body)

    def talk(self, hub, screen, viewer=False):
        client = hub.add_client(self.request, self.client_address, screen, viewer)
        try:
            while client.alive:
                opcode, data = ws_read(self.request)
                if opcode == 8:
                    break
                if opcode == 9:
                    client.send_raw(ws_frame(data, 10))
                elif opcode == 2:
                    hub.got_binary(client, data)
                elif opcode == 1:
                    hub.got_text(client, json.loads(data.decode('utf-8')))
        except (OSError, ValueError, ConnectionError):
            pass
        finally:
            hub.remove_client(client)


class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


# -------------------------------------------------------------- the hub
class Hub():
    """The camera, the pages and the experiment that runs.

    Parameters
    ----------
    camera : holocore.camera.Camera
        Set up and capturing.
    settings : dict
        From read_settings.
    shows : list of Show
        The experiments that can be run.
    data_dir : str
        The data folder. Each experiment gets a folder of its name.
    randomize : bool, default=True
        Run the tests of an experiment in a random order.
    video : bool, default=True
        Store the video of the fly with each run.
    daq, multiplexer : default=None
        The DAQ and the odor multiplexer (holocore.daq.DAQ and
        holocore.multiplexer.Multiplexer, started), for the
        experiments that have them among their devices.
    """

    # the settings file, for the menu of a preview that writes the colours of a screen into it
    config_fn = None

    def __init__(self, camera, settings, shows, data_dir, randomize=True, video=True, daq=None, multiplexer=None):
        self.camera, self.settings, self.shows = camera, settings, shows
        self.data_dir, self.randomize, self.video = data_dir, randomize, video
        self.daq, self.multiplexer = daq, multiplexer
        # a computer without a camera (--camera none): the heading is 0 for every experiment
        self.absent = bool(getattr(camera, 'absent', False))
        self.tracked = True                  # whether the experiment that runs uses the camera
        self.first_heading = 0.              # the heading as the experiment started (radians)
        self.clients, self.gone = [], []
        self.viewers = []                    # the previews: pages that only watch
        # a try is watched in a preview: an experiment then waits for the previews too
        self.with_viewers = False
        self.notes = {}                      # when each device was last told of, by what it asked for
        self.count = 0
        self.lock = threading.RLock()        # the pages and what runs
        self.cam_lock = threading.Lock()     # the camera, between the tracking and a run that starts
        self.running = True
        self.seq = -1
        self.latest = None                   # the newest sample
        self.run_id = 0
        self.scene_msg = None                # what a page that connects late still needs
        self.test_msg = None
        self.current = None                  # the test that runs: see start_test
        self.samples = None                  # the samples of the run, while one is stored
        self.aborted = False
        self.busy = False
        self.show = None
        self.events, self.flashes = [], []   # the changes and the flashes of the run
        self.flash_id = 0
        self.rate = float(getattr(camera, 'framerate', 60.))
        # for the signals of holocore.build, which read hc.camera
        self.reader = types.SimpleNamespace(heading=np.nan, hc=types.SimpleNamespace(camera=camera))
        self.server = None
        self.track_delays = []
        self.thread = threading.Thread(target=self.track, daemon=True)

    # ---- the pages
    def serve(self):
        """Start the web server and the tracking."""
        host, port = self.settings['server']['host'], self.settings['server']['port']
        self.server = Server((host, port), Handler)
        self.server.hub = self
        # port 0 is any port that is free: the one that it became
        self.settings['server']['port'] = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.thread.start()

    def addresses(self):
        """Where the page is, for this computer and for other devices."""
        port, key = self.settings['server']['port'], self.settings['server']['key']
        tail = f"?key={key}" if key else ''
        out = [f"http://127.0.0.1:{port}/{tail}"]
        if self.settings['server']['host'] not in ('127.0.0.1', 'localhost'):
            found = []
            try:
                # the address that this computer has towards other devices.
                # Nothing is sent: a UDP socket only picks the way out
                probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                probe.connect(('10.255.255.255', 1))
                found.append(probe.getsockname()[0])
                probe.close()
            except OSError:
                pass
            try:
                # and its address on every other network that it is on: a phone
                # on a USB tether is a network of its own, next to the Wi-Fi
                found += [item[4][0] for item in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
            except OSError:
                pass
            for address in found:
                page = f"http://{address}:{port}/{tail}"
                if not address.startswith(('127.', '169.254.')) and page not in out:
                    out.append(page)
        return out

    def note(self, address, kind, text):
        """Say what a device asked for, at most once in ten seconds for
        each kind: a page that does not come up on a phone is then
        seen here, with the reason where there is one."""
        now = time.time()
        with self.lock:
            if now - self.notes.get((address, kind), 0.) < 10.:
                return
            self.notes[(address, kind)] = now
        print(f"web         - {address} {text}")

    def add_client(self, sock, address, screen, viewer=False):
        screens = self.settings['screens']
        if screen not in screens:
            screen = next(iter(screens))
        with self.lock:
            self.count += 1
            client = Client(sock, address, self.count, screen, viewer)
            (self.viewers if viewer else self.clients).append(client)
            client.send({'type': 'hello', 'id': client.number, 'screen': screen, 'time': provenance.clock(),
                         'preview': viewer, 'shape': screen_shape(screens[screen]),
                         # a preview on this computer has a menu for the colours of its screen
                         'controls': bool(viewer and on_this_computer(address)),
                         'display': self.settings['display'],
                         'patch': screen_patch(screens[screen], self.settings['patch']),
                         'shade': screen_shade(screens[screen]),
                         'colors': screens[screen].get('colors', COLOR_DEFAULTS),
                         # for a preview of what the fly sees: where each view looks, and the field of its eyes
                         'eye': eye_message(self.settings.get('eyes', eyes.FIELD), screens[screen]),
                         'views': [view['name'] for view in screen_views(screens[screen])],
                         'rate': self.rate, 'codes': {'sample': SAMPLE, 'frames': FRAMES}})
            if self.scene_msg is not None:
                client.send(self.scene_for(client))
                if self.test_msg is not None:
                    client.send(self.test_msg)
        text = (f"web         - {'preview' if viewer else 'page'} {client.number} connected from {address[0]}, "
                f"screen {screen}")
        if 'layout' in screens[screen]:
            text += f" ({', '.join(view['name'] for view in screens[screen]['layout']['views'])})"
        print(text)
        return client

    def check_size(self, client):
        """A layout is made for a window of some shape. Say so, once
        for each size, if the page has another: its views are then
        stretched, and the fly sees the picture in the wrong place."""
        layout = self.settings['screens'][client.screen].get('layout')
        try:
            size = (int(client.info['width']), int(client.info['height']))
        except (KeyError, TypeError, ValueError):
            return
        if layout is None or min(size) <= 0 or size == client.told:
            return
        client.told = size
        want = layout['width'] / layout['height']
        if abs(size[0] / size[1] / want - 1.) > .02:
            print(f"web         - page {client.number} is {size[0]} by {size[1]} pixels, and the layout of "
                  f"{client.screen} is for {layout['width']:g} by {layout['height']:g}: the picture is stretched "
                  f"by {100 * abs(size[0] / size[1] / want - 1.):.0f}% until the page has that shape "
                  f"(full screen, the phone unfolded and upright)")

    def remove_client(self, client):
        client.close()
        with self.lock:
            if client in self.viewers:
                self.viewers.remove(client)
            if client in self.clients:
                self.clients.remove(client)
                self.gone.append(client)
                del self.gone[:-50]
        print(f"web         - {'preview' if client.viewer else 'page'} {client.number} left")

    def broadcast(self, obj):
        with self.lock:
            for client in self.clients + self.viewers:
                client.send(obj)

    def got_text(self, client, msg):
        kind = msg.get('type')
        # a preview is only told the time: nothing that it says counts,
        # but, in a try, that it has built the scene (the try waits for that)
        if client.viewer and kind == 'ready' and self.with_viewers:
            client.ready = int(msg.get('run', -1))
        # and what the menu of a preview on this computer asks for
        if client.viewer and kind in ('colors', 'keep_colors'):
            self.menu(client, msg)
        if client.viewer and kind != 'ping':
            return
        if kind == 'ping':
            # answered right here, in the thread that read it
            client.send({'type': 'pong', 't0': msg.get('t0'), 'time': provenance.clock()})
        elif kind == 'clock':
            client.clock.append((provenance.clock(), float(msg['offset']), float(msg['rtt'])))
            del client.clock[:-20000]
        elif kind == 'info':
            client.info.update({key: val for key, val in msg.items() if key != 'type'})
            self.check_size(client)
        elif kind == 'ready':
            client.ready = int(msg.get('run', -1))
        elif kind == 'done':
            client.done = (int(msg.get('run', -1)), int(msg.get('row', -1)))
        elif kind == 'error':
            print(f"web         - page {client.number} has a problem: {str(msg.get('text'))[:300]}")

    def menu(self, client, msg):
        """What the menu of a preview asks for: other colours for its
        screen ('colors', with channels, patch_channels or both), or
        those that it has now written into the settings file
        ('keep_colors'). Only a preview on this computer is heard. It
        is told in a note how it went, and what the screen has now."""
        if not on_this_computer(client.address):
            return
        screen = self.settings['screens'][client.screen]
        try:
            if msg.get('type') == 'colors':
                changes = {key: msg[key] for key in COLOR_DEFAULTS if key in msg}
                done = self.set_colors(changes, screens=[client.screen]) if changes else True
                note = '' if done else 'an experiment is running: the colours are set between experiments'
            elif self.config_fn is None:
                note = 'there is no settings file to write them into'
            else:
                colors = screen.get('colors', COLOR_DEFAULTS)
                keep_colors(self.config_fn, client.screen, colors)
                note = f"saved in {os.path.basename(self.config_fn)}"
                print(f"web         - colours of screen {client.screen} written into {self.config_fn}: the stimulus "
                      f"in {colors['channels']}, the patch in {colors['patch_channels']}")
        except (ValueError, OSError) as err:
            note = str(err)
        # what the screen has now, so that the ticks of the menu are right whatever happened
        client.send({'type': 'colors', 'colors': screen.get('colors', COLOR_DEFAULTS)})
        client.send({'type': 'note', 'text': note})

    def got_binary(self, client, data):
        if client.viewer:
            return
        vals = np.frombuffer(data, dtype='<f8')
        if len(vals) >= 3 and vals[0] == FRAMES:
            run, cols = int(vals[1]), int(vals[2])
            if cols > 0 and (len(vals) - 3) % cols == 0:
                client.frames.setdefault(run, []).append(vals[3:].reshape(-1, cols).copy())

    def scene_for(self, client):
        msg = dict(self.scene_msg)
        screen = self.settings['screens'][client.screen]
        # each view with its part of the page, and its matrix column by column, as WebGL takes one
        msg['views'] = [{'name': view['name'], 'rect': view['rect'], 'matrix': view['matrix'].T.ravel().tolist()}
                        for view in screen_views(screen, far=msg['far'])]
        return msg

    # ---- the tracking
    def track(self):
        """Measure the heading of every new camera frame, send it to the
        pages, and let the triggers of the running test act."""
        camera = self.camera
        while self.running:
            size = len(camera.buffer)
            if camera.buffer_stop % size == camera.buffer_start:
                time.sleep(.001)
                continue
            with self.cam_lock:
                smooth = float(camera.update_heading())
                arrived = float(camera.buffer_times[(camera.buffer_start - 1) % size])
                raw = float(camera.headings_unwrapped[-1]) if len(camera.headings_unwrapped) else np.nan
                if self.absent or not self.tracked:
                    # no camera: the frames only keep the time
                    smooth, raw = 0., 0.
                # these grow with every frame, and nothing here reads far back
                if len(camera.headings) > 4000:
                    camera.headings = camera.headings[-500:]
                    camera.headings_unwrapped = camera.headings_unwrapped[-500:]
                    if camera.headings_smooth is not None:
                        camera.headings_smooth = camera.headings_smooth[-500:]
            velocity = 0. if (self.absent or not self.tracked) else float(camera.angular_velocity)
            self.seq += 1
            used = smooth if self.settings['display']['heading'] == 'smooth' else raw
            sample = (self.seq, arrived, smooth, raw, velocity)
            frame = ws_frame(struct.pack('<6d', SAMPLE, self.seq, arrived, smooth, raw, velocity), 2)
            with self.lock:
                self.latest = sample
                for client in self.clients + self.viewers:
                    client.send_raw(frame, droppable=True)
                sent = provenance.clock()
                self.reader.heading = used
                if self.current is not None:
                    self.step(used)
                if self.samples is not None:
                    self.samples['rows'].append((self.seq, arrived, sent, raw, smooth, velocity,
                                                 float(camera.wing_left), float(camera.wing_right),
                                                 -1 if self.current is None else self.current['row']))
                    for name in self.samples['signals']:
                        self.samples['signals'][name].append(self.read(name))
            self.track_delays.append(sent - arrived)
            del self.track_delays[:-2000]

    def read(self, name):
        try:
            return float(build.signals[name].func(self.reader))
        except (TypeError, ValueError):
            return np.nan

    def step(self, heading):
        """One sample of a test: ask the triggers, and make the changes
        that they set off. Called with the lock held."""
        current = self.current
        values = {}

        def read(name):
            if name not in values:
                values[name] = self.read(name)
            return values[name]

        for state in current['states']:
            rule = state['rule']
            hit = rule.trigger.check(read)
            freq = self.rate
            turned = None
            if state['phase'] == 'ready':
                if not hit:
                    state['armed'] = True
                elif state['armed']:
                    state['armed'] = False
                    state['left'] = int(round(rule.delay * freq))
                    state['phase'] = 'waiting'
            if state['phase'] == 'waiting':
                if state['left'] <= 0:
                    turned = True
                    state['phase'] = 'on'
                    state['left'] = 0 if rule.duration is None else max(int(round(rule.duration * freq)), 1)
                else:
                    state['left'] -= 1
            elif state['phase'] == 'on':
                state['left'] -= 1
                if (rule.duration is None and not hit) or (rule.duration is not None and state['left'] <= 0):
                    turned = False
                    state['left'] = int(round(rule.refractory * freq))
                    state['phase'] = 'resting' if state['left'] > 0 else 'ready'
            elif state['phase'] == 'resting':
                state['left'] -= 1
                if state['left'] <= 0:
                    state['phase'] = 'ready'
            if turned is not None:
                self.apply(state, turned, heading)

    def apply(self, state, on, heading):
        """Make the changes of a when(...), or take them back, and tell
        the pages. A stimulus keeps its place when its gain changes."""
        current, rule = self.current, state['rule']
        items = {}
        for name, chg in rule.changes.items():
            item, mot = current['items'][name], current['test']['shown'][name]
            if chg['gain'] is not None:
                new = (chg['gain'] if on else mot['gain']) + 1.
                if np.isfinite(heading):
                    item['offset'] += (item['gain'] - new) * (heading - item['start'])
                item['gain'] = new
            if chg['shown'] is not None:
                item['shown'] = bool(chg['shown'] if on else not mot['hidden'])
            items[name] = {'gain': item['gain'], 'offset': item['offset'], 'shown': item['shown']}
        state['on'] = on
        now = provenance.clock()
        self.broadcast({'type': 'change', 'sample': self.seq, 'time': now, 'items': items,
                        'flash': self.settings['patch']['frames']})
        self.events.append({'time': now, 'sample': self.seq, 'row': current['row'], 'rule': rule.name,
                            'on': bool(on), 'items': items})

    def preview_address(self, view=None):
        """The address of the preview, for a browser on this computer.
        view: 'map' or 'fisheye' for one that starts with what the fly
        sees (v in the preview changes it)."""
        port, key = self.settings['server']['port'], self.settings['server']['key']
        return (f"http://127.0.0.1:{port}/?preview" + (f"&view={view}" if view else '')
                + (f"&key={key}" if key else ''))

    def phone_pages(self):
        """The pages that a browser on an Android phone has open."""
        with self.lock:
            return [client for client in self.clients if 'Android' in str(client.info.get('agent', ''))]

    def full_screen(self, adb, wait=10.):
        """Put the page of the phone on the USB cable in full screen,
        from here. A browser only lets a page fill the screen when
        someone touches the page, so this touches it: adb, the Android
        tool for a phone on a cable, brings the page to the front if it
        is not there, and taps the middle of the screen once. The page
        takes a tap as the wish for full screen (see stim.js).

        The tap is only sent when the phone says that the page is in
        front and not in full screen, so it cannot land on something
        else. What was done and what came of it is printed.

        Parameters
        ----------
        adb : str or None
            The program adb (see find_adb).
        wait : float
            Seconds to wait for the page to come up, and to change.

        Returns
        -------
        full : bool
            Whether a page of the phone is in full screen now.
        """
        def call(*args):
            try:
                got = subprocess.run([adb] + list(args), capture_output=True, text=True, timeout=15)
            except (OSError, subprocess.TimeoutExpired) as err:
                return 1, str(err)
            return got.returncode, (got.stdout + got.stderr).strip()

        def until(test, seconds):
            end = time.time() + seconds
            while time.time() < end:
                if test():
                    return True
                time.sleep(.1)
            return bool(test())

        def in_front():
            return [page for page in self.phone_pages() if page.info.get('visible')]

        def filled():
            return [page for page in in_front() if page.info.get('full_screen')]

        if not adb:
            print("web         - full screen from here needs adb, the Android tool for a phone on a USB cable: "
                  "winget install Google.PlatformTools (or give it with --adb)")
            return False
        code, out = call('devices')
        phones = [line.split()[0] for line in out.splitlines()[1:] if line.split()[1:2] == ['device']]
        if code or len(phones) != 1:
            print(f"web         - full screen from here needs one phone on the USB cable that has allowed this "
                  f"computer, and adb sees {len(phones)}"
                  + (f": {out.splitlines()[-1]}" if code and out else f": {', '.join(phones)}" if phones else ''))
            return False
        if filled():
            print(f"web         - page {filled()[0].number} is in full screen already")
            return True
        if not in_front():
            # the page is not open on the phone, or behind something: open it. The
            # name at the end makes the browser use one tab for this, time after time
            port, key = self.settings['server']['port'], self.settings['server']['key']
            code, out = call('reverse', '--list')
            address = self.addresses()[-1]
            if f"tcp:{port}" in out:
                address = f"http://localhost:{port}/" + (f"?key={key}" if key else '')
            code, out = call('shell', 'am', 'start', '-a', 'android.intent.action.VIEW', '-d', address,
                             '--es', 'com.android.browser.application_id', 'holocube')
            if code:
                print(f"web         - the phone did not open {address}: {out}")
                return False
            print(f"web         - asked the phone to open {address}")
            if not until(in_front, wait):
                print("web         - the page did not come to the front on the phone: is its screen on and unlocked? "
                      "Nothing was tapped")
                return False
        if not filled():
            code, out = call('shell', 'wm', 'size')
            sizes = re.findall(r'(\d+)x(\d+)', out)
            if code or not sizes:
                print(f"web         - the phone did not say how large its screen is: {out}")
                return False
            across, down = int(sizes[-1][0]) // 2, int(sizes[-1][1]) // 2
            code, out = call('shell', 'input', 'tap', str(across), str(down))
            if code:
                print(f"web         - the phone took no tap: {out}")
                return False
        if until(filled, min(wait, 4.)):
            page = filled()[0]
            print(f"web         - page {page.number} is in full screen, {page.info.get('width')} by "
                  f"{page.info.get('height')} pixels")
            self.check_size(page)
            return True
        print("web         - tapped the middle of the phone screen, and the page did not go to full screen. "
              "Tap the page on the phone")
        return False

    def set_shade(self, changes):
        """Change the brightness corrections of the screens that pages
        are on now (of the first screen with no page), and show the
        result on those pages at once. Not while an experiment runs:
        a run has one setting, which its data file keeps.

        Parameters
        ----------
        changes : dict
            Any of the keys of SHADE_DEFAULTS, with the new values. An
            empty one changes nothing and only says what is set.

        Returns
        -------
        done : bool
            False if an experiment is running, so nothing was changed.
        """
        with self.lock:
            if self.scene_msg is not None:
                print("web         - an experiment is running: the brightness of a screen is set between experiments")
                return False
            screens = self.settings['screens']
            names = [name for name in screens if any(client.screen == name for client in self.clients)]
            if not names:
                names = [next(iter(screens))]
            # all of it is checked before any of it is changed
            new = {name: check_shade({**screens[name].get('shade', SHADE_DEFAULTS), **changes}) for name in names}
            for name in names:
                screens[name]['shade'] = new[name]
            for client in self.clients:
                if client.screen in new:
                    client.send({'type': 'shade', 'shade': screen_shade(screens[client.screen])})
        for name in names:
            print(f"web         - brightness of screen {name}: {shade_words(new[name])}")
            if changes:
                print(f"              to keep it, these lines go under [screen {name}] of the settings file:")
                for key in SHADE_DEFAULTS:
                    print(f"              {key} = {new[name][key]:g}")
        return True

    def set_colors(self, changes, screens=None):
        """Change which of red, green and blue the screens use that
        pages are on now (the first screen with no page), and show it
        on those pages and their previews at once. Not while an
        experiment runs: a run has one setting, which its data file
        keeps.

        Parameters
        ----------
        changes : dict
            channels (the stimulus) and patch_channels (the patch of
            the photodiode), either or both, as 'rgb', 'gb'... An
            empty one changes nothing and only says what is set.
        screens : list of str, default=None
            The names of the screens to change, in place of those that
            pages are on.

        Returns
        -------
        done : bool
            False if an experiment is running, so nothing was changed.
        """
        with self.lock:
            if self.scene_msg is not None:
                print("web         - an experiment is running: the colours of a screen are set between experiments")
                return False
            names, screens = screens, self.settings['screens']
            if names is None:
                names = [name for name in screens if any(client.screen == name for client in self.clients)]
            if not names:
                names = [next(iter(screens))]
            new = {name: check_colors({**screens[name].get('colors', COLOR_DEFAULTS), **changes}) for name in names}
            for name in names:
                screens[name]['colors'] = new[name]
            for client in self.clients + self.viewers:
                if client.screen in new:
                    client.send({'type': 'colors', 'colors': new[client.screen]})
        for name in names:
            print(f"web         - colours of screen {name}: the stimulus in {new[name]['channels']}, "
                  f"the patch in {new[name]['patch_channels']}")
            if changes:
                print(f"              to keep it, these lines go under [screen {name}] of the settings file:")
                for key in COLOR_DEFAULTS:
                    print(f"              {key} = {new[name][key]}")
        return True

    def flash(self):
        """Light the patch of every page for a few frames, now."""
        self.flash_id += 1
        now = provenance.clock()
        self.broadcast({'type': 'flash', 'id': self.flash_id, 'time': now,
                        'frames': self.settings['patch']['frames']})
        if self.samples is not None:
            self.flashes.append((self.flash_id, now, self.seq))

    # ---- a run
    def wait_pages(self, count, timeout, viewers=False):
        """Wait until this many pages are connected (with viewers, the
        previews count too). Returns whether they are."""
        def enough():
            with self.lock:
                return len(self.clients) + (len(self.viewers) if viewers else 0) >= count
        until = time.time() + timeout
        while time.time() < until and self.running:
            if enough():
                return True
            time.sleep(.1)
        return enough()

    def heading_now(self):
        """The newest heading that the pages were given (radians): 0
        without a camera. Call it with the lock held."""
        heading = np.nan
        if self.latest is not None and self.tracked and not self.absent:
            heading = self.latest[2] if self.settings['display']['heading'] == 'smooth' else self.latest[3]
        return float(heading) if np.isfinite(heading) else 0.

    def start_test(self, test, row, label):
        """Set the stimuli of a test and tell the pages."""
        with self.lock:
            heading = self.heading_now()
            now = provenance.clock()
            # the angle is gain * (heading - start) + start + offset + velocity * time,
            # as the virtual objects of holocore.camera have it, and the rest of what
            # the test says about each stimulus (see Show.describe)
            # (lined up with this heading, with that of the start of the experiment, or with the camera)
            first = self.first_heading
            items = {name: dict(item, start={'test': heading, 'experiment': first, 'arena': 0.}[item['anchor']])
                     for name, item in test['page'].items()}
            for rule in test['rules']:
                rule.trigger.reset(self.rate)
            states = [{'rule': rule, 'phase': 'ready', 'left': 0, 'armed': True, 'on': False}
                      for rule in test['rules']]
            self.current = {'test': test, 'row': row, 'items': items, 'states': states,
                            'start': now, 'heading': heading}
            self.test_msg = {'type': 'test', 'run': self.run_id, 'row': row, 'label': label, 'time': now,
                             'sample': self.seq, 'duration': test['seconds'], 'items': items,
                             'freq': self.show.freq, 'once': test['once'], 'frames': test['frames'],
                             'ground': test['ground'],
                             'light': test['light'], 'flash': self.settings['patch']['frames']}
            self.broadcast(self.test_msg)
        return now, heading

    def stop_test(self):
        with self.lock:
            current, self.current = self.current, None
            self.test_msg = None
            if current is not None:
                for state in current['states']:
                    state['on'] = False
        return provenance.clock()

    def valve(self, show, odor):
        """Open the valve of the odor (1) or that of the air (0), if it
        is not open already."""
        dev, mux = show.devices['odor'], self.multiplexer
        if not dev or mux is None:
            return
        channel = dev['odor'] if odor else dev['air']
        states = [num == channel for num in range(8)]
        if list(mux.channels) != states:
            mux.set_channels(states)
            if self.samples is not None:
                self.valves.append((provenance.clock(), int(bool(odor))))

    def daq_write(self, show, value):
        dev = show.devices['daq']
        if dev and self.daq is not None:
            self.daq.write_to_channel(dev['channel'], int(value), 'digital')

    def run(self, show):
        """Run an experiment: every test once, with the rest between
        them, and store what happened.

        Returns
        -------
        fn : str or None
            The data file, if one was stored.
        """
        if self.busy:
            print("web         - an experiment is running already")
            return None
        dev = show.devices
        tracked = bool(dev['camera']) and not self.absent
        if show.needs_wings and not tracked:
            print(f"web         - {show.name} reads the wing strokes, and there is no camera for them")
            return None
        for name, device in (('daq', self.daq), ('odor', self.multiplexer)):
            if dev[name] and device is None:
                print(f"web         - {show.name} uses the device {name}, which was not started")
                return None
        if dev['camera'] and self.absent:
            print(f"web         - {show.name}: there is no camera here, so the heading is 0 all through it")
        self.busy, self.aborted, self.show = True, False, show
        self.tracked = tracked
        video = self.video and tracked
        self.valves = []
        recorder, camera = provenance.recorder, self.camera
        folder = os.path.join(self.data_dir, build.slug(show.name))
        store = show.store
        fn, daq_fn = None, None
        try:
            if store:
                os.makedirs(folder, exist_ok=True)
                recorder.begin_run(types.SimpleNamespace(name=show.name, source_file=show.fn))
            order = np.arange(len(show.tests))
            if self.randomize:
                order = np.random.permutation(len(show.tests))
            if store:
                order = np.asarray(recorder.set_order(order))
            if show.needs_wings:
                camera.set_wing_analysis(True)
            stamp = time.strftime('%Y_%m_%d_%H_%M_%S')
            if store and video:
                with self.cam_lock:
                    camera.storing_start(-1, folder, os.path.join(folder, f"{stamp}.mp4"), True)
            if dev['daq']:
                if dev['daq']['record'] and store and not self.daq.dummy:
                    daq_fn = os.path.join(folder, f"{stamp}_daq.h5")
                    self.daq.start_recording(fn=daq_fn)
                self.daq_write(show, 0)
            with self.lock:
                self.run_id += 1
                self.events, self.flashes = [], []
                self.samples = {'rows': [], 'signals': {name: [] for name in show.used_signals}}
                self.scene_msg = {'type': 'scene', 'run': self.run_id, 'name': show.name,
                                  'background': show.background, 'far': show.far, 'tracked': tracked,
                                  'stimuli': show.scene(), 'columns': show.columns()}
                for client in self.clients + self.viewers:
                    client.frames.pop(self.run_id, None)
                    client.send(self.scene_for(client))
            self.valve(show, 0)
            # give the pages a moment to build it
            until = time.time() + 5
            while time.time() < until:
                with self.lock:
                    waited = self.clients + (self.viewers if self.with_viewers else [])
                    if all(client.ready == self.run_id for client in waited):
                        break
                time.sleep(.02)
            started = provenance.clock()
            with self.lock:
                self.first_heading = self.heading_now()
            rows = []
            print(f"web         - {show.name}: {len(order)} test{'s' * (len(order) != 1)}, "
                  f"{len(self.clients)} page{'s' * (len(self.clients) != 1)}"
                  + (f", {len(self.viewers)} preview{'s' * (len(self.viewers) != 1)}" if self.with_viewers else ''))
            last_flash = time.time()
            for num, index in enumerate(order):
                parts = [(rest, False, 'rest') for rest in show.rests]
                parts.append((show.tests[int(index)], True, f"test {num + 1} of {len(order)}"))
                for test, is_test, label in parts:
                    if self.aborted or not self.running:
                        break
                    row = len(rows)
                    said = ', '.join(f"{key} {val}" for key, val in test['values'].items())
                    print(f"{show.name}, {label}: {said}")
                    if is_test and store and video:
                        camera.mark_event('TEST_START', test=num)
                    odor = test['odor']
                    self.valve(show, odor is True or (odor is not None and odor[0] <= 0))
                    pulse = bool(dev['daq']) and dev['daq']['pulse'] and is_test
                    if pulse:
                        self.daq_write(show, dev['daq']['value'])
                    start, heading = self.start_test(test, row, label)
                    until = start + test['seconds']
                    # a test that lasts as long as a list of frames (a path, a jitter, a light)
                    # ends when every page has drawn the whole list, which takes longer than
                    # its frames should on a page that drops some; without a word from the
                    # pages it ends a while after its time
                    once, key = test['once'], (self.run_id, row)
                    if once:
                        until += .5 * test['seconds'] + .5
                    while provenance.clock() < until and not self.aborted and self.running:
                        if once:
                            with self.lock:
                                done = [client.done == key for client in self.clients]
                            if (all(done) and done) or (not done and provenance.clock() >= start + test['seconds']):
                                break
                        time.sleep(min(.005 if odor else .01, max(until - provenance.clock(), 0)))
                        if odor is not None and odor is not True:
                            self.valve(show, odor[0] <= provenance.clock() - start < odor[1])
                        every = self.settings['patch']['every']
                        # a light of its own leaves no room for flashes on the patch
                        if every > 0 and time.time() - last_flash >= every and not dev['light']:
                            last_flash = time.time()
                            self.flash()
                    stop = self.stop_test()
                    if pulse:
                        self.daq_write(show, 0)
                    self.valve(show, 0)
                    if is_test and store and video:
                        camera.mark_event('TEST_STOP')
                    rows.append({'index': int(index) if is_test else -1, 'is_test': is_test, 'start': start,
                                 'stop': stop, 'start_heading': heading, **test_text(test)})
            if self.aborted and store and video:
                camera.mark_event('ABORT')
            if dev['odor']:
                self.multiplexer.all_off()
            if daq_fn is not None:
                self.daq.stop_recording()
            self.broadcast({'type': 'idle', 'run': self.run_id})
            # the last frames that the pages drew are still on their way
            time.sleep(.4)
            stopped = provenance.clock()
            with self.lock:
                samples, self.samples = self.samples, None
                self.scene_msg = None
                clients = list(self.clients) + [client for client in self.gone if self.run_id in client.frames]
            if store:
                fn = os.path.join(folder, f"{stamp}_web.h5")
                log = None
                if video:
                    with self.cam_lock:
                        camera.storing_stop()
                        log = camera.get_frame_log()
                        camera.reset_frame_log()
                self.save(fn, show, order, rows, samples, clients, started, stopped, log, video)
                recorder.add_output(fn, 'data')
                if daq_fn is not None and os.path.exists(daq_fn):
                    recorder.add_output(daq_fn, 'data')
                recorder.end_run(aborted=self.aborted)
                print(f"data file stored at {fn}")
            self.report(show, clients, samples)
        finally:
            with self.lock:
                self.current, self.samples, self.scene_msg, self.test_msg = None, None, None, None
            self.busy = False
            self.tracked = True
            # whatever went wrong, no valve stays open and the output is low
            try:
                if dev['odor'] and self.multiplexer is not None:
                    self.multiplexer.all_off()
                if dev['daq'] and self.daq is not None:
                    self.daq_write(show, 0)
                    if getattr(self.daq, 'recording', False):
                        self.daq.stop_recording()
            except Exception as err:
                print(f"web         - problem with a device at the end of {show.name}: {err}")
        return fn

    def abort(self):
        self.aborted = True

    def frames_of(self, client, cols):
        parts = [part for part in client.frames.get(self.run_id, []) if part.shape[1] == cols]
        return np.concatenate(parts) if parts else np.zeros((0, cols))

    def report(self, show, clients, samples):
        """Say how the pages kept up in the run that just ended."""
        cols = show.columns()
        times = {int(row[0]): row[1] for row in samples['rows']}
        if self.track_delays:
            delays = np.array(self.track_delays) * 1000
            print(f"web         - from a camera frame arriving to its heading being handed to the pages: "
                  f"median {np.median(delays):.2f} ms, 99% under {np.percentile(delays, 99):.2f} ms")
        for client in clients:
            frames = self.frames_of(client, len(cols))
            if len(frames) < 3:
                print(f"web         - page {client.number} reported {len(frames)} frames")
                continue
            steps = np.diff(frames[:, 0])
            period = np.median(steps)
            late = int(np.sum(steps > 1.5 * period))
            ages = np.array([frames[k, 1] - times[int(frames[k, 2])] for k in range(len(frames))
                             if int(frames[k, 2]) in times]) * 1000
            rtt = np.median([item[2] for item in client.clock]) if client.clock else np.nan
            text = (f"web         - page {client.number} ({client.screen}): {len(frames)} frames at "
                    f"{1000. / period:.1f} a second, {late} late; round trip {rtt:.1f} ms")
            if len(ages):
                text += (f"; a frame was drawn with a heading that was {np.median(ages):.1f} ms old "
                         f"(95% under {np.percentile(ages, 95):.1f})")
            if client.dropped:
                text += f"; {client.dropped} headings not sent to it, because it was behind"
            print(text)

    def save(self, fn, show, order, rows, samples, clients, started, stopped, log, video=True):
        """Write the data file of a run."""
        import h5py
        camera = self.camera

        def strings(grp, name, values):
            data = grp.create_dataset(name, shape=(len(values),), dtype=h5py.string_dtype())
            if len(values):
                data[...] = values
        with h5py.File(fn, 'w') as file:
            file.attrs['format'] = FORMAT
            file.attrs['experiment'] = show.name
            file.attrs['description'] = json.dumps(show.spec, sort_keys=True)
            file.attrs['settings'] = json.dumps(self.settings, sort_keys=True)
            file.attrs['start_exp'], file.attrs['stop_exp'] = started, stopped
            file.attrs['aborted'] = bool(self.aborted)
            file.attrs['camera'] = str(camera.get_source_name())
            file.attrs['camera_fps'] = self.rate
            file.attrs['thrust_fps'] = show.freq
            file.attrs['display_freq'] = show.freq
            file.attrs['devices'] = json.dumps(show.devices, sort_keys=True)
            file.attrs['video_fn'] = os.path.basename(str(camera.save_fn)) if video and camera.save_fn else ''
            # the stimuli, as they were drawn
            grp = file.create_group('stimuli')
            for name, stim in show.stimuli.items():
                sub = grp.create_group(name)
                sub.attrs['kind'], sub.attrs['gain'], sub.attrs['order'] = stim['kind'], stim['gain'], stim['order']
                sub.attrs['args'] = json.dumps(stim['args'])
                if stim['kind'] == 'cylinder':
                    sub.create_dataset('image', data=stim['image'])
                    # the blurred pictures that tests asked for, and their blur in columns
                    if len(stim['images']) > 1:
                        sub.create_dataset('pictures', data=np.array(stim['images']))
                        sub.create_dataset('picture_blur', data=np.array(sorted(stim['blurs'], key=stim['blurs'].get)))
                else:
                    sub.create_dataset('verts', data=stim['verts'])
                if stim.get('kept') is not None and np.size(stim['kept']) <= 8192:
                    sub.create_dataset('vals', data=np.asarray(stim['kept']))
            # the tests and the rests, in the order that they ran
            grp = file.create_group('tests')
            grp.create_dataset('order', data=np.asarray(order, dtype=int))
            for key, kind in (('index', int), ('is_test', bool), ('start', float), ('stop', float),
                              ('start_heading', float), ('duration', float)):
                grp.create_dataset(key, data=np.array([row[key] for row in rows], dtype=kind))
            grp.create_dataset('frames', data=np.array([row['frames'] for row in rows], dtype=int))
            strings(grp, 'params', [json.dumps({key: row[key] for key in ('shown', 'rules', 'values')},
                                               sort_keys=True) for row in rows])
            # when the valve of the odor opened (1) and that of the air (0)
            valves = np.array(self.valves, dtype=float).reshape(-1, 2)
            if show.devices['odor']:
                grp = file.create_group('valves')
                grp.create_dataset('time', data=valves[:, 0])
                grp.create_dataset('odor', data=valves[:, 1].astype(int))
            # every heading that was measured during the run
            grp = file.create_group('samples')
            table = np.array(samples['rows'], dtype=float).reshape(-1, 9)
            for num, key in enumerate(('sample', 'time', 'sent', 'heading', 'heading_smooth',
                                       'angular_velocity', 'wing_left', 'wing_right', 'test')):
                kind = int if key in ('sample', 'test') else float
                grp.create_dataset(key, data=table[:, num].astype(kind))
            grp.attrs['about'] = ("one entry for each time the heading was measured. time: when the newest camera "
                                  "frame arrived; sent: when the heading was handed to the pages (seconds since "
                                  "the epoch). heading and heading_smooth in radians, not wrapped. test: the row "
                                  "in tests that was running, -1 for none")
            for name, vals in samples['signals'].items():
                scale = build.signals[name].scale
                grp.create_dataset(f"signal_{name}", data=np.array(vals, dtype=float) * scale)
            # the changes that the triggers set off, and the flashes of the patch
            grp = file.create_group('changes')
            for key, kind in (('time', float), ('sample', int), ('row', int), ('on', bool)):
                grp.create_dataset(key, data=np.array([event[key] for event in self.events], dtype=kind))
            strings(grp, 'rule', [event['rule'] for event in self.events])
            strings(grp, 'items', [json.dumps(event['items']) for event in self.events])
            grp = file.create_group('flashes')
            flashes = np.array(self.flashes, dtype=float).reshape(-1, 3)
            grp.create_dataset('id', data=flashes[:, 0].astype(int))
            grp.create_dataset('time', data=flashes[:, 1])
            grp.create_dataset('sample', data=flashes[:, 2].astype(int))
            # what every page drew
            grp = file.create_group('pages')
            cols = show.columns()
            for client in clients:
                sub = grp.create_group(str(client.number))
                sub.attrs['screen'] = client.screen
                sub.attrs['screen_settings'] = json.dumps(self.settings['screens'][client.screen])
                sub.attrs['address'] = client.address[0]
                sub.attrs['info'] = json.dumps(client.info, sort_keys=True)
                sub.attrs['headings_not_sent'] = client.dropped
                frames = self.frames_of(client, len(cols))
                sub.create_dataset('frames', data=frames)
                sub.attrs['columns'] = json.dumps(cols)
                sub.attrs['about'] = ("one row for each frame that the page drew. frame_time_page: the time of the "
                                      "frame on the clock of the page (ms); frame_time: the same on the clock of "
                                      "this computer (seconds since the epoch); sample: the heading that it used "
                                      "(see samples); heading: that heading, with the prediction if there was one; "
                                      "test: the row in tests; patch: how light the patch was, from 0 to 1; count: "
                                      "the number of this frame in its test, from 0, which is the entry that it "
                                      "showed of what is given by the frame; ground: how light the background was "
                                      "if it flickers; then the angle (radians) and whether it was drawn for each "
                                      "stimulus, where points were and how the world was pitched and rolled about "
                                      "the fly (radians), how high a spot was (radians) and the contrast of a "
                                      "cylinder")
                clock = np.array(client.clock, dtype=float).reshape(-1, 3)
                clock = clock[(clock[:, 0] >= started - 60) & (clock[:, 0] <= stopped + 1)]
                sub.create_dataset('clock', data=clock)
                sub['clock'].attrs['columns'] = json.dumps(['time', 'offset', 'round_trip_ms'])
            # what lines the video of the fly up with the rest, as in the other data files
            if log is not None and len(log['time']):
                from holocore.camera import EVENTS
                grp = file.create_group('video_frames')
                for key in ('time', 'event', 'test', 'sample'):
                    grp.create_dataset(key, data=log[key])
                grp.attrs['event_codes'] = json.dumps(EVENTS)
                grp.attrs['video_fn'] = os.path.basename(str(camera.save_fn))
                grp = file.create_group('events')
                for key in ('time', 'code', 'test'):
                    grp.create_dataset(key, data=log['event_' + key])
                grp.attrs['event_codes'] = json.dumps(EVENTS)
            if provenance.recorder.active:
                provenance.recorder.write_h5(file)

    def close(self):
        self.running = False
        self.aborted = True
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


# -------------------------------------------------- playing a recording back
def clean(value):
    """Plain data with None where a number is not one: json has no nan."""
    if isinstance(value, dict):
        return {str(key): clean(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(val) for val in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, bytes):
        return value.decode('utf-8', 'replace')
    return value


def stored_stimuli(file, spec):
    """The stimuli of a data file, as a Show has them, from what the
    file kept of them: the pictures and the points are the stored
    ones, and nothing is made again from a seed.

    Parameters
    ----------
    file : h5py.File
        A data file of a run on a page.
    spec : dict
        Its description, for the order of the stimuli.
    """
    group, out = file['stimuli'], {}
    for name in [stim['name'] for stim in spec['stimuli']]:
        if name not in group:
            continue
        sub = group[name]
        text = sub.attrs['kind']
        kind = text.decode('utf-8') if isinstance(text, bytes) else str(text)
        text = sub.attrs['args']
        args = json.loads(text.decode('utf-8') if isinstance(text, bytes) else text)
        stim = {'kind': kind, 'gain': float(sub.attrs['gain']), 'order': int(sub.attrs['order']), 'args': args}
        if kind == 'cylinder':
            mesh_args = {key: val for key, val in args.items() if key != 'color'}
            stim['verts'], stim['coords'], stim['inds'] = cylinder_mesh(**mesh_args)
            stim['image'] = np.asarray(sub['image'])
            stim['images'] = list(np.asarray(sub['pictures'])) if 'pictures' in sub else [stim['image']]
            # the blur of each picture, in columns of the pattern
            stim['blur_list'] = [float(val) for val in np.asarray(sub['picture_blur'])] if 'picture_blur' in sub else [0.]
        else:
            stim['verts'] = np.asarray(sub['verts'])
            if kind == 'points':
                stim['size'] = float(args.get('size', 2))
                stim['color'] = [float(val) for val in build.as_color(args.get('color', 1.))]
            elif kind == 'spot':
                stim['color'] = [float(args.get('value', 0)) / 255.] * 3
            elif kind == 'patch':
                stim['coords'] = patch_verts(float(args.get('dist', 1.)))[1]
                stim['grating'] = grating_of(args)
            elif kind == 'sphere':
                stim['grating'] = sphere_grating(args)
        out[name] = stim
    return out


def of_a_page(fn):
    """Whether a data file is that of a run on a page (run_web.py), which
    plays in a browser, and not that of the rig, which plays in its window."""
    import h5py
    try:
        with h5py.File(fn, 'r') as file:
            kind = file.attrs.get('format', '')
    except OSError:
        return False
    return (kind.decode('utf-8') if isinstance(kind, bytes) else str(kind)) == FORMAT


def recording(fn, page=None):
    """What a page needs to play a data file of a run on a page back.

    Parameters
    ----------
    fn : str
        The data file (..._web.h5). It is only read.
    page : int, optional
        The number of the page whose frames to play, if several pages
        showed the run. Default: the one that reported the most.

    Returns
    -------
    rec : dict
        name, file, screen (the name of the screen of that page),
        settings (those of the run), scene (the message that a page
        builds its stimuli from, without its views), rows (one for each
        frame that the page drew, as the file has them), columns,
        tests (plain data about every test and rest: see below) and
        about (plain data for the words of the page).
    """
    import h5py
    with h5py.File(fn, 'r') as file:
        kind = file.attrs.get('format', '')
        if (kind.decode('utf-8') if isinstance(kind, bytes) else str(kind)) != FORMAT:
            raise ValueError(f"{fn} is not the data file of a run on a page (those end in _web.h5). A recording "
                             f"of the rig plays with: python run_gui.py --play FILE")
        text = lambda val: val.decode('utf-8') if isinstance(val, bytes) else str(val)
        spec = json.loads(text(file.attrs['description']))
        settings = json.loads(text(file.attrs['settings']))
        held = {int(num): sub for num, sub in file['pages'].items() if 'frames' in sub and len(sub['frames'])}
        if not held:
            raise ValueError(f"{fn} holds no frames of a page: no page was connected during the run, or it "
                             f"ended before the first report of one")
        if page is None:
            page = max(held, key=lambda num: len(held[num]['frames']))
        if int(page) not in held:
            raise ValueError(f"{fn} has no frames of page {page}. It has those of page "
                             f"{', '.join(str(num) for num in sorted(held))}")
        sub = held[int(page)]
        rows = np.asarray(sub['frames'], dtype='<f8')
        columns = json.loads(text(sub.attrs['columns']))
        screen = text(sub.attrs['screen'])
        info = json.loads(text(sub.attrs['info'])) if 'info' in sub.attrs else {}
        if screen not in settings['screens']:
            raise ValueError(f"{fn}: the page was the screen {screen}, which its settings do not have")
        stimuli = stored_stimuli(file, spec)
        want = list(FRAME_COLUMNS)
        for name, stim in stimuli.items():
            want += stimulus_columns(name, stim['kind'])
        if columns != want or rows.ndim != 2 or rows.shape[1] != len(columns):
            raise ValueError(f"{fn}: the frames of page {page} are not in the columns that its stimuli have, "
                             f"so they cannot be drawn again")
        grp = file['tests']
        is_test = np.asarray(grp['is_test']).astype(bool)
        params = [json.loads(text(val)) for val in grp['params'][:]]
        starts, headings = np.asarray(grp['start'], dtype=float), np.asarray(grp['start_heading'], dtype=float)
        planned = len(grp['order'])
        about = {'experiment': text(file.attrs['experiment']), 'aborted': bool(file.attrs.get('aborted', False)),
                 'camera': text(file.attrs.get('camera', '')), 'planned': planned, 'page': int(page),
                 'freq': float(file.attrs.get('display_freq', 120.)),
                 'refresh': info.get('refresh'), 'width': info.get('width'), 'height': info.get('height'),
                 'agent': info.get('agent', '')}
    # every frame in the order of its time, and which are of each test or rest
    rows = rows[np.argsort(rows[:, 1], kind='stable')]
    row_of = rows[:, FRAME_COLUMNS.index('test')].astype(int)
    tests, number = [], 0
    for num in range(len(is_test)):
        number += bool(is_test[num])
        here = np.flatnonzero(row_of == num)
        shown, values = params[num].get('shown', {}), params[num].get('values', {})
        pictures = {}
        for name, stim in stimuli.items():
            if stim['kind'] == 'cylinder' and name in shown:
                # the picture with the blur of this test (see Show.picture)
                blur = round(float(shown[name].get('blur') or 0.) * stim['image'].shape[1] / 360., 4)
                near = int(np.argmin(np.abs(np.array(stim['blur_list']) - blur)))
                pictures[name] = near if abs(stim['blur_list'][near] - blur) < 1e-3 else 0
        ground = values.get('background')
        if not (isinstance(ground, (list, tuple)) and len(ground) == 4
                and all(isinstance(val, (int, float)) for val in ground)):
            ground = None
        said = ', '.join(f"{key} {val}" for key, val in values.items())
        tests.append({'is_test': bool(is_test[num]), 'number': number, 'start': float(starts[num]),
                      'start_heading': float(headings[num]), 'pictures': pictures,
                      'ground': None if ground is None else [float(val) for val in ground[:3]],
                      'first': int(here[0]) if len(here) else -1, 'last': int(here[-1]) if len(here) else -1,
                      'words': said if len(said) <= 240 else said[:237] + '...'})
    about['tests'] = int(is_test.sum())
    scene = {'type': 'scene', 'run': 1, 'name': spec.get('name', ''), 'far': float(spec.get('far', 5.)),
             'background': [float(val) for val in spec.get('background', (0., 0., 0., 0.))],
             'tracked': True, 'stimuli': scene_items(stimuli), 'columns': columns}
    return {'name': spec.get('name', ''), 'file': os.path.abspath(fn), 'screen': screen, 'settings': settings,
            'scene': scene, 'rows': rows, 'columns': columns, 'tests': tests, 'about': about}


class Playback():
    """A recording, for the pages that play it back.

    It stands where the Hub stands for a run: the same server hands
    out the same page, and a page that connects is told the screen of
    the recording, its stimuli and its tests. The frames come as
    numbers at /rows.bin. Nothing is run, measured or stored, and
    there is no camera.

    Parameters
    ----------
    rec : dict
        As recording() gives it.
    port : int, default=0
        The port to serve at: 0 for any that is free.
    field : dict, optional
        The field of view of the fly (see holocore.eyes), for the
        pictures of what the fly sees.
    """

    def __init__(self, rec, port=0, field=None):
        self.rec = rec
        stored = rec['settings']
        # only this computer can open it, and only the screen of the recording is there
        self.settings = {'server': {'host': '127.0.0.1', 'port': int(port), 'key': ''},
                         'screens': {rec['screen']: stored['screens'][rec['screen']]},
                         'display': stored['display'], 'patch': stored['patch']}
        self.field = eyes.check(field or {})
        self.lock = threading.Lock()
        self.count = 0
        self.clients = []
        self.body = np.ascontiguousarray(rec['rows'], dtype='<f8').tobytes()
        self.server = None

    def serve(self):
        self.server = Server((self.settings['server']['host'], self.settings['server']['port']), Handler)
        self.server.hub = self
        self.settings['server']['port'] = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def address(self, view='map'):
        """The address of the page: view is 'screen', 'map' or 'fisheye'."""
        port = self.settings['server']['port']
        return f"http://127.0.0.1:{port}/?preview" + ('' if view == 'screen' else f"&view={view}")

    def respond(self, path, args):
        """What this answers to a request that is not a file of the
        page: (code, body, mime, headers), or None."""
        if path == '/rows.bin':
            return 200, self.body, 'application/octet-stream', {}
        if path in ('/', '') and 'preview' not in args:
            # the page plays a recording only as a preview
            return 302, b'', 'text/plain', {'Location': '/?preview&view=map'}
        return None

    def note(self, address, kind, text):
        print(f"playback    - {address} {text}")

    def add_client(self, sock, address, screen, viewer=False):
        rec = self.rec
        name = rec['screen']
        screen = self.settings['screens'][name]
        with self.lock:
            self.count += 1
            client = Client(sock, address, self.count, name, True)
            self.clients.append(client)
        colors = screen.get('colors', COLOR_DEFAULTS)
        client.send(clean({'type': 'hello', 'id': client.number, 'screen': name, 'time': provenance.clock(),
                           'preview': True, 'shape': screen_shape(screen), 'display': self.settings['display'],
                           'patch': screen_patch(screen, self.settings['patch']), 'shade': None, 'colors': colors,
                           'eye': eye_message(self.field, screen),
                           'views': [view['name'] for view in screen_views(screen)],
                           'rate': rec['about']['freq'], 'codes': {'sample': SAMPLE, 'frames': FRAMES}}))
        scene = dict(rec['scene'])
        scene['views'] = [{'name': view['name'], 'rect': view['rect'], 'matrix': view['matrix'].T.ravel().tolist()}
                          for view in screen_views(screen, far=scene['far'])]
        client.send(scene)
        client.send(clean({'type': 'recording', 'file': os.path.basename(rec['file']), 'name': rec['name'],
                           'rows': int(len(rec['rows'])), 'cols': int(len(rec['columns'])),
                           'tests': rec['tests'], 'about': rec['about']}))
        print(f"playback    - page {client.number} opened")
        return client

    def remove_client(self, client):
        client.close()
        with self.lock:
            if client in self.clients:
                self.clients.remove(client)

    def got_text(self, client, msg):
        if msg.get('type') == 'ping':
            client.send({'type': 'pong', 't0': msg.get('t0'), 'time': provenance.clock()})

    def got_binary(self, client, data):
        pass

    def close(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


def play(fn, page=None, port=0, view='map', config=None, browser=True, lines=None):
    """Play a data file of a run on a page back, in a browser on this
    computer (python run_web.py --play FILE).

    Parameters
    ----------
    fn : str
        The data file. It is only read.
    page : int, optional
        Which page of the run, if there were several.
    port : int, default=0
        The port: 0 for any that is free.
    view : str, default='map'
        What the page starts with: 'screen', 'map' or 'fisheye'.
    config : str, optional
        A settings file whose [eyes] gives the field of view of the
        fly. Without it, or if it is not there, that of holocore.eyes.
    browser : bool, default=True
        Whether to open the page.
    lines : iterable, optional
        Where the commands come from (default: what is typed).
    """
    try:
        rec = recording(fn, page)
    except (OSError, KeyError, ValueError) as err:
        print(f"cannot play {fn}: {err}")
        return 2
    field = None
    if config and os.path.isfile(config):
        try:
            field = read_settings(config).get('eyes')
        except (OSError, ValueError) as err:
            print(f"playback    - the field of view of holocore.eyes is used ({config}: {err})")
    hub = Playback(rec, port=port, field=field)
    try:
        hub.serve()
    except OSError as err:
        print(f"\nthe port {port} cannot be used: {err}\n")
        return 2
    about, rows = rec['about'], rec['rows']
    seconds = float(rows[-1, 1] - rows[0, 1])
    print(f"playback    - {rec['file']}")
    print(f"playback    - {about['experiment']}: {about['tests']} test{'s' * (about['tests'] != 1)} "
          f"of {about['planned']}{' (aborted)' if about['aborted'] else ''}, {len(rows)} frames that page "
          f"{about['page']} drew in {seconds:.1f} s, screen {rec['screen']}")
    print(f"playback    - {hub.address(view)}")
    print("p opens the page again (p screen, p fisheye: with that picture), q quits. In the page: space plays, "
          "the arrows step, v changes the picture")
    if browser:
        webbrowser.open(hub.address(view))
    try:
        for line in (sys.stdin if lines is None else lines):
            parts = line.strip().lower().split()
            if not parts:
                continue
            if parts[0] in ('q', 'quit', 'exit'):
                break
            if parts[0] in ('p', 'preview') and len(parts) <= 2:
                look = {'fly': 'map'}.get(parts[1], parts[1]) if len(parts) > 1 else view
                if look in ('screen', 'map', 'fisheye'):
                    webbrowser.open(hub.address(look))
                    continue
            print("playback    - p (p screen, p map, p fisheye) opens the page, q quits")
        else:
            # nothing can be typed (started without a console): serve until this is stopped
            if lines is None:
                while True:
                    time.sleep(3600)
    except KeyboardInterrupt:
        pass
    hub.close()
    return 0


def fine_timer(on):
    """On Windows a sleep lasts 16 ms unless the timer is asked for
    more, which would add that much to the delay now and then."""
    if sys.platform == 'win32':
        try:
            import ctypes
            (ctypes.windll.winmm.timeBeginPeriod if on else ctypes.windll.winmm.timeEndPeriod)(1)
        except Exception:
            pass


def description_files(names):
    """The json files of the experiments to load, as (file, named)
    pairs: each name as it is, and for a folder every json file in it,
    in the order of their names. named is False for a file that came
    with a folder: main leaves out one of those that a page cannot
    show, and stops for one that was named."""
    out = []
    for name in names:
        if os.path.isdir(name):
            found = sorted(fn for fn in os.listdir(name) if fn.lower().endswith('.json'))
            if not found:
                print(f"web         - no json files in {name}")
            out += [(os.path.join(name, fn), False) for fn in found]
        else:
            out.append((name, True))
    return out


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        prog='python run_web.py',
        description="Show experiments on a phone or another device with a browser, in closed loop "
                    "with the fly that this computer tracks. See 'Stimulus on a phone' in the README.")
    parser.add_argument('--play', default=None, metavar='H5_FILE',
                        help="play the data file of a run on a page back, in a browser on this computer: the "
                             "screen as the page drew it, frame by frame, and what the fly saw of it. Nothing "
                             "else is needed with it, and --page, --port and --view go with it")
    parser.add_argument('--page', type=int, default=None,
                        help="with --play: the number of the page whose frames to play, if several showed the run")
    parser.add_argument('--try', dest='try_out', action='store_true',
                        help="try the first experiment without a phone: the preview opens in the browser of this "
                             "computer and the experiment runs in it. Nothing is stored, only this computer can "
                             "open the page, and any free port is used unless --port names one")
    parser.add_argument('--view', default=None, choices=('screen', 'map', 'fisheye'),
                        help="with --play or --try: the picture that the page starts with (default: map for "
                             "--play, screen for --try)")
    parser.add_argument('--no-browser', action='store_true', help="with --play or --try: do not open the page")
    parser.add_argument('descriptions', nargs='*',
                        help="the experiments: json files as holocore.build and the builder window make them, "
                             "or folders, for every json file in them (one that a page cannot show is left "
                             "out, with a line that says why)")
    parser.add_argument('--camera', default='none',
                        help="'none' (the default) for a fly that is held still, without a camera: the "
                             "heading is then 0 and no video is stored. 'auto' for the first camera that "
                             "PySpin finds, 'dummy' or 'dummy-saccades' for a synthetic fly, or the path to "
                             "a video file")
    parser.add_argument('--daq', default='dummy',
                        help="the config file of a National Instruments DAQ, like DAQ.ini, for the experiments "
                             "that have the device daq (default: 'dummy', no DAQ)")
    parser.add_argument('--multiplexer', default='dummy',
                        help="the serial port of the odor multiplexer, like COM3 (default: 'dummy', none)")
    parser.add_argument('--config', default='web.config',
                        help="the settings file: the port, the screens (flat, or the viewports of a viewport "
                             "config file), the patch (default: web.config, which is made if it is not there)")
    parser.add_argument('--tracking', default='video_player.config',
                        help="the config file of the tracking (default: video_player.config)")
    parser.add_argument('--data', default='data', help="the data folder (default: data)")
    parser.add_argument('--seed', type=int, default=None,
                        help="the session seed for the random patterns and test orders (default: a new one)")
    parser.add_argument('--replay', default=None, metavar='H5_FILE',
                        help="use the seeds and the test order stored in this data file")
    parser.add_argument('--archive', default=None, help="a second folder for sealed files and ledger lines")
    parser.add_argument('--freq', type=float, default=120.,
                        help="the frame rate that the descriptions are written for: a thrust is a distance in "
                             "one frame at this rate, and what is given by the frame has one value for each "
                             "(default: 120, as run_magno.py)")
    parser.add_argument('--wings', action='store_true', help="measure the wing strokes")
    parser.add_argument('--no-randomize', action='store_true', help="run the tests in the order of the description")
    parser.add_argument('--no-video', action='store_true', help="do not store the video of the fly")
    parser.add_argument('--no-record', action='store_true', help="do not seed, store or seal anything")
    parser.add_argument('--port', type=int, default=None, help="the port, in place of the one in the settings")
    parser.add_argument('--local', action='store_true', help="only this computer can open the page")
    parser.add_argument('--adb', default=None,
                        help="the Android tool adb, for the command full (default: looked for on the path and "
                             "where winget puts it)")
    parser.add_argument('--auto', type=int, default=None, metavar='PAGES',
                        help="run the first experiment as soon as this many pages are connected, then quit")
    parser.add_argument('--wait', type=float, default=60., help="how long --auto waits for the pages, and --try for the preview (seconds)")
    args = parser.parse_args(argv)
    if args.play:
        return play(args.play, page=args.page, port=args.port or 0, view=args.view or 'map', config=args.config,
                    browser=not args.no_browser)
    if not args.descriptions:
        parser.error("give a description (a json file) or a folder of them, or --play with a data file")
    if args.try_out:
        args.no_record, args.local = True, True
        if args.port is None:
            args.port = 0

    from holocore.camera import Camera
    settings = read_settings(args.config)
    if args.port is not None:
        settings['server']['port'] = args.port
    if args.local:
        settings['server']['host'] = '127.0.0.1'
    camera = Camera(window=None, config_fn=args.tracking, com_correction=True)
    if args.wings:
        camera.set_wing_analysis(True)
    if args.camera == 'none':
        # the still fly that stands in keeps the time of the triggers
        camera.dummy_options = dict(camera.dummy_options, framerate=60.)
    try:
        camera.setup(args.camera)
    except (RuntimeError, FileNotFoundError) as err:
        sys.exit(f"\n{err}\nFor example: python run_web.py bar.json --camera dummy, or without --camera "
                 f"for no camera\n")
    recorder = provenance.recorder
    if not args.no_record:
        sources = [os.path.abspath(sys.argv[0]), os.path.abspath(args.config), camera.config_fn]
        sources += [screen['viewports'] for screen in settings['screens'].values() if 'viewports' in screen]
        sources += [os.path.join(CLIENT_DIR, name) for name in sorted(os.listdir(CLIENT_DIR))]
        recorder.start(root=args.data, seed=args.seed, archive=args.archive, sources=sources)
        recorder.add_config('run', {key: val for key, val in vars(args).items()
                                    if key not in ('replay', 'archive', 'data', 'descriptions')})
        recorder.add_config('web', settings)
        recorder.add_config('tracking', camera.config_fn)
        if args.replay:
            recorder.replay_from(args.replay)
    shows = []
    for fn, named in description_files(args.descriptions):
        with open(fn, 'r', encoding='utf-8') as file:
            spec = json.load(file)
        if recorder.active:
            # the patterns and the dots are made now, from this seed
            recorder.seed_load(os.path.splitext(os.path.basename(fn))[0])
        try:
            show = Show(spec, fn, freq=args.freq)
        except Exception as err:
            if named:
                raise
            # one of a folder that a page cannot show: the others still run
            print(f"left out    - {os.path.basename(fn)}: {err}")
            continue
        if args.no_record:
            show.store = False
        shows.append(show)
    # the devices that some experiment uses
    daq, multiplexer = None, None
    if any(show.devices['daq'] for show in shows):
        from holocore.daq import DAQ
        daq = DAQ()
        daq.start(args.daq, show=False)
        if recorder.active and args.daq != 'dummy':
            recorder.add_source(os.path.abspath(args.daq))
    if any(show.devices['odor'] for show in shows):
        from holocore.multiplexer import Multiplexer
        multiplexer = Multiplexer()
        multiplexer.start(args.multiplexer)
    fine_timer(True)
    camera.capture_start()
    hub = Hub(camera, settings, shows, os.path.abspath(args.data), randomize=not args.no_randomize,
              video=not args.no_video, daq=daq, multiplexer=multiplexer)
    hub.config_fn = os.path.abspath(args.config)
    try:
        hub.serve()
    except OSError as err:
        camera.close()
        sys.exit(f"\nthe port {settings['server']['port']} cannot be used: {err}\n")
    print('')
    print(f"camera      - {camera.get_source_name()}, {hub.rate:g} frames a second")
    for address in hub.addresses():
        print(f"page        - {address}")
    print(f"preview     - {hub.preview_address()}   (a browser on this computer: what the screen is told to show)")
    adb = args.adb if args.adb and (os.path.isfile(args.adb) or shutil.which(args.adb)) else find_adb()
    for num, (name, screen) in enumerate(settings['screens'].items()):
        if 'layout' in screen:
            layout = screen['layout']
            what = (f"{', '.join(view['name'] for view in layout['views'])} of "
                    f"{os.path.basename(screen['viewports'])}, for {layout['width']:g} by {layout['height']:g} pixels")
            if layout['skipped']:
                what += f" (not drawn: {', '.join(layout['skipped'])})"
            if len(layout['lights']) > 1:
                what += f" (the patch is its first reference light, of {len(layout['lights'])})"
        else:
            what = (f"flat, {screen['width_mm']:g} by {screen['height_mm']:g} mm at {screen['distance_mm']:g} mm, "
                    f"pan {screen['pan']:g}")
        print(f"screen      - {name}{'' if num else ' (the first: a page gets it unless it asks)'}: {what}"
              f"{'' if not num else f'   add ?screen={name} to the address'}")
        if shade_words(screen['shade']) != 'none':
            print(f"              its brightness is made even: {shade_words(screen['shade'])}")
        if screen['colors'] != COLOR_DEFAULTS:
            print(f"              its colours: the stimulus in {screen['colors']['channels']}, "
                  f"the patch in {screen['colors']['patch_channels']}")
    for num, show in enumerate(shows):
        using = ', '.join(name for name, val in show.devices.items() if val)
        print(f"{num + 1}           - {show.name}: {len(show.tests)} test{'s' * (len(show.tests) != 1)}"
              f" ({using or 'no devices'})")
    print('ready')
    watch = hub.preview_address(None if args.view in (None, 'screen') else args.view)

    given_up = threading.Event()

    def attempt(show):
        # a try is watched in the preview: open one if none is there, and wait for it
        given_up.clear()
        if not hub.wait_pages(1, 0, viewers=True):
            print(f"try         - {'opening' if not args.no_browser else 'waiting for'} the preview: {watch}")
            if not args.no_browser:
                webbrowser.open(watch)
            until = time.time() + args.wait
            while not hub.wait_pages(1, .2, viewers=True):
                if given_up.is_set():
                    # a or q while it waits
                    return None
                if time.time() >= until:
                    print(f"try         - no preview came in {args.wait:g} seconds: open that address in a browser "
                          f"of this computer, then type 1")
                    return None
        return hub.run(show)

    try:
        if args.try_out and shows:
            hub.with_viewers = True
            print(f"try         - {shows[0].name}, watched in the preview. Nothing is stored. In the preview, v "
                  f"goes from the picture of the screen to what the fly sees of it")
        if args.auto is not None and not args.try_out:
            if hub.wait_pages(args.auto, args.wait):
                hub.run(shows[0])
            else:
                print(f"web         - gave up waiting for {args.auto} page{'s' * (args.auto != 1)}")
        elif args.try_out:
            print("type 1 to run it again, a to abort, p for one more preview (p fly: of what the fly sees), q to quit")
        else:
            print("type the number of an experiment to run it, a to abort, f to flash the patch, q to quit")
            print("to make the brightness of the screen even: s POWER [ANGLE] for its slant, "
                  "c DEPTH [WIDTH [AT]] for the crease (s or c alone says what is set)")
            print("which of red, green and blue the screen uses: ch STIMULUS [PATCH], as in  ch gb  or  "
                  "ch b rgb  (ch alone says what is set), or the colours menu of the preview")
            print("p opens the preview in the browser of this computer (p fly: what the fly sees of the screen, as a "
                  "map of all directions; p fisheye: the same as a fisheye), "
                  "full puts the page of a phone on the USB cable in full screen")
        if args.auto is None or args.try_out:
            runner = None
            if args.try_out and shows:
                runner = threading.Thread(target=attempt, args=(shows[0],), daemon=True)
                runner.start()
            for line in sys.stdin:
                word = line.strip().lower()
                parts = word.split()
                if parts and parts[0] in ('s', 'skew', 'c', 'crease'):
                    keys = (('skew_power', 'skew_angle') if parts[0] in ('s', 'skew')
                            else ('crease_depth', 'crease_width', 'crease_at'))
                    try:
                        if len(parts) - 1 > len(keys):
                            raise ValueError(f"{parts[0]} takes {len(keys)} numbers at most: {', '.join(keys)}")
                        hub.set_shade({key: float(val) for key, val in zip(keys, parts[1:])})
                    except ValueError as err:
                        print(f"web         - {err}")
                    continue
                if parts and parts[0] in ('ch', 'channels'):
                    try:
                        if len(parts) > 3:
                            raise ValueError("ch takes two things at most: the colours of the stimulus and "
                                             "those of the patch, as in  ch gb rgb")
                        hub.set_colors(dict(zip(('channels', 'patch_channels'), parts[1:])))
                    except ValueError as err:
                        print(f"web         - {err}")
                    continue
                if parts and parts[0] in ('p', 'preview') and len(parts) <= 2:
                    look = parts[1] if len(parts) > 1 else None
                    if look not in (None, 'screen', 'fly', 'map', 'fisheye'):
                        print("web         - p, p fly (what the fly sees, as a map of all directions) or "
                              "p fisheye (the same as a fisheye)")
                        continue
                    address = hub.preview_address({None: None, 'screen': None, 'fly': 'map'}.get(look, look))
                    print(f"web         - opening {address}")
                    webbrowser.open(address)
                    continue
                if word in ('full', 'fullscreen'):
                    # in a thread of its own: it waits for the phone, and an experiment can go on
                    threading.Thread(target=hub.full_screen, args=(adb,), daemon=True).start()
                    continue
                if word in ('q', 'quit', 'exit'):
                    break
                if word in ('a', 'abort'):
                    given_up.set()
                    hub.abort()
                elif word in ('f', 'flash'):
                    hub.flash()
                elif word.isdigit() and 1 <= int(word) <= len(shows):
                    if runner is not None and runner.is_alive():
                        print("web         - an experiment is running: a to abort it")
                    else:
                        runner = threading.Thread(target=attempt if args.try_out else hub.run,
                                                  args=(shows[int(word) - 1],), daemon=True)
                        runner.start()
                elif word:
                    print("the number of an experiment, a to abort, f to flash the patch, q to quit, "
                          "s or c with numbers for the brightness of the screen, p for the preview, "
                          "full for full screen on the phone")
            given_up.set()
            hub.abort()
            if runner is not None:
                runner.join(30)
    except KeyboardInterrupt:
        given_up.set()
        hub.abort()
    finally:
        hub.close()
        recorder.wait()
        for name, device in (('camera', camera), ('daq', daq), ('multiplexer', multiplexer)):
            try:
                if device is not None:
                    device.close()
            except Exception as err:
                print(f"problem closing the {name}: {err}")
        fine_timer(False)
    return 0
