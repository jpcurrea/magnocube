"""Write an experiment in a few lines: for the magnetic tether, the phone or a rigid tether.

    import holocore.hc as hc
    from holocore import build

    exp = build.Experiment('revolving fbar', duration=10)
    stripes = build.random_stripes(512)
    exp.cylinder('bg', stripes, dist=2)
    exp.cylinder('bar', stripes.window(width=30, center=90), order=1)
    for bg_gain in (build.CLOSED, build.OPEN):
        for bar_gain in (build.CLOSED, build.OPEN):
            for velocity in (-180, 180):
                exp.test(bg=bg_gain,
                         bar=build.motion(bar_gain, velocity=velocity, start=180))
    exp.add()

An Experiment knows what every experiment on the tether does and does
it for you: it starts and stops the video, makes the data file and
its TrackingTrial, reads the heading on every frame, turns each
stimulus with its virtual object, and stores the parameters and the
angles of every test. What is left to write is what differs between
experiments: the stimuli and the tests.

Angles are in degrees and velocities in degrees a second here. The
data file holds radians, as the files of magnocube always did.

The devices that an experiment uses are named when it is made. There
are sets of them that go together (PRESETS), and each device can be
switched on or off or given its options (DEVICES):
    build.Experiment('flow', devices='phone')
    build.Experiment('odor', devices=build.devices('magnocube', odor=True))
The devices are the camera (the heading), wings (the strokes, from
the same video), daq, light (a reference light for a photodiode),
odor (the valves), wingbeat (the analyzer of a rigid tether) and
keys (the arrow keys move the view). Without a camera the heading is
0 all the time, and a stimulus stays where its test puts it.

Stimuli (each gets a virtual object of the same name):
    exp.cylinder(name, pattern)   a pattern wrapped around the fly
    exp.points(name, num)         a cloud of dots, for optic flow
    exp.spot(name, size)          a disk of so many degrees for the fly
    exp.patch(name, wavelength)   a grating in a round window
    exp.stimulus(name, stim)      any holocore stimulus that you made

Patterns, for cylinders:
    random_stripes, grating, bar, edge, mask, uniform, image, pattern
    and a.window(width) for a piece of another pattern

Tests name the stimuli they show, each with a gain (CLOSED, OPEN or
any number) or with a motion():
    exp.test(bg=CLOSED, bar=motion(OPEN, velocity=90))
    exp.rest(bg=CLOSED)           what shows between tests

What a motion() can say, on top of the gain:
    velocity, start, delay        it revolves, from where, after a wait
    wave=wave('triangle', ...)    it swings, or steps (kind 'steps')
    angles=[...]                  or is put at an angle on each frame
    anchor                        what it is lined up with when a test
                                  starts: the fly at that moment
                                  ('test'), the fly when the experiment
                                  started ('experiment'), or the room
                                  ('arena')
    thrust, slip, lift            dots only: the fly travels through
                                  them this far on each frame, forwards,
                                  to its right and up
    direction                     turns that travel about the vertical
    relative                      False: the travel keeps the direction
                                  it had when the test started
    pitch, roll                   the dots turn about the other axes
    azimuth, elevation            a spot, a patch or a sphere only: its
                                  place
    jitter, path                  and how it moves about that place
    subspace                      a sphere only: another grating every
                                  few frames, at random from a set
    blur, contrast                of a cylinder, for this test
    wingbeat                      the left less right signal of the
                                  analyzer turns it (a rigid tether)
    hidden                        it is not drawn in this test

Flying through dots in closed loop needs nothing more than a gain and
a thrust. The dots stay where they are in the room while the fly
turns (the gain), and the fly moves through them along the way it is
facing on that frame, so a turn changes where it goes:
    exp.points('dots', 2000)
    exp.test(dots=motion(CLOSED, thrust=.02))             flight forwards
    exp.test(dots=motion(CLOSED, thrust=.02, slip=.01))   and to the right
With a gain of OPEN the dots turn with the fly, and the flow on the
eye is the same whatever the fly does.

A test also has a duration (seconds, 'endless' until it is stopped by
hand, or 'jitter', 'path' or 'light' for once through that list), and
can have a background colour, a light (on, off, or a sequence() such
as an m-sequence, frame by frame), an odor, and data (values of your
own that are stored with the test).

A spot has a place, and can step about it at random (jitter). To map
a receptive field there is a test at every place of a lattice:
    steps = jitter(sets='velocity', speed=60)
    for azimuth, elevation in hex_lattice(spacing=16):
        exp.test(duration='jitter', bg=OPEN,
                 spot=motion(OPEN, azimuth=azimuth, elevation=elevation, jitter=steps))

To map receptive fields in space and time with gratings (the subspace
reverse correlation of Ringach, Sapiro and Shapley, 1997) a sphere of
gratings shows another one every few frames, drawn at random from a
set of orientations, spatial frequencies and phases:
    exp.sphere('gratings')
    exp.test(duration='subspace',
             gratings=motion(OPEN, subspace=subspace(window=30, highest=.2)))
The page of a phone draws this (run_web.py); the window of the rig
does not yet.

A test can change while it runs, when something happens (a trigger):
    turn = saccade(by='wings', threshold=12)
    exp.test(bg=CLOSED, bar=CLOSED, when=when(turn, duration=.2, bar=OPEN))
A trigger looks at signals, which are numbers that are read on every
frame: heading, angular_velocity, wing_left, wing_right, wing_diff
and wing_sum (and head_angle and pose_heading, once a pose model runs:
see holocore.pose_tracker). exp.record('wing_diff') stores one for
every frame.

New kinds of stimulus, signal and trigger are added with
stimulus_kind, signal and trigger_kind, in a file of your own next
to the experiments. For anything else, an Experiment takes the same
lists of [function, arguments...] as the scheduler: starts and ends
for the experiment, and starts, middles and ends for a test. See the
README.

A description of an experiment as plain data (a dict, or a json file)
is turned into such a script by script(), or from the command line:

    python -m holocore.build revolving_bar.json magno_experiments/revolving_bar_exp.py
"""
import functools
import inspect
import itertools
import json
import os
import re
import sys
import time

import numpy as np

CLOSED = -1   # the stimulus stays where it is while the fly turns
OPEN = 0      # the stimulus turns with the fly, so it stays put on the eye

# the elevations that the walls around the fly cover (radians), as in magnocube
BOTTOM, TOP = -np.arctan2(1, 2 * np.sqrt(2)), np.arctan2(3, 2 * np.sqrt(2))

# every Experiment that was made, to tell when one was never added
made = []

# what there is to build with: the name of each kind and the function
# that makes it. Files of your own add to these (see stimulus_kind,
# pattern_kind, trigger_kind and signal), and are noted in extras so
# that they are kept with the data of every run
kinds = {'stimulus': {}, 'pattern': {}, 'trigger': {}}
signals = {}
extras = set()


def note_file(func):
    """Remember the file of something that was added from outside."""
    try:
        fn = os.path.abspath(inspect.getsourcefile(func))
    except (TypeError, OSError):
        return
    if fn != os.path.abspath(__file__):
        extras.add(fn)


def pattern_kind(func):
    """Add a kind of pattern: a function that returns a Pattern.

        @build.pattern_kind
        def checks(size=10, length=720):
            ...
            return build.Pattern(values)
    """
    kinds['pattern'][func.__name__] = func
    note_file(func)
    return func


def trigger_kind(func):
    """Add a kind of trigger: a function that returns a Trigger, and
    takes a name among its arguments."""
    kinds['trigger'][func.__name__] = func
    note_file(func)
    return func


def stimulus_kind(func):
    """Add a kind of stimulus: a function of an Experiment and a name
    that makes the stimulus and gives it to exp.stimulus.

        @build.stimulus_kind
        def disk(exp, name, radius=.2, gain=build.CLOSED):
            stim = ...
            return exp.stimulus(name, stim, gain=gain)

    After this, exp.disk('target', radius=.3) works in any script that
    imports the file, and "disk" is a kind in a description.
    """
    kinds['stimulus'][func.__name__] = func
    note_file(func)
    if not hasattr(Experiment, func.__name__):
        setattr(Experiment, func.__name__, func)
    return func


def parameters(func):
    """What a function takes, for a form: a list of dicts with name,
    default, about and type (from its docstring: the words under the
    name, and what follows the name on its line) and choices (or
    None)."""
    doc = inspect.getdoc(func) or ''
    about, types = {}, {}
    lines = doc.split('\n')
    if 'Parameters' in lines:
        start = lines.index('Parameters') + 2
        names = []
        for line in lines[start:]:
            if line and not line.startswith(' '):
                if set(line) <= set('-') or ' : ' not in line and not line.replace('_', '').replace(',', '').replace(' ', '').isalnum():
                    break
                head, _, kind = line.partition(' : ')
                if not kind and ' ' in head.strip():
                    break
                names = [name.strip() for name in head.split(',')]
                for name in names:
                    about[name], types[name] = '', kind
            elif names:
                for name in names:
                    about[name] = (about[name] + ' ' + line.strip()).strip()
    out = []
    for name, par in inspect.signature(func).parameters.items():
        if name in ('self', 'exp', 'name') or par.kind in (par.VAR_KEYWORD, par.VAR_POSITIONAL):
            continue
        default = None if par.default is par.empty else par.default
        # choices are written as 'this' or 'that' in the docstring
        found = re.findall(r"'([^']+)'", types.get(name, '').split(', default')[0])
        out.append({'name': name, 'default': default, 'required': par.default is par.empty,
                    'about': about.get(name, ''), 'type': types.get(name, '').split(', default')[0].strip(),
                    'choices': found if len(found) > 1 else None})
    return out


# ---------------------------------------------------------------- patterns
class Pattern():
    """The brightness of a cylinder around the fly.

    Parameters
    ----------
    values : array of 0 to 255
        One value for each column around the fly, from azimuth 0 to
        360, or rows of them (the first row is the bottom).
    alpha : array of 0 to 255, default=None
        How solid each column is. 0 is not drawn at all, so what is
        behind shows. None for all solid.
    kept : array, default=None
        What to keep in the data file about this pattern, as the
        attribute <name>_vals.
    """

    def __init__(self, values, alpha=None, kept=None):
        self.values = np.clip(np.asarray(values), 0, 255).astype('uint8')
        if self.values.ndim not in (1, 2):
            raise ValueError("a pattern is one value for each column, or rows of them")
        self.alpha = None if alpha is None else np.clip(np.asarray(alpha), 0, 255).astype('uint8')
        # what windows take their piece from, if not from the values
        self.sequence = None
        self.kept = kept

    @property
    def length(self):
        """The number of columns around the fly."""
        return self.values.shape[-1]

    def columns(self, degrees):
        """How many columns cover this many degrees."""
        return int(round(degrees * self.length / 360.))

    def window(self, width=30, center=0, start=None):
        """A piece of this pattern, with nothing around it.

        On a cylinder in front of this pattern, it is a bar that can
        only be told from the background when one of them moves.

        Parameters
        ----------
        width : float, default=30
            The width of the piece, in degrees.
        center : float, default=0
            The azimuth of its middle on the new cylinder, in degrees.
        start : float, default=None
            The azimuth in this pattern where the piece starts. None
            picks one at random.
        """
        if self.values.ndim != 1:
            raise ValueError("a window is taken from a pattern with one value for each column")
        cols = self.columns(width)
        if cols % 2 == 1:
            cols += 1     # even, so that it is the same on both sides of its middle
        source = self.values if self.sequence is None else self.sequence
        if start is None:
            first = int(np.random.choice(np.arange(self.length - cols)))
        else:
            first = self.columns(start) % max(len(source) - cols, 1)
        piece = source[first:first + cols]
        middle = self.columns(center)
        where = np.arange(middle - cols // 2, middle + cols // 2) % self.length
        values = np.zeros(self.length, dtype='uint8')
        alpha = np.zeros(self.length, dtype='uint8')
        if self.sequence is None:
            values[where] = piece
        else:
            values[where] = np.where(piece == 1, 255, 0)
        alpha[where] = 255
        return Pattern(values, alpha, kept=np.array(piece))

    def rgba(self, rows=4, color=None):
        """The image for the cylinder: rows by columns by 4. color is
        how much of the red, the green and the blue to use, each from
        0 to 1: (0, 0, 1) keeps the pattern in the blue alone."""
        values = self.values
        if values.ndim == 1:
            values = np.repeat(values[None], rows, axis=0)
        img = np.zeros(values.shape + (4,), dtype='uint8')
        img[..., :3] = values[..., None]
        if color is not None:
            img[..., :3] = np.round(img[..., :3] * as_color(color)).astype('uint8')
        if self.alpha is None:
            img[..., 3] = 255
        else:
            img[..., 3] = self.alpha if self.alpha.ndim == 2 else self.alpha[None]
        return img


COLORS = {'white': (1., 1., 1.), 'red': (1., 0., 0.), 'green': (0., 1., 0.), 'blue': (0., 0., 1.),
          'cyan': (0., 1., 1.), 'magenta': (1., 0., 1.), 'yellow': (1., 1., 0.), 'black': (0., 0., 0.)}


def as_color(color):
    """A colour as three numbers from 0 to 1: red, green and blue. It
    is given as those three, as one number for a gray, or as a name
    (white, red, green, blue, cyan, magenta, yellow, black)."""
    if isinstance(color, str):
        if color not in COLORS:
            raise ValueError(f"there is no colour called {color}. There is {', '.join(COLORS)}")
        return np.array(COLORS[color])
    out = np.asarray(color, dtype=float).ravel()
    if out.size == 1:
        out = np.repeat(out, 3)
    if out.size != 3 or out.min() < 0 or out.max() > 1:
        raise ValueError(f"a colour is three numbers from 0 to 1, one number or a name, and not {color!r}")
    return out


def blurred(img, std):
    """A picture blurred by a gaussian of this many columns, around
    the fly and back to where it starts, and stretched again from its
    darkest value up. This is blur_image of a Quad_image, which is
    how magnocube did it, so that a blur here is the blur of the
    recordings: an edge keeps its black, and its white comes down a
    little as the blur widens (253 of 255 at 1 column of 256, 245 at
    4 and 213 at 16). The one difference is the lightest value of
    all, which that function turns black."""
    if not std > 0:
        return img
    from scipy import ndimage
    parts = []
    for channel in img.astype(float).transpose(2, 0, 1):
        mean = channel.mean()
        parts.append(ndimage.gaussian_filter(channel - mean, std, mode='wrap') + mean)
    vals = np.round(np.array(parts).transpose(1, 2, 0)).astype('uint8')
    low, high = img[..., :3].min(), img[..., :3].max()
    look_up = np.zeros(256, dtype='uint8')
    look_up[vals.min():vals.max()] = np.round(np.linspace(low, high, int(vals.max()) - int(vals.min()))).astype('uint8')
    look_up[vals.max():] = high
    out = vals.copy()
    out[..., :3] = look_up[vals[..., :3]]
    return out


def faded(img, contrast):
    """A picture at this contrast: 1 as it is, 0 an even gray. As in
    magnocube (set_contrast of a Quad_image), how solid it is goes down
    with it, so that at a low contrast some of what is behind shows."""
    if contrast == 1:
        return img
    low = 255 * (1 - float(contrast)) / 2
    look_up = np.linspace(low, 255 - low, 256).astype('uint8')
    return look_up[img]


def pattern(values, alpha=None):
    """A pattern from your own array: a value from 0 to 255 for each
    column around the fly, or rows of them, bottom row first."""
    values = np.asarray(values)
    return Pattern(values, alpha, kept=values if values.ndim == 1 else None)


@pattern_kind
def random_stripes(length=512, sequence=None):
    """Light and dark stripes in a random order (an m-sequence).

    Parameters
    ----------
    length : int, default=512
        The number of stripes around the fly.
    sequence : int, default=None
        Which m-sequence. None picks one at random.
    """
    import holocore.tools as tools
    order = int(np.ceil(np.log2(length)))
    if sequence is None:
        sequence = np.random.randint(100)
    seq = tools.mseq(2, order, whichSeq=sequence)[:length]
    values = np.zeros(length, dtype='uint8')
    # an m-sequence is one short of a power of 2: the first column stays dark
    values[length - len(seq):][seq == 1] = 255
    out = Pattern(values, kept=seq)
    out.sequence = seq
    return out


@pattern_kind
def grating(period=30, low=0, high=255, kind='square', phase=0, length=720, profile=None):
    """Stripes that repeat.

    Parameters
    ----------
    period : float, default=30
        The width of one dark and one light stripe together, in
        degrees. 360 should be a whole number of them.
    low, high : float, default=0, 255
        The darkest and the lightest value.
    kind : 'square' or 'sine'
        Stripes with sharp sides, or a brightness that rises and
        falls as a sine. In a description this is "profile".
    phase : float, default=0
        Where the pattern starts, in degrees.
    length : int, default=720
        The number of columns around the fly.
    profile : 'square' or 'sine', default=None
        Stripes with sharp sides, or a brightness that rises and
        falls as a sine. (The same as kind, under another name: in a
        description "kind" says that the pattern is a grating.)
    """
    kind = kind if profile is None else profile
    angles = np.arange(length) * 360. / length
    if kind == 'sine':
        values = (low + high) / 2. + (high - low) / 2. * np.sin(2 * np.pi * (angles - phase) / period)
    elif kind == 'square':
        values = np.where(((angles - phase) % period) < period / 2., high, low)
    else:
        raise ValueError(f"a grating is 'square' or 'sine', not {kind!r}")
    return Pattern(values, kept=np.asarray(values, dtype=float))


@pattern_kind
def bar(width=30, value=0, center=0, around=None, length=720):
    """One bar.

    Parameters
    ----------
    width : float, default=30
        Its width in degrees.
    value : float, default=0
        Its brightness, from 0 to 255.
    center : float, default=0
        The azimuth of its middle, in degrees.
    around : float, default=None
        The brightness of the rest of the cylinder. None for nothing
        there, so that a cylinder behind it shows.
    length : int, default=720
        The number of columns around the fly.
    """
    angles = np.arange(length) * 360. / length
    inside = np.abs((angles - center + 180.) % 360. - 180.) <= width / 2.
    values = np.where(inside, value, 0 if around is None else around)
    alpha = np.where(inside, 255, 0) if around is None else None
    return Pattern(values, alpha, kept=np.asarray(values, dtype=float))


@pattern_kind
def edge(polarity='off', at=180., low=0, high=255, length=256):
    """One sharp edge, and a ramp all the way around from its one
    side to its other: the only place where the brightness jumps.

    Parameters
    ----------
    polarity : 'off' or 'on', default='off'
        'off': going to the right, the brightness rises all the way
        around and falls from high to low at the edge. 'on' is its
        mirror image: it rises at the edge and falls all the way
        around. Moving to the right, an off edge darkens what it
        passes and an on edge lightens it.
    at : float, default=180
        The azimuth of the edge, in degrees.
    low, high : float, default=0, 255
        The darkest and the lightest value.
    length : int, default=256
        The number of columns around the fly.
    """
    if polarity not in ('on', 'off'):
        raise ValueError(f"an edge is 'on' or 'off', not {polarity!r}")
    values = np.roll(np.linspace(low, high, int(length)), int(round(at * length / 360.)))
    if polarity == 'on':
        values = values[::-1]
    return Pattern(values, kept=np.asarray(values, dtype=float))


@pattern_kind
def uniform(value=128):
    """The same brightness all around.

    Parameters
    ----------
    value : float, default=128
        Its brightness, from 0 to 255.
    """
    return Pattern(np.full(8, value), kept=np.array([value], dtype=float))


@pattern_kind
def mask(value=0, center=180., std=30., length=720):
    """One brightness all around but for a window with soft sides,
    through which a cylinder behind it shows.

    Parameters
    ----------
    value : float, default=0
        Its brightness, from 0 to 255.
    center : float, default=180
        The azimuth of the middle of the window, in degrees.
    std : float, default=30
        The window is clear in its middle and fills in to the sides
        as a gaussian with this standard deviation, in degrees: it is
        half clear 1.18 times this from its middle.
    length : int, default=720
        The number of columns around the fly.
    """
    if not std > 0:
        raise ValueError("the std of a mask is more than 0")
    angles = np.arange(length) * 360. / length
    away = (angles - center + 180.) % 360. - 180.
    alpha = np.round(255 * (1 - np.exp(-away ** 2 / (2. * std ** 2))))
    return Pattern(np.full(int(length), value), alpha, kept=np.array([value, center, std], dtype=float))


@pattern_kind
def image(fn, length=None, mirror=False, index=0):
    """A picture file, in grays, wrapped around the fly.

    Parameters
    ----------
    fn : str
        The file. A name that is not a whole path is looked for next
        to the experiment script, and then in the folder that the
        program was started in. With a * in it (natural_images/*.jpg)
        it stands for the files of that pattern in the order of their
        names, of which `index` picks one.
    length : int or 'power of 2', default=None
        The number of columns to bring it to. None keeps its own, and
        'power of 2' brings it to the next power of 2.
    mirror : bool, default=False
        Left and right swapped.
    index : int, default=0
        Which of the files, counted from 0, if fn has a * in it.
    """
    from PIL import Image
    fn = picture_file(fn, index)
    img = Image.open(fn).convert('L')
    if length == 'power of 2':
        length = 2 ** int(np.ceil(np.log2(img.width)))
    if length is not None:
        img = img.resize((int(length), int(round(img.height * length / img.width))))
    # the first row of a picture is its top, and of a pattern its bottom
    values = np.array(img)[::-1]
    return Pattern(values[:, ::-1] if mirror else values)


def picture_file(fn, index=0):
    """The file that a pattern of the kind image names (see image)."""
    import glob
    folders = ['']
    if not os.path.isabs(fn):
        # next to the script, where the program is now, and where it was started (the
        # scheduler moves to the folder of the experiments while it loads them)
        hc = sys.modules.get('holocore.hc')
        started = getattr(getattr(hc, 'scheduler', None), 'start_dir', None)
        folders = [os.path.dirname(calling_script()), os.getcwd()] + ([started] if started else [])
        folders = [folder for num, folder in enumerate(folders)
                   if os.path.normcase(folder) not in [os.path.normcase(other) for other in folders[:num]]]
    for folder in folders:
        full = os.path.join(folder, fn)
        if glob.has_magic(full):
            found = sorted(glob.glob(full))
            if found:
                if not 0 <= int(index) < len(found):
                    raise ValueError(f"{fn} is {len(found)} files, so the index is from 0 to {len(found) - 1}")
                return found[int(index)]
        elif os.path.exists(full):
            return full
    raise FileNotFoundError(f"there is no picture {fn}"
                            + ('' if os.path.isabs(fn) else f" next to the script ({folders[0]})"
                               + ''.join(f" or in {folder}" for folder in folders[1:])))


# ------------------------------------------------------- places and jitter
def two(values, what):
    """A range, as two numbers from low to high."""
    try:
        low, high = [float(val) for val in values]
    except (TypeError, ValueError):
        raise ValueError(f"{what} takes two numbers, from and to, and not {values!r}") from None
    if high < low:
        raise ValueError(f"{what} goes from the lower number to the higher one, and not from {low:g} to {high:g}")
    return low, high


def hex_lattice(spacing=16., azimuth=(-180., 180.), elevation=None, margin=0., on='sphere'):
    """Places for a spot: the nodes of a lattice of triangles, so that
    each node has six neighbours at the same distance. It gives a
    list of (azimuth, elevation) pairs, in degrees to the right of
    straight ahead and degrees up, row by row from the bottom.

    Parameters
    ----------
    spacing : float, default=16
        Degrees from a node to its nearest neighbours.
    azimuth : 2 numbers, default=(-180, 180)
        From how far left to how far right of straight ahead, in
        degrees. A range of 360 goes all the way around.
    elevation : 2 numbers, default=None
        From how low to how high, in degrees. None for all that the
        walls show.
    margin : float, default=0
        Keep this far from the ends of those ranges. Half the size of
        the spot plus its jitter keeps all of the spot inside.
    on : 'sphere' or 'angles', default='sphere'
        'sphere': the spacing is in degrees as the fly sees them, so a
        higher row has its nodes further apart in azimuth. 'angles':
        the spacing is in degrees of azimuth in every row, so the
        nodes of a higher row are closer together for the fly.
    """
    spacing, margin = float(spacing), float(margin)
    if not spacing > 0:
        raise ValueError("the spacing of a lattice is more than 0")
    if on not in ('sphere', 'angles'):
        raise ValueError("on is 'sphere' or 'angles'")
    left, right = two(azimuth, 'azimuth')
    around = right - left >= 360 - 1e-9
    bottom, top = (np.degrees(BOTTOM), np.degrees(TOP)) if elevation is None else two(elevation, 'elevation')
    bottom, top = bottom + margin, top - margin
    if not around:
        left, right = left + margin, right - margin
    if top < bottom or right < left:
        raise ValueError(f"a margin of {margin:g} leaves no room for a lattice")
    if bottom < -90 or top > 90:
        raise ValueError("elevations go from -90 to 90")
    rise = spacing * np.sqrt(3) / 2
    rows = int(np.floor((top - bottom) / rise + 1e-9)) + 1
    first = (bottom + top) / 2 - (rows - 1) * rise / 2
    middle = (left + right) / 2
    places = []
    for row in range(rows):
        height = first + row * rise
        step = spacing
        if on == 'sphere':
            # two points of this elevation that the fly sees `spacing` apart
            part = np.sin(np.radians(spacing) / 2) / max(np.cos(np.radians(height)), 1e-9)
            step = 360. if part >= 1 else np.degrees(2 * np.arcsin(part))
        # every other row is half a step along, counted from the middle row
        shift = .5 * ((row - rows // 2) % 2)
        if around:
            num = max(int(round(360 / step)), 1)
            nums = np.arange(num) - num // 2
            step = 360. / num
        else:
            nums = np.arange(int(np.ceil((left - middle) / step - shift - 1e-9)),
                             int(np.floor((right - middle) / step - shift + 1e-9)) + 1)
        for num in nums:
            places.append((round(float(middle + (num + shift) * step), 4), round(float(height), 4)))
    return places


def nearest(places):
    """How far each place is from its nearest neighbour, in degrees as
    the fly sees them: to check a lattice."""
    az, el = np.radians(np.asarray(places, dtype=float)).T
    points = np.array([np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)]).T
    angles = np.degrees(np.arccos(np.clip(points @ points.T, -1, 1)))
    np.fill_diagonal(angles, np.inf)
    return angles.min(axis=1)


class Jitter():
    """Random steps about a place: the value of an m-sequence for
    each frame, to the right (across) and up, each from -1 to 1. See
    jitter. path(freq) gives the degrees that they stand for."""

    def __init__(self, across, up, params):
        self.across = np.asarray(across, dtype=float)
        self.up = np.asarray(up, dtype=float)
        self.params = dict(params)
        self.frames = len(self.across)

    def path(self, freq=120.):
        """How far the spot is from its place on each frame: degrees
        to the right and degrees up, as two arrays."""
        if self.params['sets'] == 'velocity':
            # the sequence is the velocity, so the place is its sum. The
            # sum of an m-sequence stays close to where it starts; it is
            # put so that it goes as far to one side as to the other
            out = []
            for steps in (self.across, self.up):
                walk = np.cumsum(steps) * self.params['speed'] / freq
                out.append(walk - (walk.max() + walk.min()) / 2)
            return out[0], out[1]
        return self.across * self.params['amplitude'], self.up * self.params['amplitude']

    def reach(self, freq=120.):
        """The furthest that it takes the spot from its place, in
        degrees to the side and degrees up or down."""
        across, up = self.path(freq)
        return float(np.abs(across).max()), float(np.abs(up).max())


def jitter(amplitude=4., hold=1, power=9, levels=2, which=0, axes='both', sets='position', speed=60., shift=0):
    """Random steps about a place, from an m-sequence: for the jitter
    of a motion. One round of it takes frames = (levels ** power - 1)
    * hold frames, and a test with duration='jitter' lasts that long.

    Parameters
    ----------
    amplitude : float, default=4
        For 'position': how far a step is from the place, in degrees
        as the fly sees them.
    hold : int, default=1
        The number of frames that each step lasts.
    power : int, default=9
        The sequence has levels ** power - 1 steps: 511 with 2 levels
        and a power of 9.
    levels : int, default=2
        2: every step is to one side or to the other. 3: or at the
        place itself.
    which : int, default=0
        Which of the sequences of that length, as there are several.
    axes : 'both', 'azimuth' or 'elevation', default='both'
        'both': left and right, and up and down. The two follow the
        same sequence, a quarter of its length apart, so that neither
        tells where the other is.
    sets : 'position' or 'velocity', default='position'
        What the sequence gives. 'position': each step puts the spot
        to one side of its place or to the other, so it jumps.
        'velocity': on each step the spot moves one way or the other
        at `speed`, so it wanders about its place without a jump. The
        sum of an m-sequence stays close to where it starts: over 511
        steps it spans about 25 of them.
    speed : float, default=60
        For 'velocity': degrees a second along each axis. With both
        axes and 2 levels the spot always moves along a diagonal, at
        1.4 times this; with 3 levels it also moves along one axis,
        or stands still.
    shift : int, default=0
        The sequence starts this many steps on (see mseq_steps).
    """
    hold, power, levels, which = int(hold), int(power), int(levels), int(which)
    if levels not in (2, 3):
        raise ValueError("a jitter has 2 or 3 levels")
    if hold < 1:
        raise ValueError("a step of a jitter lasts 1 frame or more")
    if axes not in ('both', 'azimuth', 'elevation'):
        raise ValueError("axes is 'both', 'azimuth' or 'elevation'")
    if sets not in ('position', 'velocity'):
        raise ValueError("sets is 'position' or 'velocity'")
    try:
        steps = mseq_steps(levels, power, which, shift)
    except ValueError:
        raise ValueError(f"there is no m-sequence with {levels} levels and a power of {power}") from None
    still = np.zeros(len(steps))
    across = steps if axes in ('both', 'azimuth') else still
    up = (np.roll(steps, len(steps) // 4) if axes == 'both' else steps) if axes != 'azimuth' else still
    return Jitter(np.repeat(across, hold), np.repeat(up, hold),
                  {'amplitude': float(amplitude), 'hold': hold, 'power': power, 'levels': levels,
                   'which': which, 'axes': axes, 'sets': sets, 'speed': float(speed),
                   **({'shift': int(shift)} if shift else {})})


def mseq_steps(levels, power, which=0, shift=0):
    """An m-sequence as steps: each -1 or 1 (or 0, with 3 levels).
    shift starts it that many steps on: the scripts of magnocube
    took tools.mseq as it is, which is a shift of 1."""
    import contextlib
    import io
    from holocore import tools
    try:
        # the function prints as it goes
        with contextlib.redirect_stdout(io.StringIO()):
            steps = np.asarray(tools.mseq(int(levels), int(power), shift=int(shift), whichSeq=int(which) + 1),
                               dtype=float).ravel()
    except Exception:
        steps = np.array([])
    if len(steps) != int(levels) ** int(power) - 1 or not np.any(steps):
        raise ValueError(f"there is no m-sequence number {which} with {levels} levels and a power of {power}")
    return steps


WAVES = ('sine', 'triangle', 'sweep', 'sawtooth', 'step', 'steps', 'walk', 'dip')


class Wave():
    """A motion (or a contrast) that is worked out for each frame of
    a test, once the frame rate and the length of the test are known.
    See wave. values(freq, count) gives it for `count` frames."""

    def __init__(self, params):
        self.params = dict(params)

    def cycle(self, freq):
        """The frames of one round of it, for a test without an end."""
        par = self.params
        if par['delay']:
            raise ValueError("a test without an end cannot have a wave with a delay")
        if par['kind'] in ('sine', 'triangle', 'sweep', 'sawtooth'):
            return max(int(round(freq / par['frequency'])), 1)
        if par['kind'] in ('steps', 'walk') and par['power']:
            return (2 ** par['power'] - 1) * par['hold']
        raise ValueError(f"a test without an end cannot have the wave {par['kind']!r}"
                         + (": give its power" if par['kind'] in ('steps', 'walk') else ''))

    def steps(self, freq, count):
        """For 'steps' and 'walk': the step of each frame, -1 or 1,
        and 0 before the delay is over."""
        par = self.params
        if par['kind'] not in ('steps', 'walk'):
            raise ValueError(f"the wave {par['kind']!r} has no steps: 'steps' and 'walk' have")
        if not np.isfinite(count):
            count = self.cycle(freq)
        count = int(count)
        first = min(int(round(par['delay'] * freq)), count)
        live = count - first
        power = par['power'] or max(int(np.ceil(np.log2(live / par['hold'] + 1))), 2)
        seq = np.repeat(mseq_steps(2, power, par['which'], par.get('shift', 0)), par['hold'])
        out = np.zeros(count)
        out[first:] = seq[np.arange(live) % len(seq)]
        return out

    def values(self, freq, count):
        """Its value on each of `count` frames, the first at time 0."""
        par = self.params
        kind, size = par['kind'], par['amplitude']
        if not np.isfinite(count):
            count = self.cycle(freq)
        count = int(count)
        time = np.arange(count) / float(freq) - par['delay']
        live = time >= 0
        time = np.where(live, time, 0.)
        turns = par['frequency'] * time + par['phase'] / 360.     # cycles since it started
        rest = 0.
        if kind == 'sine':
            out = size * np.sin(2 * np.pi * turns)
        elif kind == 'triangle':
            out = size * 2 / np.pi * np.arcsin(np.sin(2 * np.pi * turns))
        elif kind == 'sweep':
            out = size * (1 - np.abs(2 * (turns % 1.) - 1))
        elif kind == 'sawtooth':
            out = size * (2 * (turns % 1.) - 1) * (1 if par['rising'] else -1)
        elif kind == 'step':
            out = np.full(count, float(size))
        elif kind in ('steps', 'walk'):
            out = np.cumsum(self.steps(freq, count))
            if kind == 'walk':
                # as far as the amplitude at its furthest
                out = out * size / max(np.abs(out).max(), 1.)
            else:
                out = out * size
        else:
            # down over `ramp` seconds, low for `pause`, and up again
            ramp, pause = max(par['ramp'], 1e-9), par['pause']
            down = np.clip(time / ramp, 0, 1)
            up = np.clip((time - ramp - pause) / ramp, 0, 1)
            out = 1 - size * (down - up)
            rest = 1.
        return np.where(live, out, rest)


def wave(kind='sine', amplitude=15., frequency=1., delay=0., phase=0., rising=True,
         hold=1, power=None, which=0, ramp=1., pause=0., shift=0):
    """A motion that repeats or wanders, for the wave of a motion (it
    is added to the angle of the stimulus, in degrees), or a contrast
    that dips, for the contrast of a motion.

    Parameters
    ----------
    kind : 'sine', 'triangle', 'sweep', 'sawtooth', 'step', 'steps', 'walk' or 'dip'
        'sine' and 'triangle' go from 0 up to the amplitude, down to
        minus the amplitude and back. 'sweep' goes from 0 to the
        amplitude and back to 0, at an even speed. 'sawtooth' goes
        from minus the amplitude to the amplitude and jumps back.
        'step' is the amplitude, from the delay on. 'steps' takes a
        step of the amplitude on every frame, to one side or the
        other as an m-sequence says: a velocity that is white noise.
        'walk' is the same, brought to reach as far as the amplitude.
        'dip' is for a contrast: 1, down to 1 less the amplitude over
        `ramp` seconds, there for `pause` seconds, and up again.
    amplitude : float, default=15
        In degrees (for 'dip': how much of the contrast goes).
    frequency : float, default=1
        Rounds a second, for the kinds that repeat.
    delay : float, default=0
        It starts this many seconds into the test, and is 0 until then.
    phase : float, default=0
        Where in its round it starts, in degrees of a round of 360.
    rising : bool, default=True
        For 'sawtooth': whether it rises and jumps down, or falls and
        jumps up.
    hold : int, default=1
        For 'steps' and 'walk': the number of frames that a step lasts.
    power : int, default=None
        For 'steps' and 'walk': the m-sequence has 2 ** power - 1
        steps. None for the shortest that fills the test.
    which : int, default=0
        Which of the sequences of that length.
    ramp, pause : float, default=1, 0
        For 'dip', in seconds.
    shift : int, default=0
        For 'steps' and 'walk': the m-sequence starts this many steps
        on.
    """
    if kind not in WAVES:
        raise ValueError(f"there is no wave of the kind {kind!r}. There is {', '.join(WAVES)}")
    if kind in ('sine', 'triangle', 'sweep', 'sawtooth') and not frequency > 0:
        raise ValueError("the frequency of a wave is more than 0")
    if int(hold) < 1:
        raise ValueError("a step of a wave lasts 1 frame or more")
    if delay < 0:
        raise ValueError("the delay of a wave is 0 or more")
    return Wave({'kind': kind, 'amplitude': float(amplitude), 'frequency': float(frequency),
                 'delay': float(delay), 'phase': float(phase), 'rising': bool(rising), 'hold': int(hold),
                 'power': None if power is None else int(power), 'which': int(which),
                 'ramp': float(ramp), 'pause': float(pause), **({'shift': int(shift)} if shift else {})})


def as_wave(value):
    """What a motion says about its wave, as a Wave or None."""
    if value is None or isinstance(value, Wave):
        return value
    if isinstance(value, dict):
        return wave(**value)
    raise ValueError(f"give a wave(...), not {value!r}")


class Sequence():
    """Light and dark by the frame, for a reference light or for the
    background of a test. See sequence. values(freq, count) gives a
    level from 0 to 1 for each of `count` frames."""

    def __init__(self, params):
        self.params = dict(params)

    def frames(self, freq):
        """The frames of one round of it."""
        par = self.params
        if par['kind'] == 'mseq':
            return (2 ** par['power'] - 1) * par['hold']
        return max(int(round(freq / par['frequency'])), 1)

    def values(self, freq, count):
        par = self.params
        if not np.isfinite(count):
            count = self.frames(freq)
        frames = np.arange(int(count))
        if par['kind'] == 'mseq':
            seq = np.repeat(mseq_steps(2, par['power'], par['which'], par.get('shift', 0)), par['hold'])
            lit = seq[frames % len(seq)] == 1
        else:
            lit = (par['frequency'] * frames / float(freq)) % 1. < .5
        return np.where(lit, par['high'], par['low']).astype(float)


def sequence(kind='mseq', power=10, hold=1, which=0, frequency=30., low=0., high=1., shift=0):
    """Light and dark by the frame: for the light of a test (the
    reference light, which a photodiode reads) or for its background
    (a flicker of the whole field).

    Parameters
    ----------
    kind : 'mseq' or 'square', default='mseq'
        'mseq': light or dark on each frame as an m-sequence says,
        which is white noise: for the response of a display or of a
        cell to a flicker. 'square': light and dark in turn.
    power : int, default=10
        For 'mseq': it has 2 ** power - 1 frames, 1023 with 10. A
        test with duration='light' lasts one round of it.
    hold : int, default=1
        For 'mseq': the number of frames that each value lasts.
    which : int, default=0
        Which of the sequences of that length.
    frequency : float, default=30
        For 'square': rounds of light and dark a second. Half the
        frame rate is the fastest that a display can show.
    low, high : float, default=0, 1
        The dark and the light level, from 0 to 1.
    shift : int, default=0
        For 'mseq': it starts this many frames on.
    """
    if kind not in ('mseq', 'square'):
        raise ValueError(f"a sequence is 'mseq' or 'square', not {kind!r}")
    if kind == 'mseq':
        mseq_steps(2, power, which, shift)
    elif not frequency > 0:
        raise ValueError("the frequency of a sequence is more than 0")
    if int(hold) < 1:
        raise ValueError("a value of a sequence lasts 1 frame or more")
    return Sequence({'kind': kind, 'power': int(power), 'hold': int(hold), 'which': int(which),
                     'frequency': float(frequency), 'low': float(low), 'high': float(high),
                     **({'shift': int(shift)} if shift else {})})


def as_sequence(value):
    """A sequence from its arguments, and anything else as it is."""
    if isinstance(value, dict):
        return sequence(**value)
    return value


class Path():
    """Where a spot goes in a test: an azimuth and an elevation for
    each frame, in degrees. See tracks and path. path(freq) gives the
    two arrays."""

    def __init__(self, params, azimuths=None, elevations=None):
        self.params = dict(params)
        self.azimuths, self.elevations = azimuths, elevations

    def path(self, freq=120.):
        par = self.params
        if par['kind'] == 'given':
            return self.azimuths, self.elevations
        count = par.get('frames') or max(int(round(abs(par['width'] / par['speed']) * freq)), par['segments'])
        azimuths = par['center'][0] + np.linspace(-par['width'] / 2., par['width'] / 2., count)
        if par['speed'] < 0:
            azimuths = azimuths[::-1]
        heights = par['center'][1] + (np.linspace(-par['height'] / 2., par['height'] / 2., par['tracks'])
                                      if par['tracks'] > 1 else np.zeros(1))
        part = np.minimum(np.arange(count) * par['segments'] // count, par['segments'] - 1)
        return azimuths, heights[np.array(par['order'])[part]]

    def frames(self, freq=120.):
        return len(self.path(freq)[0])


def path(azimuths, elevations=0.):
    """A path of your own for a spot: its azimuth (degrees to the
    right) and its elevation (degrees up) on each frame. One number
    for either keeps it there. It starts over when it runs out."""
    azimuths = np.atleast_1d(np.asarray(azimuths, dtype=float))
    elevations = np.atleast_1d(np.asarray(elevations, dtype=float))
    count = max(len(azimuths), len(elevations))
    if len(azimuths) not in (1, count) or len(elevations) not in (1, count):
        raise ValueError("a path has as many azimuths as elevations, or one number for either")
    if np.abs(elevations).max() > 90:
        raise ValueError("elevations go from -90 to 90")
    return Path({'kind': 'given'}, np.resize(azimuths, count), np.resize(elevations, count))


def tracks(segments=1, first=None, width=60., height=80., tracks=5, center=(55., 0.), speed=200., leap=2,
           reach=None, repeat=True, frames=None):
    """The path of a spot that crosses a patch of the visual field
    from side to side, jumping between level tracks on its way: to
    ask whether a cell that follows a target needs its path to be in
    one piece (facilitation).

    Parameters
    ----------
    segments : int, default=1
        The crossing is cut into this many pieces of the same length,
        each on a track of its own. 1 is one track all the way.
    first : int, default=None
        The track of the first piece, counted from 0 at the bottom.
        None picks one at random.
    width, height : float, default=60, 80
        The size of the patch, in degrees of azimuth and of elevation.
    tracks : int, default=5
        The number of tracks, spread evenly from the bottom of the
        patch to its top.
    center : 2 numbers, default=(55, 0)
        The middle of the patch: degrees to the right of where the
        gain of the spot puts it, and degrees up.
    speed : float, default=200
        Degrees of azimuth a second. A negative speed crosses from
        right to left.
    leap : int, default=2
        A jump is to a track at least this many tracks away, picked
        at random.
    reach : int, default=None
        And at most this many tracks away. None for any.
    repeat : bool, default=True
        Whether a track can come twice in one crossing.
    frames : int, default=None
        The crossing takes this many frames, whatever the frame rate
        of the display, and the speed only says which way it goes.
        None for as many as the speed makes it.
    """
    segments, count, leap = int(segments), int(tracks), int(leap)
    if frames is not None and int(frames) < segments:
        raise ValueError("tracks needs a frame or more for each segment")
    if segments < 1 or count < 1:
        raise ValueError("tracks needs 1 segment and 1 track or more")
    if not speed or not width > 0:
        raise ValueError("tracks needs a speed and a width")
    if first is not None and not 0 <= int(first) < count:
        raise ValueError(f"the first track is from 0 to {count - 1}")
    order = [int(np.random.randint(count)) if first is None else int(first)]
    while len(order) < segments:
        options = [track for track in range(count) if abs(track - order[-1]) >= leap
                   and (reach is None or abs(track - order[-1]) <= int(reach))
                   and (repeat or track not in order)]
        if not options:
            raise ValueError(f"with {count} tracks there is none to jump to from track {order[-1]} "
                             f"(the tracks so far: {order}). Try fewer segments, or another leap or reach")
        order.append(int(np.random.choice(options)))
    center = two_numbers(center, 'the center of tracks')
    if abs(center[1]) + height / 2. > 90:
        raise ValueError("elevations go from -90 to 90")
    return Path({'kind': 'tracks', 'segments': segments, 'width': float(width), 'height': float(height),
                 'tracks': count, 'center': center, 'speed': float(speed), 'leap': leap, 'order': order,
                 **({} if reach is None else {'reach': int(reach)}), **({} if repeat else {'repeat': False}),
                 **({} if frames is None else {'frames': int(frames)})})


def two_numbers(values, what):
    try:
        first, second = [float(val) for val in values]
    except (TypeError, ValueError):
        raise ValueError(f"{what} is two numbers, and not {values!r}") from None
    return [first, second]


def as_path(value):
    """What a motion says about its path, as a Path or None."""
    if value is None or isinstance(value, Path):
        return value
    if isinstance(value, dict):
        value = dict(value)
        kind = value.pop('kind', 'tracks')
        if kind != 'tracks':
            raise ValueError(f"there is a path of the kind 'tracks', and no {kind!r}")
        return tracks(**value)
    raise ValueError(f"give tracks(...) or path(...), not {value!r}")


def as_jitter(value):
    """What a motion says about its jitter, as a Jitter or None."""
    if value is None or isinstance(value, Jitter):
        return value
    if isinstance(value, dict):
        return jitter(**value)
    raise ValueError(f"give a jitter(...), not {value!r}")


class Subspace():
    """A random sequence of gratings from a finite set. See subspace.

    images : array (n, 3)
        The set: for each grating its spatial frequency in cycles a
        degree, its orientation in degrees (the way across its
        stripes: 0 for upright stripes, 90 for level ones) and its
        phase in degrees.
    order : array of int
        The image of each step, in the order that they are shown.
    hold : int
        The number of frames that a step lasts.
    frames : int
        The frames of the whole sequence.
    """

    def __init__(self, images, order, params):
        self.images = np.asarray(images, dtype=float).reshape(-1, 3)
        self.order = np.asarray(order, dtype=int)
        self.params = dict(params)
        self.hold = int(params['hold'])
        self.frames = len(self.order) * self.hold

    def of_frames(self):
        """The image of every frame."""
        return np.repeat(self.order, self.hold)


def subspace_images(window=30., highest=.2, phases=4, frequencies=None, orientations=8):
    """The set of gratings of a subspace (see subspace): an array with
    a row for each, of its cycles a degree, its orientation and its
    phase in degrees, sorted by these."""
    phases = int(phases)
    if phases < 1:
        raise ValueError("a subspace has 1 phase or more (4 for the sine and the cosine with both signs)")
    pairs = []
    if frequencies is None:
        window, highest = float(window), float(highest)
        if not window > 0 or not highest > 0:
            raise ValueError("the window and the highest frequency of a subspace are above 0")
        reach = highest * window
        if reach < 1:
            raise ValueError(f"no grating fits: the lowest frequency of a window of {window:g} degrees is "
                             f"{1 / window:g} cycles a degree, above the highest of {highest:g}")
        if reach > 60:
            raise ValueError(f"a window of {window:g} degrees up to {highest:g} cycles a degree is more than "
                             f"{int(np.pi * reach ** 2 / 2)} gratings: take a smaller window or a lower frequency")
        most = int(np.floor(reach + 1e-9))
        # one of each pair of opposite points of the grid: the upper half, and the right of the axis
        for across in range(-most, most + 1):
            for up in range(0, most + 1):
                if (up > 0 or across > 0) and across ** 2 + up ** 2 <= reach ** 2 + 1e-9:
                    pairs.append((np.hypot(across, up) / window, np.degrees(np.arctan2(up, across)) % 180.))
    else:
        values = [float(val) for val in np.atleast_1d(frequencies)]
        orientations = int(orientations)
        if not values or min(values) <= 0:
            raise ValueError("the frequencies of a subspace are cycles a degree, each above 0")
        if orientations < 1:
            raise ValueError("a subspace has 1 orientation or more")
        pairs = [(freq, 180. * num / orientations) for freq in values for num in range(orientations)]
    images = [(round(freq, 9), round(turn, 6), 360. * num / phases) for freq, turn in pairs for num in range(phases)]
    return np.array(sorted(set(images)), dtype=float)


def subspace(window=30., highest=.2, phases=4, hold=2, repeats=10, seed=0, frequencies=None, orientations=8):
    """A random sequence of gratings for a sphere, to map receptive
    fields in space and time by reverse correlation (the subspace
    method of Ringach, Sapiro and Shapley, 1997). Every few frames
    the sphere shows another grating of a finite set, and a test with
    duration='subspace' lasts once through the sequence.

    The set is the gratings whose stripes fit a whole number of times
    into a square window, up to a highest frequency: a square grid of
    frequencies, with steps of 1 / window cycles a degree. Over the
    window these are at right angles to each other, as the sines and
    cosines of a Fourier series are, so the receptive field is the sum
    of the gratings, each times the mean response that follows it. The
    orientation and the frequency of each follow from its place on
    the grid. With `frequencies` the set is those frequencies at
    evenly spaced orientations instead, for the tuning and its course
    in time: that set is not at right angles.

    Each round shows every grating once, in a new random order, so all
    are shown the same number of times.

    Parameters
    ----------
    window : float, default=30
        The width of the window, in degrees: wider than the largest
        receptive field with its surround. The frequencies are whole
        multiples of 1 / window.
    highest : float, default=0.2
        The highest spatial frequency, in cycles a degree.
    phases : int, default=4
        How many phases each grating is shown at, evenly spaced. With
        4 there is a sine and a cosine, each with both signs.
    hold : int, default=2
        The number of frames that each grating lasts.
    repeats : int, default=10
        How many times every grating is shown in the sequence.
    seed : int, default=0
        The random order comes from this number: the same seed gives
        the same sequence, and another seed another one.
    frequencies : list of float, default=None
        In place of the grid: these spatial frequencies, in cycles a
        degree, each at `orientations` orientations.
    orientations : int, default=8
        With frequencies: how many orientations, evenly spaced over
        180 degrees.
    """
    hold, repeats, seed = int(hold), int(repeats), int(seed)
    if hold < 1:
        raise ValueError("a grating of a subspace lasts 1 frame or more")
    if repeats < 1:
        raise ValueError("a subspace shows every grating once or more")
    images = subspace_images(window, highest, phases, frequencies, orientations)
    if len(images) * repeats > 500000:
        raise ValueError(f"{len(images)} gratings, each {repeats} times, is more than 500000 in one test: "
                         f"take fewer repeats, and more tests with other seeds")
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(len(images)) for _ in range(repeats)])
    params = {'window': float(window), 'highest': float(highest), 'phases': int(phases), 'hold': hold,
              'repeats': repeats, 'seed': seed}
    if frequencies is not None:
        params.update(frequencies=[float(val) for val in np.atleast_1d(frequencies)], orientations=int(orientations))
    return Subspace(images, order, params)


def grating_on_sphere(frequency, orientation, phase, azimuth, elevation):
    """What a sphere of gratings shows in a direction, as the page
    draws it: from -1 (its darkest) to 1 (its lightest). For working
    out a receptive field from the gratings that were shown.

    Parameters
    ----------
    frequency : float or array
        The spatial frequency, in cycles a degree.
    orientation, phase : float or array
        In degrees, as in the set of a subspace.
    azimuth, elevation : float or array
        The direction, in degrees to the right and up from the middle
        of the sphere (where its test puts it).

    Returns
    -------
    array
        With the shape that these make together (numpy broadcasting).
    """
    turn, rise, way = np.radians(azimuth), np.radians(elevation), np.radians(orientation)
    # the direction, to the right and up, and the angle from the circle that lies across the stripes
    right, up = np.sin(turn) * np.cos(rise), np.sin(rise)
    across = np.degrees(np.arcsin(np.clip(right * np.cos(way) + up * np.sin(way), -1., 1.)))
    return np.sin(2 * np.pi * np.asarray(frequency) * across + np.radians(phase))


def as_subspace(value):
    """What a motion says about its subspace, as a Subspace or None."""
    if value is None or isinstance(value, Subspace):
        return value
    if isinstance(value, dict):
        return subspace(**value)
    raise ValueError(f"give a subspace(...), not {value!r}")


def place_path(azimuth, elevation, steps=None, freq=120.):
    """Where a spot is on each frame of its jitter: its azimuths and
    its elevations in degrees, as two arrays. The steps are taken as
    the fly sees them, so a step to the side is as large high up as it
    is at the horizon. freq is the number of frames a second, which a
    jitter that sets the velocity needs."""
    if steps is None:
        return np.array([float(azimuth)]), np.array([float(elevation)])
    right, up = [np.radians(part) for part in steps.path(freq)]
    height = np.radians(elevation)
    # the direction of the stepped spot if its place were straight
    # ahead (x to the right, y up, z to the back) ...
    x, y, z = np.sin(right) * np.cos(up), np.sin(up), -np.cos(right) * np.cos(up)
    # ... raised to the elevation of the place
    y, z = y * np.cos(height) - z * np.sin(height), y * np.sin(height) + z * np.cos(height)
    return azimuth + np.degrees(np.arctan2(x, -z)), np.degrees(np.arcsin(np.clip(y, -1, 1)))


def wrapped_sum(first, second, num_frames):
    """The sum of two arrays that each start over when they run out."""
    if first is None:
        return second
    if len(second) == 1 or len(first) == 1:
        return first + second
    length = int(num_frames) if np.isfinite(num_frames) else int(np.lcm(len(first), len(second)))
    frames = np.arange(length)
    return first[frames % len(first)] + second[frames % len(second)]


# ----------------------------------------------------------------- motions
def motion(gain=None, velocity=0., start=0., angles=None, thrust=None, relative=True, hidden=False,
           azimuth=0., elevation=0., jitter=None, delay=0., wave=None, slip=None, lift=None, direction=0.,
           pitch=0., roll=0., blur=0., contrast=1., path=None, wingbeat=0., anchor='test', subspace=None):
    """How a stimulus moves in a test.

    Parameters
    ----------
    gain : float, default=None
        How the stimulus follows the fly. CLOSED (-1): it stays where
        it is while the fly turns. OPEN (0): it turns with the fly.
        None for the gain that the stimulus was made with.
    velocity : float, default=0
        It revolves this fast on top of that, in degrees a second.
    start : float or 'random', default=0
        Where it starts from, in degrees from where the gain alone
        would put it. 'random' draws an angle from 0 to 360 for each
        test when the script is loaded; it is stored with the test.
    anchor : 'test', 'experiment' or 'arena', default='test'
        What the stimulus is lined up with when a test starts. 'test':
        with the heading of the fly at that moment, so that every
        test starts with the stimulus in the same place on the eye.
        'experiment': with the heading that the fly had when the
        experiment started, so that a closed loop stimulus is in the
        same place in the room in every test. 'arena': with the
        camera, so that start is an angle in the room (0 is where a
        heading of 0 faces).
    angles : array, default=None
        Any other motion: an angle in degrees for each frame of the
        test, added to the rest. It starts over when it runs out.
    thrust : float, default=None
        For points: how far the fly flies forwards on each frame, so
        the points move past it to the back. This is closed loop
        translation: forwards is where the fly faces on that frame,
        so it steers its way through the points by turning, whatever
        the gain makes of the turn itself (see update_position of a
        VirtualObject in holocore.camera).
    slip, lift : float, default=None
        For points: how far the fly moves to its right and up on each
        frame.
    direction : float, default=0
        For points: the way that the fly travels, in degrees to the
        right of where it faces. It turns the thrust and the slip:
        with 90 a thrust is a flight to the right.
    relative : bool, default=True
        Whether that travel follows the heading of the fly, or keeps
        the direction it had at the start of the test.
    pitch, roll : float, default=0
        For points: the fly pitches up and rolls to its right this
        fast, in degrees a second, about its own axes. These are not
        closed loop: a fly on the tether only turns in yaw.
    delay : float, default=0
        The velocity starts this many seconds into the test.
    wave : wave(...), default=None
        A motion that repeats or wanders, added to the rest: see wave.
    blur : float, default=0
        For a cylinder: its pattern is blurred by a gaussian with a
        standard deviation of this many degrees.
    contrast : float or wave(...), default=1
        For a cylinder: the contrast of its pattern, from 0 to 1, or
        a wave(kind='dip') for one that changes during the test.
    path : tracks(...) or path(...), default=None
        For a spot: where it goes during the test, in place of a
        jitter. Its azimuths and elevations are added to those above.
    wingbeat : float, default=0
        The stimulus is also turned by the wingbeat analyzer: on each
        frame by this many times its left less right signal, in
        degrees to the left (see the device 'wingbeat' for the scale
        of that signal). For a fly on a rigid tether.
    hidden : bool, default=False
        It moves but is not drawn, until a when(...) of the test
        shows it.
    azimuth : float, default=0
        For a spot: its place, in degrees to the right of straight
        ahead of where the gain alone would put it.
    elevation : float, default=0
        For a spot: its place, in degrees up.
    jitter : jitter(...), default=None
        For a spot: random steps about its place.
    subspace : subspace(...), default=None
        For a sphere: another grating every few frames, at random
        from a set, to map receptive fields by reverse correlation.
    """
    if not isinstance(contrast, (Wave, dict)):
        contrast = float(contrast)
        if not 0 <= contrast <= 1:
            raise ValueError("a contrast is from 0 to 1")
    if blur < 0 or delay < 0:
        raise ValueError("a blur and a delay are 0 or more")
    if anchor not in ('test', 'experiment', 'arena'):
        raise ValueError(f"an anchor is 'test', 'experiment' or 'arena', not {anchor!r}")
    if isinstance(start, str):
        if start != 'random':
            raise ValueError(f"a start is a number of degrees or 'random', not {start!r}")
        start = float(np.random.uniform(0., 360.))
    return {'gain': gain, 'velocity': float(velocity), 'start': float(start), 'anchor': anchor,
            'angles': None if angles is None else np.asarray(angles, dtype=float),
            'thrust': thrust, 'relative': bool(relative), 'hidden': bool(hidden),
            'azimuth': float(azimuth), 'elevation': float(elevation), 'jitter': as_jitter(jitter),
            'delay': float(delay), 'wave': as_wave(wave), 'slip': slip, 'lift': lift,
            'direction': float(direction), 'pitch': float(pitch), 'roll': float(roll),
            'blur': float(blur), 'contrast': as_wave(contrast) if isinstance(contrast, (Wave, dict)) else contrast,
            'path': as_path(path), 'wingbeat': float(wingbeat), 'subspace': as_subspace(subspace)}


def travel(mot):
    """The step of a motion on each frame, along the axes of the fly
    (to its right, up, and to its back), as add_motion of a virtual
    object takes it. None if it does not travel."""
    if mot['thrust'] is None and mot['slip'] is None and mot['lift'] is None:
        return None
    forward, right, up = [float(mot[key] or 0.) for key in ('thrust', 'slip', 'lift')]
    way = np.radians(mot['direction'])
    forward, right = (forward * np.cos(way) - right * np.sin(way), forward * np.sin(way) + right * np.cos(way))
    # the fly goes one way, so what it sees goes the other
    return np.array([-right, -up, forward])


def as_motion(value, default_gain):
    """What a test says about a stimulus, as a motion."""
    if isinstance(value, dict):
        unknown = set(value) - set(motion())
        if unknown:
            raise ValueError(f"a motion has no {', '.join(sorted(unknown))}")
        out = motion(**value)
    elif value is True or value is None:
        out = motion()
    elif isinstance(value, (int, float, np.integer, np.floating)):
        out = motion(gain=value)
    else:
        raise ValueError(f"give a gain or a motion(...), not {value!r}")
    if out['gain'] is None:
        out['gain'] = default_gain
    return out


# ----------------------------------------------------------------- signals
class Signal():
    """A number that is read on every frame of a test."""

    def __init__(self, name, func, units='', needs=(), about=''):
        self.name, self.func, self.units = name, func, units
        self.needs, self.about = tuple(needs), about
        # the data file holds radians, like everything else in it
        self.scale = np.pi / 180. if units in ('deg', 'deg/s') else 1.


def signal(name, units='', needs=()):
    """Add a signal: a function of the Experiment that gives a number
    on every frame, for triggers to look at and for exp.record.

        @build.signal('wing_ratio', needs=['wings'])
        def wing_ratio(exp):
            camera = exp.hc.camera
            return camera.wing_left / camera.wing_right

    Parameters
    ----------
    name : str
        Its name, and that of its data.
    units : str, default=''
        'deg' or 'deg/s' for an angle given in degrees: those are
        stored in radians, like the other angles in the data file.
        Anything else is stored as it is.
    needs : list of str, default=()
        'wings' if the wing strokes have to be tracked for it.
    """
    def add(func):
        signals[name] = Signal(name, func, units, needs, (inspect.getdoc(func) or '').strip())
        note_file(func)
        return func
    return add


@signal('heading', units='deg')
def _heading(exp):
    """The heading of the fly, as the stimuli follow it (not wrapped)."""
    return np.degrees(exp.heading)


@signal('angular_velocity', units='deg/s')
def _angular_velocity(exp):
    """How fast the heading changes: positive towards larger headings, which is a turn to the left."""
    return np.degrees(exp.hc.camera.angular_velocity)


@signal('wing_left', units='deg', needs=('wings',))
def _wing_left(exp):
    """The stroke amplitude of the left wing: the angle from the tail to the front edge of the
    stroke, about the center of the wing ring (about the wing hinge if the display is set so)."""
    return np.degrees(exp.hc.camera.wing_left)


@signal('wing_right', units='deg', needs=('wings',))
def _wing_right(exp):
    """The stroke amplitude of the right wing."""
    return np.degrees(exp.hc.camera.wing_right)


@signal('wing_diff', units='deg', needs=('wings',))
def _wing_diff(exp):
    """Left less right stroke amplitude: positive when the fly steers to its right, towards smaller headings."""
    return np.degrees(exp.hc.camera.wing_left - exp.hc.camera.wing_right)


@signal('wing_sum', units='deg', needs=('wings',))
def _wing_sum(exp):
    """Left plus right stroke amplitude."""
    return np.degrees(exp.hc.camera.wing_left + exp.hc.camera.wing_right)


@signal('head_angle', units='deg')
def _head_angle(exp):
    """The angle of the head to the body, from a pose model (holocore.pose_tracker). nan without one."""
    return np.degrees(getattr(exp.hc.camera, 'head_angle', np.nan))


@signal('pose_heading', units='deg')
def _pose_heading(exp):
    """The heading as a pose model finds it, wrapped to -180 to 180. nan without one."""
    return np.degrees(getattr(exp.hc.camera, 'pose_heading', np.nan))


# ---------------------------------------------------------------- triggers
class Trigger():
    """Something that is true or false on every frame of a test.

    For one of your own, give it a name, list the signals that it
    reads, and write check. reset is called when a test starts.

        class Slow(build.Trigger):
            name, signals = 'slow', ('angular_velocity',)
            def check(self, read):
                return abs(read('angular_velocity')) < 20
    """
    name = 'trigger'
    signals = ()

    def reset(self, freq):
        """A test starts. freq is the number of frames a second."""

    def check(self, read):
        """Whether it is true now. read(name) gives a signal."""
        raise NotImplementedError

    def params(self):
        """Numbers to keep in the data file about it."""
        return {}


class Threshold(Trigger):
    """True while a signal is past a value. See threshold()."""

    def __init__(self, signal, above=None, below=None, beyond=None, baseline=None, sustain=0., name=None):
        if signal not in signals:
            raise ValueError(f"there is no signal called {signal}. There is {', '.join(signals)}")
        if above is None and below is None and beyond is None:
            raise ValueError("a threshold needs one of above, below and beyond")
        self.signal, self.signals = signal, (signal,)
        self.above, self.below, self.beyond = above, below, beyond
        self.baseline, self.sustain = baseline, sustain
        self.name = name or signal
        self.reset(120.)

    def reset(self, freq):
        self.keep = int(round(self.baseline * freq)) if self.baseline else 0
        self.need = max(int(round(self.sustain * freq)), 1)
        self.history, self.count = [], 0

    def check(self, read):
        val = read(self.signal)
        if val != val:      # not a number: nothing was measured
            self.count = 0
            return False
        if self.keep:
            history = self.history
            base = sum(history) / len(history) if len(history) >= max(self.keep // 4, 1) else None
            history.append(val)
            del history[:-self.keep]
            if base is None:
                return False
            val -= base
        above, below = self.above, self.below
        if above is not None and below is not None and above < below:
            # a band: between the two
            hit = above < val < below
        else:
            hit = (above is not None and val > above) or (below is not None and val < below)
        hit = hit or (self.beyond is not None and abs(val) > self.beyond)
        self.count = self.count + 1 if hit else 0
        return self.count >= self.need

    def params(self):
        out = {key: getattr(self, key) for key in ('above', 'below', 'beyond', 'baseline')
               if getattr(self, key) is not None}
        return {key: val * signals[self.signal].scale if key != 'baseline' else val
                for key, val in out.items()}


class Either(Trigger):
    """True when any of several triggers is. See either()."""

    def __init__(self, triggers, name=None, every=False):
        self.triggers, self.every = list(triggers), every
        self.signals = tuple(dict.fromkeys(sig for trig in self.triggers for sig in trig.signals))
        self.name = name or ('_and_' if every else '_or_').join(trig.name for trig in self.triggers)

    def reset(self, freq):
        for trig in self.triggers:
            trig.reset(freq)

    def check(self, read):
        # each one is asked, so that all of them keep up with the signals
        hits = [trig.check(read) for trig in self.triggers]
        return all(hits) if self.every else any(hits)

    def params(self):
        out = {}
        for trig in self.triggers:
            out.update({f"{trig.name}_{key}": val for key, val in trig.params().items()})
        return out


class Check(Trigger):
    """A trigger from a function. See trigger()."""

    def __init__(self, func, name, signals=()):
        self.func, self.name, self.signals = func, name, tuple(signals)

    def check(self, read):
        return bool(self.func(read))


@trigger_kind
def threshold(signal='angular_velocity', above=None, below=None, beyond=None, baseline=None,
              sustain=0., name=None):
    """True while a signal is past a value.

    Parameters
    ----------
    signal : str, default='angular_velocity'
        The name of the signal: heading, angular_velocity, wing_left,
        wing_right, wing_diff, wing_sum or one of your own. Angles
        are in degrees and velocities in degrees a second.
    above, below, beyond : float, default=None
        True when the signal is more than above, less than below, or
        further from 0 than beyond. With both above and below it is
        true between them when above is the smaller one (above=-20,
        below=20: slower than 20 either way), and outside them when
        it is the larger.
    baseline : float, default=None
        Take the mean of the last this many seconds away first, so
        that it is the change that counts.
    sustain : float, default=0
        It has to stay past the value for this many seconds.
    name : str, default=None
        Its name in the data file. None for the name of the signal.
    """
    return Threshold(signal, above, below, beyond, baseline, sustain, name)


@trigger_kind
def saccade(by='velocity', threshold=None, direction='either', baseline=.25, sustain=0., name='saccade'):
    """True during a saccade: a quick turn of the fly.

    Parameters
    ----------
    by : 'velocity', 'wings' or 'either'
        What gives it away: the heading changing fast, the stroke of
        one wing growing over that of the other (which comes first,
        and needs the wing ring to cross both strokes), or whichever
        happens first.
    threshold : float, default=None
        How fast, in degrees a second, or how much difference between
        the wings, in degrees. None for 300 degrees a second and 12
        degrees. With 'either', two numbers: (velocity, wings). The
        strokes are angles about the center of the wing ring, unless
        the video display is set to measure them about the wing
        hinges, where the same change is a larger number: about 15
        degrees then.
    direction : 'either', 'left' or 'right'
        Which turns count. Left and right are those of the fly as the
        video display shows it, seen from below: a turn to the right
        is towards smaller headings in the data file, with the left
        stroke larger than the right one.
    baseline : float, default=0.25
        For the wings: the difference is measured from its mean over
        the last this many seconds, since no fly is quite symmetric
        and the difference wanders slowly, with the heading for one.
        A quarter of a second follows that and is still much longer
        than the start of a saccade.
    sustain : float, default=0
        It has to last this many seconds to count.
    name : str, default='saccade'
        Its name in the data file.
    """
    if by not in ('velocity', 'wings', 'either'):
        raise ValueError(f"a saccade is found by 'velocity', 'wings' or 'either', not {by!r}")
    if by == 'either':
        fast, wide = (300., 12.) if threshold is None else threshold
        return Either([saccade('velocity', fast, direction, baseline, sustain, 'velocity'),
                       saccade('wings', wide, direction, baseline, sustain, 'wings')], name)
    if threshold is None:
        threshold = 300. if by == 'velocity' else 12.
    if direction not in ('either', 'left', 'right'):
        raise ValueError(f"the direction of a saccade is 'either', 'left' or 'right', not {direction!r}")
    # to the right, the heading falls and left - right of the wings grows
    grows = {'either': None, 'left': by == 'velocity', 'right': by == 'wings'}[direction]
    limits = {'beyond': threshold} if grows is None else (
        {'above': threshold} if grows else {'below': -threshold})
    if by == 'velocity':
        return Threshold('angular_velocity', sustain=sustain, name=name, **limits)
    return Threshold('wing_diff', baseline=baseline, sustain=sustain, name=name, **limits)


class After(Trigger):
    """True from some time into a test. See after()."""
    signals = ()

    def __init__(self, seconds, until=None, name='after'):
        self.seconds, self.until, self.name = float(seconds), until, name
        self.reset(120.)

    def reset(self, freq):
        self.first = int(round(self.seconds * freq))
        self.last = np.inf if self.until is None else int(round(self.until * freq))
        self.count = 0

    def check(self, read):
        self.count += 1
        return self.first < self.count <= self.last

    def params(self):
        return {'seconds': self.seconds} if self.until is None else {'seconds': self.seconds, 'until': self.until}


@trigger_kind
def after(seconds=5., until=None, name='after'):
    """True from this many seconds into a test: for a change by the
    clock, like a stimulus that is fixed to the fly after 15 seconds
    of closed loop, as in when(after(15), bg=OPEN).

    Parameters
    ----------
    seconds : float, default=5
        The time into the test from which it is true.
    until : float, default=None
        The time into the test at which it turns false again. None
        for the rest of the test.
    name : str, default='after'
        Its name in the data file.
    """
    if until is not None and not until > seconds:
        raise ValueError("until is later than seconds")
    return After(seconds, until, name)


def either(*triggers, name=None):
    """True when any of these triggers is."""
    return Either(triggers, name)


def every(*triggers, name=None):
    """True when all of these triggers are."""
    return Either(triggers, name, every=True)


def trigger(func, name, signals=()):
    """A trigger from a function of your own.

    Parameters
    ----------
    func : function
        It takes read, with which read('wing_diff') is the value of a
        signal now, and returns True or False.
    name : str
        Its name in the data file.
    signals : list of str
        The signals that it reads, so that they are stored too.
    """
    return Check(func, name, signals)


def change(gain=None, shown=None):
    """What a when(...) does to a stimulus: a new gain, showing or
    hiding it, or both."""
    return {'gain': gain, 'shown': shown}


def as_change(value):
    if isinstance(value, dict):
        unknown = set(value) - {'gain', 'shown'}
        if unknown:
            raise ValueError(f"a change has a gain and shown, and no {', '.join(sorted(unknown))}")
        return change(**value)
    if isinstance(value, (bool, np.bool_)):
        return change(shown=bool(value))
    if isinstance(value, (int, float, np.integer, np.floating)):
        return change(gain=float(value))
    raise ValueError(f"give a gain, True or False, or change(...), not {value!r}")


class Rule():
    """What happens when a trigger turns true. See when()."""

    def __init__(self, trigger, changes, duration, delay, refractory, name):
        if not isinstance(trigger, Trigger):
            raise ValueError("when(...) starts with a trigger, as from saccade() or threshold()")
        self.trigger, self.name = trigger, name or trigger.name
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', self.name):
            raise ValueError(f"{self.name!r} cannot be a name: use letters, digits and _")
        self.changes = {stim: as_change(val) for stim, val in changes.items()}
        if not self.changes:
            raise ValueError("when(...) needs something to change, as in when(turn, bar=OPEN)")
        self.duration, self.delay, self.refractory = duration, delay, refractory


def when(trigger, duration=None, delay=0., refractory=0., name=None, **changes):
    """Change stimuli when a trigger turns true, in the test that this
    is given to: exp.test(..., when=when(turn, duration=.2, bar=OPEN)).

    A stimulus keeps its place when its gain changes: it carries on
    from where it is. When the change is over it gets the gain of the
    test back, again from where it is.

    Parameters
    ----------
    trigger : Trigger
        From saccade(), threshold(), either(), every() or trigger().
    duration : float, default=None
        How long the change lasts, in seconds. None for as long as
        the trigger stays true.
    delay : float, default=0
        The time from the trigger to the change, in seconds.
    refractory : float, default=0
        After the change is over, the trigger is ignored for this
        many seconds. It also has to turn false before it counts
        again.
    name : str, default=None
        The name of its data. None for the name of the trigger.
    **changes
        For each stimulus that changes: its name, with a gain, True
        to show it or False to hide it, or change(gain, shown).
    """
    return Rule(trigger, changes, duration, delay, refractory, name)


class Item():
    """A stimulus and the virtual object that it follows."""

    def __init__(self, name, stim, virtual, follow, gain, kept=None):
        self.name, self.stim, self.virtual = name, stim, virtual
        self.follow, self.gain, self.kept = follow, gain, kept


def calling_script():
    """The file of the script that is using this module."""
    here = os.path.abspath(__file__)
    frame = sys._getframe(1)
    while frame is not None:
        fn = os.path.abspath(frame.f_code.co_filename)
        if fn != here:
            return fn
        frame = frame.f_back
    return here


def slug(name):
    """A name that is good for a folder: 'revolving fbar' is revolving_fbar."""
    return re.sub(r'[^0-9a-zA-Z]+', '_', name).strip('_').lower()


# what a test has besides its stimuli (see Experiment.test)
TEST_KEYS = ('duration', 'background', 'light', 'odor', 'data')
# names that a stimulus cannot have: they are arguments of Experiment.test
NOT_A_STIMULUS = TEST_KEYS + ('starts', 'middles', 'ends', 'when')


# ----------------------------------------------------------------- devices
# What can be connected, and the options of each with their defaults.
# An experiment says which it uses: Experiment(devices={'daq': True}).
DEVICES = {
    # the camera that tracks the fly. Without it nothing is tracked: the
    # heading is 0 all the time, so a stimulus stays where its test puts it
    'camera': {},
    # the wing strokes, measured in the video of that camera
    'wings': {},
    # a National Instruments DAQ (holocore.daq, run_magno.py --daq DAQ.ini)
    'daq': {'record': True,                 # store what it reads in the data file of the experiment
            'pulse': True,                  # a digital output is high during every test
            'sequence': True,               # and follows the light of a test that has a sequence
            'channel': 'holostim_writer',   # the name of that output in the config file of the DAQ
            'value': 255},                  # what high is
    # a reference light of the viewport config file, for a photodiode
    'light': {'index': 0,                   # which of the lights
              'mode': 'on'},                # 'on': lit during every test. 'number': it flashes the number
                                            # of the test. 'off': only what a test says with light=
    # the valves of the odor multiplexer (holocore.multiplexer, run_magno.py --multiplexer COM3)
    'odor': {'odor': 1,                     # the channel of the odor
             'air': 0},                     # the channel that is open the rest of the time
    # the wingbeat analyzer on the arduino, for a fly on a rigid tether
    'wingbeat': {'scale': .01},             # what its left less right signal is multiplied by
    # the arrow keys move the view: for looking around in a stimulus, without a fly
    'keys': {'turn': 1.,                    # degrees a frame while a key is held
             'move': .02,                   # and how far a frame
             'thrust': 0.},                 # the view also flies forwards this far on every frame of a test
}

# Sets of devices that go together. PLACEHOLDER(user): what each rig has.
PRESETS = {
    # the magnetic tether: a camera above the fly, which is free to turn
    'magnocube': {'camera': True},
    # the phone as the display of a fly that is held still: no camera yet
    # (one for the wingbeats is planned), a DAQ and a light for the timing
    'phone': {'camera': False, 'daq': True, 'light': True},
    # a fly glued to a pin over the wingbeat analyzer
    'rigid tether': {'camera': False, 'wingbeat': True},
    # nothing but the display
    'display only': {'camera': False},
}


def devices(preset='magnocube', **changes):
    """Which devices an experiment uses, for Experiment(devices=...).

        build.devices('phone')                      the phone rig
        build.devices('magnocube', odor=True)       the tether, with the odor valves
        build.devices(daq={'channel': 'sync'})      an option of a device

    Parameters
    ----------
    preset : str, default='magnocube'
        One of PRESETS: 'magnocube', 'phone', 'rigid tether' or
        'display only'.
    **changes
        A device (see DEVICES) with True, False, or a dict of its
        options that differ.

    Returns
    -------
    dict
        For each device, False or its options (True for a device
        that has none).
    """
    if preset not in PRESETS:
        raise ValueError(f"there is no set of devices called {preset!r}. There is {', '.join(PRESETS)}")
    given = dict(PRESETS[preset])
    given.update(changes)
    out = {}
    for name in given:
        if name not in DEVICES:
            raise ValueError(f"there is no device called {name!r}. There is {', '.join(DEVICES)}")
    for name, options in DEVICES.items():
        value = given.get(name, False)
        if value is None or value is False:
            out[name] = False
            continue
        # a device without options is True when it is there
        out[name] = dict(options) or True
        if isinstance(value, dict):
            unknown = set(value) - set(options)
            if unknown:
                raise ValueError(f"the device {name} has no {', '.join(sorted(unknown))}. "
                                 f"It has {', '.join(options) or 'no options'}")
            out[name].update(value)
        elif value is not True:
            raise ValueError(f"the device {name} is given True, False or its options, and not {value!r}")
    if out['light'] and out['light']['mode'] not in ('on', 'number', 'off'):
        raise ValueError("the mode of the light is 'on', 'number' or 'off'")
    if out['wings'] and not out['camera']:
        raise ValueError("the wing strokes are measured by the camera: switch the camera on too")
    return out


def as_devices(value):
    """What an experiment says about its devices, as devices() gives it."""
    if value is None:
        return devices()
    if isinstance(value, str):
        return devices(value)
    if isinstance(value, dict):
        value = dict(value)
        return devices(value.pop('preset', 'magnocube'), **value)
    raise ValueError(f"devices is the name of a set of them or a dict, and not {value!r}")


# -------------------------------------------------------------- experiment
class Experiment():
    """A closed loop experiment on the magnetic tether.

    Parameters
    ----------
    name : str
        The name on its button. The data go into a folder of this
        name (with _ for spaces) in the data folder.
    duration : float, 'jitter' or 'endless', default=10
        The length of a test in seconds, unless the test says so.
        'jitter' for one round of the jitter of each test, 'endless'
        for tests that only end when the experiment is aborted.
    far : float, default=5
        How far the viewports see during the experiment.
    background : 4 numbers, default=(0, 0, 0, 0)
        The colour behind the stimuli during the experiment.
    record : bool, default=True
        Store the video of the fly and the data file. Without it the
        experiment only shows.
    folder : str, default=None
        Where the data go. None for a folder of the name of the
        experiment, in the data folder of run_magno.py.
    display : dict, default=None
        Display options for the window of run_gui.py, set when the
        experiment starts, as in display={'surround': 'ring'}.
    starts, ends : lists, default=None
        More [function, arguments...] for the start and the end of
        the experiment, after the ones that are made here.
    devices : str or dict, default=None
        What is connected: the name of a set ('magnocube', 'phone',
        'rigid tether', 'display only'), or what build.devices gives.
        None for the magnetic tether: the camera alone.
    end_background : 4 numbers, default=(.5, .5, .5, 1)
        The colour that is left behind when the experiment is over.
    """

    def __init__(self, name, duration=10., far=5., background=(0., 0., 0., 0.), record=True,
                 folder=None, display=None, starts=None, ends=None, devices=None,
                 end_background=(.5, .5, .5, 1.)):
        import holocore.hc as hc
        from holocore.camera import TrackingTrial
        self.hc = hc
        self.name = name
        self.duration = duration
        self.far, self.background = far, list(background)
        self.end_background = [float(val) for val in end_background]
        self.first_heading = 0.
        self.store = record
        self.devices = as_devices(devices)
        if self.devices['camera'] and getattr(hc.camera, 'absent', False):
            # run_magno.py --camera none: this rig has no camera
            print(f"{name}: there is no camera here, so the heading is 0 all through it")
            self.devices = dict(self.devices, camera=False, wings=False)
        # what gives the heading on every frame (radians)
        self.heading_now = hc.camera.update_heading if self.devices['camera'] else self.no_heading
        self.kept = {}
        self.display = dict(display) if display else None
        self.starts, self.ends = list(starts or []), list(ends or [])
        self.source_file = calling_script()
        if folder is None:
            if hc.recorder.active and hc.recorder.root:
                root = hc.recorder.root
            else:
                # the folder data, next to the folder of the experiments
                root = os.path.join(os.path.dirname(os.path.dirname(self.source_file)), 'data')
            folder = os.path.join(root, slug(name))
        self.folder = folder
        self.heading_now()
        self.tracker = TrackingTrial(camera=hc.camera, window=hc.window, dirname=self.folder)
        self.items = {}
        self.tests, self.rests = [], []
        self.start_time = 0.
        self.added = False
        # for the tests that change when something happens (see when)
        self.recorded = []       # the signals to store for every frame
        self.heading = np.nan    # the newest heading (radians), for the signals
        self.log, self.states, self.current = {}, [], None
        made.append(self)

    # ---- stimuli
    def stimulus(self, name, stim, follow='ry', gain=CLOSED, kept=None):
        """Use a holocore stimulus that you made yourself.

        Parameters
        ----------
        name : str
            The name of its virtual object, and of its data.
        stim : a holocore stimulus
        follow : 'ry', 'pos_rot', 'place' or None
            What the virtual object sets on every frame: the turn
            around the fly (set_ry), the position and all three turns
            (set_pos_rot), or nothing, if you move it yourself with
            the middles of a test. 'place' is for a stimulus that is
            made straight ahead (at x 0, y 0, z -dist): it is turned
            around the fly and also raised (set_rx), so that a motion
            can give it an azimuth, an elevation and a jitter.
        gain : float, default=CLOSED
            The gain in the tests that do not give one.
        """
        if name in self.items or name == 'fly_heading':
            raise ValueError(f"there is a stimulus called {name} already")
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name):
            raise ValueError(f"{name!r} cannot be the name of a stimulus: use letters, digits and _")
        if follow not in ('ry', 'pos_rot', 'place', None):
            raise ValueError("follow is 'ry', 'pos_rot', 'place' or None")
        if self.added:
            raise RuntimeError("this experiment was added already")
        if name in NOT_A_STIMULUS:
            raise ValueError(f"{name!r} is something that a test has: give the stimulus another name")
        self.tracker.add_virtual_object(name=name, motion_gain=gain, start_angle=self.heading_now)
        if follow == 'pos_rot':
            # it is moved first and then turned about the fly, and not
            # about its own middle: a world that slides past the fly and
            # turns around it (see VirtualObject.update_position)
            stim.observer_frame = True
        item = Item(name, stim, self.tracker.virtual_objects[name], follow, gain, kept)
        item.tilted = [0., 0.]
        self.items[name] = item
        return item

    def no_heading(self):
        """The heading when there is no camera: straight ahead."""
        return 0.

    def note_heading(self):
        """Keep the heading that the fly has as the experiment starts,
        for the motions with anchor='experiment'."""
        heading = self.heading_now()
        self.first_heading = float(heading) if heading is not None and np.isfinite(heading) else 0.

    def get_first_heading(self):
        return self.first_heading

    def anchor_of(self, mot):
        """What a stimulus is lined up with when a test starts: a
        heading in radians, or what gives one (see motion)."""
        anchor = 'test' if mot is None else mot['anchor']
        return {'test': self.heading_now, 'experiment': self.get_first_heading, 'arena': 0.}[anchor]

    def keep(self, name, value):
        """Store something about the experiment in its data file, as
        the attribute `name`: a number, a text, an array, or a
        function that gives one when the experiment starts."""
        if self.added:
            raise RuntimeError("this experiment was added already")
        self.kept[name] = value

    def cylinder(self, name, pattern, gain=CLOSED, order=0, dist=1., bottom=None, top=None, divisions=64,
                 color=None):
        """A pattern wrapped around the fly.

        Parameters
        ----------
        name : str
        pattern : Pattern
            From random_stripes, grating, bar, uniform, image, pattern
            or the window of another pattern.
        gain : float, default=CLOSED
            The gain in the tests that do not give one.
        order : int, default=0
            Cylinders with a higher order are drawn in front.
        dist : float, default=1
            The radius of the cylinder.
        bottom, top : float, default=None
            The elevations it reaches from and to, in degrees. None
            for all that the walls show.
        divisions : int, default=64
            The number of flat faces around the fly.
        color : a colour, default=None
            Keep the pattern in some of the red, the green and the
            blue: a name like 'blue', or how much of each from 0 to
            1, as in (0, 0, 1). None for all three: grays.
        """
        img = pattern.rgba(color=color)
        stim = self.hc.stim.Quad_image(
            self.hc.window, left=0, right=2 * np.pi,
            bottom=BOTTOM if bottom is None else np.radians(bottom),
            top=TOP if top is None else np.radians(top),
            xres=img.shape[0], yres=img.shape[1], xdivs=divisions, ydivs=1, dist=dist, order=order)
        stim.set_image(img)
        item = self.stimulus(name, stim, follow='ry', gain=gain, kept=pattern.kept)
        item.pattern = pattern
        # the picture as it was made, and how it is dressed now (see dress)
        item.image, item.dressed, item.pictures = img, (0., 1.), {}
        return item

    def points(self, name, num=1000, extent=5., size=2, gain=CLOSED, color=1.):
        """A cloud of dots around the fly, for optic flow.

        Parameters
        ----------
        name : str
        num : int, default=1000
            The number of dots.
        extent : float, or three (low, high) pairs, default=5
            The radius of the ball that they are spread in, or the
            box as [(x1, x2), (y1, y2), (z1, z2)]: a wide and flat
            one is a layer of dots to fly through, as long as the
            fly does not come to its end.
        size : float, default=2
            The size of a dot, in pixels.
        gain : float, default=CLOSED
            The gain in the tests that do not give one.
        color : a colour, default=1
            One number for a gray (1 is white), a name, or how much
            red, green and blue, each from 0 to 1.
        """
        shade = as_color(color)
        stim = self.hc.stim.Points(self.hc.window, int(num), pt_size=size, extent=extent,
                                   colors=float(shade[0]) if np.ptp(shade) == 0 else [float(val) for val in shade])
        return self.stimulus(name, stim, follow='pos_rot', gain=gain)

    def spot(self, name, size=8., value=0, dist=1., gain=OPEN, sides=64):
        """A disk that the fly sees as a circle of so many degrees,
        wherever it is put. A test gives it a place and a jitter:
        motion(azimuth=30, elevation=10, jitter=jitter(amplitude=4)).

        Parameters
        ----------
        name : str
        size : float, default=8
            Its diameter for the fly, in degrees.
        value : float, default=0
            Its brightness, from 0 (black) to 255 (white).
        dist : float, default=1
            How far it is from the fly. It is in front of a cylinder
            that is further away than this.
        gain : float, default=OPEN
            The gain in the tests that do not give one. OPEN keeps
            the spot at its place on the eye while the fly turns.
        sides : int, default=64
            The number of straight sides that make the circle.
        """
        if not 0 < size < 180:
            raise ValueError("the size of a spot is between 0 and 180 degrees")
        stim = self.hc.stim.Regular_Polygon(
            self.hc.window, num_sides=int(sides), rad=dist * np.tan(np.radians(size) / 2),
            init_pos=[0, 0, -dist], init_ori=[0, 0, 1], colors=float(value) / 255.)
        return self.stimulus(name, stim, follow='place', gain=gain, kept=np.array([size, value], dtype=float))

    def patch(self, name, wavelength=25., tf=1., contrast=1., orientation=0., window=20., dist=1.,
              gain=OPEN, resolution=128):
        """A flat square with a grating that drifts, straight ahead
        unless a test gives it a place: motion(azimuth=-45). It
        covers 90 degrees for the fly. Each one is a film that is
        made when the script loads, so one that differs in any of
        these is another stimulus: see "choose" in a description.

        Parameters
        ----------
        name : str
        wavelength : float, default=25
            The width of one dark and one light stripe together, in
            degrees at its middle.
        tf : float, default=1
            How many of them pass a second. 0 for a grating that
            stands still.
        contrast : float, default=1
            From 0 to 1.
        orientation : float, default=0
            The way it drifts, in degrees.
        window : float, default=20
            It fades out from its middle as a gaussian with this
            standard deviation, in degrees. None for a sharp square.
        dist : float, default=1
            How far it is from the fly.
        gain : float, default=OPEN
            The gain in the tests that do not give one. OPEN keeps it
            at its place on the eye while the fly turns.
        resolution : int, default=128
            The number of points across it.
        """
        if not wavelength > 0:
            raise ValueError("the wavelength of a patch is more than 0")
        stim = self.hc.stim.Grating(
            self.hc.window, rate=self.hc.scheduler.freq, xres=int(resolution), yres=int(resolution),
            sf=1. / np.radians(wavelength), tf=tf if tf else [0.], c=contrast, o=orientation,
            sd=np.radians(window) if window else None, init_pos=[0, 0, -dist], init_ori=[0, 0, 1],
            edge_size=2. * dist)
        return self.stimulus(name, stim, follow='place', gain=gain,
                             kept=np.array([wavelength, tf, contrast, orientation], dtype=float))

    def sphere(self, name, wavelength=20., orientation=0., phase=0., contrast=1., tf=0., window=None,
               dist=1., gain=OPEN):
        """A sine grating on a sphere around the fly: its stripes are
        as wide in degrees wherever the fly looks, which a grating
        on a flat screen is only at its middle. It is straight ahead
        unless a test gives it a place: motion(azimuth=-45). A test
        can show another grating every few frames:
        motion(subspace=subspace(...)). The page of a phone draws it
        (run_web.py); the window of the rig does not yet.

        The stripes are the circles at the same angle from an axis
        that lies across them, as the parallels of a globe are about
        its poles: they are straight and evenly spaced where the
        grating is put, and bend far from there.

        Parameters
        ----------
        name : str
        wavelength : float, default=20
            The width of one dark and one light stripe together, in
            degrees. A subspace gives its own.
        orientation : float, default=0
            The way across the stripes, in degrees: 0 for upright
            stripes, 90 for level ones. A subspace gives its own.
        phase : float, default=0
            Where the stripes are, in degrees of one wavelength. A
            subspace gives its own.
        contrast : float, default=1
            From 0 to 1, about a middle gray.
        tf : float, default=0
            How many stripes pass a second. 0 for a grating that
            stands still.
        window : float, default=None
            It fades out from its middle as a gaussian with this
            standard deviation, in degrees. None for the whole field.
        dist : float, default=1
            How far it is from the fly. It is in front of a cylinder
            that is further away than this.
        gain : float, default=OPEN
            The gain in the tests that do not give one. OPEN keeps it
            at its place on the eye while the fly turns.
        """
        raise ValueError(f"{name}: a sphere of gratings is drawn by the page of a phone only, so far "
                         f"(python run_web.py with its description, or try in the builder with the devices "
                         f"of the phone). The window of the rig cannot draw it yet")

    def record(self, *names):
        """Store these signals for every frame of every test, as
        datasets of their names: exp.record('wing_left', 'wing_right').
        The signals that a trigger of the experiment reads are stored
        anyway. Angles are stored in radians."""
        if self.added:
            raise RuntimeError("this experiment was added already")
        for name in names:
            if name not in signals:
                raise ValueError(f"there is no signal called {name}. There is {', '.join(signals)}")
            if name not in self.recorded:
                self.recorded.append(name)

    # ---- tests
    def test(self, duration=None, data=None, starts=None, middles=None, ends=None, when=None,
             background=None, light=None, odor=None, **motions):
        """Add a test. It shows the stimuli that it names.

            exp.test(bg=CLOSED, bar=motion(OPEN, velocity=90))

        Parameters
        ----------
        duration : float, 'endless', 'jitter', 'path' or 'light', default=None
            Its length in seconds. None for the duration of the
            experiment, 'endless' (or numpy.inf) for a test that only
            ends when the experiment is aborted, 'jitter' for one round of the
            jitter of its spot, 'path' for one pass of the path of
            its spot, and 'light' for one round of the sequence of
            its light.
        background : 4 numbers or sequence(...), default=None
            The colour behind the stimuli in this test, in place of
            that of the experiment (red, green, blue and 1, each from
            0 to 1). A sequence(...) makes the whole field flicker
            between black and white.
        light : sequence(...), str, number or False, default=None
            What the reference light does in this test, if the
            experiment has the device 'light'. A sequence(...) for a
            flicker by the frame. The name of a stimulus whose wave
            takes steps ('steps' or 'walk'): the light is on for a
            step one way and off for a step the other. A number from
            0 to 1 for that level, False for dark. None for what the
            device does anyway.
        odor : bool or 2 numbers, default=None
            With the device 'odor': True for the odor all through the
            test, or (on, off) for the seconds into the test at which
            the valve of the odor opens and closes. Air the rest of
            the time.
        data : dict, default=None
            More to store with this test: a number or a string, or a
            function that returns one when the test ends.
        starts, middles, ends : lists, default=None
            More [function, arguments...] for the start, each frame
            and the end of the test, after the ones that are made
            here.
        when : when(...) or a list of them, default=None
            Changes that are set off by a trigger during the test, as
            in when=when(saccade(), duration=.2, bar=OPEN).
        **motions
            For each stimulus that shows: its name, with a gain or a
            motion(...). True for its own gain.
        """
        self.tests.append(self.describe(duration, data, starts, middles, ends, motions, when,
                                        background, light, odor))

    def rest(self, duration=3., data=None, starts=None, middles=None, ends=None, when=None,
             background=None, light=None, odor=None, **motions):
        """What shows between the tests, for this long (seconds). The
        arguments are those of test. Its data are stored too, marked
        as not a test (is_test)."""
        self.rests.append(self.describe(duration, data, starts, middles, ends, motions, when,
                                        background, light, odor))

    def describe(self, duration, data, starts, middles, ends, motions, when=None,
                 background=None, light=None, odor=None):
        if self.added:
            raise RuntimeError("this experiment was added already")
        background, light = as_sequence(background), as_sequence(light)
        if background is not None and not isinstance(background, Sequence):
            background = [float(val) for val in background]
            if len(background) != 4:
                raise ValueError("a background is 4 numbers: red, green, blue and 1")
        if light is not None and not self.devices['light']:
            raise ValueError("a test with a light needs the device 'light': Experiment(devices={'light': True})")
        if isinstance(light, str) and (light not in motions or not isinstance(motions[light], dict)
                                       or as_wave(motions[light].get('wave')) is None):
            raise ValueError(f"the light follows {light!r}, which has to be a stimulus of this test with a wave")
        if odor is not None and odor is not False:
            if not self.devices['odor']:
                raise ValueError("a test with an odor needs the device 'odor': Experiment(devices={'odor': True})")
            if odor is not True:
                odor = two(odor, 'odor')
        for name in motions:
            if name not in self.items:
                raise ValueError(f"there is no stimulus called {name} in {self.name}. "
                                 f"There is {', '.join(self.items) or 'none yet'}")
        duration = self.duration if duration is None else duration
        if isinstance(duration, str) and duration == 'endless':
            duration = np.inf
        shown = {name: as_motion(value, self.items[name].gain)
                 for name, value in motions.items() if value is not False}
        if isinstance(duration, str):
            if duration not in ('jitter', 'path', 'light'):
                raise ValueError(f"a duration is a number of seconds, 'endless', 'jitter', 'path' or 'light', "
                                 f"and not {duration!r}")
            if duration == 'light':
                if not isinstance(light, Sequence):
                    raise ValueError("a test with duration='light' needs light=sequence(...)")
            elif not any(mot[duration] is not None for mot in shown.values()):
                raise ValueError(f"a test with duration={duration!r} needs a stimulus with a {duration}")
        for name, mot in shown.items():
            item = self.items[name]
            if (travel(mot) is not None or mot['pitch'] or mot['roll']) and item.follow != 'pos_rot':
                raise ValueError(f"{name} cannot have a thrust, a slip, a lift, a pitch or a roll: "
                                 f"only points move past the fly")
            if ((mot['azimuth'] or mot['elevation'] or mot['jitter'] is not None or mot['path'] is not None)
                    and item.follow != 'place'):
                raise ValueError(f"{name} cannot have an azimuth, an elevation, a jitter or a path: "
                                 f"only a spot has a place")
            if mot['jitter'] is not None and mot['path'] is not None:
                raise ValueError(f"{name} has a jitter and a path: take one of them out")
            if mot['subspace'] is not None:
                raise ValueError(f"{name} cannot have a subspace: only a sphere of gratings has one, "
                                 f"on the page of a phone")
            if (mot['blur'] or mot['contrast'] != 1) and not hasattr(item, 'image'):
                raise ValueError(f"{name} cannot have a blur or a contrast: only a cylinder has a pattern")
            if isinstance(mot['contrast'], Wave) and mot['contrast'].params['kind'] != 'dip':
                raise ValueError(f"{name}: a contrast that changes is a wave(kind='dip')")
            if mot['wingbeat'] and not self.devices['wingbeat']:
                raise ValueError(f"{name} follows the wingbeat analyzer, which needs the device 'wingbeat': "
                                 f"Experiment(devices={{'wingbeat': True}})")
            if (not isinstance(duration, str) and not np.isfinite(duration)
                    and (mot['wave'] is not None or isinstance(mot['contrast'], Wave))):
                # this says so if the wave has no round to repeat
                for one in (mot['wave'], mot['contrast']):
                    if isinstance(one, Wave):
                        one.cycle(120.)
            if not -90 <= mot['elevation'] <= 90:
                raise ValueError(f"{name}: elevations go from -90 to 90")
            if not isinstance(duration, str) and not np.isfinite(duration) and mot['velocity']:
                raise ValueError("a test without an end cannot have a velocity: give it a duration, "
                                 "or the angles of one cycle")
        rules = [when] if isinstance(when, Rule) else list(when or [])
        for num, rule in enumerate(rules):
            if not isinstance(rule, Rule):
                raise ValueError("when takes a when(...) or a list of them")
            if rule.name in [other.name for other in rules[:num]]:
                raise ValueError(f"two changes of a test are called {rule.name}: give one of them a name")
            if rule.name in self.items:
                raise ValueError(f"{rule.name} is the name of a stimulus: give the trigger another name")
            for name in rule.changes:
                if name not in shown:
                    raise ValueError(f"when {rule.name} changes {name}, which is not in this test. "
                                     f"Name it in the test too, with motion(hidden=True) if it starts hidden")
        return {'duration': duration, 'data': dict(data or {}), 'starts': list(starts or []),
                'middles': list(middles or []), 'ends': list(ends or []), 'shown': shown,
                'rules': rules, 'background': background, 'light': light, 'odor': odor}

    # ---- making the lists for the scheduler
    def add(self):
        """Give the experiment to the scheduler. This is the last line
        of the script."""
        if self.added:
            raise RuntimeError("this experiment was added already")
        if not self.tests:
            raise RuntimeError(f"{self.name} has no tests")
        hc, tracker = self.hc, self.tracker
        camera, window = hc.camera, hc.window
        dev = self.devices
        if dev['wings']:
            self.record('wing_left', 'wing_right')
        self.keys = self.data_keys()
        starts = [[window.set_far, self.far],
                  [window.set_bg, self.background]]
        if 'wings' in {need for name in self.used_signals for need in signals[name].needs}:
            if not dev['camera']:
                raise ValueError(f"{self.name} reads the wing strokes, which the camera measures: "
                                 f"its devices have no camera")
            # now, so that the picture without the fly is learned by the
            # time the experiment runs, and again whenever it starts
            camera.set_wing_analysis(True)
            starts.append([camera.set_wing_analysis, True])
        # files of your own that add kinds, signals or triggers are kept with the data
        for extra in sorted(extras):
            hc.recorder.add_source(extra)
        if self.store:
            if dev['camera']:
                starts.append([camera.storing_start, -1, self.folder, None, True])
            starts += [[tracker.h5_setup],
                       [tracker.store_camera_settings]]
        starts += [[tracker.virtual_objects['fly_heading'].set_motion_parameters, -1, self.heading_now],
                   [self.note_heading],
                   [camera.clear_headings]]
        if self.store:
            if dev['camera']:
                starts.append([tracker.add_exp_attr, 'video_fn', camera.get_save_fn])
            starts.append([tracker.add_exp_attr, 'experiment', self.folder])
            for item in self.items.values():
                if item.kept is not None and np.size(item.kept) <= 8192:
                    starts.append([tracker.add_exp_attr, f"{item.name}_vals", np.asarray(item.kept)])
            # which devices it ran with, and the frame rate of the display
            starts += [[tracker.add_exp_attr, 'devices', json.dumps(dev, sort_keys=True)],
                       [tracker.add_exp_attr, 'display_freq', float(hc.scheduler.freq)],
                       # which of red, green and blue the window uses, as it is when the experiment starts
                       [tracker.add_exp_attr, 'channels', lambda: str(getattr(window, 'channels', 'rgb'))],
                       [tracker.add_exp_attr, 'ref_channels', lambda: str(getattr(window, 'ref_channels', 'rgb'))]]
            for key, value in self.kept.items():
                starts.append([tracker.add_exp_attr, key, value])
            starts.append([tracker.add_exp_attr, 'start_exp', time.time])
        if self.display:
            starts.append([self.set_display])
        ends = [[window.set_far, 1],
                [window.set_bg, self.end_background]]
        # the devices
        if dev['daq']:
            if dev['daq']['record'] and self.store:
                starts.append([hc.daq.start_recording, self.data_file])
                ends.append([hc.daq.stop_recording])
            starts.append([self.daq_write, 0])
            ends.append([self.daq_write, 0])
        if dev['light']:
            starts.append([window.set_ref, dev['light']['index'], (0, 0, 0)])
            ends.append([window.set_ref, dev['light']['index'], (0, 0, 0)])
        if dev['odor']:
            starts.append([self.valve, 0])
            ends.append([hc.multiplexer.all_off])
        if dev['wingbeat']:
            starts.append([hc.arduino.set_lmr_scale, dev['wingbeat']['scale']])
        if self.store:
            ends += [[tracker.add_exp_attr, 'stop_exp', time.time],
                     [tracker.save]]
            if dev['camera']:
                ends.append([camera.storing_stop])
        hc.scheduler.add_exp(name=self.name, starts=starts + self.starts, ends=ends + self.ends)
        # the scheduler takes the script from who called it, which was this module
        hc.scheduler.exps[-1].source_file = self.source_file
        for num, test in enumerate(self.tests):
            hc.scheduler.add_test(*self.lists(test, f"test {num + 1} of {len(self.tests)}", True, num))
        for test in self.rests:
            hc.scheduler.add_rest(*self.lists(test, "rest", False))
        self.added = True

    def set_display(self):
        self.hc.gui.set(**self.display)

    def mark_start(self):
        self.start_time = time.time()

    def get_start(self):
        return self.start_time

    def data_file(self):
        """The open data file of the run, for what else writes to it."""
        return self.tracker.h5_file

    # ---- the devices, while an experiment runs
    def daq_write(self, value):
        """Set the digital output of the DAQ."""
        daq = self.devices['daq']
        self.hc.daq.write_to_channel(daq['channel'], int(value), 'digital')

    def valve(self, odor):
        """Open the valve of the odor (1) or that of the air (0), if it
        is not open already: the multiplexer is only told of a change."""
        dev = self.devices['odor']
        channel = dev['odor'] if odor else dev['air']
        states = [num == channel for num in range(8)]
        if list(self.hc.multiplexer.channels) != states:
            self.hc.multiplexer.set_channels(states)

    def steer(self, item, gain):
        """Turn a stimulus by what the wingbeat analyzer reads now:
        gain times its left less right signal, in degrees, to the
        left (as set_ry and inc_ry of a stimulus turn)."""
        item.virtual.offset += np.radians(gain * self.hc.arduino.lmr())

    def tilt(self, item, pitch, roll):
        """Pitch and roll a cloud of points a little further, about
        the axes of the fly (radians a frame). See set_state of a
        Movable in holocore.stimuli."""
        item.tilted[0] += pitch
        item.tilted[1] += roll
        heading = getattr(item.virtual, 'heading', None)
        if heading is not None and np.isfinite(heading):
            # without a heading on this frame, the axes of the one before
            item.faced = float(heading)
        item.stim.fly_tilt = (item.tilted[0], item.tilted[1], getattr(item, 'faced', 0.))

    def level(self, item):
        """Take the pitch and the roll of a cloud of points back."""
        item.tilted = [0., 0.]
        item.stim.fly_tilt = None

    def dress(self, item, blur=0., contrast=1.):
        """Give a cylinder its pattern with a blur (in columns) and at
        a contrast. Each one is made once and kept."""
        if contrast != contrast:
            return
        key = (float(blur), round(float(contrast), 3))
        if item.dressed == key:
            return
        if key not in item.pictures:
            if len(item.pictures) > 300:
                item.pictures.clear()
            item.pictures[key] = faded(blurred(item.image, key[0]), key[1])
        item.stim.set_image(item.pictures[key])
        item.dressed = key

    def keys_on(self):
        """The arrow keys move the view (the device 'keys')."""
        window, dev = self.hc.window, self.devices['keys']
        turn, move = dev['turn'], dev['move']
        for key, func, size in (('up', window.inc_pitch, turn), ('down', window.inc_pitch, -turn),
                                ('left', window.inc_yaw, turn), ('right', window.inc_yaw, -turn),
                                ('shift left', window.inc_roll, turn), ('shift right', window.inc_roll, -turn),
                                ('shift up', window.inc_lift, move), ('shift down', window.inc_lift, -move),
                                ('ctrl left', window.inc_slip, move), ('ctrl right', window.inc_slip, -move),
                                ('ctrl up', window.inc_thrust, -move), ('ctrl down', window.inc_thrust, move)):
            window.add_keyhold_action(key, func, size)
        window.add_keypress_action('end', window.reset_pos_rot)

    def keys_off(self):
        window = self.hc.window
        window.remove_key_actions(('up', 'down', 'left', 'right', 'shift left', 'shift right', 'shift up',
                                   'shift down', 'ctrl left', 'ctrl right', 'ctrl up', 'ctrl down', 'end'))
        window.reset_pos_rot()

    def data_keys(self):
        """What is stored about each stimulus, the same in every test
        so that the rows of the data line up: its velocity, start or
        thrust only if some test gives one."""
        keys = {name: [] for name in self.items}
        every = self.tests + self.rests
        for name in self.items:
            mots = [test['shown'][name] for test in every if name in test['shown']]
            for key in ('velocity', 'start', 'azimuth', 'elevation', 'delay', 'direction', 'pitch', 'roll',
                        'blur', 'wingbeat'):
                if any(mot[key] for mot in mots):
                    keys[name].append(key)
            if any(mot['anchor'] != 'test' for mot in mots):
                keys[name].append('anchor')
            for key in ('thrust', 'slip', 'lift'):
                if any(mot[key] is not None for mot in mots):
                    keys[name].append(key)
            if any(travel(mot) is not None for mot in mots):
                keys[name].append('position')
            # whether the fly steers its travel, if some test says that it does not
            if any(travel(mot) is not None and not mot['relative'] for mot in mots):
                keys[name].append('relative')
            if any(mot['contrast'] != 1 for mot in mots):
                keys[name].append('contrast')
            if any(mot['wave'] is not None for mot in mots):
                keys[name].append('wave')
            if any(mot['jitter'] is not None for mot in mots):
                keys[name].append('jitter')
            elif any(mot['path'] is not None for mot in mots):
                keys[name].append('path')
            if len(mots) < len(every):
                keys[name].append('shown')
        # what a test has of its own, if any test has it
        self.test_keys = [key for key in ('background', 'light', 'odor')
                          if any(test[key] is not None for test in every)]
        # what the triggers need: the signals to read on every frame, and
        # for each change what is stored about it
        used = list(self.recorded)
        self.rule_keys = {}
        for test in every:
            for rule in test['rules']:
                used += list(rule.trigger.signals)
                parts = self.rule_keys.setdefault(rule.name, [])
                for key in list(rule.trigger.params()) + [
                        f"{stim}_{what}" for stim, chg in rule.changes.items()
                        for what in ('gain', 'shown') if chg[what] is not None]:
                    if key not in parts:
                        parts.append(key)
        for name in used:
            if name not in signals:
                raise ValueError(f"there is no signal called {name}. There is {', '.join(signals)}")
        if any('wings' in signals[name].needs for name in used):
            used += ['wing_left', 'wing_right']     # both wings, whichever is used
        self.used_signals = list(dict.fromkeys(used))
        self.stepping = bool(self.used_signals or self.rule_keys)
        # the other things to store, and what to put where a test has none:
        # nothing for words, and not a number for numbers
        self.extra = {}
        for test in every:
            for key, val in test['data'].items():
                if isinstance(val, (str, bytes)):
                    self.extra[key] = b''
                else:
                    self.extra.setdefault(key, np.nan)
        return keys

    def frames_of(self, test, freq):
        """The number of frames of a test. The first frame of a test
        only starts it, so a test that lasts one round of something
        has one frame more than the round."""
        shown, duration = test['shown'], test['duration']
        if duration == 'light':
            return test['light'].frames(freq) + 1
        if isinstance(duration, str):
            # one round of the jitter, or one pass of the path (the longest, if there are several)
            return max((mot[duration].frames if duration == 'jitter' else mot[duration].frames(freq))
                       for mot in shown.values() if mot[duration] is not None) + 1
        return int(round(duration * freq)) if np.isfinite(duration) else np.inf

    def lists(self, test, label, is_test, number=0):
        """The frames, starts, middles and ends of a test, as the
        scheduler takes them."""
        hc, tracker = self.hc, self.tracker
        camera, window = hc.camera, hc.window
        freq = hc.scheduler.freq
        dev = self.devices
        shown = test['shown']
        num_frames = self.frames_of(test, freq)
        rises = {}
        starts, said = [], []
        # what runs on every frame before the virtual objects turn, and after
        before, after, extra_ends = [], [], []
        for name, mot in shown.items():
            # a spot is put at its place first, further down
            if self.items[name].follow != 'place':
                starts.append([self.items[name].stim.switch, not mot['hidden']])
        info = {}
        moves = []
        for name, item in self.items.items():
            mot = shown.get(name)
            gain = item.gain if mot is None else mot['gain']
            moves.append([item.virtual.set_motion_parameters, gain, self.anchor_of(mot)])
            info[f"{name}_gain"] = gain if mot is not None else np.nan
            if mot is None:
                for key in self.keys[name]:
                    if key == 'jitter':
                        for part in ('amplitude', 'hold', 'speed'):
                            info[f"{name}_jitter_{part}"] = np.nan
                    if key in ('jitter', 'path'):
                        for part in ('azimuths', 'elevations'):
                            info[f"{name}_{part}"] = np.array([np.nan])
                    if key in ('wave', 'path', 'anchor'):
                        info[f"{name}_{key}"] = b''
                    elif key not in ('jitter', 'position'):
                        info[f"{name}_{key}"] = False if key == 'shown' else np.nan
                continue
            said.append(f"{name} gain {gain:g}")
            if mot['anchor'] != 'test':
                said.append(f"{name} lined up with the {mot['anchor']}")
            # the angles to add on each frame (radians)
            offsets = None
            if mot['velocity']:
                ticks = np.arange(num_frames)
                if mot['delay']:
                    ticks = np.maximum(ticks - int(round(mot['delay'] * freq)), 0)
                offsets = ticks * np.radians(mot['velocity']) / freq
                said.append(f"{name} velocity {mot['velocity']:g} deg/s"
                            + (f" after {mot['delay']:g} s" if mot['delay'] else ''))
            for more, what in ((mot['angles'], None), (mot['wave'], 'wave')):
                if more is None:
                    continue
                if what == 'wave':
                    said.append(f"{name} {more.params['kind']} {more.params['amplitude']:g} deg")
                    more = more.values(freq, num_frames)
                more = np.radians(more)
                offsets = more if offsets is None else wrapped_sum(offsets, more, num_frames)
            if mot['start']:
                offsets = np.array([0.]) if offsets is None else offsets
                offsets = offsets + np.radians(mot['start'])
            if item.follow == 'place':
                # where the spot is on each frame. set_ry turns a stimulus
                # to the left, and azimuths count to the right
                if mot['path'] is not None:
                    turns, rises[name] = mot['path'].path(freq)
                    turns, rises[name] = turns + mot['azimuth'], rises[name] + mot['elevation']
                    if np.abs(rises[name]).max() > 90:
                        raise ValueError(f"{name}: the path goes past an elevation of 90")
                    said.append(f"{name} on a path of {len(turns)} frames")
                else:
                    turns, rises[name] = place_path(mot['azimuth'], mot['elevation'], mot['jitter'], freq)
                    said.append(f"{name} at {mot['azimuth']:g}, {mot['elevation']:g}")
                offsets = wrapped_sum(offsets, -np.radians(turns), num_frames)
                if mot['jitter'] is not None:
                    par, reach = mot['jitter'].params, max(mot['jitter'].reach(freq))
                    said.append(f"{name} jitter {par['speed']:g} deg/s, within {reach:.1f} deg"
                                if par['sets'] == 'velocity' else f"{name} jitter {par['amplitude']:g} deg")
            # how the fly travels: the step of each frame, along its own axes
            step = travel(mot)
            if offsets is not None or step is not None:
                moves.append([item.virtual.add_motion, offsets, step, mot['relative']])
            if step is not None:
                said.append(f"{name} " + ', '.join(f"{key} {mot[key]:g}" for key in ('thrust', 'slip', 'lift')
                                                 if mot[key] is not None)
                            + (f", {mot['direction']:g} deg to the right" if mot['direction'] else '')
                            + ('' if mot['relative'] else ', along the heading at the start'))
            if mot['pitch'] or mot['roll']:
                # the world turns the other way: down when the fly pitches up
                after.append([self.tilt, item, -np.radians(mot['pitch']) / freq, np.radians(mot['roll']) / freq])
                extra_ends.append([self.level, item])
                starts.append([self.level, item])
                said.append(f"{name} pitch {mot['pitch']:g}, roll {mot['roll']:g} deg/s")
            if mot['wingbeat']:
                before.append([self.steer, item, mot['wingbeat']])
                said.append(f"{name} wingbeat {mot['wingbeat']:g}")
            if hasattr(item, 'image'):
                # the pattern of a cylinder, with its blur (in columns) and its contrast
                cols = mot['blur'] * item.image.shape[1] / 360.
                level = mot['contrast']
                if isinstance(level, Wave):
                    levels = np.round(level.values(freq, num_frames), 2)
                    # the middles start at frame 1, with the first value
                    after.append([self.dress, item, cols, np.roll(levels, 1)])
                    starts.append([self.dress, item, cols, float(levels[0])])
                    said.append(f"{name} contrast dips by {level.params['amplitude']:g}")
                else:
                    starts.append([self.dress, item, cols, level])
                    if level != 1:
                        said.append(f"{name} contrast {level:g}")
                if mot['blur']:
                    said.append(f"{name} blur {mot['blur']:g} deg")
                if item.dressed != (0., 1.) or mot['blur'] or level != 1:
                    extra_ends.append([self.dress, item])
            for key in self.keys[name]:
                if key == 'shown':
                    info[f"{name}_shown"] = True
                elif key in ('thrust', 'slip', 'lift'):
                    info[f"{name}_{key}"] = np.nan if mot[key] is None else mot[key]
                elif key in ('delay', 'wingbeat'):
                    info[f"{name}_{key}"] = mot[key]
                elif key == 'relative':
                    info[f"{name}_relative"] = float(mot['relative'])
                elif key == 'anchor':
                    info[f"{name}_anchor"] = mot['anchor'].encode('utf-8')
                elif key == 'contrast':
                    level = mot['contrast']
                    info[f"{name}_contrast"] = (1 - level.params['amplitude']) if isinstance(level, Wave) else level
                elif key == 'wave':
                    info[f"{name}_wave"] = (b'' if mot['wave'] is None
                                           else json.dumps(mot['wave'].params, sort_keys=True).encode('utf-8'))
                elif key in ('jitter', 'path'):
                    if key == 'jitter':
                        # the steps, and where they put the spot on each frame
                        # (radians, to the right of the place that the gain
                        # gives it and up): the plan, whatever the fly did
                        steps = mot['jitter']
                        numbers = {} if steps is None else dict(steps.params)
                        # the one of the two that the jitter does not use is left out
                        numbers.pop('amplitude' if numbers.get('sets') == 'velocity' else 'speed', None)
                        for part in ('amplitude', 'hold', 'speed'):
                            info[f"{name}_jitter_{part}"] = numbers.get(part, np.nan)
                    else:
                        info[f"{name}_path"] = (b'' if mot['path'] is None
                                               else json.dumps(mot['path'].params, sort_keys=True).encode('utf-8'))
                    # as many as the frames that are drawn: all but the first
                    frames = np.arange(max(num_frames - 1, 1) if np.isfinite(num_frames) else len(turns))
                    info[f"{name}_azimuths"] = np.radians(turns[frames % len(turns)])
                    info[f"{name}_elevations"] = np.radians(rises[name][frames % len(rises[name])])
                elif key != 'position':
                    info[f"{name}_{key}"] = np.radians(mot[key])
        # the changes that a trigger sets off, and what is stored about them
        rules = {rule.name: rule for rule in test['rules']}
        for rule_name, parts in self.rule_keys.items():
            rule = rules.get(rule_name)
            numbers = {'duration': np.nan, 'delay': np.nan, 'refractory': np.nan}
            numbers.update({key: np.nan for key in parts})
            if rule is not None:
                numbers.update(delay=rule.delay, refractory=rule.refractory,
                               duration=np.nan if rule.duration is None else rule.duration)
                numbers.update(rule.trigger.params())
                does = []
                for stim, chg in rule.changes.items():
                    if chg['gain'] is not None:
                        numbers[f"{stim}_gain"] = chg['gain']
                        does.append(f"{stim} gain {chg['gain']:g}")
                    if chg['shown'] is not None:
                        numbers[f"{stim}_shown"] = float(chg['shown'])
                        does.append(f"{stim} {'shown' if chg['shown'] else 'hidden'}")
                said.append(f"when {rule_name}: {', '.join(does)}"
                            + ('' if rule.duration is None else f" for {rule.duration:g} s"))
            for key, val in numbers.items():
                info[f"{rule_name}_{key}"] = val
        # ---- what the test has of its own, and the devices
        ground = test['background']
        if isinstance(ground, Sequence):
            levels = ground.values(freq, num_frames)
            after.append([window.set_bg, np.roll(np.stack([levels] * 3 + [np.ones(len(levels))], axis=1), 1, axis=0)])
            said.append(f"background {ground.params['kind']}")
        elif ground is not None:
            starts.append([window.set_bg, ground])
            said.append(f"background {', '.join(f'{val:g}' for val in ground[:3])}")
        if ground is not None:
            extra_ends.append([window.set_bg, self.background])
        if 'background' in self.test_keys:
            info['background'] = np.array(ground if isinstance(ground, list) else [np.nan] * 4, dtype=float)
        lit = None       # the level of the light on each frame, if it has a sequence
        light = dev['light']
        if light:
            does, index = test['light'], light['index']
            if isinstance(does, Sequence):
                lit = does.values(freq, num_frames)
                said.append(f"light {does.params['kind']}")
            elif isinstance(does, str):
                # on for a step one way, off for a step the other
                lit = (shown[does]['wave'].steps(freq, num_frames) > 0).astype(float)
                said.append(f"light follows {does}")
            elif does is not None:
                starts.append([window.set_ref, index, (int(round(255 * float(does))),) * 3])
            elif light['mode'] == 'on' and is_test:
                starts.append([window.set_ref, index, (255, 255, 255)])
            elif light['mode'] == 'number' and is_test and np.isfinite(num_frames):
                # the scheduler takes one entry of an array for each frame
                # (a flash every 10 frames: no more of them than fit in the test)
                count = min(number + 1, max((int(num_frames) - 3) // 10 - 1, 0))
                flashes = number_flashes(count, int(num_frames))
                # the middles start at frame 1, with the flash that marks the start
                after.append([window.set_ref, index, np.roll(flashes, 1, axis=0)])
            if lit is not None:
                # the middles start at frame 1, with the first value
                lit = np.roll(lit, 1)
                colors = np.repeat(np.round(255 * lit).astype(int)[:, None], 3, axis=1)
                after.append([window.set_ref, index, colors])
            extra_ends.append([window.set_ref, index, (0, 0, 0)])
        if 'light' in self.test_keys:
            does = test['light']
            info['light'] = (json.dumps(does.params, sort_keys=True) if isinstance(does, Sequence)
                             else '' if does is None else str(does)).encode('utf-8')
        daq = dev['daq']
        if daq:
            if daq['sequence'] and lit is not None:
                after.append([self.daq_write, np.round(daq['value'] * lit).astype(int)])
                extra_ends.append([self.daq_write, 0])
            elif daq['pulse'] and is_test:
                starts.append([self.daq_write, daq['value']])
                extra_ends.append([self.daq_write, 0])
        if dev['odor']:
            odor = test['odor']
            if odor is True:
                starts.append([self.valve, 1])
                said.append("odor")
            elif odor:
                if not np.isfinite(num_frames):
                    raise ValueError("a test without an end has the odor on or off, and no times for it")
                times = np.arange(num_frames) / float(freq)
                after.append([self.valve, ((times >= odor[0]) & (times < odor[1])).astype(int)])
                starts.append([self.valve, int(odor[0] <= 0)])
                said.append(f"odor from {odor[0]:g} to {odor[1]:g} s")
            else:
                starts.append([self.valve, 0])
            extra_ends.append([self.valve, 0])
        if 'odor' in self.test_keys:
            odor = test['odor']
            info['odor_on'], info['odor_off'] = ((0., np.inf) if odor is True else (np.nan, np.nan)
                                                 if not odor else (float(odor[0]), float(odor[1])))
        if dev['keys']:
            starts.append([self.keys_on])
            extra_ends.append([self.keys_off])
            if dev['keys']['thrust']:
                # forwards is the way the view faces, which the keys turn
                after.append([window.inc_thrust, -float(dev['keys']['thrust'])])
        starts.append([print, f"{self.name}, {label}: " + ', '.join(said)])
        if dev['camera']:
            starts.append([camera.import_config])
        starts += moves
        for name, mot in shown.items():
            if self.items[name].follow == 'place':
                # the first frame of a test is drawn before its middles
                # run: without this the spot would show for that frame
                # where the test before left it
                starts.append([self.put, self.items[name], float(rises[name][0])])
                starts.append([self.items[name].stim.switch, not mot['hidden']])
        if self.stepping:
            starts.append([self.begin, test])
        starts += [[camera.clear_headings],
                   [window.record_start],
                   [self.mark_start]]
        middles = []
        if dev['camera']:
            # show the stimulus around the fly in the video display
            middles.append([camera.get_background, window.get_frame])
        middles += before
        if self.stepping:
            # get the newest heading, read the signals, let the triggers
            # act, and turn the virtual objects
            middles.append([self.step, self.heading_now])
        else:
            # get the newest heading and turn the virtual objects with it (radians)
            middles.append([tracker.update_objects, self.heading_now])
        # and turn the stimuli to match (degrees)
        for name in shown:
            item = self.items[name]
            if item.follow == 'ry':
                middles.append([item.stim.set_ry, item.virtual.get_angle_deg])
            elif item.follow == 'place':
                middles.append([item.stim.set_ry, item.virtual.get_angle_deg])
                # the scheduler gives an array one value for each frame. The
                # middles start at frame 1 and the virtual object at step 0,
                # so the elevations are moved on by one to stay in step
                middles.append([item.stim.set_rx, np.roll(np.asarray(rises[name], dtype=float), 1)])
            elif item.follow == 'pos_rot':
                middles.append([item.stim.set_pos_rot, item.virtual.get_pos_rot_deg])
        middles += after
        middles.append([window.record_frame])
        ends = [[self.finish]] if self.stepping else []
        ends += [[self.items[name].stim.switch, False] for name in shown]
        ends += [[item.virtual.clear_motion] for item in self.items.values()]
        ends += extra_ends
        # what was read and done on each frame
        for key in self.log_keys():
            if key in info:
                raise ValueError(f"{key} is the name of two things in the data: rename a signal or a trigger")
            info[key] = functools.partial(self.pop_log, key)
        for key, missing in self.extra.items():
            if key in info:
                raise ValueError(f"{key} is stored for every test already: give your data another name")
            val = test['data'].get(key, missing)
            # words are stored as bytes, which is what an h5 file takes
            info[key] = val.encode('utf-8') if isinstance(val, str) else val
        for name, item in self.items.items():
            info[f"{name}_orientation"] = item.virtual.get_angles
            if 'position' in self.keys[name]:
                info[f"{name}_position"] = item.virtual.get_positions
        info['start_test'] = self.get_start
        info['stop_test'] = time.time
        ends.append([tracker.add_test_data, window.record_stop, info, is_test])
        ends.append([window.reset_rot])
        for name in shown:
            if self.items[name].follow == 'pos_rot':
                ends.append([self.items[name].stim.reset_pos_rot])
                ends.append([self.items[name].virtual.reset_position])
        return (num_frames, starts + test['starts'], middles + test['middles'], ends + test['ends'])

    def put(self, item, rise):
        """Turn a spot to where its test starts, before it is shown.
        A virtual object starts a test at the heading of that moment,
        plus what the test adds on its first frame."""
        virtual, camera = item.virtual, self.hc.camera
        steps = getattr(virtual, 'angle_offsets', None)
        first = 0. if steps is None else float(np.ravel(steps[0])[0])
        # the newest measured heading. The smoothed one is no use here:
        # its filter starts afresh with every test, and its first values
        # can be far off
        start = float(virtual.start_angle)
        try:
            heading = float(camera.heading) if self.devices['camera'] else 0.
        except (TypeError, ValueError):
            heading = np.nan
        turned = (heading - start + np.pi) % (2 * np.pi) - np.pi if np.isfinite(heading) else 0.
        angle = virtual.position_gain * turned + start + float(virtual.offset) + first
        item.stim.set_ry(np.degrees(angle))
        item.stim.set_rx(rise)

    # ---- while a test with triggers runs
    def log_keys(self):
        """The data that are stored for every frame: the signals, and
        whether each change is on."""
        return self.used_signals + [f"{name}_on" for name in self.rule_keys]

    def pop_log(self, key):
        vals = np.array(self.log.get(key, []), dtype=float)
        self.log[key] = []
        return vals * (signals[key].scale if key in signals else 1.)

    def begin(self, test):
        """A test starts: nothing is on and the triggers start afresh."""
        freq = self.hc.scheduler.freq
        self.current = test
        self.log = {key: [] for key in self.log_keys()}
        self.states = []
        for rule in test['rules']:
            rule.trigger.reset(freq)
            self.states.append({'rule': rule, 'phase': 'ready', 'left': 0, 'armed': True, 'on': False})

    def step(self, heading):
        """One frame: read the signals, let the triggers act, and turn
        the virtual objects with the heading."""
        self.heading = heading
        playback = self.hc.camera.playback
        values = {}

        def read(name):
            if name not in values:
                try:
                    values[name] = float(signals[name].func(self))
                except (TypeError, ValueError):
                    values[name] = np.nan
            return values[name]

        for name in self.used_signals:
            # a recording that is played back has no camera to read
            self.log[name].append(np.nan if playback is not None else read(name))
        on = {}
        for state in self.states:
            rule = state['rule']
            if playback is not None:
                # what it did in the recording, in place of working it out
                stored = playback.value(f"{rule.name}_on")
                if stored is not None and bool(stored) != state['on']:
                    self.apply(state, bool(stored), gains=False)
            else:
                self.advance(state, rule.trigger.check(read))
            on[rule.name] = state['on']
        for name in self.rule_keys:
            self.log[f"{name}_on"].append(1. if on.get(name) else 0.)
        self.tracker.update_objects(heading)

    def advance(self, state, hit):
        """Move a change on by one frame, given its trigger."""
        rule, freq = state['rule'], self.hc.scheduler.freq
        if state['phase'] == 'ready':
            if not hit:
                state['armed'] = True
            elif state['armed']:
                state['armed'] = False
                state['left'] = int(round(rule.delay * freq))
                state['phase'] = 'waiting'
        if state['phase'] == 'waiting':
            if state['left'] <= 0:
                self.apply(state, True)
                state['phase'] = 'on'
                state['left'] = 0 if rule.duration is None else max(int(round(rule.duration * freq)), 1)
                return
            state['left'] -= 1
        elif state['phase'] == 'on':
            state['left'] -= 1
            if (rule.duration is None and not hit) or (rule.duration is not None and state['left'] <= 0):
                self.apply(state, False)
                state['left'] = int(round(rule.refractory * freq))
                state['phase'] = 'resting' if state['left'] > 0 else 'ready'
        elif state['phase'] == 'resting':
            state['left'] -= 1
            if state['left'] <= 0:
                state['phase'] = 'ready'

    def apply(self, state, on, gains=True):
        """Make the changes of a when(...), or take them back."""
        for name, chg in state['rule'].changes.items():
            item, mot = self.items[name], self.current['shown'][name]
            if gains and chg['gain'] is not None:
                item.virtual.change_gain(chg['gain'] if on else mot['gain'])
            if chg['shown'] is not None:
                item.stim.switch(chg['shown'] if on else not mot['hidden'])
        state['on'] = on

    def finish(self):
        """A test ends: take back whatever is still on."""
        for state in self.states:
            if state['on']:
                self.apply(state, False)
        self.states = []


def not_added():
    """The experiments that were made and never added to the scheduler
    (their script does not end with exp.add())."""
    return [exp for exp in made if not exp.added]


kinds['stimulus']['cylinder'] = Experiment.cylinder
kinds['stimulus']['points'] = Experiment.points
kinds['stimulus']['spot'] = Experiment.spot
kinds['stimulus']['patch'] = Experiment.patch
kinds['stimulus']['sphere'] = Experiment.sphere
# a kind that has a place: its tests can give an azimuth, an elevation and a jitter
Experiment.spot.placed = True
Experiment.patch.placed = True
Experiment.sphere.placed = True
# and the one whose tests can give a subspace
Experiment.sphere.gratings = True


# ----------------------------------------------- scripts from a description
MOTION_KEYS = ('gain', 'velocity', 'start', 'anchor', 'delay', 'wave', 'angles', 'thrust', 'slip', 'lift',
               'direction', 'relative', 'pitch', 'roll', 'hidden', 'azimuth', 'elevation', 'jitter', 'path',
               'blur', 'contrast', 'wingbeat', 'subspace')
RULE_KEYS = ('duration', 'delay', 'refractory')
CHANGE_KEYS = ('gain', 'shown')
# the keys of a motion that are one number, and those of them that can also be left to what they are
NUMBER_KEYS = ('gain', 'velocity', 'start', 'delay', 'thrust', 'slip', 'lift', 'direction', 'pitch', 'roll',
               'azimuth', 'elevation', 'blur', 'wingbeat')
NONE_KEYS = ('gain', 'thrust', 'slip', 'lift')


def number_flashes(count, num_frames, dist=10, ends=255, each=96):
    """The colors of a reference light that counts out a number, one
    row of red, green and blue (0 to 255) for each frame of a test: a
    bright green flash on the first frame and on the one before the
    last, and count dimmer ones in between, dist frames apart from
    frame 2 * dist on. This is the pattern that tools.test_num_flash
    made when the recordings so far were taken; that function has
    since changed, and the pattern is kept here so that a light means
    the same in old and new recordings."""
    flashes = np.zeros((int(num_frames), 3), dtype=int)
    for i in range(int(count)):
        flashes[(i + 2) * dist, 1] = each
    flashes[0, 1] = ends
    flashes[-2, 1] = ends
    return flashes


def a_number(what, val, words=(), none=False):
    """Refuse a value of a description that is not one number, so
    that a slip of the keys shows when the script is made and not
    when it is loaded.

    Parameters
    ----------
    what : str
        The key, for the words of the error.
    val
        The value.
    words : list of str
        Words that it can be in place of a number.
    none : bool, default=False
        Whether it can be None.
    """
    if (val is None and none) or (isinstance(val, str) and val in words) or isinstance(val, Code):
        # a piece of the script, like the variable of a loop, is checked where its values are
        return
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{what} is a number" + ''.join(f", or the word {word}" for word in words)
                         + f", and not {val!r}")
# what is given as the arguments of a function: the key, and the function
MADE_BY = {'jitter': 'jitter', 'wave': 'wave', 'path': 'tracks', 'contrast': 'wave',
           'light': 'sequence', 'background': 'sequence', 'subspace': 'subspace'}
GROUP_KEYS = ('vary', 'fixed', 'places', 'choose', 'about', 'when')


def call(name, args):
    """The text of a call, like bar(width=30, value=0)."""
    return f"{name}({', '.join(f'{key}={val!r}' for key, val in args.items())})"


def places_of(spec):
    """The places of a description: for each stimulus that has them,
    the list of (azimuth, elevation) pairs."""
    out = {}
    for stim_name, where in (spec.get('places') or {}).items():
        if isinstance(where, dict):
            where = dict(where)
            kind = where.pop('kind', 'hex_lattice')
            if kind != 'hex_lattice':
                raise ValueError(f"places of {stim_name}: there is a hex_lattice, and no {kind}")
            out[stim_name] = hex_lattice(**where)
        else:
            try:
                out[stim_name] = [(float(az), float(el)) for az, el in where]
            except (TypeError, ValueError):
                raise ValueError(f"places of {stim_name}: give the arguments of hex_lattice, "
                                 f"or a list of [azimuth, elevation] pairs") from None
        if not out[stim_name]:
            raise ValueError(f"places of {stim_name}: there is no place in that range")
    return out


def groups_of(spec):
    """The groups of tests of a description. Each is a dict with vary,
    fixed, places, choose, about and when. A description without
    "tests" is one group; with it, what the description has as fixed
    is in every group, unless the group says otherwise. The when of a
    group is None if it has none of its own: then the when of the
    description holds for it."""
    shared = dict(spec.get('fixed') or {})
    if spec.get('tests'):
        for key in ('vary', 'places', 'choose'):
            if spec.get(key):
                raise ValueError(f"a description with \"tests\" has its {key} in them, one for each group")
        out = []
        for num, group in enumerate(spec['tests']):
            unknown = set(group) - set(GROUP_KEYS)
            if unknown:
                raise ValueError(f"group {num + 1} of the tests has no {', '.join(sorted(unknown))}. "
                                 f"A group has {', '.join(GROUP_KEYS)}")
            out.append({'vary': dict(group.get('vary') or {}), 'fixed': {**shared, **(group.get('fixed') or {})},
                        'places': dict(group.get('places') or {}), 'choose': dict(group.get('choose') or {}),
                        'about': group.get('about', ''),
                        'when': None if group.get('when') is None else list(group['when'])})
        return out
    return [{'vary': dict(spec.get('vary') or {}), 'fixed': shared, 'places': dict(spec.get('places') or {}),
             'choose': dict(spec.get('choose') or {}), 'about': '', 'when': None}]


def check_choices(group, number=None):
    """Refuse a group of tests that says something about a stimulus
    by its own name while a choice of the group stands for it too:
    the test of that stimulus would say two things about it, and the
    other tests would show it next to the one that was chosen.

    Parameters
    ----------
    group : dict
        One of what groups_of gives.
    number : int, optional
        Which group it is, for the words of the error.
    """
    where = '' if number is None else f"group {number} of the tests: "
    taken = {}
    for alias, names in group['choose'].items():
        for stim in names:
            if stim in taken:
                raise ValueError(f"{where}{stim} is in the choices {taken[stim]} and {alias}: "
                                 f"a stimulus goes into one choice")
            taken[stim] = alias
    for part in ('vary', 'fixed', 'places'):
        for key in group[part]:
            stim = key.split('.')[0]
            if stim in taken:
                alias = taken[stim]
                raise ValueError(f"{where}{key} is about {stim} alone, and the choice {alias} already stands for it "
                                 f"(one of {', '.join(group['choose'][alias])}). Say it about the choice, as "
                                 f"{alias}{key[len(stim):]}, or take {key} out")


def rules_by_trigger(rules, trigger_names):
    """The entries of a "when", by the name of their trigger."""
    out = {}
    for rule in rules:
        if rule.get('trigger') not in trigger_names:
            raise ValueError(f"when: there is no trigger called {rule.get('trigger')}")
        if rule['trigger'] in out:
            raise ValueError(f"when: {rule['trigger']} is there twice. Put all that it sets in one entry")
        out[rule['trigger']] = rule
    return out


def group_size(group):
    """The number of tests of a group, and how it comes about."""
    sizes = [(f"{len(names)} of {alias}", len(names)) for alias, names in group['choose'].items()]
    sizes += [(f"{len(where)} places", len(where)) for where in places_of(group).values()]
    sizes += [(str(len(vals)), len(vals)) for vals in group['vary'].values()]
    return int(np.prod([size for _, size in sizes])) if sizes else 1, ' x '.join(text for text, _ in sizes) or '1'


def count_tests(spec):
    """The number of tests that a description makes."""
    return sum(group_size(group)[0] for group in groups_of(spec))


# a test that lasts one round of something gets this many frames more
# on a page, which starts it a few ms after it was told to
PAGE_MARGIN = 3


def span(seconds):
    """A time in words: 26 s, 12 min 5 s, 1 h 3 min."""
    if not np.isfinite(seconds):
        return 'no end'
    if seconds < 59.95:
        return f"{float(f'{seconds:.3g}'):g} s"
    seconds = int(round(seconds))
    if seconds < 3600:
        return f"{seconds // 60} min" + (f" {seconds % 60} s" if seconds % 60 else '')
    minutes = int(round(seconds / 60.))
    return f"{minutes // 60} h" + (f" {minutes % 60} min" if minutes % 60 else '')


def estimate(spec, freq=120., page=None, pause=.1):
    """How long an experiment takes, from its description.

    Every test runs once, in a random order, with the rest before it,
    and nothing in a test changes how long it is. So the length of
    the experiment is the sum of its tests and as many rests, the
    same on every run. Two things move it:

    * A test that lasts one round of something (the durations
      'jitter', 'path' and 'light') is counted in frames, and so its
      seconds go with the frames a second. A page ends such a test
      when it has drawn all the frames, or half its time and half a
      second late at the most: that gives `most`.
    * In the window of run_magno.py a frame that is late makes the
      experiment longer, since the frames are counted there for
      every test. That is not in these numbers.

    What comes before the first test and after the last (starting
    the camera, saving the file) is not in them either.

    Parameters
    ----------
    spec : dict
        The description, as script takes it.
    freq : float, default=120
        The frames a second: --freq of run_magno.py and run_web.py.
    page : bool, optional
        True for the pages of run_web.py, False for the window of
        run_magno.py. As it is, a description with the devices of
        the phone is taken to be for a page.
    pause : float, default=0.1
        The seconds between two tests in the window, for a
        description without a rest (run_magno.py takes 0.1).
        On a page there is nothing between them then.

    Returns
    -------
    dict
        tests     the number of tests
        lengths   the seconds of each, in the order of expand
                  (numpy.inf for a test without an end)
        counted   how many of them are counted in frames
        rest      the seconds between two tests
        of_tests  the seconds of all the tests
        of_rests  the seconds of all that is between them
        seconds   both together
        most      the same, with every test that is counted in
                  frames as late as a page lets it be
        freq, page   as they were taken
        words     all of this in a line
    """
    freq = float(freq)
    if not freq > 0:
        raise ValueError("freq is the frames a second: a number above 0")
    if page is None:
        dev = spec.get('devices')
        page = (dev if isinstance(dev, str) else (dev or {}).get('preset')) == 'phone'
    stim_names = [stim['name'] for stim in spec.get('stimuli') or []]
    trigger_names = [trig['name'] for trig in spec.get('triggers') or []]
    shared = spec.get('duration', 10.)
    rounds = {}

    def frames_of(key, args):
        """The frames of one round of a jitter, a path or a light."""
        if not isinstance(args, dict):
            raise ValueError(f"a test with the duration {key!r} needs a {key} that has a round: "
                             f"the arguments of build.{MADE_BY[key]}")
        mark = (key, json.dumps(args, sort_keys=True, default=str))
        if mark not in rounds:
            if key == 'jitter':
                rounds[mark] = as_jitter(args).frames
            elif key == 'subspace':
                rounds[mark] = as_subspace(args).frames
            else:
                rounds[mark] = (as_path(args) if key == 'path' else as_sequence(args)).frames(freq)
        return rounds[mark]

    def length(values, rules, default):
        """The seconds of a test, and whether they are counted in frames."""
        what = sorted_out(values, stim_names, rules, trigger_names)
        duration = what['test'].get('duration', default)
        if isinstance(duration, str) and duration == 'endless':
            return np.inf, False
        if isinstance(duration, str):
            if duration not in ('jitter', 'path', 'light', 'subspace'):
                raise ValueError(f"a duration is a number of seconds, 'endless', 'jitter', 'path', 'light' or "
                                 f"'subspace', and not {duration!r}")
            if duration == 'light':
                frames = frames_of('light', what['test'].get('light'))
            else:
                each = [frames_of(duration, mot[duration]) for mot in what['motions'].values()
                        if mot.get(duration) is not None]
                if not each:
                    raise ValueError(f"a test with the duration {duration!r} needs a stimulus with a {duration}")
                frames = max(each)
            # the first frame of a test in the window only starts it
            return (frames + (PAGE_MARGIN if page else 1)) / freq, True
        a_number('duration', duration)
        duration = float(duration)
        if not duration > 0:
            raise ValueError("a duration is above 0")
        if page or not np.isfinite(duration):
            return float(duration), False
        return int(round(duration * freq)) / freq, False

    def late(seconds, counted):
        """As long as a page waits for the frames of a test."""
        return 1.5 * seconds + .5 if counted and page else seconds

    tests = [length(values, rules, shared) for values, rules in expanded(spec)]
    lengths = [seconds for seconds, _ in tests]
    rest = spec.get('rest')
    if rest is not None:
        values = dict(rest.get('fixed') or {})
        values['duration'] = rest.get('duration', 3.)
        between = length(values, {}, 3.)
    else:
        between = (0. if page else float(pause), False)
    # the window names each test with a frame of its own
    more = 0. if page else 1. / freq
    count = len(tests)
    of_tests, of_rests = float(sum(lengths)), count * (between[0] + more)
    out = {'tests': count, 'lengths': lengths, 'counted': sum(1 for _, counted in tests if counted),
           'rest': between[0], 'of_tests': of_tests, 'of_rests': of_rests, 'seconds': of_tests + of_rests,
           'most': float(sum(late(*test) for test in tests)) + count * (late(*between) + more),
           'freq': freq, 'page': bool(page)}
    if not np.isfinite(out['seconds']):
        words = "a test without an end: it runs until it is stopped"
    else:
        words = f"about {span(out['seconds'])} in all"
        if of_rests >= .05 and count:
            words += (f": {span(of_tests)} of tests and {span(of_rests)} "
                      + ('of rests' if rest is not None else 'between them'))
        if out['counted'] or between[1]:
            words += f", at {freq:g} frames a second"
        if out['most'] > out['seconds'] + .5:
            words += f" (up to {span(out['most'])} on a page that drops frames)"
    out['words'] = words
    return out


def renamed(key, chosen):
    """A key with the stimulus that was chosen in place of the name of
    the choice: choice.gain, and trigger.choice.gain."""
    parts = key.split('.')
    if parts[0] in chosen:
        parts[0] = chosen[parts[0]]
    elif len(parts) == 3 and parts[1] in chosen and parts[2] in CHANGE_KEYS:
        parts[1] = chosen[parts[1]]
    return '.'.join(parts)


def expand(spec):
    """Every test of a description, in the order that script() makes
    them. Each is a dict of what the test says: the keys are those of
    vary and fixed (stimulus.what and so on), with the stimulus that
    was chosen in place of the name of a choice."""
    return [values for values, _ in expanded(spec)]


def expanded(spec):
    """Every test of a description, as expand gives them, each with
    the changes that hold for it: (values, rules), where rules has
    the entry of "when" of each trigger, by its name, with the
    stimulus that was chosen in place of the name of a choice."""
    out = []
    trigger_names = [trig['name'] for trig in spec.get('triggers') or []]
    shared = rules_by_trigger(spec.get('when') or [], trigger_names)
    groups = groups_of(spec)
    for num, group in enumerate(groups):
        check_choices(group, num + 1 if len(groups) > 1 else None)
        rule_map = shared if group['when'] is None else rules_by_trigger(group['when'], trigger_names)
        where = places_of(group)
        loops = [[('choose', alias, name) for name in names] for alias, names in group['choose'].items()]
        loops += [[('place', stim, place) for place in places] for stim, places in where.items()]
        loops += [[('vary', key, val) for val in vals] for key, vals in group['vary'].items()]
        for combo in itertools.product(*loops):
            values, chosen = dict(group['fixed']), {}
            for kind, key, val in combo:
                if kind == 'choose':
                    chosen[key] = val
                elif kind == 'place':
                    values[f"{key}.azimuth"], values[f"{key}.elevation"] = val
                else:
                    values[key] = val
            values = {renamed(key, chosen): val for key, val in values.items()}
            if isinstance(values.get('light'), str) and values['light'] in chosen:
                values['light'] = chosen[values['light']]
            rules = {name: dict(rule, set={renamed(key, chosen): val for key, val in (rule.get('set') or {}).items()})
                     for name, rule in rule_map.items()}
            out.append((values, rules))
    return out


def sorted_out(values, stim_names, rule_of=None, triggers=()):
    """What the keys of a test are about. From a dict of key and
    value, as expand gives it, this makes

        motions   for each stimulus, the arguments of its motion
        test      duration, background, light and odor, if given
        rules     for each trigger, its duration, delay and refractory
        changes   for each trigger and stimulus, the gain and shown

    A key with a third part, like bar.wave.frequency, is one argument
    of what is made by a function (a wave, a jitter, a path, a
    sequence), and goes into the dict of those arguments.
    """
    rule_of = rule_of or {}
    out = {'motions': {}, 'test': {}, 'rules': {name: {} for name in rule_of},
           'changes': {name: {} for name in rule_of}}

    def put(target, key, parts, val):
        if not parts:
            target[key] = dict(val) if isinstance(val, dict) else val
            return
        if key == 'data' and len(parts) == 1:
            # one of the things to store with the test, as in "data.side": ["left", "right"]
            if not isinstance(target.get(key), dict):
                target[key] = {}
            target[key][parts[0]] = val
            return
        if key not in MADE_BY or len(parts) > 1:
            raise ValueError(f"{key}.{'.'.join(parts)}: only {', '.join(MADE_BY)} have parts of their own")
        if not isinstance(target.get(key), dict):
            target[key] = {}
        target[key][parts[0]] = val

    # the whole things first, so that their parts can be changed after
    for full in sorted(values, key=lambda key: key.count('.')):
        val, parts = values[full], full.split('.')
        if parts[0] in stim_names:
            if len(parts) < 2 or parts[1] not in MOTION_KEYS:
                raise ValueError(f"{full}: a stimulus has a {', '.join(MOTION_KEYS)}"
                                 + (f", and no {parts[1]}" if len(parts) > 1 else ''))
            if len(parts) == 2 and parts[1] in NUMBER_KEYS:
                a_number(full, val, words=('random',) if parts[1] == 'start' else (), none=parts[1] in NONE_KEYS)
            put(out['motions'].setdefault(parts[0], {}), parts[1], parts[2:], val)
        elif parts[0] in TEST_KEYS:
            put(out['test'], parts[0], parts[1:], val)
        elif parts[0] in rule_of:
            if len(parts) == 2 and parts[1] in RULE_KEYS:
                a_number(full, val, none=parts[1] == 'duration')
                out['rules'][parts[0]][parts[1]] = val
            elif len(parts) == 3 and parts[1] in stim_names and parts[2] in CHANGE_KEYS:
                out['changes'][parts[0]].setdefault(parts[1], {})[parts[2]] = val
            else:
                raise ValueError(f"{full}: after a trigger comes {', '.join(RULE_KEYS)}, "
                                 f"or a stimulus and one of {', '.join(CHANGE_KEYS)}")
        elif parts[0] in triggers:
            raise ValueError(f"{full}: {parts[0]} sets nothing off. Give it an entry in \"when\"")
        else:
            raise ValueError(f"{full}: there is no stimulus or trigger called {parts[0]}, "
                             f"and a test has a {', '.join(TEST_KEYS)}")
    return out


def reference(group, kind):
    """How a script calls a kind: build.grating, or my_file.checks for
    one that a file of your own added."""
    if kind not in kinds[group]:
        raise ValueError(f"there is no {group} of the kind {kind!r}. There is {', '.join(kinds[group])}. "
                         f"One of your own has to be in a file that the description lists in \"extras\"")
    func = kinds[group][kind]
    module = getattr(func, '__module__', None)
    return f"build.{kind}" if module == __name__ or module == 'holocore.build' else f"{module}.{func.__name__}"


def pattern_text(spec, names):
    """The text that makes a pattern from its description."""
    spec = dict(spec)
    kind = spec.pop('kind')
    if kind == 'window':
        source = spec.pop('of')
        if source not in names:
            raise ValueError(f"the window is of {source!r}, which is not a cylinder made before it")
        return f"{names[source]}.{call('window', spec)}"
    return call(reference('pattern', kind), spec)


def load_extras(names, folder=None):
    """Import the files of your own that a description lists, so that
    their kinds, signals and triggers are known.

    Parameters
    ----------
    names : list of str
        The names of the modules, as a script would import them: the
        file my_kinds.py is "my_kinds".
    folder : str, default=None
        Where they are: the folder of the experiments.
    """
    import importlib
    if folder and os.path.abspath(folder) not in [os.path.abspath(path) for path in sys.path if path]:
        sys.path.append(os.path.abspath(folder))
    for name in names:
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]*', name):
            raise ValueError(f"{name!r} is not the name of a module")
        importlib.import_module(name)


class Code(str):
    """A piece of a script: text that is written as it is, where a
    value would be written with its quotes."""

    def __repr__(self):
        return str(self)


def script(spec):
    """The text of an experiment script, from a description.

    The description is a dict (or what json.load gives from a file):

        {"name": "revolving fbar",
         "about": "A motion defined bar that revolves on a background.",
         "duration": 10,
         "stimuli": [
            {"name": "bg", "kind": "cylinder", "dist": 2,
             "pattern": {"kind": "random_stripes", "length": 512}},
            {"name": "bar", "kind": "cylinder", "order": 1,
             "pattern": {"kind": "window", "of": "bg", "width": 30, "center": 90}}],
         "vary": {"bg.gain": [-1, 0], "bar.gain": [-1, 0], "bar.velocity": [-180, 180]},
         "fixed": {"bar.start": 180},
         "rest": {"duration": 3, "fixed": {"bg.gain": -1}}}

    stimuli are made in this order. The kind is "cylinder" (with a
    pattern), "points", "spot", or one that a file of your own added;
    the other keys are the arguments of that kind. There is one test
    for every combination of the values in vary, each key being
    stimulus.what, with what an argument of build.motion (gain,
    velocity, start, delay, wave, thrust, slip, lift, direction,
    relative, pitch, roll, hidden, blur, contrast, wingbeat, and for
    a spot azimuth, elevation, jitter and path). fixed is the same
    for every test. A stimulus shows in the tests if vary or fixed
    has a key for it. Besides name, the keys of the experiment are
    the arguments of Experiment (duration, far, background, record,
    display, devices).

    A wave, a jitter, a path, a contrast that dips and a sequence are
    given as the arguments of build.wave, build.jitter, build.tracks
    and build.sequence, and one of those arguments can be varied or
    fixed by itself with a third part to the key:

         "fixed": {"bar.gain": 0, "bar.wave": {"kind": "triangle", "amplitude": 15, "delay": 2}},
         "vary": {"bar.wave.frequency": [1, 2, 4]}

    A test also has things of its own, with keys of one part:
    duration, background, light, odor and data (see Experiment.test).
    A duration of "endless" is a test that only ends when the
    experiment is aborted. data is more to store with the test, and
    one of its entries can vary as "data.side": ["left", "right"].

         "devices": {"preset": "phone"},
         "fixed": {"light": {"kind": "mseq", "power": 10}, "duration": "light"}

    Where a stimulus starts: "bar.start": 90 is 90 degrees from where
    the fly faces as the test starts, "bar.start": "random" draws an
    angle for each test, and "bar.anchor": "arena" (or "experiment")
    counts the start from a fixed direction in the room in place of
    the heading of the fly (see build.motion).

    A stimulus of the kind "spot" has an azimuth, an elevation and a
    jitter:

         "fixed": {"spot.gain": 0, "spot.jitter": {"amplitude": 4, "hold": 2}},
         "places": {"spot": {"spacing": 16, "azimuth": [-90, 90], "margin": 8}},
         "duration": "jitter"

    places makes a test for every place of a lattice (the arguments
    of build.hex_lattice, or a list of [azimuth, elevation] pairs),
    times the combinations of vary. The name in places can be that
    of a choice (see below): each stimulus of the choice is then
    shown at every place.

    choose makes a test for each of several stimuli in turn. The name
    of the choice then stands for the stimulus in the keys:

         "choose": {"edge": ["edge_on", "edge_off"]},
         "vary": {"edge.velocity": [-135, 135], "edge.blur": [0, 2.8, 11.2]}

    The light of a test can follow the choice too ("light": "edge"),
    and so can what a trigger sets ("set": {"edge.gain": 0}).

    Tests that are not one set of combinations go in groups. Each
    group has its own vary, fixed, places and choose, and what the
    description has as fixed is in every group. A group can also
    have a "when" of its own, in place of that of the description
    ("when": [] for a group that nothing changes in):

         "fixed": {"bg.gain": -1},
         "tests": [{"about": "the bar", "vary": {"bar.start": [0, 90, 180, 270]}},
                   {"about": "the background alone", "fixed": {"bg.wave": {"kind": "sine"}}}]

    For tests that change when something happens:

         "triggers": [{"name": "turn", "kind": "saccade", "by": "wings", "threshold": 12}],
         "when": [{"trigger": "turn", "duration": 0.2, "set": {"bar.gain": 0}}],
         "signals": ["wing_left", "wing_right"]

    A trigger has a name, a kind ("saccade", "threshold", "after" or
    one of your own) and the arguments of that kind. Each entry of
    when names its trigger, says what to set (stimulus.gain or
    stimulus.shown) and may have a duration, a delay and a
    refractory time. These can vary too: the keys are
    trigger.duration and trigger.stimulus.gain, as in
    "vary": {"turn.bar.gain": [-1, 0]}. signals lists the signals to
    store for every frame.

    "extras": ["my_kinds"] imports files of your own, from the folder
    of the experiments, that add kinds, signals or triggers.

    "keep": {"male": true} stores more about the experiment in its
    data file (see Experiment.keep).
    """
    spec = dict(spec)
    name = spec.pop('name')
    about = spec.pop('about', '')
    stimuli = spec.pop('stimuli')
    groups = groups_of(spec)
    for key in ('vary', 'fixed', 'places', 'choose', 'tests'):
        spec.pop(key, None)
    rest = spec.pop('rest', None)
    triggers = spec.pop('triggers', [])
    rules = spec.pop('when', [])
    recorded = spec.pop('signals', [])
    modules = spec.pop('extras', [])
    kept = spec.pop('keep', {})
    if spec.get('duration') == float('inf'):
        spec['duration'] = 'endless'
    known = ('duration', 'far', 'background', 'record', 'display', 'devices', 'end_background', 'folder')
    unknown = set(spec) - set(known)
    if unknown:
        raise ValueError(f"a description has no {', '.join(sorted(unknown))}")
    if spec.get('devices') is not None:
        # the same refusals as when the script runs, and the short way to write a set of them
        as_devices(spec['devices'])
        if isinstance(spec['devices'], dict) and set(spec['devices']) == {'preset'}:
            spec['devices'] = spec['devices']['preset']
    stim_names = [stim['name'] for stim in stimuli]
    for stim_name in stim_names:
        # as Experiment.stimulus refuses it when the script is loaded
        if stim_name in NOT_A_STIMULUS:
            raise ValueError(f"{stim_name!r} is something that a test has: give the stimulus another name")
    kind_of = {stim['name']: stim['kind'] for stim in stimuli}
    trigger_names = [trig['name'] for trig in triggers]
    for trig_name in trigger_names:
        if trig_name in stim_names or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', trig_name):
            raise ValueError(f"{trig_name!r} cannot be the name of a trigger: use letters, digits and _, "
                             f"and not the name of a stimulus")
    for sig in recorded:
        if sig not in signals:
            raise ValueError(f"there is no signal called {sig}. There is {', '.join(signals)}")
    # the changes, by the name of their trigger
    rule_of = rules_by_trigger(rules, trigger_names)
    # what varies is a list of values. Those that are numbers are checked here: a test
    # of the script has only the variable of the loop over them
    for group in groups:
        for full, vals in group['vary'].items():
            parts = full.split('.')
            for val in vals if isinstance(vals, (list, tuple)) else [vals]:
                if parts[0] in trigger_names:
                    if (len(parts) == 2 and parts[1] in RULE_KEYS) or (len(parts) == 3 and parts[2] == 'gain'):
                        a_number(full, val, none=parts[-1] == 'duration')
                elif len(parts) == 2 and parts[0] not in TEST_KEYS and parts[1] in NUMBER_KEYS:
                    a_number(full, val, words=('random',) if parts[1] == 'start' else (),
                             none=parts[1] in NONE_KEYS)

    lines = ['"""' + (about.strip() or name) + '', '',
             'Made by holocore.build from a description. It can be changed by hand',
             'like any other script: see "Writing an experiment" in the README.',
             '"""',
             'from holocore import build']
    lines += [f"import {module}" for module in modules]
    lines += ['',
              f"exp = {call('build.Experiment', {'name': name, **spec})}"]
    lines += [f"exp.keep({key!r}, {val!r})" for key, val in kept.items()]
    lines.append('')
    # the stimuli
    variables = {}
    for stim in stimuli:
        stim = dict(stim)
        stim_name, kind = stim.pop('name'), stim.pop('kind')
        if kind not in kinds['stimulus']:
            raise ValueError(f"{stim_name}: there is no stimulus of the kind {kind!r}. There is "
                             f"{', '.join(kinds['stimulus'])}. One of your own has to be in a file that "
                             f"the description lists in \"extras\"")
        if 'pattern' in stim:
            pat = stim.pop('pattern')
            variables[stim_name] = f"{stim_name}_pattern"
            lines.append(f"{stim_name}_pattern = {pattern_text(pat, variables)}")
            args = ', '.join([repr(stim_name), f"{stim_name}_pattern"] +
                             [f"{key}={val!r}" for key, val in stim.items()])
            lines.append(f"exp.{kind}({args})")
        else:
            lines.append(f"exp.{call(kind, {'name': stim_name, **stim})}")
    lines.append('')
    # the triggers and the signals
    for trig in triggers:
        trig = dict(trig)
        trig_name, kind = trig.pop('name'), trig.pop('kind')
        lines.append(f"{trig_name} = {call(reference('trigger', kind), {**trig, 'name': trig_name})}")
    if recorded:
        lines.append(f"exp.record({', '.join(repr(sig) for sig in recorded)})")
    if triggers or recorded:
        lines.append('')

    def made(key, val):
        """The text of a value: a call for what a function makes."""
        if isinstance(val, dict) and key in MADE_BY:
            return Code(call(f"build.{MADE_BY[key]}", val))
        if key == 'duration' and isinstance(val, float) and val == float('inf'):
            return 'endless'
        return val

    def arguments(values, aliases=(), with_rules=True, rule_map=None):
        """The arguments of exp.test, from the keys of a test. A value
        that is Code is the name of a loop variable."""
        names = stim_names + list(aliases)
        rule_map = rule_of if rule_map is None else rule_map
        what = sorted_out(values, names, rule_map, trigger_names)
        parts, chosen = [], []
        for key in TEST_KEYS:
            if key in what['test']:
                val = what['test'][key]
                if key == 'light' and isinstance(val, str) and val in aliases:
                    # the light follows the stimulus that is chosen: the loop variable has its name
                    val = Code(val)
                parts.append(f"{key}={made(key, val)!r}")
        for stim in names:
            if stim not in what['motions']:
                continue
            args = {key: made(key, what['motions'][stim][key]) for key in MOTION_KEYS if key in what['motions'][stim]}
            text = repr(args['gain']) if list(args) == ['gain'] else call('build.motion', args)
            if stim in aliases:
                chosen.append(f"{stim}: {text}")
            else:
                parts.append(f"{stim}={text}")
        whens = []
        for trig_name, rule in rule_map.items():
            if not with_rules:
                break
            own = {key: rule[key] for key in RULE_KEYS if key in rule}
            for key, val in own.items():
                a_number(f"the {key} of when {trig_name}", val, none=key == 'duration')
            own.update(what['rules'][trig_name])
            changes = {}
            for key, val in rule.get('set', {}).items():
                stim, _, part = key.partition('.')
                if stim not in names or part not in CHANGE_KEYS:
                    raise ValueError(f"when {trig_name} sets {key}: that is a stimulus and "
                                     f"one of {', '.join(CHANGE_KEYS)}")
                changes.setdefault(stim, {})[part] = val
            for stim, chg in what['changes'][trig_name].items():
                changes.setdefault(stim, {}).update(chg)
            for stim, chg in changes.items():
                if 'gain' in chg:
                    a_number(f"the gain that {trig_name} gives {stim}", chg['gain'])
            args = [trig_name] + [f"{key}={own[key]!r}" for key in RULE_KEYS if key in own]
            picked = []
            for stim, chg in changes.items():
                if stim not in what['motions']:
                    raise ValueError(f"when {trig_name} changes {stim}, which is in no test: "
                                     f"give {stim} a gain in vary or fixed")
                text = repr(list(chg.values())[0]) if len(chg) == 1 else call('build.change', chg)
                if stim in aliases:
                    # the stimulus that is chosen: the loop variable has its name
                    picked.append(f"{stim}: {text}")
                else:
                    args.append(f"{stim}={text}")
            if picked:
                args.append('**{' + ', '.join(picked) + '}')
            if not changes:
                raise ValueError(f"when {trig_name} sets nothing")
            whens.append(f"build.when({', '.join(args)})")
        if len(whens) == 1:
            parts.append(f"when={whens[0]}")
        elif whens:
            parts.append(f"when=[{', '.join(whens)}]")
        if chosen:
            parts.append('**{' + ', '.join(chosen) + '}')
        return parts

    # one test for every combination of what varies, at every place, for each group
    total = sum(group_size(group)[0] for group in groups)
    for num, group in enumerate(groups):
        vary, fixed, places, choose = group['vary'], group['fixed'], group['places'], group['choose']
        for alias, names in choose.items():
            if alias in stim_names or alias in trigger_names or alias in TEST_KEYS or not re.fullmatch(
                    r'[A-Za-z_][A-Za-z0-9_]*', alias):
                raise ValueError(f"{alias!r} cannot be the name of a choice: use letters, digits and _, "
                                 f"and not the name of a stimulus or a trigger")
            for stim_name in names:
                if stim_name not in stim_names:
                    raise ValueError(f"choose {alias}: there is no stimulus called {stim_name}")
            if not names:
                raise ValueError(f"choose {alias}: there is nothing to choose from")
        check_choices(group, num + 1 if len(groups) > 1 else None)
        where = places_of(group)
        for stim_name in places:
            # the places of a choice are those of every stimulus that it chooses from
            for one in (choose[stim_name] if stim_name in choose else [stim_name]):
                if one not in stim_names:
                    raise ValueError(f"places: there is no stimulus called {one}")
                if not getattr(kinds['stimulus'][kind_of[one]], 'placed', False):
                    raise ValueError(f"places: {one} is a {kind_of[one]}, and only a spot has a place")
            for key in (f"{stim_name}.azimuth", f"{stim_name}.elevation"):
                if key in vary or key in fixed:
                    raise ValueError(f"{key} is given, and {stim_name} has places too: take one of them out")
            if f"{stim_name}.gain" not in vary and f"{stim_name}.gain" not in fixed:
                raise ValueError(f"{stim_name} has places and is in no test: give it a gain in vary or fixed")
        count, how = group_size(group)
        if len(groups) > 1:
            lines.append(f"# group {num + 1} of {len(groups)}" + (f": {group['about']}" if group['about'] else ''))
        for stim_name in places:
            if isinstance(places[stim_name], dict):
                args = {key: val for key, val in places[stim_name].items() if key != 'kind'}
                lines.append(f"{stim_name}_places = {call('build.hex_lattice', args)}")
            else:
                lines.append(f"{stim_name}_places = {[list(pair) for pair in where[stim_name]]!r}")
        lines.append(f"# {how} = {count} test{'s' * (count != 1)}"
                     + (f", of {total}" if len(groups) > 1 else ''))
        values = dict(fixed)
        indent = ''
        for alias, names in choose.items():
            lines.append(f"{indent}for {alias} in {list(names)!r}:")
            indent += '    '
        for stim_name in places:
            lines.append(f"{indent}for {stim_name}_azimuth, {stim_name}_elevation in {stim_name}_places:")
            values[f"{stim_name}.azimuth"] = Code(f"{stim_name}_azimuth")
            values[f"{stim_name}.elevation"] = Code(f"{stim_name}_elevation")
            indent += '    '
        for key, vals in vary.items():
            variable = key.replace('.', '_')
            lines.append(f"{indent}for {variable} in {list(vals)!r}:")
            values[key] = Code(variable)
            indent += '    '
        parts = arguments(values, aliases=list(choose),
                          rule_map=None if group['when'] is None else rules_by_trigger(group['when'], trigger_names))
        text = f"{indent}exp.test({(', ').join(parts)})"
        if len(text) > 100:
            pad = ',\n' + indent + ' ' * len('exp.test(')
            text = f"{indent}exp.test({pad.join(parts)})"
        lines.append(text)
        if num < len(groups) - 1:
            lines.append('')
    if rest is not None:
        rest = dict(rest)
        unknown = set(rest) - {'duration', 'fixed'}
        if unknown:
            raise ValueError(f"a rest has a duration and fixed, and no {', '.join(sorted(unknown))}")
        fixed = dict(rest.get('fixed', {}))
        if 'duration' in rest:
            fixed['duration'] = rest['duration']
        lines += ['', '# between the tests', f"exp.rest({', '.join(arguments(fixed, with_rules=False))})"]
    lines += ['', 'exp.add()', '']
    return '\n'.join(lines)


def combinations(vary):
    """Every combination of the values in vary, as a list of dicts, in
    the order that script() makes the tests."""
    keys = list(vary)
    return [dict(zip(keys, vals)) for vals in itertools.product(*[vary[key] for key in keys])]


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        prog='python -m holocore.build',
        description="Write an experiment script from a description (a json file). "
                    "See the README, or help(holocore.build.script), for what goes in one.")
    parser.add_argument('description', help="the json file")
    parser.add_argument('script', nargs='?', help="the script to write, like magno_experiments/bar_exp.py "
                                                  "(default: print it)")
    parser.add_argument('--force', action='store_true', help="write over a script that is there already")
    parser.add_argument('--length', action='store_true',
                        help="say how many tests there are and how long they take in all, and write nothing")
    parser.add_argument('--freq', type=float, default=120.,
                        help="the frames a second that --length counts with (default: 120)")
    args = parser.parse_args(argv)
    with open(args.description, 'r', encoding='utf-8') as file:
        spec = json.load(file)
    if spec.get('extras'):
        load_extras(spec['extras'], os.path.dirname(os.path.abspath(args.script or args.description)))
    text = script(spec)
    if args.length:
        length = estimate(spec, args.freq)
        print(f"{spec['name']}: {length['tests']} test{'s' * (length['tests'] != 1)}, {length['words']}")
        return 0
    if args.script is None:
        print(text)
        return 0
    if os.path.exists(args.script) and not args.force:
        print(f"{args.script} is there already. Give --force to write over it")
        return 2
    with open(args.script, 'w', encoding='utf-8', newline='\n') as file:
        file.write(text)
    print(f"wrote {args.script}")
    if not args.script.endswith('exp.py'):
        print("the scheduler only loads files that end with exp.py")
    return 0


if __name__ == '__main__':
    # as "python -m holocore.build" this file is the module __main__, and a
    # file of your own that imports holocore.build would add its kinds to
    # another copy of it. So the work is left to that copy
    from holocore import build as _build
    sys.exit(_build.main())
