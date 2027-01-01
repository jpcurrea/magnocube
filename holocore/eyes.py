"""What the fly sees of the screens around it: its field of view, and
a picture of the stimulus from where it is.

The field of view is measured: the outline of what each eye sees is
made from the optical axes of its ommatidia (the direction in which
each one looks), and kept in eye_field.npz next to this file. That file
is made by

    python -m holocore.eyes AXES.csv

from a table with one line for each ommatidium (see read_axes, and
outline for how an outline is drawn around the axes). The one here is
from 786 ommatidia of a left eye and 796 of a right eye
(mi1_visual_data.csv of flywire-tools, 2026-12-31), with the two eyes
taken to be mirror images of each other and the outline smoothed over
8 degrees. `python -m holocore.eyes` alone says what it holds. In it
the zone that both eyes see is about 20 degrees wide at the horizon
and wider above and below (some 30 degrees at 45 to 60 degrees up or
down), and behind the fly neither eye sees.

'shape': 'simple' in a field of view (shape = simple under [eyes] of
web.config) draws the outlines from a handful of angles instead, which
were read off two renderings of the same ommatidia with their axes
traced as rays (top_down_view_eyes.png and side_view_eyes.png): how
far each eye sees past straight ahead and short of straight back at
the horizon, and how far up and down those two zones reach, with the
zones narrowing like a cosine in between. That shape is a guess, and
so are 60 degrees up and down for the blind zone: PLACEHOLDER(user).
It is also what is drawn if eye_field.npz is not there.

Directions are x to the right of the fly, y up and -z ahead of it, as
everywhere in holocore. Azimuths count to the right of straight ahead
and elevations up from the horizon, in degrees.

Two pictures of all directions at once (see directions):

'map'      an oval that is twice as wide as high (the Hammer
           projection, which keeps areas): the horizon is its long
           axis, with straight back at both ends
'fisheye'  a disc with straight ahead in its middle: how far a point
           is from the middle is how far the direction is from straight
           ahead, so its rim is straight back

The page of holocore.web draws the same two with the same numbers
(the program `eye` in holocore/web_client/stim.js). FlyEye here makes
them from the small pictures of the viewports, for the window of
run_gui.py. This needs only numpy.
"""
import csv
import os
import sys
import time

import numpy as np

KINDS = ('map', 'fisheye')
SHAPES = ('measured', 'simple')

# the angles of the simple shape, in degrees. left and right are as the fly has them
FIELD = {
    'shape': 'measured',       # the outlines of eye_field.npz, or 'simple': those of the angles below
    'binocular_left': 17.,     # how far the right eye sees to the left of straight ahead, at the horizon
    'binocular_right': 18.8,   # how far the left eye sees to the right of it
    'binocular_up': 87.,       # how far above the horizon both eyes see the front
    'binocular_down': 75.,     # and how far below it
    'blind_left': 15.,         # from straight back to where the left eye starts to see, at the horizon
    'blind_right': 23.,        # and to where the right eye does
    'blind_up': 60.,           # how far above the horizon the blind zone reaches. PLACEHOLDER(user)
    'blind_down': 60.,         # and how far below it. PLACEHOLDER(user)
}

# what the lines of a picture are drawn in: the colours of the renderings
RED, GREEN, BLUE = (196, 78, 82), (85, 168, 104), (76, 114, 176)
OFF = (18, 20, 26)        # a direction that no screen shows
AROUND = (33, 33, 33)     # outside the picture


def check(field, where='the field of view'):
    """The angles of a field of view, checked: all of FIELD, as floats.
    What is not given is as in FIELD."""
    unknown = sorted(key for key in field if key not in FIELD)
    if unknown:
        raise ValueError(f"{where}: there is no {', '.join(unknown)}, only {', '.join(FIELD)}")
    out = dict(FIELD)
    for key, val in field.items():
        if key == 'shape':
            out[key] = str(val).strip().lower()
            if out[key] not in SHAPES:
                raise ValueError(f"{where}: shape is one of {', '.join(SHAPES)}, and not {val!r}")
            continue
        try:
            out[key] = float(val)
        except (TypeError, ValueError):
            raise ValueError(f"{where}: {key} is a number of degrees, not {val!r}") from None
        if not np.isfinite(out[key]) or not 0. <= out[key] <= 90.:
            raise ValueError(f"{where}: {key} is from 0 to 90 degrees, not {val!r}")
    return out


def taper(el, up, down):
    """How wide a zone is at an elevation, as a part of its width at
    the horizon: 1 there, 0 from its upper and lower end on."""
    el = np.asarray(el, dtype=float)
    limit = np.where(el >= 0, up, down)
    with np.errstate(divide='ignore', invalid='ignore'):
        part = np.cos(.5 * np.pi * el / limit)
    return np.where((limit <= 0) | (np.abs(el) >= limit), 0., part)


# ------------------------------------------------- the measured field
# eye_field.npz holds, for each eye and each direction of a grid, how
# far in degrees the direction is from the outline of what the eye
# sees: negative inside it. The grid is of azimuths (from straight back
# round by the left) by elevations (from straight down), and the
# distances are kept as bytes: 128 is the outline, and 127 steps are
# `span` degrees. A picture reads it between the points of the grid, so
# its outlines are smooth, and a line is where the distance is near 0.
TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eye_field.npz')
SPAN = 16.
_tables = {}


def table(fn=None):
    """The measured field of view, or None if its file is not there.

    Returns
    -------
    tab : dict or None
        'left' and 'right': the degrees from each direction of the grid
        to the outline of that eye (elevations by azimuths, negative
        where the eye sees). 'signed': the same as the bytes of the
        file, (2, elevations, azimuths). 'span': the degrees of 127
        steps of a byte. 'about': what the file says of itself.
    """
    fn = TABLE if fn is None else fn
    if fn not in _tables:
        try:
            with np.load(fn) as held:
                signed, span = np.asarray(held['signed'], dtype='uint8'), float(held['span'])
                about = {key: held[key].tolist() for key in held.files if key not in ('signed', 'span')}
            if signed.ndim != 3 or signed.shape[0] != 2:
                raise ValueError(signed.shape)
        except (OSError, KeyError, ValueError):
            _tables[fn] = None
        else:
            degrees = (signed.astype('float32') - 128.) * (span / 127.)
            _tables[fn] = {'left': degrees[0], 'right': degrees[1], 'signed': signed, 'span': span, 'about': about}
    return _tables[fn]


def measured(field=None):
    """The table that a field of view is drawn from, or None if it is
    drawn from its angles: its shape is 'simple', or there is no table."""
    field = FIELD if field is None else field
    return table() if field.get('shape', 'measured') == 'measured' else None


def sample(grid, az, el):
    """What a grid of all directions (elevations by azimuths, as in
    table) holds at directions in degrees, read between its points. The
    page reads its copy of the grid the same way."""
    rows, cols = grid.shape
    x = (np.asarray(az, dtype=float) + 180.) / 360. * cols - .5
    y = np.clip((np.asarray(el, dtype=float) + 90.) / 180. * rows - .5, 0., rows - 1.)
    x0, y0 = np.floor(x).astype(np.int64), np.minimum(np.floor(y).astype(np.int64), rows - 2)
    fx, fy = x - x0, y - y0
    x0, x1 = x0 % cols, (x0 + 1) % cols
    return ((grid[y0, x0] * (1. - fx) + grid[y0, x1] * fx) * (1. - fy)
            + (grid[y0 + 1, x0] * (1. - fx) + grid[y0 + 1, x1] * fx) * fy)


def edges(el, field=None):
    """Where the fields of the two eyes end at an elevation in the
    simple shape, as azimuths: (nasal_right, nasal_left, back_right,
    back_left). The right eye sees from -nasal_right to back_right, the
    left eye from -back_left to nasal_left."""
    field = FIELD if field is None else field
    front = taper(el, field['binocular_up'], field['binocular_down'])
    back = taper(el, field['blind_up'], field['blind_down'])
    return (field['binocular_left'] * front, field['binocular_right'] * front,
            180. - field['blind_right'] * back, 180. - field['blind_left'] * back)


def seen(az, el, field=None):
    """Which eye sees a direction.

    Parameters
    ----------
    az, el : array-like
        Azimuth (to the right of straight ahead, -180 to 180) and
        elevation, in degrees.
    field : dict, optional
        As FIELD.

    Returns
    -------
    left, right : np.ndarray of bool
        Both are True in the binocular zone, neither behind the fly.
    """
    az = np.asarray(az, dtype=float)
    tab = measured(field)
    if tab is not None:
        return sample(tab['left'], az, el) < 0., sample(tab['right'], az, el) < 0.
    nasal_right, nasal_left, back_right, back_left = edges(el, field)
    return (az <= nasal_left) & (az >= -back_left), (az >= -nasal_right) & (az <= back_right)


def angles(dirs):
    """The azimuth and the elevation of directions (..., 3), in degrees."""
    dirs = np.asarray(dirs, dtype=float)
    return (np.degrees(np.arctan2(dirs[..., 0], -dirs[..., 2])),
            np.degrees(np.arcsin(np.clip(dirs[..., 1], -1., 1.))))


def direction(az, el):
    """The direction of an azimuth and an elevation in degrees."""
    az, el = np.radians(az), np.radians(el)
    return np.stack([np.cos(el) * np.sin(az), np.sin(el), -np.cos(el) * np.cos(az)], axis=-1)


def shape(kind, side):
    """The width and height in pixels of a picture that is `side` high."""
    if kind not in KINDS:
        raise ValueError(f"a picture of the eye is one of {', '.join(KINDS)}, and not {kind!r}")
    return (2 * int(side), int(side)) if kind == 'map' else (int(side), int(side))


def directions(kind, side):
    """The direction that each pixel of a picture shows.

    Parameters
    ----------
    kind : str
        'fisheye' or 'map'.
    side : int
        The height of the picture in pixels.

    Returns
    -------
    dirs : np.ndarray, shape (height, width, 3)
        For the fly: x to its right, y up, -z ahead. The first row is
        the top of the picture.
    inside : np.ndarray, shape (height, width), bool
        False outside the disc or the oval.
    """
    width, height = shape(kind, side)
    # the middle of each pixel. p goes from -1 to 1 across a fisheye and
    # across a map, which is half as high
    px = ((np.arange(width) + .5) / width * 2 - 1)[None, :]
    py = -((np.arange(height) + .5) / height * 2 - 1)[:, None] * (.5 if kind == 'map' else 1.)
    px, py = np.broadcast_arrays(px, py)
    return point_directions(kind, px, py)


def point_directions(kind, px, py):
    """The directions at points of a picture: px from -1 to 1 to the
    right, py up, in the same unit. Also whether each is inside it."""
    px, py = np.asarray(px, dtype=float), np.asarray(py, dtype=float)
    if kind == 'fisheye':
        dist = np.hypot(px, py)
        inside = dist <= 1.
        angle = np.where(inside, dist, 0.) * np.pi
        with np.errstate(divide='ignore', invalid='ignore'):
            ux, uy = np.where(dist > 1e-9, px / dist, 0.), np.where(dist > 1e-9, py / dist, 0.)
        dirs = np.stack([np.sin(angle) * ux, np.sin(angle) * uy, -np.cos(angle)], axis=-1)
        return dirs, inside
    x, y = px * 2 * np.sqrt(2), py * 2 * np.sqrt(2)
    part = 1. - x * x / 16. - y * y / 4.
    inside = part >= .5
    z = np.sqrt(np.where(inside, part, 1.))
    lon = 2. * np.arctan2(z * x, 2. * (2. * z * z - 1.))
    lat = np.arcsin(np.clip(z * y, -1., 1.))
    dirs = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), -np.cos(lat) * np.cos(lon)], axis=-1)
    return dirs, inside


def place(kind, az, el):
    """Where a direction is in a picture: (px, py), the opposite of
    point_directions. Straight back has no one place."""
    az, el = np.radians(np.asarray(az, dtype=float)), np.radians(np.asarray(el, dtype=float))
    if kind == 'fisheye':
        vec = direction(np.degrees(az), np.degrees(el))
        angle = np.arccos(np.clip(-vec[..., 2], -1., 1.))
        flat = np.hypot(vec[..., 0], vec[..., 1])
        with np.errstate(divide='ignore', invalid='ignore'):
            scale = np.where(flat > 1e-12, angle / np.pi / flat, 0.)
        return vec[..., 0] * scale, vec[..., 1] * scale
    under = np.sqrt(1. + np.cos(el) * np.cos(az / 2.))
    x = 2. * np.sqrt(2.) * np.cos(el) * np.sin(az / 2.) / under
    y = np.sqrt(2.) * np.sin(el) / under
    return x / (2 * np.sqrt(2)), y / (2 * np.sqrt(2))


def wrapped(angle, step):
    """How far an angle is from the nearest multiple of a step."""
    return np.abs((np.asarray(angle, dtype=float) + .5 * step) % step - .5 * step)


def thinning(kind, az, el):
    """How much thinner in degrees a line is drawn, to be as wide on
    the picture everywhere: (for a line of one elevation, for a line
    of one azimuth).

    A fisheye draws a degree along a circle around straight ahead
    longer the farther back it is (the rim is all one direction), and
    a line that crosses those circles would grow into a wedge.
    """
    if kind != 'fisheye':
        return 1., 1.
    az, el = np.radians(az), np.radians(el)
    ahead = np.cos(el) * np.cos(az)
    off = np.sqrt(np.maximum(1. - ahead * ahead, 1e-8))
    angle = np.arccos(np.clip(ahead, -1., 1.))
    squeeze = np.where(angle > 1e-4, off / np.maximum(angle, 1e-4), 1.) ** 2
    # how much of 'up' at this place points away from straight ahead
    away = np.minimum((np.sin(el) * np.cos(az) / off) ** 2, 1.)
    return np.sqrt(away + (1. - away) * squeeze), np.sqrt(1. - away + away * squeeze)


def lines(az, el, per_pixel, field=None, kind='map'):
    """The lines of a picture: a grid every 30 degrees, the edges of
    the zone that both eyes see (red), and where the right eye (green)
    and the left eye (blue) stop seeing elsewhere.

    Parameters
    ----------
    az, el : np.ndarray
        The azimuth and elevation of every pixel, in degrees.
    per_pixel : float
        The degrees that one pixel covers.
    kind : str, default='map'
        'fisheye' or 'map': see thinning.

    Returns
    -------
    grid : np.ndarray of bool
        The pixels of the grid, which is drawn faint.
    marks : list of (np.ndarray of bool, colour)
        The pixels of each of the other lines.
    """
    field = FIELD if field is None else field
    across = np.cos(np.radians(el))
    level, upright = thinning(kind, az, el)
    width = 1.2 * per_pixel
    grid = (wrapped(el, 30.) < .5 * width * level) | ((np.abs(el) < 80.) & (wrapped(az, 30.) * across < .5 * width * upright))
    tab = measured(field)
    if tab is not None:
        # an outline is where the distance to it is less than a line is
        # wide. How fast the distance changes from pixel to pixel says
        # how many degrees a pixel is there, so the line is as wide
        # everywhere on either picture
        to_left, to_right = sample(tab['left'], az, el), sample(tab['right'], az, el)

        def near(dist):
            if dist.ndim == 2 and min(dist.shape) > 1:
                down, across_ = np.gradient(dist)
                step = np.minimum(np.hypot(down, across_), 3. * per_pixel)
            else:
                step = per_pixel
            return np.abs(dist) < 1.2 * step
        edge_left, edge_right = near(to_left), near(to_right)
        return grid, [((edge_left & (to_right < 0.)) | (edge_right & (to_left < 0.)), RED),
                      (edge_right & (to_left >= 0.), GREEN),
                      (edge_left & (to_right >= 0.), BLUE)]
    width = width * upright
    nasal_right, nasal_left, back_right, back_left = edges(el, field)
    front = taper(el, field['binocular_up'], field['binocular_down']) > 0
    back = taper(el, field['blind_up'], field['blind_down']) > 0
    marks = [(front & ((np.abs(az + nasal_right) * across < width) | (np.abs(az - nasal_left) * across < width)), RED),
             (back & (np.abs(az - back_right) * across < width), GREEN),
             (back & (np.abs(az + back_left) * across < width), BLUE)]
    return grid, marks


class FlyEye():
    """A picture of what the viewports show, from where the fly is.

    Parameters
    ----------
    matrices : list of 4x4 arrays
        The matrix of each viewport, from Holocube_Window.viewport_info.
    size : int
        The side of the small picture of each viewport.
    side : int, default=240
        The height of the picture.
    kind : str, default='map'
        'map' or 'fisheye'.
    field : dict, optional
        The field of view, as FIELD.

    The fly stands upright and only turns, so a table is made once of
    what the viewports show in every direction of the room (in steps
    of STEP degrees). A picture is then one lookup for each of its
    pixels: the direction of the pixel, turned by where the fly faces.
    """
    STEP = .25

    def __init__(self, matrices, size, side=240, kind='map', field=None):
        self.matrices = [np.asarray(mat, dtype=float) for mat in matrices]
        self.size, self.side, self.kind = int(size), int(side), kind
        self.field = check(field or {})
        dirs, inside = directions(kind, side)
        self.height, self.width = inside.shape
        az, el = angles(dirs)
        left, right = seen(az, el, self.field)
        sees = inside & (left | right)
        # the picture without a stimulus: dark where no eye looks, and its lines
        per_pixel = 360. / self.side if kind == 'fisheye' else 360. / self.width
        base = np.zeros((self.height, self.width, 3), dtype='uint8')
        base[~inside] = AROUND
        grid, marks = lines(az, el, per_pixel, self.field, kind)
        self.base = base
        self.grid = np.flatnonzero((grid & inside).ravel())
        self.marks = [(np.flatnonzero((mask & inside).ravel()), np.array(color, dtype='uint8')) for mask, color in marks]
        # only the pixels that an eye sees are looked up for each frame
        self.where = np.flatnonzero(sees.ravel())
        self.across = int(round(360. / self.STEP))
        rows = np.clip(((el.ravel()[self.where] + 90.) / self.STEP).astype(np.int64), 0, self.across // 2 - 1)
        self.rows = rows * self.across
        # how far round each pixel is, in steps, before the fly turns
        self.turned = (az.ravel()[self.where] + 180.) / self.STEP
        self.table = self.make_table()

    def make_table(self):
        """Which pixel of which viewport shows each direction of the
        room: (elevations, azimuths), from below and from straight
        back by the left. The number after the last pixel stands for
        a direction that no viewport shows."""
        size, across = self.size, self.across
        az = -180. + (np.arange(across) + .5) * self.STEP
        el = -90. + (np.arange(across // 2) + .5) * self.STEP
        az, el = np.meshgrid(az, el)
        homog = np.concatenate([direction(az, el), np.ones(az.shape + (1,))], axis=-1)
        none = len(self.matrices) * size * size
        table = np.full(az.shape, none, dtype=np.int64)
        todo = np.ones(az.shape, dtype=bool)
        for num, mat in enumerate(self.matrices):
            clip = homog @ mat.T
            with np.errstate(divide='ignore', invalid='ignore'):
                x, y = clip[..., 0] / clip[..., 3], clip[..., 1] / clip[..., 3]
                inside = todo & (clip[..., 3] > 0) & (np.abs(x) <= 1.0001) & (np.abs(y) <= 1.0001)
            col = np.clip(((x[inside] + 1) / 2 * size).astype(int), 0, size - 1)
            row = np.clip(((y[inside] + 1) / 2 * size).astype(int), 0, size - 1)
            table[inside] = num * size * size + row * size + col
            todo &= ~inside
        return table.ravel()

    def compose(self, strip, forward=(0., 0., -1.)):
        """Make the picture.

        Parameters
        ----------
        strip : np.ndarray, shape (viewports, size, size, 3), uint8
            The small pictures of the viewports, bottom row first.
        forward : array-like, shape (3,)
            Where the fly faces among the viewports. It stands
            upright, so only the level part of this counts.

        Returns
        -------
        img : np.ndarray, shape (height, width, 3), uint8
            The first row is the top of the picture.
        """
        img = self.base.reshape(-1, 3).copy()
        if strip is not None and len(strip) == len(self.matrices) and strip.shape[1] == self.size:
            # a direction that is some way round for the fly is that much
            # farther round in the room than where the fly faces
            faces = 0.
            if abs(forward[0]) > 1e-9 or abs(forward[2]) > 1e-9:
                faces = np.degrees(np.arctan2(float(forward[0]), -float(forward[2])))
            cols = np.floor(self.turned + faces / self.STEP).astype(np.int64) % self.across
            flat = np.concatenate([strip.reshape(-1, 3), np.array([OFF], dtype='uint8')])
            img[self.where] = flat[self.table[self.rows + cols]]
        else:
            img[self.where] = OFF
        # the grid lets what is under it show
        img[self.grid] = (img[self.grid].astype(np.uint16) * 215 // 256 + 41).astype('uint8')
        for index, color in self.marks:
            img[index] = color
        return img.reshape(self.height, self.width, 3)


# ------------------------------------------- the table, from the axes
def read_axes(fn):
    """The optical axes of the ommatidia of the two eyes, from a table.

    Parameters
    ----------
    fn : str
        A csv file with a line for each ommatidium and the columns
        side (left or right) and optical_x, optical_y, optical_z: the
        direction in which it looks, of any length, with x ahead of the
        fly, y to its left and z up (as mi1_visual_data.csv of
        flywire-tools has them). Other columns are not read.

    Returns
    -------
    left, right : np.ndarray, shape (N, 3)
        Directions of length 1 as everywhere here: x to the right of
        the fly, y up, -z ahead.
    """
    need = ('side', 'optical_x', 'optical_y', 'optical_z')
    out = {'left': [], 'right': []}
    with open(fn, newline='') as file:
        rows = csv.DictReader(file)
        missing = [key for key in need if key not in (rows.fieldnames or [])]
        if missing:
            raise ValueError(f"{fn} has no column {', '.join(missing)}: it needs {', '.join(need)}")
        for num, row in enumerate(rows):
            side = row['side'].strip().lower()
            if side not in out:
                raise ValueError(f"{fn}, line {num + 2}: side is left or right, not {row['side']!r}")
            try:
                ahead, to_left, up = (float(row[key]) for key in need[1:])
            except ValueError:
                raise ValueError(f"{fn}, line {num + 2}: the direction is three numbers") from None
            out[side].append((-to_left, up, -ahead))
    eyes = []
    for side in ('left', 'right'):
        vecs = np.array(out[side], dtype=float).reshape(-1, 3)
        length = np.linalg.norm(vecs, axis=1)
        if len(vecs) < 10 or not np.all(np.isfinite(length)) or np.any(length < 1e-9):
            raise ValueError(f"{fn}: the {side} eye has {len(vecs)} directions, or some that are no direction")
        eyes.append(vecs / length[:, None])
    return eyes[0], eyes[1]


def sphere_grid(across):
    """The directions of a grid of all directions: `across` azimuths
    by half as many elevations, the middle of each cell. Also how much
    of the sphere each stands for, next to one at the horizon."""
    az = -180. + (np.arange(across) + .5) * 360. / across
    el = -90. + (np.arange(across // 2) + .5) * 360. / across
    az, el = np.meshgrid(az, el)
    return direction(az, el), np.cos(np.radians(el))


def nearest(points, to, chunk=4096):
    """The angle in degrees from each direction to the nearest of others."""
    points, to = np.asarray(points, dtype='float32').reshape(-1, 3), np.asarray(to, dtype='float32').reshape(-1, 3)
    best = np.empty(len(points), dtype='float32')
    for start in range(0, len(points), chunk):
        best[start:start + chunk] = (points[start:start + chunk] @ to.T).max(axis=1)
    return np.degrees(np.arccos(np.clip(best, -1., 1.)))


def outline(axes, reach=10., margin=2.5, smooth=8., across=256, span=SPAN):
    """How far every direction of a grid is from the outline of what
    one eye sees, from the optical axes of its ommatidia.

    The axes are points on the sphere of all directions, a few degrees
    apart, and the eye sees the part of the sphere that they cover. Its
    outline is drawn in three steps:

    1. a direction with no axis within `reach` degrees is far outside.
       `reach` is more than the widest gap between neighbours, so no
       hole opens inside the eye;
    2. the eye sees every direction that is more than reach - margin
       from all of those. Along a straight edge that is `margin` past
       the outermost axes (an ommatidium sees about half the angle to
       its neighbour to either side of its axis), and a dent in the
       edge that is narrower than about twice reach - margin is closed;
    3. the distance of every direction to that outline (negative
       inside) is smoothed over `smooth` degrees, and the outline is
       where the smoothed distance is 0. That takes out the bumps and
       dents that are smaller than about twice `smooth`, and leaves a
       straight edge where it is.

    Parameters
    ----------
    axes : np.ndarray, shape (N, 3)
        The directions, of length 1.
    reach, margin, smooth : float
        In degrees, as above. smooth 0 leaves step 3 out.
    across : int, default=256
        The azimuths of the grid, a power of 2 (the page needs that).
    span : float
        Distances are kept from -span to span.

    Returns
    -------
    signed : np.ndarray, shape (across // 2, across), float32
        Degrees to the outline, negative where the eye sees.
    """
    if across < 16 or across & (across - 1):
        raise ValueError(f"the grid is a power of 2 across (16 or more), not {across}")
    if not 0 <= margin < reach or smooth < 0:
        raise ValueError(f"margin is from 0 to less than reach, and smooth is 0 or more: not {margin}, {reach}, {smooth}")
    # a finer grid, on which the region that the eye sees is marked
    fine, _ = sphere_grid(max(720, 2 * across))
    far = nearest(fine, axes).reshape(fine.shape[:2]) > reach
    if not far.any():
        raise ValueError("these axes cover all directions: there is no outline")

    def rim(region):
        # the directions of a region that have a neighbour outside it: they are
        # enough to know how far any direction is from the region
        return region & ~(np.roll(region, 1, 1) & np.roll(region, -1, 1)
                          & np.vstack([region[:1], region[:-1]]) & np.vstack([region[1:], region[-1:]]))
    sees = ~far & (nearest(fine, fine[rim(far)]).reshape(far.shape) > reach - margin)
    if not sees.any():
        raise ValueError("these axes are too few, or too far apart, to see anything")
    points, area = sphere_grid(across)
    az, el = angles(points)
    own = sample(sees.astype(float), az, el) > .5
    to_unseen = nearest(points, fine[rim(~sees)]).reshape(own.shape)
    to_seen = nearest(points, fine[rim(sees)]).reshape(own.shape)
    signed = np.clip(np.where(own, -to_unseen, to_seen), -span, span).astype('float32')
    if smooth > 0:
        # a weighted mean of the directions around each, where it changes anything
        flat, vals, weight = points.reshape(-1, 3).astype('float32'), signed.ravel(), area.ravel().astype('float32')
        todo = np.flatnonzero(np.abs(vals) < span - .01)
        scale = np.float32(1. / np.radians(smooth) ** 2)
        out = vals.copy()
        for start in range(0, len(todo), 1024):
            index = todo[start:start + 1024]
            # for directions that are near each other the angle squared is 2 (1 - cos)
            near = np.exp(-scale * (1. - flat[index] @ flat.T)) * weight
            out[index] = (near @ vals) / near.sum(axis=1)
        signed = out.reshape(signed.shape)
    return signed


MIRROR = np.array([-1., 1., 1.])     # a direction seen in a mirror that stands along the fly


def field_from_axes(left, right, reach=10., margin=2.5, smooth=8., across=256, span=SPAN, mirror=True):
    """The table of a field of view from the axes of the two eyes
    (see outline): bytes, shape (2, across // 2, across), left first.

    With mirror, the two eyes are taken to be mirror images of each
    other: the outline of the left eye is drawn around its own axes and
    those of the right eye in a mirror, and the right eye gets the same
    outline in a mirror. What differs between the two eyes of one fly
    (and between the two measurements) is averaged out, and the field
    is the same to the left and to the right. Without it each eye has
    the outline of its own axes.
    """
    if mirror:
        one = outline(np.concatenate([left, right * MIRROR]), reach, margin, smooth, across, span)
        signed = np.stack([one, one[:, ::-1]])
    else:
        signed = np.stack([outline(axes, reach, margin, smooth, across, span) for axes in (left, right)])
    return np.clip(np.round(128. + signed * (127. / span)), 0, 255).astype('uint8')


def summary(tab):
    """A table in a few numbers: how much of all directions each eye,
    both and neither see (percent), and from which azimuth to which
    both see at some elevations."""
    rows, cols = tab['left'].shape
    az = -180. + (np.arange(cols * 4) + .5) * 90. / cols
    el = -90. + (np.arange(rows * 4) + .5) * 45. / rows
    az, el = np.meshgrid(az, el)
    left, right = sample(tab['left'], az, el) < 0, sample(tab['right'], az, el) < 0
    area = np.cos(np.radians(el))
    part = lambda mask: float(100. * (area * mask).sum() / area.sum())
    both = left & right
    out = {'left': part(left), 'right': part(right), 'both': part(both), 'neither': part(~left & ~right), 'overlap': {}}
    for level in (-60, -45, -30, -15, 0, 15, 30, 45, 60, 75):
        row = int(np.argmin(np.abs(el[:, 0] - level)))
        if both[row].any():
            out['overlap'][level] = (float(az[row][both[row]].min()), float(az[row][both[row]].max()))
    out['both_up'], out['both_down'] = float(el[both].max()), float(el[both].min())
    return out


def describe(tab):
    """The words for a table: what it was made from, and summary."""
    about, nums = tab['about'], summary(tab)
    text = []
    if about:
        counts = about.get('ommatidia', ['?', '?'])
        text.append(f"from {counts[0]} axes of the left eye and {counts[1]} of the right ({about.get('source', '?')}, "
                    f"{about.get('made', '?')}); reach {about.get('reach', '?')}, margin {about.get('margin', '?')}, "
                    f"smooth {about.get('smooth', '?')} degrees; "
                    + ("the two eyes as mirror images of each other" if about.get('mirror', False)
                       else "each eye as it was measured"))
    text.append(f"of all directions the left eye sees {nums['left']:.1f} percent, the right eye {nums['right']:.1f}, "
                f"both {nums['both']:.1f} and neither {nums['neither']:.1f}")
    text.append(f"both eyes see from {-nums['both_down']:.0f} degrees below the horizon to {nums['both_up']:.0f} above it. "
                f"At an elevation, from so far left of straight ahead to so far right:")
    for level, (start, stop) in nums['overlap'].items():
        text.append(f"   {level:4d}   {-start:5.1f}  {stop:5.1f}   ({stop - start:.1f} wide)")
    return '\n'.join(text)


def main(argv=None):
    """python -m holocore.eyes [AXES.csv]: make eye_field.npz from the
    axes of the ommatidia, or say what the one that is there holds."""
    import argparse
    parser = argparse.ArgumentParser(prog='python -m holocore.eyes', description=main.__doc__)
    parser.add_argument('axes', nargs='?', default=None,
                        help="a csv file with the columns side, optical_x, optical_y, optical_z (x ahead, y to the "
                             "left, z up). Without it: what the table that is there holds")
    parser.add_argument('--out', default=TABLE, help="the file to write (default: eye_field.npz next to eyes.py)")
    parser.add_argument('--reach', type=float, default=10.,
                        help="a direction with no axis this near is outside (degrees, default 10)")
    parser.add_argument('--margin', type=float, default=2.5,
                        help="how far past its outermost axes an eye sees (degrees, default 2.5)")
    parser.add_argument('--smooth', type=float, default=8.,
                        help="the outline is smoothed over this many degrees (default 8, 0: not at all)")
    parser.add_argument('--each-eye', action='store_true',
                        help="draw the outline of each eye around its own axes. Without this the two eyes are taken "
                             "to be mirror images of each other, and the field is the same to the left and the right")
    parser.add_argument('--across', type=int, default=256, help="the azimuths of the grid (default 256)")
    args = parser.parse_args(argv)
    if args.axes is None:
        tab = table(args.out)
        if tab is None:
            print(f"there is no table of the field of view ({args.out}): the simple shape of FIELD is drawn. "
                  f"Make one with: python -m holocore.eyes AXES.csv")
            return 1
        print(f"{args.out}\n{describe(tab)}")
        return 0
    try:
        left, right = read_axes(args.axes)
        signed = field_from_axes(left, right, args.reach, args.margin, args.smooth, args.across,
                                 mirror=not args.each_eye)
    except (OSError, ValueError) as err:
        print(f"no table was made: {err}")
        return 2
    np.savez_compressed(args.out, signed=signed, span=SPAN, reach=args.reach, margin=args.margin, smooth=args.smooth,
                        mirror=not args.each_eye,
                        ommatidia=np.array([len(left), len(right)]), source=os.path.basename(args.axes),
                        made=time.strftime('%Y-%m-%d'))
    _tables.pop(args.out, None)
    print(f"wrote {args.out}\n{describe(table(args.out))}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
