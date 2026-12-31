"""What the fly sees of the screens around it: its field of view, and
a picture of the stimulus from where it is.

The field of view is a handful of angles, read off two renderings of
the ommatidia of a fly with their viewing directions traced as rays
(top_down_view_eyes.png and side_view_eyes.png, 2026-12-31):

    around the horizon the two eyes see 322 degrees, and 38 behind the
    fly are seen by neither: 15 to the left of straight back and 23 to
    the right of it

    36 degrees in front are seen by both: the right eye reaches 17 to
    the left of straight ahead, and the left eye 18.8 to the right

    that zone of both eyes spans 162 degrees up and down, from 75 below
    the horizon to 87 above it

Between the horizon and those ends the zones are taken to narrow like
a cosine. PLACEHOLDER(user): that shape, and how far up and down the
blind zone behind reaches (60 degrees here), are guesses: the pictures
do not say. The viewing directions of the ommatidia themselves would
give the real outlines.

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
import numpy as np

KINDS = ('map', 'fisheye')

# degrees. left and right are as the fly has them
FIELD = {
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


def edges(el, field=None):
    """Where the fields of the two eyes end at an elevation, as
    azimuths: (nasal_right, nasal_left, back_right, back_left). The
    right eye sees from -nasal_right to back_right, the left eye from
    -back_left to nasal_left."""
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
    and the left eye (blue) stop seeing behind the fly.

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
