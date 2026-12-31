"""Draw the stimulus around the video of the fly, from small pictures of
the viewports (Holocube_Window.grab_viewports).

Each pixel of the surround stands for a direction from the fly. A
table says which pixel of which viewport shows that direction, so
making the surround for a new frame is one lookup. Two layouts:

'cube'  the walls of a box around the fly, seen along its vertical
        axis, as trapezoids around the video
'ring'  the same directions on a cylinder, as a ring around the video

This needs only numpy, and nothing here draws with OpenGL.
"""
import numpy as np

LAYOUTS = ('cube', 'ring')


def viewport_span(matrices, default=(-1., 1.)):
    """How far down and up the walls reach, as heights on a wall one
    unit away: the median over the viewports that look sideways."""
    lows, highs = [], []
    heights = np.linspace(-6, 6, 2401)
    for mat in matrices:
        mat = np.asarray(mat, dtype=float)
        # where the middle of the viewport looks: undo the matrix for the
        # point in the middle of its picture
        try:
            center = np.linalg.solve(mat, np.array([0., 0., 0., 1.]))
        except np.linalg.LinAlgError:
            continue
        if abs(center[3]) < 1e-12:
            continue
        center = center[:3] / center[3]
        # try both ways along that line, one of them is in front
        for sign in (1., -1.):
            flat = sign * np.array([center[0], 0., center[2]])
            if np.linalg.norm(flat) < 1e-9:
                continue
            flat /= np.linalg.norm(flat)
            points = np.column_stack([np.full_like(heights, flat[0]), heights,
                                      np.full_like(heights, flat[2]), np.ones_like(heights)])
            clip = points @ mat.T
            with np.errstate(divide='ignore', invalid='ignore'):
                inside = (clip[:, 3] > 0) & (np.abs(clip[:, 0] / clip[:, 3]) <= 1) & (np.abs(clip[:, 1] / clip[:, 3]) <= 1)
            if inside.any():
                lows.append(heights[inside].min())
                highs.append(heights[inside].max())
                break
    if not lows:
        return default
    return float(np.median(lows)), float(np.median(highs))


def level_direction(down, across, turns=0, mirror=False):
    """The level direction among the viewports that a step in the
    picture of the surround goes toward.

    Parameters
    ----------
    down, across : float
        The step from the middle of the picture, in rows and columns
        of what Surround.compose returns.
    turns, mirror
        As for Surround.

    Returns
    -------
    x, z : float
        x to the right and -z ahead, as the viewports count them.
    """
    # the same steps as Surround.make_table, on a picture of 3 by 3
    coords = np.array([-1., 0., 1.])
    grid = np.stack(np.meshgrid(coords, -coords), axis=-1)
    if mirror:
        grid = grid[:, ::-1]
    if int(turns) % 4:
        grid = np.rot90(grid, int(turns) % 4)
    u, v = down * grid[2, 1] + across * grid[1, 2]
    return float(u), float(-v)


class Surround():
    """The table for one layout, video size and set of viewports.

    Parameters
    ----------
    matrices : list of 4x4 arrays
        The matrix of each viewport, from Holocube_Window.viewport_info.
    size : int
        The side of the small picture of each viewport.
    video : int
        The side of the square video that goes in the middle.
    pad : int
        The width of the surround on each side of the video.
    layout : str, default='cube'
        'cube' or 'ring'.
    turns : int, default=0
        Quarter turns of the surround, counterclockwise, to line it up
        with the video.
    mirror : bool, default=False
        Whether to mirror the surround (before turning it), for a camera
        that looks at the fly from the other side.
    """

    def __init__(self, matrices, size, video, pad, layout='cube', turns=0, mirror=False):
        self.matrices = [np.asarray(mat, dtype=float) for mat in matrices]
        self.size, self.video, self.pad = int(size), int(video), int(pad)
        self.layout, self.turns, self.mirror = layout, int(turns) % 4, bool(mirror)
        self.side = self.video + 2 * self.pad
        self.low, self.high = viewport_span(self.matrices)
        self.table = self.make_table()

    def directions(self):
        """The point on the wall that each pixel of the surround shows.

        Returns
        -------
        points : np.ndarray, shape (side, side, 3)
            x to the right of the fly, y up and -z ahead of it.
        valid : np.ndarray, shape (side, side), bool
            False in the middle, where the video goes, and outside the ring.
        """
        side = self.side
        # the middle of each pixel, from -1 to 1, with v up the picture
        coords = (np.arange(side) + .5) / side * 2 - 1
        u, v = np.meshgrid(coords, -coords)
        inner = self.video / float(side)
        if self.layout == 'ring':
            dist = np.hypot(u, v)
        else:
            dist = np.maximum(np.abs(u), np.abs(v))
        valid = (dist >= inner) & (dist <= 1)
        dist = np.where(valid, dist, 1.)
        # as through a lens on the axis: the bottom of the wall is at the
        # edge of the picture and the top of it next to the video
        slope = (self.high - self.low) / (1. / inner - 1.)
        height = slope / dist + (self.low - slope)
        points = np.stack([u / dist, height, -v / dist], axis=-1)
        return points, valid

    def make_table(self):
        points, valid = self.directions()
        if self.mirror:
            points, valid = points[:, ::-1], valid[:, ::-1]
        if self.turns:
            points, valid = np.rot90(points, self.turns), np.rot90(valid, self.turns)
        side, size = self.side, self.size
        homog = np.concatenate([points, np.ones((side, side, 1))], axis=-1)
        # the last entry of the pictures is one black pixel, for everything
        # that no viewport shows
        black = len(self.matrices) * size * size
        table = np.full((side, side), black, dtype=np.int64)
        todo = valid.copy()
        for num, mat in enumerate(self.matrices):
            clip = homog @ mat.T
            with np.errstate(divide='ignore', invalid='ignore'):
                x, y = clip[..., 0] / clip[..., 3], clip[..., 1] / clip[..., 3]
                # a little over the edge, so that no line is left out where
                # two viewports meet
                inside = todo & (clip[..., 3] > 0) & (np.abs(x) <= 1.0001) & (np.abs(y) <= 1.0001)
            col = np.clip(((x[inside] + 1) / 2 * size).astype(int), 0, size - 1)
            row = np.clip(((y[inside] + 1) / 2 * size).astype(int), 0, size - 1)
            table[inside] = num * size * size + row * size + col
            todo &= ~inside
        # only the pixels that a viewport shows are looked up for each frame
        self.where = np.flatnonzero(table.ravel() != black)
        self.source = table.ravel()[self.where]
        # in a ring the video is cut to the disc inside it
        coords = (np.arange(self.video) + .5) / self.video * 2 - 1
        self.disc = np.hypot(*np.meshgrid(coords, coords)) <= 1 if self.layout == 'ring' else None
        return table

    def compose(self, strip, frame=None):
        """Make the picture: the surround, with the video in the middle.

        Parameters
        ----------
        strip : np.ndarray, shape (viewports, size, size, 3), uint8
            The small pictures of the viewports, bottom row first.
        frame : np.ndarray, shape (video, video), uint8, default=None
            The video frame for the middle.

        Returns
        -------
        img : np.ndarray, shape (side, side, 3), uint8
        """
        img = np.zeros((self.side * self.side, 3), dtype='uint8')
        if strip is not None:
            img[self.where] = strip.reshape(-1, 3)[self.source]
        img = img.reshape(self.side, self.side, 3)
        if frame is not None:
            pad, video = self.pad, self.video
            if frame.ndim == 2:
                frame = frame[..., None]
            middle = img[pad:pad + video, pad:pad + video]
            if self.disc is None:
                middle[:] = frame[:video, :video]
            else:
                middle[self.disc] = np.broadcast_to(frame[:video, :video], middle.shape)[self.disc]
        return img
