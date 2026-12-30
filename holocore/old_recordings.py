"""Playback files for recordings that magnocube made.

A recording of magnocube is an h5 file with the headings and the
parameters of each test and an mp4 of the fly. It has no record of
which video frame belongs to which heading, and no copy of its
script, so run_gui.py --play cannot show it. This makes a second h5
file for each recording, in the folder playback next to it, that has
what the playback needs. The recording itself is only read.

How the video is lined up with the data: magnocube stored every frame
that the camera thread had received since the last call of
update_heading, and kept the heading of the newest one. So the stored
headings of a test are, in order, the headings of some of the frames
of the video. The heading is measured again in every frame of the
video with the ring settings of the recording, and the frames that
the stored headings came from are found by their values (see
align_samples). A frame then arrived between the times of two
headings, which were stored (realtime), so its time is known to about
one step of the stimulus.

The recordings of 2026 also stored when each frame arrived
(camera_image_frame_arrival_timestamps). Those times are used as they
are, and the headings only say how many frames the heading that the
stimulus got was behind the newest frame (see align_by_record).

What is not a record of the day: the script in the file is the
holocore version of the experiment (from magno_experiments, by the
name of the folder of the recording), which draws the same stimulus
from the stored parameters of each test. The script that ran is kept
beside it if a copy lies in the folder of the recording. The file
says that it was reconstructed, and it has no seal.

usage:
    python -m holocore.old_recordings FOLDER_OR_H5 [...]
"""
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

FORMAT = 'holocube playback of a magnocube recording, version 1'
SUBFOLDER = 'playback'
ARRIVALS = 'camera_image_frame_arrival_timestamps'      # when each frame arrived, in the recordings that have it


def wrap(angles):
    """Angles in radians, brought into -pi to pi."""
    return (angles + np.pi) % (2 * np.pi) - np.pi


def measure_headings(video_fn, thresh, inner_r, outer_r, invert=True, progress=None, limit=None):
    """The heading in every frame of a video (radians, as the camera
    gives them, without smoothing).

    Parameters
    ----------
    video_fn : str
    thresh, inner_r, outer_r, invert
        The tracking settings, as in video_player.config.
    progress : function, default=None
        Called with the number of frames done, now and then.
    limit : int, default=None
        Stop after this many frames.
    """
    import configparser
    from holocore import camera as cam_mod
    config = configparser.ConfigParser()
    config.read_string(cam_mod.default_config)
    for key, val in (('thresh', int(thresh)), ('inner_r', float(inner_r)), ('outer_r', float(outer_r)),
                     ('invert', bool(invert))):
        config['video_parameters'][key] = str(val)
    with tempfile.TemporaryDirectory(prefix='holocube_old_') as temp:
        config_fn = os.path.join(temp, 'video_player.config')
        with open(config_fn, 'w') as file:
            config.write(file)
        cam = cam_mod.Camera(kalman=False, config_fn=config_fn)
        cam.setup(video_fn)
        try:
            # the frames go through the buffer one at a time, as if each had just arrived
            cam.capturing = True
            cam.buffer = np.zeros((4, cam.height, cam.width), dtype='uint8')
            cam.buffer_start = cam.buffer_stop = 0
            headings = []
            # the camera took the first frame of the video when it was set up
            first = getattr(cam, 'first_frame', None)
            for frame in itertools.chain([] if first is None else [first], cam.video):
                if frame is None or (limit is not None and len(headings) >= limit):
                    break
                cam.buffer[cam.buffer_stop] = frame
                cam.buffer_stop = (cam.buffer_stop + 1) % len(cam.buffer)
                headings.append(float(cam.update_heading()))
                if len(headings) % 500 == 0:
                    # the camera keeps every heading: only the last one is needed here
                    cam.headings = cam.headings[-10:]
                    cam.headings_unwrapped = cam.headings_unwrapped[-10:]
                    if progress is not None:
                        progress(len(headings))
        finally:
            cam.capturing = False
            try:
                cam.video.close()
            except Exception:
                pass
    return np.array(headings)


def best_path(measured, headings, center, half, empty_cost, prior=None, weight=0., slack=1.):
    """The frame of each stored heading that costs the least in all.

    A stored heading costs how far it is from the heading measured in
    its frame. The frames do not go back. A heading can stay on the
    frame of the one before it (no new frame had come: magnocube then
    stored a prediction), for empty_cost. With a prior, a frame also
    costs weight for each frame that it is further than slack from
    where the prior has it.

    Parameters
    ----------
    measured : np.ndarray
        The heading in every frame of the video.
    headings : np.ndarray
        The stored headings, in the order that they were taken.
    center : np.ndarray
        About where the frame of each stored heading is.
    half : int
        How many frames to either side of center to look.
    """
    n_samples, n_frames, width = len(headings), len(measured), 2 * half + 1
    low = np.clip(np.round(center).astype(np.int64) - half, 0, max(n_frames - width, 0))
    low = np.maximum.accumulate(low)
    # for each heading and frame, the frame of the heading before it (counted from the start of its band)
    back = np.zeros((n_samples, width), dtype=np.int16)
    inds = np.arange(width)
    big = 1e12
    costs = None
    for num in range(n_samples):
        frames = low[num] + inds
        inside = frames < n_frames
        cost = np.full(width, big)
        cost[inside] = np.abs(wrap(measured[frames[inside]] - headings[num]))
        cost[~np.isfinite(cost)] = big if np.isfinite(headings[num]) else 0.
        if prior is not None:
            away = np.maximum(np.abs(frames - prior[num]) - slack, 0)
            cost = cost + weight * away
        if num == 0:
            costs = cost
            continue
        shift = int(low[num] - low[num - 1])
        # the least cost of having the heading before this one on any earlier frame
        least = np.minimum.accumulate(costs)
        where = np.maximum.accumulate(np.where(costs == least, inds, 0))
        before = inds - 1 + shift               # the frame below each one, in the band of the last heading
        known = before >= 0
        before = np.clip(before, 0, width - 1)
        new = np.where(known, least[before], np.inf) + cost
        new_from = where[before]
        # or on the same frame
        same = np.full(width, np.inf)
        if shift < width:
            same[:width - shift] = costs[shift:]
        same = same + (0. if headings[num] == headings[num - 1] else empty_cost)
        if prior is not None:
            same = same + weight * away
        take_new = new <= same
        costs = np.where(take_new, new, same)
        back[num] = np.where(take_new, new_from, np.minimum(inds + shift, width - 1))
    path = np.zeros(n_samples, dtype=np.int64)
    frame = int(low[-1] + np.argmin(costs))
    for num in range(n_samples - 1, -1, -1):
        path[num] = frame
        if num:
            frame = int(low[num - 1] + back[num][frame - low[num]])
    return path


def best_steps(measured, headings, center, half, expected, weight, empty_cost):
    """The frame of each stored heading that costs the least in all,
    when the number of new frames from one heading to the next is
    known roughly.

    As in best_path, a stored heading costs how far it is from the
    heading measured in its frame. Taking in k new frames where
    expected says e costs weight * |k - e|, so that where the headings
    say nothing (a fly that sits still) the frames are shared out by
    the time between the headings. Where expected is not a number, any
    number of new frames is free (the first heading of a test).

    Parameters
    ----------
    measured, headings, center, half
        As for best_path.
    expected : np.ndarray
        The number of new frames that each heading is expected to
        have taken in: the frames a second times the seconds since
        the heading before it.
    """
    n_samples, n_frames, width = len(headings), len(measured), 2 * half + 1
    low = np.clip(np.round(center).astype(np.int64) - half, 0, max(n_frames - width, 0))
    low = np.maximum.accumulate(low)
    # for each heading and frame, the frame of the heading before it (counted from the start of its band)
    back = np.zeros((n_samples, width), dtype=np.int16)
    inds = np.arange(width)
    big = 1e12
    costs = None
    for num in range(n_samples):
        frames = low[num] + inds
        inside = frames < n_frames
        cost = np.full(width, big)
        cost[inside] = np.abs(wrap(measured[frames[inside]] - headings[num]))
        cost[~np.isfinite(cost)] = big if np.isfinite(headings[num]) else 0.
        if num == 0:
            costs = cost
            continue
        here = inds + int(low[num] - low[num - 1])     # each frame, counted in the band of the heading before
        expect = expected[num]
        free = not np.isfinite(expect)
        # no new frame: on the frame of the heading before
        known = here < width
        best = np.where(known, costs[np.clip(here, 0, width - 1)], np.inf)
        best = best + (0. if headings[num] == headings[num - 1] else empty_cost) + (0. if free else weight * expect)
        best_from = np.minimum(here, width - 1)
        # fewer new frames than expected, one number at a time
        enough = 1 if free else max(int(np.ceil(expect)), 1)
        for step in range(1, min(enough, width)):
            there = here - step
            known = (there >= 0) & (there < width)
            there = np.clip(there, 0, width - 1)
            cand = np.where(known, costs[there], np.inf) + cost + weight * (expect - step)
            better = cand < best
            best = np.where(better, cand, best)
            best_from = np.where(better, there, best_from)
        # as many as expected or more: from whichever earlier frame is the cheapest, with
        # what the frames in between cost (costs[f'] + weight * (f - f' - expect))
        slope = 0. if free else weight
        reach = costs - slope * (low[num - 1] + inds)
        least = np.minimum.accumulate(reach)
        where = np.maximum.accumulate(np.where(reach == least, inds, 0))
        there = here - enough
        known = there >= 0
        there = np.clip(there, 0, width - 1)
        cand = np.where(known, least[there], np.inf) + cost + (0. if free else slope * (frames - expect))
        better = cand < best
        costs = np.where(better, cand, best)
        back[num] = np.where(better, where[there], best_from)
    # magnocube stored frames only as it took a heading, so none are expected after the last one
    costs = costs + weight * np.maximum(n_frames - 1 - (low[-1] + inds), 0)
    path = np.zeros(n_samples, dtype=np.int64)
    frame = int(low[-1] + np.argmin(costs))
    for num in range(n_samples - 1, -1, -1):
        path[num] = frame
        if num:
            frame = int(low[num - 1] + back[num][frame - low[num]])
    return path


def align_samples(measured, headings, times, weight=.2, empty_cost=2.):
    """Which frame of the video each stored heading came from.

    Parameters
    ----------
    measured : np.ndarray
        The heading in every frame of the video (see measure_headings).
    headings, times : np.ndarray, shape (tests, samples)
        The stored headings (camera_heading) and when each was taken
        (realtime), with the tests in the order that they ran.

    Returns
    -------
    frames : np.ndarray, shape (tests, samples)
        The newest frame of the video when each heading was taken, or
        -1 where there is no heading (the end of a test that was
        stopped has no times).
    info : dict
        How well it went: the frames a second of the video in real
        time, how far the stored headings are from the measured ones
        (degrees), how many headings had no new frame, and
        doubtful_tests: the tests (rows) where the headings fit the
        video too badly to place each frame, so that the frames there
        go by the clock when the camera was faster than the stimulus
        (doubtful: whether there is such a test).
    """
    shape = headings.shape
    valid = np.isfinite(times)
    head, when = headings[valid], times[valid]
    # where each test starts and stops among the headings that are there
    counts = valid.sum(axis=1)
    stops = np.cumsum(counts)
    parts = [slice(int(stop - count), int(stop)) for stop, count in zip(stops, counts) if count]
    n_frames = len(measured)
    # 1. by the headings alone, looking widely: about where the frames are
    rate = n_frames / max(when[-1] - when[0], 1e-6)
    center = (n_frames - 1) - (when[-1] - when) * rate
    half = int(min(max(400, .01 * n_frames), 1500))
    first = best_path(measured, head, center, half, np.radians(3.))
    # 2. where the fly turns, the frame of a heading is certain: that gives the
    # frames a second of the video in real time, and about where the frames
    # of the other headings are
    prior = np.zeros(len(head))
    rates = []
    rows = []
    for part in parts:
        # turning: this heading is not the one before it, nor the one after it
        change = np.abs(wrap(np.diff(head[part])))
        turn = np.zeros(part.stop - part.start)
        if len(change) > 1:
            turn[1:-1] = np.minimum(change[:-1], change[1:])
        error = np.abs(wrap(measured[first[part]] - head[part]))
        sure = (turn > np.radians(1.)) & (error < np.radians(.5)) & (np.diff(first[part], prepend=-1) > 0)
        rows.append((part, np.flatnonzero(sure)))
        if sure.sum() >= 20:
            rates.append(np.polyfit(when[part][sure], first[part][sure], 1)[0])
    if rates:
        rate = float(np.median(rates))
    else:
        # hardly a turn in the whole recording: by the frames from the first heading to the last
        rate = float((first[-1] - first[0]) / max(when[-1] - when[0], 1e-6))
    for part, sure in rows:
        stamp, frame = when[part], first[part].astype(float)
        if len(sure) >= 2:
            guess = np.interp(stamp, stamp[sure], frame[sure])
            early, late = stamp < stamp[sure[0]], stamp > stamp[sure[-1]]
            guess[early] = frame[sure[0]] + (stamp[early] - stamp[sure[0]]) * rate
            guess[late] = frame[sure[-1]] + (stamp[late] - stamp[sure[-1]]) * rate
        elif len(sure) == 1:
            guess = frame[sure[0]] + (stamp - stamp[sure[0]]) * rate
        else:
            # a fly that never turned in this test: a line through all of it
            guess = np.median(frame - stamp * rate) + stamp * rate
        prior[part] = guess
    prior = np.clip(prior, 0, n_frames - 1)
    # 3. again, near that, and now the frames that a heading took in also go
    # by the time since the heading before it
    expected = np.full(len(head), np.nan)
    expected[1:] = np.diff(when) * rate
    for part in parts:
        expected[part.start] = np.nan          # the first heading of a test also took in what came between tests
    frames = best_steps(measured, head, prior, 100, expected, np.radians(weight), np.radians(empty_cost))
    step = float(np.median(np.diff(when)))
    empties = np.diff(frames) == 0
    # 4. the stored headings of a test should be the measured ones to a fraction
    # of a degree, and with a camera that is faster than the stimulus nearly
    # every heading should have had a new frame. A test where they are not is
    # one where the tracking settings were not the stored ones (they are stored
    # once, at the start), or the tracking was unsteady. There the headings
    # cannot place each frame, and the best fit wanders: the frames of such a
    # test go at the pace of the clock, and the headings only say where the
    # test starts. (Not with a camera slower than the stimulus: there many
    # headings truly have no new frame, and going by the clock is the worse.)
    error = np.degrees(np.abs(wrap(measured[frames] - head)))
    faster = rate * step >= 1.05
    poor = []
    fits = []
    for num, part in enumerate(parts):
        if part.stop - part.start < 20:
            fits.append([0., 0., 0.])
            continue
        without = float(np.mean(np.diff(frames[part]) == 0))
        fits.append([round(without, 4), round(float(np.median(error[part])), 3),
                     round(float(np.percentile(error[part], 95)), 3)])
        if fits[-1][2] > (1.5 if faster else 3.) or (faster and without > .02):
            poor.append(num)
    if poor and faster:
        stiff = best_steps(measured, head, prior, 100, expected, np.radians(50 * weight), np.radians(20 * empty_cost))
        for num in poor:
            frames[parts[num]] = stiff[parts[num]]
        frames = np.maximum.accumulate(frames)
        error = np.degrees(np.abs(wrap(measured[frames] - head)))
    steps = np.diff(frames)
    starts = np.array([part.start - 1 for part in parts[1:]], dtype=int)      # the steps from one test into the next
    inside = np.ones(len(steps), dtype=bool)
    inside[starts] = False
    info = {'frames_per_second': rate,
            'tests_with_turns': len(rates),
            'error_median': float(np.nanmedian(error)),
            'error_95': float(np.nanpercentile(error, 95)),
            'error_99': float(np.nanpercentile(error, 99)),
            'no_new_frame': int(empties[inside].sum()),
            'one_new_frame': int((steps[inside] == 1).sum()),
            'more_new_frames': int((steps[inside] > 1).sum()),
            'frames_between_tests': [int(steps[ind]) for ind in starts],
            'frames_before_first': int(frames[0]),
            'frames_after_last': int(n_frames - 1 - frames[-1])}
    info['headings'] = int(len(head))
    info['heading_step'] = step
    # by the rows of headings (a row without headings is not a part)
    rows = np.flatnonzero(counts > 0)
    info['doubtful_tests'] = [int(rows[num]) for num in poor]
    info['doubtful'] = bool(poor)
    info['doubtful_by_clock'] = bool(poor and faster)
    # of each test, in the first fit: the share of headings without a new frame, and the
    # median and the 95% of the difference between stored and measured headings (degrees)
    info['test_fits'] = fits
    table = np.full(shape, -1, dtype=np.int64)
    table[valid] = frames
    return table, info


def usable_arrivals(arrival, times, n_frames):
    """Why the stored arrival times of the frames cannot be used to
    line up the video, or None if they can."""
    there = np.isfinite(times)
    if arrival is None or arrival.ndim != 1 or len(arrival) < 2:
        return "there are too few of them"
    if not np.all(np.isfinite(arrival)) or np.any(np.diff(arrival) < 0):
        return "they have gaps or go back"
    if len(arrival) > n_frames:
        return f"there are {len(arrival)} of them and {n_frames} frames in the video"
    if arrival[0] > times[there].min() or arrival[-1] < times[there].max() - 1.:
        return "they do not span the times of the headings"
    return None


def align_by_record(measured, headings, times, arrival, weight=1.):
    """Which frame of the video each stored heading came from, for a
    recording that stored when each frame arrived.

    The frames of the video are the frames of that record, in order
    (the video goes on for about a second after it). So the newest
    frame at each heading is known from the times alone. The heading
    that the stimulus got then was that of an earlier frame, as it
    takes time to measure one: how many frames earlier is found where
    the fly turns, by which of the measured headings the stored ones
    follow. Two things are looked at for each number of frames: how
    far the stored headings are from the measured ones once their
    usual difference is taken off (ring settings that were not the
    stored ones shift every heading), and how far the change from one
    heading to the next is from the measured change. The first tells
    most with a fly that turns steadily, the second with one that
    jitters. That number is one for the whole recording; each
    heading can then be one frame off it where that fits its value
    better by more than weight degrees (and twice the usual
    difference of the recording).

    Parameters
    ----------
    measured, headings, times
        As for align_samples.
    arrival : np.ndarray
        When each frame arrived, on the clock of times.

    Returns
    -------
    frames, info
        As align_samples gives them. doubtful here means that the
        headings do not agree with the record: the fly turned a lot
        and no number of frames behind fits, or the one that fits is
        not a possible one, or a test fits a different number than
        the rest. The times of the frames are then not to be trusted.
        Possible is from 0 to 2 frames or, with a stimulus loop
        slower than the camera, the frames of two of its steps (a
        heading is at most about a step of the loop old, plus the
        time to measure it): frames_behind_most.
    """
    shape = headings.shape
    valid = np.isfinite(times)
    head, when = headings[valid], times[valid]
    counts = valid.sum(axis=1)
    stops = np.cumsum(counts)
    parts = [slice(int(stop - count), int(stop)) for stop, count in zip(stops, counts) if count]
    n_frames = len(measured)
    last = min(len(arrival), n_frames) - 1
    # the newest frame that had arrived when each heading was taken
    newest = np.searchsorted(arrival, when, side='right') - 1
    lags = np.arange(-8, 9)
    cands = np.clip(newest[None] - lags[:, None], 0, last)
    seen = measured[cands]
    apart = wrap(seen - head[None])
    # how each heading changed from the one before it, stored and measured
    change = np.degrees(wrap(np.diff(head)))
    seen_change = np.degrees(wrap(np.diff(seen, axis=1)))
    differ = np.degrees(np.abs(wrap(np.radians(seen_change - change[None]))))
    # only where the fly turns do the headings tell one frame from the next. The same
    # headings are asked for every number of frames, so that the answers can be compared
    beside = np.abs(wrap(np.diff(seen, axis=0)))
    beside[~np.isfinite(beside)] = 0.
    telling = (beside.max(axis=0) > np.radians(2.)) & np.isfinite(apart).all(axis=0)
    stepping = np.isfinite(differ).all(axis=0) & ((np.abs(change) > 1.) | (np.abs(seen_change).max(axis=0) > 1.))
    for part in parts[1:]:
        stepping[part.start - 1] = False          # from one test into the next

    def fit(part):
        """The number of frames behind that fits these headings best, or
        None if none stands out, and how many headings said so."""
        steps = slice(part.start, max(part.stop - 1, part.start))
        mine, mine_steps = telling[part], stepping[steps]
        count = int(mine.sum())
        if count < 20 or mine_steps.sum() < 20:
            return None, count
        away = apart[:, part][:, mine]
        scores = np.array([np.median(np.abs(wrap(away - np.median(away, axis=1)[:, None])), axis=1),
                           np.median(differ[:, steps][:, mine_steps], axis=1)])
        # each of the two against what is usual for it over all the numbers of frames
        scores = (scores / np.maximum(np.median(scores, axis=1), 1e-9)[:, None]).sum(axis=0)
        # the best one (of several that are as good, the one nearest to one frame behind)
        least = np.flatnonzero(scores <= scores.min() + 1e-9)
        best = int(least[np.argmin(np.abs(lags[least] - 1))])
        if not scores[best] <= .8 * np.median(np.delete(scores, best)):
            return None, count
        return int(lags[best]), count

    lag, told = fit(slice(0, len(head)))
    known = lag is not None
    unfit = not known and told >= 100       # a fly that turned a lot, and still no number fits
    if not known:
        lag = 1         # as in the recordings where it could be found
    at = int(np.flatnonzero(lags == lag)[0])
    # each heading on the frame that fits it, at most one frame off (the usual difference
    # between the stored headings and the measured ones is left out of that)
    low, high = max(at - 1, 0), min(at + 1, len(lags) - 1)
    centre = apart[at]
    bias = float(np.nanmedian(centre)) if np.isfinite(centre).any() else 0.
    near = np.degrees(np.abs(wrap(apart[low:high + 1] - bias)))
    near[~np.isfinite(near)] = 0.
    typical = float(np.median(near[at - low]))
    near = near + (weight + 2. * typical) * (np.arange(low, high + 1) != at)[:, None]
    pick = np.argmin(near, axis=0) + low
    frames = np.maximum.accumulate(cands[pick, np.arange(len(head))])
    off = np.degrees(np.abs(wrap(measured[frames] - head)))
    poor, fits, with_turns = [], [], 0
    for num, part in enumerate(parts):
        if part.stop - part.start < 20:
            fits.append([0., 0., 0.])
            continue
        fits.append([round(float(np.mean(np.diff(frames[part]) == 0)), 4), round(float(np.nanmedian(off[part])), 3),
                     round(float(np.nanpercentile(off[part], 95)), 3)])
        own, own_told = fit(part)
        if own is not None:
            with_turns += 1
            if abs(own - lag) > 1:
                poor.append(num)
    steps = np.diff(frames)
    starts = np.array([part.start - 1 for part in parts[1:]], dtype=int)
    inside = np.ones(len(steps), dtype=bool)
    inside[starts] = False
    rows = np.flatnonzero(counts > 0)
    rate = float(1. / max(np.median(np.diff(arrival)), 1e-9))
    step = float(np.median(np.diff(when)))
    most = max(2, int(np.ceil(2. * step * rate)))
    info = {'frames_per_second': rate,
            'tests_with_turns': with_turns,
            'error_median': float(np.nanmedian(off)),
            'error_95': float(np.nanpercentile(off, 95)),
            'error_99': float(np.nanpercentile(off, 99)),
            'no_new_frame': int((steps[inside] == 0).sum()),
            'one_new_frame': int((steps[inside] == 1).sum()),
            'more_new_frames': int((steps[inside] > 1).sum()),
            'frames_between_tests': [int(steps[ind]) for ind in starts],
            'frames_before_first': int(frames[0]),
            'frames_after_last': int(n_frames - 1 - frames[-1]),
            'headings': int(len(head)),
            'heading_step': step,
            'by_record': True,
            'record_frames': int(len(arrival)),
            'frames_behind': int(lag),
            'frames_behind_known': bool(known),
            'frames_behind_most': most,
            'headings_that_tell': int(told),
            'heading_offset': round(float(np.degrees(bias)), 3),
            'frames_off_behind': [int((pick == at - 1).sum()), int((pick == at).sum()), int((pick == at + 1).sum())],
            'doubtful_tests': [int(rows[num]) for num in poor],
            'doubtful': bool(poor or unfit or (known and not 0 <= lag <= most)),
            'doubtful_by_clock': False,
            'test_fits': fits}
    table = np.full(shape, -1, dtype=np.int64)
    table[valid] = frames
    return table, info


def frame_log(frames, times, n_frames, events, arrival=None):
    """The time, the events, the test and the sample of every frame of
    the video, as TrackingTrial.store_frame_log stores them, from the
    frame of each stored heading.

    The frames that a heading took in arrived after the heading before
    it and not after itself: they are put evenly in between. The first
    heading of a test also took in the frames since the test before
    (not all of them were stored: the ones that were are taken as the
    last ones, at the pace of the video): those from before the first
    step of the test are between tests (test -1).

    With arrival (when each frame arrived, for the recordings that
    stored it) the times are those, and the frames of the video after
    the last of them go on at their pace.
    """
    n_tests, n_samples = frames.shape
    steps = np.diff(times, axis=1)
    step = float(np.median(steps[np.isfinite(steps)]))
    paces = []
    for row in range(n_tests):
        there = np.flatnonzero(frames[row] >= 0)
        if len(there) > 1 and frames[row, there[-1]] > frames[row, there[0]]:
            paces.append((times[row, there[-1]] - times[row, there[0]]) / (frames[row, there[-1]] - frames[row, there[0]]))
    interval = float(np.median(paces)) if paces else step       # seconds from one frame to the next
    stamp = np.zeros(n_frames)
    given = None
    if arrival is not None:
        interval = float(np.median(np.diff(arrival)))
        given = np.array(arrival[:n_frames], dtype=float)
        if len(given) < n_frames:
            given = np.append(given, given[-1] + (np.arange(n_frames - len(given)) + 1) * interval)
    test = np.full(n_frames, -1, dtype=np.int64)
    sample = np.zeros(n_frames, dtype=np.int64)
    event = np.zeros(n_frames, dtype=np.int64)
    last_frame, last_time = -1, None
    for row in range(n_tests):
        for col in range(n_samples):
            if frames[row, col] < 0:
                continue                 # the test was stopped before this
            frame, now = int(frames[row, col]), float(times[row, col])
            count = frame - last_frame
            if count > 0:
                inds = np.arange(last_frame + 1, frame + 1)
                if last_time is None:
                    # before the first heading: at the pace of the video
                    stamp[inds] = now - (frame - inds + .5) * interval
                else:
                    stamp[inds] = last_time + (np.arange(count) + .5) * (now - last_time) / count
                    if col == 0:
                        # not all the frames from between two tests were stored: the ones
                        # that were are the last ones, at the pace of the video
                        stamp[inds] = np.maximum(stamp[inds], now - (frame - inds + .5) * interval)
                if given is not None:
                    stamp[inds] = given[inds]
                if col == 0:
                    in_test = stamp[inds] > now - 1.5 * step
                    in_test[-1] = True
                    test[inds[in_test]] = row
                else:
                    test[inds] = row
                    sample[inds] = col
            last_frame, last_time = frame, now
        mine = np.flatnonzero(test == row)
        if len(mine):
            event[mine[0]] |= events['TEST_START']
            event[mine[-1]] |= events['TEST_STOP']
    if last_frame < n_frames - 1:
        inds = np.arange(last_frame + 1, n_frames)
        stamp[inds] = last_time + (inds - last_frame) * interval
    if given is not None:
        stamp = given
    if n_frames:
        event[0] |= events['EXP_START']
        event[-1] |= events['EXP_STOP']
    return {'time': stamp, 'event': event, 'test': test, 'sample': sample}


def spread_smooth(smooth, raw):
    """The smoothed headings of a test, each with the raw heading that
    it was made from.

    magnocube stored no smoothed heading when no new frame had come:
    the row is shorter than the row of raw headings, and what the
    experiment got then was a prediction, which is in the raw row. So
    the smoothed ones are put in order on the raw ones that they are
    closest to, and the places left over get the raw value.
    """
    values = smooth[np.isfinite(smooth)]
    whole = np.array(raw, dtype=float)
    # a test that was stopped has no headings after that
    there = np.flatnonzero(np.isfinite(whole))
    raw = whole[:there[-1] + 1] if len(there) else whole[:0]
    n_raw, n_val = len(raw), len(values)
    spare = n_raw - n_val
    if n_val == 0 or n_raw == 0:
        return whole
    if spare <= 0:
        whole[:n_raw] = values[:n_raw]
        return whole
    # costs[j]: the least cost with the value before this one put j places late
    offsets = np.arange(spare + 1)
    back = np.zeros((n_val, spare + 1), dtype=np.int64)
    costs = np.zeros(spare + 1)
    for num in range(n_val):
        least = np.minimum.accumulate(costs)
        back[num] = np.maximum.accumulate(np.where(costs == least, offsets, 0))
        fit = np.abs(wrap(values[num] - raw[num + offsets]))
        fit[~np.isfinite(fit)] = 0.
        costs = least + fit
    offset = int(np.argmin(costs))
    for num in range(n_val - 1, -1, -1):
        whole[num + offset] = values[num]
        offset = int(back[num][offset])
    return whole


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read_text(fn):
    with open(fn, 'r', encoding='utf-8', errors='replace', newline='') as file:
        return file.read().replace('\r\n', '\n')


def find_script(folder, scripts):
    """The holocore version of the experiment of a folder of
    recordings: the file in scripts with the name of the folder."""
    name = os.path.basename(os.path.normpath(folder))
    for cand in (name + '.py', name + '_exp.py'):
        path = os.path.join(scripts, cand)
        if os.path.exists(path):
            return path
    return None


def playback_name(fn):
    """Where the playback file of a recording goes."""
    folder, name = os.path.split(os.path.abspath(fn))
    return os.path.join(folder, SUBFOLDER, name)


def convert(fn, script_fn, measured=None, viewport=None, freq=120, progress=None, again=False):
    """Make the playback file of one recording of magnocube.

    Parameters
    ----------
    fn : str
        The h5 file of the recording. Its video is the mp4 with the
        same name, next to it.
    script_fn : str
        The holocore version of the script of the experiment.
    measured : np.ndarray, default=None
        The heading in every frame of the video, if it was measured
        before (see measure_headings).
    viewport : str, default=None
        The name of a viewport config file in the folder of the
        playback files, to draw the stimulus with.
    freq : int, default=120
        The frames a second that the scheduler was set to.
    again : bool, default=False
        Replace a playback file that this function made before. Without
        it, a file that is there is an error.

    Returns
    -------
    out_fn : str
        The file that was made.
    info : dict
        How the video was lined up (see align_samples).
    """
    import h5py
    from holocore.camera import EVENTS
    fn = os.path.abspath(fn)
    video_fn = os.path.splitext(fn)[0] + '.mp4'
    out_fn = playback_name(fn)
    if os.path.exists(out_fn):
        if not again:
            raise FileExistsError(f"{out_fn} is there already")
        with h5py.File(out_fn, 'r') as file:
            mine = 'video_frames' in file and bool(file['video_frames'].attrs.get('reconstructed', False))
        if not mine:
            raise FileExistsError(f"{out_fn} is there and was not made by this program: it is left alone")
    if not os.path.exists(video_fn):
        raise FileNotFoundError(f"no video {os.path.basename(video_fn)} next to the data file")
    with h5py.File(fn, 'r') as file:
        for key in ('camera_heading', 'realtime'):
            if key not in file or file[key].ndim not in (1, 2) or file[key].shape[-1] < 3:
                raise ValueError(f"no {key} of its tests")
        attrs = dict(file.attrs)
        # an experiment that was stopped in its first test has that one test, as a row and not a table
        single = file['camera_heading'].ndim == 1
        headings = np.atleast_2d(np.asarray(file['camera_heading'], dtype=float))
        times = np.atleast_2d(np.asarray(file['realtime'], dtype=float))
        smooth = None
        if 'camera_heading_smooth' in file and file['camera_heading_smooth'].ndim == file['camera_heading'].ndim:
            smooth = np.atleast_2d(np.asarray(file['camera_heading_smooth'], dtype=float))
        stops = np.atleast_1d(np.asarray(file['stop_test'], dtype=float)) if 'stop_test' in file else None
        arrival = np.asarray(file[ARRIVALS], dtype=float) if ARRIVALS in file else None
    if times.shape != headings.shape:
        raise ValueError("the times and the headings do not have the same shape")
    there = np.isfinite(times)
    if there.sum() < 3 or np.any(np.diff(times[there]) < 0):
        raise ValueError("the times of the headings are not there, or go back")
    if any(row.any() and not row[:row.sum()].all() for row in there):
        raise ValueError("there are gaps in the times of the headings")
    if measured is None:
        for key in ('thresh', 'inner_r', 'outer_r'):
            if key not in attrs:
                raise ValueError(f"the tracking setting {key} was not stored")
        measured = measure_headings(video_fn, attrs['thresh'], attrs['inner_r'], attrs['outer_r'],
                                    bool(attrs.get('invert', True)), progress)
    unusable = usable_arrivals(arrival, times, len(measured)) if arrival is not None else None
    if arrival is not None and unusable is None:
        frames, info = align_by_record(measured, headings, times, arrival)
        log = frame_log(frames, times, len(measured), EVENTS, arrival)
    else:
        frames, info = align_samples(measured, headings, times)
        log = frame_log(frames, times, len(measured), EVENTS)
        info['by_record'] = False
        if unusable is not None:
            info['record_not_used'] = unusable
    info['video_frames'] = int(len(measured))
    info['seconds'] = float(times[there].max() - times[there].min())

    script = read_text(script_fn)
    original, original_name = None, None
    for name in sorted(os.listdir(os.path.dirname(fn))):
        if name.endswith('_exp.py'):
            original, original_name = read_text(os.path.join(os.path.dirname(fn), name)), name
            break
    experiment = attrs.get('experiment', os.path.basename(os.path.dirname(fn)))
    if isinstance(experiment, bytes):
        experiment = experiment.decode('utf-8', 'replace')
    experiment = os.path.basename(str(experiment).replace('\\', '/'))

    os.makedirs(os.path.dirname(out_fn), exist_ok=True)
    partial = out_fn + '.part'
    try:
        with h5py.File(fn, 'r') as file, h5py.File(partial, 'w') as out:
            # all that the recording has, as it is
            for key, val in file.attrs.items():
                out.attrs[key] = val
            for key in file.keys():
                file.copy(key, out)
            text = h5py.string_dtype()
            if smooth is not None and smooth.shape[0] == headings.shape[0] and (
                    smooth.shape != headings.shape or np.isnan(smooth).any()):
                # the smoothed heading that each step of the stimulus got
                kept = out.create_group('as_stored')
                kept.create_dataset('camera_heading_smooth', data=smooth[0] if single else smooth)
                del out['camera_heading_smooth']
                fixed = np.array([spread_smooth(smooth[row], headings[row]) for row in range(len(headings))])
                dset = out.create_dataset('camera_heading_smooth', data=fixed[0] if single else fixed)
                dset.attrs['note'] = ("put back in step with camera_heading: the stored rows are shorter, with "
                                      "no value where no new frame had come (as_stored has them as they were)")
            grp = out.create_group('video_frames')
            for key in ('time', 'event', 'test', 'sample'):
                grp.create_dataset(key, data=log[key])
            grp.create_dataset('heading', data=measured)
            grp.create_dataset('frame_of_sample', data=frames)
            grp.attrs['event_codes'] = json.dumps(EVENTS)
            grp.attrs['video_fn'] = '../' + os.path.basename(video_fn)
            grp.attrs['reconstructed'] = True
            if info['by_record']:
                grp.attrs['note'] = ("put together afterwards by holocore.old_recordings: time is when the frame "
                                     "arrived, as the recording stored it (the frames after the last stored time go "
                                     "on at the same pace), heading is measured again in each frame, and "
                                     "frame_of_sample is the frame that each stored heading came from")
            else:
                grp.attrs['note'] = ("found from the video afterwards by holocore.old_recordings: heading is measured "
                                     "again in each frame, frame_of_sample is the newest frame at each stored heading, "
                                     "and time is between the times of two headings")
            grp.attrs['alignment'] = json.dumps(info)
            grp.attrs['doubtful'] = info['doubtful']
            # the exact times of the events, as far as they were stored
            codes, stamps, rows = [EVENTS['EXP_START']], [float(attrs.get('start_exp', times[0, 0]))], [-1]
            step = float(np.median(np.diff(times[there])))
            for row in range(len(times)):
                if not there[row].any():
                    continue
                codes += [EVENTS['TEST_START'], EVENTS['TEST_STOP']]
                stop = float(stops[row]) if stops is not None and len(stops) == len(times) else np.nan
                if not np.isfinite(stop):
                    stop = float(times[row][there[row]][-1])
                stamps += [float(times[row, 0]) - step, stop]
                rows += [row, row]
            codes.append(EVENTS['EXP_STOP'])
            stamps.append(float(attrs.get('stop_exp', times[there].max())))
            rows.append(-1)
            grp = out.create_group('events')
            grp.create_dataset('time', data=np.array(stamps))
            grp.create_dataset('code', data=np.array(codes))
            grp.create_dataset('test', data=np.array(rows))
            grp.attrs['event_codes'] = json.dumps(EVENTS)
            # what the playback loads to draw the stimulus
            grp = out.create_group('provenance')
            sources = [{'name': 'experiments/' + os.path.basename(script_fn), 'sha256': sha256_text(script)}]
            for key, val in (('experiment', experiment), ('run_number', 0), ('session_seed', 0),
                             ('load_seed', 0), ('run_seed', 0),
                             ('started', float(attrs.get('start_exp', times[0, 0]))),
                             ('script', os.path.basename(script_fn)), ('script_sha256', sha256_text(script)),
                             ('sources_sha256', ''), ('config_sha256', ''), ('replay_of', ''),
                             ('format', FORMAT), ('reconstructed', True),
                             ('converted', time.strftime('%Y-%m-%d %H:%M:%S')),
                             ('converted_from', os.path.basename(fn))):
                grp.attrs[key] = val
            config = {'run.freq': int(freq)}
            if viewport:
                config['run.viewport'] = os.path.basename(viewport)
            if original is not None:
                grp.create_dataset('original_script_source', data=original, dtype=text)
                grp.attrs['original_script'] = original_name
                grp.attrs['original_script_sha256'] = sha256_text(original)
                sources.append({'name': 'magnocube/' + original_name, 'sha256': sha256_text(original)})
            grp.create_dataset('script_source', data=script, dtype=text)
            grp.create_dataset('sources', data=json.dumps(sources), dtype=text)
            grp.create_dataset('config', data=json.dumps(config, sort_keys=True), dtype=text)
            grp.create_dataset('environment', data=json.dumps({}), dtype=text)
            # the order of the tests is set once the script has been loaded (see set_orders)
            grp.create_dataset('test_order', data=np.arange(len(headings), dtype=int))
            grp.attrs['test_order_known'] = False
        os.replace(partial, out_fn)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    return out_fn, info


def test_constants(test):
    """What a test stores that is fixed, like {'std': 4, 'stim':
    'edge_on'}: the values that its script gives to add_test_data."""
    found = {}
    for func, args in test.ends:
        if getattr(func, '__name__', '') != 'add_test_data':
            continue
        for arg in args:
            if isinstance(arg, dict):
                found.update({key: val for key, val in arg.items() if not callable(val)})
    return found


def same_value(stored, given):
    if isinstance(stored, bytes):
        stored = stored.decode('utf-8', 'replace')
    if isinstance(stored, str) or isinstance(given, str):
        return str(stored) == str(given)
    try:
        return bool(np.isclose(float(stored), float(given), rtol=1e-6, atol=1e-9))
    except (TypeError, ValueError):
        return False


def set_orders(fns, viewport=None, size=96):
    """Load the script of playback files in a hidden window, find
    which of its tests each row of the data is (by the parameters that
    were stored for the row) and store that order. Then draw one
    moment of the first and the last test, to see that the playback
    will work. All the files must have the same script.

    Returns a list of (file, problem or None).
    """
    import h5py
    from holocore import playback
    recordings = [playback.Recording(fn) for fn in fns]
    shas = {rec.provenance['script_sha256'] for rec in recordings}
    if len(shas) != 1:
        raise ValueError("these files do not all have the same script")
    results = []
    with tempfile.TemporaryDirectory(prefix='holocube_old_') as temp:
        hc, replayer, notes = playback.start_engine(recordings[0], viewport, None, temp)
        constants = [test_constants(test) for test in replayer.exp.tests]
        for rec in recordings:
            problem = None
            order, free = [], list(range(len(constants)))
            for row in range(rec.n_tests):
                fits = [ind for ind in free
                        if all(same_value(rec.params[key][row], val)
                               for key, val in constants[ind].items() if key in rec.params)]
                keys = [key for key in constants[0] if key in rec.params]
                if len(fits) != 1 or not keys:
                    problem = (f"row {row} fits {len(fits)} tests of the script by its "
                               f"{', '.join(keys) or 'parameters (none were stored)'}")
                    break
                order.append(fits[0])
                free.remove(fits[0])
            if problem is None:
                try:
                    rec.provenance['test_order'] = order
                    player = playback.Replayer(rec, replayer.exp, run_seed=0)
                    hc.camera.playback = player
                    means = []
                    for row in (0, rec.n_tests - 1):
                        player.goto(row, rec.n_samples // 2)
                        strip = np.asarray(hc.window.render_viewports(size))
                        means.append(float(strip[..., :3].mean()))
                    player.leave()
                    if not max(means) > 0:
                        problem = "the stimulus came out black"
                except Exception as err:
                    problem = f"the stimulus could not be drawn: {err!r}"
            if problem is None:
                with h5py.File(rec.fn, 'r+') as file:
                    grp = file['provenance']
                    del grp['test_order']
                    grp.create_dataset('test_order', data=np.array(order, dtype=int))
                    grp.attrs['test_order_known'] = True
            results.append((rec.fn, problem))
    return results


def list_recordings(paths):
    """The h5 files of the recordings in these folders (and their
    subfolders) or files, without the playback files."""
    found = []
    for path in paths:
        path = os.path.abspath(path)
        if os.path.isfile(path):
            found.append(path)
            continue
        for folder, subs, names in os.walk(path):
            subs[:] = sorted(sub for sub in subs if sub != SUBFOLDER and not sub.endswith('.zarr'))
            for name in sorted(names):
                if name.endswith('.h5') and os.path.exists(os.path.join(folder, name[:-3] + '.mp4')):
                    found.append(os.path.join(folder, name))
    return found


def main(argv=None):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(
        prog='python -m holocore.old_recordings',
        description="Make playback files for recordings of magnocube: an h5 file for each, in the folder "
                    f"{SUBFOLDER} next to it, that run_gui.py --play can show. The recordings are only read.")
    parser.add_argument('paths', nargs='+', help="h5 files of recordings, or folders that have them")
    parser.add_argument('--scripts', default=os.path.join(root, 'magno_experiments'),
                        help="where the holocore versions of the experiment scripts are: a recording in the "
                             "folder NAME uses NAME.py (default: magno_experiments)")
    parser.add_argument('--script', default=None, help="one script for all the recordings, in place of --scripts")
    parser.add_argument('--viewport', default=None,
                        help="a viewport config file to draw the stimulus with. It is copied next to the "
                             "playback files (default: the desk layout)")
    parser.add_argument('--freq', type=int, default=120,
                        help="the frames a second that the scheduler was set to (default 120)")
    parser.add_argument('--cache', default=None,
                        help="a folder to keep the measured headings of each video in, so that a second "
                             "run does not measure them again")
    parser.add_argument('--again', action='store_true',
                        help="make the playback files that this program made before again, in place of "
                             "leaving them (the recordings themselves are never changed)")
    parser.add_argument('--orders', action='store_true',
                        help="only set the order of the tests in playback files that were made (this is "
                             "run by itself after the files are made)")
    args = parser.parse_args(argv)

    if args.orders:
        failed = 0
        for fn, problem in set_orders(args.paths, args.viewport):
            print(f"{'ok      ' if problem is None else 'PROBLEM '} {os.path.basename(os.path.dirname(os.path.dirname(fn)))}/"
                  f"{os.path.basename(fn)}{'' if problem is None else ': ' + problem}", flush=True)
            failed += problem is not None
        return 1 if failed else 0

    made = {}       # the playback files, by their script
    problems = []
    for fn in list_recordings(args.paths):
        short = os.path.join(os.path.basename(os.path.dirname(fn)), os.path.basename(fn))
        out_fn = playback_name(fn)
        script_fn = args.script or find_script(os.path.dirname(fn), args.scripts)
        if script_fn is None:
            problems.append((short, f"no script {os.path.basename(os.path.dirname(fn))}.py in {args.scripts}"))
            continue
        if os.path.exists(out_fn) and not args.again:
            print(f"{short}: has a playback file already", flush=True)
            continue
        try:
            measured = None
            cache_fn = None
            if args.cache:
                cache_fn = os.path.join(args.cache, f"{os.path.basename(os.path.dirname(fn))}__"
                                                    f"{os.path.basename(fn)[:-3]}.npy")
                if os.path.exists(cache_fn):
                    measured = np.load(cache_fn)
            if measured is None:
                import h5py
                with h5py.File(fn, 'r') as file:
                    attrs = dict(file.attrs)
                print(f"{short}: measuring the heading in every frame of the video ...", flush=True)
                measured = measure_headings(os.path.splitext(fn)[0] + '.mp4', attrs['thresh'], attrs['inner_r'],
                                            attrs['outer_r'], bool(attrs.get('invert', True)))
                if cache_fn:
                    os.makedirs(args.cache, exist_ok=True)
                    np.save(cache_fn, measured)
            viewport = None
            if args.viewport:
                viewport = os.path.join(os.path.dirname(out_fn), os.path.basename(args.viewport))
                if not os.path.exists(viewport):
                    os.makedirs(os.path.dirname(out_fn), exist_ok=True)
                    with open(args.viewport, 'rb') as src, open(viewport, 'wb') as dst:
                        dst.write(src.read())
            out_fn, info = convert(fn, script_fn, measured, viewport, args.freq, again=args.again)
        except Exception as err:
            problems.append((short, str(err) or repr(err)))
            print(f"{short}: PROBLEM {err}", flush=True)
            continue
        made.setdefault((os.path.abspath(script_fn), os.path.dirname(out_fn)), []).append(out_fn)
        if info['by_record']:
            behind = (f"the headings are {info['frames_behind']} behind the newest frame" if info['frames_behind_known']
                      else f"the fly turned too little to check them against the video ({info['frames_behind']} "
                           "behind the newest frame is taken)")
            print(f"{short}: {info['video_frames']} frames at {info['frames_per_second']:.1f} a second, by the stored "
                  f"times of {info['record_frames']} frames; {behind}; stored and measured headings differ by "
                  f"{info['error_median']:.2f} deg (median), {info['error_95']:.2f} (95%)", flush=True)
            if info['doubtful']:
                print(f"{short}: CHECK the headings do not agree with the stored times of the frames"
                      + (f" in {len(info['doubtful_tests'])} of its tests" if info['doubtful_tests'] else "")
                      + ": the times of the frames are not to be trusted", flush=True)
            continue
        if 'record_not_used' in info:
            print(f"{short}: the stored times of the frames are not used ({info['record_not_used']})", flush=True)
        print(f"{short}: {info['video_frames']} frames at {info['frames_per_second']:.1f} a second; stored and "
              f"measured headings differ by {info['error_median']:.2f} deg (median), {info['error_95']:.2f} (95%); "
              f"{info['no_new_frame']} headings without a new frame", flush=True)
        if info['doubtful']:
            print(f"{short}: CHECK in {len(info['doubtful_tests'])} of its tests the headings fit the video badly: "
                  f"the frames there {'go by the clock and ' if info['doubtful_by_clock'] else ''}are less sure",
                  flush=True)
    # the order of the tests needs the stimulus window, which is opened once for each script
    failed = 0
    for (script_fn, folder), fns in made.items():
        command = [sys.executable, '-m', 'holocore.old_recordings', '--orders'] + fns
        viewport = os.path.join(folder, os.path.basename(args.viewport)) if args.viewport else None
        if viewport:
            command += ['--viewport', viewport]
        env = dict(os.environ)
        env['PYTHONPATH'] = root + os.pathsep + env.get('PYTHONPATH', '')
        done = subprocess.run(command, env=env, cwd=tempfile.gettempdir())
        failed += done.returncode != 0
    for short, problem in problems:
        print(f"not made: {short}: {problem}")
    return 1 if (problems or failed) else 0


if __name__ == '__main__':
    sys.exit(main())
