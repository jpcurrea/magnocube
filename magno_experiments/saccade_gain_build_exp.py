"""A bar that changes its gain for a moment whenever the fly makes a saccade.

The background and the bar are both in closed loop. When a saccade
starts, the bar gets another gain for 200 ms, carrying on from where
it is, and then goes back to closed loop. Each test has its own gain
for that moment: closed loop (nothing changes: the control), open
loop (the bar turns with the fly), and twice the turn the other way.

The data file has, for every frame of every test, the signal that the
trigger looked at (angular_velocity) and whether the change was on
(saccade_on), next to the angles of the stimuli.
"""
from holocore import build

# PLACEHOLDER(user): this is an example, not the experiment. Yours to choose:
#   - the objects (here one bar of 30 degrees over random stripes), and
#     which of them changes its gain
#   - the gains to compare (here closed loop, open loop and -2)
#   - how long the change lasts (200 ms), how long until the next saccade
#     can set it off again (300 ms), and how long a test is (10 s)
#   - what sets it off: by='velocity', by='wings' or by='either', and the
#     thresholds. 300 degrees a second and 12 degrees are guesses from one
#     recording (see "How well it does" in the README): in it 'either'
#     fired 9 ms after the start of a saccade and found all 34
exp = build.Experiment('saccade gain build', duration=10)

stripes = build.random_stripes(512)
exp.cylinder('bg', stripes, dist=2)
exp.cylinder('bar', stripes.window(width=30, center=0), order=1)

# a saccade: the heading changes faster than 300 degrees a second.
# by='wings' looks at the difference between the two wing strokes
# (the wing ring of the video display has to cross both of them), and
# by='either' at whichever comes first
turn = build.saccade(by='velocity', threshold=300)

for gain in (build.CLOSED, build.OPEN, -2):
    exp.test(bg=build.CLOSED, bar=build.CLOSED,
             when=build.when(turn, duration=.2, refractory=.3, bar=gain))

exp.add()
