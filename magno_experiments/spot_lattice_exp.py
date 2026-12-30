"""A dark spot of 8 degrees that wanders at random about each node of a hexagonal lattice, one node a test, to map receptive fields. PLACEHOLDER(user): the speed, hold and power of the jitter, the ranges and margin of the lattice, and the rest are first guesses.

Made by holocore.build from a description. It can be changed by hand
like any other script: see "Writing an experiment" in the README.
"""
from holocore import build

exp = build.Experiment(name='spot lattice', duration='jitter', background=[1.0, 1.0, 1.0, 1.0])

exp.spot(name='spot', size=8, value=0)

spot_places = build.hex_lattice(spacing=16, margin=8)
# 84 places = 84 tests
for spot_azimuth, spot_elevation in spot_places:
    exp.test(spot=build.motion(gain=0, azimuth=spot_azimuth, elevation=spot_elevation, jitter=build.jitter(sets='velocity', speed=40, hold=2, power=9)))

# between the tests
exp.rest(duration=1)

exp.add()
