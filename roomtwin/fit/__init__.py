"""From points read off the photos to placed, sized objects in room.json. How to use it: roomtwin/fit/README.md."""


def fit(J, answers, views, **kw):
    from .assemble import fit as run          # late: Blender and the tests of other parts import the package without scipy
    return run(J, answers, views, **kw)
