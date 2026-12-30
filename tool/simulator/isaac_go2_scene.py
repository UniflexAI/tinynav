"""Small OpenUSD test aisle and rigid stereo mount. No downloads or ROS drivers."""

import random

from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

from tool.simulator.isaac_go2_bridge import (
    BODY_FROM_OPTICAL, CAMERAS, FOCAL_PX, HEIGHT, LEFT, RIGHT, WIDTH,
)


def aisle(stage):
    """Unobstructed start, staggered obstacles and nonrepeating visual features."""
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, '/World/Aisle')
    UsdLux.DomeLight.Define(stage, '/World/Sky').CreateIntensityAttr(600.)

    def box(name, at, size, color):
        cube = UsdGeom.Cube.Define(stage, '/World/Aisle/' + name)
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(*at))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        cube.CreateDisplayColorAttr([color])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    gray = (.33, .38, .47)
    box('Floor', (3, 0, -.05), (12, 8, .1), gray)
    for i, x in enumerate((-3., 9.)):
        box(f'End{i}', (x, 0, 1.), (.1, 8, 2), gray)
    for i, y in enumerate((-4., 4.)):
        box(f'Side{i}', (3, y, 1.), (12, .1, 2), gray)
    for i, (x, y, h) in enumerate(((2.7, .65, .8), (3.6, -1.6, 1.4), (5., -.2, .7),
                                  (6.4, 1., 1.2), (1.7, -2.2, .9), (6.9, -2.7, .55))):
        box(f'Crate{i}', (x, y, h/2), (.8, 1., h), (.85, .27 + .1 * i, .05))

    # One non-colliding mesh. Sharp corners give stereo/VIO features on a flat floor.
    rng = random.Random(417)
    markings = UsdGeom.Mesh.Define(stage, '/World/Aisle/Markings')
    points, colors = [], []
    for i in range(48):
        for j in range(32):
            x, y = i * .25 - 3 + .02, j * .25 - 4 + .02
            a, b = rng.uniform(.045, .21), rng.uniform(.045, .21)
            points.extend([(x, y, .001), (x+a, y, .001), (x+a, y+b, .001), (x, y+b, .001)])
            value = rng.choice([.04, .12, .65, .87])
            colors.append((value, value, value))
    markings.CreatePointsAttr(points)
    markings.CreateFaceVertexCountsAttr([4] * len(colors))
    markings.CreateFaceVertexIndicesAttr(range(len(points)))
    markings.CreateSubdivisionSchemeAttr('none')
    markings.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set(colors)


class Rig:
    """World pose is driven by the articulation, independent of the USD link hierarchy."""

    def __init__(self, stage):
        base = UsdGeom.Xform.Define(stage, '/World/TinyNavRig')
        self.pose = base.AddTransformOp()
        self.paths = []
        for name, offset in zip(CAMERAS, (LEFT, RIGHT)):
            path = '/World/TinyNavRig/' + name
            camera = UsdGeom.Camera.Define(stage, path)
            # USD camera is +X right, +Y up, -Z forward. Gf acts on row vectors.
            axes = BODY_FROM_OPTICAL * [1., -1., -1.]
            local = Gf.Matrix4d(1.).SetRotate(Gf.Matrix3d(*axes.T.ravel().tolist()))
            local.SetTranslateOnly(Gf.Vec3d(*offset.tolist()))
            camera.AddTransformOp().Set(local)
            camera.CreateProjectionAttr('perspective')
            camera.CreateFocalLengthAttr(12.)
            camera.CreateHorizontalApertureAttr(12. * WIDTH / FOCAL_PX)
            camera.CreateVerticalApertureAttr(12. * HEIGHT / FOCAL_PX)
            camera.CreateClippingRangeAttr(Gf.Vec2f(.04, 40.))
            self.paths.append(path)

    def move(self, position, rotation):
        pose = Gf.Matrix4d(1.).SetRotate(Gf.Matrix3d(*rotation.T.ravel().tolist()))
        self.pose.Set(pose.SetTranslateOnly(Gf.Vec3d(*position.tolist())))
