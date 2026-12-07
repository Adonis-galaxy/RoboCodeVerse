"""Simulation-ready export and physics checks for the articulated track.

A build of the ``urdf_blender`` language is a URDF whose links reference GLB meshes holding
world coordinates at rest.  That is enough for the harness's own geometry gates, and not
enough for a physics engine: MuJoCo has no GLB decoder, collides a mesh as ONE convex hull
(a cabinet's hull fills its drawer bays), and needs mass, inertia and joint dynamics the
URDF never states.  This package closes that gap and then exercises the result:

* :mod:`.params`     — material densities and joint dynamics defaults (stated once here)
* :mod:`.collision`  — collision geometry from the program's own structure: one convex hull
                       per watertight primitive the script built, decomposition only where a
                       piece is itself non-convex
* :mod:`.inertia`    — mass properties per link from the same pieces
* :mod:`.mjcf`       — the MJCF writer (bodies = URDF link frames, mimic = joint equality)
* :mod:`.package`    — :func:`export_sim_package`: URDF build → ``sim/`` directory
* :mod:`.checks`     — MuJoCo tests: compile, export consistency, rest contacts, joint
                       traversal under a servo, gravity hold

``mujoco`` (and optionally ``coacd``) are the ``sim`` extra; every import of them is lazy so
the harness installs and runs without it.
"""
