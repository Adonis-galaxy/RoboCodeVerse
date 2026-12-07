## Physics: this asset ships to a robot simulator
Every round the harness exports your build to MuJoCo (gate `sim_check`): each link collides as
the convex hulls of the primitives `model.py` builds, every joint is driven to both of its limits,
and a parallel-jaw gripper (80 mm max opening, 18 mm-thick fingers) must OPEN each joint by
grasping something on the moving part and CLOSE it by pushing.
- **No overlap anywhere along a joint's path.** The visual sweep tolerates a little; a physics
  engine stops dead at the first contact.  Give a moving part 2-3 mm of clearance from everything
  it passes, through its WHOLE range — not only at rest.
- **Build links from closed primitives** (cubes, cylinders, cones, bevelled boxes).  A curved or
  hollow part — a bail, a U-handle, a tube — is several straight closed pieces, not one bent sheet:
  each piece becomes one convex collision body, and a single bent piece fills its own concavity.
- **Every part a person opens needs something to hold**: a handle, knob, pull or lip standing at
  least 25 mm proud of its face, with 25 mm of free space behind and around it for the fingers —
  far from the hinge on a door or lid, centred on a drawer front.  A flush door is not openable.
- **Name each part's material** (oak, steel, brass, glass, plastic …): the simulated mass comes from it.
