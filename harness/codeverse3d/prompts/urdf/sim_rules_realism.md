## Physics: this asset ships to a robot simulator
Every round the harness exports your build to MuJoCo (gate `sim_check`): each link collides as
the convex hulls of the primitives `model.py` builds, every joint is driven to both of its limits,
and a robot tries to operate each moving part the way the real product is operated (grasping a
handle, pushing a panel, lifting an edge, opening the door in front of it first), with several tools.
- **No overlap anywhere along a joint's path.** The visual sweep tolerates a little; a physics
  engine stops dead at the first contact.  Give a moving part 2-3 mm of clearance from everything
  it passes, through its WHOLE range — not only at rest.
- **Build links from closed primitives** (cubes, cylinders, cones, bevelled boxes).  A curved or
  hollow part — a bail, a U-handle, a tube — is several straight closed pieces, not one bent sheet:
  each piece becomes one convex collision body, and a single bent piece fills its own concavity.
- **Model the real product, not the test.**  Give each moving part the grip features the REAL
  product has, where it has them and at their real size (a bar handle along an oven door's top edge,
  a recessed pull on a printer's paper cassette, the front lip of a toilet seat).  Never add a
  handle, block or tab the real product does not have, and never remove or hollow out a real
  feature (glass, gaskets, panels, the thickness of a door) to make a test pass.  The harness
  compares every round's geometry with the plan and with your first build, and rejects such edits.
- **Name each part's material** (oak, steel, brass, glass, plastic …).
