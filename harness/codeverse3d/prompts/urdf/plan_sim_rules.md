SIMULATION READINESS (this asset ships to a robot simulator and is opened by a robot gripper):
- every link a user operates (door, drawer, lid, flap, hatch) carries a GRASPABLE sub-part in its
  `children` — a handle, knob, pull or lip standing at least 25 mm proud with 25 mm of finger
  clearance — far from the hinge on a door or lid, centred on a drawer front;
- every part names a real `material` (it sets the simulated mass);
- leave 3 mm of clearance along every motion path (a physics engine has no overlap tolerance).
