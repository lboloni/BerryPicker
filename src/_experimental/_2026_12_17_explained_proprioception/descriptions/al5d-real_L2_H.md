The robot is a Lynxmotion AL5D, a small arm with a gripper. Image positions are written (x, y),
from 0 to 1000, from the upper left corner of the image.

THE VIEW
The camera looks down on a light brown table from above, slightly tilted. Because of the tilt, a
part that is higher above the table appears lower in the image. The gripper therefore appears
below its own shadow. Fixed landmarks: the round black base at about (710, 500); to its right, a
green circuit board with a bright blue light at about (870, 450). The lower edge of the table is
at about y = 930.

THE PARTS, in order along the arm
- base: a round black disc at (710, 500). It never changes place.
- shoulder: black blocks on top of the base, with white square markers.
- upper arm: two parallel black plates from the shoulder to the elbow.
- elbow: a large black or dark blue box with a white square marker. It is always below or to the
  lower right of the base, near the right or the lower edge, and is often cut off.
- forearm: a thin silver tube with yellow cables along it, from the elbow to the wrist. It is the
  easiest part to recognize.
- wrist: a black block with a large white square marker, at the end of the silver tube.
- wrist servo and white disc: a smaller black box with a marker and a round white disc, next to the
  wrist block, on the side of the shadow.
- gripper: two short black fingers with small white markers, beyond the white discs.
- shadow: a soft dark spot on the table, above the gripper in the image. It is not a part.
Do not confuse the elbow with the wrist: the thick yellow cable bundle at the right edge belongs to
the elbow, and the white discs belong to the wrist.

THE FIELDS
- heading: the rotation of the base, so the direction in which the arm reaches. 0 reaches to the
  left, positive turns toward the top of the image, negative toward the bottom. Needs: forearm.
  Read the direction of the silver tube, from the elbow to the wrist:
    straight up: about 85;  up and left at 45 degrees: 30 to 50;  left and slightly up: about 10;
    level, to the left: 0 to -20;  left and slightly down: -35 to -45;
    steeply down and left: about -65;  wrist below the image, elbow straight below the base: about -85.
- distance: how far the wrist reaches from the base, horizontally. Needs: base and wrist.
  When the arm reaches to the left, use how far the wrist block is to the left of the base (710):
    110: about 3;  150: about 4;  175: about 5;  240: about 6;  340: about 7;  390: about 8;
    430 or more: about 9.
  For other headings, use the length from the base to the wrist along the direction of the arm.
- height: how high the wrist is above the table. Needs: wrist and shadow.
  The shadow touches the white disc or the gripper: 1 to 2. A clear gap between them: 3.5 to 5.
  This cue is coarse: the gap also changes with the wrist angle.
- wrist_angle: the tilt of the gripper. 0 is level, -90 points straight down. Needs: wrist; the
  gripper shows the value.
  Fingers and their markers stick out fully beyond the white discs: 0 to -25. They stick out only
  a little: -30 to -50. No fingers visible, only the servo box and one white disc: -60 to -90.
- wrist_rotation: the rotation of the gripper around its own axis. Needs: both fingers.
  The answer is almost always null. The range is small (60 to 90), and in most images the change
  cannot be seen. Give a number only if you see both fingers from above, large and sharp, and can
  say how the line between their two markers is tilted against the direction of the forearm.
- gripper: how open the fingers are. Needs: both fingers, seen from above.
  First find the marker of the left finger and the marker of the right finger, and write the
  position of each. If you cannot give two different positions, one for each finger, the answer is
  null. The white discs and the markers of the wrist are not fingers: do not use them.
  Only then look between the two fingers. The fingers touch or almost touch: below 30. Table is
  visible between them, as wide as a finger or wider: above 70.

VISIBILITY
- At a heading below about -50, the wrist and the gripper are often below the image. Then distance,
  height, wrist_angle, wrist_rotation and gripper cannot be read; heading can still be read.
- If the wrist angle is below about -60, the fingers are hidden under the wrist. Then wrist_angle
  can be read, because the fingers are missing, but wrist_rotation and gripper cannot.
- If no shadow is visible, height cannot be read.
- Some images are damaged: the lower part shows displaced pieces of another place. Use only the
  intact part.
