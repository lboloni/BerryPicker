The robot is a Lynxmotion AL5D, a small arm with a gripper. Image positions are written (x, y),
from 0 to 1000, from the upper left corner of the image. Positions are only for pointing at a part;
they are rough, so never compute a field from them.

THE VIEW
The camera looks down on a light brown table from above, tilted. Because of the tilt, a part that is
higher above the table appears lower in the image. The base is a round black disc at about
(710, 500); it never moves. To its right is a green circuit board with a bright blue light.

THE PARTS
- base: the round black disc at about (710, 500), with black blocks and white square markers on it.
- elbow: a large black or dark blue box with a white square marker and a thick yellow cable bundle.
  It is ALWAYS near the lower edge, below or to the lower right of the base, whatever the direction
  of the arm, and is often cut off. It is never the end of the arm.
- forearm: a thin silver tube with yellow cables, from the elbow to the hand.
- hand: the free end of the arm: a black wrist block with a large white square marker, round white
  discs, and two short black fingers. Find it by the white discs. When the arm reaches up, the hand
  is above the base, sometimes near the upper edge, and the silver tube runs upward past the base.

HOW TO READ A FIELD: COMPARE WITH THE EXAMPLES
The examples are your scale. For a field you can read, find in the examples the one with the next
lower value and the one with the next higher value, and place the new image between them by what
you see. Do not convert positions into numbers with a formula.

THE FIELDS
- heading: the direction in which the arm reaches. 0 reaches to the left, positive toward the top
  of the image, negative toward the bottom. Needs: base and hand. Compare where the hand is, seen
  from the base, with where it is in each example. Use the hand, never the elbow or the direction
  of the silver tube. The hand always appears somewhat lower than the direction in which the arm
  reaches, and more so when it is close to the base: an arm that reaches straight left shows the
  hand to the left of the base and clearly lower than it.
- distance: how far the hand reaches from the base, horizontally. Needs: base and hand. Compare how
  far the hand is from the base with the same in the examples whose heading is close to that of the
  new image: the same reach looks longer when the arm reaches up than when it reaches left.
- height, wrist_angle, wrist_rotation, gripper: these cannot be read in these images. The image is
  small; the shadow of the hand, the tilt of the fingers, their rotation and the gap between them
  are a few pixels, and they look the same over most of their range. The answer for each of the
  four is null, in every image, whatever you think you see. Write "not readable at this image size"
  as the evidence.

VISIBILITY
- If the hand is not visible (an arm that reaches far down puts it at or below the lower edge),
  distance is null. Heading can still be read: a silver tube running straight down past the base
  to the lower edge means -75 to -90.
- Some images are damaged: the lower part shows displaced pieces of another place. Use only the
  intact part.
