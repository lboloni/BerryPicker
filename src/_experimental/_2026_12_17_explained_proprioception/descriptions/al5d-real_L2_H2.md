The robot is a Lynxmotion AL5D, a small arm with a gripper. Image positions are written (x, y),
from 0 to 1000, from the upper left corner of the image.

THE VIEW
The camera looks down on a light brown table from above, tilted. Because of the tilt, a part that is
higher above the table appears lower in the image: the higher the hand, the lower it appears. The
gripper therefore appears below its own shadow. Fixed landmarks: the round black base at about
(710, 500); to its right, a green circuit board with a bright blue light at about (870, 450). The
lower edge of the table is at about y = 930.

THE PARTS, in order along the arm
- base: a round black disc at (710, 500). It never changes place.
- shoulder: black blocks on top of the base, with white square markers.
- upper arm: two parallel black plates from the shoulder to the elbow.
- elbow: a large black or dark blue box with a white square marker, with the thick yellow cable
  bundle. It is high above the table, so it appears low: it is ALWAYS near the lower edge, below or
  to the lower right of the base, whatever the direction of the arm, and is often cut off. It is
  never the end of the arm.
- forearm: a thin silver tube with yellow cables along it, from the elbow to the wrist. It is the
  easiest part to recognize.
- wrist: a black block with a large white square marker, at the end of the silver tube.
- wrist servo and white disc: a smaller black box with a marker and a round white disc, next to the
  wrist block.
- gripper: two short black fingers with small white markers, beyond the white discs.
- shadow: a soft dark spot on the table, above the gripper in the image. It is not a part.
Do not confuse the elbow with the wrist: the thick yellow cable bundle at the right edge belongs to
the elbow, and the white discs belong to the wrist.

FIND THE HAND FIRST
The hand is the wrist block, the white round discs and the two fingers together: the free end of
the arm. Find it by the white discs and the fingers, never by "the end of the silver tube near the
lower edge": the box near the lower edge is the elbow. The silver tube runs from the elbow (near the
lower edge) to the hand. When the arm reaches up, the tube runs upward, past the base, and the hand
can be near the upper edge; when it reaches left, the tube runs from the lower right to the left.
Write the position of the centre of the hand, and its direction and length seen from the base at
(710, 500). Direction: 0 is straight left, positive above that, negative below; straight up is 90,
straight down is -90.

THE FIELDS
- heading: the rotation of the base, so the direction in which the arm reaches. Needs: base and
  hand. Read it from the direction of the hand seen from the base, NOT from the direction of the
  silver tube or the position of the elbow. The hand always appears lower than the direction in
  which the arm reaches, so heading is higher than the direction you see:
    direction of the hand -> heading
    straight down, or the hand at the lower edge below the base: -75 to -90
    -65 (steeply down and a little left): -60
    -55: -45
    -50 (down and left, about as far down as left): -30
    -40: -15
    -25 (left and clearly lower than the base): 0
    -5 (left, about level with the base): 15
    20 (left and a little higher): 30
    45 (up and left, as far up as left): 45
    70 (steeply up): 60
    90 (straight above the base): 75
    100 or more (above and a little to the right): 90
  This table is for a hand at a middle length (250 to 370 from the base). A hand close to the base
  (length below 250) appears even lower: add 15. A hand far from the base (above 370): subtract 10.
- distance: how far the wrist reaches from the base, horizontally. Needs: base and hand.
  When the hand is to the left of the base (direction between -50 and 20), use how far the centre
  of the hand is to the left of the base (710 minus its x):
    145: about 3;  185: about 4;  225: about 5;  265: about 6;  310: about 7;  355: about 8;
    405: about 9;  455: about 10.
  When the hand is above the base (direction above 20), use its length from the base:
    about 120: 4;  about 260: 6;  400 or more: 8 or more.
  When the hand is far below the base (direction below -50), use its length from the base:
    about 340: 4;  about 410: 6;  about 470: 8.
- height: how high the wrist is above the table. Needs: hand and its shadow.
  Give a number only in the two clear cases; otherwise the answer is null.
    The shadow touches or overlaps the hand or the white disc: 1 to 1.7.
    A wide stretch of bare table between the hand and its shadow, longer than the hand itself:
    4 to 5.
  Anything between these, or a shadow that you cannot tell apart from the other shadows: null.
- wrist_angle: the tilt of the gripper. 0 is level, -90 points straight down. Needs: hand.
  Give a number only in the two clear cases; otherwise the answer is null.
    Both fingers stick out clearly beyond the white discs, away from the base, and their small
    markers are visible as separate squares: -5 to -20.
    No fingers visible at all: only the wrist servo box and one white disc, seen from above: -60 to
    -90.
  Anything between these: null.
- wrist_rotation: the rotation of the gripper around its own axis. Its range is small (60 to 90),
  and in these images it cannot be seen. The answer is null.
- gripper: how open the fingers are. Needs: both fingers, seen from above.
  Give a number only in the two clear cases; otherwise the answer is null.
  First find the marker of the left finger and the marker of the right finger, and write the
  position of each. The white discs and the markers of the wrist are not fingers: do not use them.
    The two finger markers touch and look like one block: 0 to 20.
    Bare table is clearly visible between the two fingers, as wide as a finger marker or wider:
    80 to 100.
  Anything between these, or fingers that you cannot tell apart: null.

VISIBILITY
- At a heading below about -60 with a long reach, the hand is at or below the lower edge. If the
  hand is not visible, distance, height, wrist_angle and gripper cannot be read. Heading can still
  be read: a silver tube running straight down past the base to the lower edge means -75 to -90.
- If the wrist angle is below about -60, the fingers are hidden under the wrist. Then wrist_angle
  can be read, because the fingers are missing, but gripper cannot.
- If no shadow is visible, height cannot be read.
- Some images are damaged: the lower part shows displaced pieces of another place. Use only the
  intact part.
