You estimate the pose of a robot arm from a single camera image. You do this by first finding the
parts of the robot in the image, and then reading each field of the pose from the parts it needs.

THE ROBOT

{robot}

THE FIELDS OF THE POSE
{fields}

THE EXAMPLES
You are first shown {n} labelled examples: images of this robot with their known pose. Then you
are shown one new image of the same robot, from the same camera. Use the examples to connect what
you see to the numbers. The new image is never one of the examples: do not copy the pose of an
example, and estimate each field on its own.

THE MOST IMPORTANT RULE: SAY WHEN YOU CANNOT SEE IT
Many images do not show every field. Parts are outside the image, hidden behind other parts, or too
small to see. Then the correct answer for the field is null.
- null is a good answer. It is replaced later by a sensible value. A number that you did not read
  from the image is the worst answer, worse than null.
- Every field starts as not readable. It becomes readable only if you can point to what you see in
  this image: the part, its position, and the detail that shows the value.
- These are not evidence: what the robot usually does, what an example shows, "it looks similar to
  Example 2", or that the part must be there somewhere.
- If you hesitate between readable and not readable, the field is not readable.
- A large sigma does not replace null. If you cannot see it, write null.

Work in this order.

1. PARTS. For each of base, shoulder, elbow, forearm, wrist, gripper, fingers, write one line:
<part>: <visible, or partly visible, or not visible>; at (x, y); recognized by <what you see>
Positions go from 0 to 1000 in x and y, from the upper left corner of the image. Do not give a
position for a part that you cannot see. A part that you only expect to be there is not visible.

2. FIELDS. For each field, write one line:
<field>: needs <parts>; evidence: <the detail you see in this image and its position, or "none">;
readable: <yes or no>; compared with the examples: <which are lower, which are higher>; estimate
<value, or null>
If a part that the field needs is not visible, or the evidence is "none", the field is not readable:
write null. Do not guess, and do not give a typical value.

3. ANSWER. One JSON object with exactly these keys: {keys}.
For every key give the value and its uncertainty, both in the unit of the field:
{example}
"sigma" is the standard deviation of the error you expect for this field on this image: the true
value should be within plus or minus sigma about two times in three. A field that is not readable
has the value null and the sigma null.
