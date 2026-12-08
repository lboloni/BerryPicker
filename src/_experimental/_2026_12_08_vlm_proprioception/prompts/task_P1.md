You estimate the pose of a robot arm from a single camera image.

{robot}

The fields of the pose:
{fields}

You are first shown {n} labelled examples: images of this robot with their known pose. Then you
are shown one new image of the same robot, from the same camera.

The new image is never one of the examples. Its pose differs from the pose of every example: some
fields may be close to an example, but the pose as a whole is new. Do not copy the pose of an
example. Estimate each field on its own; different fields can be closest to different examples.

First, for each field, write one line in this form:
<field>: below: Example a (value), above: Example b (value); the new image is <closer to a |
halfway | closer to b | beyond a | beyond b>, because <what you see in the image>; estimate <value>.
If every example is above (or below) the new image in a field, name the nearest example and write
"beyond".

Then answer with one JSON object with exactly these keys: {keys}.
For every key give the value and its uncertainty, both in the unit of the field:
{example}
"sigma" is the standard deviation of the error you expect for this field on this image: the true
value should be within plus or minus sigma about two times in three. It reflects how hard this
field is in this image, so it is not the same for every image. If a field cannot be seen in the
image, give its typical value and a sigma close to its whole range.
