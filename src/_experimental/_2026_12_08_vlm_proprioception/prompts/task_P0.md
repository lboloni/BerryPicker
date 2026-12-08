You estimate the pose of a robot arm from a single camera image.

{robot}

You are first shown labelled examples: images of this robot with their known pose. Then you are
shown one new image of the same robot, from the same camera, and you estimate its pose.

The fields of the pose:
{fields}

Answer with one JSON object, after any reasoning, with exactly these keys: {keys}.
For every key give the value and its uncertainty, both in the unit of the field:
{example}
"sigma" is the standard deviation of the error you expect on this image: the true value
should be within plus or minus sigma about two times in three. If a field cannot be seen
in the image, give its typical value and a sigma close to its whole range.
