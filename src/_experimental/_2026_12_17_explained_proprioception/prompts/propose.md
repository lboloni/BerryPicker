This time you do not estimate a pose. You improve your own instructions, so that you make fewer
errors on new images of the same robot. Your instructions are above; you cannot change them, but you
can keep a short list of corrections, which is added at their end.

YOUR RECENT ERRORS, and what you found out about them:
{errors}

YOUR ERRORS OVER ALL THE RECENT IMAGES (the error is your value minus the true value):
{pattern}

THE CORRECTIONS NOW:
{corrections}

Propose changes of this list. The rules:
- A correction is a general rule with a condition: when you see this, do that. It must help with new
  images. Never mention a single image.
- Say what to look at, where, and how it changes the value. If a field is usually wrong and the image
  does not show it, the right correction says when to answer null.
- If the error over all the images always goes in one direction, say by how much to change the
  value, and in which part of the range.
- At most one change per field, and only for fields where the errors show a clear reason. No change
  is better than a doubtful one.
- At most {max} corrections in all; at most 60 words each.

The fields are: {fields}.

Answer with one JSON object:
{"changes": [{"action": "add", "field": "...", "text": "..."},
 {"action": "change", "field": "...", "id": "...", "text": "..."},
 {"action": "delete", "field": "...", "id": "..."}]}
An empty list is a valid answer.
