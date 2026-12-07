## Tools

You have a budget of {tool_budget} calls of `encode`, `predict` and `compute` together. `estimate_pose`, `label_edits` and `submit` are free.

- `encode(edits)`: edits the single image and returns the latent of each edited image, its id (`e1`, `e2`, …) and the edited image itself. This is the only way to learn how the encoder responds to images of the AL5D. An edit is an object with `op` and its parameters, in pixels of the {latent_size}-latent encoder's input image (the image you see) and degrees. Available operations here: {edit_ops}.
    - `shift`, `rotate`, `scale`: move the whole image (`dx`, `dy`; `deg` counter-clockwise around `cx`, `cy`; `s` around `cx`, `cy`; the center defaults to the image center);
    - `shift_robot`, `rotate_robot`, `scale_robot`: the same, applied to the robot region only, over the background with the robot removed;
    - `crop_above`: replace everything above pixel row `row` with background;
    - `darken_background`: darken everything but the robot by the factor `f` (0 to 1);
    - `mirror`: mirror the image left to right;
    - `none`: the unedited image.
- `label_edits(labels)`: declare the pose (physical units, all {k} fields) that you assign to edited images, keyed by edit id. Declare the labels you rely on before fitting.
- `predict(edit_ids, W or W_ref)`: the prediction of a candidate W, in physical units, for z0 and the given edits.
- `compute(code)`: runs Python with numpy. Defined arrays: `z0`, `W_F` (the source regressor), `pose` (your normalized estimate for z0), `edit_ids`, `Z` (the latents of all edits, in the order of `edit_ids`), `labeled_ids`, `Z_labeled`, `Y_labeled` (your declared labels, normalized), `y0` (track B only), and `saved_<name>` for arrays saved earlier. Call `save(name, array)` to keep an array; pass its name as `W_ref` to `predict` or `submit` instead of writing the numbers out. Each call starts a fresh Python process.
