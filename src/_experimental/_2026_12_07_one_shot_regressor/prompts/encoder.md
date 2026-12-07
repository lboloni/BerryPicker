## The encoder E and the source regressor R_F

{encoder}

The source regressor R_F is a linear map from the latent to the seven normalized joint positions of a Franka Panda arm ({source_fields}), fitted on images of the Franka from its own camera. Its root mean square error on its training images is {source_rmse} (normalized). Rows: the latent dimensions and the bias; columns: the Franka joints.

{r_f_table}

The mean and standard deviation of each latent dimension over the Franka training images:

{stats_table}
