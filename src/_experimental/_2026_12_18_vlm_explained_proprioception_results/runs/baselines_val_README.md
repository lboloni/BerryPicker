# The trained baselines on the validation frames (2026-12-18)

The regressor stages of VLM_norris_02 (own VGG-19 and ViT encoders, R1-VGG-19 and R1-ViT; seeds 0-2;
the same training data, settings and encoders, linked read-only from VLM_norris_02/results), with
testing_data set to the vp_validation demonstrations of VLM_explained_step2, so that they can be
compared with the VLMs of step 2 on the same frames (DESIGN-ExplainedProprioception.md). Only the
regressors are fitted again; the encoders are not trained again.
