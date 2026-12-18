#!/bin/bash
# The 12 regressor stages on the validation frames, after the reproduction check on the test frames.
W=/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows/VLM_explained_baselines_val
PY=/home/robert/WORK/BerryPicker/vm/berrypickervenv/bin
cd /home/robert/WORK/GitHub/BerryPicker/src/visual_proprioception/transfer
mkdir -p $W/executed-notebooks
export CUDA_VISIBLE_DEVICES=3
for run in check_vgg19_s0_on_testing $(cd $W/expruns/visual_proprioception_transfer && ls selfvp_*.yaml | sed 's/.yaml//'); do
  echo "START $run $(date '+%T')"
  $PY/papermill Train_TransferRegressor.ipynb $W/executed-notebooks/$run.ipynb -k berrypicker --cwd . \
    -p run $run -p expruns_path $W/expruns -p results_path $W/results > $W/executed-notebooks/$run.log 2>&1
  echo "END $run $(date '+%T') exit $?"
done
echo ALL_DONE
