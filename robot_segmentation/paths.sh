# The paths of this machine, from its BerryPicker settings (~/.config/BerryPicker/mainsettings.yaml).
# Sourced by the scripts of robot_segmentation/; FLOWS, DEMOPACKS and MODELS may be overridden.
_setting() {
  python -c "import pathlib, sys, yaml
main = yaml.safe_load(open(pathlib.Path.home() / '.config/BerryPicker/mainsettings.yaml'))
print(pathlib.Path(yaml.safe_load(open(pathlib.Path(main['configpath']).expanduser()))[sys.argv[1]]).expanduser())" "$1"
}
FLOWS=${FLOWS:-$(_setting flows_path)}
DEMOPACKS=${DEMOPACKS:-$(_setting demopacks_path)/ProprioTransfer}
MODELS=${MODELS:-$(_setting segmentation_models_path)}
