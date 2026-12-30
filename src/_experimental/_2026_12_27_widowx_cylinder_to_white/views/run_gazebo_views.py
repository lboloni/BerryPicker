"""run_gazebo.py with the cameras of the image sets A to F, see README.md: a camera of high
resolution at the place of gazebo_camera_0, and a camera on the wrist. Also publishes the true
pose of the gripper. In the humble container:

    python run_gazebo_views.py [the options of run_gazebo.py]
"""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[2]))

from robot.widowx.simulation import run_gazebo

# In the frame of the gripper link: x to the fingertips, z up when the gripper is horizontal.
WRIST_CAMERA = """
<gazebo reference="{robot}/gripper_link">
  <sensor name="wrist_camera" type="camera">
    <pose>0.0 0 0.075 0 0.65 0</pose>
    <always_on>true</always_on>
    <update_rate>10</update_rate>
    <camera name="wrist_camera">
      <horizontal_fov>1.4</horizontal_fov>
      <image><width>512</width><height>512</height><format>R8G8B8</format></image>
      <clip><near>0.01</near><far>20</far></clip>
    </camera>
    <plugin name="wrist_camera_controller" filename="libgazebo_ros_camera.so">
      <ros>
        <namespace>/berrypicker/gazebo</namespace>
        <remapping>wrist_camera/image_raw:=/berrypicker/gazebo/wrist_camera/image_raw</remapping>
        <remapping>wrist_camera/camera_info:=/berrypicker/gazebo/wrist_camera/camera_info</remapping>
      </ros>
      <camera_name>wrist_camera</camera_name>
      <frame_name>wrist_camera_link</frame_name>
    </plugin>
  </sensor>
</gazebo>
<gazebo>
  <plugin name="gripper_pose" filename="libgazebo_ros_p3d.so">
    <ros><remapping>odom:=/berrypicker/gazebo/gripper/pose</remapping></ros>
    <body_name>{robot}/gripper_link</body_name>
    <frame_name>world</frame_name>
    <update_rate>50</update_rate>
  </plugin>
</gazebo>
"""

robot_description = run_gazebo._robot_description


def with_wrist_camera(args, directory):
    description = robot_description(args, directory)
    return description.replace("</robot>", WRIST_CAMERA.format(robot=args.robot_name) + "</robot>")


if __name__ == "__main__":
    run_gazebo._robot_description = with_wrist_camera
    args = run_gazebo._arguments()
    args.camera_model = HERE / "cameras_views.sdf"
    args.world = HERE.parent / "cylinder_on_white_area.world"
    run_gazebo.run(args)
