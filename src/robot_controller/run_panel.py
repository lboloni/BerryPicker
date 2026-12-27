"""The buttons, the image and the table of Run_RCCO.ipynb; the driving is in rcco_runner.py."""

import threading

import cv2
import ipywidgets as widgets
import numpy as np
from IPython.display import display


class RunPanel:
    """A pressed button works in a background thread, so that STOP is seen while the arm moves."""

    def __init__(self, runner):
        self.runner = runner
        exp, limits = runner.exp, runner.limits
        self.title = widgets.HTML()
        self.image = widgets.Image(format="jpeg", width=360, height=360)
        self.table = widgets.HTML()
        self.message = widgets.HTML()
        self.distance = widgets.IntSlider(
            value=round(1000 * exp["first_move"]), min=5, max=round(1000 * limits["move"]), step=5,
            description="How far, mm", style={"description_width": "initial"})
        self.move = self._button("Move some more", "primary", lambda: runner.move(self.distance.value / 1000))
        self.gripper = self._button("Gripper", "warning", lambda: runner.gripper(self.request))
        self.again = self._button("Look again", "", lambda: None)
        self.run = self._button("Run", "", runner.run)
        self.park = self._button("Park and finish", "", runner.stop)
        self.stop = widgets.Button(description="STOP: hold still", button_style="danger")
        self.stop.on_click(lambda _: runner.stop_event.set())
        if not runner.simulated:
            self.run.layout.display = "none"
        self.buttons = [self.move, self.gripper, self.again, self.run, self.park]
        self.request = None
        self.thread = None
        self._refresh("Ready")

    def _button(self, text, style, action):
        button = widgets.Button(description=text, button_style=style)
        button.on_click(lambda _: self._press(action))
        return button

    def show(self):
        display(widgets.VBox([
            self.title,
            widgets.HBox([self.image, widgets.VBox([self.table, self.message])]),
            widgets.HBox([self.move, self.distance, self.run]),
            widgets.HBox([self.gripper, self.again]),
            widgets.HBox([self.stop, self.park])]))

    def _press(self, action):
        if self.thread is not None and self.thread.is_alive():
            return  # a second press, before the buttons were disabled
        for button in self.buttons:
            button.disabled = True
        self.message.value = "Working..."
        self.thread = threading.Thread(target=self._work, args=(action,))
        self.thread.start()

    def _work(self, action):
        try:
            result = action() or "Done"
        except Exception as error:
            self._refresh(f"{type(error).__name__}: {error}")
            raise
        self._refresh(result)

    def _refresh(self, result):
        """Show the result of the last button, and what the controller wants now."""
        runner = self.runner
        kind = "Simulator" if runner.simulated else "<span style='color:red'>REAL ROBOT</span>"
        self.title.value = (f"<b>{kind}: {runner.robot.exp['robot_name']}</b>, steps {runner.steps} "
                            f"of {runner.exp['max_steps']}")
        if runner.finished:
            self.message.value = f"<b>Finished, the robot was stopped.</b> {result}"
            return
        try:
            look = runner.look()
        except Exception as error:
            # no image: the arm holds its position, and may still be parked
            self.message.value = f"<b>{result}</b><br>{type(error).__name__}: {error}"
            self.again.disabled = self.park.disabled = False
            raise
        self.request = look.gripper
        self.image.value = cv2.imencode(".jpg", cv2.cvtColor(look.image, cv2.COLOR_RGB2BGR))[1].tobytes()
        self.table.value = self._table(look)
        self.message.value = f"<b>{result}</b><br>Checks: {look.problem or 'OK'}"
        self.move.disabled = self.run.disabled = look.problem is not None
        self.gripper.disabled = look.gripper is None
        self.gripper.description = {None: "Gripper", "grasp": "Close the gripper",
                                    "release": "Open the gripper"}[look.gripper]
        self.again.disabled = self.park.disabled = False

    def _table(self, look):
        if look.pose is None:
            return ""
        adapter = self.runner.adapter
        now, wanted = adapter.pose(look.measured[:-1]), adapter.pose(look.wanted[:-1])
        change = adapter.matrix(look.joints)[:3, 3] - adapter.matrix(adapter.commanded())[:3, 3]
        rows = [(field, f"{now[field]:.3f}", f"{wanted[field]:.3f}", f"{1000 * step:+.0f} mm")
                for field, step in zip("xyz", change)]
        rows += [(field, f"{np.degrees(now[field]):.0f}&deg;", f"{np.degrees(wanted[field]):.0f}&deg;", "")
                 for field in ("roll", "pitch", "yaw")]
        rows += [("turn", "", "", f"{np.degrees(look.angle):.0f}&deg;"),
                 ("gripper", f"{1000 * look.measured[-1]:.0f} mm", f"{1000 * look.wanted[-1]:.0f} mm",
                  look.gripper or "")]
        return "<table><tr><th></th><th>now</th><th>wanted</th><th>next step</th></tr>" + "".join(
            "<tr>" + "".join(f"<td style='padding:0 10px'>{cell}</td>" for cell in row) + "</tr>"
            for row in rows) + "</table>"
