"""Tell the person who controls the robot that a command was refused."""


class Feedback:
    """kinds is a list of rumble (the gamepad), beep (the terminal bell) and print."""

    KINDS = ("rumble", "beep", "print")

    def __init__(self, kinds, joystick=None):
        unknown = set(kinds) - set(self.KINDS)
        if unknown:
            raise ValueError(f"Unknown feedback: {sorted(unknown)}")
        self.kinds = kinds
        self.joystick = joystick
        self.active = False

    def signal(self, reason):
        """Called on every tick with a refused command: rumbles on each, beeps and prints once."""
        if "rumble" in self.kinds:
            self.joystick.rumble(milliseconds=200)
        if not self.active:
            if "beep" in self.kinds:
                print("\a", end="", flush=True)
            if "print" in self.kinds:
                print(reason, flush=True)
        self.active = True

    def clear(self):
        """The commands are accepted again."""
        if self.active and "print" in self.kinds:
            print("OK", flush=True)
        self.active = False
