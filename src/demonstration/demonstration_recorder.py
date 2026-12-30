"""Collect synchronized demonstrations from configured participants."""

from __future__ import annotations

import logging
import pathlib
import time

import cv2

from demonstration_participant import DemonstrationContext, create_participants


logger = logging.getLogger(__name__)


class DemonstrationRecorder:
    """Coordinate participant lifecycle and write one synchronized tick at a time."""

    def __init__(self, demonstration, participants, save_dir, tick_interval, tick_on=None):
        if not participants:
            raise ValueError("A demonstration collection requires at least one participant")
        self.demonstration = demonstration
        self.participants = participants
        self.save_dir = pathlib.Path(save_dir)
        self.tick_interval = tick_interval
        # the name of a camera participant: a tick for each of its frames, not by the clock
        self.tick_camera = None
        if tick_on is not None:
            self.tick_camera, = [p for p in participants if p.name == tick_on]
            self.tick_camera.every_frame = True
        self.counter = 0

    @classmethod
    def create(cls, collection_exp, machine_exp, demonstration, save_dir):
        participants = create_participants(collection_exp, machine_exp)
        return cls(
            demonstration=demonstration,
            participants=participants,
            save_dir=save_dir,
            tick_interval=collection_exp.get("tick_interval", 0.1),
            tick_on=collection_exp.get("tick_on"),
        )

    def run(self):
        """Run until a participant requests termination, then save final metadata."""
        try:
            self.start()
            while not self.context.stop_requested:
                self.tick()
        except Exception:
            logger.exception("Collection failed at tick=%d", self.counter)
            raise
        finally:
            self.stop()

    def start(self):
        """Start the participants. Whoever calls this must also call stop, even if this raises."""
        self.context = DemonstrationContext()
        self.started_participants = []
        for participant in self.participants:
            participant.start(self.context)
            self.started_participants.append(participant)
        self.previous_time = time.monotonic()

    def tick(self):
        """One timestep: update all participants, save their samples, wait until the next one."""
        if self.tick_camera is not None:
            self.tick_camera.next_frames()
        started = time.monotonic()
        dt = started - self.previous_time
        self.previous_time = started
        for participant in self.participants:
            phase_started = time.monotonic()
            try:
                participant.update(self.context, dt)
            finally:
                logger.info("tick=%d update[%s]=%.4fs", self.counter,
                            participant.name, time.monotonic() - phase_started)
        if self.context.stop_requested:
            return
        samples = {}
        for participant in self.participants:
            phase_started = time.monotonic()
            try:
                samples[participant.name] = participant.sample(self.context)
            finally:
                logger.info("tick=%d sample[%s]=%.4fs", self.counter,
                            participant.name, time.monotonic() - phase_started)
        phase_started = time.monotonic()
        self.save(samples)
        save_duration = time.monotonic() - phase_started
        work_duration = time.monotonic() - started
        logger.info(
            "tick=%d elapsed_dt=%.4fs work=%.4fs save=%.4fs overrun=%.4fs",
            self.counter - 1, dt, work_duration, save_duration,
            max(0.0, work_duration - self.tick_interval),
        )
        if self.tick_camera is None:
            time.sleep(max(0.0, self.tick_interval - (time.monotonic() - started)))

    def stop(self):
        """Stop the started participants, in reverse order, and save the metadata."""
        try:
            for participant in reversed(self.started_participants):
                participant.stop(self.context)
        finally:
            # also if a stop raises, for instance because the motors are hot
            self.demonstration.save_metadata()

    def save(self, samples):
        """Persist one sample from every participant using a common timestep prefix."""
        if len(self.demonstration.actions) != self.counter:
            raise RuntimeError("Demonstration action count does not match recorder timestep")
        if self.demonstration.metadata["maxsteps"] != self.counter:
            raise RuntimeError("Demonstration maxsteps does not match recorder timestep")

        actions = [
            (name, sample.action)
            for name, sample in samples.items()
            if sample.action is not None
        ]
        if len(actions) != 1:
            raise RuntimeError(
                "Each timestep requires exactly one action producer, found "
                f"{[name for name, _ in actions]}"
            )
        self.demonstration.actions.append(actions[0][1])
        annotations = {}
        image_names = set()
        save_prefix = f"{self.counter:05d}"
        for name, sample in samples.items():
            if sample.telemetry:
                annotations[name] = sample.telemetry
            if sample.annotations:
                annotations.update(sample.annotations)
            for image_name, image in sample.images.items():
                if image_name in image_names:
                    raise RuntimeError(f"Duplicate image name in timestep: {image_name}")
                image_names.add(image_name)
                filename = self.save_dir / f"{save_prefix}_{image_name}.jpg"
                if not cv2.imwrite(str(filename), image):
                    raise RuntimeError(f"Unable to write demonstration image {filename}")
        self.demonstration.annotations.append(annotations)
        if image_names:
            self.demonstration.metadata["cameras"] = sorted(image_names)
        self.counter += 1
        self.demonstration.metadata["maxsteps"] = self.counter
