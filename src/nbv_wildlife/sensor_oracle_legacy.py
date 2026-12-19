from __future__ import annotations

import numpy as np

from nbv_wildlife.perception import (
    CameraObservation,
    WildlifeDetection,
)
from nbv_wildlife.targets import (
    compute_target_visibility,
    split_visibility_by_target,
)


class SimulatedWildlifeSensor:
    """
    Simulates imperfect wildlife detections from a camera pose.

    Ground truth is accessed internally to simulate the sensor.
    Only noisy detections are returned to the planner.
    """

    def __init__(
        self,
        engine,
        max_detection_probability=0.95,
        reference_visible_fraction=0.50,
        position_noise_std=0.50,
        confidence_noise_std=0.05,
        seed=101,
    ):
        if not 0.0 <= max_detection_probability <= 1.0:
            raise ValueError(
                "max_detection_probability must be in [0, 1]"
            )

        if not 0.0 < reference_visible_fraction <= 1.0:
            raise ValueError(
                "reference_visible_fraction must be in (0, 1]"
            )

        if position_noise_std < 0:
            raise ValueError(
                "position_noise_std cannot be negative"
            )

        if confidence_noise_std < 0:
            raise ValueError(
                "confidence_noise_std cannot be negative"
            )

        self.engine = engine
        self.max_detection_probability = (
            max_detection_probability
        )
        self.reference_visible_fraction = (
            reference_visible_fraction
        )
        self.position_noise_std = position_noise_std
        self.confidence_noise_std = confidence_noise_std

        self.rng = np.random.default_rng(seed)

    def capture(
        self,
        pose,
        targets,
        frame_index,
    ):
        """
        Simulate one camera observation.

        Parameters
        ----------
        pose:
            CameraPose for the current camera position.

        targets:
            Hidden simulation targets. Used internally only.

        frame_index:
            Sequential camera observation number.

        Returns
        -------
        CameraObservation:
            Contains only noisy detections and camera metadata.
        """

        targets = list(targets)

        # Ground-truth visibility is used internally by the sensor.
        visibility = compute_target_visibility(
            self.engine,
            targets,
            pose,
        )

        visibility_blocks = split_visibility_by_target(
            visibility,
            targets,
        )

        detections = []

        for target, visible_samples in zip(
            targets,
            visibility_blocks,
        ):
            if len(visible_samples) == 0:
                continue

            visible_fraction = float(
                np.mean(visible_samples)
            )

            if visible_fraction <= 0.0:
                continue

            # Partial visibility reduces the probability of detection.
            detection_probability = (
                self.max_detection_probability
                * min(
                    1.0,
                    visible_fraction
                    / self.reference_visible_fraction,
                )
            )

            detected = (
                self.rng.random() < detection_probability
            )

            if not detected:
                continue

            # Simulate imperfect 3D localization.
            estimated_position = (
                target.center
                + self.rng.normal(
                    0.0,
                    self.position_noise_std,
                    size=3,
                )
            )

            # Confidence is influenced by visible surface fraction.
            confidence = np.clip(
                0.45
                + 0.50 * visible_fraction
                + self.rng.normal(
                    0.0,
                    self.confidence_noise_std,
                ),
                0.01,
                0.99,
            )

            detections.append(
                WildlifeDetection(
                    estimated_position=estimated_position,
                    confidence=float(confidence),
                    class_name="wildlife",
                )
            )

        # The planner receives no target IDs or ground-truth coordinates.
        return CameraObservation(
            frame_index=frame_index,
            pose=pose,
            detections=tuple(detections),
            searched_cell_indices=np.array([], dtype=int),
        )
