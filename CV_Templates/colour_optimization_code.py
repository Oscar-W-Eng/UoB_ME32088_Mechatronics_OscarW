"""Capture and tune HSV detection for three known, overhead colour targets."""

from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np


CAMERA_INDEX = 0
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
CALIBRATION_WIDTH = 1920
CALIBRATION_HEIGHT = 1080
WARMUP_SECONDS = 3.0
ITERATION_DELAY_SECONDS = 0.2
MAX_ITERATIONS = 30
AREA_TOLERANCE_PERCENT = 3.0
RANGE_UPDATE_FRACTION = 0.25
# About 2 mm per axis at the calibrated 2000 mm target-plane distance.
CENTROID_TOLERANCE_PIXELS = 11.0

CALIBRATION_FILE = Path(__file__).with_name("Calibration1.npz")
OUTPUT_DIRECTORY = Path.home() / "Desktop" / "colour_optimization"
HSV_RANGES_FILE = OUTPUT_DIRECTORY / "optimized_hsv_ranges.json"
SATELLITE_CONFIG_FILE = Path(__file__).with_name("optimized_hsv_config.py")

# Offsets are relative to the optical axis (+X right, +Y down); target sizes
# are circular diameters in millimetres.
CAMERA_TO_TARGET_DISTANCE_MM = 2000
TARGETS_MM = {
    "green": {"x_mm": 0, "y_mm": 0, "diameter_mm": 40},
    "red": {"x_mm": -60, "y_mm": 0, "diameter_mm": 40},
    "blue": {"x_mm": 60, "y_mm": 0, "diameter_mm": 40},
}

# Manually input starting ranges. Each new run starts from this block.
HSV_RANGES = {
    "green": [([86, 100, 237], [95, 132, 255])],
    "red": [
        ([0, 100, 80], [12, 158, 255]),
        ([174, 100, 80], [179, 158, 255]),
    ],
    "blue": [([98, 100, 107], [111, 219, 255])],
}

HUE_SEED_RANGES = {
    "green": [(63, 110)],
    "red": [(0, 25), (155, 179)],
    "blue": [(98, 122)],
}

TARGET_NAMES = ("green", "red", "blue")
DISPLAY_RESULT = True
MIN_TARGET_SATURATION = 100
TARGET_COMPONENT_MIN_AREA_FRACTION = 0.10
HUE_SEED_AREA_TARGET_FRACTION = 0.50
HUE_SEED_EXPANSION_STEP = 3
MAX_HUE_SEED_EXPANSION = 15
SATELLITE_MIN_MARKER_AREA_PX = 1000
SATELLITE_MIN_MARKER_SEPARATION_PX = 5.0
SATELLITE_MASK_CLOSE_KERNEL_SIZE = 5


def load_calibration(frame_width, frame_height):
    if not CALIBRATION_FILE.is_file():
        raise FileNotFoundError(
            "Camera calibration file not found: {}".format(CALIBRATION_FILE)
        )

    with np.load(CALIBRATION_FILE) as calibration:
        if "CM" not in calibration or "dist_coef" not in calibration:
            raise ValueError(
                "Calibration file must contain 'CM' and 'dist_coef' arrays."
            )
        camera_matrix = calibration["CM"].astype(np.float64)
        distortion = calibration["dist_coef"].astype(np.float64)

    scale_x = frame_width / float(CALIBRATION_WIDTH)
    scale_y = frame_height / float(CALIBRATION_HEIGHT)
    camera_matrix[0, :] *= scale_x
    camera_matrix[1, :] *= scale_y
    if abs(scale_x - scale_y) > 0.01:
        print(
            "Warning: capture aspect ratio differs from the calibration "
            "resolution; physical position estimates may be inaccurate."
        )
    return camera_matrix, distortion


def project_point(x_mm, y_mm, z_mm, camera_matrix, distortion):
    point = np.array([[[x_mm, y_mm, z_mm]]], dtype=np.float64)
    image_point, _ = cv2.projectPoints(
        point,
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        camera_matrix,
        distortion,
    )
    return image_point.reshape(2)


def projected_area_px(diameter_mm, x_mm, y_mm, z_mm, camera_matrix, distortion):
    angles = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    radius_mm = diameter_mm / 2.0
    circle_points = np.stack(
        (
            x_mm + radius_mm * np.cos(angles),
            y_mm + radius_mm * np.sin(angles),
            np.full_like(angles, z_mm),
        ),
        axis=1,
    ).reshape(1, -1, 3)
    image_points, _ = cv2.projectPoints(
        circle_points,
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        camera_matrix,
        distortion,
    )
    points = image_points.reshape(-1, 2)
    return abs(
        np.dot(points[:, 0], np.roll(points[:, 1], 1))
        - np.dot(points[:, 1], np.roll(points[:, 0], 1))
    ) / 2.0


def pixel_to_plane_mm(pixel, z_mm, camera_matrix, distortion):
    point = np.array([[pixel]], dtype=np.float32)
    normalized = cv2.undistortPoints(point, camera_matrix, distortion)[0, 0]
    return float(normalized[0] * z_mm), float(normalized[1] * z_mm)


def target_mask(hsv, ranges):
    combined = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        part = cv2.inRange(
            hsv,
            np.asarray(lower, dtype=np.uint8),
            np.asarray(upper, dtype=np.uint8),
        )
        combined = cv2.bitwise_or(combined, part)
    combined[hsv[:, :, 1] < MIN_TARGET_SATURATION] = 0
    return combined


def expanded_hue_seed_ranges(colour, expansion):
    ranges = []
    for lower, upper in HUE_SEED_RANGES[colour]:
        ranges.append((
            max(0, lower - expansion),
            min(179, upper + expansion),
        ))
    return ranges


def hue_seed_mask(hsv, colour, expansion=0):
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    seed = np.zeros(hue.shape, dtype=np.uint8)
    for lower, upper in expanded_hue_seed_ranges(colour, expansion):
        part = cv2.inRange(hue, lower, upper)
        seed = cv2.bitwise_or(seed, part)
    seed[(saturation < MIN_TARGET_SATURATION) | (value < 35)] = 0
    return seed


def component_near(
    mask, expected_pixel, search_radius, min_area, competing_target_pixels=()
):
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    candidates = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        centroid = centroids[label]
        distance = float(np.linalg.norm(centroid - expected_pixel))
        if distance > search_radius:
            continue
        if any(
            np.linalg.norm(centroid - other_pixel) <= distance
            for other_pixel in competing_target_pixels
        ):
            continue
        candidates.append((distance, -area, label, centroid, area))
    if not candidates:
        return None
    _, _, label, centroid, area = min(
        candidates, key=lambda candidate: (candidate[0], candidate[1])
    )
    return labels, label, centroid, area


def recommended_ranges(hsv, colour, component, expected_pixel, expected_area_px):
    if component is None:
        return None

    half_roi = max(12, int(np.ceil(1.5 * np.sqrt(expected_area_px))))
    x, y = np.rint(expected_pixel).astype(int)
    x0 = max(0, x - half_roi)
    x1 = min(hsv.shape[1], x + half_roi + 1)
    y0 = max(0, y - half_roi)
    y1 = min(hsv.shape[0], y + half_roi + 1)

    labels, label, _, _ = component
    local_component = labels[y0:y1, x0:x1] == label
    pixels = hsv[y0:y1, x0:x1][local_component]
    if len(pixels) < 10:
        return None

    saturation_low, value_low = np.percentile(pixels[:, 1:], 2, axis=0)
    saturation_high, value_high = np.percentile(pixels[:, 1:], 98, axis=0)
    low_sv = [
        max(
            MIN_TARGET_SATURATION,
            int(np.floor(saturation_low)) - 12,
        ),
        max(0, int(np.floor(value_low)) - 12),
    ]
    high_sv = [
        min(255, int(np.ceil(saturation_high)) + 12),
        min(255, int(np.ceil(value_high)) + 12),
    ]

    hue_values = pixels[:, 0].astype(np.float64)
    if colour == "red":
        hue_values[hue_values >= 90] -= 180
        hue_low = int(np.floor(np.percentile(hue_values, 2))) - 3
        hue_high = int(np.ceil(np.percentile(hue_values, 98))) + 3
        if hue_high < 0:
            ranges = [(
                [max(0, 180 + hue_low), low_sv[0], low_sv[1]],
                [min(179, 180 + hue_high), high_sv[0], high_sv[1]],
            )]
        elif hue_low > 0:
            ranges = [(
                [hue_low, low_sv[0], low_sv[1]],
                [min(179, hue_high), high_sv[0], high_sv[1]],
            )]
        else:
            ranges = [
                (
                    [0, low_sv[0], low_sv[1]],
                    [min(179, hue_high), high_sv[0], high_sv[1]],
                ),
                (
                    [max(0, 180 + hue_low), low_sv[0], low_sv[1]],
                    [179, high_sv[0], high_sv[1]],
                ),
            ]
        return ranges

    hue_low = max(0, int(np.floor(np.percentile(hue_values, 2))) - 3)
    hue_high = min(179, int(np.ceil(np.percentile(hue_values, 98))) + 3)
    return [(
        [hue_low, low_sv[0], low_sv[1]],
        [hue_high, high_sv[0], high_sv[1]],
    )]


def validate_target_configuration():
    z_mm = CAMERA_TO_TARGET_DISTANCE_MM
    if z_mm is None or not np.isfinite(z_mm) or z_mm <= 0:
        raise ValueError(
            "Set CAMERA_TO_TARGET_DISTANCE_MM to the camera-to-target-plane "
            "distance in millimetres."
        )

    for colour in TARGET_NAMES:
        if colour not in TARGETS_MM:
            raise ValueError("Missing {} target measurements in TARGETS_MM.".format(colour))
        target = TARGETS_MM[colour]
        for field in ("x_mm", "y_mm", "diameter_mm"):
            value = target.get(field)
            if value is None or not np.isfinite(value):
                raise ValueError(
                    "Set TARGETS_MM[{!r}][{!r}] to a numeric value.".format(
                        colour, field
                    )
                )
        if target["diameter_mm"] <= 0:
            raise ValueError(
                "TARGETS_MM[{!r}]['diameter_mm'] must be greater than zero.".format(
                    colour
                )
            )
    return z_mm, TARGETS_MM


def open_camera():
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        raise RuntimeError("Could not open camera index {}.".format(CAMERA_INDEX))

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    return camera


def capture_frame(camera, warmup=False):
    if warmup:
        deadline = time.monotonic() + WARMUP_SECONDS
        while time.monotonic() < deadline:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Failed to read a frame during camera warm-up.")
            if DISPLAY_RESULT:
                cv2.imshow("Camera warm-up (press q to capture now)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        if DISPLAY_RESULT:
            cv2.destroyWindow("Camera warm-up (press q to capture now)")

    ok, frame = camera.read()
    if not ok:
        raise RuntimeError("Failed to capture an optimization image.")
    height, width = frame.shape[:2]
    return frame, width, height


def copy_ranges(ranges):
    return {
        colour: [(list(lower), list(upper)) for lower, upper in ranges[colour]]
        for colour in TARGET_NAMES
    }


def load_hsv_ranges():
    # Optimization always starts from the manually edited HSV_RANGES block.
    # The Desktop JSON is a saved result only and does not seed a new run.
    return copy_ranges(HSV_RANGES)


def save_hsv_ranges(ranges):
    serializable = {
        colour: [
            {"lower": lower, "upper": upper}
            for lower, upper in ranges[colour]
        ]
        for colour in TARGET_NAMES
    }
    with HSV_RANGES_FILE.open("w", encoding="utf-8") as file:
        json.dump(serializable, file, indent=2)


def save_satellite_config(ranges):
    def array_code(values):
        return "np.array({}, dtype=np.uint8)".format(
            [int(value) for value in values]
        )

    green_lower, green_upper = ranges["green"][0]
    blue_lower, blue_upper = ranges["blue"][0]
    lines = [
        '"""Generated by colour_optimization_code.py; run it to refresh."""',
        "",
        "import numpy as np",
        "",
        "CENTRE_HSV_LOWER = {}".format(array_code(green_lower)),
        "CENTRE_HSV_UPPER = {}".format(array_code(green_upper)),
        "",
        "HEADING_RED_HSV_RANGES = (",
    ]
    for lower, upper in ranges["red"]:
        lines.append(
            "    ({}, {}),".format(array_code(lower), array_code(upper))
        )
    lines.extend([
        ")",
        "",
        "HEADING_BLUE_HSV_LOWER = {}".format(array_code(blue_lower)),
        "HEADING_BLUE_HSV_UPPER = {}".format(array_code(blue_upper)),
        "MIN_TARGET_SATURATION = {}".format(MIN_TARGET_SATURATION),
        "TARGET_MARKER_MIN_AREA_PX = {}".format(
            SATELLITE_MIN_MARKER_AREA_PX
        ),
        "TARGET_MARKER_MIN_SEPARATION_PX = {}".format(
            SATELLITE_MIN_MARKER_SEPARATION_PX
        ),
        "MASK_CLOSE_KERNEL_SIZE = {}".format(
            SATELLITE_MASK_CLOSE_KERNEL_SIZE
        ),
        "",
    ])
    SATELLITE_CONFIG_FILE.write_text("\n".join(lines), encoding="utf-8")


def analyze_frame(
    frame, ranges, expected, z_mm, camera_matrix, distortion, seed_expansions
):
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    masks = {}
    proposals = {}
    measurements = {}

    for colour in TARGET_NAMES:
        expected_pixel, expected_area_px, expected_area_mm2 = expected[colour]
        competing_target_pixels = [
            other_expected[0]
            for other_colour, other_expected in expected.items()
            if other_colour != colour
        ]
        search_radius = max(20.0, 2.5 * np.sqrt(expected_area_px))
        half_roi = max(12, int(np.ceil(1.5 * np.sqrt(expected_area_px))))
        x, y = np.rint(expected_pixel).astype(int)
        search_roi = np.zeros((height, width), dtype=np.uint8)
        search_roi[
            max(0, y - half_roi):min(height, y + half_roi + 1),
            max(0, x - half_roi):min(width, x + half_roi + 1),
        ] = 255
        seed_min_area = max(
            100,
            int(expected_area_px * TARGET_COMPONENT_MIN_AREA_FRACTION),
        )
        seed_target_area = max(
            seed_min_area,
            int(expected_area_px * HUE_SEED_AREA_TARGET_FRACTION),
        )
        while True:
            seed_component = component_near(
                cv2.bitwise_and(
                    hue_seed_mask(
                        hsv, colour, seed_expansions[colour]
                    ),
                    search_roi,
                ),
                expected_pixel,
                search_radius,
                seed_min_area,
                competing_target_pixels,
            )
            if (
                seed_component is not None
                and seed_component[3] >= seed_target_area
            ) or seed_expansions[colour] >= MAX_HUE_SEED_EXPANSION:
                break
            seed_expansions[colour] = min(
                MAX_HUE_SEED_EXPANSION,
                seed_expansions[colour] + HUE_SEED_EXPANSION_STEP,
            )
        proposals[colour] = recommended_ranges(
            hsv, colour, seed_component, expected_pixel, expected_area_px
        )

        target_center = (
            seed_component[2] if seed_component is not None else expected_pixel
        )
        target_radius = max(
            12.0, 1.5 * np.sqrt(expected_area_px / np.pi)
        )
        yy, xx = np.ogrid[:height, :width]
        target_roi = (
            (xx - target_center[0]) ** 2 + (yy - target_center[1]) ** 2
            <= target_radius ** 2
        ).astype(np.uint8) * 255
        mask = cv2.bitwise_and(target_mask(hsv, ranges[colour]), target_roi)
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            np.ones((5, 5), dtype=np.uint8),
        )
        detected = component_near(
            mask,
            expected_pixel,
            target_radius,
            max(
                100,
                int(expected_area_px * TARGET_COMPONENT_MIN_AREA_FRACTION),
            ),
            competing_target_pixels,
        )

        if detected is None:
            masks[colour] = np.zeros_like(mask)
            measurements[colour] = None
            continue

        labels, label, centroid, area_px = detected
        selected = np.where(labels == label, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(
            selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            mask = np.zeros_like(selected)
            contour = max(contours, key=cv2.contourArea)
            cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
            moments = cv2.moments(mask, binaryImage=True)
            if moments["m00"] > 0:
                centroid = np.array([
                    moments["m10"] / moments["m00"],
                    moments["m01"] / moments["m00"],
                ])
                area_px = cv2.countNonZero(mask)
            else:
                mask = selected
        else:
            mask = selected
        masks[colour] = mask
        measured_x_mm, measured_y_mm = pixel_to_plane_mm(
            centroid, z_mm, camera_matrix, distortion
        )
        configured_x_mm, configured_y_mm = pixel_to_plane_mm(
            expected_pixel, z_mm, camera_matrix, distortion
        )
        position_error_x_mm = measured_x_mm - configured_x_mm
        position_error_y_mm = measured_y_mm - configured_y_mm
        measurements[colour] = {
            "centroid": centroid,
            "area_px": area_px,
            "expected_area_px": expected_area_px,
            "expected_area_mm2": expected_area_mm2,
            "area_error_percent": abs(area_px / expected_area_px - 1.0) * 100.0,
            "centroid_error_pixels": float(
                np.linalg.norm(centroid - target_center)
            ),
            "x_mm": measured_x_mm,
            "y_mm": measured_y_mm,
            "position_error_x_mm": position_error_x_mm,
            "position_error_y_mm": position_error_y_mm,
        }

    return masks, proposals, measurements


def print_ranges(ranges_by_colour):
    print("\nFinal HSV_RANGES block (copy and paste over HSV_RANGES):")
    print("HSV_RANGES = {")
    for colour in TARGET_NAMES:
        formatted = [
            "({}, {})".format(
                [int(value) for value in lower],
                [int(value) for value in upper],
            )
            for lower, upper in ranges_by_colour[colour]
        ]
        if len(formatted) == 1:
            print('    "{}": [{}],'.format(colour, formatted[0]))
        else:
            print('    "{}": ['.format(colour))
            for item in formatted:
                print("        {},".format(item))
            print("    ],")
    print("}")
    print("Satellite tracker config also updated: {}".format(
        SATELLITE_CONFIG_FILE
    ))


def print_hue_seed_ranges(seed_expansions):
    print("\nBest HUE_SEED_RANGES block (copy and replace HUE_SEED_RANGES):")
    print("HUE_SEED_RANGES = {")
    for colour in TARGET_NAMES:
        ranges = expanded_hue_seed_ranges(
            colour, seed_expansions[colour]
        )
        print('    "{}": {},'.format(colour, ranges))
    print("}")


def draw_final_capture(frame, expected, measurements):
    annotated = frame.copy()
    colours_bgr = {
        "green": (0, 255, 0),
        "red": (0, 0, 255),
        "blue": (255, 0, 0),
    }
    for colour in TARGET_NAMES:
        expected_pixel, _, _ = expected[colour]
        expected_xy = tuple(np.rint(expected_pixel).astype(int))
        bgr = colours_bgr[colour]
        cv2.circle(annotated, expected_xy, 12, bgr, 2)
        cv2.putText(
            annotated,
            colour + " expected",
            (expected_xy[0] + 8, expected_xy[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            bgr,
            2,
        )
        measurement = measurements[colour]
        if measurement is not None:
            detected_xy = tuple(np.rint(measurement["centroid"]).astype(int))
            cv2.circle(annotated, detected_xy, 7, bgr, -1)
            cv2.line(annotated, expected_xy, detected_xy, (255, 255, 0), 2)
    return annotated


def target_converged(measurement):
    return (
        measurement is not None
        and measurement["area_error_percent"] <= AREA_TOLERANCE_PERCENT
        and measurement["centroid_error_pixels"] <= CENTROID_TOLERANCE_PIXELS
    )


def lock_converged_colours(measurements, locked_colours):
    newly_locked = []
    for colour in TARGET_NAMES:
        if (
            colour not in locked_colours
            and target_converged(measurements[colour])
        ):
            locked_colours.add(colour)
            newly_locked.append(colour)
    return newly_locked


def apply_active_proposals(
    current_ranges, proposals, locked_colours, update_fraction
):
    ranges_changed = False
    for colour in TARGET_NAMES:
        if colour in locked_colours:
            continue
        proposal = proposals[colour]
        if proposal is None:
            continue
        current = current_ranges[colour]
        if len(proposal) != len(current):
            updated = proposal
        else:
            updated = []
            for (lower, upper), (proposed_lower, proposed_upper) in zip(
                current, proposal
            ):
                updated.append((
                    [
                        int(round(
                            old + update_fraction * (new - old)
                        ))
                        for old, new in zip(lower, proposed_lower)
                    ],
                    [
                        int(round(
                            old + update_fraction * (new - old)
                        ))
                        for old, new in zip(upper, proposed_upper)
                    ],
                ))
        if updated != current:
            current_ranges[colour] = updated
            ranges_changed = True
    return ranges_changed


def report_iteration(iteration, measurements, seed_expansions):
    print("\nCapture {}/{}:".format(iteration, MAX_ITERATIONS))
    for colour in TARGET_NAMES:
        if seed_expansions[colour]:
            print(
                "  {} hue seed widened by {} hue values.".format(
                    colour.capitalize(), seed_expansions[colour]
                )
            )
        measurement = measurements[colour]
        if measurement is None:
            print("  {}: target not detected.".format(colour.capitalize()))
            continue
        print(
            "  {}: mask area {:.0f}/{:.0f} px (target {:.1f} mm^2), "
            "area error {:.1f}% ; centroid error {:.1f} px "
            "({:.2f}, {:.2f}) mm; offset from configured centre "
            "({:+.1f}, {:+.1f}) mm".format(
                colour.capitalize(),
                measurement["area_px"],
                measurement["expected_area_px"],
                measurement["expected_area_mm2"],
                measurement["area_error_percent"],
                measurement["centroid_error_pixels"],
                measurement["x_mm"],
                measurement["y_mm"],
                measurement["position_error_x_mm"],
                measurement["position_error_y_mm"],
            )
        )


def successful_score(measurements):
    detected = 0
    converged = 0
    total_error = 0.0
    for colour in TARGET_NAMES:
        measurement = measurements[colour]
        if measurement is None:
            continue
        detected += 1
        if target_converged(measurement):
            converged += 1
        total_error += (
            measurement["area_error_percent"]
            + measurement["centroid_error_pixels"]
        )
    return converged, detected, total_error


def score_rank(measurements):
    converged, detected, total_error = successful_score(measurements)
    return converged, detected, -total_error


def draw_combined_colour_mask(masks):
    combined = np.zeros((*masks[TARGET_NAMES[0]].shape, 3), dtype=np.uint8)
    colours_bgr = {
        "green": (0, 255, 0),
        "red": (0, 0, 255),
        "blue": (255, 0, 0),
    }
    for colour in TARGET_NAMES:
        colour_layer = np.zeros_like(combined)
        colour_layer[masks[colour] > 0] = colours_bgr[colour]
        combined = cv2.add(combined, colour_layer)
    return combined


def main():
    z_mm, specs = validate_target_configuration()
    print("Running calibration script: {}".format(Path(__file__).resolve()))
    print("Configured circular targets from TARGETS_MM:")
    for colour in TARGET_NAMES:
        print(
            "  {}: {:.1f} mm diameter".format(
                colour.capitalize(), specs[colour]["diameter_mm"]
            )
        )
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    current_ranges = load_hsv_ranges()
    print("Starting HSV ranges loaded from {}.".format(
        "the manual HSV_RANGES block"
    ))

    camera = open_camera()
    start_masks = None
    end_masks = None
    end_frame = None
    end_measurements = None
    expected = None
    camera_matrix = None
    distortion = None
    capture_size = None
    stop_reason = "maximum capture count reached"
    locked_colours = set()
    seed_expansions = {colour: 0 for colour in TARGET_NAMES}
    best_seed_expansions = dict(seed_expansions)
    best_ranges = copy_ranges(current_ranges)
    best_masks = None
    best_frame = None
    best_measurements = None
    best_iteration = None
    best_success = (-1, -1, float("-inf"))

    try:
        for iteration in range(1, MAX_ITERATIONS + 1):
            if iteration > 1:
                time.sleep(ITERATION_DELAY_SECONDS)
            frame, width, height = capture_frame(
                camera, warmup=(iteration == 1)
            )

            if camera_matrix is None:
                camera_matrix, distortion = load_calibration(width, height)
                capture_size = (width, height)
                expected = {}
                for colour, spec in specs.items():
                    pixel = project_point(
                        spec["x_mm"], spec["y_mm"], z_mm,
                        camera_matrix, distortion,
                    )
                    area_mm2 = np.pi * (spec["diameter_mm"] / 2.0) ** 2
                    area_px = projected_area_px(
                        spec["diameter_mm"], spec["x_mm"], spec["y_mm"], z_mm,
                        camera_matrix, distortion,
                    )
                    if area_px <= 0:
                        raise ValueError(
                            "{} target has a projected area of zero pixels.".format(
                                colour
                            )
                        )
                    if not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
                        raise ValueError(
                            "{} target projects outside the captured image at "
                            "({:.1f}, {:.1f}). Check the camera distance and "
                            "target displacements.".format(
                                colour, pixel[0], pixel[1]
                            )
                        )
                    expected[colour] = (
                        pixel, area_px, area_mm2
                    )
                    print(
                        "  {} projected target area: {:.1f} px".format(
                            colour.capitalize(), area_px
                        )
                    )
            elif (width, height) != capture_size:
                raise RuntimeError("Camera frame size changed during optimization.")

            masks_before, proposals, measurements_before = analyze_frame(
                frame, current_ranges, expected, z_mm, camera_matrix, distortion,
                seed_expansions,
            )
            if start_masks is None:
                start_masks = {
                    colour: mask.copy() for colour, mask in masks_before.items()
                }

            newly_locked = lock_converged_colours(
                measurements_before, locked_colours
            )

            candidate_ranges = copy_ranges(current_ranges)
            ranges_changed = apply_active_proposals(
                candidate_ranges,
                proposals,
                locked_colours,
                RANGE_UPDATE_FRACTION,
            )

            if ranges_changed:
                candidate_masks, _, candidate_measurements = analyze_frame(
                    frame, candidate_ranges, expected, z_mm,
                    camera_matrix, distortion, seed_expansions,
                )
                if score_rank(candidate_measurements) > score_rank(
                    measurements_before
                ):
                    current_ranges = candidate_ranges
                    masks = candidate_masks
                    measurements = candidate_measurements
                else:
                    masks = masks_before
                    measurements = measurements_before
                    print(
                        "  HSV proposal rejected; it did not improve "
                        "this frame's detection score."
                    )
            else:
                masks = masks_before
                measurements = measurements_before

            newly_locked.extend(
                lock_converged_colours(measurements, locked_colours)
            )

            end_masks = {colour: mask.copy() for colour, mask in masks.items()}
            end_frame = frame.copy()
            end_measurements = measurements
            candidate_success = score_rank(measurements)
            if candidate_success > best_success:
                best_success = candidate_success
                best_ranges = copy_ranges(current_ranges)
                best_masks = {colour: mask.copy() for colour, mask in masks.items()}
                best_frame = frame.copy()
                best_measurements = {
                    colour: (
                        None if measurements[colour] is None
                        else dict(measurements[colour])
                    )
                    for colour in TARGET_NAMES
                }
                best_seed_expansions = dict(seed_expansions)
                best_iteration = iteration
            report_iteration(iteration, measurements, seed_expansions)
            for colour in newly_locked:
                print(
                    "  {} met both tolerances; HSV ranges locked.".format(
                        colour.capitalize()
                    )
                )

            if len(locked_colours) == len(TARGET_NAMES):
                stop_reason = "all colours are within the requested tolerances"
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    if end_masks is None or end_frame is None or end_measurements is None:
        raise RuntimeError("Optimization ended without producing a camera capture.")

    print("\nOptimization stopped: {}.".format(stop_reason))
    print("Most successful capture: {}.".format(
        "capture {}".format(best_iteration) if best_iteration is not None else "none"
    ))
    save_hsv_ranges(best_ranges)
    print("Automatically saved HSV ranges to: {}".format(HSV_RANGES_FILE))
    save_satellite_config(best_ranges)
    print("Best HSV ranges saved to optimized_hsv_config.py.")
    print_ranges(best_ranges)
    print_hue_seed_ranges(best_seed_expansions)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    annotated = draw_final_capture(best_frame, expected, best_measurements)
    final_image = OUTPUT_DIRECTORY / "colour_optimization_{}_final.png".format(
        timestamp
    )
    if not cv2.imwrite(str(final_image), annotated):
        raise OSError("Could not save final capture to {}".format(final_image))
    print("Final annotated capture saved to: {}".format(final_image))

    combined_mask = draw_combined_colour_mask(best_masks)
    print("Combined view detection pixels:")
    for colour in TARGET_NAMES:
        print(
            "  {}: {}".format(
                colour.capitalize(), cv2.countNonZero(best_masks[colour])
            )
        )
    combined_path = OUTPUT_DIRECTORY / (
        "colour_optimization_{}_combined_colour_mask.png".format(timestamp)
    )
    if not cv2.imwrite(str(combined_path), combined_mask):
        raise OSError(
            "Could not save combined colour mask to {}".format(combined_path)
        )
    print("Combined colour detection image saved to: {}".format(combined_path))

    for colour in TARGET_NAMES:
        for stage, mask in (
            ("start", start_masks[colour]),
            ("best", best_masks[colour]),
        ):
            image_path = OUTPUT_DIRECTORY / (
                "colour_optimization_{}_{}_{}_mask.png".format(
                    timestamp, colour, stage
                )
            )
            if not cv2.imwrite(str(image_path), mask):
                raise OSError(
                    "Could not save {} {} image to {}".format(
                        colour, stage, image_path
                    )
                )
            print("{} {} image saved to: {}".format(
                colour.capitalize(), stage, image_path
            ))

    if DISPLAY_RESULT:
        for colour in TARGET_NAMES:
            window_name = "{} best HSV mask".format(colour.capitalize())
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 960, 540)
            cv2.imshow(window_name, best_masks[colour])
        cv2.namedWindow("Combined colour detections", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Combined colour detections", 960, 540)
        cv2.imshow("Combined colour detections", combined_mask)
        cv2.namedWindow("Final annotated capture", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Final annotated capture", 960, 540)
        cv2.imshow("Final annotated capture", annotated)
        print(
            "\nPress any key while a result window is focused to close the "
            "windows and finish."
        )
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()