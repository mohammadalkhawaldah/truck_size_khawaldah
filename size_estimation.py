from pathlib import Path
import argparse
import statistics

import cv2
import numpy as np
import torch
from ultralytics import YOLO


CONF_THRESHOLD = 0.4
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720
PANEL_WIDTH = 460

EDGE_MARGIN_PX = 20
HIGH_QUALITY_EDGE_MARGIN_PX = 60
MIN_TRUCK_AREA_RATIO = 0.02
HIGH_QUALITY_TRUCK_AREA_RATIO = 0.05
MIN_BOX_AREA_RATIO = 0.02
MAX_BOX_AREA_RATIO = 0.95
MIN_BOX_PIXELS = 1000
STRONG_CONTENT_OVERLAP_RATIO = 0.15
WEAK_CONTENT_OVERLAP_RATIO = 0.05
MIN_CONTENT_INSIDE_BOX_RATIO = 0.01

TRACK_IOU_THRESHOLD = 0.3
TRACK_MAX_MISSED_FRAMES = 15
MIN_HIGH_QUALITY_FILL_FRAMES = 3
MIN_VALID_FILL_FRAMES = 3
MIN_EMPTY_EVIDENCE_FRAMES = 3


def resize_mask(mask, target_shape):
    return cv2.resize(
        mask.astype(np.uint8),
        (target_shape[1], target_shape[0]),
        interpolation=cv2.INTER_NEAREST
    ).astype(bool)


def fit_for_display(frame, max_width, max_height):
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height)
    scale = min(scale, 1.0)
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    return cv2.resize(frame, (new_width, new_height))


def make_result_panel(frame, summary_lines, title="Detection Summary"):
    panel = np.full((frame.shape[0], PANEL_WIDTH, 3), 245, dtype=np.uint8)
    y = 60
    cv2.putText(panel, title, (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 40, 40), 2)
    y += 50

    for text, color, scale in summary_lines:
        cv2.putText(panel, text, (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
        y += int(45 * scale) + 25

    return np.hstack((frame, panel))


def collect_image_paths(input_path):
    path = Path(input_path)
    if path.is_file():
        return [path]

    if path.is_dir():
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        return sorted(
            p for p in path.iterdir()
            if p.is_file() and p.suffix.lower() in image_extensions
        )

    return []


def is_video_file(input_path):
    return Path(input_path).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def status_style(status):
    if status == "FINAL_FILL":
        return (0, 255, 0), "FILL"
    if status == "FINAL_EMPTY":
        return (0, 255, 255), "EMPTY"
    if status == "TRACKING":
        return (255, 165, 0), "TRACKING"
    return (0, 0, 255), "UNKNOWN"


def quality_style(quality):
    if quality == "high":
        return (0, 255, 0), "HIGH"
    if quality == "medium":
        return (0, 255, 255), "MEDIUM"
    return (0, 0, 255), "LOW"


def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def validate_truck_view(frame_shape, bbox):
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    truck_area = max(0, x2 - x1) * max(0, y2 - y1)
    frame_area = height * width
    area_ratio = truck_area / frame_area if frame_area > 0 else 0.0

    if area_ratio < MIN_TRUCK_AREA_RATIO:
        return False, "Truck too small in frame", "low"

    margin_min = min(x1, y1, width - x2, height - y2)
    if margin_min <= 0:
        return True, "Truck clipped at frame edge", "low"
    if margin_min <= EDGE_MARGIN_PX:
        return True, "Truck near frame edge", "low"

    if area_ratio >= HIGH_QUALITY_TRUCK_AREA_RATIO and margin_min >= HIGH_QUALITY_EDGE_MARGIN_PX:
        return True, "Truck fully visible", "high"

    return True, "Truck visible", "medium"


def validate_box_mask(box_pixels, truck_bbox_pixels):
    if truck_bbox_pixels <= 0:
        return False, "Invalid truck crop", "low"

    if box_pixels < MIN_BOX_PIXELS:
        return False, "Box mask too small", "low"

    box_ratio = box_pixels / truck_bbox_pixels
    if box_ratio < MIN_BOX_AREA_RATIO:
        return False, "Box mask too small relative to truck", "low"
    if box_ratio > MAX_BOX_AREA_RATIO:
        return False, "Box mask too large relative to truck", "low"

    quality = "high" if box_ratio >= 0.08 else "medium"
    return True, "Box mask valid", quality


def estimate_fill_from_masks(box_mask_resized, content_mask_resized):
    box_pixels = int(np.sum(box_mask_resized))
    content_pixels = int(np.sum(content_mask_resized))
    content_inside_box = content_mask_resized & box_mask_resized
    overlap_pixels = int(np.sum(content_inside_box))

    overlap_ratio = overlap_pixels / content_pixels if content_pixels > 0 else 0.0
    inside_box_ratio = overlap_pixels / box_pixels if box_pixels > 0 else 0.0

    if overlap_pixels == 0:
        return None, overlap_pixels, content_pixels, overlap_ratio, inside_box_ratio, "invalid", "Content does not overlap the box"

    if overlap_ratio < WEAK_CONTENT_OVERLAP_RATIO:
        return None, overlap_pixels, content_pixels, overlap_ratio, inside_box_ratio, "invalid", "Content mostly lies outside the box"

    if inside_box_ratio < MIN_CONTENT_INSIDE_BOX_RATIO:
        return None, overlap_pixels, content_pixels, overlap_ratio, inside_box_ratio, "invalid", "Content inside box is too small"

    area_fill = (overlap_pixels / box_pixels) * 100 if box_pixels > 0 else 0.0
    box_rows = np.any(box_mask_resized, axis=1)
    content_rows = np.any(content_inside_box, axis=1)
    fill_percentage = area_fill

    if np.any(box_rows) and np.any(content_rows):
        box_top = np.argmax(box_rows)
        box_bottom = len(box_rows) - 1 - np.argmax(box_rows[::-1])
        content_top = np.argmax(content_rows)
        content_bottom = len(content_rows) - 1 - np.argmax(content_rows[::-1])
        box_height = box_bottom - box_top
        content_height = content_bottom - content_top
        if box_height > 0:
            fill_percentage = (content_height / box_height) * 100

    fill_percentage = max(0.0, min(fill_percentage, 100.0))
    validity = "strong" if overlap_ratio >= STRONG_CONTENT_OVERLAP_RATIO else "weak"
    quality = "high" if validity == "strong" else "medium"
    reason = "Valid content" if validity == "strong" else "Weak-overlap content accepted"
    return fill_percentage, overlap_pixels, content_pixels, overlap_ratio, inside_box_ratio, quality, reason


def build_image_summary_lines(source_label, detection_result):
    if detection_result is None:
        return [
            (f"Source: {source_label}", (40, 40, 40), 0.7),
            ("No valid truck detected", (0, 0, 255), 0.9),
        ]

    color, state_label = status_style(detection_result["state"])
    quality_color, quality_label = quality_style(detection_result["quality"])
    return [
        (f"Source: {source_label}", (40, 40, 40), 0.7),
        (f"Confidence: {detection_result['confidence']:.2%}", (40, 40, 40), 0.9),
        (f"State: {state_label}", color, 1.0),
        (f"Quality: {quality_label}", quality_color, 1.0),
        (f"Fill: {detection_result['display_fill']}", color, 1.1),
        (f"Box pixels: {detection_result['box_pixels']}", (40, 40, 40), 0.9),
        (f"Content pixels: {detection_result['content_pixels']}", (40, 40, 40), 0.9),
        (detection_result["note"], (80, 80, 80), 0.7),
    ]


def detect_trucks_in_frame(frame, truck_model, size_model, device, truck_classes, size_classes):
    annotated = frame.copy()
    truck_results = truck_model(frame, device=device)[0]
    print(f"Detected {len(truck_results.boxes)} trucks in the frame")
    detections = []

    for box in truck_results.boxes:
        conf = float(box.conf[0])
        if conf < CONF_THRESHOLD:
            print(f"Skipping truck detection (low confidence: {conf:.2f})")
            continue

        cls_id = int(box.cls[0])
        if truck_classes[cls_id] != "truck":
            print(f"Skipping non-truck class: {truck_classes[cls_id]}")
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        bbox = (x1, y1, x2, y2)
        print(f"\nTruck candidate:")
        print(f"  Bounding Box: ({x1}, {y1}) to ({x2}, {y2})")
        print(f"  Confidence: {conf:.2%}")
        print(f"  Truck Region Size: {x2 - x1}x{y2 - y1} pixels")

        truck_valid, truck_reason, truck_quality = validate_truck_view(frame.shape, bbox)
        if not truck_valid:
            print(f"  Warning: {truck_reason}")
            detections.append({
                "bbox": bbox,
                "confidence": conf,
                "state": "UNKNOWN",
                "quality": "low",
                "fill": None,
                "display_fill": "UNKNOWN",
                "box_pixels": 0,
                "content_pixels": 0,
                "note": truck_reason,
            })
            continue

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 3)

        truck_crop = annotated[y1:y2, x1:x2]
        if truck_crop.size == 0:
            detections.append({
                "bbox": bbox,
                "confidence": conf,
                "state": "UNKNOWN",
                "quality": "low",
                "fill": None,
                "display_fill": "UNKNOWN",
                "box_pixels": 0,
                "content_pixels": 0,
                "note": "Empty truck crop",
            })
            continue

        print(f"  Cropped Truck Size: {truck_crop.shape[0]}x{truck_crop.shape[1]} pixels")
        seg_result = size_model(truck_crop, device=device)[0]

        truck_box_mask = None
        content_mask = None
        if seg_result.masks is not None:
            masks = seg_result.masks.data.cpu().numpy()
            classes = seg_result.boxes.cls.cpu().numpy()
            print(f"  Found {len(masks)} segmentation masks")
            for i, cls in enumerate(classes):
                class_name = size_classes[int(cls)]
                print(f"    Mask {i}: Class '{class_name}'")
                if class_name in {"Box", "box", "truck_box"}:
                    truck_box_mask = masks[i]
                    print("      -> Selected as Truck Box mask")
                elif class_name in {"content", "Content"}:
                    content_mask = masks[i]
                    print("      -> Selected as Content mask")
        else:
            print("  No segmentation masks found!")

        overlay = truck_crop.copy()
        truck_bbox_pixels = truck_crop.shape[0] * truck_crop.shape[1]

        if truck_box_mask is None:
            detections.append({
                "bbox": bbox,
                "confidence": conf,
                "state": "UNKNOWN",
                "quality": "low",
                "fill": None,
                "display_fill": "UNKNOWN",
                "box_pixels": 0,
                "content_pixels": 0,
                "note": "No truck box mask found",
            })
            continue

        box_mask_resized = resize_mask(truck_box_mask, truck_crop.shape)
        box_pixels = int(np.sum(box_mask_resized))
        box_valid, box_reason, box_quality = validate_box_mask(box_pixels, truck_bbox_pixels)
        overlay[box_mask_resized] = (255, 0, 0)

        if not box_valid:
            truck_crop[:] = cv2.addWeighted(overlay, 0.4, truck_crop, 0.6, 0)
            detections.append({
                "bbox": bbox,
                "confidence": conf,
                "state": "UNKNOWN",
                "quality": "low",
                "fill": None,
                "display_fill": "UNKNOWN",
                "box_pixels": box_pixels,
                "content_pixels": 0,
                "note": box_reason,
            })
            continue

        if content_mask is None:
            truck_crop[:] = cv2.addWeighted(overlay, 0.4, truck_crop, 0.6, 0)
            quality = "high" if truck_quality == "high" and box_quality == "high" else "medium"
            detections.append({
                "bbox": bbox,
                "confidence": conf,
                "state": "EMPTY",
                "quality": quality,
                "fill": 0.0,
                "display_fill": "0%",
                "box_pixels": box_pixels,
                "content_pixels": 0,
                "note": "No content mask found",
            })
            continue

        content_mask_resized = resize_mask(content_mask, truck_crop.shape)
        fill_result = estimate_fill_from_masks(box_mask_resized, content_mask_resized)
        fill_percentage, overlap_pixels, _, overlap_ratio, _, content_quality, fill_reason = fill_result

        if fill_percentage is None:
            overlay[content_mask_resized] = (0, 0, 255)
            truck_crop[:] = cv2.addWeighted(overlay, 0.4, truck_crop, 0.6, 0)
            detections.append({
                "bbox": bbox,
                "confidence": conf,
                "state": "UNKNOWN",
                "quality": "low",
                "fill": None,
                "display_fill": "UNKNOWN",
                "box_pixels": box_pixels,
                "content_pixels": overlap_pixels,
                "note": f"{fill_reason} ({overlap_ratio:.1%} overlap)",
            })
            continue

        content_inside_box = content_mask_resized & box_mask_resized
        if content_quality == "high":
            overlay[content_inside_box] = (0, 255, 0)
            quality = "high" if truck_quality == "high" and box_quality == "high" else "medium"
        else:
            overlay[content_inside_box] = (0, 255, 255)
            quality = "medium"

        truck_crop[:] = cv2.addWeighted(overlay, 0.4, truck_crop, 0.6, 0)
        display_fill = f"{int(round(fill_percentage / 10) * 10)}%"
        detections.append({
            "bbox": bbox,
            "confidence": conf,
            "state": "FILL",
            "quality": quality,
            "fill": fill_percentage,
            "display_fill": display_fill,
            "box_pixels": box_pixels,
            "content_pixels": overlap_pixels,
            "note": fill_reason,
        })

    return annotated, detections


def create_track(track_id, detection, frame_index):
    return {
        "track_id": track_id,
        "last_bbox": detection["bbox"],
        "last_seen_frame": frame_index,
        "missed_frames": 0,
        "high_quality_fills": [],
        "medium_quality_fills": [],
        "all_valid_fills": [],
        "empty_evidence_count": 0,
        "invalid_count": 0,
        "best_frame_fill": None,
        "best_frame_quality": "low",
        "best_frame_index": frame_index,
        "latest_display_fill": detection["display_fill"],
        "latest_state": detection["state"],
        "latest_note": detection["note"],
        "latest_confidence": detection["confidence"],
        "first_seen_frame": frame_index,
        "finalized": False,
        "final_result": None,
    }


def quality_rank(quality):
    if quality == "high":
        return 3
    if quality == "medium":
        return 2
    return 1


def update_track(track, detection, frame_index):
    track["last_bbox"] = detection["bbox"]
    track["last_seen_frame"] = frame_index
    track["missed_frames"] = 0
    track["latest_display_fill"] = detection["display_fill"]
    track["latest_state"] = detection["state"]
    track["latest_note"] = detection["note"]
    track["latest_confidence"] = detection["confidence"]

    if detection["state"] == "FILL" and detection["fill"] is not None:
        track["all_valid_fills"].append(detection["fill"])
        if detection["quality"] == "high":
            track["high_quality_fills"].append(detection["fill"])
        else:
            track["medium_quality_fills"].append(detection["fill"])

        if (
            track["best_frame_fill"] is None or
            quality_rank(detection["quality"]) > quality_rank(track["best_frame_quality"])
        ):
            track["best_frame_fill"] = detection["fill"]
            track["best_frame_quality"] = detection["quality"]
            track["best_frame_index"] = frame_index

    elif detection["state"] == "EMPTY":
        track["empty_evidence_count"] += 1
    else:
        track["invalid_count"] += 1


def match_detections_to_tracks(active_tracks, detections):
    matches = []
    unmatched_detection_indices = set(range(len(detections)))
    track_ids = list(active_tracks.keys())
    unmatched_track_ids = set(track_ids)

    candidate_pairs = []
    for track_id in track_ids:
        track_box = active_tracks[track_id]["last_bbox"]
        for det_index, detection in enumerate(detections):
            iou = compute_iou(track_box, detection["bbox"])
            if iou >= TRACK_IOU_THRESHOLD:
                candidate_pairs.append((iou, track_id, det_index))

    candidate_pairs.sort(reverse=True)
    for iou, track_id, det_index in candidate_pairs:
        if track_id in unmatched_track_ids and det_index in unmatched_detection_indices:
            matches.append((track_id, det_index))
            unmatched_track_ids.remove(track_id)
            unmatched_detection_indices.remove(det_index)

    return matches, unmatched_track_ids, unmatched_detection_indices


def finalize_track(track):
    if len(track["high_quality_fills"]) >= MIN_HIGH_QUALITY_FILL_FRAMES:
        final_fill = statistics.median(track["high_quality_fills"])
        final_state = "FINAL_FILL"
        confidence = "HIGH"
    elif len(track["all_valid_fills"]) >= MIN_VALID_FILL_FRAMES:
        final_fill = statistics.median(track["all_valid_fills"])
        final_state = "FINAL_FILL"
        confidence = "MEDIUM"
    elif track["best_frame_fill"] is not None:
        final_fill = track["best_frame_fill"]
        final_state = "FINAL_FILL"
        confidence = "LOW" if track["best_frame_quality"] == "medium" else "MEDIUM"
    elif track["empty_evidence_count"] >= MIN_EMPTY_EVIDENCE_FRAMES:
        final_fill = 0.0
        final_state = "FINAL_EMPTY"
        confidence = "MEDIUM"
    else:
        final_fill = None
        final_state = "UNKNOWN"
        confidence = "LOW"

    track["finalized"] = True
    track["final_result"] = {
        "track_id": track["track_id"],
        "state": final_state,
        "fill": final_fill,
        "confidence": confidence,
        "frames_seen": track["last_seen_frame"] - track["first_seen_frame"] + 1,
        "first_seen_frame": track["first_seen_frame"],
        "last_seen_frame": track["last_seen_frame"],
        "high_quality_fill_frames": len(track["high_quality_fills"]),
        "valid_fill_frames": len(track["all_valid_fills"]),
        "empty_evidence_frames": track["empty_evidence_count"],
    }
    return track["final_result"]


def build_video_summary_lines(source_label, active_tracks, finalized_results, latest_finalized):
    lines = [
        (f"Source: {source_label}", (40, 40, 40), 0.7),
        (f"Active tracks: {len(active_tracks)}", (40, 40, 40), 0.9),
        (f"Finalized trucks: {len(finalized_results)}", (40, 40, 40), 0.9),
    ]

    if active_tracks:
        best_active = sorted(active_tracks.values(), key=lambda t: (t["last_seen_frame"], quality_rank(t["best_frame_quality"])), reverse=True)[0]
        lines.append((f"Tracking truck #{best_active['track_id']}", (255, 165, 0), 1.0))
        lines.append((f"Temp fill: {best_active['latest_display_fill']}", (255, 165, 0), 1.0))
        lines.append((best_active["latest_note"], (80, 80, 80), 0.7))

    if latest_finalized is not None:
        color, state_label = status_style(latest_finalized["state"])
        quality_color, quality_label = quality_style(latest_finalized["confidence"].lower())
        fill_text = "UNKNOWN" if latest_finalized["fill"] is None else f"{int(round(latest_finalized['fill'] / 10) * 10)}%"
        lines.append((f"Final truck #{latest_finalized['track_id']}", color, 1.0))
        lines.append((f"Result: {fill_text} ({state_label})", color, 1.0))
        lines.append((f"Confidence: {quality_label}", quality_color, 0.9))

    return lines


def overlay_track_labels(frame, active_tracks):
    for track in active_tracks.values():
        x1, y1, x2, y2 = track["last_bbox"]
        label = f"Truck {track['track_id']}: {track['latest_display_fill']}"
        cv2.putText(frame, label, (x1, max(30, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)


def write_track_summary(summary_path, finalized_results):
    lines = []
    if not finalized_results:
        lines.append("No trucks finalized.")
    else:
        for result in finalized_results:
            fill_text = "UNKNOWN" if result["fill"] is None else f"{int(round(result['fill'] / 10) * 10)}%"
            lines.append(f"Truck {result['track_id']}")
            lines.append(f"  State: {result['state']}")
            lines.append(f"  Final fill: {fill_text}")
            lines.append(f"  Confidence: {result['confidence']}")
            lines.append(f"  Frames seen: {result['frames_seen']}")
            lines.append(f"  First frame: {result['first_seen_frame']}")
            lines.append(f"  Last frame: {result['last_seen_frame']}")
            lines.append(f"  High-quality fill frames: {result['high_quality_fill_frames']}")
            lines.append(f"  Valid fill frames: {result['valid_fill_frames']}")
            lines.append(f"  Empty evidence frames: {result['empty_evidence_frames']}")
            lines.append("")

    summary_path.write_text("\n".join(lines), encoding="utf-8")


def process_image(image_path, output_path, truck_model, size_model, device, truck_classes, size_classes, wait_for_key):
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Error: Could not load image from {image_path}")
        return False

    print("\n" + "=" * 50)
    print(f"Processing Image: {image_path.name}")
    print("=" * 50)

    annotated_frame, detections = detect_trucks_in_frame(
        frame,
        truck_model,
        size_model,
        device,
        truck_classes,
        size_classes,
    )
    best_detection = detections[0] if detections else None
    summary_lines = build_image_summary_lines(image_path.name, best_detection)

    result_frame = make_result_panel(annotated_frame, summary_lines)
    display_frame = fit_for_display(result_frame, DISPLAY_WIDTH, DISPLAY_HEIGHT)
    cv2.imwrite(str(output_path), result_frame)
    print(f"\nResult saved to: {output_path}")

    if wait_for_key:
        cv2.imshow("Truck Fill Estimation - Result", display_frame)
        print("Press any key for next image, or ESC to stop...")
        key = cv2.waitKey(0) & 0xFF
        return key != 27
    return True


def process_video(video_path, output_path, truck_model, size_model, device, truck_classes, size_classes, results_dir):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width + PANEL_WIDTH, frame_height),
    )

    active_tracks = {}
    finalized_results = []
    next_track_id = 1
    latest_finalized = None

    frame_index = 0
    while True:
        success, frame = capture.read()
        if not success:
            break

        frame_index += 1
        print("\n" + "=" * 50)
        print(f"Processing frame {frame_index}")
        print("=" * 50)

        annotated_frame, detections = detect_trucks_in_frame(
            frame,
            truck_model,
            size_model,
            device,
            truck_classes,
            size_classes,
        )

        matches, unmatched_track_ids, unmatched_detection_indices = match_detections_to_tracks(active_tracks, detections)

        for track_id, det_index in matches:
            update_track(active_tracks[track_id], detections[det_index], frame_index)

        for det_index in unmatched_detection_indices:
            active_tracks[next_track_id] = create_track(next_track_id, detections[det_index], frame_index)
            update_track(active_tracks[next_track_id], detections[det_index], frame_index)
            next_track_id += 1

        tracks_to_finalize = []
        for track_id, track in active_tracks.items():
            if track["last_seen_frame"] != frame_index:
                track["missed_frames"] += 1
                if track["missed_frames"] > TRACK_MAX_MISSED_FRAMES:
                    tracks_to_finalize.append(track_id)

        for track_id in tracks_to_finalize:
            latest_finalized = finalize_track(active_tracks[track_id])
            finalized_results.append(latest_finalized)
            del active_tracks[track_id]

        overlay_track_labels(annotated_frame, active_tracks)
        summary_lines = build_video_summary_lines(video_path.name, active_tracks, finalized_results, latest_finalized)
        result_frame = make_result_panel(annotated_frame, summary_lines, title="Video Summary")
        writer.write(result_frame)

    for track_id in list(active_tracks.keys()):
        latest_finalized = finalize_track(active_tracks[track_id])
        finalized_results.append(latest_finalized)
        del active_tracks[track_id]

    capture.release()
    writer.release()

    summary_path = results_dir / f"{video_path.stem}_summary.txt"
    write_track_summary(summary_path, finalized_results)
    print(f"\nVideo result saved to: {output_path}")
    print(f"Truck summary saved to: {summary_path}")


parser = argparse.ArgumentParser(description="Estimate truck fill level from an image, a folder of images, or a video.")
parser.add_argument("--input", required=True, help="Path to an input image, a folder of images, or a video.")
parser.add_argument("--output-dir", default="results", help="Directory to save output images or videos.")
args = parser.parse_args()

truck_model = YOLO(r"Yolo-wight/truck.pt")
size_model = YOLO(r"Yolo-wight/size.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

truck_classes = truck_model.names
size_classes = size_model.names
print("Truck detection classes:", truck_classes)
print("Segmentation classes:", size_classes)

input_path = Path(args.input)
results_dir = Path(args.output_dir)
results_dir.mkdir(exist_ok=True)

if input_path.is_file() and is_video_file(input_path):
    output_path = results_dir / f"{input_path.stem}_result.mp4"
    process_video(
        input_path,
        output_path,
        truck_model,
        size_model,
        device,
        truck_classes,
        size_classes,
        results_dir,
    )
else:
    input_images = collect_image_paths(args.input)
    if not input_images:
        print(f"Error: Could not find any valid images in {args.input}")
        raise SystemExit(1)

    wait_for_key = len(input_images) == 1
    for index, image_path in enumerate(input_images, start=1):
        print(f"\n[{index}/{len(input_images)}] Starting {image_path.name}")
        output_path = results_dir / f"{image_path.stem}_result.jpg"
        should_continue = process_image(
            image_path,
            output_path,
            truck_model,
            size_model,
            device,
            truck_classes,
            size_classes,
            wait_for_key,
        )
        if not should_continue:
            break

cv2.destroyAllWindows()
