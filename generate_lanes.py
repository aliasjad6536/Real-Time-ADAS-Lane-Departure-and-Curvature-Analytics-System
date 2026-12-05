import math
import cv2
import numpy as np


def generate_highway_lane_video(output_path="lane_demo.mp4"):
    """Generates a 12-second (300 frames @ 25 FPS) dashcam video with curves & lane drift."""
    width, height = 800, 450
    fps = 25
    total_frames = 300
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    y_horizon = 250
    y_bottom = 450
    ys = np.arange(y_horizon, y_bottom, dtype=np.float32)
    # t = 0 at horizon, t = 1 at bottom of frame
    t = (ys - y_horizon) / float(y_bottom - y_horizon)

    for frame_idx in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # 1. Sky & Distant Horizon
        frame[:y_horizon, :] = (210, 175, 135)
        cv2.rectangle(frame, (0, y_horizon - 12), (width, y_horizon), (95, 115, 95), -1)

        # 2. Roadside Terrain Base
        frame[y_horizon:, :] = (48, 82, 52)

        # 3. Dynamic Driving Scenario (Curvature & Lateral Drift)
        if frame_idx < 80:
            # Phase 1: Straight highway cruise (Centered)
            curve_px = 0.0
            drift_px = 0.0
        elif frame_idx < 165:
            # Phase 2: Smooth right curve (Centered)
            progress = math.sin(((frame_idx - 80) / 85.0) * math.pi)
            curve_px = 135.0 * progress
            drift_px = 0.0
        elif frame_idx < 245:
            # Phase 3: Intentional leftward lane departure drift!
            progress = math.sin(((frame_idx - 165) / 80.0) * math.pi)
            curve_px = 25.0 * progress
            drift_px = 92.0 * progress  # Positive road shift = vehicle drifting left
        else:
            # Phase 4: Smooth recovery back to lane center
            curve_px = 0.0
            drift_px = 0.0

        # Compute perspective lane geometry row-by-row
        road_center = 400.0 + curve_px * ((1.0 - t) ** 2) + drift_px * (t ** 1.1)
        half_width = 52.0 + 218.0 * t

        left_x = (road_center - half_width).astype(np.int32)
        right_x = (road_center + half_width).astype(np.int32)

        # 4. Draw Asphalt Road Polygon
        road_pts = np.vstack([
            np.column_stack([left_x - 18, ys.astype(np.int32)]),
            np.column_stack([right_x[::-1] + 18, ys[::-1].astype(np.int32)])
        ])
        cv2.fillPoly(frame, [road_pts], (58, 60, 64))

        # Subtle asphalt grain texture
        rng = np.random.default_rng(frame_idx)
        noise = rng.integers(-6, 7, size=(y_bottom - y_horizon, width, 1), dtype=np.int16)
        roi_asphalt = frame[y_horizon:, :].astype(np.int16)
        frame[y_horizon:, :] = np.clip(roi_asphalt + noise, 0, 255).astype(np.uint8)

        # Re-fill clean road surface with subtle grain only on road
        road_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(road_mask, [road_pts], 255)
        frame[road_mask == 0] = (48, 82, 52)
        frame[:y_horizon, :] = (210, 175, 135)

        # 5. Draw Solid Yellow Left Lane Line & Dashed White Right Lane Line
        dash_phase = (frame_idx * 14) % 70
        for i in range(len(ys) - 1):
            y1, y2 = int(ys[i]), int(ys[i + 1])
            thickness = max(2, int(2 + 6 * t[i]))

            # Solid Yellow Left Line (BGR: 0, 215, 255)
            cv2.line(frame, (int(left_x[i]), y1), (int(left_x[i + 1]), y2), (0, 215, 255), thickness)

            # Animated Dashed White Right Line (BGR: 245, 245, 245)
            scroll_coord = (ys[i] - dash_phase) % 70
            if scroll_coord < 42:
                cv2.line(frame, (int(right_x[i]), y1), (int(right_x[i + 1]), y2), (245, 245, 245), thickness)

        # 6. Vehicle Hood Reference Center Marker
        cv2.line(frame, (400, 432), (400, 450), (56, 189, 248), 3)

        writer.write(frame)

    writer.release()
    print(f"[INFO] Synthetic ADAS highway video generated: {output_path}")


if __name__ == "__main__":
    generate_highway_lane_video()