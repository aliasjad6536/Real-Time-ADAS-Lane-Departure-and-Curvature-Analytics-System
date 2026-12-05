import os
import time
from datetime import datetime
import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string
from generate_lanes import generate_highway_lane_video

app = Flask(__name__)
os.makedirs("logs", exist_ok=True)

# Prefer real Kaggle dashcam video if prepared; fallback to synthetic video
DEFAULT_VIDEO = "lane_real.mp4" if os.path.exists("lane_real.mp4") else "lane_demo.mp4"
VIDEO_SOURCE = os.environ.get("VIDEO_SOURCE", DEFAULT_VIDEO)
if VIDEO_SOURCE == "lane_demo.mp4" and not os.path.exists(VIDEO_SOURCE):
    generate_highway_lane_video(VIDEO_SOURCE)

# Calibrated Perspective Coordinates for Real Dashcam (800x450 -> 300x400 Bird's-Eye View)
BEV_W, BEV_H = 300, 400
SRC_PTS = np.float32([
    [345, 285],  # Top-Left near horizon
    [462, 285],  # Top-Right near horizon
    [710, 422],  # Bottom-Right above car hood
    [125, 422]   # Bottom-Left above car hood
])
DST_PTS = np.float32([
    [65, 0],
    [235, 0],
    [235, BEV_H],
    [65, BEV_H]
])

M_PERSP = cv2.getPerspectiveTransform(SRC_PTS, DST_PTS)
M_INV = cv2.getPerspectiveTransform(DST_PTS, SRC_PTS)

# Real-world highway calibration (3.7m standard US/EU lane width, 28m lookahead)
XM_PER_PIX = 3.7 / 170.0
YM_PER_PIX = 28.0 / float(BEV_H)
DEPARTURE_THRESHOLD_M = 0.42

adas_stats = {
    "status": "CENTERED",
    "lateral_offset": 0.0,
    "curve_radius": 9999,
    "steering_hint": "KEEP STRAIGHT",
    "departure_events": 0,
    "source": os.path.basename(VIDEO_SOURCE)
}


def extract_lane_binary_mask(frame):
    """Combines HLS White, HSV Yellow, and Sobel-X gradient thresholds for real road shadows."""
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    l_channel = hls[:, :, 1]

    # 1. White lane lines (high HLS lightness)
    white_mask = cv2.inRange(hls, np.array([0, 200, 0]), np.array([180, 255, 255]))

    # 2. Yellow lane lines (HSV hue 15-35 + high saturation)
    yellow_mask = cv2.inRange(hsv, np.array([15, 80, 100]), np.array([35, 255, 255]))

    # 3. Sobel-X gradient on lightness channel (catches lane edges inside tree/bridge shadows)
    sobelx = np.abs(cv2.Sobel(l_channel, cv2.CV_64F, 1, 0, ksize=3))
    max_sobel = np.max(sobelx)
    scaled_sobel = np.uint8(255 * sobelx / max_sobel) if max_sobel > 0 else np.zeros_like(l_channel)
    sobel_mask = cv2.inRange(scaled_sobel, 35, 255)

    combined = cv2.bitwise_or(white_mask, yellow_mask)
    combined = cv2.bitwise_or(combined, sobel_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    return combined


def fit_sliding_window_lanes(warped_mask, prev_left_fit, prev_right_fit):
    """Finds histogram base peaks and fits smoothed 2nd-order polynomials via 9 sliding windows."""
    histogram = np.sum(warped_mask[BEV_H // 2:, :], axis=0)
    midpoint = BEV_W // 2
    leftx_base = int(np.argmax(histogram[:midpoint]))
    rightx_base = int(np.argmax(histogram[midpoint:]) + midpoint)

    nwindows = 9
    window_height = BEV_H // nwindows
    margin = 36
    minpix = 30

    nonzero = warped_mask.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    leftx_current = leftx_base
    rightx_current = rightx_base

    left_lane_inds = []
    right_lane_inds = []

    bev_vis = cv2.cvtColor(warped_mask, cv2.COLOR_GRAY2BGR)

    for window in range(nwindows):
        win_y_low = BEV_H - (window + 1) * window_height
        win_y_high = BEV_H - window * window_height

        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin

        cv2.rectangle(bev_vis, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 1)
        cv2.rectangle(bev_vis, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (0, 255, 0), 1)

        good_left_inds = (
            (nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
            (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)
        ).nonzero()[0]
        good_right_inds = (
            (nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
            (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)
        ).nonzero()[0]

        left_lane_inds.append(good_left_inds)
        right_lane_inds.append(good_right_inds)

        if len(good_left_inds) > minpix:
            leftx_current = int(np.mean(nonzerox[good_left_inds]))
        if len(good_right_inds) > minpix:
            rightx_current = int(np.mean(nonzerox[good_right_inds]))

    left_lane_inds = np.concatenate(left_lane_inds)
    right_lane_inds = np.concatenate(right_lane_inds)

    leftx, lefty = nonzerox[left_lane_inds], nonzeroy[left_lane_inds]
    rightx, righty = nonzerox[right_lane_inds], nonzeroy[right_lane_inds]

    # Fit 2nd-order polynomials with exponential moving average smoothing across dashed gaps
    if len(leftx) >= 75:
        raw_left = np.polyfit(lefty, leftx, 2)
        left_fit = (0.72 * raw_left + 0.28 * prev_left_fit) if prev_left_fit is not None else raw_left
    else:
        left_fit = prev_left_fit if prev_left_fit is not None else np.array([0.0, 0.0, 65.0])

    if len(rightx) >= 75:
        raw_right = np.polyfit(righty, rightx, 2)
        right_fit = (0.72 * raw_right + 0.28 * prev_right_fit) if prev_right_fit is not None else raw_right
    else:
        right_fit = prev_right_fit if prev_right_fit is not None else np.array([0.0, 0.0, 235.0])

    ploty = np.linspace(0, BEV_H - 1, BEV_H)
    left_fitx = left_fit[0] * ploty ** 2 + left_fit[1] * ploty + left_fit[2]
    right_fitx = right_fit[0] * ploty ** 2 + right_fit[1] * ploty + right_fit[2]

    pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))], dtype=np.int32)
    pts_right = np.array([np.transpose(np.vstack([right_fitx, ploty]))], dtype=np.int32)
    cv2.polylines(bev_vis, pts_left, False, (0, 215, 255), 3)
    cv2.polylines(bev_vis, pts_right, False, (56, 189, 248), 3)

    return left_fit, right_fit, left_fitx, right_fitx, ploty, bev_vis


def generate_frames():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_video = cv2.VideoWriter("logs/adas_real_showcase.mp4", fourcc, fps, (800, 450))
    recording_done = False
    snapshot_saved = False
    frame_idx = 0

    prev_left_fit = None
    prev_right_fit = None
    in_departure_state = False

    while True:
        ret, frame = cap.read()
        if not ret:
            if not recording_done:
                out_video.release()
                recording_done = True
                print("[INFO] Real ADAS showcase video saved: logs/adas_real_showcase.mp4", flush=True)

            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            prev_left_fit = None
            prev_right_fit = None
            in_departure_state = False
            frame_idx = 0
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.5)
                continue

        frame = cv2.resize(frame, (800, 450))
        frame_idx += 1

        # 1. HLS + HSV + Sobel-X Lane Segmentation & Bird's-Eye Perspective Warp
        lane_mask = extract_lane_binary_mask(frame)
        warped_mask = cv2.warpPerspective(lane_mask, M_PERSP, (BEV_W, BEV_H))

        # 2. Sliding-Window Quadratic Polynomial Fitting
        left_fit, right_fit, left_fitx, right_fitx, ploty, bev_vis = fit_sliding_window_lanes(
            warped_mask, prev_left_fit, prev_right_fit
        )
        prev_left_fit = left_fit
        prev_right_fit = right_fit

        # 3. Compute Lateral Center Offset (m) & Radius of Curvature (m)
        y_eval = BEV_H - 10
        left_x_bot = left_fit[0] * y_eval ** 2 + left_fit[1] * y_eval + left_fit[2]
        right_x_bot = right_fit[0] * y_eval ** 2 + right_fit[1] * y_eval + right_fit[2]
        lane_center_px = (left_x_bot + right_x_bot) / 2.0
        vehicle_center_px = BEV_W / 2.0

        offset_m = round((vehicle_center_px - lane_center_px) * XM_PER_PIX, 2)

        left_fit_cr = np.polyfit(ploty * YM_PER_PIX, left_fitx * XM_PER_PIX, 2)
        right_fit_cr = np.polyfit(ploty * YM_PER_PIX, right_fitx * XM_PER_PIX, 2)
        y_eval_m = y_eval * YM_PER_PIX
        left_curverad = ((1 + (2 * left_fit_cr[0] * y_eval_m + left_fit_cr[1]) ** 2) ** 1.5) / max(1e-5, abs(2 * left_fit_cr[0]))
        right_curverad = ((1 + (2 * right_fit_cr[0] * y_eval_m + right_fit_cr[1]) ** 2) ** 1.5) / max(1e-5, abs(2 * right_fit_cr[0]))
        avg_curve_rad = int(min(9999, (left_curverad + right_curverad) / 2.0))

        # 4. Lane Departure Warning (LDW) & Steering Guidance Logic
        is_departing = abs(offset_m) > DEPARTURE_THRESHOLD_M
        if is_departing:
            direction = "LEFT" if offset_m < 0 else "RIGHT"
            adas_stats["status"] = f"DEPARTURE ({direction})"
            adas_stats["steering_hint"] = f"STEER {'RIGHT ->' if offset_m < 0 else '<- LEFT'}"
            if not in_departure_state:
                in_departure_state = True
                adas_stats["departure_events"] += 1
        else:
            in_departure_state = False
            adas_stats["status"] = "CENTERED"
            if avg_curve_rad < 1200:
                curve_dir = "CURVE RIGHT" if (left_fit[0] + right_fit[0]) > 0 else "CURVE LEFT"
                adas_stats["steering_hint"] = curve_dir
            else:
                adas_stats["steering_hint"] = "KEEP STRAIGHT"

        adas_stats["lateral_offset"] = offset_m
        adas_stats["curve_radius"] = avg_curve_rad

        # 5. Project Drivable Corridor Back onto Forward Driver View
        warp_zero = np.zeros((BEV_H, BEV_W, 3), dtype=np.uint8)
        pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
        pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
        pts_poly = np.hstack((pts_left, pts_right)).astype(np.int32)

        corridor_color = (0, 0, 235) if is_departing else (0, 210, 90)
        cv2.fillPoly(warp_zero, [pts_poly], corridor_color)
        unwarped_overlay = cv2.warpPerspective(warp_zero, M_INV, (800, 450))
        frame = cv2.addWeighted(frame, 1.0, unwarped_overlay, 0.35, 0)

        # 6. Probabilistic Hough Lines Overlay on Canny Lane Edges
        edges = cv2.Canny(lane_mask, 50, 150)
        hough_roi = np.zeros_like(edges)
        cv2.fillPoly(hough_roi, [SRC_PTS.astype(np.int32)], 255)
        masked_edges = cv2.bitwise_and(edges, hough_roi)
        lines = cv2.HoughLinesP(masked_edges, rho=2, theta=np.pi / 180, threshold=35, minLineLength=28, maxLineGap=40)
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = [int(v) for v in line.reshape(-1)]
                cv2.line(frame, (x1, y1), (x2, y2), (255, 220, 0), 2)

        # Vehicle Center Reference Marker
        cv2.line(frame, (400, 405), (400, 432), (56, 189, 248), 3)
        cv2.putText(frame, f"Offset: {offset_m:+.2f}m", (345, 396),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        if is_departing:
            cv2.rectangle(frame, (140, 35), (585, 82), (0, 0, 220), -1)
            cv2.putText(frame, f"LANE DEPARTURE WARNING! ({adas_stats['steering_hint']})",
                        (155, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(f"logs/real_ldw_{ts}.jpg", frame)

        # Save clean showcase screenshot around frame 75 (mid-curve on real highway)
        if not snapshot_saved and frame_idx == 75:
            cv2.imwrite("logs/real_lane_snapshot.jpg", frame)
            snapshot_saved = True
            print("[INFO] Real ADAS detection snapshot saved: logs/real_lane_snapshot.jpg", flush=True)

        # 7. Picture-in-Picture Bird's-Eye View (Top-Right)
        pip_bev = cv2.resize(bev_vis, (150, 180))
        cv2.rectangle(pip_bev, (0, 0), (149, 179), (56, 189, 248), 2)
        cv2.putText(pip_bev, "BIRD'S-EYE FIT", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (56, 189, 248), 1)
        frame[12:192, 638:788] = pip_bev

        # Bottom ADAS Telemetry Bar
        cv2.rectangle(frame, (0, 418), (800, 450), (15, 23, 42), -1)
        hud = (f"STATUS: {adas_stats['status']}  |  OFFSET: {offset_m:+.2f} m  |  "
               f"CURVE RADIUS: {avg_curve_rad} m  |  GUIDANCE: {adas_stats['steering_hint']}")
        cv2.putText(frame, hud, (14, 439), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (248, 250, 252), 1)

        if not recording_done:
            out_video.write(frame)

        ret, buffer = cv2.imencode(".jpg", frame)
        if ret:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

        time.sleep(0.04)


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>ADAS Lane Departure & Curvature Telemetry</title>
    <style>
        body { background-color: #0b1120; color: #f8fafc; font-family: 'Segoe UI', Arial, sans-serif; text-align: center; margin: 0; padding: 20px; }
        h1 { color: #38bdf8; margin-bottom: 4px; }
        .subtitle { color: #94a3b8; font-size: 14px; margin-bottom: 18px; }
        .kpi-row { display: flex; justify-content: center; gap: 14px; flex-wrap: wrap; margin-bottom: 18px; }
        .kpi-card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px 20px; min-width: 135px; }
        .kpi-label { font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; }
        .kpi-value { font-size: 22px; font-weight: bold; margin-top: 4px; }
        .green { color: #22c55e; }
        .red { color: #ef4444; }
        .blue { color: #38bdf8; }
        .amber { color: #f59e0b; }
        .video-box { border: 3px solid #334155; border-radius: 12px; display: inline-block; overflow: hidden; box-shadow: 0 12px 30px rgba(0,0,0,0.6); }
    </style>
</head>
<body>
    <h1>Real-Time ADAS Lane Departure & Curvature Analytics</h1>
    <div class="subtitle">HLS/HSV + Sobel-X Filtering • Bird's-Eye Perspective Warp • Sliding-Window Polynomial Fit • HoughLinesP</div>

    <div class="kpi-row">
        <div class="kpi-card"><div class="kpi-label">Lane Status</div><div class="kpi-value green" id="status">CENTERED</div></div>
        <div class="kpi-card"><div class="kpi-label">Lateral Offset</div><div class="kpi-value blue" id="offset">0.00 m</div></div>
        <div class="kpi-card"><div class="kpi-label">Curve Radius</div><div class="kpi-value amber" id="radius">9999 m</div></div>
        <div class="kpi-card"><div class="kpi-label">Steering Guidance</div><div class="kpi-value blue" id="guidance">KEEP STRAIGHT</div></div>
        <div class="kpi-card"><div class="kpi-label">Departure Alerts</div><div class="kpi-value red" id="alerts">0</div></div>
    </div>

    <div class="video-box">
        <img src="{{ url_for('video_feed') }}" width="800" height="450" alt="Live ADAS Lane Stream">
    </div>

    <script>
        setInterval(async () => {
            try {
                const res = await fetch('/stats');
                const d = await res.json();
                const statusEl = document.getElementById('status');
                statusEl.innerText = d.status;
                statusEl.className = 'kpi-value ' + (d.status.includes('DEPARTURE') ? 'red' : 'green');
                document.getElementById('offset').innerText = (d.lateral_offset >= 0 ? '+' : '') + d.lateral_offset.toFixed(2) + ' m';
                document.getElementById('radius').innerText = d.curve_radius + ' m';
                document.getElementById('guidance').innerText = d.steering_hint;
                document.getElementById('alerts').innerText = d.departure_events;
            } catch (e) {}
        }, 400);
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/stats")
def stats():
    return jsonify(adas_stats)


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)