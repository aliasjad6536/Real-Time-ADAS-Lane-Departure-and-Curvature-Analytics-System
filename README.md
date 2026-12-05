# Real-Time ADAS Lane Departure & Curvature Analytics System

A containerized Advanced Driver Assistance System (ADAS) perception pipeline built with **OpenCV**, **Flask**, and **Docker**. It extracts white and yellow highway lane markings in HLS/HSV color spaces, warps the road into a top-down Bird's-Eye View (BEV), fits 2nd-order lane polynomials via sliding-window search, and computes real-time lateral offset (`m`), curvature radius (`m`), and Lane Departure Warnings (`LDW`).

---

## System Architecture & Processing Workflow

```mermaid
flowchart TD
    A[Forward Dashcam Stream<br/>800x450 @ 25 FPS] --> B[Dual Color Segmentation<br/>HLS White + HSV Yellow Masks]
    B --> C[Perspective Bird's-Eye Warp<br/>cv2.getPerspectiveTransform -> 300x400]
    C --> D[Bottom-Half Histogram Peaks<br/>Left & Right Lane Base Detection]
    D --> E[9-Window Sliding Search & Polyfit<br/>x = ay^2 + by + c]
    
    E --> F[Real-World Calibration<br/>3.7m Lane Width / 25m Lookahead]
    F --> G[Lateral Offset & Curve Radius<br/>offset_m & R_curve]
    
    G --> H{abs(offset_m) > 0.42 m?}
    H -->|Yes| I[Trigger LANE DEPARTURE WARNING<br/>Red Corridor + Save Snapshot to logs/]
    H -->|No| J[Green Drivable Corridor Overlay<br/>Inverse Warp M_inv + HoughLinesP]
    
    I & J --> K[Live Flask ADAS Cockpit & PiP BEV<br/>Port 7860 + MP4 Showcase Export]
```

---

## Technical Pipeline Breakdown

1. **HLS & HSV Dual-Color Lane Filtering:** Isolates white dashed markings via HLS Lightness (`L >= 195`) and solid yellow shoulder lines via HSV Hue (`15–35`) and Saturation (`S >= 85`).
2. **Perspective Bird's-Eye Warping (`BEV`):** Maps the trapezoidal road ROI (`800×450`) into a `300×400` orthographic top-down view using `cv2.getPerspectiveTransform()` and `cv2.warpPerspective()`.
3. **Sliding-Window Quadratic Polynomial Fitting:** Detects left and right lane bases via bottom-half pixel histograms, tracks lane curvature upward through 9 sliding windows, and fits 2nd-order polynomials ($x = ay^2 + by + c$) with temporal fallback across dashed gaps.
4. **Hough Heading Overlay & Lane Departure Warning (`LDW`):** Overlays `cv2.HoughLinesP` heading segments and inverse-warped drivable corridors onto the driver view, triggering visual alerts and saving `.jpg` evidence snapshots to `logs/` when lateral drift exceeds `0.42 m`.

---

## Quick Start (Docker)

```bash
git clone [https://github.com/aliasjad6536/ADAS-Lane-Departure-Curvature-Analytics.git](https://github.com/aliasjad6536/ADAS-Lane-Departure-Curvature-Analytics.git)
cd ADAS-Lane-Departure-Curvature-Analytics
docker build -t adas-lane-analytics .
docker run -p 7860:7860 -v "${PWD}/logs:/app/logs" adas-lane-analytics
```

Open `http://localhost:7860` in your browser to view the live ADAS telemetry dashboard, Bird's-Eye PiP window, and real-time lane departure alerts.