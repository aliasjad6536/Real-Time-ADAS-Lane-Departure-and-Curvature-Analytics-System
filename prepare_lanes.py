import os
import glob
import cv2

# Load Kaggle API token from ~/.kaggle/access_token
token_file = os.path.expanduser("~/.kaggle/access_token")
if os.path.exists(token_file) and "KAGGLE_API_TOKEN" not in os.environ:
    with open(token_file, "r", encoding="utf-8") as f:
        os.environ["KAGGLE_API_TOKEN"] = f.read().strip()

import kagglehub


def prepare_real_dashcam_video(
    dataset_slug="dpamgautam/video-file-for-lane-detection-project",
    output_path="lane_real.mp4",
    max_seconds=16
):
    """Fetches real highway dashcam footage via kagglehub and prepares an 800x450 clip."""
    dataset_path = kagglehub.dataset_download(dataset_slug)
    print("[INFO] Kaggle Dashcam dataset cached at:", dataset_path)

    video_files = (
        glob.glob(os.path.join(dataset_path, "**", "*.mp4"), recursive=True)
        + glob.glob(os.path.join(dataset_path, "**", "*.avi"), recursive=True)
        + glob.glob(os.path.join(dataset_path, "**", "*.mov"), recursive=True)
    )

    if not video_files:
        raise FileNotFoundError(f"No video files found in {dataset_path}")

    # Prefer 'project_video.mp4' (clean highway curves + shadows) if present
    chosen_video = sorted(video_files)[0]
    for vf in video_files:
        if "project_video" in os.path.basename(vf).lower():
            chosen_video = vf
            break

    print(f"[INFO] Selected real dashcam source: {os.path.basename(chosen_video)}")

    cap = cv2.VideoCapture(chosen_video)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0:
        src_fps = 25.0

    width, height = 800, 450
    target_fps = 25.0
    max_frames = int(max_seconds * target_fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, target_fps, (width, height))

    written = 0
    while written < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        resized = cv2.resize(frame, (width, height))
        writer.write(resized)
        written += 1

    cap.release()
    writer.release()
    print(f"[INFO] Real highway video ready: {output_path} ({written} frames @ {target_fps} FPS)")


if __name__ == "__main__":
    prepare_real_dashcam_video()