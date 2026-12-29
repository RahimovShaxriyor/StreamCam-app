# StreamCam App

**StreamCam App** is a Java-based real-time video stream recognition project.  
The application reads a live video stream, displays it in a desktop window, and detects bicycles using a YOLO model exported to ONNX format.

The project is built with:

- Java 17
- Maven
- JavaCV / FFmpeg
- ONNX Runtime
- YOLO11n
- YouTube / HLS stream support

---

## Features

- Reads video stream from YouTube using `yt-dlp`
- Plays the stream inside a Java desktop window
- Runs YOLO object detection on live frames
- Detects bicycles from the video stream
- Draws bounding boxes around detected bicycles
- Uses separate threads for:
    - video capturing
    - object detection
    - UI rendering
- Optimized to avoid frame queue delay
- Keeps only the latest frame for recognition
- Reduces stream quality for better real-time performance

---

## Project Purpose

The main goal of this project is to test how object recognition can be implemented in Java using a real video stream.

The application is focused on bicycle detection.  
It can be used as a base for:

- traffic monitoring
- smart camera systems
- object detection experiments
- real-time computer vision projects
- Java-based AI stream processing

---

## How It Works

The application works in the following flow:

```text
YouTube URL
    ↓
yt-dlp extracts direct stream URL
    ↓
FFmpegFrameGrabber reads video frames
    ↓
Java displays the stream
    ↓
ONNX Runtime runs YOLO model
    ↓
Bicycles are detected
    ↓
Bounding boxes are drawn on the video
```

## Run the detector

Use a desktop environment with JDK 17 and Maven. Run the commands below from the directory containing [pom.xml](pom.xml).

1. Install `yt-dlp` and check it with `yt-dlp --version`. The detector checks `/opt/homebrew/bin/yt-dlp` first and otherwise looks on your `PATH`.
2. Place a compatible `yolo11n.onnx` in the working directory. The detector sends a float tensor of shape `[1, 3, 416, 416]`. A model with a fixed 640 × 640 input will reject this shape. Use an export that accepts 416 × 416 and returns raw YOLO predictions with COCO class IDs.
3. Check `YOUTUBE_URL` in [YouTubeBicycleDetector.java](src/main/java/org/streamservice/YouTubeBicycleDetector.java). If that stream is offline, set it to a stream you have permission to use.

```sh
mvn compile exec:java "-Dexec.mainClass=org.streamservice.YouTubeBicycleDetector"
```

The console prints `Getting low-latency stream URL...` before it attempts to load the model. If startup stops there, check the stream and `yt-dlp`. If it stops at `Loading ONNX model...`, check the model path relative to the working directory.
