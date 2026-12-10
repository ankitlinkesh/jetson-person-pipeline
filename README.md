# Jetson Person Pipeline

Rust + CUDA + TensorRT person-detection pipeline for the Jetson Nano.

## Detector speed on a Jetson Nano 4 GB

FP16 TensorRT, Rust pipeline with GPU preprocessing, 249 frames of video read from a file, confidence 0.30, desktop running.

| Engine input | Engine only | End to end |
|---|---|---|
| 480x288 | 19.5 ms | 40.8 FPS |
| 640x384 | 27.7 ms | 30.0 FPS |
| 800x480 | 43.2 ms | 20.3 FPS |
| 960x544 | 58.9 ms | 15.4 FPS |
| 1280x736 | 106.7 ms | 8.6 FPS |
| 1920x1088 | 281.3 ms | 3.4 FPS |

These runs do not include a live camera, video encoder or radio.

## Run

Unit tests (any machine):

```bash
cd rust_pipeline && cargo test
```

On the Jetson (JetPack 4.6, TensorRT 8.2), with the ONNX file from [aerial-person-detector](https://github.com/ankitlinkesh/aerial-person-detector):

```bash
/usr/src/tensorrt/bin/trtexec --onnx=person_26n_1280x736.onnx --fp16 --saveEngine=person.engine
cd rust_pipeline && cargo build --release
# args: engine video resize_w resize_h conf [source_w source_h]; source size defaults to 720 1280 (portrait)
./target/release/jetson_bench ../person.engine video.mp4 720 1280 0.30
```

`jetson_bench/` holds the Python reference benchmarks and ONNX export scripts.

## Samples

Click a picture to open the file.

**Detections on the Jetson at 720p**

<a href="samples/frame60_720p.jpg"><img src="samples/previews/frame60_720p.jpg" width="320" alt="Detections on the Jetson at 720p"></a>

**Annotated run, 640p engine (AVI, download to play)**

<a href="samples/annotated_640p_640x384.avi"><img src="samples/previews/annotated_640p_640x384.jpg" width="320" alt="Annotated run, 640p engine (AVI, download to play)"></a>
