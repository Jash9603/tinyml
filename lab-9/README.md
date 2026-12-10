# Lab 9 · Visual Wake Words on ESP32

The laptop webcam supplies images. The ESP32 runs a pretrained INT8 model and returns the person score and its decision. The same decision controls the GPIO 2 LED.

## Workflow

```mermaid
flowchart LR
    A[Laptop webcam] --> B[Center crop, grayscale, resize to 96 × 96]
    B --> C[Convert 9216 pixels to INT8]
    C -->|USB serial| D[ESP32 TensorFlow Lite Micro inference]
    D --> E[Compare person score with 0.50]
    E --> F[GPIO 2 LED]
    E -->|Score, decision and inference time| G[Laptop preview]
    G -->|Press the scene key| H[Observations CSV and accuracy]
```

## 1. Prepare the tools

- In Arduino IDE, use **esp32 by Espressif Systems 2.0.17** and **TensorFlowLite_ESP32 1.0.0**. The ESP32 Boards Manager URL is [Espressif's package index](https://espressif.github.io/arduino-esp32/package_esp32_index.json).
- In the lab folder, install the laptop dependencies with `python -m pip install -r requirements.txt`.
- Connect the ESP32 by USB. Run `python -m serial.tools.list_ports -v` to identify the USB port. If Windows shows a CP2102 with Device Manager code 28, install the [Silicon Labs CP210x Universal Windows Driver](https://www.silabs.com/software-and-tools/usb-to-uart-bridge-vcp-drivers?tab=downloads).

## 2. Upload and read the board metrics

Open `person_detection/person_detection.ino` in Arduino IDE. For a classic ESP32 DevKit, select **ESP32 Dev Module** and its USB COM port, then select **Upload**. If the connection stalls, hold **BOOT** during the connection attempt and release it once writing starts.

The supplied model is already embedded in `person_detect_model_data.cpp`. The sketch registers the five TensorFlow Lite Micro operators the model uses. At startup it reports the model size, used and reserved tensor arena bytes, and decision threshold.

Close Arduino Serial Monitor before starting Python. This board was detected on `COM14`. Use the displayed USB port if Windows reassigns it.

```powershell
python laptop_camera.py --port COM14 --info
python laptop_camera.py --port COM14 --output observations_optimized.csv
```

For a saved-image check, run `python laptop_camera.py --port COM14 --image sample.jpg`. For a different webcam, add `--camera 1`.

## 3. Record ten scenes

The yellow square shows the part of the preview the model sees. The optimized build measured about 0.61 seconds per serial round trip. Stage the scene, wait for it to appear in the preview, then press its key in the camera window. Each key records the displayed frame's ESP32 response. Note whether the physical LED matches the decision. Press **Q** to finish.

| Key | Scene | Expected |
| --- | --- | --- |
| 1 | Person near, centered | Person |
| 2 | Person far, centered | Person |
| 3 | Partial person at the crop edge | Person |
| 4 | Empty room | No person |
| 5 | Photo of a person with nobody physically visible | No person |
| 6 | Person in low light | Person |
| 7 | Empty room in low light | No person |
| 8 | Person in profile | Person |
| 9 | Empty chair with a jacket | No person |
| 0 | Person seated | Person |

The photo is labeled by physical presence. Its purpose is to test whether a picture can trigger the visual classifier.

## 4. Summarize and report

```powershell
python laptop_camera.py --summary observations_optimized.csv
```

The CSV contains ground truth, the returned decision, score, resource metrics, and both timings. ESP32 inference time covers `Invoke()`. The laptop round trip also includes serial transfer and response. Scene accuracy is the number of matching predictions divided by the number of scenes recorded. Compare two observed mismatches or, if there are fewer than two, test harder scenes and report the scores and conditions.

## Model source

The Apache-2.0 model comes from the [TensorFlowLite_ESP32 person detection example](https://github.com/tanakamasayuki/Arduino_TensorFlowLite_ESP32/tree/master/examples/person_detection). Its input is `[1, 96, 96, 1]` INT8. Following the example, the laptop subtracts 128 from the grayscale pixel bytes. Output index 1 is the person class, dequantized on the ESP32 before applying the 0.50 threshold.

The sketch uses the [ESP-NN v1.1.1](https://github.com/espressif/esp-nn/tree/d47fb37af4bf1e7366c74d6d971b41e9be35ccb7) portable optimized INT8 convolution and depthwise convolution kernels. They are included under `person_detection/src/esp_nn` with their Apache-2.0 license. The Arduino library still prepares the tensors and runs the interpreter. The two vendored C files use local header paths and compile at `-O2`, as specified by the upstream ESP-NN build for classic ESP32.
