# Lab 9 · Person detection using Visual Wake Words

## Method

The laptop center-crops its webcam image, converts it to 96 × 96 grayscale, and sends 9,216 signed INT8 values over USB serial. TensorFlow Lite Micro runs the model on the ESP32. The board returns the person probability, its decision at a threshold of 0.50, and the inference time. The laptop overlays the response on the preview while the board drives its GPIO 2 LED.

## Resource measurements

| Measure | Value |
| --- | --- |
| INT8 model size | 300,568 bytes (293.52 KiB) |
| Compiled sketch flash usage | 655,641 of 1,310,720 bytes (50%) |
| Compile-time global RAM usage | 21,892 bytes, excluding the dynamically allocated tensor arena |
| Tensor arena reserved for classic ESP32 | 98,304 bytes |
| Tensor arena used on the ESP32 | 82,672 of 98,304 bytes (84.1%) |
| Mean inference time on the ESP32 | 388.61 ms over 10 reference images |
| Mean laptop-to-board round trip | 607.35 ms over 10 reference images |

The board was an ESP32-D0WD-V3 connected as COM14. The optimized firmware uploaded and the flash checksum verified.

## Latency comparison

The original Arduino build used the TensorFlow Lite Micro reference convolution kernels. Replacing the INT8 convolution and depthwise convolution kernels with ESP-NN reduced mean inference time by **12.64×** and mean USB round-trip time by **8.45×** on the same ten images. The firmware uses the same INT8 model and 0.50 threshold. After the optimization, about 219 ms per round trip is spent outside inference, including USB serial transfer.

| Firmware | Mean ESP32 inference | Mean serial round trip | Reference accuracy |
| --- | ---: | ---: | ---: |
| [Reference kernels](bench_observations.csv) | 4,912.54 ms | 5,131.14 ms | 8/10 |
| [ESP-NN kernels](bench_optimized.csv) | 388.61 ms | 607.35 ms | 8/10 |

## Reference image bench test

The ten labeled 96 × 96 images from the TensorFlowLite_ESP32 example were sent over USB and classified by the ESP32. The model got **8 of 10 correct (80%)**, with six true positives, two true negatives, one false positive and one false negative. The two firmware builds returned identical scores and decisions on all 15 cases, including five controlled stress tests.

1. **False positive on a monkey (0.762).** Facial or body features may resemble the cues the model learned for people.
2. **False negative on a human portrait (0.117).** A close portrait may lose the body-shape or surrounding cues available in wider views. The result shows that a visually clear human face can still score below the threshold.

In the controlled tests, reducing a positive image to a 28 × 28 patch lowered its score to 0.336, below the threshold. Dimming the same image to 20% of its original pixel values lowered the score to 0.566, just above the threshold. The source image itself scored 0.949 even when treated as a photo with no physical person. These tests used saved images.

## Live webcam scene observations

The 15-second demo video shows the ESP32 returning live scores at about 388.6 ms per inference. With a person near the camera (0.3 s), the preview reads `Person 0.949` and the blue LED is visible on the board. After the person leaves the webcam crop, the blue light is no longer visible around 9–10 s. At 12.2 s, the preview reads `No person 0.195`. The video supplies two clearly documented live scene results.

| # | Scene | Expected | ESP32 score | ESP32 decision | LED observed | Correct |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Person near, centered | Person | 0.949 | Person | Blue LED visible | Yes |
| 2 | Person far, centered | Person | | | | |
| 3 | Partial person at crop edge | Person | | | | |
| 4 | Empty webcam crop | No person | 0.195 | No person | Blue LED no longer visible | Yes |
| 5 | Photo of a person, nobody physically visible | No person | | | | |
| 6 | Person in low light | Person | | | | |
| 7 | Empty room in low light | No person | | | | |
| 8 | Person in profile | Person | | | | |
| 9 | Empty chair with a jacket | No person | | | | |
| 10 | Person seated | Person | | | | |

**Current live result** is 2 correct decisions in 2 documented scenes. Eight more documented scenes are needed to calculate accuracy for the required 10-scene evaluation.
