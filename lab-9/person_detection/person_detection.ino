#include <Arduino.h>
#include <TensorFlowLite_ESP32.h>

#include "optimized_kernels.h"
#include "person_detect_model_data.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

constexpr int kLedPin = 2;
constexpr int kLedOn = HIGH;
constexpr unsigned long kBaud = 460800;
constexpr size_t kSide = 96;
constexpr size_t kFrameBytes = kSide * kSide;
constexpr int kPersonIndex = 1;
constexpr float kThreshold = 0.50f;
#if CONFIG_IDF_TARGET_ESP32S3
constexpr size_t kArenaSize = 128 * 1024;
#else
constexpr size_t kArenaSize = 96 * 1024;
#endif

tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

void printReady() {
  Serial.printf("READY,%d,%u,%u,%.2f\n", g_person_detect_model_data_len,
                static_cast<unsigned>(interpreter->arena_used_bytes()),
                static_cast<unsigned>(kArenaSize), kThreshold);
}

void setup() {
  pinMode(kLedPin, OUTPUT);
  digitalWrite(kLedPin, !kLedOn);
  Serial.setRxBufferSize(4096);
  Serial.begin(kBaud);
  Serial.setTimeout(1500);

  const tflite::Model* model = tflite::GetModel(g_person_detect_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERR,model schema");
    return;
  }

  static tflite::MicroMutableOpResolver<5> ops;
  ops.AddAveragePool2D();
  ops.AddConv2D(RegisterLabConv());
  ops.AddDepthwiseConv2D(RegisterLabDepthwiseConv());
  ops.AddReshape();
  ops.AddSoftmax();

  // Allocate on the heap to keep the large contiguous arena out of .bss.
  auto* arena = static_cast<uint8_t*>(malloc(kArenaSize));
  if (arena == nullptr) {
    Serial.println("ERR,cannot allocate tensor arena");
    return;
  }
  static tflite::MicroErrorReporter reporter;
  static tflite::MicroInterpreter engine(model, ops, arena, kArenaSize, &reporter);
  if (engine.AllocateTensors() != kTfLiteOk) {
    Serial.println("ERR,AllocateTensors failed");
    return;
  }

  input = engine.input(0);
  output = engine.output(0);
  if (input->type != kTfLiteInt8 || input->bytes != kFrameBytes ||
      input->dims->size != 4 || input->dims->data[0] != 1 ||
      input->dims->data[1] != kSide || input->dims->data[2] != kSide ||
      input->dims->data[3] != 1 || input->params.zero_point != -1 ||
      output->type != kTfLiteInt8 || output->bytes != 2 ||
      output->params.scale <= 0) {
    Serial.println("ERR,unexpected model tensors");
    return;
  }
  interpreter = &engine;
  printReady();
}

void loop() {
  if (!Serial.available()) {
    delay(1);
    return;
  }
  char command[16];
  const size_t count = Serial.readBytesUntil('\n', command, sizeof(command) - 1);
  command[count] = '\0';
  if (!interpreter) {
    Serial.println("ERR,model initialization failed; reset to see details");
    return;
  }
  if (strcmp(command, "INFO") == 0) {
    printReady();
    return;
  }
  if (strcmp(command, "FRAME") != 0) {
    Serial.println("ERR,unknown command");
    return;
  }

  // The laptop waits for SEND before writing exactly one signed INT8 frame.
  Serial.println("SEND");
  const size_t received = Serial.readBytes(reinterpret_cast<char*>(input->data.int8),
                                           kFrameBytes);
  if (received != kFrameBytes) {
    Serial.println("ERR,incomplete frame");
    return;
  }

  const unsigned long start = micros();
  const TfLiteStatus status = interpreter->Invoke();
  const unsigned long elapsed = micros() - start;
  if (status != kTfLiteOk) {
    Serial.println("ERR,inference failed");
    return;
  }

  const float score = (output->data.int8[kPersonIndex] - output->params.zero_point)
                      * output->params.scale;
  const bool detected = score >= kThreshold;
  digitalWrite(kLedPin, detected ? kLedOn : !kLedOn);
  Serial.printf("RESULT,%.6f,%d,%lu\n", score, static_cast<int>(detected), elapsed);
}
