#include "optimized_kernels.h"

#include "src/esp_nn/esp_nn_defs.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/depthwise_conv.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"

extern "C" {
void esp_nn_conv_s8_opt(const data_dims_t*, const int8_t*, const data_dims_t*,
                       const int8_t*, const int32_t*, const data_dims_t*,
                       int8_t*, const conv_params_t*, const quant_data_t*);
void esp_nn_depthwise_conv_s8_opt(const data_dims_t*, const int8_t*, const data_dims_t*,
                                 const int8_t*, const int32_t*, const data_dims_t*,
                                 int8_t*, const dw_conv_params_t*, const quant_data_t*);
}

namespace {

using tflite::micro::GetEvalInput;
using tflite::micro::GetEvalOutput;
using tflite::micro::GetOptionalTensorData;
using tflite::micro::GetTensorData;

data_dims_t Dimensions(const TfLiteEvalTensor* tensor) {
  return {tensor->dims->data[2], tensor->dims->data[1], tensor->dims->data[3],
          tensor->dims->data[0]};
}

template <bool kDepthwise>
TfLiteStatus InvokeLabKernel(TfLiteContext* context, TfLiteNode* node) {
  const auto* input = GetEvalInput(context, node, 0);
  const auto* filter = GetEvalInput(context, node, 1);
  const auto* bias = node->inputs->size == 3 ? GetEvalInput(context, node, 2) : nullptr;
  auto* output = GetEvalOutput(context, node, 0);
  const auto& data = *static_cast<const tflite::OpDataConv*>(node->user_data);
  const TfLiteRegistration reference = kDepthwise
      ? tflite::Register_DEPTHWISE_CONV_2D() : tflite::Register_CONV_2D();

  if (input->type != kTfLiteInt8 || filter->type != kTfLiteInt8 ||
      output->type != kTfLiteInt8 || input->dims->data[0] != 1) {
    return reference.invoke(context, node);
  }

  const auto* conv = static_cast<const TfLiteConvParams*>(node->builtin_data);
  const auto* dw = static_cast<const TfLiteDepthwiseConvParams*>(node->builtin_data);
  const data_2d_t stride = kDepthwise
      ? data_2d_t{dw->stride_width, dw->stride_height}
      : data_2d_t{conv->stride_width, conv->stride_height};
  const data_2d_t dilation = kDepthwise
      ? data_2d_t{dw->dilation_width_factor, dw->dilation_height_factor}
      : data_2d_t{conv->dilation_width_factor, conv->dilation_height_factor};
  if (dilation.width != 1 || dilation.height != 1) {
    return reference.invoke(context, node);
  }

  const data_2d_t padding{data.padding.width, data.padding.height};
  const act_params_t activation{data.output_activation_min, data.output_activation_max};
  const quant_data_t quant{data.per_channel_output_shift, data.per_channel_output_multiplier};
  const auto input_dims = Dimensions(input);
  const auto filter_dims = Dimensions(filter);
  const auto output_dims = Dimensions(output);
  const auto* input_values = GetTensorData<int8_t>(input);
  const auto* filters = GetTensorData<int8_t>(filter);
  const auto* biases = GetOptionalTensorData<int32_t>(bias);
  auto* result = GetTensorData<int8_t>(output);

  // TFLite Micro still prepares the tensors, scales and zero points.
  if (kDepthwise) {
    const dw_conv_params_t params{-data.input_zero_point, data.output_zero_point,
                                  dw->depth_multiplier, stride, padding, dilation, activation};
    esp_nn_depthwise_conv_s8_opt(&input_dims, input_values, &filter_dims, filters,
                                biases, &output_dims, result, &params, &quant);
  } else {
    const conv_params_t params{-data.input_zero_point, data.output_zero_point,
                               stride, padding, dilation, activation};
    esp_nn_conv_s8_opt(&input_dims, input_values, &filter_dims, filters,
                      biases, &output_dims, result, &params, &quant);
  }
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration RegisterLabConv() {
  auto registration = tflite::Register_CONV_2D();
  registration.invoke = InvokeLabKernel<false>;
  return registration;
}

TfLiteRegistration RegisterLabDepthwiseConv() {
  auto registration = tflite::Register_DEPTHWISE_CONV_2D();
  registration.invoke = InvokeLabKernel<true>;
  return registration;
}
