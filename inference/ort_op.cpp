// Lets ONNX Runtime call my kernel, as an operator named MyLab.MyConv.

#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>

#include <cuda_runtime.h>

#include <vector>

cudaError_t RunConv1x1WithMyKernel(
    const float* input, const float* weights, const float* bias, float* output,
    int batch, int in_channels, int out_channels, int size,
    cudaStream_t stream);

namespace {

OrtStatusPtr ORT_API_CALL CreateKernel(
    const OrtCustomOp*, const OrtApi* api, const OrtKernelInfo*, void** kernel) {
    *kernel = const_cast<OrtApi*>(api);
    return nullptr;
}

// Called every time the model reaches the MyConv layer.
OrtStatusPtr ORT_API_CALL Compute(void* kernel, OrtKernelContext* context) {
    const OrtApi* api = static_cast<const OrtApi*>(kernel);
    try {
        Ort::KernelContext ctx(context);
        const Ort::ConstValue x = ctx.GetInput(0);
        const Ort::ConstValue w = ctx.GetInput(1);
        const Ort::ConstValue b = ctx.GetInput(2);
        const auto x_shape = x.GetTensorTypeAndShapeInfo().GetShape();
        const auto w_shape = w.GetTensorTypeAndShapeInfo().GetShape();

        if (x_shape.size() != 4 || w_shape.size() != 4 ||
            w_shape[2] != 1 || w_shape[3] != 1 ||
            w_shape[1] != x_shape[1] || x_shape[2] != x_shape[3]) {
            return api->CreateStatus(
                ORT_INVALID_ARGUMENT,
                "MyConv only handles 1x1 convolutions on square images.");
        }

        const std::vector<int64_t> y_shape = {
            x_shape[0], w_shape[0], x_shape[2], x_shape[3]};
        Ort::UnownedValue y = ctx.GetOutput(0, y_shape);

        const cudaError_t status = RunConv1x1WithMyKernel(
            x.GetTensorData<float>(),
            w.GetTensorData<float>(),
            b.GetTensorData<float>(),
            y.GetTensorMutableData<float>(),
            static_cast<int>(x_shape[0]),
            static_cast<int>(x_shape[1]),
            static_cast<int>(w_shape[0]),
            static_cast<int>(x_shape[2]),
            static_cast<cudaStream_t>(ctx.GetGPUComputeStream()));

        if (status != cudaSuccess) {
            return api->CreateStatus(ORT_FAIL, cudaGetErrorString(status));
        }
        return nullptr;
    } catch (const std::exception& exception) {
        return api->CreateStatus(ORT_FAIL, exception.what());
    }
}

OrtCustomOp MakeMyConvOp() {
    OrtCustomOp op{};
    op.version = ORT_API_VERSION;
    op.GetName = [](const OrtCustomOp*) -> const char* { return "MyConv"; };
    op.GetExecutionProviderType = [](const OrtCustomOp*) -> const char* {
        return "CUDAExecutionProvider";
    };
    op.GetInputTypeCount = [](const OrtCustomOp*) -> size_t { return 3; };
    op.GetInputType = [](const OrtCustomOp*, size_t) {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    };
    op.GetInputCharacteristic = [](const OrtCustomOp*, size_t) {
        return INPUT_OUTPUT_REQUIRED;
    };
    op.GetInputMemoryType = [](const OrtCustomOp*, size_t) {
        return OrtMemTypeDefault;
    };
    op.GetOutputTypeCount = [](const OrtCustomOp*) -> size_t { return 1; };
    op.GetOutputType = [](const OrtCustomOp*, size_t) {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    };
    op.GetOutputCharacteristic = [](const OrtCustomOp*, size_t) {
        return INPUT_OUTPUT_REQUIRED;
    };
    op.CreateKernelV2 = CreateKernel;
    op.KernelComputeV2 = Compute;
    op.KernelDestroy = [](void*) {};
    return op;
}

}  // namespace

extern "C" __declspec(dllexport) OrtStatus* ORT_API_CALL RegisterCustomOps(
    OrtSessionOptions* options, const OrtApiBase* api_base) {
    const OrtApi* api = api_base->GetApi(ORT_API_VERSION);
    Ort::InitApi(api);

    static OrtCustomOp my_conv = MakeMyConvOp();
    static OrtCustomOpDomain* domain = nullptr;
    if (domain == nullptr) {
        if (OrtStatus* status = api->CreateCustomOpDomain("MyLab", &domain)) {
            return status;
        }
        if (OrtStatus* status = api->CustomOpDomain_Add(domain, &my_conv)) {
            return status;
        }
    }
    return api->AddCustomOpDomain(options, domain);
}
