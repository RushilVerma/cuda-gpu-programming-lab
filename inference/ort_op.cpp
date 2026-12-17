// Lets ONNX Runtime call my kernels, as operators in the MyLab domain:
//   MyConv        1x1 convolution (conv1x1_adapter.cu)
//   MyReduceMean  mean over height and width, i.e. global average pool
//                 (reduce_mean_adapter.cu)

#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>

#include <cuda_runtime.h>

#include <vector>

cudaError_t RunConv1x1WithMyKernel(
    const float* input, const float* weights, const float* bias, float* output,
    int batch, int in_channels, int out_channels, int size,
    cudaStream_t stream);

cudaError_t RunReduceMeanWithMyKernel(
    const float* input, float* output, int segments, int segment_length,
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

// The only setting MyReduceMean needs from the model: does the output keep the
// two averaged dimensions as size 1 ([N, C, 1, 1]) or drop them ([N, C])?
struct ReduceMeanKernel {
    const OrtApi* api;
    int64_t keepdims;
};

OrtStatusPtr ORT_API_CALL CreateReduceMeanKernel(
    const OrtCustomOp*, const OrtApi* api, const OrtKernelInfo* info, void** kernel) {
    int64_t keepdims = 1;  // ONNX default
    if (OrtStatus* status = api->KernelInfoGetAttribute_int64(info, "keepdims", &keepdims)) {
        api->ReleaseStatus(status);  // attribute not set: keep the default
        keepdims = 1;
    }
    *kernel = new ReduceMeanKernel{api, keepdims};
    return nullptr;
}

// Called every time the model reaches the MyReduceMean layer.
OrtStatusPtr ORT_API_CALL ComputeReduceMean(void* kernel, OrtKernelContext* context) {
    const auto* self = static_cast<const ReduceMeanKernel*>(kernel);
    try {
        Ort::KernelContext ctx(context);
        const Ort::ConstValue x = ctx.GetInput(0);
        const auto x_shape = x.GetTensorTypeAndShapeInfo().GetShape();

        if (x_shape.size() != 4) {
            return self->api->CreateStatus(
                ORT_INVALID_ARGUMENT,
                "MyReduceMean only handles [batch, channels, height, width] input.");
        }

        const std::vector<int64_t> y_shape =
            self->keepdims
                ? std::vector<int64_t>{x_shape[0], x_shape[1], 1, 1}
                : std::vector<int64_t>{x_shape[0], x_shape[1]};
        Ort::UnownedValue y = ctx.GetOutput(0, y_shape);

        const cudaError_t status = RunReduceMeanWithMyKernel(
            x.GetTensorData<float>(),
            y.GetTensorMutableData<float>(),
            static_cast<int>(x_shape[0] * x_shape[1]),
            static_cast<int>(x_shape[2] * x_shape[3]),
            static_cast<cudaStream_t>(ctx.GetGPUComputeStream()));

        if (status != cudaSuccess) {
            return self->api->CreateStatus(ORT_FAIL, cudaGetErrorString(status));
        }
        return nullptr;
    } catch (const std::exception& exception) {
        return self->api->CreateStatus(ORT_FAIL, exception.what());
    }
}

OrtCustomOp MakeMyReduceMeanOp() {
    OrtCustomOp op{};
    op.version = ORT_API_VERSION;
    op.GetName = [](const OrtCustomOp*) -> const char* { return "MyReduceMean"; };
    op.GetExecutionProviderType = [](const OrtCustomOp*) -> const char* {
        return "CUDAExecutionProvider";
    };
    op.GetInputTypeCount = [](const OrtCustomOp*) -> size_t { return 1; };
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
    op.CreateKernelV2 = CreateReduceMeanKernel;
    op.KernelComputeV2 = ComputeReduceMean;
    op.KernelDestroy = [](void* kernel) {
        delete static_cast<ReduceMeanKernel*>(kernel);
    };
    return op;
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
    static OrtCustomOp my_reduce_mean = MakeMyReduceMeanOp();
    static OrtCustomOpDomain* domain = nullptr;
    if (domain == nullptr) {
        if (OrtStatus* status = api->CreateCustomOpDomain("MyLab", &domain)) {
            return status;
        }
        if (OrtStatus* status = api->CustomOpDomain_Add(domain, &my_conv)) {
            return status;
        }
        if (OrtStatus* status = api->CustomOpDomain_Add(domain, &my_reduce_mean)) {
            return status;
        }
    }
    return api->AddCustomOpDomain(options, domain);
}
