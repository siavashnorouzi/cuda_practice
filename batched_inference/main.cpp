#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <string>
#include <vector>
#include <memory>
#include <cassert>

class BatchedInferenceEngine {
public:
	BatchedInferenceEngine(std::shared_ptr<nvinfer1::ICudaEngine> engine, int maxBatchSize)
		: mEngine(engine), mMaxBatchSize(maxBatchSize) {

		assert(mEngine);
		assert(mEngine->hasImplicitBatchDimension() == false); // V3 requires explicit batch

		mContext = mEngine->createExecutionContext();
		assert(mContext);

		cudaStreamCreate(&mStream);

		// Get input/output tensor names (assuming 1 input, 1 output)
		mInputName = mEngine->getBindingName(0);
		mOutputName = mEngine->getBindingName(1);

		auto inputDims = mEngine->getBindingDimensions(0);
		auto outputDims = mEngine->getBindingDimensions(1);

		assert(inputDims.d[0] == -1); // first dim must be dynamic (batch)
		assert(outputDims.d[0] == -1);

		// Set fixed shape for input/output (with maxBatchSize)
		inputDims.d[0] = maxBatchSize;
		outputDims.d[0] = maxBatchSize;

		mContext->setInputShapeBinding(0, inputDims);
		mContext->setOutputShapeBinding(1, outputDims);

		// Compute total element count (excluding batch dim)
		mInputSizePerSample = 1;
		for (int i = 1; i < inputDims.nbDims; ++i)
			mInputSizePerSample *= inputDims.d[i];

		mOutputSizePerSample = 1;
		for (int i = 1; i < outputDims.nbDims; ++i)
			mOutputSizePerSample *= outputDims.d[i];

		cudaMalloc(&mDeviceInput, maxBatchSize * mInputSizePerSample * sizeof(float));
		cudaMalloc(&mDeviceOutput, maxBatchSize * mOutputSizePerSample * sizeof(float));
	}

	std::vector<std::vector<float>> infer(const std::vector<std::vector<float>>& inputs) {
		int batchSize = inputs.size();
		assert(batchSize <= mMaxBatchSize);

		// Flatten input
		std::vector<float> flatInput(batchSize * mInputSizePerSample);
		for (int i = 0; i < batchSize; ++i)
			std::copy(inputs[i].begin(), inputs[i].end(), flatInput.begin() + i * mInputSizePerSample);

		// Copy to device
		cudaMemcpyAsync(mDeviceInput, flatInput.data(),
			batchSize * mInputSizePerSample * sizeof(float), cudaMemcpyHostToDevice, mStream);

		// Bind device pointers
		mContext->setTensorAddress(mInputName, mDeviceInput);
		mContext->setTensorAddress(mOutputName, mDeviceOutput);

		// Run inference
		bool ok = mContext->enqueueV3(mStream);
		assert(ok);

		// Copy back results
		std::vector<float> flatOutput(batchSize * mOutputSizePerSample);
		cudaMemcpyAsync(flatOutput.data(), mDeviceOutput,
			batchSize * mOutputSizePerSample * sizeof(float), cudaMemcpyDeviceToHost, mStream);

		cudaStreamSynchronize(mStream);

		// Reshape output
		std::vector<std::vector<float>> outputs(batchSize);
		for (int i = 0; i < batchSize; ++i) {
			outputs[i].assign(flatOutput.begin() + i * mOutputSizePerSample,
			                  flatOutput.begin() + (i + 1) * mOutputSizePerSample);
		}
		return outputs;
	}

	~BatchedInferenceEngine() {
		if (mDeviceInput) cudaFree(mDeviceInput);
		if (mDeviceOutput) cudaFree(mDeviceOutput);
		if (mContext) mContext->destroy();
		cudaStreamDestroy(mStream);
	}

private:
	std::shared_ptr<nvinfer1::ICudaEngine> mEngine;
	nvinfer1::IExecutionContext* mContext = nullptr;
	cudaStream_t mStream;

	std::string mInputName;
	std::string mOutputName;

	int mMaxBatchSize;
	size_t mInputSizePerSample;
	size_t mOutputSizePerSample;

	float* mDeviceInput = nullptr;
	float* mDeviceOutput = nullptr;
};
