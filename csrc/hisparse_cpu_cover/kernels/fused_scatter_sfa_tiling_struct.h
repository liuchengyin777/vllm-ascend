#pragma once
#include <cstdint>

struct KvQuantSparseFlashAttentionVllmBaseParamsMla {
    uint32_t batchSize;
    uint32_t seqSize;
    uint32_t qSeqSize;
    int64_t blockSize;
    uint32_t maxBlockNumPerBatch;
    uint32_t actualLenDimsQ;
    uint32_t actualLenDimsKV;
    float scaleValue;
    uint32_t nNumOfQInOneGroup;
    uint32_t outputLayout;
    uint32_t sparseMode;
    int64_t sparseBlockSize;
    uint32_t sparseBlockCount;
    int64_t dSizeVInput;
    uint32_t isActualLenDimsNull;
    uint32_t isActualLenDimsKVNull;
    uint32_t returnSoftmaxLse;
};

struct KvQuantSparseFlashAttentionVllmSplitKVParamsMla {
    uint32_t s2;
    uint32_t accumOutSize;
    uint32_t logSumExpSize;
};

struct KvQuantSparseFlashAttentionVllmSingleCoreParamsMla {
    uint32_t usedCoreNum;
};

struct KvQuantSparseFlashAttentionVllmSingleCoreTensorSizeMla {
    uint32_t mmResUbSize;
    uint32_t bmm2ResUbSize;
};

struct KvQuantSparseFlashAttentionVllmInnerSplitParams {
    uint32_t mBaseSize;
    uint32_t s2BaseSize;
};

struct KvQuantSparseFlashAttentionVllmTilingDataMla {
    KvQuantSparseFlashAttentionVllmBaseParamsMla baseParams;
    KvQuantSparseFlashAttentionVllmSplitKVParamsMla splitKVParams;
    KvQuantSparseFlashAttentionVllmSingleCoreParamsMla singleCoreParams;
    KvQuantSparseFlashAttentionVllmSingleCoreTensorSizeMla singleCoreTensorSize;
    KvQuantSparseFlashAttentionVllmInnerSplitParams innerSplitParams;
};

struct SparseFlashAttentionBaseParamsMla {
    uint32_t batchSize;
    uint32_t seqSize;
    uint32_t qSeqSize;
    int64_t blockSize;
    uint32_t maxBlockNumPerBatch;
    uint32_t actualLenDimsQ;
    uint32_t actualLenDimsKV;
    float scaleValue;
    uint32_t nNumOfQInOneGroup;
    uint32_t outputLayout;
    uint32_t sparseMode;
    int64_t sparseBlockSize;
    uint32_t sparseBlockCount;
    uint32_t isActualLenDimsNull;
    uint32_t isActualLenDimsKVNull;
    uint32_t returnSoftmaxLse;
    uint32_t keyStride0;
};

struct SparseFlashAttentionSingleCoreParamsMla {
    uint32_t usedCoreNum;
};

struct SparseFlashAttentionTilingDataMla {
    SparseFlashAttentionBaseParamsMla baseParams;
    SparseFlashAttentionSingleCoreParamsMla singleCoreParams;
};
