#pragma once

#include "job_spec.h"
#include "page_classification.h"
#include "page_ocr.h"

#include <filesystem>
#include <string>
#include <vector>

struct PageReconstructionOptions
{
    CustomerJobSpec jobSpec;
    int outputDpi = 300;
    std::wstring fontFamily = L"Times New Roman";
    bool italicText = false;
};

struct ReconstructionTextRun
{
    int ocrLineNumber = 0;
    std::string text;
    float confidence = 0.0f;
};

struct ReconstructionReviewItem
{
    int ocrLineNumber = 0;
    std::string code;
    std::string text;
    float confidence = 0.0f;
    cv::Rect boundsPixels;
};

struct PageReconstructionResult
{
    cv::Mat preview;
    double scale = 0.0;
    double offsetXPixels = 0.0;
    double offsetYPixels = 0.0;
    int placedTextWords = 0;
    int omittedHandwritingWords = 0;
    int omittedLowConfidenceWords = 0;
    int commonFontHeightPixels = 0;
    int tracedHandwritingObjects = 0;
    std::vector<std::vector<cv::Point>> vectorTraces;
    // Exact text runs drawn into the preview, in reading order of the OCR lines.
    // These are recorded so the operator can audit what was actually typeset.
    std::vector<ReconstructionTextRun> retypesetTextRuns;
    // Words omitted from typesetting or typeset with low confidence. Nothing in
    // this list is silently corrected or replaced.
    std::vector<ReconstructionReviewItem> reviewItems;
};

bool buildReconstructedPage(
    const cv::Mat& sourceImage,
    const OcrPageReport& ocrReport,
    const PageClassificationReport& classificationReport,
    const PageReconstructionOptions& options,
    PageReconstructionResult& result,
    std::string* errorMessage = nullptr
);

bool writeSingleImagePdf(
    const std::filesystem::path& path,
    const cv::Mat& image,
    double pageWidthMm,
    double pageHeightMm,
    std::string* errorMessage = nullptr,
    const std::vector<std::vector<cv::Point>>& vectorTraces = {}
);

bool saveReconstructionJson(
    const std::filesystem::path& path,
    const std::string& sourceName,
    const PageReconstructionOptions& options,
    const PageReconstructionResult& result,
    std::string* errorMessage = nullptr
);
