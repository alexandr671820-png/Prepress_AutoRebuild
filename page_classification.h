#pragma once

#include "page_ocr.h"
#include "page_segmentation.h"

#include <filesystem>
#include <string>
#include <vector>

enum class PageObjectKind
{
    PrintedText,
    HandwritingCandidate,
    StampCandidate,
    GraphicCandidate,
    TableCandidate,
    RuleCandidate
};

struct ClassifiedPageObject
{
    PageObjectKind kind = PageObjectKind::GraphicCandidate;
    int classSequence = 0;
    cv::Rect boundsPixels;
    double confidence = 0.0;
    bool confidenceIsPercent = false;
    std::string text;
    std::string ocrHint;
    std::string reason;
    std::vector<int> intersectsTextLines;
};

struct PageClassificationReport
{
    std::vector<ClassifiedPageObject> objects;
};

PageClassificationReport classifyPageObjects(
    const OcrPageReport& ocrReport,
    const PageSegmentationReport& segmentationReport
);

cv::Mat drawPageClassificationOverlay(
    const cv::Mat& image,
    const PageClassificationReport& report
);

bool savePageClassificationJson(
    const std::filesystem::path& path,
    const std::string& sourceName,
    const cv::Size& imageSize,
    const PageClassificationReport& report,
    double dpiX,
    double dpiY,
    std::string* errorMessage = nullptr
);
