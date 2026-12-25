#pragma once

#include <opencv2/core.hpp>

#include <filesystem>
#include <string>
#include <vector>

struct OcrOptions
{
    std::filesystem::path tesseractExecutable;
    std::filesystem::path tessdataDirectory;
    std::string languages = "ukr+rus";
    int sourceDpi = 300;
};

struct OcrTextLine
{
    std::string text;
    cv::Rect boundsPixels;
    float confidence = 0.0f;
};

struct OcrTextWord
{
    std::string text;
    cv::Rect boundsPixels;
    float confidence = 0.0f;
};

struct OcrPageReport
{
    bool initialized = false;
    bool recognized = false;
    std::string error;
    std::string languages;
    cv::Size imageSize;
    std::vector<OcrTextLine> lines;
    std::vector<OcrTextWord> words;
};

OcrPageReport recognizePageText(const cv::Mat& image, const OcrOptions& options);
cv::Mat drawOcrOverlay(const cv::Mat& image, const OcrPageReport& report);
bool saveOcrReportJson(
    const std::filesystem::path& path,
    const std::string& sourceName,
    const OcrPageReport& report,
    double dpiX,
    double dpiY,
    std::string* errorMessage = nullptr
);
