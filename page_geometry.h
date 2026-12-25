#pragma once

#include <array>
#include <opencv2/core.hpp>

enum class PageBoundaryStatus
{
    NotFound,
    Ambiguous,
    Reliable
};

struct PageGeometryReport
{
    cv::Size imagePixels;

    bool dpiAvailable = false;
    double dpiX = 0.0;
    double dpiY = 0.0;
    double imageWidthMm = 0.0;
    double imageHeightMm = 0.0;

    PageBoundaryStatus boundaryStatus = PageBoundaryStatus::NotFound;
    bool hasBoundaryCandidate = false;
    std::array<cv::Point2f, 4> boundaryCorners{}; // TL, TR, BR, BL
    cv::Size2d boundaryCandidateSizePixels{};     // width, height
    cv::Size2d boundaryCandidateSizeMm{};         // width, height
    bool hasImageToBoundaryTransform = false;
    cv::Matx33d imageToNormalizedBoundary = cv::Matx33d::eye();
    double confidence = 0.0;
    double skewDegrees = 0.0;
    int touchedImageEdges = 0;
};

PageGeometryReport analyzePageGeometry(
    const cv::Mat& image,
    double dpiX,
    double dpiY,
    bool dpiAvailable
);
