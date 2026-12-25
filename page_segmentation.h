#pragma once

#include <opencv2/core.hpp>

#include <vector>

enum class SegmentKind
{
    PrintedTextLine,
    PrintedTextBlock,
    TableCandidate,
    RuleCandidate,
    StampCandidate,
    HandwritingCandidate,
    GraphicCandidate
};

struct SegmentRegion
{
    SegmentKind kind = SegmentKind::GraphicCandidate;
    cv::Rect boundsPixels;
    double confidence = 0.0;
    int lineCount = 0;
};

struct PageSegmentationReport
{
    std::vector<SegmentRegion> regions;
    int connectedComponentCount = 0;
    int smallMarkCandidateCount = 0;
};

PageSegmentationReport analyzePageSegments(const cv::Mat& image);
