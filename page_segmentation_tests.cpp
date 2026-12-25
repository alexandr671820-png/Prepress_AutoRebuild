#include "page_segmentation.h"

#include <iostream>

#include <opencv2/imgproc.hpp>

int main()
{
    cv::Mat image(900, 1200, CV_8UC1, cv::Scalar(255));
    cv::putText(image, "CUSTOMER JOB SAMPLE", cv::Point(80, 120),
        cv::FONT_HERSHEY_SIMPLEX, 1.4, cv::Scalar(0), 2, cv::LINE_AA);
    cv::putText(image, "SECOND PRINTED LINE", cv::Point(80, 170),
        cv::FONT_HERSHEY_SIMPLEX, 1.4, cv::Scalar(0), 2, cv::LINE_AA);
    cv::circle(image, cv::Point(850, 500), 120, cv::Scalar(0), 4, cv::LINE_AA);
    cv::circle(image, cv::Point(850, 500), 105, cv::Scalar(0), 2, cv::LINE_AA);
    for (int x : {150, 300, 450})
        cv::line(image, cv::Point(x, 260), cv::Point(x, 500), cv::Scalar(0), 2);
    for (int y : {260, 380, 500})
        cv::line(image, cv::Point(150, y), cv::Point(450, y), cv::Scalar(0), 2);
    const std::vector<cv::Point> signature = {
        {540, 700}, {575, 640}, {615, 690}, {660, 635}, {710, 675}, {760, 625}
    };
    cv::polylines(image, signature, false, cv::Scalar(0), 3, cv::LINE_AA);

    const PageSegmentationReport report = analyzePageSegments(image);
    int textCandidates = 0;
    int stampCandidates = 0;
    int tableCandidates = 0;
    int handwritingCandidates = 0;

    for (const auto& region : report.regions)
    {
        if (region.kind == SegmentKind::PrintedTextLine ||
            region.kind == SegmentKind::PrintedTextBlock)
        {
            ++textCandidates;
        }
        if (region.kind == SegmentKind::StampCandidate)
            ++stampCandidates;
        if (region.kind == SegmentKind::TableCandidate)
            ++tableCandidates;
        if (region.kind == SegmentKind::HandwritingCandidate)
            ++handwritingCandidates;
    }

    if (textCandidates == 0)
    {
        std::cerr << "FAILED: printed text was not segmented.\n";
        return 1;
    }
    if (stampCandidates == 0)
    {
        std::cerr << "FAILED: circular stamp candidate was not detected.\n";
        return 1;
    }
    if (tableCandidates == 0)
    {
        std::cerr << "FAILED: table candidate was not detected.\n";
        return 1;
    }
    if (handwritingCandidates == 0)
    {
        std::cerr << "FAILED: handwriting candidate was not detected.\n";
        return 1;
    }

    std::cout << "Text, table, circular-mark, and handwriting segmentation checks passed.\n";
    return 0;
}
