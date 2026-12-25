#include "page_segmentation.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace
{
cv::Mat toGray8(const cv::Mat& image)
{
    cv::Mat gray;

    if (image.channels() == 1)
        gray = image;
    else if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else if (image.channels() == 4)
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    else
        cv::extractChannel(image, gray, 0);

    if (gray.depth() == CV_8U)
        return gray;

    cv::Mat gray8;
    if (gray.depth() == CV_16U)
        gray.convertTo(gray8, CV_8U, 1.0 / 257.0);
    else
        cv::normalize(gray, gray8, 0, 255, cv::NORM_MINMAX, CV_8U);

    return gray8;
}

int componentsInside(
    const cv::Rect& bounds,
    const cv::Mat& stats,
    const cv::Mat& centroids
)
{
    int count = 0;
    for (int label = 1; label < stats.rows; ++label)
    {
        const cv::Point2d center(
            centroids.at<double>(label, 0),
            centroids.at<double>(label, 1)
        );
        if (bounds.contains(cv::Point(
            static_cast<int>(center.x),
            static_cast<int>(center.y)
        )))
        {
            ++count;
        }
    }
    return count;
}

std::vector<cv::Rect> longLines(const cv::Mat& mask, bool horizontal)
{
    const int dimension = horizontal ? mask.cols : mask.rows;
    const int length = std::max(40, dimension / 15);
    const cv::Size kernelSize = horizontal
        ? cv::Size(length, 1)
        : cv::Size(1, length);

    cv::Mat lineMask;
    cv::morphologyEx(
        mask,
        lineMask,
        cv::MORPH_OPEN,
        cv::getStructuringElement(cv::MORPH_RECT, kernelSize)
    );

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(lineMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<cv::Rect> result;
    for (const auto& contour : contours)
    {
        const cv::Rect bounds = cv::boundingRect(contour);
        if (horizontal && bounds.width >= length && bounds.height <= 20)
            result.push_back(bounds);
        if (!horizontal && bounds.height >= length && bounds.width <= 20)
            result.push_back(bounds);
    }
    return result;
}

void detectTablesAndRules(
    const cv::Mat& ink,
    PageSegmentationReport& report,
    cv::Mat& excludedFromResidual
)
{
    const auto horizontal = longLines(ink, true);
    const auto vertical = longLines(ink, false);

    for (const auto& line : horizontal)
    {
        report.regions.push_back({SegmentKind::RuleCandidate, line, 0.58, 0});
        cv::rectangle(excludedFromResidual, line, cv::Scalar(0), cv::FILLED);
    }
    for (const auto& line : vertical)
    {
        report.regions.push_back({SegmentKind::RuleCandidate, line, 0.58, 0});
        cv::rectangle(excludedFromResidual, line, cv::Scalar(0), cv::FILLED);
    }

    int intersections = 0;
    cv::Rect tableBounds;
    for (const auto& h : horizontal)
    {
        for (const auto& v : vertical)
        {
            const cv::Rect intersection = h & v;
            if (!intersection.empty())
            {
                ++intersections;
                tableBounds |= (h | v);
            }
        }
    }

    if (horizontal.size() >= 2 && vertical.size() >= 2 && intersections >= 4)
    {
        report.regions.push_back({
            SegmentKind::TableCandidate,
            tableBounds,
            0.72,
            0
        });
    }
}

void detectStampCandidates(const cv::Mat& gray, PageSegmentationReport& report, cv::Mat& excluded)
{
    const double scale = std::min(1.0, 1200.0 / gray.rows);
    cv::Mat reduced;
    if (scale < 1.0)
        cv::resize(gray, reduced, cv::Size(), scale, scale, cv::INTER_AREA);
    else
        reduced = gray;

    cv::Mat softened;
    cv::medianBlur(reduced, softened, 5);

    cv::Mat edges;
    cv::Canny(softened, edges, 70.0, 160.0);

    std::vector<cv::Vec3f> circles;
    const int minDimension = std::min(reduced.cols, reduced.rows);
    cv::HoughCircles(
        softened,
        circles,
        cv::HOUGH_GRADIENT,
        1.25,
        std::max(35.0, minDimension * 0.045),
        125.0,
        62.0,
        std::max(30, cvRound(minDimension * 0.08)),
        std::max(60, minDimension / 6)
    );

    struct SupportedCircle
    {
        float x;
        float y;
        float radius;
        double support;
    };

    std::vector<SupportedCircle> supported;
    for (const auto& circle : circles)
    {
        int edgeHits = 0;
        constexpr int angleSamples = 360;
        for (int angle = 0; angle < angleSamples; ++angle)
        {
            const double radians = angle * 3.14159265358979323846 / 180.0;
            const int x = cvRound(circle[0] + std::cos(radians) * circle[2]);
            const int y = cvRound(circle[1] + std::sin(radians) * circle[2]);
            bool hit = false;
            for (int offset = -2; offset <= 2 && !hit; ++offset)
            {
                const int sx = cvRound(circle[0] + std::cos(radians) * (circle[2] + offset));
                const int sy = cvRound(circle[1] + std::sin(radians) * (circle[2] + offset));
                if (sx >= 0 && sy >= 0 && sx < edges.cols && sy < edges.rows &&
                    edges.at<unsigned char>(sy, sx) != 0)
                {
                    hit = true;
                }
            }
            if (hit)
                ++edgeHits;
        }

        const double support = static_cast<double>(edgeHits) / angleSamples;
        if (support >= 0.24)
        {
            supported.push_back({circle[0], circle[1], circle[2], support});
        }
    }

    std::sort(supported.begin(), supported.end(), [](const auto& a, const auto& b) {
        if (a.radius != b.radius)
            return a.radius > b.radius;
        return a.support > b.support;
    });

    struct StampGroup
    {
        cv::Rect bounds;
        cv::Point2f center;
        float radius = 0.0f;
        double support = 0.0;
        int members = 0;
    };

    std::vector<StampGroup> groups;
    for (const auto& circle : supported)
    {
        const cv::Rect circleBounds(
            cvRound(circle.x - circle.radius),
            cvRound(circle.y - circle.radius),
            cvRound(circle.radius * 2.0f),
            cvRound(circle.radius * 2.0f)
        );

        int groupIndex = -1;
        for (int i = 0; i < static_cast<int>(groups.size()); ++i)
        {
            const double centerDistance = cv::norm(
                cv::Point2f(circle.x, circle.y) - groups[i].center
            );
            if (centerDistance < std::max(circle.radius, groups[i].radius) * 0.90)
            {
                groupIndex = i;
                break;
            }
        }

        if (groupIndex < 0)
        {
            groups.push_back({
                circleBounds,
                cv::Point2f(circle.x, circle.y),
                circle.radius,
                circle.support,
                1
            });
        }
        else
        {
            StampGroup& group = groups[groupIndex];
            group.bounds |= circleBounds;
            group.center = (group.center * static_cast<float>(group.members) +
                cv::Point2f(circle.x, circle.y)) / static_cast<float>(group.members + 1);
            group.radius = std::max(group.radius, circle.radius);
            group.support = std::max(group.support, circle.support);
            ++group.members;
        }
    }

    for (const auto& group : groups)
    {
        const cv::Rect bounds(
            cvRound(group.bounds.x / scale),
            cvRound(group.bounds.y / scale),
            cvRound(group.bounds.width / scale),
            cvRound(group.bounds.height / scale)
        );
        const cv::Rect clipped = bounds & cv::Rect(0, 0, gray.cols, gray.rows);
        if (clipped.width < 40 || clipped.height < 40)
            continue;

        report.regions.push_back({
            SegmentKind::StampCandidate,
            clipped,
            0.45 + std::min(0.40, group.support * 0.40),
            0
        });
        cv::rectangle(excluded, clipped, cv::Scalar(0), cv::FILLED);
    }
}

void detectHandwritingAndGraphics(
    const cv::Mat& residual,
    PageSegmentationReport& report
)
{
    cv::Mat grouped;
    cv::morphologyEx(
        residual,
        grouped,
        cv::MORPH_CLOSE,
        cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 5))
    );

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(grouped, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    for (const auto& contour : contours)
    {
        const cv::Rect bounds = cv::boundingRect(contour);
        const double area = cv::contourArea(contour);
        if (bounds.width < 70 || bounds.height < 18 || area < 300.0)
            continue;
        if (bounds.width > residual.cols * 0.55 ||
            bounds.height > residual.rows * 0.20)
        {
            continue;
        }

        const double aspect = static_cast<double>(bounds.width) / bounds.height;
        const double density = area / std::max(1.0, static_cast<double>(bounds.area()));

        if (aspect >= 1.15 && aspect <= 8.0 && density < 0.35)
        {
            report.regions.push_back({
                SegmentKind::HandwritingCandidate,
                bounds,
                0.42,
                0
            });
        }
        else if (bounds.area() > 1200)
        {
            report.regions.push_back({
                SegmentKind::GraphicCandidate,
                bounds,
                0.38,
                0
            });
        }
    }
}
}

PageSegmentationReport analyzePageSegments(const cv::Mat& image)
{
    PageSegmentationReport report;
    if (image.empty())
        return report;

    const cv::Mat gray = toGray8(image);
    cv::Mat softened;
    cv::GaussianBlur(gray, softened, cv::Size(3, 3), 0.8);

    cv::Mat ink;
    cv::threshold(
        softened,
        ink,
        0,
        255,
        cv::THRESH_BINARY_INV | cv::THRESH_OTSU
    );

    cv::Mat componentLabels;
    cv::Mat componentStats;
    cv::Mat componentCentroids;
    report.connectedComponentCount = cv::connectedComponentsWithStats(
        ink,
        componentLabels,
        componentStats,
        componentCentroids,
        8,
        CV_32S
    ) - 1;

    for (int label = 1; label < componentStats.rows; ++label)
    {
        if (componentStats.at<int>(label, cv::CC_STAT_AREA) <= 5)
            ++report.smallMarkCandidateCount;
    }

    cv::Mat residual = ink.clone();
    detectTablesAndRules(ink, report, residual);

    const int horizontalClose = std::clamp(image.cols / 40, 25, 81);
    cv::Mat lineMask;
    cv::morphologyEx(
        ink,
        lineMask,
        cv::MORPH_CLOSE,
        cv::getStructuringElement(
            cv::MORPH_RECT,
            cv::Size(horizontalClose | 1, 3)
        )
    );

    std::vector<std::vector<cv::Point>> lineContours;
    cv::findContours(lineMask, lineContours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Rect> textLines;

    for (const auto& contour : lineContours)
    {
        const cv::Rect bounds = cv::boundingRect(contour);
        const double aspect = static_cast<double>(bounds.width) /
            std::max(1, bounds.height);
        if (bounds.width < 35 || bounds.height < 7 || bounds.height > 140 || aspect < 1.8)
            continue;

        const int componentCount = componentsInside(bounds, componentStats, componentCentroids);
        if (componentCount < 5)
            continue;

        textLines.push_back(bounds);
        cv::rectangle(residual, bounds, cv::Scalar(0), cv::FILLED);
    }

    std::sort(textLines.begin(), textLines.end(), [](const cv::Rect& a, const cv::Rect& b) {
        if (a.y != b.y)
            return a.y < b.y;
        return a.x < b.x;
    });

    std::vector<bool> consumed(textLines.size(), false);
    for (size_t i = 0; i < textLines.size(); ++i)
    {
        if (consumed[i])
            continue;

        cv::Rect block = textLines[i];
        consumed[i] = true;
        int lineCount = 1;

        for (size_t j = i + 1; j < textLines.size(); ++j)
        {
            if (consumed[j])
                continue;

            const int gap = textLines[j].y - (block.y + block.height);
            const int overlapWidth = std::max(
                0,
                std::min(block.x + block.width, textLines[j].x + textLines[j].width) -
                    std::max(block.x, textLines[j].x)
            );
            const double overlap = static_cast<double>(overlapWidth) /
                std::max(1, std::min(block.width, textLines[j].width));
            const int maxGap = std::max(12, block.height / 2);

            if (gap <= maxGap && gap >= -6 && overlap >= 0.35)
            {
                block |= textLines[j];
                consumed[j] = true;
                ++lineCount;
            }
        }

        report.regions.push_back({
            lineCount > 1 ? SegmentKind::PrintedTextBlock : SegmentKind::PrintedTextLine,
            block,
            lineCount > 1 ? 0.68 : 0.60,
            lineCount
        });
    }

    detectStampCandidates(gray, report, residual);
    detectHandwritingAndGraphics(residual, report);

    std::sort(report.regions.begin(), report.regions.end(), [](const SegmentRegion& a, const SegmentRegion& b) {
        if (a.boundsPixels.y != b.boundsPixels.y)
            return a.boundsPixels.y < b.boundsPixels.y;
        return a.boundsPixels.x < b.boundsPixels.x;
    });

    return report;
}
