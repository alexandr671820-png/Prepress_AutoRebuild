#include "page_geometry.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace
{
constexpr double kPi = 3.14159265358979323846;

cv::Mat toGray8(const cv::Mat& image)
{
    cv::Mat gray;

    if (image.channels() == 1)
    {
        gray = image;
    }
    else if (image.channels() == 3)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }
    else if (image.channels() == 4)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    }
    else
    {
        cv::extractChannel(image, gray, 0);
    }

    if (gray.depth() == CV_8U)
        return gray;

    cv::Mat gray8;
    if (gray.depth() == CV_16U)
        gray.convertTo(gray8, CV_8U, 1.0 / 257.0);
    else
        cv::normalize(gray, gray8, 0, 255, cv::NORM_MINMAX, CV_8U);

    return gray8;
}

std::array<cv::Point2f, 4> orderCorners(
    const std::vector<cv::Point2f>& points
)
{
    std::array<cv::Point2f, 4> result{};

    if (points.size() != 4)
        return result;

    float minSum = std::numeric_limits<float>::max();
    float maxSum = std::numeric_limits<float>::lowest();
    float minDiff = std::numeric_limits<float>::max();
    float maxDiff = std::numeric_limits<float>::lowest();

    for (const auto& point : points)
    {
        const float sum = point.x + point.y;
        const float diff = point.x - point.y;

        if (sum < minSum) { minSum = sum; result[0] = point; } // TL
        if (diff > maxDiff) { maxDiff = diff; result[1] = point; } // TR
        if (sum > maxSum) { maxSum = sum; result[2] = point; } // BR
        if (diff < minDiff) { minDiff = diff; result[3] = point; } // BL
    }

    return result;
}

double distance(const cv::Point2f& a, const cv::Point2f& b)
{
    return cv::norm(a - b);
}

}

PageGeometryReport analyzePageGeometry(
    const cv::Mat& image,
    double dpiX,
    double dpiY,
    bool dpiAvailable
)
{
    PageGeometryReport report;
    report.imagePixels = image.size();
    report.dpiAvailable = dpiAvailable &&
        std::isfinite(dpiX) && std::isfinite(dpiY) && dpiX > 0 && dpiY > 0;

    if (image.empty())
        return report;

    if (report.dpiAvailable)
    {
        report.dpiX = dpiX;
        report.dpiY = dpiY;
        report.imageWidthMm = image.cols * 25.4 / dpiX;
        report.imageHeightMm = image.rows * 25.4 / dpiY;
    }

    cv::Mat gray = toGray8(image);
    cv::Mat softened;
    cv::GaussianBlur(gray, softened, cv::Size(5, 5), 1.1);

    cv::Mat paperMask;
    cv::threshold(
        softened,
        paperMask,
        0,
        255,
        cv::THRESH_BINARY | cv::THRESH_OTSU
    );

    const int closeSize = std::max(3, std::min(image.cols, image.rows) / 700);
    const cv::Mat closeKernel = cv::getStructuringElement(
        cv::MORPH_RECT,
        cv::Size(closeSize | 1, closeSize | 1)
    );
    cv::morphologyEx(paperMask, paperMask, cv::MORPH_CLOSE, closeKernel);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(
        paperMask.clone(),
        contours,
        cv::RETR_EXTERNAL,
        cv::CHAIN_APPROX_SIMPLE
    );

    const double imageArea = static_cast<double>(image.cols) * image.rows;
    int largestIndex = -1;
    double largestArea = 0.0;

    for (int i = 0; i < static_cast<int>(contours.size()); ++i)
    {
        const double area = std::abs(cv::contourArea(contours[i]));
        if (area > largestArea)
        {
            largestArea = area;
            largestIndex = i;
        }
    }

    if (largestIndex < 0 || largestArea < imageArea * 0.20)
        return report;

    std::vector<cv::Point> hull;
    cv::convexHull(contours[largestIndex], hull);

    std::vector<cv::Point> polygon;
    const double perimeter = cv::arcLength(hull, true);
    cv::approxPolyDP(hull, polygon, perimeter * 0.015, true);

    std::vector<cv::Point2f> candidatePoints;
    bool usedMinAreaRectangle = polygon.size() != 4 ||
        !cv::isContourConvex(polygon);

    if (!usedMinAreaRectangle)
    {
        for (const auto& point : polygon)
            candidatePoints.emplace_back(
                static_cast<float>(point.x),
                static_cast<float>(point.y)
            );
    }
    else
    {
        cv::Point2f rectangle[4];
        cv::minAreaRect(hull).points(rectangle);
        candidatePoints.assign(rectangle, rectangle + 4);
    }

    report.boundaryCorners = orderCorners(candidatePoints);
    report.hasBoundaryCandidate = true;

    const std::vector<cv::Point2f> sourceCorners(
        report.boundaryCorners.begin(),
        report.boundaryCorners.end()
    );
    const std::vector<cv::Point2f> normalizedPageCorners = {
        cv::Point2f(0.0f, 0.0f),
        cv::Point2f(1.0f, 0.0f),
        cv::Point2f(1.0f, 1.0f),
        cv::Point2f(0.0f, 1.0f)
    };
    const cv::Mat transform = cv::getPerspectiveTransform(
        sourceCorners,
        normalizedPageCorners
    );
    if (transform.rows == 3 && transform.cols == 3 && transform.type() == CV_64F)
    {
        for (int row = 0; row < 3; ++row)
        {
            for (int column = 0; column < 3; ++column)
            {
    report.imageToNormalizedBoundary(row, column) =
                    transform.at<double>(row, column);
            }
        }
    report.hasImageToBoundaryTransform = true;
    }

    const auto& tl = report.boundaryCorners[0];
    const auto& tr = report.boundaryCorners[1];
    const auto& br = report.boundaryCorners[2];
    const auto& bl = report.boundaryCorners[3];

    const double topWidth = distance(tl, tr);
    const double bottomWidth = distance(bl, br);
    const double leftHeight = distance(tl, bl);
    const double rightHeight = distance(tr, br);

    report.boundaryCandidateSizePixels.width = (topWidth + bottomWidth) / 2.0;
    report.boundaryCandidateSizePixels.height = (leftHeight + rightHeight) / 2.0;

    const double angleRadians = std::atan2(tr.y - tl.y, tr.x - tl.x);
    report.skewDegrees = angleRadians * 180.0 / kPi;

    const float edgeTolerance = static_cast<float>(
        std::max(4.0, std::min(image.cols, image.rows) * 0.01)
    );

    bool touchesLeft = false;
    bool touchesRight = false;
    bool touchesTop = false;
    bool touchesBottom = false;

    for (const auto& point : report.boundaryCorners)
    {
        touchesLeft = touchesLeft || point.x <= edgeTolerance;
        touchesRight = touchesRight || point.x >= image.cols - 1 - edgeTolerance;
        touchesTop = touchesTop || point.y <= edgeTolerance;
        touchesBottom = touchesBottom || point.y >= image.rows - 1 - edgeTolerance;
    }

    report.touchedImageEdges = static_cast<int>(touchesLeft) +
        static_cast<int>(touchesRight) +
        static_cast<int>(touchesTop) +
        static_cast<int>(touchesBottom);

    const double areaRatio = largestArea / imageArea;
    report.confidence = usedMinAreaRectangle ? 0.58 : 0.76;
    if (areaRatio > 0.985)
        report.confidence -= 0.18;
    else if (areaRatio < 0.35)
        report.confidence -= 0.12;
    if (report.touchedImageEdges >= 2)
        report.confidence -= 0.12;
    if (report.touchedImageEdges >= 3)
        report.confidence -= 0.18;
    report.confidence = std::clamp(report.confidence, 0.0, 1.0);

    report.boundaryStatus = report.confidence >= 0.70
        ? PageBoundaryStatus::Reliable
        : PageBoundaryStatus::Ambiguous;

    if (report.dpiAvailable)
    {
        report.boundaryCandidateSizeMm.width =
            report.boundaryCandidateSizePixels.width * 25.4 / dpiX;
        report.boundaryCandidateSizeMm.height =
            report.boundaryCandidateSizePixels.height * 25.4 / dpiY;
    }

    return report;
}
