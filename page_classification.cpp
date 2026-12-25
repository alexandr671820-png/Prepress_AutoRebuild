#include "page_classification.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace
{
constexpr int objectKindCount = 6;

const char* kindName(PageObjectKind kind)
{
    switch (kind)
    {
    case PageObjectKind::PrintedText: return "printed_text";
    case PageObjectKind::HandwritingCandidate: return "handwriting_candidate";
    case PageObjectKind::StampCandidate: return "stamp_candidate";
    case PageObjectKind::GraphicCandidate: return "graphic_candidate";
    case PageObjectKind::TableCandidate: return "table_candidate";
    case PageObjectKind::RuleCandidate: return "rule_candidate";
    default: return "unknown";
    }
}

const char* kindPrefix(PageObjectKind kind)
{
    switch (kind)
    {
    case PageObjectKind::PrintedText: return "P";
    case PageObjectKind::HandwritingCandidate: return "H";
    case PageObjectKind::StampCandidate: return "S";
    case PageObjectKind::GraphicCandidate: return "G";
    case PageObjectKind::TableCandidate: return "T";
    case PageObjectKind::RuleCandidate: return "R";
    default: return "?";
    }
}

cv::Scalar kindColor(PageObjectKind kind)
{
    switch (kind)
    {
    case PageObjectKind::PrintedText: return cv::Scalar(40, 170, 35);
    case PageObjectKind::HandwritingCandidate: return cv::Scalar(200, 35, 180);
    case PageObjectKind::StampCandidate: return cv::Scalar(30, 30, 220);
    case PageObjectKind::GraphicCandidate: return cv::Scalar(230, 145, 20);
    case PageObjectKind::TableCandidate: return cv::Scalar(220, 110, 0);
    case PageObjectKind::RuleCandidate: return cv::Scalar(125, 125, 125);
    default: return cv::Scalar(0, 0, 0);
    }
}

int kindIndex(PageObjectKind kind)
{
    return static_cast<int>(kind);
}

bool mapSegmentKind(SegmentKind segmentKind, PageObjectKind& objectKind)
{
    switch (segmentKind)
    {
    case SegmentKind::HandwritingCandidate:
        objectKind = PageObjectKind::HandwritingCandidate;
        return true;
    case SegmentKind::StampCandidate:
        objectKind = PageObjectKind::StampCandidate;
        return true;
    case SegmentKind::GraphicCandidate:
        objectKind = PageObjectKind::GraphicCandidate;
        return true;
    case SegmentKind::TableCandidate:
        objectKind = PageObjectKind::TableCandidate;
        return true;
    case SegmentKind::RuleCandidate:
        objectKind = PageObjectKind::RuleCandidate;
        return true;
    case SegmentKind::PrintedTextLine:
    case SegmentKind::PrintedTextBlock:
    default:
        return false;
    }
}

bool isRegistryNumberHandwriting(
    const cv::Rect& bounds,
    const OcrPageReport& ocrReport,
    std::string& ocrHint
)
{
    if (bounds.empty())
        return false;

    for (const OcrTextLine& line : ocrReport.lines)
    {
        if (line.text.find("№") == std::string::npos)
            continue;
        const cv::Rect lineOverlap = bounds & line.boundsPixels;
        if (static_cast<double>(lineOverlap.area()) /
            std::max(1, bounds.area()) < 0.25)
        {
            continue;
        }

        const OcrTextWord* numberSign = nullptr;
        for (const OcrTextWord& word : ocrReport.words)
        {
            if (word.text.find("№") == std::string::npos)
                continue;
            const int verticalOverlap = std::max(0, std::min(
                word.boundsPixels.y + word.boundsPixels.height,
                line.boundsPixels.y + line.boundsPixels.height) -
                std::max(word.boundsPixels.y, line.boundsPixels.y));
            if (verticalOverlap >= std::min(word.boundsPixels.height,
                line.boundsPixels.height) / 2)
            {
                numberSign = &word;
                break;
            }
        }

        const int candidateCenterX = bounds.x + bounds.width / 2;
        if (numberSign && candidateCenterX <=
            numberSign->boundsPixels.x + numberSign->boundsPixels.width / 2)
        {
            continue;
        }
        if (!numberSign && candidateCenterX <=
            line.boundsPixels.x + line.boundsPixels.width / 2)
        {
            continue;
        }

        const int numberStartX = numberSign
            ? numberSign->boundsPixels.x + numberSign->boundsPixels.width / 2
            : line.boundsPixels.x + line.boundsPixels.width / 2;
        if (bounds.x < numberStartX - line.boundsPixels.height / 2 ||
            bounds.x > numberStartX + line.boundsPixels.height * 4 ||
            bounds.height < line.boundsPixels.height * 0.35 ||
            bounds.height > line.boundsPixels.height * 1.9 ||
            bounds.width < line.boundsPixels.height * 0.45 ||
            bounds.width > line.boundsPixels.height * 3.5)
        {
            continue;
        }

        const OcrTextWord* nearestAfterNumberSign = nullptr;
        double nearestDistance = std::numeric_limits<double>::max();
        for (const OcrTextWord& word : ocrReport.words)
        {
            if (&word == numberSign || word.boundsPixels.x < numberStartX ||
                word.text.empty())
            {
                continue;
            }
            const int verticalOverlap = std::max(0, std::min(
                word.boundsPixels.y + word.boundsPixels.height,
                line.boundsPixels.y + line.boundsPixels.height) -
                std::max(word.boundsPixels.y, line.boundsPixels.y));
            if (verticalOverlap < std::min(word.boundsPixels.height,
                line.boundsPixels.height) / 2)
            {
                continue;
            }

            const double distance = std::abs(
                (word.boundsPixels.x + word.boundsPixels.width / 2.0) - candidateCenterX);
            if (distance < nearestDistance)
            {
                nearestDistance = distance;
                nearestAfterNumberSign = &word;
            }
        }

        if (nearestAfterNumberSign)
            ocrHint = nearestAfterNumberSign->text;
        return true;
    }
    return false;
}

bool isResidualSignatureStroke(
    const cv::Rect& bounds,
    const OcrPageReport& ocrReport,
    const PageSegmentationReport& segmentationReport
)
{
    if (bounds.empty() || ocrReport.words.empty())
        return false;

    std::vector<int> wordHeights;
    for (const OcrTextWord& word : ocrReport.words)
    {
        if (word.confidence >= 60.0f && word.boundsPixels.height > 0)
            wordHeights.push_back(word.boundsPixels.height);
    }
    if (wordHeights.empty())
        return false;
    std::sort(wordHeights.begin(), wordHeights.end());
    const int typicalWordHeight = wordHeights[wordHeights.size() / 2];
    if (bounds.height < typicalWordHeight * 2.4 ||
        bounds.width < typicalWordHeight * 2.2 ||
        bounds.width > bounds.height * 1.15)
    {
        return false;
    }

    for (const SegmentRegion& region : segmentationReport.regions)
    {
        if (region.kind != SegmentKind::StampCandidate)
            continue;
        const int stampRight = region.boundsPixels.x + region.boundsPixels.width;
        const int horizontalGap = bounds.x - stampRight;
        const double relativeY = static_cast<double>(bounds.y - region.boundsPixels.y) /
            std::max(1, region.boundsPixels.height);
        if (horizontalGap >= -typicalWordHeight &&
            horizontalGap <= typicalWordHeight * 6 &&
            relativeY >= 0.18 && relativeY <= 1.0)
        {
            return true;
        }
    }
    return false;
}

std::string jsonEscape(const std::string& value)
{
    std::ostringstream escaped;
    for (const unsigned char character : value)
    {
        switch (character)
        {
        case '"': escaped << "\\\""; break;
        case '\\': escaped << "\\\\"; break;
        case '\b': escaped << "\\b"; break;
        case '\f': escaped << "\\f"; break;
        case '\n': escaped << "\\n"; break;
        case '\r': escaped << "\\r"; break;
        case '\t': escaped << "\\t"; break;
        default:
            if (character < 0x20)
            {
                escaped << "\\u00" << std::hex << std::setw(2)
                        << std::setfill('0') << static_cast<int>(character)
                        << std::dec;
            }
            else
            {
                escaped << static_cast<char>(character);
            }
        }
    }
    return escaped.str();
}

cv::Mat toBgr8(const cv::Mat& image)
{
    cv::Mat bgr;
    if (image.channels() == 1)
        cv::cvtColor(image, bgr, cv::COLOR_GRAY2BGR);
    else if (image.channels() == 4)
        cv::cvtColor(image, bgr, cv::COLOR_BGRA2BGR);
    else if (image.channels() == 3)
        bgr = image;
    else
        cv::cvtColor(image, bgr, cv::COLOR_GRAY2BGR);

    if (bgr.depth() == CV_8U)
        return bgr.clone();

    cv::Mat bgr8;
    if (bgr.depth() == CV_16U)
        bgr.convertTo(bgr8, CV_8U, 1.0 / 257.0);
    else
        cv::normalize(bgr, bgr8, 0, 255, cv::NORM_MINMAX, CV_8U);
    return bgr8;
}

void drawLegend(cv::Mat& image, double scale, int thickness)
{
    const std::array<std::pair<PageObjectKind, const char*>, objectKindCount> entries = {{
        {PageObjectKind::PrintedText, "P printed"},
        {PageObjectKind::HandwritingCandidate, "H handwriting"},
        {PageObjectKind::StampCandidate, "S stamp"},
        {PageObjectKind::GraphicCandidate, "G graphic"},
        {PageObjectKind::TableCandidate, "T table"},
        {PageObjectKind::RuleCandidate, "R rule"}
    }};

    const double fontScale = std::max(0.55, scale * 0.72);
    const int labelThickness = std::max(1, thickness / 2);
    const int rowHeight = std::max(25, cvRound(32 * fontScale));
    const int columnWidth = std::max(200, cvRound(245 * fontScale));
    const int panelWidth = std::min(columnWidth * 2 + 20, image.cols - 36);
    const int panelHeight = std::min(rowHeight * 3 + 18, image.rows - 36);
    const int originX = 18;
    const int originY = 18;

    cv::rectangle(image, cv::Rect(originX, originY, panelWidth, panelHeight),
        cv::Scalar(255, 255, 255), cv::FILLED);
    cv::rectangle(image, cv::Rect(originX, originY, panelWidth, panelHeight),
        cv::Scalar(150, 150, 150), std::max(1, thickness / 2));

    for (size_t index = 0; index < entries.size(); ++index)
    {
        const int column = static_cast<int>(index / 3);
        const int row = static_cast<int>(index % 3);
        const int x = originX + 10 + column * columnWidth;
        const int y = originY + 8 + (row + 1) * rowHeight - 5;
        cv::rectangle(image, cv::Point(x, y - rowHeight + 7),
            cv::Point(x + 15, y + 1), kindColor(entries[index].first), cv::FILLED);
        cv::putText(image, entries[index].second, cv::Point(x + 22, y),
            cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(30, 30, 30),
            labelThickness, cv::LINE_AA);
    }
}

void drawObjectLabel(cv::Mat& image, const ClassifiedPageObject& object, int thickness, double scale)
{
    std::ostringstream label;
    label << kindPrefix(object.kind) << object.classSequence;
    if (object.kind == PageObjectKind::PrintedText && object.confidenceIsPercent)
        label << " " << std::fixed << std::setprecision(0) << object.confidence << "%";

    int baseline = 0;
    const int labelThickness = std::max(1, thickness / 2);
    const cv::Size textSize = cv::getTextSize(
        label.str(), cv::FONT_HERSHEY_SIMPLEX, scale, labelThickness, &baseline
    );
    const int x = std::clamp(object.boundsPixels.x, 0,
        std::max(0, image.cols - textSize.width - 8));
    const int y = object.boundsPixels.y - textSize.height - baseline - 8;
    const int top = std::max(0, y);
    const int bottom = std::min(image.rows - 1,
        std::max(top + textSize.height + baseline + 8, object.boundsPixels.y));
    cv::rectangle(image, cv::Point(x, top),
        cv::Point(std::min(image.cols - 1, x + textSize.width + 8), bottom),
        cv::Scalar(255, 255, 255), cv::FILLED);
    cv::putText(image, label.str(), cv::Point(x + 4, top + textSize.height + 3),
        cv::FONT_HERSHEY_SIMPLEX, scale, kindColor(object.kind),
        labelThickness, cv::LINE_AA);
}
}

PageClassificationReport classifyPageObjects(
    const OcrPageReport& ocrReport,
    const PageSegmentationReport& segmentationReport
)
{
    PageClassificationReport report;
    std::array<int, objectKindCount> sequences{};

    std::vector<int> wordHeights;
    wordHeights.reserve(ocrReport.words.size());
    for (const OcrTextWord& word : ocrReport.words)
    {
        if (word.boundsPixels.height > 0)
            wordHeights.push_back(word.boundsPixels.height);
    }
    std::sort(wordHeights.begin(), wordHeights.end());
    const int typicalWordHeight = wordHeights.empty()
        ? 0
        : wordHeights[wordHeights.size() / 2];
    const int tallWordThreshold = std::max(70, cvRound(typicalWordHeight * 1.7));

    for (const OcrTextLine& line : ocrReport.lines)
    {
        ClassifiedPageObject object;
        object.kind = PageObjectKind::PrintedText;
        object.classSequence = ++sequences[kindIndex(object.kind)];
        object.boundsPixels = line.boundsPixels;
        object.confidence = line.confidence;
        object.confidenceIsPercent = true;
        object.text = line.text;
        report.objects.push_back(std::move(object));
    }

    for (const SegmentRegion& region : segmentationReport.regions)
    {
        PageObjectKind kind;
        if (!mapSegmentKind(region.kind, kind))
            continue;

        std::string registryNumberOcrHint;
        const bool registryNumberHandwriting = kind == PageObjectKind::GraphicCandidate &&
            isRegistryNumberHandwriting(region.boundsPixels, ocrReport,
                registryNumberOcrHint);
        const bool signatureStroke = kind == PageObjectKind::GraphicCandidate &&
            isResidualSignatureStroke(region.boundsPixels, ocrReport,
                segmentationReport);
        if (registryNumberHandwriting || signatureStroke)
            kind = PageObjectKind::HandwritingCandidate;

        if (kind == PageObjectKind::HandwritingCandidate)
        {
            bool isRecognizedPrintedToken = false;
            for (const OcrTextWord& word : ocrReport.words)
            {
                const cv::Rect overlap = region.boundsPixels & word.boundsPixels;
                const double overlapRatio = static_cast<double>(overlap.area()) /
                    std::max(1, region.boundsPixels.area());
                if (word.confidence >= 60.0f && overlapRatio >= 0.60)
                {
                    isRecognizedPrintedToken = true;
                    break;
                }
            }
            if (isRecognizedPrintedToken)
                continue;
        }

        ClassifiedPageObject object;
        object.kind = kind;
        object.classSequence = ++sequences[kindIndex(kind)];
        object.boundsPixels = region.boundsPixels;
        if (kind == PageObjectKind::StampCandidate &&
            region.boundsPixels.x + region.boundsPixels.width >=
                ocrReport.imageSize.width * 0.92 &&
            region.boundsPixels.y >= ocrReport.imageSize.height * 0.45)
        {
            const int paddingX = cvRound(region.boundsPixels.width * 0.18);
            const int paddingY = cvRound(region.boundsPixels.height * 0.18);
            object.boundsPixels = cv::Rect(
                region.boundsPixels.x - paddingX,
                region.boundsPixels.y - paddingY,
                region.boundsPixels.width + paddingX * 2,
                region.boundsPixels.height + paddingY * 2
            ) & cv::Rect(0, 0, ocrReport.imageSize.width, ocrReport.imageSize.height);
        }
        object.confidence = region.confidence;
        if (kind == PageObjectKind::HandwritingCandidate)
        {
            object.reason = registryNumberHandwriting
                ? "handwritten_registry_number_after_no_symbol"
                : (signatureStroke
                    ? "signature_stroke_near_stamp_candidate"
                    : "residual_shape_candidate");
            object.ocrHint = registryNumberOcrHint;
        }

        for (size_t lineIndex = 0; lineIndex < ocrReport.lines.size(); ++lineIndex)
        {
            const cv::Rect overlap = region.boundsPixels & ocrReport.lines[lineIndex].boundsPixels;
            const double overlapRatio = static_cast<double>(overlap.area()) /
                std::max(1, region.boundsPixels.area());
            if (!overlap.empty() && (overlapRatio >= 0.05 || overlap.area() >= 150))
                object.intersectsTextLines.push_back(static_cast<int>(lineIndex + 1));
        }

        report.objects.push_back(std::move(object));
    }

    for (const OcrTextWord& word : ocrReport.words)
    {
        const bool numericToken = !word.text.empty() && std::all_of(
            word.text.begin(), word.text.end(),
            [](unsigned char character) { return std::isdigit(character) != 0; }
        );
        if (!numericToken || word.confidence >= 40.0f ||
            word.boundsPixels.height < tallWordThreshold)
        {
            continue;
        }

        bool mergedWithExistingCandidate = false;
        for (ClassifiedPageObject& object : report.objects)
        {
            if (object.kind != PageObjectKind::HandwritingCandidate)
                continue;
            const cv::Rect overlap = object.boundsPixels & word.boundsPixels;
            const double overlapRatio = static_cast<double>(overlap.area()) /
                std::max(1, word.boundsPixels.area());
            if (overlapRatio >= 0.25)
            {
                object.boundsPixels |= word.boundsPixels;
                object.ocrHint = word.text;
                object.reason = "residual_shape_and_low_confidence_tall_numeric_token";
                object.confidence = word.confidence;
                object.confidenceIsPercent = true;
                mergedWithExistingCandidate = true;
                break;
            }
        }
        if (mergedWithExistingCandidate)
            continue;

        ClassifiedPageObject object;
        object.kind = PageObjectKind::HandwritingCandidate;
        object.classSequence = ++sequences[kindIndex(object.kind)];
        object.boundsPixels = word.boundsPixels;
        object.confidence = word.confidence;
        object.confidenceIsPercent = true;
        object.ocrHint = word.text;
        object.reason = "low_confidence_tall_numeric_token";
        for (size_t lineIndex = 0; lineIndex < ocrReport.lines.size(); ++lineIndex)
        {
            const cv::Rect overlap = word.boundsPixels & ocrReport.lines[lineIndex].boundsPixels;
            const double overlapRatio = static_cast<double>(overlap.area()) /
                std::max(1, word.boundsPixels.area());
            if (!overlap.empty() && (overlapRatio >= 0.05 || overlap.area() >= 150))
                object.intersectsTextLines.push_back(static_cast<int>(lineIndex + 1));
        }
        report.objects.push_back(std::move(object));
    }

    std::stable_sort(report.objects.begin(), report.objects.end(),
        [](const ClassifiedPageObject& first, const ClassifiedPageObject& second) {
            if (first.kind != second.kind)
                return first.kind < second.kind;
            if (first.boundsPixels.y != second.boundsPixels.y)
                return first.boundsPixels.y < second.boundsPixels.y;
            return first.boundsPixels.x < second.boundsPixels.x;
        });
    return report;
}

cv::Mat drawPageClassificationOverlay(
    const cv::Mat& image,
    const PageClassificationReport& report
)
{
    if (image.empty())
        return {};

    cv::Mat overlay = toBgr8(image);
    const int thickness = std::max(2, std::min(image.cols, image.rows) / 700);
    const double labelScale = std::max(0.65, std::min(image.cols, image.rows) / 2500.0);

    for (const ClassifiedPageObject& object : report.objects)
    {
        cv::rectangle(overlay, object.boundsPixels, kindColor(object.kind), thickness, cv::LINE_AA);
        if (object.kind != PageObjectKind::RuleCandidate)
            drawObjectLabel(overlay, object, thickness, labelScale);
    }

    drawLegend(overlay, labelScale, thickness);
    return overlay;
}

bool savePageClassificationJson(
    const std::filesystem::path& path,
    const std::string& sourceName,
    const cv::Size& imageSize,
    const PageClassificationReport& report,
    double dpiX,
    double dpiY,
    std::string* errorMessage
)
{
    std::ofstream output(path, std::ios::binary);
    if (!output)
    {
        if (errorMessage)
            *errorMessage = "Could not create classification report: " + path.u8string();
        return false;
    }

    std::array<int, objectKindCount> counts{};
    for (const ClassifiedPageObject& object : report.objects)
        ++counts[kindIndex(object.kind)];

    const bool hasDpi = std::isfinite(dpiX) && std::isfinite(dpiY) && dpiX > 0.0 && dpiY > 0.0;
    output << "{\n"
           << "  \"schemaVersion\": 1,\n"
           << "  \"source\": \"" << jsonEscape(sourceName) << "\",\n"
           << "  \"imagePixels\": {\"width\": " << imageSize.width
           << ", \"height\": " << imageSize.height << "},\n"
           << "  \"dpi\": ";
    if (hasDpi)
        output << "{\"x\": " << dpiX << ", \"y\": " << dpiY << "},\n";
    else
        output << "null,\n";

    output << "  \"summary\": {"
           << "\"printedTextLines\": " << counts[kindIndex(PageObjectKind::PrintedText)] << ", "
           << "\"handwritingCandidates\": " << counts[kindIndex(PageObjectKind::HandwritingCandidate)] << ", "
           << "\"stampCandidates\": " << counts[kindIndex(PageObjectKind::StampCandidate)] << ", "
           << "\"graphicCandidates\": " << counts[kindIndex(PageObjectKind::GraphicCandidate)] << ", "
           << "\"tableCandidates\": " << counts[kindIndex(PageObjectKind::TableCandidate)] << ", "
           << "\"ruleCandidates\": " << counts[kindIndex(PageObjectKind::RuleCandidate)] << "},\n"
           << "  \"objects\": [\n";

    for (size_t index = 0; index < report.objects.size(); ++index)
    {
        const ClassifiedPageObject& object = report.objects[index];
        output << "    {\"id\": \"" << kindPrefix(object.kind) << object.classSequence
               << "\", \"class\": \"" << kindName(object.kind)
               << "\", \"confidence\": " << std::fixed
               << std::setprecision(object.confidenceIsPercent ? 1 : 2) << object.confidence
               << ", \"confidenceScale\": \""
               << (object.confidenceIsPercent ? "percent" : "heuristic_0_to_1")
               << "\", \"bboxPixels\": {\"x\": " << object.boundsPixels.x
               << ", \"y\": " << object.boundsPixels.y
               << ", \"width\": " << object.boundsPixels.width
               << ", \"height\": " << object.boundsPixels.height << "}";

        if (!object.text.empty())
            output << ", \"text\": \"" << jsonEscape(object.text) << "\"";
        if (!object.ocrHint.empty())
            output << ", \"ocrHint\": \"" << jsonEscape(object.ocrHint) << "\"";
        if (!object.reason.empty())
            output << ", \"reason\": \"" << jsonEscape(object.reason) << "\"";

        if (hasDpi)
        {
            output << ", \"bboxMm\": {\"x\": " << object.boundsPixels.x * 25.4 / dpiX
                   << ", \"y\": " << object.boundsPixels.y * 25.4 / dpiY
                   << ", \"width\": " << object.boundsPixels.width * 25.4 / dpiX
                   << ", \"height\": " << object.boundsPixels.height * 25.4 / dpiY << "}";
        }

        output << ", \"intersectsTextLines\": [";
        for (size_t related = 0; related < object.intersectsTextLines.size(); ++related)
        {
            if (related != 0)
                output << ", ";
            output << object.intersectsTextLines[related];
        }
        output << "]}" << (index + 1 == report.objects.size() ? "\n" : ",\n");
    }
    output << "  ]\n}\n";

    if (!output)
    {
        if (errorMessage)
            *errorMessage = "Failed while writing classification report: " + path.u8string();
        return false;
    }
    return true;
}
