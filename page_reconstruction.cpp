#include "page_reconstruction.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <utility>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace
{
constexpr float kReviewWordConfidenceThreshold = 80.0f;
constexpr float kMinimumRetypesetLineConfidence = 50.0f;

std::wstring utf8ToWide(const std::string& text)
{
    if (text.empty())
        return {};
    const int required = MultiByteToWideChar(
        CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()), nullptr, 0
    );
    if (required <= 0)
        return {};
    std::wstring result(static_cast<size_t>(required), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()),
        result.data(), required);
    return result;
}

std::string wideToUtf8(const std::wstring& text)
{
    if (text.empty())
        return {};
    const int required = WideCharToMultiByte(
        CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()),
        nullptr, 0, nullptr, nullptr
    );
    if (required <= 0)
        return {};
    std::string result(static_cast<size_t>(required), '\0');
    WideCharToMultiByte(
        CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()),
        result.data(), required, nullptr, nullptr
    );
    return result;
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
                escaped << "\\u00" << std::hex << std::setw(2)
                        << std::setfill('0') << static_cast<int>(character) << std::dec;
            else
                escaped << static_cast<char>(character);
        }
    }
    return escaped.str();
}

bool isHandwritingOcrWord(
    const OcrTextWord& word,
    const PageClassificationReport& classification
)
{
    for (const ClassifiedPageObject& object : classification.objects)
    {
        if (object.kind != PageObjectKind::HandwritingCandidate || object.ocrHint.empty())
            continue;
        if (word.text != object.ocrHint)
            continue;

        const cv::Rect overlap = word.boundsPixels & object.boundsPixels;
        const double overlapRatio = static_cast<double>(overlap.area()) /
            std::max(1, word.boundsPixels.area());
        if (overlapRatio >= 0.35)
            return true;
    }
    return false;
}

bool isReconstructedPrintedWord(
    const OcrTextWord& word,
    const OcrPageReport& ocrReport,
    const PageClassificationReport& classification
)
{
    if (isHandwritingOcrWord(word, classification))
        return false;

    for (const OcrTextLine& line : ocrReport.lines)
    {
        if (line.confidence < 50.0f)
            continue;
        const int overlap = std::max(0, std::min(
            word.boundsPixels.y + word.boundsPixels.height,
            line.boundsPixels.y + line.boundsPixels.height) -
            std::max(word.boundsPixels.y, line.boundsPixels.y));
        if (static_cast<double>(overlap) /
            std::max(1, word.boundsPixels.height) >= 0.35)
        {
            return true;
        }
    }
    return false;
}

cv::Rect mapSourceRect(
    const cv::Rect& sourceRect,
    double scale,
    double offsetX,
    double offsetY,
    const cv::Size& targetSize
)
{
    const int x1 = cvRound(offsetX + sourceRect.x * scale);
    const int y1 = cvRound(offsetY + sourceRect.y * scale);
    const int x2 = cvRound(offsetX + (sourceRect.x + sourceRect.width) * scale);
    const int y2 = cvRound(offsetY + (sourceRect.y + sourceRect.height) * scale);
    return cv::Rect(x1, y1, std::max(1, x2 - x1), std::max(1, y2 - y1)) &
        cv::Rect(0, 0, targetSize.width, targetSize.height);
}

struct ReconstructionLine
{
    const OcrTextLine* source = nullptr;
    int sourceLineNumber = 0;
    std::vector<const OcrTextWord*> words;
    std::vector<const OcrTextWord*> printedWords;
    bool containsHandwriting = false;
    bool pageNumber = false;
    bool italicText = false;
    int sourceBaseline = 0;
};

int median(std::vector<int> values)
{
    if (values.empty())
        return 0;
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if (values.size() % 2 != 0)
        return values[middle];
    return (values[middle - 1] + values[middle]) / 2;
}

std::optional<bool> inferItalicText(
    const cv::Mat& sourceImage,
    const cv::Rect& lineBounds
)
{
    const cv::Rect clipped = lineBounds & cv::Rect(0, 0,
        sourceImage.cols, sourceImage.rows);
    if (clipped.height < 18 || clipped.width < 30)
        return std::nullopt;

    cv::Mat gray;
    if (sourceImage.channels() == 1)
        gray = sourceImage(clipped);
    else if (sourceImage.channels() == 4)
        cv::cvtColor(sourceImage(clipped), gray, cv::COLOR_BGRA2GRAY);
    else
        cv::cvtColor(sourceImage(clipped), gray, cv::COLOR_BGR2GRAY);

    cv::Mat binary;
    cv::adaptiveThreshold(gray, binary, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
        cv::THRESH_BINARY_INV, 25, 8);
    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(binary, labels, stats,
        centroids, 8, CV_32S);

    std::vector<double> slants;
    for (int component = 1; component < count; ++component)
    {
        const int x = stats.at<int>(component, cv::CC_STAT_LEFT);
        const int y = stats.at<int>(component, cv::CC_STAT_TOP);
        const int width = stats.at<int>(component, cv::CC_STAT_WIDTH);
        const int height = stats.at<int>(component, cv::CC_STAT_HEIGHT);
        const int area = stats.at<int>(component, cv::CC_STAT_AREA);
        if (height < clipped.height * 0.35 || width > height * 1.2 || area < 8)
            continue;

        double topX = 0.0;
        double bottomX = 0.0;
        int topCount = 0;
        int bottomCount = 0;
        const int splitY = y + height / 2;
        for (int py = y; py < y + height; ++py)
        {
            for (int px = x; px < x + width; ++px)
            {
                if (labels.at<int>(py, px) != component)
                    continue;
                if (py < splitY)
                {
                    topX += px;
                    ++topCount;
                }
                else
                {
                    bottomX += px;
                    ++bottomCount;
                }
            }
        }
        if (topCount < 2 || bottomCount < 2)
            continue;
        const double topMean = topX / topCount;
        const double bottomMean = bottomX / bottomCount;
        slants.push_back((topMean - bottomMean) / std::max(1, height));
    }

    if (slants.size() < 3)
        return std::nullopt;
    std::sort(slants.begin(), slants.end());
    const double medianSlant = slants[slants.size() / 2];
    return medianSlant > 0.055;
}

std::vector<ReconstructionLine> makeReconstructionLines(
    const OcrPageReport& ocrReport,
    const PageClassificationReport& classification,
    const cv::Mat& sourceImage,
    bool fallbackItalic
)
{
    std::vector<ReconstructionLine> lines(ocrReport.lines.size());
    for (size_t index = 0; index < ocrReport.lines.size(); ++index)
    {
        lines[index].source = &ocrReport.lines[index];
        lines[index].sourceLineNumber = static_cast<int>(index) + 1;
    }

    for (const OcrTextWord& word : ocrReport.words)
    {
        size_t bestLine = lines.size();
        double bestScore = -1.0;
        const double wordCenter = word.boundsPixels.y + word.boundsPixels.height * 0.5;
        for (size_t index = 0; index < lines.size(); ++index)
        {
            const cv::Rect& lineBounds = lines[index].source->boundsPixels;
            const int overlap = std::max(0, std::min(
                word.boundsPixels.y + word.boundsPixels.height,
                lineBounds.y + lineBounds.height) - std::max(word.boundsPixels.y, lineBounds.y));
            const double overlapRatio = static_cast<double>(overlap) /
                std::max(1, word.boundsPixels.height);
            const double centerDistance = std::abs(wordCenter -
                (lineBounds.y + lineBounds.height * 0.5));
            const double score = overlapRatio - centerDistance /
                std::max(1, lineBounds.height) * 0.01;
            if (score > bestScore)
            {
                bestScore = score;
                bestLine = index;
            }
        }
        if (bestLine == lines.size())
            continue;

        ReconstructionLine& line = lines[bestLine];
        line.words.push_back(&word);
        if (isHandwritingOcrWord(word, classification))
            line.containsHandwriting = true;
        else
            line.printedWords.push_back(&word);
    }

    for (ReconstructionLine& line : lines)
    {
        const auto byX = [](const OcrTextWord* left, const OcrTextWord* right) {
            return left->boundsPixels.x < right->boundsPixels.x;
        };
        std::sort(line.words.begin(), line.words.end(), byX);
        std::sort(line.printedWords.begin(), line.printedWords.end(), byX);

        std::vector<int> wordBottoms;
        for (const OcrTextWord* word : line.printedWords)
            wordBottoms.push_back(word->boundsPixels.y + word->boundsPixels.height);
        line.sourceBaseline = wordBottoms.empty()
            ? line.source->boundsPixels.y + line.source->boundsPixels.height
            : median(std::move(wordBottoms));

        const bool digitsOnly = line.printedWords.size() == 1 &&
            !line.printedWords.front()->text.empty() &&
            std::all_of(line.printedWords.front()->text.begin(),
                line.printedWords.front()->text.end(), [](unsigned char value) {
                    return value >= '0' && value <= '9';
                });
        line.pageNumber = digitsOnly && line.source->boundsPixels.y >
            ocrReport.imageSize.height * 0.75 &&
            line.source->boundsPixels.width < ocrReport.imageSize.width * 0.1;
        line.italicText = inferItalicText(sourceImage,
            line.source->boundsPixels).value_or(fallbackItalic);
    }

    int italicVotes = 0;
    int uprightVotes = 0;
    for (const ReconstructionLine& line : lines)
    {
        if (line.source->confidence < 60.0f || line.containsHandwriting ||
            line.pageNumber || line.printedWords.empty())
            continue;
        if (line.italicText)
            ++italicVotes;
        else
            ++uprightVotes;
    }
    const bool pageItalic = italicVotes > uprightVotes;
    for (ReconstructionLine& line : lines)
        line.italicText = pageItalic;
    return lines;
}

HFONT createTextFont(
    HDC deviceContext,
    int fontHeight,
    const PageReconstructionOptions& options,
    bool italicText,
    HGDIOBJ& previousFont
)
{
    HFONT font = CreateFontW(
        -std::max(8, fontHeight),
        0,
        0,
        0,
        FW_NORMAL,
        italicText ? TRUE : FALSE,
        FALSE,
        FALSE,
        DEFAULT_CHARSET,
        OUT_TT_PRECIS,
        CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY,
        DEFAULT_PITCH | FF_ROMAN,
        options.fontFamily.c_str()
    );
    if (font)
        previousFont = SelectObject(deviceContext, font);
    return font;
}

int measureCommonFontHeight(
    const std::vector<ReconstructionLine>& lines,
    const OcrPageReport& ocrReport,
    const PageClassificationReport& classification,
    double scale
)
{
    std::vector<int> lineHeights;
    for (const ReconstructionLine& line : lines)
    {
        if (line.source->confidence < 60.0f || line.containsHandwriting ||
            line.pageNumber || line.printedWords.empty())
            continue;
        lineHeights.push_back(cvRound(line.source->boundsPixels.height * scale));
    }
    if (lineHeights.empty())
    {
        for (const OcrTextWord& word : ocrReport.words)
        {
            if (word.confidence >= 60.0f &&
                !isHandwritingOcrWord(word, classification))
                lineHeights.push_back(cvRound(word.boundsPixels.height * scale));
        }
    }

    // The OCR line box already follows the source glyph height. Do not inflate
    // it: the fitted page transform alone determines the output glyph size.
    return std::max(8, cvRound(median(std::move(lineHeights))));
}

int drawTextAtBaseline(
    HDC deviceContext,
    const std::wstring& text,
    int x,
    int baseline,
    int targetWidth,
    int fontHeight,
    const PageReconstructionOptions& options,
    bool italicText
)
{
    if (text.empty())
        return 0;

    HGDIOBJ previousFont = nullptr;
    HFONT font = createTextFont(deviceContext, fontHeight, options,
        italicText, previousFont);
    if (!font)
        return 0;

    TEXTMETRICW metrics{};
    GetTextMetricsW(deviceContext, &metrics);
    SIZE extent{};
    GetTextExtentPoint32W(deviceContext, text.c_str(),
        static_cast<int>(text.size()), &extent);

    const double horizontalScale = extent.cx > targetWidth && targetWidth > 0
        ? std::max(0.72, static_cast<double>(targetWidth) / extent.cx)
        : 1.0;
    SetTextColor(deviceContext, RGB(8, 8, 8));
    SetBkMode(deviceContext, TRANSPARENT);

    const int oldGraphicsMode = SetGraphicsMode(deviceContext, GM_ADVANCED);
    XFORM oldTransform{};
    const bool hasOldTransform = GetWorldTransform(deviceContext, &oldTransform) != FALSE;
    if (horizontalScale < 0.999 && oldGraphicsMode != 0)
    {
        XFORM transform{};
        transform.eM11 = static_cast<FLOAT>(horizontalScale);
        transform.eM22 = 1.0f;
        transform.eDx = static_cast<FLOAT>(x * (1.0 - horizontalScale));
        transform.eDy = 0.0f;
        SetWorldTransform(deviceContext, &transform);
    }
    TextOutW(deviceContext, x,
        baseline - metrics.tmAscent - metrics.tmDescent, text.c_str(),
        static_cast<int>(text.size()));
    if (hasOldTransform)
        SetWorldTransform(deviceContext, &oldTransform);
    if (oldGraphicsMode != 0)
        SetGraphicsMode(deviceContext, oldGraphicsMode);

    SelectObject(deviceContext, previousFont);
    DeleteObject(font);
    return 1;
}

std::wstring joinWords(const std::vector<const OcrTextWord*>& words)
{
    std::wstring text;
    for (const OcrTextWord* word : words)
    {
        std::wstring wideWord = utf8ToWide(word->text);
        if (wideWord.empty())
            continue;
        if (!text.empty())
            text.push_back(L' ');
        text += wideWord;
    }
    return text;
}

int drawReconstructionLines(
    HDC deviceContext,
    const cv::Mat& sourceImage,
    const OcrPageReport& ocrReport,
    const PageClassificationReport& classification,
    const PageReconstructionOptions& options,
    PageReconstructionResult& result
)
{
    const std::vector<ReconstructionLine> lines =
        makeReconstructionLines(ocrReport, classification, sourceImage,
            options.italicText);
    const int commonFontHeight = measureCommonFontHeight(lines, ocrReport,
        classification, result.scale);
    result.commonFontHeightPixels = commonFontHeight;
    int placedWords = 0;

    for (const ReconstructionLine& line : lines)
    {
        if (line.printedWords.empty())
            continue;
        if (line.source->confidence < kMinimumRetypesetLineConfidence)
        {
            result.omittedLowConfidenceWords +=
                static_cast<int>(line.printedWords.size());
            for (const OcrTextWord* word : line.printedWords)
            {
                result.reviewItems.push_back({
                    line.sourceLineNumber,
                    "omitted_low_confidence_line",
                    word->text,
                    word->confidence,
                    word->boundsPixels
                });
            }
            continue;
        }

        const int fontHeight = line.pageNumber
            ? std::max(8, cvRound(line.source->boundsPixels.height * result.scale * 0.9))
            : commonFontHeight;
        const int baseline = cvRound(result.offsetYPixels +
            line.sourceBaseline * result.scale);
        std::vector<const OcrTextWord*> run;
        const auto flushRun = [&]() {
            if (run.empty())
                return;
            const std::wstring text = joinWords(run);
            const int x = cvRound(result.offsetXPixels +
                run.front()->boundsPixels.x * result.scale);
            const int sourceRight = run.back()->boundsPixels.x +
                run.back()->boundsPixels.width;
            int sourceWidth = std::max(1, sourceRight - run.front()->boundsPixels.x);
            if (run.size() == line.printedWords.size() &&
                !line.containsHandwriting)
                sourceWidth = line.source->boundsPixels.width;
            const int targetWidth = std::max(1, cvRound(sourceWidth * result.scale));
            result.retypesetTextRuns.push_back({
                line.sourceLineNumber,
                wideToUtf8(text),
                line.source->confidence
            });
            for (const OcrTextWord* word : run)
            {
                if (word->confidence < kReviewWordConfidenceThreshold)
                {
                    result.reviewItems.push_back({
                        line.sourceLineNumber,
                        "low_confidence_word",
                        word->text,
                        word->confidence,
                        word->boundsPixels
                    });
                }
            }
            placedWords += drawTextAtBaseline(deviceContext, text, x, baseline,
                targetWidth, fontHeight, options, line.italicText) *
                static_cast<int>(run.size());
            run.clear();
        };

        for (const OcrTextWord* word : line.words)
        {
            if (isHandwritingOcrWord(*word, classification))
            {
                flushRun();
                continue;
            }
            run.push_back(word);
        }
        flushRun();
    }
    return placedWords;
}

bool writePdfObject(std::ofstream& output, const std::string& body)
{
    output << body;
    return static_cast<bool>(output);
}
}

bool buildReconstructedPage(
    const cv::Mat& sourceImage,
    const OcrPageReport& ocrReport,
    const PageClassificationReport& classificationReport,
    const PageReconstructionOptions& options,
    PageReconstructionResult& result,
    std::string* errorMessage
)
{
    const auto fail = [&](const std::string& message) {
        if (errorMessage)
            *errorMessage = message;
        return false;
    };

    if (sourceImage.empty() || !ocrReport.recognized || ocrReport.words.empty())
        return fail("The source image or OCR word data is unavailable.");
    if (options.outputDpi < 72 || options.outputDpi > 1200)
        return fail("Reconstruction DPI must be between 72 and 1200.");

    const double pixelsPerMm = options.outputDpi / 25.4;
    const cv::Size targetSize(
        cvRound(options.jobSpec.outputPage.width * pixelsPerMm),
        cvRound(options.jobSpec.outputPage.height * pixelsPerMm)
    );
    if (targetSize.width <= 0 || targetSize.height <= 0)
        return fail("The customer page size is invalid.");

    cv::Mat dibImage;
    BITMAPINFO bitmapInfo{};
    bitmapInfo.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bitmapInfo.bmiHeader.biWidth = targetSize.width;
    bitmapInfo.bmiHeader.biHeight = -targetSize.height;
    bitmapInfo.bmiHeader.biPlanes = 1;
    bitmapInfo.bmiHeader.biBitCount = 32;
    bitmapInfo.bmiHeader.biCompression = BI_RGB;

    HDC screenDc = GetDC(nullptr);
    if (!screenDc)
        return fail("Could not create a Windows drawing context.");
    HDC memoryDc = CreateCompatibleDC(screenDc);
    void* dibBits = nullptr;
    HBITMAP bitmap = memoryDc
        ? CreateDIBSection(screenDc, &bitmapInfo, DIB_RGB_COLORS, &dibBits, nullptr, 0)
        : nullptr;
    if (!memoryDc || !bitmap || !dibBits)
    {
        if (bitmap) DeleteObject(bitmap);
        if (memoryDc) DeleteDC(memoryDc);
        ReleaseDC(nullptr, screenDc);
        return fail("Could not allocate the reconstruction page bitmap.");
    }

    HGDIOBJ oldBitmap = SelectObject(memoryDc, bitmap);
    const size_t dibStride = static_cast<size_t>(targetSize.width) * 4;
    std::memset(dibBits, 255, dibStride * static_cast<size_t>(targetSize.height));

    const double areaX = options.jobSpec.printableArea.x * pixelsPerMm;
    const double areaY = options.jobSpec.printableArea.y * pixelsPerMm;
    const double areaWidth = options.jobSpec.printableArea.width * pixelsPerMm;
    const double areaHeight = options.jobSpec.printableArea.height * pixelsPerMm;
    const double scaleX = areaWidth / sourceImage.cols;
    const double scaleY = areaHeight / sourceImage.rows;
    result.scale = options.jobSpec.scalingPolicy == ContentScalingPolicy::PreservePhysicalScale
        ? 1.0
        : std::min(scaleX, scaleY);
    if (!std::isfinite(result.scale) || result.scale <= 0.0)
    {
        SelectObject(memoryDc, oldBitmap);
        DeleteObject(bitmap);
        DeleteDC(memoryDc);
        ReleaseDC(nullptr, screenDc);
        return fail("The customer printable area cannot contain the source page.");
    }

    const double placedWidth = sourceImage.cols * result.scale;
    const double placedHeight = sourceImage.rows * result.scale;
    result.offsetXPixels = areaX + (areaWidth - placedWidth) / 2.0;
    result.offsetYPixels = areaY + (areaHeight - placedHeight) / 2.0;
    if (options.jobSpec.scalingPolicy == ContentScalingPolicy::PreservePhysicalScale)
    {
        result.offsetXPixels = areaX;
        result.offsetYPixels = areaY;
    }

    // Place masked seal ink into the page bitmap first. OCR text is then
    // drawn over it so printed words stay visible where they cross a seal.
    cv::Mat stampPage(targetSize.height, targetSize.width, CV_8UC4,
        dibBits, dibStride);
    for (const ClassifiedPageObject& object : classificationReport.objects)
    {
        if (object.kind != PageObjectKind::StampCandidate)
            continue;
        const cv::Rect sourceBounds = object.boundsPixels & cv::Rect(0, 0,
            sourceImage.cols, sourceImage.rows);
        const cv::Rect targetBounds = mapSourceRect(sourceBounds, result.scale,
            result.offsetXPixels, result.offsetYPixels, targetSize);
        if (sourceBounds.empty() || targetBounds.empty())
            continue;

        const cv::Mat sourceCrop = sourceImage(sourceBounds);
        cv::Mat cropBgr;
        cv::Mat stampGray;
        if (sourceCrop.channels() == 1)
        {
            cv::cvtColor(sourceCrop, cropBgr, cv::COLOR_GRAY2BGR);
            stampGray = sourceCrop;
        }
        else if (sourceCrop.channels() == 4)
        {
            cv::cvtColor(sourceCrop, cropBgr, cv::COLOR_BGRA2BGR);
            cv::cvtColor(sourceCrop, stampGray, cv::COLOR_BGRA2GRAY);
        }
        else
        {
            cropBgr = sourceCrop;
            cv::cvtColor(sourceCrop, stampGray, cv::COLOR_BGR2GRAY);
        }

        cv::Mat stampInkMask;
        cv::threshold(stampGray, stampInkMask, 0, 255,
            cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
        for (const OcrTextWord& word : ocrReport.words)
        {
            if (!isReconstructedPrintedWord(word, ocrReport,
                classificationReport))
            {
                continue;
            }
            const cv::Rect wordBounds = word.boundsPixels & sourceBounds;
            if (wordBounds.empty())
                continue;
            const int padding = 8;
            const cv::Rect localBounds(
                wordBounds.x - sourceBounds.x - padding,
                wordBounds.y - sourceBounds.y - padding,
                wordBounds.width + padding * 2,
                wordBounds.height + padding * 2
            );
            const cv::Rect clippedLocal = localBounds &
                cv::Rect(0, 0, stampInkMask.cols, stampInkMask.rows);
            if (!clippedLocal.empty())
                stampInkMask(clippedLocal).setTo(0);
        }

        // OCR can miss the left edge of words that cross a seal. Clear a
        // wider line band there so source lettering is not copied underneath
        // its newly typeset replacement.
        for (const OcrTextLine& line : ocrReport.lines)
        {
            if (line.confidence < 50.0f)
                continue;
            int paddingLeft = 0;
            if (line.text.find("№") != std::string::npos)
                paddingLeft = line.boundsPixels.height * 2;
            if (paddingLeft == 0)
                continue;

            const int paddingY = 8;
            const cv::Rect localBounds(
                line.boundsPixels.x - sourceBounds.x - paddingLeft,
                line.boundsPixels.y - sourceBounds.y - paddingY,
                line.boundsPixels.width + paddingLeft,
                line.boundsPixels.height + paddingY * 2
            );
            const cv::Rect clippedLocal = localBounds &
                cv::Rect(0, 0, stampInkMask.cols, stampInkMask.rows);
            if (!clippedLocal.empty())
                stampInkMask(clippedLocal).setTo(0);
        }

        cv::Mat resizedBgr, resizedMask, resizedBgra;
        cv::resize(cropBgr, resizedBgr, targetBounds.size(), 0.0, 0.0,
            cv::INTER_CUBIC);
        cv::resize(stampInkMask, resizedMask, targetBounds.size(), 0.0, 0.0,
            cv::INTER_NEAREST);
        cv::cvtColor(resizedBgr, resizedBgra, cv::COLOR_BGR2BGRA);
        resizedBgra.copyTo(stampPage(targetBounds), resizedMask);
    }

    result.omittedHandwritingWords = 0;
    result.omittedLowConfidenceWords = 0;
    result.tracedHandwritingObjects = 0;
    result.vectorTraces.clear();
    result.retypesetTextRuns.clear();
    result.reviewItems.clear();
    for (const OcrTextWord& word : ocrReport.words)
    {
        if (isHandwritingOcrWord(word, classificationReport))
        {
            ++result.omittedHandwritingWords;
            result.reviewItems.push_back({
                0,
                "handwriting_not_retypeset",
                word.text,
                word.confidence,
                word.boundsPixels
            });
        }
    }
    result.placedTextWords = drawReconstructionLines(memoryDc, sourceImage,
        ocrReport, classificationReport, options, result);

    cv::Mat bgra(targetSize.height, targetSize.width, CV_8UC4, dibBits, dibStride);
    cv::cvtColor(bgra, result.preview, cv::COLOR_BGRA2BGR);
    SelectObject(memoryDc, oldBitmap);
    DeleteObject(bitmap);
    DeleteDC(memoryDc);
    ReleaseDC(nullptr, screenDc);

    for (const ClassifiedPageObject& object : classificationReport.objects)
    {
        if (object.kind != PageObjectKind::HandwritingCandidate)
            continue;

        const cv::Rect sourceBounds = object.boundsPixels & cv::Rect(0, 0,
            sourceImage.cols, sourceImage.rows);
        const cv::Rect targetBounds = mapSourceRect(sourceBounds, result.scale,
            result.offsetXPixels, result.offsetYPixels, targetSize);
        if (sourceBounds.empty() || targetBounds.empty())
            continue;

        cv::Mat sourceCrop = sourceImage(sourceBounds);
        if (object.kind == PageObjectKind::HandwritingCandidate)
        {
            cv::Mat gray;
            if (sourceCrop.channels() == 1)
                gray = sourceCrop;
            else if (sourceCrop.channels() == 4)
                cv::cvtColor(sourceCrop, gray, cv::COLOR_BGRA2GRAY);
            else
                cv::cvtColor(sourceCrop, gray, cv::COLOR_BGR2GRAY);

            cv::Mat inkMask;
            cv::threshold(gray, inkMask, 0, 255,
                cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
            if (object.reason == "signature_stroke_near_stamp_candidate")
            {
                for (const OcrTextWord& word : ocrReport.words)
                {
                    if (!isReconstructedPrintedWord(word, ocrReport,
                        classificationReport))
                        continue;
                    const cv::Rect wordBounds = word.boundsPixels & sourceBounds;
                    if (wordBounds.empty())
                        continue;
                    const int padding = 8;
                    const cv::Rect localBounds(
                        wordBounds.x - sourceBounds.x - padding,
                        wordBounds.y - sourceBounds.y - padding,
                        wordBounds.width + padding * 2,
                        wordBounds.height + padding * 2
                    );
                    const cv::Rect clippedLocal = localBounds &
                        cv::Rect(0, 0, inkMask.cols, inkMask.rows);
                    if (!clippedLocal.empty())
                        inkMask(clippedLocal).setTo(0);
                }
            }
            cv::Mat labels, stats, centroids;
            const int componentCount = cv::connectedComponentsWithStats(
                inkMask, labels, stats, centroids, 8, CV_32S);
            for (int component = 1; component < componentCount; ++component)
            {
                if (stats.at<int>(component, cv::CC_STAT_AREA) >= 3)
                    continue;
                for (int y = 0; y < labels.rows; ++y)
                {
                    int* labelRow = labels.ptr<int>(y);
                    unsigned char* maskRow = inkMask.ptr<unsigned char>(y);
                    for (int x = 0; x < labels.cols; ++x)
                    {
                        if (labelRow[x] == component)
                            maskRow[x] = 0;
                    }
                }
            }

            cv::Mat scaledMask;
            cv::resize(inkMask, scaledMask, targetBounds.size(), 0.0, 0.0,
                cv::INTER_NEAREST);
            cv::Mat pageRegion = result.preview(targetBounds);
            pageRegion.setTo(cv::Scalar(0, 0, 0), scaledMask);

            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(inkMask.clone(), contours, cv::RETR_LIST,
                cv::CHAIN_APPROX_SIMPLE);
            int addedSubpaths = 0;
            for (const std::vector<cv::Point>& contour : contours)
            {
                if (contour.size() < 3 || std::abs(cv::contourArea(contour)) < 1.0)
                    continue;
                std::vector<cv::Point> simplified;
                cv::approxPolyDP(contour, simplified, 0.45, true);
                if (simplified.size() < 3)
                    continue;

                std::vector<cv::Point> targetPath;
                targetPath.reserve(simplified.size());
                for (const cv::Point& point : simplified)
                {
                    targetPath.emplace_back(
                        cvRound(result.offsetXPixels +
                            (sourceBounds.x + point.x) * result.scale),
                        cvRound(result.offsetYPixels +
                            (sourceBounds.y + point.y) * result.scale)
                    );
                }
                result.vectorTraces.push_back(std::move(targetPath));
                ++addedSubpaths;
            }
            if (addedSubpaths > 0)
                ++result.tracedHandwritingObjects;
        }
    }

    return true;
}

bool writeSingleImagePdf(
    const std::filesystem::path& path,
    const cv::Mat& image,
    double pageWidthMm,
    double pageHeightMm,
    std::string* errorMessage,
    const std::vector<std::vector<cv::Point>>& vectorTraces
)
{
    const auto fail = [&](const std::string& message) {
        if (errorMessage)
            *errorMessage = message;
        return false;
    };
    if (image.empty() || pageWidthMm <= 0.0 || pageHeightMm <= 0.0)
        return fail("The image or PDF page size is invalid.");

    cv::Mat bgr;
    if (image.channels() == 1)
        cv::cvtColor(image, bgr, cv::COLOR_GRAY2BGR);
    else if (image.channels() == 4)
        cv::cvtColor(image, bgr, cv::COLOR_BGRA2BGR);
    else
        bgr = image;

    std::vector<unsigned char> jpeg;
    if (!cv::imencode(".jpg", bgr, jpeg, {cv::IMWRITE_JPEG_QUALITY, 98}))
        return fail("OpenCV could not encode the page image for PDF.");

    std::ostringstream content;
    const double pageWidthPoints = pageWidthMm * 72.0 / 25.4;
    const double pageHeightPoints = pageHeightMm * 72.0 / 25.4;
    content << "q\n" << std::fixed << std::setprecision(4)
            << pageWidthPoints << " 0 0 " << pageHeightPoints << " 0 0 cm\n"
            << "/Im0 Do\nQ\n";
    if (!vectorTraces.empty())
    {
        const double pointsPerPixelX = pageWidthPoints / bgr.cols;
        const double pointsPerPixelY = pageHeightPoints / bgr.rows;
        content << "0 0 0 rg\n";
        for (const std::vector<cv::Point>& path : vectorTraces)
        {
            if (path.size() < 3)
                continue;
            const auto writePoint = [&](const cv::Point& point, const char* op) {
                const double x = point.x * pointsPerPixelX;
                const double y = pageHeightPoints - point.y * pointsPerPixelY;
                content << x << " " << y << " " << op << "\n";
            };
            writePoint(path.front(), "m");
            for (size_t pointIndex = 1; pointIndex < path.size(); ++pointIndex)
                writePoint(path[pointIndex], "l");
            content << "h\n";
        }
        content << "f*\n";
    }
    const std::string contentStream = content.str();

    std::ofstream output(path, std::ios::binary);
    if (!output)
        return fail("Could not create the reconstruction PDF: " + path.u8string());

    output << "%PDF-1.4\n";
    const char binaryMarker[] = {'%', static_cast<char>(0xE2), static_cast<char>(0xE3),
        static_cast<char>(0xCF), static_cast<char>(0xD3), '\n'};
    output.write(binaryMarker, sizeof(binaryMarker));

    std::vector<std::streamoff> offsets(6, 0);
    offsets[1] = output.tellp();
    writePdfObject(output, "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    offsets[2] = output.tellp();
    writePdfObject(output, "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    std::ostringstream pageObject;
    pageObject << "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "
        << std::fixed << std::setprecision(4) << pageWidthPoints << " "
        << pageHeightPoints << "] /Resources << /XObject << /Im0 4 0 R >> >> "
        << "/Contents 5 0 R >>\nendobj\n";
    offsets[3] = output.tellp();
    writePdfObject(output, pageObject.str());

    std::ostringstream imageDictionary;
    imageDictionary << "4 0 obj\n<< /Type /XObject /Subtype /Image /Width "
        << bgr.cols << " /Height " << bgr.rows
        << " /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length "
        << jpeg.size() << " >>\nstream\n";
    offsets[4] = output.tellp();
    writePdfObject(output, imageDictionary.str());
    output.write(reinterpret_cast<const char*>(jpeg.data()),
        static_cast<std::streamsize>(jpeg.size()));
    output << "\nendstream\nendobj\n";

    std::ostringstream contentDictionary;
    contentDictionary << "5 0 obj\n<< /Length " << contentStream.size()
        << " >>\nstream\n" << contentStream << "endstream\nendobj\n";
    offsets[5] = output.tellp();
    writePdfObject(output, contentDictionary.str());

    const std::streamoff xrefOffset = output.tellp();
    output << "xref\n0 6\n0000000000 65535 f \n";
    for (size_t index = 1; index < offsets.size(); ++index)
        output << std::setw(10) << std::setfill('0') << offsets[index]
               << " 00000 n \n";
    output << "trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n"
           << xrefOffset << "\n%%EOF\n";

    if (!output)
        return fail("Writing the reconstruction PDF failed.");
    return true;
}

bool saveReconstructionJson(
    const std::filesystem::path& path,
    const std::string& sourceName,
    const PageReconstructionOptions& options,
    const PageReconstructionResult& result,
    std::string* errorMessage
)
{
    std::ofstream output(path, std::ios::binary);
    if (!output)
    {
        if (errorMessage)
            *errorMessage = "Could not create reconstruction JSON: " + path.u8string();
        return false;
    }

    output << "{\n"
           << "  \"schemaVersion\": 1,\n"
           << "  \"source\": \"" << jsonEscape(sourceName) << "\",\n"
           << "  \"outputPageMm\": {\"width\": " << options.jobSpec.outputPage.width
           << ", \"height\": " << options.jobSpec.outputPage.height << "},\n"
           << "  \"printableAreaMm\": {\"x\": " << options.jobSpec.printableArea.x
           << ", \"y\": " << options.jobSpec.printableArea.y
           << ", \"width\": " << options.jobSpec.printableArea.width
           << ", \"height\": " << options.jobSpec.printableArea.height << "},\n"
           << "  \"scalingPolicy\": \""
           << (options.jobSpec.scalingPolicy == ContentScalingPolicy::PreservePhysicalScale
                ? "preserve_physical_scale" : "fit_proportionally") << "\",\n"
           << "  \"outputDpi\": " << options.outputDpi << ",\n"
           << "  \"fitScale\": " << std::setprecision(6) << result.scale << ",\n"
           << "  \"offsetPixels\": {\"x\": " << result.offsetXPixels
           << ", \"y\": " << result.offsetYPixels << "},\n"
           << "  \"placedTextWords\": " << result.placedTextWords << ",\n"
           << "  \"omittedHandwritingWords\": " << result.omittedHandwritingWords << ",\n"
           << "  \"omittedLowConfidenceWords\": " << result.omittedLowConfidenceWords << ",\n"
           << "  \"commonFontHeightPixels\": " << result.commonFontHeightPixels << ",\n"
           << "  \"tracedHandwritingObjects\": " << result.tracedHandwritingObjects << ",\n"
           << "  \"vectorTraceSubpaths\": " << result.vectorTraces.size() << ",\n"
           << "  \"pdfTextIsRasterized\": true,\n"
           << "  \"retypesetTextRuns\": [\n";
    for (size_t index = 0; index < result.retypesetTextRuns.size(); ++index)
    {
        const ReconstructionTextRun& run = result.retypesetTextRuns[index];
        output << "    {\"ocrLineNumber\": " << run.ocrLineNumber
               << ", \"text\": \"" << jsonEscape(run.text)
               << "\", \"confidence\": " << std::fixed << std::setprecision(1)
               << run.confidence << "}"
               << (index + 1 == result.retypesetTextRuns.size() ? "\n" : ",\n");
    }
    output << "  ],\n  \"reviewItems\": [\n";
    for (size_t index = 0; index < result.reviewItems.size(); ++index)
    {
        const ReconstructionReviewItem& item = result.reviewItems[index];
        output << "    {\"ocrLineNumber\": " << item.ocrLineNumber
               << ", \"code\": \"" << jsonEscape(item.code)
               << "\", \"text\": \"" << jsonEscape(item.text)
               << "\", \"confidence\": " << std::fixed << std::setprecision(1)
               << item.confidence
               << ", \"bboxPixels\": {\"x\": " << item.boundsPixels.x
               << ", \"y\": " << item.boundsPixels.y
               << ", \"width\": " << item.boundsPixels.width
               << ", \"height\": " << item.boundsPixels.height << "}}"
               << (index + 1 == result.reviewItems.size() ? "\n" : ",\n");
    }
    output << "  ]\n}\n";

    if (!output)
    {
        if (errorMessage)
            *errorMessage = "Writing the reconstruction JSON failed: " + path.u8string();
        return false;
    }
    return true;
}
