#include "page_reconstruction.h"

#include <iostream>
#include <string>

namespace
{
int failures = 0;

void check(bool condition, const char* description)
{
    if (condition)
        return;
    std::cerr << "FAILED: " << description << '\n';
    ++failures;
}

OcrTextWord makeWord(
    const char* text, int x, int y, int width, int height, float confidence
)
{
    OcrTextWord word;
    word.text = text;
    word.boundsPixels = cv::Rect(x, y, width, height);
    word.confidence = confidence;
    return word;
}
}

int main()
{
    cv::Mat image(400, 900, CV_8UC3, cv::Scalar(255, 255, 255));

    OcrPageReport ocr;
    ocr.initialized = true;
    ocr.recognized = true;
    ocr.imageSize = image.size();

    // The first line deliberately looks like the notary-fee sentence that
    // earlier versions silently replaced with a hard-coded "correct" text.
    OcrTextLine statuteLine;
    statuteLine.text = "УЗЕВЕНО СТ. 31 Закону Украни “Про нотариат”.";
    statuteLine.boundsPixels = cv::Rect(30, 40, 820, 55);
    statuteLine.confidence = 83.1f;
    ocr.lines.push_back(statuteLine);
    ocr.words.push_back(makeWord("УЗЕВЕНО", 30, 40, 160, 55, 72.0f));
    ocr.words.push_back(makeWord("СТ.", 210, 40, 60, 55, 85.0f));
    ocr.words.push_back(makeWord("31", 290, 40, 40, 55, 91.0f));
    ocr.words.push_back(makeWord("Закону", 350, 40, 140, 55, 88.0f));
    ocr.words.push_back(makeWord("Украни", 500, 40, 125, 55, 84.0f));
    ocr.words.push_back(makeWord("“Про", 635, 40, 85, 55, 82.0f));
    ocr.words.push_back(makeWord("нотариат”.", 730, 40, 150, 55, 81.0f));

    // The registry line contains the OCR spelling that earlier versions
    // silently corrected in a line containing the numero sign.
    OcrTextLine registryLine;
    registryLine.text = "веєстровано в реєстрі за № 460";
    registryLine.boundsPixels = cv::Rect(30, 140, 620, 52);
    registryLine.confidence = 84.5f;
    ocr.lines.push_back(registryLine);
    ocr.words.push_back(makeWord("веєстровано", 30, 140, 205, 52, 81.0f));
    ocr.words.push_back(makeWord("в", 245, 140, 20, 52, 90.0f));
    ocr.words.push_back(makeWord("реєстрі", 275, 140, 130, 52, 85.0f));
    ocr.words.push_back(makeWord("за", 415, 140, 45, 52, 90.0f));
    ocr.words.push_back(makeWord("№", 470, 140, 35, 52, 89.0f));
    ocr.words.push_back(makeWord("460", 515, 140, 70, 52, 83.0f));

    // A low-confidence line is not typeset. Its words must be listed for the
    // operator instead of silently disappearing.
    OcrTextLine doubtfulLine;
    doubtfulLine.text = "о п";
    doubtfulLine.boundsPixels = cv::Rect(30, 250, 50, 25);
    doubtfulLine.confidence = 35.5f;
    ocr.lines.push_back(doubtfulLine);
    ocr.words.push_back(makeWord("о", 30, 250, 20, 25, 35.0f));
    ocr.words.push_back(makeWord("п", 58, 250, 20, 25, 36.0f));

    PageClassificationReport classification;
    PageReconstructionOptions options;
    options.jobSpec.outputPage = {120.0, 50.0};
    options.jobSpec.printableArea = {0.0, 0.0, 120.0, 50.0};
    options.jobSpec.scalingPolicy = ContentScalingPolicy::FitProportionally;
    options.outputDpi = 300;

    PageReconstructionResult result;
    std::string error;
    const bool built = buildReconstructedPage(
        image, ocr, classification, options, result, &error
    );
    if (!built)
        std::cerr << "Reconstruction error: " << error << '\n';
    check(built, "synthetic page reconstructs successfully");

    check(result.retypesetTextRuns.size() == 2,
        "only the two confident lines are typeset");
    if (result.retypesetTextRuns.size() == 2)
    {
        check(result.retypesetTextRuns[0].text == statuteLine.text,
            "notary-fee-like line is typeset verbatim, not replaced");
        check(result.retypesetTextRuns[1].text == registryLine.text,
            "registry line keeps the OCR spelling without silent correction");
        check(result.retypesetTextRuns[1].text.find("Зареєстровано") == std::string::npos,
            "the old hard-coded registry replacement is absent");
    }

    check(result.omittedLowConfidenceWords == 2,
        "both words of the low-confidence line are counted as omitted");
    check(result.omittedHandwritingWords == 0,
        "synthetic page has no handwriting candidates");

    int lowWordReviews = 0;
    int omittedLineReviews = 0;
    for (const ReconstructionReviewItem& item : result.reviewItems)
    {
        if (item.code == "low_confidence_word")
        {
            ++lowWordReviews;
            check(item.text == "УЗЕВЕНО", "the low-confidence word is reported verbatim");
            check(item.ocrLineNumber == 1, "the review item identifies its OCR line");
            check(item.confidence >= 0.0f && item.confidence < 80.0f,
                "the word confidence is below the review threshold");
        }
        else if (item.code == "omitted_low_confidence_line")
        {
            ++omittedLineReviews;
            check(item.ocrLineNumber == 3, "the omitted word identifies the doubtful line");
            check(item.text == "о" || item.text == "п", "the omitted word text is preserved");
        }
    }
    check(lowWordReviews == 1, "exactly one low-confidence retained word is reported");
    check(omittedLineReviews == 2, "both omitted words are reported for review");
    check(result.reviewItems.size() == 3, "no other synthetic words are flagged");

    if (failures == 0)
        std::cout << "All reconstruction text-policy checks passed.\n";
    return failures == 0 ? 0 : 1;
}
