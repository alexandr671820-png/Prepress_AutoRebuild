#include "page_classification.h"
#include "page_ocr.h"
#include "page_reconstruction.h"
#include "page_segmentation.h"

#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <iostream>
#include <string>

namespace
{
int failures = 0;

void check(bool condition, const std::string& description)
{
    if (condition)
        return;
    std::cerr << "FAILED: " << description << '\n';
    ++failures;
}
}

int main(int argc, char* argv[])
{
    if (argc != 4)
    {
        std::cerr << "Usage: PrepressAutoRebuildPipelineRegressionTests "
                     "<source-dir> <tessdata-dir> <tesseract.exe>\n";
        return 2;
    }

    const std::filesystem::path sourceDirectory = argv[1];
    for (const char* fileName : {"page17.tiff", "page18.tiff"})
    {
        const std::filesystem::path scanPath = sourceDirectory / "test" / fileName;
        const cv::Mat image = cv::imread(scanPath.u8string(), cv::IMREAD_UNCHANGED);
        if (image.empty())
        {
            std::cerr << "FAILED: could not load " << scanPath.u8string() << '\n';
            ++failures;
            continue;
        }

        OcrOptions ocrOptions;
        ocrOptions.tessdataDirectory = argv[2];
        ocrOptions.tesseractExecutable = argv[3];
        ocrOptions.languages = "ukr+rus";
        ocrOptions.sourceDpi = 300;
        const OcrPageReport ocr = recognizePageText(image, ocrOptions);
        check(ocr.initialized && ocr.recognized,
            std::string(fileName) + ": OCR completes");
        if (!ocr.recognized)
            continue;
        check(!ocr.lines.empty() && !ocr.words.empty(),
            std::string(fileName) + ": OCR returns lines and words");

        const PageSegmentationReport segmentation = analyzePageSegments(image);
        const PageClassificationReport classification =
            classifyPageObjects(ocr, segmentation);

        PageReconstructionOptions reconstructionOptions;
        reconstructionOptions.jobSpec.outputPage = {210.0, 297.0};
        reconstructionOptions.jobSpec.printableArea = {0.0, 0.0, 210.0, 297.0};
        reconstructionOptions.jobSpec.scalingPolicy =
            ContentScalingPolicy::FitProportionally;
        reconstructionOptions.outputDpi = 300;

        PageReconstructionResult result;
        std::string error;
        const bool built = buildReconstructedPage(
            image, ocr, classification, reconstructionOptions, result, &error
        );
        if (!built)
            std::cerr << "Reconstruction error for " << fileName << ": " << error << '\n';
        check(built, std::string(fileName) + ": reconstruction succeeds");
        if (!built)
            continue;

        check(!result.retypesetTextRuns.empty(),
            std::string(fileName) + ": text runs are recorded for audit");
        check(!result.reviewItems.empty(),
            std::string(fileName) + ": doubtful or omitted words are reported");

        bool lowConfidenceWordReview = false;
        bool omittedLowConfidenceLineReview = false;
        for (const ReconstructionReviewItem& item : result.reviewItems)
        {
            if (item.code == "low_confidence_word")
            {
                lowConfidenceWordReview = true;
                check(item.confidence < 80.0f,
                    std::string(fileName) + ": low-confidence review item is under threshold");
            }
            if (item.code == "omitted_low_confidence_line")
                omittedLowConfidenceLineReview = true;
        }

        if (std::string(fileName) == "page18.tiff")
        {
            check(result.omittedLowConfidenceWords > 0,
                "page18: low-confidence printed words are omitted and counted");
            check(omittedLowConfidenceLineReview,
                "page18: omitted low-confidence words are listed for review");
            check(lowConfidenceWordReview,
                "page18: retained low-confidence words are listed for review");

            bool oldReplacementFound = false;
            for (const ReconstructionTextRun& run : result.retypesetTextRuns)
            {
                if (run.text.find("Стягнуто плату згідно ст. 31") != std::string::npos)
                    oldReplacementFound = true;
            }
            check(!oldReplacementFound,
                "page18: the old silently injected notary-fee sentence is absent");
        }
    }

    if (failures == 0)
        std::cout << "Pipeline regressions for page17 and page18 passed.\n";
    return failures == 0 ? 0 : 1;
}
