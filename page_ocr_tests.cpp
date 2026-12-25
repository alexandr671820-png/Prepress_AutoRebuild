#include "page_ocr.h"

#include <opencv2/imgcodecs.hpp>

#include <iostream>
#include <string>

int main(int argc, char* argv[])
{
    if (argc != 4)
    {
        std::cerr << "Usage: PrepressAutoRebuildOcrTests <scan.tiff> <tessdata-dir> <tesseract.exe>\n";
        return 2;
    }

    const cv::Mat image = cv::imread(argv[1], cv::IMREAD_UNCHANGED);
    if (image.empty())
    {
        std::cerr << "FAILED: could not open the OCR sample scan.\n";
        return 1;
    }

    OcrOptions options;
    options.tessdataDirectory = argv[2];
    options.tesseractExecutable = argv[3];
    options.languages = "ukr+rus";
    options.sourceDpi = 300;

    const OcrPageReport report = recognizePageText(image, options);
    if (!report.initialized || !report.recognized)
    {
        std::cerr << "FAILED: OCR initialization or recognition failed: "
                  << report.error << '\n';
        return 1;
    }
    if (report.lines.empty())
    {
        std::cerr << "FAILED: OCR returned no text lines for page17.tiff.\n";
        return 1;
    }

    for (const OcrTextLine& line : report.lines)
    {
        const cv::Rect imageBounds(0, 0, image.cols, image.rows);
        if (line.boundsPixels.empty() ||
            (line.boundsPixels & imageBounds) != line.boundsPixels ||
            line.text.empty() || line.confidence < 0.0f || line.confidence > 100.0f)
        {
            std::cerr << "FAILED: OCR line has invalid text, coordinates, or confidence.\n";
            return 1;
        }
    }

    std::cout << "OCR recognized " << report.lines.size()
              << " text lines with pixel bounds and confidence scores.\n";
    return 0;
}
