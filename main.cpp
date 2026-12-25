
#include <windows.h>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "page_geometry.h"
#include "page_ocr.h"
#include "page_segmentation.h"
#include "page_classification.h"
#include "page_reconstruction.h"

#include <tiffio.h>

#include <cstdio>
#include <cstdint>
#include <cwchar>
#include <cmath>
#include <climits>
#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

// ======================================================
// КОНСОЛЬНЫЙ ВЫВОД
// ======================================================

void print(const wchar_t* text)
{
    DWORD written = 0;

    WriteConsoleW(
        GetStdHandle(STD_OUTPUT_HANDLE),
        text,
        static_cast<DWORD>(wcslen(text)),
        &written,
        nullptr
    );
}

void printNumber(const wchar_t* label, long long value)
{
    wchar_t buffer[256];

    swprintf_s(buffer, 256, L"%ls%lld\n", label, value);

    print(buffer);
}

void printDecimal(const wchar_t* label, double value)
{
    wchar_t buffer[256];

    swprintf_s(buffer, 256, L"%ls%.2f\n", label, value);

    print(buffer);
}

std::wstring utf8ToWide(const std::string& text)
{
    if (text.empty())
        return {};

    const int required = MultiByteToWideChar(
        CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()), nullptr, 0
    );
    if (required <= 0)
        return L"[текст OCR недоступен]";

    std::wstring result(static_cast<size_t>(required), L'\0');
    MultiByteToWideChar(
        CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()),
        result.data(), required
    );
    return result;
}

struct CommandOptions
{
    bool runOcr = false;
    std::string languages = "ukr+rus";
    std::filesystem::path tesseractExecutable;
    std::filesystem::path outputDirectory;
    std::filesystem::path tessdataDirectory;
    CustomerJobSpec jobSpec;
    bool createLayoutPdf = false;
    bool hasPageSize = false;
    bool hasPrintableArea = false;
    bool hasScalingPolicy = false;
};

bool parseFiniteDouble(const std::wstring& text, double& value)
{
    try
    {
        size_t consumed = 0;
        value = std::stod(text, &consumed);
        return consumed == text.size() && std::isfinite(value);
    }
    catch (const std::exception&)
    {
        return false;
    }
}

bool parseCommandOptions(int argc, wchar_t* argv[], CommandOptions& options)
{
    for (int index = 2; index < argc; ++index)
    {
        const std::wstring argument = argv[index];
        if (argument == L"--ocr")
        {
            options.runOcr = true;
        }
        else if (argument == L"--lang" && index + 1 < argc)
        {
            const std::wstring language = argv[++index];
            options.languages.assign(language.begin(), language.end());
            if (options.languages.empty())
                return false;
        }
        else if (argument == L"--output-dir" && index + 1 < argc)
        {
            options.outputDirectory = argv[++index];
        }
        else if (argument == L"--tessdata" && index + 1 < argc)
        {
            options.tessdataDirectory = argv[++index];
        }
        else if (argument == L"--tesseract" && index + 1 < argc)
        {
            options.tesseractExecutable = argv[++index];
        }
        else if (argument == L"--layout-pdf")
        {
            options.createLayoutPdf = true;
        }
        else if (argument == L"--page-mm" && index + 2 < argc)
        {
            double width = 0.0;
            double height = 0.0;
            if (!parseFiniteDouble(argv[++index], width) ||
                !parseFiniteDouble(argv[++index], height))
            {
                print(L"Некорректный размер страницы после --page-mm.\n");
                return false;
            }
            options.jobSpec.outputPage = {width, height};
            options.hasPageSize = true;
        }
        else if (argument == L"--printable-mm" && index + 4 < argc)
        {
            double x = 0.0;
            double y = 0.0;
            double width = 0.0;
            double height = 0.0;
            if (!parseFiniteDouble(argv[++index], x) ||
                !parseFiniteDouble(argv[++index], y) ||
                !parseFiniteDouble(argv[++index], width) ||
                !parseFiniteDouble(argv[++index], height))
            {
                print(L"Некорректная печатная область после --printable-mm.\n");
                return false;
            }
            options.jobSpec.printableArea = {x, y, width, height};
            options.hasPrintableArea = true;
        }
        else if (argument == L"--scale-policy" && index + 1 < argc)
        {
            const std::wstring policy = argv[++index];
            if (policy == L"fit")
                options.jobSpec.scalingPolicy = ContentScalingPolicy::FitProportionally;
            else if (policy == L"preserve")
                options.jobSpec.scalingPolicy = ContentScalingPolicy::PreservePhysicalScale;
            else
            {
                print(L"--scale-policy принимает значения fit или preserve.\n");
                return false;
            }
            options.hasScalingPolicy = true;
        }
        else
        {
            print(L"Неизвестный параметр или отсутствует его значение.\n");
            return false;
        }
    }
    return true;
}

void printUsage()
{
    print(L"Использование:\n");
    print(L"  PrepressAutoRebuild.exe <scan.tif> [--ocr] [--lang ukr+rus]\n");
    print(L"      [--tesseract <tesseract.exe>] [--tessdata <папка>]\n");
    print(L"      [--output-dir <папка>]\n");
    print(L"      [--layout-pdf --page-mm W H --printable-mm X Y W H --scale-policy fit|preserve]\n");
    print(L"Без --ocr выводится анализ геометрии и сегментации.\n");
}

void makeAbsolutePath(std::filesystem::path& path)
{
    if (path.empty() || path.is_absolute())
        return;

    std::error_code error;
    const std::filesystem::path absolutePath = std::filesystem::absolute(path, error);
    if (!error)
        path = absolutePath;
}

// ======================================================
// УНИВЕРСАЛЬНОЕ ЧТЕНИЕ TIFF ЧЕРЕЗ WINDOWS FILE
// ======================================================

struct TiffFile
{
    FILE* file = nullptr;
};

tmsize_t tiffRead(
    thandle_t handle,
    void* buffer,
    tmsize_t size
)
{
    TiffFile* source = static_cast<TiffFile*>(handle);

    if (!source || !source->file || size <= 0)
        return 0;

    return static_cast<tmsize_t>(
        fread(buffer, 1, static_cast<size_t>(size), source->file)
    );
}

tmsize_t tiffWrite(
    thandle_t,
    void*,
    tmsize_t
)
{
    return 0;
}

toff_t tiffSeek(
    thandle_t handle,
    toff_t offset,
    int origin
)
{
    TiffFile* source = static_cast<TiffFile*>(handle);

    if (!source || !source->file)
        return static_cast<toff_t>(-1);

    if (offset > static_cast<toff_t>(LLONG_MAX))
        return static_cast<toff_t>(-1);

    if (_fseeki64(
        source->file,
        static_cast<__int64>(offset),
        origin
    ) != 0)
    {
        return static_cast<toff_t>(-1);
    }

    const __int64 position = _ftelli64(source->file);

    if (position < 0)
        return static_cast<toff_t>(-1);

    return static_cast<toff_t>(position);
}

int tiffClose(thandle_t handle)
{
    TiffFile* source = static_cast<TiffFile*>(handle);

    if (source && source->file)
    {
        fclose(source->file);
        source->file = nullptr;
    }

    return 0;
}

toff_t tiffSize(thandle_t handle)
{
    TiffFile* source = static_cast<TiffFile*>(handle);

    if (!source || !source->file)
        return 0;

    const __int64 oldPosition = _ftelli64(source->file);

    if (oldPosition < 0)
        return 0;

    if (_fseeki64(source->file, 0, SEEK_END) != 0)
        return 0;

    const __int64 size = _ftelli64(source->file);

    _fseeki64(source->file, oldPosition, SEEK_SET);

    if (size < 0)
        return 0;

    return static_cast<toff_t>(size);
}

int tiffMap(
    thandle_t,
    void**,
    toff_t*
)
{
    return 0;
}

void tiffUnmap(
    thandle_t,
    void*,
    toff_t
)
{
}

// ======================================================
// АНАЛИЗ МЕТАДАННЫХ ОДНОЙ СТРАНИЦЫ
// ======================================================

void printPageGeometry(const PageGeometryReport& report)
{
    print(L"\nГеометрический анализ страницы:\n");
    printNumber(L"Размер изображения X (px): ", report.imagePixels.width);
    printNumber(L"Размер изображения Y (px): ", report.imagePixels.height);

    if (report.dpiAvailable)
    {
        printDecimal(L"Размер кадра X (мм): ", report.imageWidthMm);
        printDecimal(L"Размер кадра Y (мм): ", report.imageHeightMm);
    }
    else
    {
        print(L"Физический размер кадра: неизвестен (нет надёжного DPI).\n");
    }

    print(L"Целевой формат макета берётся из задания заказчика, не из TIFF.\n");

    if (!report.hasBoundaryCandidate)
    {
        print(L"Кандидат границы листа: не найден с достаточной уверенностью.\n");
        print(L"Скан сохраняет исходный размер; автоматическая обрезка и масштабирование не предлагаются.\n");
        return;
    }

    if (report.boundaryStatus == PageBoundaryStatus::Reliable)
        print(L"Кандидат границы листа: найден с высокой уверенностью.\n");
    else
        print(L"Кандидат границы листа: неоднозначен, нужна проверка оператором.\n");

    printDecimal(L"Уверенность (эвристическая): ", report.confidence);
    printNumber(L"Сторон у края кадра сканирования: ", report.touchedImageEdges);
    printDecimal(L"Предполагаемый перекос (градусы): ", report.skewDegrees);
    printDecimal(L"Ширина кандидата границы (px): ", report.boundaryCandidateSizePixels.width);
    printDecimal(L"Высота кандидата границы (px): ", report.boundaryCandidateSizePixels.height);

    if (report.dpiAvailable)
    {
        printDecimal(L"Ширина кандидата границы (мм, не размер PDF): ", report.boundaryCandidateSizeMm.width);
        printDecimal(L"Высота кандидата границы (мм, не размер PDF): ", report.boundaryCandidateSizeMm.height);
    }

    constexpr const wchar_t* cornerNames[] = {
        L"Кандидат: левый верхний угол (px): ",
        L"Кандидат: правый верхний угол (px): ",
        L"Кандидат: правый нижний угол (px): ",
        L"Кандидат: левый нижний угол (px): "
    };

    for (size_t i = 0; i < report.boundaryCorners.size(); ++i)
    {
        wchar_t pointLine[256];
        swprintf_s(
            pointLine,
            256,
            L"%ls%.1f, %.1f\n",
            cornerNames[i],
            report.boundaryCorners[i].x,
            report.boundaryCorners[i].y
        );
        print(pointLine);
    }

    if (report.hasImageToBoundaryTransform)
    {
        if (report.boundaryStatus == PageBoundaryStatus::Reliable)
            print(L"Преобразование координат листа рассчитано.\n");
        else
            print(L"Преобразование рассчитано как кандидат; не применять автоматически.\n");
    }

    if (report.boundaryStatus == PageBoundaryStatus::Ambiguous)
        print(L"Размер формата и границы нельзя считать подтверждёнными.\n");
}

const wchar_t* segmentKindName(SegmentKind kind)
{
    switch (kind)
    {
    case SegmentKind::PrintedTextLine: return L"Кандидат строки печатного текста";
    case SegmentKind::PrintedTextBlock: return L"Кандидат блока печатного текста";
    case SegmentKind::TableCandidate: return L"Кандидат таблицы";
    case SegmentKind::RuleCandidate: return L"Кандидат линии или рамки";
    case SegmentKind::StampCandidate: return L"Кандидат круглой печати/штампа";
    case SegmentKind::HandwritingCandidate: return L"Кандидат рукописного элемента";
    case SegmentKind::GraphicCandidate: return L"Кандидат графического элемента";
    default: return L"Неизвестная область";
    }
}

void printSegmentation(
    const PageSegmentationReport& report,
    double dpiX,
    double dpiY,
    bool dpiAvailable
)
{
    print(L"\nСегментация объектов (ничего не удалено):\n");
    printNumber(L"Связанных компонентов: ", report.connectedComponentCount);
    printNumber(L"Мелких изолированных отметок на проверку: ", report.smallMarkCandidateCount);
    printNumber(L"Найденных областей-кандидатов: ", static_cast<long long>(report.regions.size()));

    int kindCounts[7] = {};
    for (const auto& region : report.regions)
        ++kindCounts[static_cast<int>(region.kind)];
    printNumber(L"Кандидатов строк текста: ", kindCounts[static_cast<int>(SegmentKind::PrintedTextLine)]);
    printNumber(L"Кандидатов текстовых блоков: ", kindCounts[static_cast<int>(SegmentKind::PrintedTextBlock)]);
    printNumber(L"Кандидатов таблиц: ", kindCounts[static_cast<int>(SegmentKind::TableCandidate)]);
    printNumber(L"Кандидатов круглых печатей/штампов: ", kindCounts[static_cast<int>(SegmentKind::StampCandidate)]);
    printNumber(L"Кандидатов рукописных элементов: ", kindCounts[static_cast<int>(SegmentKind::HandwritingCandidate)]);

    constexpr size_t maxPrintedRegions = 30;
    const size_t count = std::min(report.regions.size(), maxPrintedRegions);
    for (size_t i = 0; i < count; ++i)
    {
        const SegmentRegion& region = report.regions[i];
        wchar_t line[512];
        swprintf_s(
            line,
            512,
            L"%ls: X=%d Y=%d W=%d H=%d px; уверенность %.2f\n",
            segmentKindName(region.kind),
            region.boundsPixels.x,
            region.boundsPixels.y,
            region.boundsPixels.width,
            region.boundsPixels.height,
            region.confidence
        );
        print(line);

        if (dpiAvailable)
        {
            wchar_t mmLine[256];
            swprintf_s(
                mmLine,
                256,
                L"    Координаты и размер: X=%.2f Y=%.2f W=%.2f H=%.2f мм\n",
                region.boundsPixels.x * 25.4 / dpiX,
                region.boundsPixels.y * 25.4 / dpiY,
                region.boundsPixels.width * 25.4 / dpiX,
                region.boundsPixels.height * 25.4 / dpiY
            );
            print(mmLine);
        }

        if (region.lineCount > 1)
            printNumber(L"    Строк в блоке-кандидате: ", region.lineCount);
    }

    if (report.regions.size() > maxPrintedRegions)
        print(L"Остальные области-кандидаты не выведены в консоль.\n");

    print(L"Все области сохранены как кандидаты; решение об удалении не принимается.\n");
}

bool analyzeTiffPage(
    TIFF* tiff,
    int pageNumber,
    const cv::Mat& image,
    const std::filesystem::path& sourcePath,
    const CommandOptions& commandOptions
)
{
    uint32_t width = 0;
    uint32_t height = 0;

    float xResolution = 0.0f;
    float yResolution = 0.0f;

    uint16_t resolutionUnit = RESUNIT_INCH;

    print(L"\n----------------------------------------\n");

    printNumber(L"Страница TIFF: ", pageNumber);

    if (!TIFFGetField(tiff, TIFFTAG_IMAGEWIDTH, &width) ||
        !TIFFGetField(tiff, TIFFTAG_IMAGELENGTH, &height))
    {
        print(L"Ошибка: не удалось прочитать размеры страницы.\n");
        return false;
    }

    printNumber(L"Ширина: ", width);
    printNumber(L"Высота: ", height);

    const bool hasX =
        TIFFGetField(tiff, TIFFTAG_XRESOLUTION, &xResolution);

    const bool hasY =
        TIFFGetField(tiff, TIFFTAG_YRESOLUTION, &yResolution);

    TIFFGetFieldDefaulted(
        tiff,
        TIFFTAG_RESOLUTIONUNIT,
        &resolutionUnit
    );

    bool dpiAvailable = hasX && hasY &&
        std::isfinite(xResolution) &&
        std::isfinite(yResolution) &&
        xResolution > 0 &&
        yResolution > 0;

    double dpiX = 0.0;
    double dpiY = 0.0;

    if (!dpiAvailable)
    {
        print(L"Разрешение: отсутствует или некорректно.\n");
        print(L"Физические размеры: определить невозможно.\n");
    }
    else
    {
        dpiX = xResolution;
        dpiY = yResolution;

        if (resolutionUnit == RESUNIT_CENTIMETER)
        {
            dpiX *= 2.54;
            dpiY *= 2.54;
        }
        else if (resolutionUnit != RESUNIT_INCH)
        {
            print(L"Единицы разрешения TIFF не определены.\n");
            print(L"Физические размеры: определить невозможно.\n");
            dpiAvailable = false;
        }

        if (dpiAvailable)
        {
            print(L"\nРазрешение сканирования:\n");
            printDecimal(L"X DPI: ", dpiX);
            printDecimal(L"Y DPI: ", dpiY);
        }
    }

    printPageGeometry(analyzePageGeometry(image, dpiX, dpiY, dpiAvailable));
    const PageSegmentationReport segmentationReport = analyzePageSegments(image);
    printSegmentation(segmentationReport, dpiX, dpiY, dpiAvailable);

    if (!commandOptions.runOcr)
        return true;

    OcrOptions ocrOptions;
    ocrOptions.languages = commandOptions.languages;
    ocrOptions.sourceDpi = dpiAvailable
        ? std::max(70, static_cast<int>(std::lround((dpiX + dpiY) / 2.0)))
        : 300;
    ocrOptions.tessdataDirectory = commandOptions.tessdataDirectory;
    ocrOptions.tesseractExecutable = commandOptions.tesseractExecutable;

    const OcrPageReport ocrReport = recognizePageText(image, ocrOptions);
    print(L"\nOCR печатного текста:\n");
    if (!ocrReport.recognized)
    {
        print(L"Распознавание не выполнено: ");
        const std::wstring error = utf8ToWide(ocrReport.error);
        print(error.c_str());
        print(L"\n");
        return false;
    }

    printNumber(L"Распознанных строк: ", static_cast<long long>(ocrReport.lines.size()));
    for (size_t index = 0; index < ocrReport.lines.size(); ++index)
    {
        const OcrTextLine& line = ocrReport.lines[index];
        wchar_t coordinates[256];
        swprintf_s(
            coordinates,
            256,
            L"Строка %llu: X=%d Y=%d W=%d H=%d px, уверенность %.1f%%; ",
            static_cast<unsigned long long>(index + 1),
            line.boundsPixels.x,
            line.boundsPixels.y,
            line.boundsPixels.width,
            line.boundsPixels.height,
            line.confidence
        );
        print(coordinates);
        const std::wstring text = utf8ToWide(line.text);
        print(text.c_str());
        print(L"\n");
    }

    const PageClassificationReport classificationReport = classifyPageObjects(
        ocrReport,
        segmentationReport
    );
    print(L"\nКлассификация объектов-кандидатов:\n");
    int handwritingCount = 0;
    int stampCount = 0;
    int graphicCount = 0;
    int tableCount = 0;
    int ruleCount = 0;
    for (const ClassifiedPageObject& object : classificationReport.objects)
    {
        switch (object.kind)
        {
        case PageObjectKind::HandwritingCandidate: ++handwritingCount; break;
        case PageObjectKind::StampCandidate: ++stampCount; break;
        case PageObjectKind::GraphicCandidate: ++graphicCount; break;
        case PageObjectKind::TableCandidate: ++tableCount; break;
        case PageObjectKind::RuleCandidate: ++ruleCount; break;
        default: break;
        }
    }
    printNumber(L"Печатных OCR-строк: ", static_cast<long long>(ocrReport.lines.size()));
    printNumber(L"Кандидатов рукописи: ", handwritingCount);
    printNumber(L"Кандидатов печатей/штампов: ", stampCount);
    printNumber(L"Кандидатов графики: ", graphicCount);
    printNumber(L"Кандидатов таблиц: ", tableCount);
    printNumber(L"Кандидатов линий/рамок: ", ruleCount);
    for (const ClassifiedPageObject& object : classificationReport.objects)
    {
        if (object.kind != PageObjectKind::HandwritingCandidate &&
            object.kind != PageObjectKind::StampCandidate &&
            object.kind != PageObjectKind::GraphicCandidate)
        {
            continue;
        }

        wchar_t candidateLine[384];
        if (object.confidenceIsPercent)
        {
            swprintf_s(candidateLine, 384,
                L"%ls %d: X=%d Y=%d W=%d H=%d px; OCR-токен, уверенность %.1f%%\n",
                object.kind == PageObjectKind::HandwritingCandidate ? L"Рукопись" :
                    object.kind == PageObjectKind::StampCandidate ? L"Печать/штамп" : L"Графика",
                object.classSequence,
                object.boundsPixels.x,
                object.boundsPixels.y,
                object.boundsPixels.width,
                object.boundsPixels.height,
                object.confidence);
        }
        else
        {
            swprintf_s(candidateLine, 384,
                L"%ls %d: X=%d Y=%d W=%d H=%d px; эвристическая уверенность %.2f\n",
                object.kind == PageObjectKind::HandwritingCandidate ? L"Рукопись" :
                    object.kind == PageObjectKind::StampCandidate ? L"Печать/штамп" : L"Графика",
                object.classSequence,
                object.boundsPixels.x,
                object.boundsPixels.y,
                object.boundsPixels.width,
                object.boundsPixels.height,
                object.confidence);
        }
        print(candidateLine);
        if (!object.ocrHint.empty())
        {
            print(L"    Низкоуверенная OCR-подсказка: ");
            const std::wstring hint = utf8ToWide(object.ocrHint);
            print(hint.c_str());
            print(L"\n");
        }
        if (!object.intersectsTextLines.empty())
        {
            print(L"    Пересекается с OCR-строками:");
            for (const int lineNumber : object.intersectsTextLines)
            {
                wchar_t lineNumberText[16];
                swprintf_s(lineNumberText, 16, L" %d", lineNumber);
                print(lineNumberText);
            }
            print(L"\n");
        }
    }

    std::error_code fileError;
    std::filesystem::create_directories(commandOptions.outputDirectory, fileError);
    if (fileError)
    {
        print(L"Не удалось создать папку результатов OCR.\n");
        return false;
    }

    wchar_t pageStem[64];
    swprintf_s(pageStem, 64, L"page_%03d_classification", pageNumber);
    const std::filesystem::path imagePath =
        commandOptions.outputDirectory / (std::wstring(pageStem) + L"_overlay.png");
    const std::filesystem::path jsonPath =
        commandOptions.outputDirectory / (std::wstring(pageStem) + L".json");

    try
    {
        const cv::Mat overlay = drawPageClassificationOverlay(image, classificationReport);
        if (!cv::imwrite(imagePath.u8string(), overlay))
        {
            print(L"Не удалось сохранить PNG классификации объектов.\n");
            return false;
        }
    }
    catch (const cv::Exception&)
    {
        print(L"Ошибка OpenCV при сохранении PNG классификации объектов.\n");
        return false;
    }

    std::string jsonError;
    if (!savePageClassificationJson(
        jsonPath,
        sourcePath.filename().u8string(),
        image.size(),
        classificationReport,
        dpiAvailable ? dpiX : 0.0,
        dpiAvailable ? dpiY : 0.0,
        &jsonError
    ))
    {
        print(L"Не удалось сохранить JSON-отчёт классификации.\n");
        return false;
    }

    print(L"Графическая классификация сохранена: ");
    print(imagePath.wstring().c_str());
    print(L"\nРезультаты классификации сохранены: ");
    print(jsonPath.wstring().c_str());
    print(L"\n");

    if (commandOptions.createLayoutPdf)
    {
        const JobSpecValidation validation = validateCustomerJobSpec(commandOptions.jobSpec);
        if (!validation.isValid || !validation.readyForLayout)
        {
            print(L"Параметры задания не прошли проверку; PDF реконструкции не создан.\n");
            return false;
        }

        PageReconstructionOptions reconstructionOptions;
        reconstructionOptions.jobSpec = commandOptions.jobSpec;
        PageReconstructionResult reconstructionResult;
        std::string reconstructionError;
        if (!buildReconstructedPage(
            image,
            ocrReport,
            classificationReport,
            reconstructionOptions,
            reconstructionResult,
            &reconstructionError
        ))
        {
            print(L"Не удалось собрать макет: ");
            print(utf8ToWide(reconstructionError).c_str());
            print(L"\n");
            return false;
        }
        printNumber(
            L"Позиций, требующих проверки оператором: ",
            static_cast<long long>(reconstructionResult.reviewItems.size())
        );
        if (!reconstructionResult.reviewItems.empty())
        {
            print(L"Сомнительные и пропущенные слова перечислены в JSON реконструкции (reviewItems).\n");
        }

        wchar_t reconstructionStem[64];
        swprintf_s(reconstructionStem, 64, L"page_%03d_reconstruction", pageNumber);
        const std::filesystem::path pdfPath = commandOptions.outputDirectory /
            (std::wstring(reconstructionStem) + L".pdf");
        const std::filesystem::path previewPath = commandOptions.outputDirectory /
            (std::wstring(reconstructionStem) + L"_preview.png");
        const std::filesystem::path reconstructionJsonPath = commandOptions.outputDirectory /
            (std::wstring(reconstructionStem) + L".json");

        try
        {
            if (!cv::imwrite(previewPath.u8string(), reconstructionResult.preview))
            {
                print(L"Не удалось сохранить PNG-предпросмотр макета.\n");
                return false;
            }
        }
        catch (const cv::Exception&)
        {
            print(L"Ошибка OpenCV при сохранении PNG-предпросмотра макета.\n");
            return false;
        }

        if (!writeSingleImagePdf(
            pdfPath,
            reconstructionResult.preview,
            commandOptions.jobSpec.outputPage.width,
            commandOptions.jobSpec.outputPage.height,
            &reconstructionError,
            reconstructionResult.vectorTraces
        ))
        {
            print(L"Не удалось создать черновой PDF: ");
            print(utf8ToWide(reconstructionError).c_str());
            print(L"\n");
            return false;
        }

        if (!saveReconstructionJson(
            reconstructionJsonPath,
            sourcePath.filename().u8string(),
            reconstructionOptions,
            reconstructionResult,
            &reconstructionError
        ))
        {
            print(L"Не удалось сохранить JSON реконструкции: ");
            print(utf8ToWide(reconstructionError).c_str());
            print(L"\n");
            return false;
        }

        print(L"Черновой PDF реконструкции сохранён: ");
        print(pdfPath.wstring().c_str());
        print(L"\nПредпросмотр макета сохранён: ");
        print(previewPath.wstring().c_str());
        print(L"\nПараметры макета сохранены: ");
        print(reconstructionJsonPath.wstring().c_str());
        print(L"\n");
    }

    return true;
}

// ======================================================
// ГЛАВНАЯ ПРОГРАММА
// ======================================================

int wmain(int argc, wchar_t* argv[])
{
    print(L"========================================\n");
    print(L"       PREPRESS AUTOREBUILD 0.5\n");
    print(L"========================================\n\n");

    if (argc < 2)
    {
        printUsage();
        return 1;
    }

    if (std::wstring(argv[1]) == L"--help")
    {
        printUsage();
        return 0;
    }

    CommandOptions commandOptions;
    if (!parseCommandOptions(argc, argv, commandOptions))
    {
        printUsage();
        return 1;
    }

    if (commandOptions.createLayoutPdf &&
        (!commandOptions.runOcr || !commandOptions.hasPageSize ||
            !commandOptions.hasPrintableArea || !commandOptions.hasScalingPolicy))
    {
        print(L"Для --layout-pdf обязательны --ocr, --page-mm, --printable-mm и --scale-policy.\n");
        printUsage();
        return 1;
    }

    const wchar_t* filePath = argv[1];
    const std::filesystem::path sourcePath(filePath);

    if (commandOptions.runOcr)
    {
        if (commandOptions.tessdataDirectory.empty())
            commandOptions.tessdataDirectory =
                std::filesystem::path(argv[0]).parent_path() / L"models" / L"tessdata";
        if (commandOptions.tesseractExecutable.empty())
            commandOptions.tesseractExecutable = std::filesystem::path(argv[0]).parent_path() /
                L"tools" / L"tesseract" / L"tesseract.exe";
        if (commandOptions.outputDirectory.empty())
            commandOptions.outputDirectory = sourcePath.parent_path() /
                (sourcePath.stem().wstring() + L"_ocr");

        makeAbsolutePath(commandOptions.tessdataDirectory);
        makeAbsolutePath(commandOptions.tesseractExecutable);
        makeAbsolutePath(commandOptions.outputDirectory);
    }

    // ----------------------------------------------
    // ЧТЕНИЕ ФАЙЛА ДЛЯ OPENCV
    // ----------------------------------------------

    FILE* file = nullptr;

    if (_wfopen_s(&file, filePath, L"rb") != 0 || !file)
    {
        print(L"Ошибка: не удалось открыть файл.\n");
        return 1;
    }

    _fseeki64(file, 0, SEEK_END);

    const __int64 fileSize = _ftelli64(file);

    _fseeki64(file, 0, SEEK_SET);

    if (fileSize <= 0)
    {
        fclose(file);
        print(L"Ошибка: файл пуст или недоступен.\n");
        return 1;
    }

    std::vector<unsigned char> buffer(
        static_cast<size_t>(fileSize)
    );

    const size_t bytesRead = fread(
        buffer.data(),
        1,
        buffer.size(),
        file
    );

    fclose(file);

    if (bytesRead != buffer.size())
    {
        print(L"Ошибка чтения файла.\n");
        return 1;
    }

    // ----------------------------------------------
    // ДЕКОДИРОВАНИЕ ВСЕХ СТРАНИЦ OPENCV
    // ----------------------------------------------

    std::vector<cv::Mat> images;

    try
    {
        const bool decoded = cv::imdecodemulti(
            buffer,
            cv::IMREAD_UNCHANGED,
            images
        );

        if (!decoded || images.empty())
        {
            print(L"OpenCV не смог декодировать TIFF.\n");
            return 1;
        }
    }
    catch (const cv::Exception&)
    {
        print(L"Ошибка OpenCV при декодировании TIFF.\n");
        return 1;
    }

    print(L"Изображение успешно загружено через OpenCV.\n");

    printNumber(
        L"Количество декодированных страниц: ",
        static_cast<long long>(images.size())
    );

    printNumber(L"Размер файла (байт): ", fileSize);

    for (size_t i = 0; i < images.size(); ++i)
    {
        wchar_t label[128];

        swprintf_s(
            label,
            128,
            L"\nПараметры изображения страницы %llu:\n",
            static_cast<unsigned long long>(i + 1)
        );

        print(label);

        printNumber(L"Ширина (пиксели): ", images[i].cols);
        printNumber(L"Высота (пиксели): ", images[i].rows);
        printNumber(L"Каналы: ", images[i].channels());
        printNumber(
            L"Глубина канала (бит): ",
            images[i].elemSize1() * 8
        );
    }

    // ----------------------------------------------
    // ЧТЕНИЕ TIFF-МЕТАДАННЫХ
    // ----------------------------------------------

    print(L"\n========================================\n");
    print(L"          МЕТАДАННЫЕ TIFF\n");
    print(L"========================================\n");

    TiffFile source;

    if (_wfopen_s(&source.file, filePath, L"rb") != 0 ||
        !source.file)
    {
        print(L"Не удалось открыть TIFF для чтения метаданных.\n");
        return 1;
    }

    TIFF* tiff = TIFFClientOpen(
        "PrepressAutoRebuild",
        "r",
        &source,
        tiffRead,
        tiffWrite,
        tiffSeek,
        tiffClose,
        tiffSize,
        tiffMap,
        tiffUnmap
    );

    if (!tiff)
    {
        if (source.file)
        {
            fclose(source.file);
            source.file = nullptr;
        }

        print(L"Ошибка LibTIFF: файл не удалось открыть.\n");
        return 1;
    }

    int pageNumber = 1;
    bool allOcrPagesSucceeded = true;

    do
    {
        const size_t imageIndex = static_cast<size_t>(pageNumber - 1);
        if (imageIndex < images.size())
        {
            if (!analyzeTiffPage(
                tiff, pageNumber, images[imageIndex], sourcePath, commandOptions
            ))
            {
                allOcrPagesSucceeded = false;
            }
        }

        ++pageNumber;

    } while (TIFFReadDirectory(tiff));

    TIFFClose(tiff);

    print(L"\n========================================\n");
    print(L"       АНАЛИЗ ЗАВЕРШЁН\n");
    print(L"========================================\n");

    return allOcrPagesSucceeded ? 0 : 2;
}
