#include "page_ocr.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <tuple>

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

std::string trimLine(std::string value)
{
    const auto isOuterSpace = [](unsigned char character)
    {
        return character == ' ' || character == '\t' ||
            character == '\r' || character == '\n' || character == '\f';
    };

    while (!value.empty() && isOuterSpace(static_cast<unsigned char>(value.front())))
        value.erase(value.begin());
    while (!value.empty() && isOuterSpace(static_cast<unsigned char>(value.back())))
        value.pop_back();
    return value;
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

cv::Scalar confidenceColor(float confidence)
{
    if (confidence >= 85.0f)
        return cv::Scalar(40, 170, 35);
    if (confidence >= 60.0f)
        return cv::Scalar(0, 165, 255);
    return cv::Scalar(30, 30, 220);
}

std::filesystem::path resolveTesseractPath(const OcrOptions& options)
{
    std::error_code error;
    if (!options.tesseractExecutable.empty() &&
        std::filesystem::is_regular_file(options.tesseractExecutable, error))
    {
        return options.tesseractExecutable;
    }

    const std::vector<std::filesystem::path> candidates = {
        options.tessdataDirectory.parent_path() / L"tesseract.exe",
        options.tessdataDirectory.parent_path() / L"tools" / L"tesseract" / L"tesseract.exe",
        std::filesystem::path(L"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"),
        std::filesystem::path(L"C:\\Program Files (x86)\\Tesseract-OCR\\tesseract.exe")
    };
    for (const auto& candidate : candidates)
    {
        error.clear();
        if (std::filesystem::is_regular_file(candidate, error))
            return candidate;
    }

    wchar_t located[MAX_PATH] = {};
    const DWORD length = SearchPathW(nullptr, L"tesseract.exe", nullptr, MAX_PATH, located, nullptr);
    if (length > 0 && length < MAX_PATH)
        return std::filesystem::path(located);
    return {};
}

std::wstring quoteArgument(const std::wstring& value)
{
    // Follow Windows command-line quoting rules:
    // backslashes before quotes are doubled, as are trailing backslashes.
    std::wstring quoted = L"\"";
    size_t backslashCount = 0;

    for (const wchar_t character : value)
    {
        if (character == L'\\')
        {
            ++backslashCount;
            continue;
        }

        if (character == L'"')
        {
            quoted.append(backslashCount * 2 + 1, L'\\');
            quoted += L'"';
        }
        else
        {
            quoted.append(backslashCount, L'\\');
            quoted += character;
        }
        backslashCount = 0;
    }

    quoted.append(backslashCount * 2, L'\\');
    quoted += L'"';
    return quoted;
}
bool runTesseractTsv(
    const std::filesystem::path& executable,
    const std::filesystem::path& imagePath,
    const OcrOptions& options,
    std::string& tsv,
    std::string& error
)
{
    wchar_t temporaryDirectory[MAX_PATH] = {};
    const DWORD tempLength = GetTempPathW(MAX_PATH, temporaryDirectory);
    if (tempLength == 0 || tempLength >= MAX_PATH)
    {
        error = "Could not locate the temporary directory for OCR output.";
        return false;
    }

    wchar_t outputName[MAX_PATH] = {};
    wchar_t errorName[MAX_PATH] = {};
    if (GetTempFileNameW(temporaryDirectory, L"par", 0, outputName) == 0 ||
        GetTempFileNameW(temporaryDirectory, L"per", 0, errorName) == 0)
    {
        if (outputName[0] != L'\0') DeleteFileW(outputName);
        if (errorName[0] != L'\0') DeleteFileW(errorName);
        error = "Could not create temporary OCR output files.";
        return false;
    }

    const std::filesystem::path outputPath(outputName);
    const std::filesystem::path errorPath(errorName);

    SECURITY_ATTRIBUTES security{};
    security.nLength = sizeof(security);
    security.bInheritHandle = TRUE;

    HANDLE outputFile = CreateFileW(outputName, GENERIC_WRITE, FILE_SHARE_READ,
        &security, OPEN_EXISTING, FILE_ATTRIBUTE_TEMPORARY, nullptr);
    HANDLE errorFile = CreateFileW(errorName, GENERIC_WRITE, FILE_SHARE_READ,
        &security, OPEN_EXISTING, FILE_ATTRIBUTE_TEMPORARY, nullptr);
    HANDLE nullInput = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
        &security, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

    if (outputFile == INVALID_HANDLE_VALUE || errorFile == INVALID_HANDLE_VALUE ||
        nullInput == INVALID_HANDLE_VALUE)
    {
        if (outputFile != INVALID_HANDLE_VALUE) CloseHandle(outputFile);
        if (errorFile != INVALID_HANDLE_VALUE) CloseHandle(errorFile);
        if (nullInput != INVALID_HANDLE_VALUE) CloseHandle(nullInput);
        DeleteFileW(outputName);
        DeleteFileW(errorName);
        error = "Could not prepare temporary files for the OCR process.";
        return false;
    }

    std::wstring command = quoteArgument(executable.wstring()) + L" " +
        quoteArgument(imagePath.wstring()) + L" stdout --tessdata-dir " +
        quoteArgument(options.tessdataDirectory.wstring()) + L" -l " +
        std::wstring(options.languages.begin(), options.languages.end()) +
        L" --oem 1 --psm 3 --dpi " + std::to_wstring(options.sourceDpi) +
        L" -c preserve_interword_spaces=1 -c tessedit_create_tsv=1";

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    startup.wShowWindow = SW_HIDE;
    startup.hStdInput = nullInput;
    startup.hStdOutput = outputFile;
    startup.hStdError = errorFile;

    PROCESS_INFORMATION process{};
    const std::filesystem::path workingDirectory = executable.parent_path();
    const BOOL created = CreateProcessW(
        executable.c_str(),
        command.data(),
        nullptr,
        nullptr,
        TRUE,
        CREATE_NO_WINDOW,
        nullptr,
        workingDirectory.empty() ? nullptr : workingDirectory.c_str(),
        &startup,
        &process
    );

    const DWORD createError = created ? ERROR_SUCCESS : GetLastError();
    CloseHandle(nullInput);
    CloseHandle(outputFile);
    CloseHandle(errorFile);

    if (!created)
    {
        DeleteFileW(outputName);
        DeleteFileW(errorName);
        error = "Could not start the Tesseract executable (Windows error " +
            std::to_string(createError) + ").";
        return false;
    }

    constexpr DWORD OCR_TIMEOUT_MS = 240000;
    const DWORD waitResult = WaitForSingleObject(process.hProcess, OCR_TIMEOUT_MS);
    if (waitResult == WAIT_TIMEOUT || waitResult == WAIT_FAILED)
    {
        TerminateProcess(process.hProcess, waitResult == WAIT_TIMEOUT ? ERROR_TIMEOUT : GetLastError());
        WaitForSingleObject(process.hProcess, INFINITE);
    }

    DWORD exitCode = 1;
    const BOOL exitCodeRead = GetExitCodeProcess(process.hProcess, &exitCode);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);

    {
        std::ifstream outputStream(outputPath, std::ios::binary);
        if (outputStream)
            tsv.assign(std::istreambuf_iterator<char>(outputStream),
                std::istreambuf_iterator<char>());
    }

    std::string diagnostic;
    {
        std::ifstream errorStream(errorPath, std::ios::binary);
        if (errorStream)
            diagnostic.assign(std::istreambuf_iterator<char>(errorStream),
                std::istreambuf_iterator<char>());
    }
    DeleteFileW(outputName);
    DeleteFileW(errorName);

    if (waitResult == WAIT_TIMEOUT)
    {
        error = "Tesseract exceeded the 240-second OCR time limit and was terminated.";
        if (!diagnostic.empty())
            error += " Tesseract diagnostic: " + diagnostic;
        return false;
    }
    if (waitResult != WAIT_OBJECT_0 || !exitCodeRead)
    {
        error = "Could not reliably determine whether the Tesseract process completed.";
        if (!diagnostic.empty())
            error += " Tesseract diagnostic: " + diagnostic;
        return false;
    }
    if (exitCode != 0)
    {
        error = "Tesseract exited with code " + std::to_string(exitCode) + ".";
        if (!diagnostic.empty())
            error += " Tesseract diagnostic: " + diagnostic;
        else
            error += " Check the language models and OCR language codes.";
        return false;
    }
    return true;
}
struct LineAccumulator
{
    OcrTextLine line;
    float confidenceTotal = 0.0f;
    int wordCount = 0;
};

bool parseTesseractTsv(const std::string& tsv, OcrPageReport& report)
{
    std::map<std::tuple<int, int, int>, LineAccumulator> lines;
    std::istringstream input(tsv);
    std::string row;
    bool headerSeen = false;
    while (std::getline(input, row))
    {
        if (row.empty())
            continue;
        if (row.rfind("level\t", 0) == 0)
        {
            headerSeen = true;
            continue;
        }

        std::vector<std::string> fields;
        size_t start = 0;
        for (int column = 0; column < 11; ++column)
        {
            const size_t separator = row.find('\t', start);
            if (separator == std::string::npos)
                break;
            fields.push_back(row.substr(start, separator - start));
            start = separator + 1;
        }
        if (fields.size() != 11)
            continue;
        fields.push_back(row.substr(start));

        try
        {
            if (std::stoi(fields[0]) != 5)
                continue;

            const int block = std::stoi(fields[2]);
            const int paragraph = std::stoi(fields[3]);
            const int lineNumber = std::stoi(fields[4]);
            const int left = std::stoi(fields[6]);
            const int top = std::stoi(fields[7]);
            const int width = std::stoi(fields[8]);
            const int height = std::stoi(fields[9]);
            const float confidence = std::clamp(std::stof(fields[10]), 0.0f, 100.0f);
            const std::string word = trimLine(fields[11]);
            if (word.empty() || width <= 0 || height <= 0)
                continue;

            report.words.push_back({word, cv::Rect(left, top, width, height), confidence});

            LineAccumulator& accumulator = lines[{block, paragraph, lineNumber}];
            if (accumulator.wordCount == 0)
                accumulator.line.boundsPixels = cv::Rect(left, top, width, height);
            else
            {
                accumulator.line.boundsPixels |= cv::Rect(left, top, width, height);
                accumulator.line.text += ' ';
            }
            accumulator.line.text += word;
            accumulator.confidenceTotal += confidence;
            ++accumulator.wordCount;
        }
        catch (const std::exception&)
        {
            continue;
        }
    }

    for (auto& item : lines)
    {
        LineAccumulator& accumulator = item.second;
        if (accumulator.wordCount == 0)
            continue;
        accumulator.line.confidence = accumulator.confidenceTotal / accumulator.wordCount;
        report.lines.push_back(std::move(accumulator.line));
    }
    return headerSeen;
}
}

OcrPageReport recognizePageText(const cv::Mat& image, const OcrOptions& options)
{
    OcrPageReport report;
    report.languages = options.languages;
    report.imageSize = image.size();

    if (image.empty())
    {
        report.error = "Input image is empty.";
        return report;
    }

    if (options.languages.empty())
    {
        report.error = "No OCR language was selected.";
        return report;
    }

    const std::string dataPath = options.tessdataDirectory.u8string();
    if (dataPath.empty() || !std::filesystem::is_directory(options.tessdataDirectory))
    {
        report.error = "Tesseract tessdata directory was not found: " + dataPath;
        return report;
    }

    const std::filesystem::path executable = resolveTesseractPath(options);
    if (executable.empty())
    {
        report.error = "Tesseract executable was not found. Set --tesseract or add it to PATH.";
        return report;
    }

    cv::Mat gray = toGray8(image);
    wchar_t temporaryName[MAX_PATH] = {};
    wchar_t temporaryDirectory[MAX_PATH] = {};
    const DWORD tempLength = GetTempPathW(MAX_PATH, temporaryDirectory);
    if (tempLength == 0 || tempLength >= MAX_PATH ||
        GetTempFileNameW(temporaryDirectory, L"par", 0, temporaryName) == 0)
    {
        report.error = "Could not create a temporary OCR image path.";
        return report;
    }

    DeleteFileW(temporaryName);
    std::filesystem::path imagePath(temporaryName);
    imagePath += L".png";

    try
    {
        if (!cv::imwrite(imagePath.u8string(), gray))
        {
            DeleteFileW(imagePath.c_str());
            report.error = "Could not write the temporary OCR image.";
            return report;
        }
    }
    catch (const cv::Exception&)
    {
        DeleteFileW(imagePath.c_str());
        report.error = "OpenCV failed while preparing the OCR image.";
        return report;
    }

    std::string tsv;
    std::string processError;
    report.initialized = true;
    const bool processSucceeded = runTesseractTsv(
        executable, imagePath, options, tsv, processError
    );
    DeleteFileW(imagePath.c_str());
    if (!processSucceeded)
    {
        report.error = std::move(processError);
        return report;
    }

    report.recognized = parseTesseractTsv(tsv, report);
    if (!report.recognized)
        report.error = "Could not parse the Tesseract TSV output.";

    return report;
}

cv::Mat drawOcrOverlay(const cv::Mat& image, const OcrPageReport& report)
{
    cv::Mat overlay;
    cv::cvtColor(toGray8(image), overlay, cv::COLOR_GRAY2BGR);

    const int thickness = std::max(2, std::min(image.cols, image.rows) / 700);
    const double labelScale = std::max(0.7, std::min(image.cols, image.rows) / 2300.0);
    const int labelThickness = std::max(1, thickness / 2);

    for (size_t index = 0; index < report.lines.size(); ++index)
    {
        const OcrTextLine& line = report.lines[index];
        const cv::Scalar color = confidenceColor(line.confidence);
        cv::rectangle(overlay, line.boundsPixels, color, thickness, cv::LINE_AA);

        std::ostringstream label;
        label << "L" << (index + 1) << " " << std::fixed << std::setprecision(0)
              << line.confidence << "%";
        int baseline = 0;
        const cv::Size textSize = cv::getTextSize(
            label.str(), cv::FONT_HERSHEY_SIMPLEX, labelScale, labelThickness, &baseline
        );
        const int x = std::clamp(line.boundsPixels.x, 0,
            std::max(0, overlay.cols - textSize.width - 6));
        const int y = line.boundsPixels.y - textSize.height - baseline - 8;
        const int top = std::max(0, y);
        const int bottom = std::min(overlay.rows - 1,
            std::max(top + textSize.height + baseline + 8, line.boundsPixels.y));
        cv::rectangle(overlay, cv::Point(x, top),
            cv::Point(std::min(overlay.cols - 1, x + textSize.width + 8), bottom),
            cv::Scalar(255, 255, 255), cv::FILLED);
        cv::putText(overlay, label.str(), cv::Point(x + 4, top + textSize.height + 3),
            cv::FONT_HERSHEY_SIMPLEX, labelScale, color, labelThickness, cv::LINE_AA);
    }

    return overlay;
}

bool saveOcrReportJson(
    const std::filesystem::path& path,
    const std::string& sourceName,
    const OcrPageReport& report,
    double dpiX,
    double dpiY,
    std::string* errorMessage
)
{
    std::ofstream output(path, std::ios::binary);
    if (!output)
    {
        if (errorMessage)
            *errorMessage = "Could not create OCR JSON report: " + path.u8string();
        return false;
    }

    const bool hasDpi = std::isfinite(dpiX) && std::isfinite(dpiY) && dpiX > 0.0 && dpiY > 0.0;
    output << "{\n"
           << "  \"schemaVersion\": 1,\n"
           << "  \"source\": \"" << jsonEscape(sourceName) << "\",\n"
           << "  \"languages\": \"" << jsonEscape(report.languages) << "\",\n"
           << "  \"imagePixels\": {\"width\": " << report.imageSize.width
           << ", \"height\": " << report.imageSize.height << "},\n"
           << "  \"dpi\": ";
    if (hasDpi)
        output << "{\"x\": " << dpiX << ", \"y\": " << dpiY << "},\n";
    else
        output << "null,\n";

    output << "  \"lines\": [\n";
    for (size_t index = 0; index < report.lines.size(); ++index)
    {
        const OcrTextLine& line = report.lines[index];
        output << "    {\"index\": " << index + 1
               << ", \"text\": \"" << jsonEscape(line.text)
               << "\", \"confidence\": " << std::fixed << std::setprecision(1)
               << line.confidence
               << ", \"bboxPixels\": {\"x\": " << line.boundsPixels.x
               << ", \"y\": " << line.boundsPixels.y
               << ", \"width\": " << line.boundsPixels.width
               << ", \"height\": " << line.boundsPixels.height << "}";

        if (hasDpi)
        {
            output << ", \"bboxMm\": {\"x\": "
                   << line.boundsPixels.x * 25.4 / dpiX
                   << ", \"y\": " << line.boundsPixels.y * 25.4 / dpiY
                   << ", \"width\": " << line.boundsPixels.width * 25.4 / dpiX
                   << ", \"height\": " << line.boundsPixels.height * 25.4 / dpiY << "}";
        }

        output << "}" << (index + 1 == report.lines.size() ? "\n" : ",\n");
    }
    output << "  ]\n}\n";

    if (!output)
    {
        if (errorMessage)
            *errorMessage = "Failed while writing OCR JSON report: " + path.u8string();
        return false;
    }
    return true;
}
