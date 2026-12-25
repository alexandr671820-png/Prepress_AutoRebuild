
cmake_minimum_required(VERSION 3.20)

project(PrepressAutoRebuild VERSION 0.5 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(TIFF REQUIRED)

add_executable(PrepressAutoRebuild
    main.cpp
    page_geometry.cpp
    page_segmentation.cpp
    page_ocr.cpp
    page_classification.cpp
    page_reconstruction.cpp
    job_spec.cpp
)

enable_testing()
add_executable(PrepressAutoRebuildJobSpecTests
    job_spec_tests.cpp
    job_spec.cpp
)
add_test(NAME CustomerJobSpecValidation COMMAND PrepressAutoRebuildJobSpecTests)

add_executable(PrepressAutoRebuildSegmentationTests
    page_segmentation_tests.cpp
    page_segmentation.cpp
)
target_link_libraries(PrepressAutoRebuildSegmentationTests PRIVATE ${OpenCV_LIBS})
add_test(NAME PageSegmentationCandidates COMMAND PrepressAutoRebuildSegmentationTests)

add_executable(PrepressAutoRebuildOcrTests
    page_ocr_tests.cpp
    page_ocr.cpp
)
target_link_libraries(PrepressAutoRebuildOcrTests PRIVATE
    ${OpenCV_LIBS}
)
add_test(NAME PageOcrCoordinates COMMAND PrepressAutoRebuildOcrTests
    "${PROJECT_SOURCE_DIR}/test/page17.tiff"
    "${PROJECT_SOURCE_DIR}/models/tessdata"
    "${PROJECT_SOURCE_DIR}/tools/tesseract/tesseract.exe"
)

add_custom_command(TARGET PrepressAutoRebuildOcrTests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${PROJECT_SOURCE_DIR}/models/tessdata"
        "$<TARGET_FILE_DIR:PrepressAutoRebuildOcrTests>/models/tessdata"
    COMMENT "Copying OCR language data for OCR tests"
)
add_custom_command(TARGET PrepressAutoRebuildOcrTests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${PROJECT_SOURCE_DIR}/tools/tesseract"
        "$<TARGET_FILE_DIR:PrepressAutoRebuildOcrTests>/tools/tesseract"
    COMMENT "Copying OCR runtime for OCR tests"
)

add_executable(PrepressAutoRebuildReconstructionTests
    page_reconstruction_tests.cpp
    page_reconstruction.cpp
    job_spec.cpp
)
target_link_libraries(PrepressAutoRebuildReconstructionTests PRIVATE
    ${OpenCV_LIBS}
    gdi32
)
add_test(NAME ReconstructionTextPolicy
    COMMAND PrepressAutoRebuildReconstructionTests
)

add_executable(PrepressAutoRebuildPipelineRegressionTests
    pipeline_regression_tests.cpp
    page_ocr.cpp
    page_segmentation.cpp
    page_classification.cpp
    page_reconstruction.cpp
    job_spec.cpp
)
target_link_libraries(PrepressAutoRebuildPipelineRegressionTests PRIVATE
    ${OpenCV_LIBS}
    gdi32
)
add_test(NAME SamplePipelinesRegression
    COMMAND PrepressAutoRebuildPipelineRegressionTests
        "${PROJECT_SOURCE_DIR}"
        "${PROJECT_SOURCE_DIR}/models/tessdata"
        "${PROJECT_SOURCE_DIR}/tools/tesseract/tesseract.exe"
)
set_tests_properties(SamplePipelinesRegression PROPERTIES TIMEOUT 180)

target_link_libraries(PrepressAutoRebuild PRIVATE
    ${OpenCV_LIBS}
    TIFF::TIFF
    gdi32
)

add_custom_command(TARGET PrepressAutoRebuild POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${PROJECT_SOURCE_DIR}/models/tessdata"
        "$<TARGET_FILE_DIR:PrepressAutoRebuild>/models/tessdata"
    COMMENT "Copying Ukrainian and Russian OCR language data"
)
add_custom_command(TARGET PrepressAutoRebuild POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${PROJECT_SOURCE_DIR}/tools/tesseract"
        "$<TARGET_FILE_DIR:PrepressAutoRebuild>/tools/tesseract"
    COMMENT "Copying Tesseract command-line runtime"
)

if(MSVC)
    target_compile_options(PrepressAutoRebuild PRIVATE /utf-8)
    target_compile_options(PrepressAutoRebuildReconstructionTests PRIVATE /utf-8)
    target_compile_options(PrepressAutoRebuildPipelineRegressionTests PRIVATE /utf-8)
endif()

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include directories: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "TIFF version: ${TIFF_VERSION}")
