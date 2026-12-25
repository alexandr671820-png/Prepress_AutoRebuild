#pragma once

#include <string>
#include <vector>

struct SizeMillimeters
{
    double width = 0.0;
    double height = 0.0;
};

// Origin is the upper-left corner of the customer-defined output page.
struct RectMillimeters
{
    double x = 0.0;
    double y = 0.0;
    double width = 0.0;
    double height = 0.0;
};

enum class PageOrientation
{
    Auto,
    Portrait,
    Landscape
};

enum class ContentScalingPolicy
{
    Unspecified,
    PreservePhysicalScale,
    FitProportionally
};

struct CustomerJobSpec
{
    SizeMillimeters outputPage;
    RectMillimeters printableArea;
    PageOrientation orientation = PageOrientation::Auto;
    ContentScalingPolicy scalingPolicy = ContentScalingPolicy::Unspecified;
};

struct JobSpecIssue
{
    bool isError = false;
    std::string code;
    std::string message;
};

struct JobSpecValidation
{
    bool isValid = true;
    bool readyForLayout = false;
    std::vector<JobSpecIssue> issues;
};

JobSpecValidation validateCustomerJobSpec(const CustomerJobSpec& spec);
