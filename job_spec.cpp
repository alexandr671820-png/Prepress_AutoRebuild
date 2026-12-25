#include "job_spec.h"

#include <cmath>

namespace
{
constexpr double kBoundaryToleranceMm = 0.01;

bool isPositiveFinite(double value)
{
    return std::isfinite(value) && value > 0.0;
}

bool isNonNegativeFinite(double value)
{
    return std::isfinite(value) && value >= 0.0;
}

void addIssue(
    JobSpecValidation& result,
    bool isError,
    const char* code,
    const char* message
)
{
    result.issues.push_back({isError, code, message});
    if (isError)
        result.isValid = false;
}
}

JobSpecValidation validateCustomerJobSpec(const CustomerJobSpec& spec)
{
    JobSpecValidation result;

    const bool validPageWidth = isPositiveFinite(spec.outputPage.width);
    const bool validPageHeight = isPositiveFinite(spec.outputPage.height);

    if (!validPageWidth)
        addIssue(result, true, "page_width_invalid", "Output page width must be a positive finite value in millimeters.");
    if (!validPageHeight)
        addIssue(result, true, "page_height_invalid", "Output page height must be a positive finite value in millimeters.");

    const bool validAreaX = isNonNegativeFinite(spec.printableArea.x);
    const bool validAreaY = isNonNegativeFinite(spec.printableArea.y);
    const bool validAreaWidth = isPositiveFinite(spec.printableArea.width);
    const bool validAreaHeight = isPositiveFinite(spec.printableArea.height);

    if (!validAreaX || !validAreaY || !validAreaWidth || !validAreaHeight)
    {
        addIssue(
            result,
            true,
            "printable_area_invalid",
            "Printable area needs finite coordinates at or above zero and positive width and height in millimeters."
        );
    }
    else if (validPageWidth && validPageHeight)
    {
        const double right = spec.printableArea.x + spec.printableArea.width;
        const double bottom = spec.printableArea.y + spec.printableArea.height;

        if (right > spec.outputPage.width + kBoundaryToleranceMm ||
            bottom > spec.outputPage.height + kBoundaryToleranceMm)
        {
            addIssue(
                result,
                true,
                "printable_area_outside_page",
                "Printable area extends beyond the customer-defined output page."
            );
        }
    }

    if (spec.orientation == PageOrientation::Portrait &&
        validPageWidth && validPageHeight &&
        spec.outputPage.width > spec.outputPage.height + kBoundaryToleranceMm)
    {
        addIssue(
            result,
            true,
            "orientation_mismatch",
            "Portrait orientation conflicts with the specified page dimensions."
        );
    }
    else if (spec.orientation == PageOrientation::Landscape &&
        validPageWidth && validPageHeight &&
        spec.outputPage.height > spec.outputPage.width + kBoundaryToleranceMm)
    {
        addIssue(
            result,
            true,
            "orientation_mismatch",
            "Landscape orientation conflicts with the specified page dimensions."
        );
    }

    if (spec.scalingPolicy == ContentScalingPolicy::Unspecified)
    {
        addIssue(
            result,
            false,
            "scaling_policy_missing",
            "Content scaling policy must be selected before automatic layout."
        );
    }

    result.readyForLayout = result.isValid &&
        spec.scalingPolicy != ContentScalingPolicy::Unspecified;
    return result;
}
