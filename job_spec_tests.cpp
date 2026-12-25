#include "job_spec.h"

#include <cmath>
#include <iostream>
#include <limits>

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

CustomerJobSpec validSpec()
{
    CustomerJobSpec spec;
    spec.outputPage = {320.0, 450.0};
    spec.printableArea = {8.0, 10.0, 304.0, 430.0};
    spec.orientation = PageOrientation::Portrait;
    spec.scalingPolicy = ContentScalingPolicy::PreservePhysicalScale;
    return spec;
}
}

int main()
{
    const JobSpecValidation valid = validateCustomerJobSpec(validSpec());
    check(valid.isValid, "accept a consistent customer specification");
    check(valid.readyForLayout, "allow layout when scale policy is explicit");

    CustomerJobSpec outside = validSpec();
    outside.printableArea.width = 313.0;
    const JobSpecValidation outsideResult = validateCustomerJobSpec(outside);
    check(!outsideResult.isValid, "reject printable area outside the output page");

    CustomerJobSpec orientation = validSpec();
    orientation.orientation = PageOrientation::Landscape;
    const JobSpecValidation orientationResult = validateCustomerJobSpec(orientation);
    check(!orientationResult.isValid, "reject orientation inconsistent with dimensions");

    CustomerJobSpec missingScale = validSpec();
    missingScale.scalingPolicy = ContentScalingPolicy::Unspecified;
    const JobSpecValidation missingScaleResult = validateCustomerJobSpec(missingScale);
    check(missingScaleResult.isValid, "treat missing scaling as a warning, not corrupt dimensions");
    check(!missingScaleResult.readyForLayout, "do not permit layout without a scaling policy");

    CustomerJobSpec nonFinite = validSpec();
    nonFinite.outputPage.width = std::numeric_limits<double>::infinity();
    check(!validateCustomerJobSpec(nonFinite).isValid, "reject non-finite dimensions");

    if (failures == 0)
        std::cout << "All CustomerJobSpec checks passed.\n";

    return failures == 0 ? 0 : 1;
}
