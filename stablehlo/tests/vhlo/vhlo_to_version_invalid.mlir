//===--------------------------------------------------------------------===//
// Empty Target

// RUN: not stablehlo-opt --vhlo-to-version %s 2>&1 | FileCheck %s --check-prefix=EMPTY_TARGET
// EMPTY_TARGET: No target version specified.
// EMPTY_TARGET-NEXT: Target version must be of the form `#.#.#`.

//===--------------------------------------------------------------------===//
// Future Target

// RUN: not stablehlo-opt --vhlo-to-version='target=100.10.10' %s 2>&1 | FileCheck %s --check-prefix=FUTURE_TARGET
// FUTURE_TARGET: target version 100.10.10 is greater than current version

//===--------------------------------------------------------------------===//
// Below Minimum Target

// RUN: not stablehlo-opt --vhlo-to-version='target=0.0.0' %s 2>&1 | FileCheck %s --check-prefix=MINIMUM_TARGET
// MINIMUM_TARGET: target version 0.0.0 is less than minimum supported

//===--------------------------------------------------------------------===//
// Not Version Target

// RUN: not stablehlo-opt --vhlo-to-version='target=x.y.z' %s 2>&1 | FileCheck %s --check-prefix=NOT_VERSION_TARGET
// NOT_VERSION_TARGET: Invalid target version argument 'x.y.z'

//===--------------------------------------------------------------------===//
// Out-of-range Version Components

// RUN: not stablehlo-opt --vhlo-to-version='target=99999999999999999999.0.0' %s 2>&1 | FileCheck %s --check-prefix=LARGE_MAJOR
// LARGE_MAJOR: Invalid target version argument '99999999999999999999.0.0'

// RUN: not stablehlo-opt --vhlo-to-version='target=1.9223372036854775808.0' %s 2>&1 | FileCheck %s --check-prefix=LARGE_MINOR
// LARGE_MINOR: Invalid target version argument '1.9223372036854775808.0'

// RUN: not stablehlo-opt --vhlo-to-version='target=1.0.99999999999999999999' %s 2>&1 | FileCheck %s --check-prefix=LARGE_PATCH
// LARGE_PATCH: Invalid target version argument '1.0.99999999999999999999'
