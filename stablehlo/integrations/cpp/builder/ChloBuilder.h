/* Copyright 2025 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef STABLEHLO_BUILDER_CHLOBUILDER_H_
#define STABLEHLO_BUILDER_CHLOBUILDER_H_

#include <cstdint>
#include <optional>
#include <type_traits>

#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Types.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace mlir {
namespace chlo {

/////////////////
// GENERATED APIs
/////////////////

#include "stablehlo/integrations/cpp/builder/ChloBuilder.h.inc"

/////////////////
// MANUAL APIs
/////////////////

MlirOp ConstantLike(MlirOp input, DenseElementsAttr val);

namespace detail {

MlirOp RaggedDotWithPreferredType(
    const MlirOp& lhs, const MlirOp& rhs, const MlirOp& groupSizes,
    RaggedDotDimensionNumbersAttr raggedDotDimensionNumbers,
    ArrayAttr precisionConfig, Type preferredElementType);

}  // namespace detail

// Better RaggedDot builders (mirroring stablehlo::DotGeneral).
// RaggedDot does not support full type inference because the result element
// type cannot be inferred from operands, however the result shape (including
// dynamic dimension bounds) can be. Defaults to `lhs`'s element type when
// `preferredElementType` is omitted.
MlirOp RaggedDot(
    const MlirOp& lhs, const MlirOp& rhs, const MlirOp& groupSizes,
    RaggedDotDimensionNumbersAttr raggedDotDimensionNumbers,
    ArrayAttr precisionConfig = {},
    std::optional<ElementType> preferredElementType = std::nullopt);
template <typename TypeT,
          std::enable_if_t<std::is_base_of_v<Type, TypeT>, int> = 0>
MlirOp RaggedDot(const MlirOp& lhs, const MlirOp& rhs, const MlirOp& groupSizes,
                 RaggedDotDimensionNumbersAttr raggedDotDimensionNumbers,
                 ArrayAttr precisionConfig, TypeT preferredElementType) {
  return detail::RaggedDotWithPreferredType(
      lhs, rhs, groupSizes, raggedDotDimensionNumbers, precisionConfig,
      preferredElementType);
}

}  // namespace chlo
}  // namespace mlir

#endif  // STABLEHLO_BUILDER_CHLOBUILDER_H_
