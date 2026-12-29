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

#include "stablehlo/integrations/cpp/builder/ChloBuilder.h"

#include <cstdint>
#include <optional>

#include "llvm/Support/ErrorHandling.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace mlir {
namespace chlo {

/////////////////
// GENERATED APIs
/////////////////

#include "stablehlo/integrations/cpp/builder/ChloBuilder.cpp.inc"

/////////////////
// MANUAL APIs
/////////////////

MlirOp ConstantLike(MlirOp input, DenseElementsAttr val) {
  MlirBuilder& builder = input.getBuilder();
  auto splat_val = val.getSplatValue<TypedAttr>();
  return builder.create<chlo::ConstantLikeOp>(splat_val, input.getValue());
}

namespace detail {

MlirOp RaggedDotWithPreferredType(
    const MlirOp& lhs, const MlirOp& rhs, const MlirOp& groupSizes,
    RaggedDotDimensionNumbersAttr raggedDotDimensionNumbers,
    ArrayAttr precisionConfig, Type preferredElementType) {
  auto lhsType = mlir::dyn_cast<RankedTensorType>(lhs.getType());
  auto rhsType = mlir::dyn_cast<RankedTensorType>(rhs.getType());
  auto groupSizesType = mlir::dyn_cast<RankedTensorType>(groupSizes.getType());
  if (!lhsType || !rhsType || !groupSizesType || !raggedDotDimensionNumbers)
    llvm::report_fatal_error(
        "Failed to infer ragged_dot op type from operand types.");

  RaggedDotOp::Properties props;
  props.ragged_dot_dimension_numbers = raggedDotDimensionNumbers;
  props.precision_config = precisionConfig;
  Value operands[3] = {lhs.getValue(), rhs.getValue(), groupSizes.getValue()};
  SmallVector<ShapedTypeComponents, 1> inferredShapes;
  if (failed(RaggedDotOp::inferReturnTypeComponents(
          &lhs.getContext(), lhs.getValue().getLoc(), ValueRange(operands),
          DictionaryAttr(),
          PropertyRef(TypeID::get<RaggedDotOp::Properties>(), &props),
          /*regions=*/{}, inferredShapes)) ||
      inferredShapes.size() != 1)
    llvm::report_fatal_error(
        "Failed to infer ragged_dot op type from operand types.");

  Type elementType =
      preferredElementType ? preferredElementType : lhsType.getElementType();
  auto resultType =
      RankedTensorType::get(inferredShapes[0].getDims(), elementType,
                            inferredShapes[0].getAttribute());
  return chlo::RaggedDot(resultType, lhs, rhs, groupSizes,
                         raggedDotDimensionNumbers, precisionConfig);
}

}  // namespace detail

MlirOp RaggedDot(const MlirOp& lhs, const MlirOp& rhs, const MlirOp& groupSizes,
                 RaggedDotDimensionNumbersAttr raggedDotDimensionNumbers,
                 ArrayAttr precisionConfig,
                 std::optional<ElementType> preferredElementType) {
  Type elementType =
      preferredElementType.has_value()
          ? getElementType(lhs.getContext(), *preferredElementType)
          : Type();
  return detail::RaggedDotWithPreferredType(lhs, rhs, groupSizes,
                                            raggedDotDimensionNumbers,
                                            precisionConfig, elementType);
}

}  // namespace chlo
}  // namespace mlir
