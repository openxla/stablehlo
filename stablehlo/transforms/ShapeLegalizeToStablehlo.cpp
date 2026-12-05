/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.
   Copyright 2023 The StableHLO Authors.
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

#include <cstdint>
#include <memory>
#include <utility>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Shape/IR/Shape.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/transforms/Passes.h"

namespace mlir {
namespace stablehlo {

#define GEN_PASS_DEF_SHAPELEGALIZETOSTABLEHLOPASS
#include "stablehlo/transforms/Passes.h.inc"

namespace {

bool isShapedOfI32(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && !type.getEncoding() &&
         type.getElementType().isSignlessInteger(32);
}

bool isStablehloSignlessIntOrPred(Type type) {
  auto intType = dyn_cast<IntegerType>(type);
  if (!intType || !intType.isSignless()) return false;
  unsigned w = intType.getWidth();
  return w == 1 || w == 2 || w == 4 || w == 8 || w == 16 || w == 32 || w == 64;
}

// Cast from index-based shape representation used in the Shape dialect to the
// i32-based representation used in HLO:
//   * index => tensor<i32>.
//   * tensor<Nxindex> => tensor<Nxi32>.
//   * All i32-based types from above => themselves.
// There is no convenient op that can express this, so we're using
// unrealized_conversion_cast (with the idea that all these casts will
// annihilate at the end of the pass).
Value castToI32(PatternRewriter& rewriter, Location loc, Value value) {
  Type resultType;
  if (value.getType().isIndex())
    resultType = RankedTensorType::get({}, rewriter.getI32Type());
  if (auto valueType = dyn_cast<RankedTensorType>(value.getType())) {
    if (!valueType.hasStaticShape() || valueType.getEncoding()) return {};
    if (valueType.getElementType().isSignlessInteger(32)) return value;
    if (valueType.getElementType().isIndex())
      resultType =
          RankedTensorType::get(valueType.getShape(), rewriter.getI32Type());
  }
  if (!resultType) return {};
  auto cast =
      UnrealizedConversionCastOp::create(rewriter, loc, resultType, value);
  return cast.getResult(0);
}

bool isIndexOrShapedOfIndex(Value value) {
  if (value.getType().isIndex()) return true;
  auto type = dyn_cast<ShapedType>(value.getType());
  return type && type.getElementType().isIndex();
}

// Cast from the i32-based shape representation used in HLO to the index-based
// representation used in the Shape dialect:
//   * tensor<i32> => index.
//   * tensor<Nxi32> => tensor<Nxindex>.
//   * All index-based types from above => themselves.
// There is no convenient op that can express this, so we're using
// unrealized_conversion_cast (with the idea that all these casts will
// annihilate at the end of the pass).
Value castToIndex(PatternRewriter& rewriter, Location loc, Value value,
                  bool forceTensor = false) {
  Type resultType;
  if (value.getType().isIndex()) {
    if (!forceTensor) return value;
    resultType = RankedTensorType::get({}, rewriter.getIndexType());
  }
  if (auto valueType = dyn_cast<RankedTensorType>(value.getType())) {
    if (!valueType.hasStaticShape() || valueType.getEncoding()) return {};
    if (valueType.getElementType().isSignlessInteger(32)) {
      if (valueType.getRank() == 0 && !forceTensor) {
        resultType = rewriter.getIndexType();
      } else {
        resultType = RankedTensorType::get(valueType.getShape(),
                                           rewriter.getIndexType());
      }
    }
    if (valueType.getElementType().isIndex()) return value;
  }
  if (!resultType) return {};
  auto cast =
      UnrealizedConversionCastOp::create(rewriter, loc, resultType, value);
  return cast.getResult(0);
}

Value maybeCastToIndex(Value result, Value value, PatternRewriter& rewriter) {
  if (isShapedOfI32(result)) return value;
  return castToIndex(rewriter, value.getLoc(), value);
}

Value convertToConstantOrI32Cast(Value value, PatternRewriter& rewriter) {
  if (auto constIndex =
          dyn_cast_or_null<arith::ConstantIndexOp>(value.getDefiningOp())) {
    if (!llvm::isInt<32>(constIndex.value())) return {};
    return ConstantOp::create(
        rewriter, value.getLoc(),
        DenseIntElementsAttr::get<int32_t>(
            RankedTensorType::get({}, rewriter.getI32Type()),
            static_cast<int32_t>(constIndex.value())));
  }
  return castToI32(rewriter, value.getLoc(), value);
}

struct ConvertNumElementsOpPattern
    : public OpRewritePattern<shape::NumElementsOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(shape::NumElementsOp op,
                                PatternRewriter& rewriter) const override {
    // Cast shape from tensor<Nxindex> to tensor<Nxi32>.
    // This will error out if shape is !shape.shape.
    auto shapeI32 = castToI32(rewriter, op.getLoc(), op.getShape());
    if (!shapeI32) return rewriter.notifyMatchFailure(op, "cast to i32 failed");
    auto shapeType = cast<RankedTensorType>(shapeI32.getType());
    if (shapeType.getRank() != 1) {
      return rewriter.notifyMatchFailure(op, "expected 1D shape tensor");
    }
    int64_t rank = shapeType.getNumElements();

    // Compute the product of the individual dimension sizes.
    // Using this representation instead of ReduceOp because it is more
    // amenable to optimizations. (Reduce can be folded only if the entire
    // shape is static, but individual multiplications can be folded if
    // individual dimensions are static).
    auto resultI32Type = RankedTensorType::get({}, rewriter.getI32Type());
    Value resultI32 = ConstantOp::create(
        rewriter, op.getLoc(),
        DenseIntElementsAttr::get<int32_t>(resultI32Type, 1));
    for (int64_t i = 0; i < rank; ++i) {
      auto sizeI32x1 = SliceOp::create(rewriter, op.getLoc(), shapeI32,
                                       rewriter.getDenseI64ArrayAttr(i),
                                       rewriter.getDenseI64ArrayAttr(i + 1),
                                       rewriter.getDenseI64ArrayAttr(1));
      auto sizeI32 =
          ReshapeOp::create(rewriter, op.getLoc(), resultI32Type, sizeI32x1);
      resultI32 = MulOp::create(rewriter, op.getLoc(), resultI32, sizeI32);
    }

    // Cast result from tensor<i32> to index.
    // This will error out if the result is !shape.size.
    auto resultIndex = castToIndex(rewriter, op.getLoc(), resultI32);
    if (!resultIndex || resultIndex.getType() != op.getType())
      return rewriter.notifyMatchFailure(op, "cast to index failed");
    rewriter.replaceOp(op, resultIndex);
    return success();
  }
};

struct ConvertShapeOfOpPattern : public OpRewritePattern<shape::ShapeOfOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(shape::ShapeOfOp op,
                                PatternRewriter& rewriter) const override {
    auto operandType = dyn_cast<RankedTensorType>(op.getArg().getType());
    if (!operandType)
      return rewriter.notifyMatchFailure(op, "expected ranked operand");

    // Produce a StableHLO equivalent of this shape::ShapeOfOp.
    // This is a very laborious representation because StableHLO is currently
    // lacking convenient tools to express this.
    Value shapeI32;
    if (operandType.getRank() > 0) {
      SmallVector<Value> sizesI32x1;
      for (int64_t i = 0; i < operandType.getRank(); ++i) {
        if (!operandType.isDynamicDim(i) &&
            !llvm::isInt<32>(operandType.getDimSize(i))) {
          return rewriter.notifyMatchFailure(op, "dimension overflows i32");
        }
        auto sizeI32 =
            GetDimensionSizeOp::create(rewriter, op.getLoc(), op.getArg(), i);
        auto sizeI32x1 = ReshapeOp::create(
            rewriter, op.getLoc(),
            RankedTensorType::get({1}, rewriter.getI32Type()), sizeI32);
        sizesI32x1.push_back(sizeI32x1);
      }
      shapeI32 = ConcatenateOp::create(rewriter, op.getLoc(), sizesI32x1,
                                       /*dimension=*/0);
    } else {
      shapeI32 = ConstantOp::create(
          rewriter, op.getLoc(),
          DenseElementsAttr::get(
              RankedTensorType::get({0}, rewriter.getI32Type()),
              ArrayRef<Attribute>()));
    }

    // Cast result from tensor<Nxi32> to tensor<Nxindex>.
    // This will error out if the result is !shape.shape.
    auto shapeIndex = castToIndex(rewriter, op.getLoc(), shapeI32);
    if (!shapeIndex || shapeIndex.getType() != op.getType())
      return rewriter.notifyMatchFailure(op, "cast to index failed");
    rewriter.replaceOp(op, shapeIndex);
    return success();
  }
};

struct ConvertConstShapeOpPattern
    : public OpRewritePattern<shape::ConstShapeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(shape::ConstShapeOp op,
                                PatternRewriter& rewriter) const override {
    auto operandType = dyn_cast<RankedTensorType>(op.getType());
    if (!operandType || !operandType.hasStaticShape() ||
        operandType.getRank() != 1 || operandType.getEncoding()) {
      return rewriter.notifyMatchFailure(op, "expected static 1D operand");
    }
    SmallVector<int32_t> shape;
    for (int64_t val : op.getShape().getValues<int64_t>()) {
      if (!llvm::isInt<32>(val)) {
        return rewriter.notifyMatchFailure(op, "dimension overflows i32");
      }
      shape.push_back(static_cast<int32_t>(val));
    }
    if (static_cast<int64_t>(shape.size()) != operandType.getDimSize(0)) {
      return rewriter.notifyMatchFailure(op, "mismatched shape extent count");
    }
    auto newConst = ConstantOp::create(
        rewriter, op.getLoc(),
        DenseElementsAttr::get(
            RankedTensorType::get({operandType.getDimSize(0)},
                                  rewriter.getI32Type()),
            ArrayRef(shape)));
    auto newConstIndex = castToIndex(rewriter, op.getLoc(), newConst);
    if (!newConstIndex || newConstIndex.getType() != op.getType()) {
      return rewriter.notifyMatchFailure(op, "cast to index failed");
    }
    rewriter.replaceOp(op, newConstIndex);
    return success();
  }
};

struct ConvertIndexCastOpPattern : public OpRewritePattern<arith::IndexCastOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::IndexCastOp op,
                                PatternRewriter& rewriter) const override {
    Value result = op.getIn();
    Type inType = result.getType();
    Type outType = op.getOut().getType();
    if (inType.isIndex() && !isa<ShapedType>(outType)) {
      if (!isStablehloSignlessIntOrPred(outType)) {
        return rewriter.notifyMatchFailure(op, "unsupported output int type");
      }
      if (auto cst =
              dyn_cast_or_null<arith::ConstantIndexOp>(result.getDefiningOp());
          cst && !llvm::isInt<32>(cst.value())) {
        return rewriter.notifyMatchFailure(op, "index constant overflows i32");
      }
      result = castToI32(rewriter, op.getLoc(), result);
      if (outType.isSignlessInteger(1)) {
        Value one = ConstantOp::create(
            rewriter, op.getLoc(),
            DenseIntElementsAttr::get<int32_t>(
                RankedTensorType::get({}, rewriter.getI32Type()), 1));
        result = AndOp::create(rewriter, op.getLoc(), result, one);
      }
      if (!outType.isSignlessInteger(32)) {
        result = ConvertOp::create(rewriter, op.getLoc(), result, outType);
      }
      rewriter.replaceOp(op, UnrealizedConversionCastOp::create(
                                 rewriter, op.getLoc(), outType, result));
      return success();
    }
    if (!isa<ShapedType>(inType) && outType.isIndex()) {
      if (!isStablehloSignlessIntOrPred(inType)) {
        return rewriter.notifyMatchFailure(op, "unsupported input int type");
      }
      if (auto cst =
              dyn_cast_or_null<arith::ConstantIntOp>(result.getDefiningOp());
          cst && !llvm::isInt<32>(cst.value())) {
        return rewriter.notifyMatchFailure(op, "int constant overflows i32");
      }
      result =
          UnrealizedConversionCastOp::create(
              rewriter, op.getLoc(), RankedTensorType::get({}, inType), result)
              .getResult(0);
      if (!inType.isSignlessInteger(32)) {
        result = ConvertOp::create(rewriter, op.getLoc(), result,
                                   rewriter.getI32Type());
        if (inType.isSignlessInteger(1)) {
          result = NegOp::create(rewriter, op.getLoc(), result);
        }
      }
      rewriter.replaceOp(op, UnrealizedConversionCastOp::create(
                                 rewriter, op.getLoc(), outType, result));
      return success();
    }

    if (isIndexOrShapedOfIndex(result)) {
      result = castToI32(rewriter, op.getLoc(), result);
      if (!result) return rewriter.notifyMatchFailure(op, "cast to i32 failed");
    } else if (!isShapedOfI32(result)) {
      return rewriter.notifyMatchFailure(op,
                                         "expected input with index/i32 style");
    }

    if (isIndexOrShapedOfIndex(op.getOut())) {
      result = castToIndex(rewriter, op.getLoc(), result,
                           /*forceTensor=*/isa<RankedTensorType>(outType));
      if (!result || result.getType() != outType) {
        return rewriter.notifyMatchFailure(op, "cast to index failed");
      }
    } else if (!isShapedOfI32(op.getOut()) || result.getType() != outType) {
      return rewriter.notifyMatchFailure(
          op, "expected output with index/i32 style");
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct ConvertMulIOpPattern : public OpRewritePattern<arith::MulIOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::MulIOp op,
                                PatternRewriter& rewriter) const override {
    // We only handle index types.
    if (!isIndexOrShapedOfIndex(op.getLhs()) ||
        !isIndexOrShapedOfIndex(op.getRhs()) ||
        !isIndexOrShapedOfIndex(op.getResult())) {
      return rewriter.notifyMatchFailure(op, "expected index type");
    }
    Value lhs = convertToConstantOrI32Cast(op.getLhs(), rewriter);
    Value rhs = convertToConstantOrI32Cast(op.getRhs(), rewriter);
    if (!lhs || !rhs) return failure();
    Value result = MulOp::create(rewriter, op.getLoc(), lhs, rhs);
    Value indexResult =
        castToIndex(rewriter, op.getLoc(), result,
                    /*forceTensor=*/isa<RankedTensorType>(op.getType()));
    if (!indexResult || indexResult.getType() != op.getType()) return failure();
    rewriter.replaceOp(op, indexResult);
    return success();
  }
};

// Pads input tensor<N x i32> by X ones from the left. The number X is
// determined by input pad. Result is tensor<(X+N) x i32>, where the first X
// elements are ones.
Value padFromLeft(PatternRewriter& rewriter, Location loc, Value input,
                  int64_t pad) {
  Value padI32 = ConstantOp::create(
      rewriter, loc,
      DenseIntElementsAttr::get<int32_t>(
          RankedTensorType::get({pad}, rewriter.getI32Type()), 1));
  return ConcatenateOp::create(rewriter, loc, ValueRange{padI32, input},
                               /*dimension=*/0);
}

struct ConvertShapeBroadcastOpPattern
    : public OpRewritePattern<shape::BroadcastOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(shape::BroadcastOp op,
                                PatternRewriter& rewriter) const override {
    // As defined, op inputs must be 1D tensor or !shape.shape.
    // We only support inputs of two input 1D tensors.
    if (op.getShapes().size() != 2) return failure();
    auto shape1 = castToI32(rewriter, op.getLoc(), op.getShapes().front());
    auto shape2 = castToI32(rewriter, op.getLoc(), op.getShapes().back());
    if (!shape1 || !shape2) return failure();
    auto tensorType1 = dyn_cast<RankedTensorType>(shape1.getType());
    auto tensorType2 = dyn_cast<RankedTensorType>(shape2.getType());
    if (!tensorType1 || !tensorType2 || tensorType1.getRank() != 1 ||
        tensorType2.getRank() != 1) {
      return failure();
    }

    // If the two operand shapes are of different sizes, the smaller one is
    // padded with 1's from the left.
    if (tensorType1.getDimSize(0) < tensorType2.getDimSize(0)) {
      shape1 =
          padFromLeft(rewriter, op.getLoc(), shape1,
                      tensorType2.getDimSize(0) - tensorType1.getDimSize(0));
    } else if (tensorType1.getDimSize(0) > tensorType2.getDimSize(0)) {
      shape2 =
          padFromLeft(rewriter, op.getLoc(), shape2,
                      tensorType1.getDimSize(0) - tensorType2.getDimSize(0));
    }

    // Assuming broadcastable shapes, each extent is rhs[i] when lhs[i] == 1 and
    // lhs[i] otherwise, preserving zero extents paired with unit extents.
    auto broadcastedType = cast<RankedTensorType>(shape1.getType());
    Value broadcasted = shape1;
    if (broadcastedType.getDimSize(0) > 0) {
      Value ones = ConstantOp::create(
          rewriter, op.getLoc(),
          DenseIntElementsAttr::get<int32_t>(broadcastedType, 1));
      Value lhsIsOne = CompareOp::create(rewriter, op.getLoc(), shape1, ones,
                                         ComparisonDirection::EQ);
      broadcasted =
          SelectOp::create(rewriter, op.getLoc(), lhsIsOne, shape2, shape1);
    }

    auto broadcastedIndex = castToIndex(rewriter, op.getLoc(), broadcasted);
    if (!broadcastedIndex || broadcastedIndex.getType() != op.getType())
      return rewriter.notifyMatchFailure(op, "cast to index failed");
    rewriter.replaceOp(op, broadcastedIndex);
    return success();
  }
};

struct ConvertTensorDimPattern : public OpRewritePattern<tensor::DimOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tensor::DimOp op,
                                PatternRewriter& rewriter) const override {
    auto sourceType = dyn_cast<RankedTensorType>(op.getSource().getType());
    auto constIndex =
        dyn_cast_or_null<arith::ConstantIndexOp>(op.getIndex().getDefiningOp());
    if (!sourceType || !constIndex) return failure();
    int64_t dimIdx = constIndex.value();
    if (dimIdx < 0 || dimIdx >= sourceType.getRank() ||
        (!sourceType.isDynamicDim(dimIdx) &&
         !llvm::isInt<32>(sourceType.getDimSize(dimIdx)))) {
      return rewriter.notifyMatchFailure(op, "dimension out of range");
    }
    auto dim = GetDimensionSizeOp::create(rewriter, op->getLoc(),
                                          op.getSource(), dimIdx);
    auto dimIndex = castToIndex(rewriter, op.getLoc(), dim);
    rewriter.replaceOp(op, dimIndex);
    return success();
  }
};

struct ConvertTensorExtractPattern
    : public OpRewritePattern<tensor::ExtractOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tensor::ExtractOp op,
                                PatternRewriter& rewriter) const override {
    SmallVector<int64_t> indices;
    auto tensorType = op.getTensor().getType();
    // We only support getting static indices.
    for (auto index : op.getIndices()) {
      auto constIndex =
          dyn_cast_or_null<arith::ConstantIndexOp>(index.getDefiningOp());
      if (!constIndex)
        return rewriter.notifyMatchFailure(op, "expected constant index op");

      // Check if the index is out of range.
      int64_t idx = indices.size();
      int64_t val = constIndex.value();
      if (tensorType.isDynamicDim(idx) || val < 0 ||
          val >= tensorType.getDimSize(idx)) {
        return rewriter.notifyMatchFailure(op, "index out of range");
      }

      indices.push_back(val);
    }
    auto input = castToI32(rewriter, op.getLoc(), op.getTensor());
    if (!input) return rewriter.notifyMatchFailure(op, "cast to i32 failed");
    auto startIndices = rewriter.getDenseI64ArrayAttr(indices);
    for (auto& index : indices) {
      index += 1;
    }
    auto limitIndices = rewriter.getDenseI64ArrayAttr(indices);

    Value extractedTensor = SliceOp::create(
        rewriter, op.getLoc(), input, startIndices, limitIndices,
        /*strides=*/
        rewriter.getDenseI64ArrayAttr(SmallVector<int64_t>(indices.size(), 1)));
    Value extractedScalarTensor = ReshapeOp::create(
        rewriter, op.getLoc(), RankedTensorType::get({}, rewriter.getI32Type()),
        extractedTensor);
    if (getElementTypeOrSelf(op.getType()).isIndex()) {
      auto extractedIndex =
          castToIndex(rewriter, op.getLoc(), extractedScalarTensor);
      rewriter.replaceOp(op, extractedIndex);
    } else {
      // For the special case when the input is a i32 tensor and output is i32,
      // convert the result back to i32 to be consistent:
      //   unrealized_conversion_cast tensor<i32> -> i32
      rewriter.replaceOp(
          op, UnrealizedConversionCastOp::create(
                  rewriter, op.getLoc(), op.getType(), extractedScalarTensor));
    }
    return success();
  }
};

struct ConvertTensorFromElementsPattern
    : public OpRewritePattern<tensor::FromElementsOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tensor::FromElementsOp op,
                                PatternRewriter& rewriter) const override {
    auto tensorType = dyn_cast_or_null<RankedTensorType>(op.getType());
    if (!tensorType || !tensorType.hasStaticShape() ||
        tensorType.getEncoding()) {
      return rewriter.notifyMatchFailure(op, "expected static tensor");
    }

    if (tensorType.getRank() == 0) {
      if (op.getElements().size() != 1) {
        return rewriter.notifyMatchFailure(op, "expected single element");
      }
      rewriter.replaceOp(
          op, UnrealizedConversionCastOp::create(
                  rewriter, op.getLoc(), op.getType(), op.getElements()[0]));
      return success();
    }

    // We only handle 1D tensor with index types. tensor.from_elements spec
    // allows the same element type only for all input/output.
    if (tensorType.getRank() != 1) return failure();
    if (!isIndexOrShapedOfIndex(op.getResult())) return failure();

    Value tensorI32;
    if (op.getElements().empty()) {
      tensorI32 = ConstantOp::create(
          rewriter, op.getLoc(),
          DenseElementsAttr::get(
              RankedTensorType::get({0}, rewriter.getI32Type()),
              ArrayRef<Attribute>()));
    } else {
      SmallVector<Value> elementI32x1;
      for (Value element : op.getElements()) {
        if (auto constIndex = dyn_cast_or_null<arith::ConstantIndexOp>(
                element.getDefiningOp())) {
          if (!llvm::isInt<32>(constIndex.value())) {
            return rewriter.notifyMatchFailure(op, "element overflows i32");
          }
          elementI32x1.push_back(ConstantOp::create(
              rewriter, op.getLoc(),
              DenseIntElementsAttr::get<int32_t>(
                  RankedTensorType::get({1}, rewriter.getI32Type()),
                  static_cast<int32_t>(constIndex.value()))));
        } else {
          Value elemI32 = castToI32(rewriter, op->getLoc(), element);
          if (!elemI32) {
            return rewriter.notifyMatchFailure(op, "cast to i32 failed");
          }
          elementI32x1.push_back(ReshapeOp::create(
              rewriter, op.getLoc(),
              RankedTensorType::get({1}, rewriter.getI32Type()), elemI32));
        }
      }
      tensorI32 = ConcatenateOp::create(rewriter, op.getLoc(), elementI32x1,
                                        /*dimension=*/0);
    }

    tensorI32 = maybeCastToIndex(op.getResult(), tensorI32, rewriter);
    if (!tensorI32 || tensorI32.getType() != op.getType())
      return rewriter.notifyMatchFailure(op, "cast to index failed");
    rewriter.replaceOp(op, tensorI32);
    return success();
  }
};

template <typename OpType>
struct CastOperandsPattern : public OpRewritePattern<OpType> {
  using OpRewritePattern<OpType>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpType op,
                                PatternRewriter& rewriter) const override {
    if (!llvm::any_of(op->getOperands(), isIndexOrShapedOfIndex))
      return rewriter.notifyMatchFailure(op, "no operands need a cast to i32");

    // If op has operands of type tensor<Nxindex>, cast them to tensor<Nxi32>.
    // If producers of these operands have been transformed into casts from
    // tensor<Nxi32> to tensor<Nxindex>, then these casts will annihilate with
    // each other upon canonicalization.
    SmallVector<Value> operandsI32;
    for (auto operand : op->getOperands()) {
      if (isIndexOrShapedOfIndex(operand)) {
        Value castOperand = castToI32(rewriter, op.getLoc(), operand);
        if (!castOperand) {
          return rewriter.notifyMatchFailure(op, "cast to i32 failed");
        }
        operandsI32.push_back(castOperand);
      } else {
        operandsI32.push_back(operand);
      }
    }

    rewriter.replaceOpWithNewOp<OpType>(
        op, op->getResultTypes(), operandsI32, op.getProperties(),
        op->getDiscardableAttrDictionary().getValue());
    return success();
  }
};

struct ShapeLegalizeToStablehloPass
    : public impl::ShapeLegalizeToStablehloPassBase<
          ShapeLegalizeToStablehloPass> {
  using ShapeLegalizeToStablehloPassBase::ShapeLegalizeToStablehloPassBase;

  LogicalResult initialize(MLIRContext* context) override {
    // In order to make dynamic StableHLO programs compatible with HLO, we need
    // to get rid of all non-StableHLO ops.
    //
    // As an example, a cursory inspection of the TF/XLA bridge, which provides
    // one data point of a StableHLO producer that can generate dynamic
    // programs, reveals the following non-StableHLO ops:
    //   * shape.broadcast
    //   * shape.concat
    //   * shape.cstr_broadcastable
    //   * shape.cstr_eq
    //   * shape.dim
    //   * shape.split_at
    //   * shape.to_extent_tensor
    //   * shape.assuming
    //   * shape.assuming_yield
    //   * tensor.dim
    //   * tensor.extract
    //   * tensor.from_elements
    //
    // Most of these ops are convertible to StableHLO, but the representation is
    // going to be pretty laborious for many of them. Luckily, canonicalization
    // is able to remove unnecessary cruft. At the moment, this pass is a
    // work in progress, so not all of these ops are supported.
    //
    target = std::make_shared<ConversionTarget>(*context);
    target->addIllegalDialect<shape::ShapeDialect>();
    target->addIllegalDialect<tensor::TensorDialect>();
    target->addIllegalOp<arith::IndexCastOp>();
    target->addIllegalOp<arith::MulIOp>();
    target->addDynamicallyLegalDialect<stablehlo::StablehloDialect>(
        [](Operation* op) {
          return !llvm::any_of(op->getOperands(), isIndexOrShapedOfIndex);
        });
    target->addLegalOp<tensor::CastOp>();
    target->addLegalOp<UnrealizedConversionCastOp>();

    // The patterns do what one might expect, converting between MLIR-style
    // and HLO-style shape computations.
    //
    // The only complication is that MLIR style uses index/tensor<Nxindex>
    // whereas HLO style uses tensor<i32>/vararg of tensor<i32>. We bridge
    // this gap by producing unrealized_conversion_cast ops, which we expect
    // to ultimately annihilate with each other upon canonicalization if
    // everything went right.
    RewritePatternSet patterns_(context);
    populateShapeToStablehloPatterns(context, &patterns_);
    patterns = std::move(patterns_);

    return success();
  }

  void runOnOperation() override {
    if (failed(applyPartialConversion(getOperation(), *target, patterns)))
      return signalPassFailure();
  }

 private:
  std::shared_ptr<ConversionTarget> target;
  FrozenRewritePatternSet patterns;
};

}  // namespace

void populateShapeToStablehloPatterns(MLIRContext* context,
                                      RewritePatternSet* patterns) {
  patterns->add<ConvertConstShapeOpPattern>(context);
  patterns->add<ConvertMulIOpPattern>(context);
  patterns->add<ConvertIndexCastOpPattern>(context);
  patterns->add<ConvertNumElementsOpPattern>(context);
  patterns->add<ConvertShapeOfOpPattern>(context);
  patterns->add<ConvertShapeBroadcastOpPattern>(context);
  patterns->add<CastOperandsPattern<DynamicBroadcastInDimOp>>(context);
  patterns->add<CastOperandsPattern<DynamicReshapeOp>>(context);
  patterns->add<ConvertTensorDimPattern>(context);
  patterns->add<ConvertTensorExtractPattern>(context);
  patterns->add<ConvertTensorFromElementsPattern>(context);
}

}  // namespace stablehlo
}  // namespace mlir
