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

#include <memory>
#include <utility>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/transforms/conversions/TypeConversion.h"

namespace mlir {
namespace stablehlo {

#define GEN_PASS_DEF_STABLEHLOCONVERTTOSIGNLESSPASS
#include "stablehlo/transforms/Passes.h.inc"

namespace {

// Generic pattern that rewrites any op by rewriting its operands and result
// types. Regions are also rewritten.
class ConvertToSignless : public ConversionPattern {
 public:
  ConvertToSignless(TypeConverter& typeConverter, MLIRContext* context)
      : ConversionPattern(typeConverter, MatchAnyOpTypeTag{}, 0, context) {}

  LogicalResult matchAndRewrite(
      Operation* op, ArrayRef<Value> operands,
      ConversionPatternRewriter& rewriter) const final {
    SmallVector<Type> resultTypes;
    if (failed(typeConverter->convertTypes(op->getResultTypes(), resultTypes)))
      return failure();

    auto* newOp = Operation::create(
        op->getLoc(), op->getName(), resultTypes, operands, op->getAttrs(),
        op->getPropertiesStorage(), op->getSuccessors(), op->getNumRegions());
    for (auto regions : llvm::zip(op->getRegions(), newOp->getRegions())) {
      Region& before = std::get<0>(regions);
      Region& parent = std::get<1>(regions);
      rewriter.inlineRegionBefore(before, parent, parent.end());
      if (failed(rewriter.convertRegionTypes(&parent, *typeConverter)))
        return failure();
    }
    rewriter.insert(newOp);
    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};

// A pattern that converts the type of a constant's value attribute.
template <typename OpTy>
class ConvertConstantToSignless : public OpConversionPattern<OpTy> {
 public:
  ConvertConstantToSignless(TypeConverter& typeConverter, MLIRContext* context)
      : OpConversionPattern<OpTy>(typeConverter, context) {}

  LogicalResult matchAndRewrite(
      OpTy constantOp, typename OpTy::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto value = dyn_cast<DenseIntElementsAttr>(adaptor.getValue());
    if (!value) {
      return rewriter.notifyMatchFailure(constantOp,
                                         "expected dense integer value");
    }

    auto values = llvm::to_vector(value.template getValues<APInt>());
    auto shapedType = dyn_cast<ShapedType>(
        this->getTypeConverter()->convertType(constantOp.getType()));
    if (!shapedType) {
      return rewriter.notifyMatchFailure(constantOp,
                                         "expected convertible shaped type");
    }
    auto newValues = DenseIntElementsAttr::get(shapedType, values);

    rewriter.replaceOpWithNewOp<OpTy>(constantOp, newValues);
    return success();
  }
};

struct StablehloConvertToSignlessPass
    : public impl::StablehloConvertToSignlessPassBase<
          StablehloConvertToSignlessPass> {
  using StablehloConvertToSignlessPassBase::StablehloConvertToSignlessPassBase;

  LogicalResult initialize(MLIRContext* context) override {
    converter = std::make_shared<stablehlo::RemoveSignTypeConverter>();
    target = std::make_shared<ConversionTarget>(*context);
    auto* conv = converter.get();
    target->markUnknownOpDynamicallyLegal([conv](Operation* op) {
      return conv->isLegal(op->getOperandTypes()) &&
             conv->isLegal(op->getResultTypes());
    });
    target->addDynamicallyLegalOp<func::FuncOp>([conv](func::FuncOp op) {
      return conv->isSignatureLegal(op.getFunctionType());
    });
    target->addDynamicallyLegalOp<arith::ConstantOp>(
        [conv](arith::ConstantOp op) {
          return conv->isLegal(op.getType()) &&
                 conv->isLegal(op.getValue().getType());
        });
    target->addDynamicallyLegalOp<stablehlo::ConstantOp>(
        [conv](stablehlo::ConstantOp op) {
          return conv->isLegal(op.getType()) &&
                 conv->isLegal(op.getValue().getType());
        });

    RewritePatternSet patterns_(context);
    patterns_
        .add<ConvertToSignless, ConvertConstantToSignless<arith::ConstantOp>,
             ConvertConstantToSignless<stablehlo::ConstantOp>>(*converter,
                                                               context);
    // FuncOp is special as it has type encoding via attributes.
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns_,
                                                                   *converter);
    patterns = std::move(patterns_);
    return success();
  }

  void runOnOperation() override {
    auto module = getOperation();
    if (failed(applyFullConversion(module, *target, patterns))) {
      signalPassFailure();
    }
  }

 private:
  std::shared_ptr<stablehlo::RemoveSignTypeConverter> converter;
  std::shared_ptr<ConversionTarget> target;
  FrozenRewritePatternSet patterns;
};

}  // namespace

}  // namespace stablehlo
}  // namespace mlir
