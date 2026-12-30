/* Copyright 2024 The StableHLO Authors.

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

#include <cassert>
#include <memory>
#include <utility>

#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/transforms/Passes.h"

namespace mlir {
namespace stablehlo {

#define GEN_PASS_DEF_STABLEHLOLEGALIZECOMPOSITETOCALLPASS
#include "stablehlo/transforms/Passes.h.inc"

namespace {

struct ReplaceCompositeWithCall final
    : OpRewritePattern<mlir::stablehlo::CompositeOp> {
  using OpRewritePattern::OpRewritePattern;

  ReplaceCompositeWithCall(MLIRContext* context)
      : OpRewritePattern<mlir::stablehlo::CompositeOp>(context) {}

  LogicalResult matchAndRewrite(CompositeOp op,
                                PatternRewriter& rewriter) const override {
    auto call =
        mlir::func::CallOp::create(rewriter, op.getLoc(), op.getResultTypes(),
                                   op.getDecomposition(), op.getOperands());
    rewriter.replaceOp(op, call.getResults());
    return success();
  }
};

struct StablehloLegalizeCompositeToCallPass
    : public impl::StablehloLegalizeCompositeToCallPassBase<
          StablehloLegalizeCompositeToCallPass> {
  using StablehloLegalizeCompositeToCallPassBase::
      StablehloLegalizeCompositeToCallPassBase;

  LogicalResult initialize(MLIRContext* context) override {
    auto excludedNames = std::make_shared<llvm::StringSet<>>();
    for (const auto& name : exceptListOption) excludedNames->insert(name);

    target = std::make_shared<ConversionTarget>(*context);
    target->addLegalDialect<stablehlo::StablehloDialect>();
    target->addLegalDialect<func::FuncDialect>();
    target->addDynamicallyLegalOp<stablehlo::CompositeOp>(
        [excludedNames](stablehlo::CompositeOp op) {
          return excludedNames->contains(op.getName());
        });

    RewritePatternSet patterns_(context);
    patterns_.add<ReplaceCompositeWithCall>(context);
    patterns = std::move(patterns_);
    return success();
  }

  void runOnOperation() override {
    bool hasComposite = false;
    getOperation().walk([&](stablehlo::CompositeOp) {
      hasComposite = true;
      return WalkResult::interrupt();
    });
    if (!hasComposite) return;

    if (failed(applyPartialConversion(getOperation(), *target, patterns))) {
      signalPassFailure();
    }
  }

 private:
  std::shared_ptr<ConversionTarget> target;
  FrozenRewritePatternSet patterns;
};
}  // namespace

}  // namespace stablehlo
}  // namespace mlir
