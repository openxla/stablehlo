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

#include <string>

#include "gtest/gtest.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/ChloBuilder.h"
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace mlir {
namespace chlo {

namespace {

// Wrap a module builder and register the classes needed
class ChloModuleBuilder {
 public:
  ChloModuleBuilder()
      : context_(), module_builder_(context_, mlir::unknownLoc(context_)) {
    DialectRegistry registry;
    stablehlo::registerAllDialects(registry);
    context_.appendDialectRegistry(registry);
    context_.loadAllAvailableDialects();
  }

  ModuleBuilder& get() { return module_builder_; }
  ModuleBuilder* operator->() { return &module_builder_; }

 private:
  MLIRContext context_;
  ModuleBuilder module_builder_;
};

// TODO: Make a FileCheck matcher

}  // namespace

TEST(ChloBuilderTest, SmokeTest) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2xi64>) -> tensor<2xi64> {
    %0 = chlo.constant dense<1> : tensor<i64>
    %1 = chlo.broadcast_add %arg0, %0 : (tensor<2xi64>, tensor<i64>) -> tensor<2xi64>
    return %1 : tensor<2xi64>
  }
})mlir";

  ChloModuleBuilder mb;
  {  // Build Main Func
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type2xi64 = makeTensorType(mb->getContext(), {2}, ElementType::I64);
    auto typeScalari64 = makeTensorType(mb->getContext(), {}, ElementType::I64);
    auto arg0 = func::Argument(fb, type2xi64);
    auto cst = Constant(fb, mlir::makeConstant(1L, typeScalari64));
    auto add = BroadcastAdd(arg0, cst);
    func::Return(fb, {add});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantLike) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2xi64>) -> tensor<2xi64> {
    %0 = "chlo.constant_like"(%arg0) <{value = 1 : i64}> : (tensor<2xi64>) -> tensor<2xi64>
    return %0 : tensor<2xi64>
  }
})mlir";

  ChloModuleBuilder mb;
  {  // Build Main Func
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type2xi64 = makeTensorType(mb->getContext(), {2}, ElementType::I64);
    auto typeScalari64 = makeTensorType(mb->getContext(), {}, ElementType::I64);
    auto arg0 = func::Argument(fb, type2xi64);
    auto cst = ConstantLike(arg0, mlir::makeConstant(1L, typeScalari64));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantLikeBounded) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2xi64>, %arg1: tensor<i32>) -> tensor<?xi32, #stablehlo.bounds<2>> {
    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<2xi64>, tensor<i32>) -> tensor<?xi64, #stablehlo.bounds<2>>
    %1 = "chlo.constant_like"(%0) <{value = 1 : i32}> : (tensor<?xi64, #stablehlo.bounds<2>>) -> tensor<?xi32, #stablehlo.bounds<2>>
    return %1 : tensor<?xi32, #stablehlo.bounds<2>>
  }
})mlir";

  ChloModuleBuilder mb;
  {  // Build Main Func
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type2xi64 = makeTensorType(mb->getContext(), {2}, ElementType::I64);
    auto typei32 = makeTensorType(mb->getContext(), {}, ElementType::I32);
    auto arg0 = func::Argument(fb, type2xi64);
    auto arg1 = func::Argument(fb, typei32);
    auto sds = stablehlo::SetDimensionSize(arg0, arg1, 0);
    auto cst = ConstantLike(sds, mlir::makeConstant(1L, typei32));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(ChloBuilderTest, RaggedDotStaticAndPreferredType) {
  ChloModuleBuilder mb;
  {
    MLIRContext& ctx = mb->getContext();
    Location funcLoc = fileLineColLoc(ctx, "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto lhs =
        func::Argument(fb, makeTensorType(ctx, {2, 8, 4}, ElementType::BF16));
    auto rhs = func::Argument(
        fb, makeTensorType(ctx, {3, 2, 4, 6}, ElementType::BF16));
    auto groupSizes =
        func::Argument(fb, makeTensorType(ctx, {3}, ElementType::I32));
    auto dims = RaggedDotDimensionNumbersAttr::get(
        &ctx, /*lhsBatchingDimensions=*/{0}, /*rhsBatchingDimensions=*/{1},
        /*lhsContractingDimensions=*/{2}, /*rhsContractingDimensions=*/{2},
        /*lhsRaggedDimensions=*/{1}, /*rhsGroupDimensions=*/{0});

    auto outDefault = RaggedDot(lhs, rhs, groupSizes, dims);
    auto outF32 = RaggedDot(lhs, rhs, groupSizes, dims, /*precisionConfig=*/{},
                            ElementType::F32);
    auto outF16 = RaggedDot(lhs, rhs, groupSizes, dims, /*precisionConfig=*/{},
                            getElementType(ctx, ElementType::F16));
    auto outEmptyType =
        RaggedDot(lhs, rhs, groupSizes, dims, /*precisionConfig=*/{}, Type());

    EXPECT_EQ(debugString(outDefault.getType()), "tensor<2x8x6xbf16>");
    EXPECT_EQ(debugString(outF32.getType()), "tensor<2x8x6xf32>");
    EXPECT_EQ(debugString(outF16.getType()), "tensor<2x8x6xf16>");
    EXPECT_EQ(debugString(outEmptyType.getType()), "tensor<2x8x6xbf16>");
    func::Return(fb, {outDefault, outF32, outF16, outEmptyType});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
}

TEST(ChloBuilderTest, RaggedDotBoundedPropagation) {
  ChloModuleBuilder mb;
  {
    MLIRContext& ctx = mb->getContext();
    Location funcLoc = fileLineColLoc(ctx, "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto scalarI32 = makeTensorType(ctx, {}, ElementType::I32);
    auto dimSize = func::Argument(fb, scalarI32);

    // Mode 1: bounded non-contracting ragged dimension propagates.
    auto lhs1 = stablehlo::SetDimensionSize(
        func::Argument(fb, makeTensorType(ctx, {2, 8, 4}, ElementType::BF16)),
        dimSize, 1);
    auto rhs1 = func::Argument(
        fb, makeTensorType(ctx, {3, 2, 4, 6}, ElementType::BF16));
    auto gs1 = func::Argument(fb, makeTensorType(ctx, {3}, ElementType::I32));
    auto dims1 =
        RaggedDotDimensionNumbersAttr::get(&ctx, {0}, {1}, {2}, {2}, {1}, {0});
    auto out1 = RaggedDot(lhs1, rhs1, gs1, dims1);
    EXPECT_EQ(debugString(out1.getType()),
              "tensor<2x?x6xbf16, #stablehlo.bounds<?, 8, ?>>");

    // Mode 1: bounded contracting dimensions drop the bounds encoding.
    auto lhs1c = stablehlo::SetDimensionSize(
        func::Argument(fb, makeTensorType(ctx, {2, 8, 4}, ElementType::BF16)),
        dimSize, 2);
    auto rhs1c = stablehlo::SetDimensionSize(
        func::Argument(fb,
                       makeTensorType(ctx, {3, 2, 4, 6}, ElementType::BF16)),
        dimSize, 2);
    auto out1c = RaggedDot(lhs1c, rhs1c, gs1, dims1);
    EXPECT_EQ(debugString(out1c.getType()), "tensor<2x8x6xbf16>");

    // Mode 2: bounded group_sizes propagates to the leading group dimension.
    auto lhs2 =
        func::Argument(fb, makeTensorType(ctx, {8, 4}, ElementType::BF16));
    auto rhs2 =
        func::Argument(fb, makeTensorType(ctx, {4, 6}, ElementType::BF16));
    auto gs2 = stablehlo::SetDimensionSize(
        func::Argument(fb, makeTensorType(ctx, {3}, ElementType::I32)), dimSize,
        0);
    auto dims2 =
        RaggedDotDimensionNumbersAttr::get(&ctx, {}, {}, {1}, {0}, {1}, {});
    auto out2 = RaggedDot(lhs2, rhs2, gs2, dims2);
    EXPECT_EQ(debugString(out2.getType()),
              "tensor<?x8x6xbf16, #stablehlo.bounds<3, ?, ?>>");

    // Mode 3: bounded batch dimensions pick the tighter bound.
    auto lhs3 = stablehlo::SetDimensionSize(
        func::Argument(fb, makeTensorType(ctx, {6, 8, 4}, ElementType::BF16)),
        dimSize, 0);
    auto rhs3 = stablehlo::SetDimensionSize(
        func::Argument(fb, makeTensorType(ctx, {4, 4, 6}, ElementType::BF16)),
        dimSize, 0);
    auto gs3 = func::Argument(fb, makeTensorType(ctx, {2}, ElementType::I32));
    auto dims3 =
        RaggedDotDimensionNumbersAttr::get(&ctx, {0}, {0}, {2}, {1}, {0}, {});
    auto out3 = RaggedDot(lhs3, rhs3, gs3, dims3);
    EXPECT_EQ(debugString(out3.getType()),
              "tensor<?x8x6xbf16, #stablehlo.bounds<4, ?, ?>>");

    func::Return(fb, {out1, out1c, out2, out3});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
}

}  // namespace chlo
}  // namespace mlir
