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

#include <complex>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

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
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/reference/Ops.h"
#include "stablehlo/reference/Tensor.h"
#include "stablehlo/reference/Value.h"

// Include builder headers after reference/Ops.h so StablehloBuilder.h's
// Transpose() function does not hide the Transpose enum under -fno-modules.
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace mlir {
namespace stablehlo {

namespace {

// Wrap a module builder and register the classes needed
class StablehloModuleBuilder {
 public:
  StablehloModuleBuilder()
      : context_(), module_builder_(context_, mlir::unknownLoc(context_)) {
    DialectRegistry registry;
    registerAllDialects(registry);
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

TEST(MlirBuilderTest, SmokeTest) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2xi64>) -> tensor<2xi64> {
    %c = stablehlo.constant dense<1> : tensor<2xi64>
    %0 = stablehlo.add %arg0, %c : tensor<2xi64>
    return %0 : tensor<2xi64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type2xi64 = makeTensorType(mb->getContext(), {2}, ElementType::I64);
    auto arg0 = func::Argument(fb, type2xi64);
    auto cst = Constant(fb, mlir::makeConstant(1L, type2xi64));
    auto add = Add(arg0, cst);
    func::Return(fb, {add});
  }

  // TODO: Make these a FileCheck based test.
  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, TupleWithReferenceInterpreter) {
  StablehloModuleBuilder mb;
  auto& context = mb->getContext();
  auto token = afterAllOp({}, &context);
  reference::Tuple tuple =
      tupleOp({token}, TupleType::get(&context, {token.getType()}));
  EXPECT_TRUE(getTupleElementOp(tuple, 0).isToken());

  {
    func::FunctionBuilder fb(mb.get(), "main");
    auto arg = func::Argument(fb, token.getType());
    auto result = Tuple(fb, {arg});
    EXPECT_EQ(result.getType(), tuple.getType());
    func::Return(fb, {result});
  }
  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
}

TEST(MlirBuilderTest, BinaryOps) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2xi64>) -> tensor<2xi64> {
    %c = stablehlo.constant dense<1> : tensor<2xi64>
    %0 = stablehlo.add %arg0, %c : tensor<2xi64>
    %1 = stablehlo.subtract %arg0, %0 : tensor<2xi64>
    %2 = stablehlo.multiply %arg0, %1 : tensor<2xi64>
    %3 = stablehlo.divide %arg0, %2 : tensor<2xi64>
    return %3 : tensor<2xi64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    func::FunctionBuilder fb(mb.get(), "main");
    auto type2xi64 = makeTensorType(mb->getContext(), {2}, ElementType::I64);
    auto arg0 = func::Argument(fb, type2xi64);
    auto cst = Constant(fb, mlir::makeConstant(1L, type2xi64));
    auto add = Add(arg0, cst);
    auto sub = Subtract(arg0, add);
    auto mul = Mul(arg0, sub);
    auto div = Div(arg0, mul);
    func::Return(fb, div);
  }

  // TODO: Make these a FileCheck based test.
  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, UnaryOps) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.abs %arg0 : tensor<2xf32>
    %1 = stablehlo.sine %0 : tensor<2xf32>
    %2 = stablehlo.cosine %1 : tensor<2xf32>
    return %2 : tensor<2xf32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    func::FunctionBuilder fb(mb.get(), "main");
    auto type2xi64 = makeTensorType(mb->getContext(), {2}, ElementType::F32);
    auto arg0 = func::Argument(fb, type2xi64);
    auto abs = Abs(arg0);
    auto sine = Sine(abs);
    auto cosine = Cosine(sine);
    func::Return(fb, cosine);
  }

  // TODO: Make these a FileCheck based test.
  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, DotOp) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3x2xf32>) -> tensor<2x2xf32> {
    %0 = stablehlo.dot %arg0, %arg1, precision = [HIGHEST, HIGHEST] : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
    return %0 : tensor<2x2xf32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    func::FunctionBuilder fb(mb.get(), "main");
    auto& ctx = fb.getContext();
    auto type2x3xi64 = makeTensorType(ctx, {2, 3}, ElementType::F32);
    auto type3x2xi64 = makeTensorType(ctx, {3, 2}, ElementType::F32);
    auto arg0 = func::Argument(fb, type2x3xi64);
    auto arg1 = func::Argument(fb, type3x2xi64);
    auto precision = PrecisionConfigAttr::get(
        &ctx, {Precision::HIGHEST, Precision::HIGHEST});
    auto dot = stablehlo::Dot(arg0, arg1, precision);
    func::Return(fb, dot);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, DotGeneralOp) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2x2x2xi64>, %arg1: tensor<2x2x2xi64>) -> tensor<2x2x2xi64> {
    %0 = stablehlo.dot_general %arg0, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : (tensor<2x2x2xi64>, tensor<2x2x2xi64>) -> tensor<2x2x2xi64>
    return %0 : tensor<2x2x2xi64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    func::FunctionBuilder fb(mb.get(), "main");
    auto& ctx = fb.getContext();
    auto type2x2x2xi64 = makeTensorType(ctx, {2, 2, 2}, ElementType::I64);
    auto arg0 = func::Argument(fb, type2x2x2xi64);
    auto arg1 = func::Argument(fb, type2x2x2xi64);

    // TODO(UX): Can we make DotDimensionNumbersAttr have better builders?
    auto dotDimsAttr = DotDimensionNumbersAttr::get(
        &ctx, /*lhsBatchingDimensions=*/{0},
        /*rhsBatchingDimensions=*/{0}, /*lhsContractingDimensions=*/{2},
        /*rhsContractingDimensions=*/{1});

    auto precision = PrecisionConfigAttr::get(
        &ctx, {Precision::HIGHEST, Precision::HIGHEST});
    auto dot = stablehlo::DotGeneral(arg0, arg1, dotDimsAttr, precision);
    func::Return(fb, dot);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, DotGeneralOpExplicitResultType) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2x3xi8>, %arg1: tensor<3x4xi8>) -> tensor<2x4xi32> {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x3xi8>, tensor<3x4xi8>) -> tensor<2x4xi32>
    return %0 : tensor<2x4xi32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    func::FunctionBuilder fb(mb.get(), "main");
    auto& ctx = fb.getContext();
    auto arg0 =
        func::Argument(fb, makeTensorType(ctx, {2, 3}, ElementType::I8));
    auto arg1 =
        func::Argument(fb, makeTensorType(ctx, {3, 4}, ElementType::I8));
    auto dotDimsAttr = DotDimensionNumbersAttr::get(
        &ctx, /*lhsBatchingDimensions=*/{}, /*rhsBatchingDimensions=*/{},
        /*lhsContractingDimensions=*/{1}, /*rhsContractingDimensions=*/{0});
    auto resultType = makeTensorType(ctx, {2, 4}, ElementType::I32);
    auto dot = stablehlo::DotGeneral(resultType, arg0, arg1, dotDimsAttr);
    func::Return(fb, dot);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, DotGeneralOpExplicitResultTypeConstAndChained) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2x3xi8>, %arg1: tensor<3x4xi8>) -> tensor<2x4xi32> {
    %0 = stablehlo.negate %arg1 : tensor<3x4xi8>
    %1 = stablehlo.negate %arg0 : tensor<2x3xi8>
    %2 = stablehlo.dot_general %1, %0, contracting_dims = [1] x [0] : (tensor<2x3xi8>, tensor<3x4xi8>) -> tensor<2x4xi32>
    return %2 : tensor<2x4xi32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    func::FunctionBuilder fb(mb.get(), "main");
    auto& ctx = fb.getContext();
    const MlirOp arg0 =
        func::Argument(fb, makeTensorType(ctx, {2, 3}, ElementType::I8));
    const MlirOp arg1 =
        func::Argument(fb, makeTensorType(ctx, {3, 4}, ElementType::I8));
    const MlirOp negArg1 = stablehlo::Neg(arg1);
    auto dotDimsAttr = DotDimensionNumbersAttr::get(
        &ctx, /*lhsBatchingDimensions=*/{}, /*rhsBatchingDimensions=*/{},
        /*lhsContractingDimensions=*/{1}, /*rhsContractingDimensions=*/{0});
    auto resultType = makeTensorType(ctx, {2, 4}, ElementType::I32);
    auto dot = stablehlo::DotGeneral(resultType, stablehlo::Neg(arg0), negArg1,
                                     dotDimsAttr);
    func::Return(fb, dot);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, IotaLikeStatic) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2x3xi64>) -> tensor<2x3xi64> {
    %0 = stablehlo.iota dim = 1 : tensor<2x3xi64>
    return %0 : tensor<2x3xi64>
  }
})mlir";
  StablehloModuleBuilder mb;
  {  // Build Main Func
    func::FunctionBuilder fb(mb.get(), "main");
    auto& ctx = fb.getContext();
    auto type2x3xi64 = makeTensorType(ctx, {2, 3}, ElementType::I64);
    auto arg0 = func::Argument(fb, type2x3xi64);
    auto iota = stablehlo::IotaLike(arg0, 1, type2x3xi64.getElementType());
    func::Return(fb, iota);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, IotaLikeScalar) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<i64>) -> tensor<i64> {
    %0 = stablehlo.iota dim = 0 : tensor<1xi64>
    %1 = stablehlo.reshape %0 : (tensor<1xi64>) -> tensor<i64>
    return %1 : tensor<i64>
  }
})mlir";
  StablehloModuleBuilder mb;
  {  // Build Main Func
    func::FunctionBuilder fb(mb.get(), "main");
    auto& ctx = fb.getContext();
    auto typei64 = makeTensorType(ctx, {}, ElementType::I64);
    auto arg0 = func::Argument(fb, typei64);
    auto iota = stablehlo::IotaLike(arg0, 0, typei64.getElementType());
    func::Return(fb, iota);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, IotaLikeDynamic) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2x3xi64>, %arg1: tensor<i32>) -> tensor<?x3xi64, #stablehlo.bounds<2, ?>> {
    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<2x3xi64>, tensor<i32>) -> tensor<?x3xi64, #stablehlo.bounds<2, ?>>
    %1 = stablehlo.iota dim = 1 : tensor<2x3xi64>
    %2 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x3xi64, #stablehlo.bounds<2, ?>>) -> tensor<i32>
    %3 = stablehlo.set_dimension_size %1, %2, dim = 0 : (tensor<2x3xi64>, tensor<i32>) -> tensor<?x3xi64, #stablehlo.bounds<2, ?>>
    return %3 : tensor<?x3xi64, #stablehlo.bounds<2, ?>>
  }
})mlir";
  StablehloModuleBuilder mb;
  {  // Build Main Func
    func::FunctionBuilder fb(mb.get(), "main");
    auto& ctx = fb.getContext();
    auto type2x3xi64 = makeTensorType(ctx, {2, 3}, ElementType::I64);
    auto typei32 = makeTensorType(ctx, {}, ElementType::I32);
    auto arg0 = func::Argument(fb, type2x3xi64);
    auto arg1 = func::Argument(fb, typei32);
    auto sds = stablehlo::SetDimensionSize(arg0, arg1, 0);
    auto iota = stablehlo::IotaLike(sds, 1, type2x3xi64.getElementType());
    func::Return(fb, iota);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ReduceOp) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2xi64>) -> tensor<i64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %0 = stablehlo.reduce(%arg0 init: %c) applies stablehlo.add across dimensions = [0] : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
    return %0 : tensor<i64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    func::FunctionBuilder fb(mb.get(), "main");
    auto type2xi64 = makeTensorType(mb->getContext(), {2}, ElementType::I64);
    auto typei64 = makeTensorType(mb->getContext(), {}, ElementType::I64);
    auto arg0 = func::Argument(fb, type2xi64);
    auto cst = stablehlo::Constant(fb, mlir::makeConstant(1L, typei64));
    auto reduce = stablehlo::Reduce(
        fb, {arg0}, {cst},
        [&typei64](RegionBuilder& body) {
          buildReduceBody<AddOp>(typei64.getElementType(), body.getRegion(),
                                 body.getOpBuilder());
        },
        /*dimensions=*/{0});
    func::Return(fb, reduce);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, BuildMaxAndArgmaxBodyUsesMaxOp) {
  MLIRContext context;
  context.loadDialect<StablehloDialect>();
  OpBuilder builder(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(builder.getUnknownLoc());
  builder.setInsertionPointToEnd(module->getBody());

  buildMaxAndArgmaxBody(builder.getF32Type(), builder.getI32Type(),
                        module->getBodyRegion(), builder);

  Operation& returnOp = module->getBody()->back();
  EXPECT_TRUE(isa<MaxOp>(returnOp.getOperand(0).getDefiningOp()));
  EXPECT_TRUE(isa<SelectOp>(returnOp.getOperand(1).getDefiningOp()));
}

TEST(MlirBuilderTest, BuildMaxAndArgmaxBodyPropagatesNaN) {
  MLIRContext context;
  context.loadDialect<StablehloDialect>();
  OpBuilder builder(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(builder.getUnknownLoc());
  builder.setInsertionPointToEnd(module->getBody());

  buildMaxAndArgmaxBody(builder.getF32Type(), builder.getI32Type(),
                        module->getBodyRegion(), builder);

  auto makeScalar = [&](TypedAttr attr) {
    return InterpreterValue(makeTensor(DenseElementsAttr::get(
        RankedTensorType::get({}, attr.getType()), attr)));
  };
  float nan = std::numeric_limits<float>::quiet_NaN();
  // SelectOp would drop NaN when lhs=NaN and rhs=5.0; MaxOp propagates NaN.
  auto res =
      eval(module->getBodyRegion(), {makeScalar(builder.getF32FloatAttr(nan)),
                                     makeScalar(builder.getI32IntegerAttr(0)),
                                     makeScalar(builder.getF32FloatAttr(5.0f)),
                                     makeScalar(builder.getI32IntegerAttr(1))});
  EXPECT_TRUE(res[0].getTensor().get({}).getFloatValue().isNaN());
}

TEST(MlirBuilderTest, BuildMaxAndArgmaxBodySelectsNaNIndex) {
  MLIRContext context;
  context.loadDialect<StablehloDialect>();
  OpBuilder builder(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(builder.getUnknownLoc());
  builder.setInsertionPointToEnd(module->getBody());

  buildMaxAndArgmaxBody(builder.getF32Type(), builder.getI32Type(),
                        module->getBodyRegion(), builder);

  auto evalIndex = [&](float lhs_val, int32_t lhs_idx, float rhs_val,
                       int32_t rhs_idx) {
    auto makeScalar = [&](TypedAttr attr) {
      return InterpreterValue(makeTensor(DenseElementsAttr::get(
          RankedTensorType::get({}, attr.getType()), attr)));
    };
    auto res = eval(module->getBodyRegion(),
                    {makeScalar(builder.getF32FloatAttr(lhs_val)),
                     makeScalar(builder.getI32IntegerAttr(lhs_idx)),
                     makeScalar(builder.getF32FloatAttr(rhs_val)),
                     makeScalar(builder.getI32IntegerAttr(rhs_idx))});
    EXPECT_TRUE(res[0].getTensor().get({}).getFloatValue().isNaN());
    return res[1].getTensor().get({}).getIntegerValue().getSExtValue();
  };
  float nan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(evalIndex(nan, 0, 5.0f, 1), 0);
  EXPECT_EQ(evalIndex(5.0f, 0, nan, 1), 1);
  EXPECT_EQ(evalIndex(nan, 2, nan, 1), 1);
}

TEST(MlirBuilderTest, GatherOp) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<3xi64>, %arg1: tensor<1x1xi64>) -> tensor<1xi64> {
    %0 = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<3xi64>, tensor<1x1xi64>) -> tensor<1xi64>
    return %0 : tensor<1xi64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    func::FunctionBuilder fb(mb.get(), "main");
    auto& ctx = fb.getContext();
    auto arg0 = func::Argument(fb, makeTensorType(ctx, {3}, ElementType::I64));
    auto arg1 =
        func::Argument(fb, makeTensorType(ctx, {1, 1}, ElementType::I64));
    // TODO(UX): A bit verbose. Could use a better attr builder function.
    auto gatherDims = GatherDimensionNumbersAttr::get(
        &ctx, /*offset_dims=*/{}, /*collapsed_slice_dims=*/{0},
        /*operandBatchingDims=*/{},
        /*startIndicesBatchingDims=*/{}, /*startIndexMap=*/{0},
        /*index_vector_dim=*/1);
    auto gather =
        stablehlo::Gather(arg0, arg1, gatherDims, /*slice_sizes=*/{1});
    func::Return(fb, gather);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, WhileOp) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<i64>) -> tensor<i64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %0 = stablehlo.while(%iterArg = %arg0) : tensor<i64>
    cond {
      %1 = stablehlo.compare LT, %iterArg, %c : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %1 : tensor<i1>
    } do {
      %1 = stablehlo.subtract %iterArg, %c : tensor<i64>
      stablehlo.return %1 : tensor<i64>
    }
    return %0 : tensor<i64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    func::FunctionBuilder fb(mb.get(), "main");
    auto typei64 = makeTensorType(mb->getContext(), {}, ElementType::I64);
    auto arg0 = func::Argument(fb, typei64);
    auto cst = Constant(fb, mlir::makeConstant(1L, typei64));
    auto whl = While(
        fb, arg0,
        [&cst](RegionBuilder& cond) {
          // Note: always use `Arguments(...)` to init block args for WhileOp.
          auto args = Arguments(cond, cond.getOp<WhileOp>());
          auto lt = Compare(args[0], cst, ComparisonDirection::LT);
          return Return(cond, lt);
        },
        [&cst](RegionBuilder& body) {
          auto args = Arguments(body, body.getOp<WhileOp>());
          auto sub1 = Subtract(args[0], cst);
          return Return(body, sub1);
        });
    func::Return(fb, whl);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantPRED) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<i1> {
    %c = stablehlo.constant dense<true> : tensor<i1>
    return %c : tensor<i1>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::PRED);
    auto cst = stablehlo::Constant(fb, makeConstant(true, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantI32) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<i32> {
    %c = stablehlo.constant dense<1> : tensor<i32>
    return %c : tensor<i32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::I32);
    auto cst = stablehlo::Constant(fb, makeConstant(1, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF32) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<f32> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    return %cst : tensor<f32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::F32);
    auto cst = stablehlo::Constant(fb, makeConstant(1.0, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantComplexF32) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<complex<f32>> {
    %cst = stablehlo.constant dense<(1.000000e+00,2.000000e+00)> : tensor<complex<f32>>
    return %cst : tensor<complex<f32>>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::COMPLEXF32);
    auto cst = stablehlo::Constant(
        fb, makeConstant(std::complex<double>(1.0, 2.0), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantPredFromInt) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<i1> {
    %c = stablehlo.constant dense<true> : tensor<i1>
    return %c : tensor<i1>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::PRED);
    auto cst = stablehlo::Constant(fb, makeConstant(1, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantPredFromFloat) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<i1> {
    %c = stablehlo.constant dense<true> : tensor<i1>
    return %c : tensor<i1>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::PRED);
    auto cst = stablehlo::Constant(fb, makeConstant(1.0, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantPredFromComplexF32) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<i1> {
    %c = stablehlo.constant dense<true> : tensor<i1>
    return %c : tensor<i1>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::PRED);
    auto cst = stablehlo::Constant(
        fb, makeConstant(std::complex<double>(1.0, 2.0), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantI32FromPred) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<i32> {
    %c = stablehlo.constant dense<1> : tensor<i32>
    return %c : tensor<i32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::I32);
    auto cst = stablehlo::Constant(fb, makeConstant(true, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantI32FromFloat) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<i32> {
    %c = stablehlo.constant dense<0> : tensor<i32>
    return %c : tensor<i32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::I32);
    auto cst = stablehlo::Constant(fb, makeConstant(0.0, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantI32FromComplexF32) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<i32> {
    %c = stablehlo.constant dense<1> : tensor<i32>
    return %c : tensor<i32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::I32);
    auto cst = stablehlo::Constant(
        fb, makeConstant(std::complex<double>(1.0, 2.0), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF32FromPred) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<f32> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    return %cst : tensor<f32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::F32);
    auto cst = stablehlo::Constant(fb, makeConstant(true, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF32FromInt) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<f32> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    return %cst : tensor<f32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::F32);
    auto cst = stablehlo::Constant(fb, makeConstant(0, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF32FromComplexF32) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<f32> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    return %cst : tensor<f32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::F32);
    auto cst = stablehlo::Constant(
        fb, makeConstant(std::complex<double>(1.0, 2.0), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantComplexF32FromPred) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<complex<f32>> {
    %cst = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<complex<f32>>
    return %cst : tensor<complex<f32>>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::COMPLEXF32);
    auto cst = stablehlo::Constant(fb, makeConstant(true, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantComplexF32FromInt) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<complex<f32>> {
    %cst = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<complex<f32>>
    return %cst : tensor<complex<f32>>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::COMPLEXF32);
    auto cst = stablehlo::Constant(fb, makeConstant(1, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantComplexF32FromFloat) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<complex<f32>> {
    %cst = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<complex<f32>>
    return %cst : tensor<complex<f32>>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::COMPLEXF32);
    auto cst = stablehlo::Constant(fb, makeConstant(1.0, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantPREDArray) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<2xi1> {
    %c = stablehlo.constant dense<[true, false]> : tensor<2xi1>
    return %c : tensor<2xi1>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {2}, ElementType::PRED);
    auto cst = stablehlo::Constant(
        fb, makeConstant(ArrayRef<bool>({true, false}), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantI2Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<4xi2> {
    %c = stablehlo.constant dense<[-2, -1, 0, 1]> : tensor<4xi2>
    return %c : tensor<4xi2>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {4}, ElementType::I2);
    auto cst = stablehlo::Constant(
        fb, makeConstant(ArrayRef<int64_t>({-2, -1, 0, 1}), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantUI2Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<4xui2> {
    %c = stablehlo.constant dense<[0, 1, 2, 3]> : tensor<4xui2>
    return %c : tensor<4xui2>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {4}, ElementType::UI2);
    auto cst = stablehlo::Constant(
        fb, makeConstant(ArrayRef<uint64_t>({0, 1, 2, 3}), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantI4Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<5xi4> {
    %c = stablehlo.constant dense<[-8, -1, 0, 1, 7]> : tensor<5xi4>
    return %c : tensor<5xi4>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {5}, ElementType::I4);
    auto cst = stablehlo::Constant(
        fb, makeConstant(ArrayRef<int64_t>({-8, -1, 0, 1, 7}), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantUI4Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<3xui4> {
    %c = stablehlo.constant dense<[0, 8, 15]> : tensor<3xui4>
    return %c : tensor<3xui4>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {3}, ElementType::UI4);
    auto cst = stablehlo::Constant(
        fb, makeConstant(ArrayRef<uint64_t>({0, 8, 15}), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantI8Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<5xi8> {
    %c = stablehlo.constant dense<[-128, -9, 0, 8, 127]> : tensor<5xi8>
    return %c : tensor<5xi8>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {5}, ElementType::I8);
    auto cst = stablehlo::Constant(
        fb, makeConstant(ArrayRef<int8_t>({-128, -9, 0, 8, 127}), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantUI8Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<3xui8> {
    %c = stablehlo.constant dense<[0, 16, 255]> : tensor<3xui8>
    return %c : tensor<3xui8>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {3}, ElementType::UI8);
    auto cst = stablehlo::Constant(
        fb, makeConstant(ArrayRef<uint8_t>({0, 16, 255}), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantI16Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<5xi16> {
    %c = stablehlo.constant dense<[-32768, -129, 0, 128, 32767]> : tensor<5xi16>
    return %c : tensor<5xi16>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {5}, ElementType::I16);
    auto cst = stablehlo::Constant(
        fb,
        makeConstant(ArrayRef<int64_t>({-32768, -129, 0, 128, 32767}), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantUI16Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<3xui16> {
    %c = stablehlo.constant dense<[0, 256, 65535]> : tensor<3xui16>
    return %c : tensor<3xui16>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {3}, ElementType::UI16);
    auto cst = stablehlo::Constant(
        fb, makeConstant(ArrayRef<uint64_t>({0, 256, 65535}), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantI32Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<5xi32> {
    %c = stablehlo.constant dense<[-2147483648, -65537, 0, 65536, 2147483647]> : tensor<5xi32>
    return %c : tensor<5xi32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {5}, ElementType::I32);
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<int64_t>({-2147483648, -65537, 0, 65536, 2147483647}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantUI32Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<3xui32> {
    %c = stablehlo.constant dense<[0, 65536, 4294967295]> : tensor<3xui32>
    return %c : tensor<3xui32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {3}, ElementType::UI32);
    auto cst = stablehlo::Constant(
        fb, makeConstant(ArrayRef<uint64_t>({0, 65536, 4294967295}), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantI64Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<5xi64> {
    %c = stablehlo.constant dense<[-9223372036854775808, -2147483649, 0, 2147483648, 9223372036854775807]> : tensor<5xi64>
    return %c : tensor<5xi64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {5}, ElementType::I64);
    auto cst = stablehlo::Constant(
        fb,
        makeConstant(ArrayRef<int64_t>({-9223372036854775807 - 1, -2147483649,
                                        0, 2147483648, 9223372036854775807}),
                     type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantUI64Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<3xui64> {
    %c = stablehlo.constant dense<[0, 4294967296, 18446744073709551615]> : tensor<3xui64>
    return %c : tensor<3xui64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {3}, ElementType::UI64);
    auto cst = stablehlo::Constant(
        fb,
        makeConstant(
            ArrayRef<uint64_t>({0, 4294967296, 18446744073709551615UL}), type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF4E2M1FNArray) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<10xf4E2M1FN> {
    %cst = stablehlo.constant dense<[0.000000e+00, -0.000000e+00, 1.000000e+00, 0.000000e+00, 0.000000e+00, 3.000000e+00, 6.000000e+00, -6.000000e+00, 5.000000e-01, -5.000000e-01]> : tensor<10xf4E2M1FN>
    return %cst : tensor<10xf4E2M1FN>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {10}, ElementType::F4E2M1FN);
    double posMax = 6.0;
    double negMax = -6.0;
    double posMinDenorm = 0.5;
    double negMinDenorm = -0.5;
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<double>({0.0, -0.0, 1.0, 0.125, 0.1, 3.1415, posMax,
                                  negMax, posMinDenorm, negMinDenorm}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF6E2M3FNArray) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<10xf6E2M3FN> {
    %cst = stablehlo.constant dense<[0.000000e+00, -0.000000e+00, 1.000000e+00, 1.250000e-01, 1.250000e-01, 3.250000e+00, 7.500000e+00, -7.500000e+00, 1.250000e-01, -1.250000e-01]> : tensor<10xf6E2M3FN>
    return %cst : tensor<10xf6E2M3FN>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {10}, ElementType::F6E2M3FN);
    double posMax = 7.5;
    double negMax = -7.5;
    double posMinDenorm = 0x1p-3;
    double negMinDenorm = -0x1p-3;
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<double>({0.0, -0.0, 1.0, 0.125, 0.1, 3.1415, posMax,
                                  negMax, posMinDenorm, negMinDenorm}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF6E3M2FNArray) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<10xf6E3M2FN> {
    %cst = stablehlo.constant dense<[0.000000e+00, -0.000000e+00, 1.000000e+00, 1.250000e-01, 1.250000e-01, 3.000000e+00, 2.800000e+01, -2.800000e+01, 6.250000e-02, -6.250000e-02]> : tensor<10xf6E3M2FN>
    return %cst : tensor<10xf6E3M2FN>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {10}, ElementType::F6E3M2FN);
    double posMax = 28.0;
    double negMax = -28.0;
    double posMinDenorm = 0x1p-4;
    double negMinDenorm = -0x1p-4;
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<double>({0.0, -0.0, 1.0, 0.125, 0.1, 3.1415, posMax,
                                  negMax, posMinDenorm, negMinDenorm}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF8E3M4Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<11xf8E3M4> {
    %cst = stablehlo.constant dense<[0.000000e+00, -0.000000e+00, 1.000000e+00, 1.250000e-01, 9.375000e-02, 3.125000e+00, 0x70, 0xF0, 0x78, 1.562500e-02, -1.562500e-02]> : tensor<11xf8E3M4>
    return %cst : tensor<11xf8E3M4>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {11}, ElementType::F8E3M4);
    double posInf = std::numeric_limits<double>::infinity();
    double negInf = -std::numeric_limits<double>::infinity();
    double nan = std::numeric_limits<double>::quiet_NaN();
    double posMinDenorm = 0x1p-6;
    double negMinDenorm = -0x1p-6;
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<double>({0.0, -0.0, 1.0, 0.125, 0.1, 3.1415, posInf,
                                  negInf, nan, posMinDenorm, negMinDenorm}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF8E4M3B11FNUZArray) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<11xf8E4M3B11FNUZ> {
    %cst = stablehlo.constant dense<[0.000000e+00, 0.000000e+00, 1.000000e+00, 1.250000e-01, 1.015630e-01, 3.250000e+00, 3.000000e+01, -3.000000e+01, 0x80, 1.220700e-04, -1.220700e-04]> : tensor<11xf8E4M3B11FNUZ>
    return %cst : tensor<11xf8E4M3B11FNUZ>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type =
        makeTensorType(fb.getContext(), {11}, ElementType::F8E4M3B11FNUZ);
    double posMax = 30.0;
    double negMax = -30.0;
    double nan = std::numeric_limits<double>::quiet_NaN();
    double posMinDenorm = 0x1p-13;
    double negMinDenorm = -0x1p-13;
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<double>({0.0, -0.0, 1.0, 0.125, 0.1, 3.1415, posMax,
                                  negMax, nan, posMinDenorm, negMinDenorm}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF8E4M3Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<11xf8E4M3> {
    %cst = stablehlo.constant dense<[0.000000e+00, -0.000000e+00, 1.000000e+00, 1.250000e-01, 1.015630e-01, 3.250000e+00, 0x78, 0xF8, 0x7C, 1.953130e-03, -1.953130e-03]> : tensor<11xf8E4M3>
    return %cst : tensor<11xf8E4M3>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {11}, ElementType::F8E4M3);
    double posInf = std::numeric_limits<double>::infinity();
    double negInf = -std::numeric_limits<double>::infinity();
    double nan = std::numeric_limits<double>::quiet_NaN();
    double posMinDenorm = 0x1p-9;
    double negMinDenorm = -0x1p-9;
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<double>({0.0, -0.0, 1.0, 0.125, 0.1, 3.1415, posInf,
                                  negInf, nan, posMinDenorm, negMinDenorm}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF8E4M3FNArray) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<11xf8E4M3FN> {
    %cst = stablehlo.constant dense<[0.000000e+00, -0.000000e+00, 1.000000e+00, 1.250000e-01, 1.015630e-01, 3.250000e+00, 4.480000e+02, -4.480000e+02, 0x7F, 1.953130e-03, -1.953130e-03]> : tensor<11xf8E4M3FN>
    return %cst : tensor<11xf8E4M3FN>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {11}, ElementType::F8E4M3FN);
    double posMax = 448.0;
    double negMax = -448.0;
    double nan = std::numeric_limits<double>::quiet_NaN();
    double posMinDenorm = 0x1p-9;
    double negMinDenorm = -0x1p-9;
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<double>({0.0, -0.0, 1.0, 0.125, 0.1, 3.1415, posMax,
                                  negMax, nan, posMinDenorm, negMinDenorm}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF8E4M3FNUZArray) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<11xf8E4M3FNUZ> {
    %cst = stablehlo.constant dense<[0.000000e+00, 0.000000e+00, 1.000000e+00, 1.250000e-01, 1.015630e-01, 3.250000e+00, 2.400000e+02, -2.400000e+02, 0x80, 9.765620e-04, -9.765620e-04]> : tensor<11xf8E4M3FNUZ>
    return %cst : tensor<11xf8E4M3FNUZ>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {11}, ElementType::F8E4M3FNUZ);
    double posMax = 240.0;
    double negMax = -240.0;
    double nan = std::numeric_limits<double>::quiet_NaN();
    double posMinDenorm = 0x1p-10;
    double negMinDenorm = -0x1p-10;
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<double>({0.0, -0.0, 1.0, 0.125, 0.1, 3.1415, posMax,
                                  negMax, nan, posMinDenorm, negMinDenorm}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF8E5M2Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<11xf8E5M2> {
    %cst = stablehlo.constant dense<[0.000000e+00, -0.000000e+00, 1.000000e+00, 1.250000e-01, 9.375000e-02, 3.000000e+00, 0x7C, 0xFC, 0x7E, 1.525880e-05, -1.525880e-05]> : tensor<11xf8E5M2>
    return %cst : tensor<11xf8E5M2>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {11}, ElementType::F8E5M2);
    double posInf = std::numeric_limits<double>::infinity();
    double negInf = -std::numeric_limits<double>::infinity();
    double nan = std::numeric_limits<double>::quiet_NaN();
    double posMinDenorm = 0x1p-16;
    double negMinDenorm = -0x1p-16;
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<double>({0.0, -0.0, 1.0, 0.125, 0.1, 3.1415, posInf,
                                  negInf, nan, posMinDenorm, negMinDenorm}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF8E5M2FNUZArray) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<11xf8E5M2FNUZ> {
    %cst = stablehlo.constant dense<[0.000000e+00, 0.000000e+00, 1.000000e+00, 1.250000e-01, 9.375000e-02, 3.000000e+00, 5.734400e+04, -5.734400e+04, 0x80, 7.629390e-06, -7.629390e-06]> : tensor<11xf8E5M2FNUZ>
    return %cst : tensor<11xf8E5M2FNUZ>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {11}, ElementType::F8E5M2FNUZ);
    double posMax = 57344.0;
    double negMax = -57344.0;
    double nan = std::numeric_limits<double>::quiet_NaN();
    double posMinDenorm = 0x1p-17;
    double negMinDenorm = -0x1p-17;
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<double>({0.0, -0.0, 1.0, 0.125, 0.1, 3.1415, posMax,
                                  negMax, nan, posMinDenorm, negMinDenorm}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF8E5M3FNUArray) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<10xf8E5M3FNU> {
    %cst = stablehlo.constant dense<[0.000000e+00, 1.000000e+00, 1.250000e-01, 1.015630e-01, 3.250000e+00, 1.146880e+05, 0xFF, 7.629390e-06, 0.000000e+00, 0xFF]> : tensor<10xf8E5M3FNU>
    return %cst : tensor<10xf8E5M3FNU>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {10}, ElementType::F8E5M3FNU);
    double posMax = 114688.0;
    double nan = std::numeric_limits<double>::quiet_NaN();
    double posMinDenorm = 0x1p-17;
    auto cst = stablehlo::Constant(
        fb, makeConstant(ArrayRef<double>({0.0, 1.0, 0.125, 0.1, 3.1415, posMax,
                                           nan, posMinDenorm, -0.0, -1.0}),
                         type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF8E8M0FNUArray) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<8xf8E8M0FNU> {
    %cst = stablehlo.constant dense<[5.877470e-39, 1.000000e+00, 1.250000e-01, 1.250000e-01, 4.000000e+00, 5.877470e-39, 2.000000e+00, 0xFF]> : tensor<8xf8E8M0FNU>
    return %cst : tensor<8xf8E8M0FNU>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {8}, ElementType::F8E8M0FNU);
    double min = 0x1p-127;
    double nan = std::numeric_limits<double>::quiet_NaN();
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<double>({0.0, 1.0, 0.125, 0.1, 3.1415, min, 2.0, nan}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantBF16Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<11xbf16> {
    %cst = stablehlo.constant dense<[0.000000e+00, -0.000000e+00, 1.000000e+00, 1.250000e-01, 1.000980e-01, 3.140630e+00, 0x7F80, 0xFF80, 0x7FC0, 9.183550e-41, -9.183550e-41]> : tensor<11xbf16>
    return %cst : tensor<11xbf16>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {11}, ElementType::BF16);
    double posInf = std::numeric_limits<double>::infinity();
    double negInf = -std::numeric_limits<double>::infinity();
    double nan = std::numeric_limits<double>::quiet_NaN();
    double posMinDenorm = 0x1p-133;
    double negMinDenorm = -0x1p-133;
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<double>({0.0, -0.0, 1.0, 0.125, 0.1, 3.140630, posInf,
                                  negInf, nan, posMinDenorm, negMinDenorm}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF16Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<11xf16> {
    %cst = stablehlo.constant dense<[0.000000e+00, -0.000000e+00, 1.000000e+00, 1.250000e-01, 9.997550e-02, 3.140630e+00, 0x7C00, 0xFC00, 0x7E00, 5.960460e-08, -5.960460e-08]> : tensor<11xf16>
    return %cst : tensor<11xf16>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {11}, ElementType::F16);
    double posInf = std::numeric_limits<double>::infinity();
    double negInf = -std::numeric_limits<double>::infinity();
    double nan = std::numeric_limits<double>::quiet_NaN();
    double posMinDenorm = 0x1p-24;
    double negMinDenorm = -0x1p-24;
    auto cst = stablehlo::Constant(
        fb, makeConstant(
                ArrayRef<double>({0.0, -0.0, 1.0, 0.125, 0.1, 3.140630, posInf,
                                  negInf, nan, posMinDenorm, negMinDenorm}),
                type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF32Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<11xf32> {
    %cst = stablehlo.constant dense<[0.000000e+00, -0.000000e+00, 1.000000e+00, 1.250000e-01, 1.000000e-01, 3.14159274, 0x7F800000, 0xFF800000, 0x7FC00000, 1.401300e-45, -1.401300e-45]> : tensor<11xf32>
    return %cst : tensor<11xf32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {11}, ElementType::F32);
    double posInf = std::numeric_limits<double>::infinity();
    double negInf = -std::numeric_limits<double>::infinity();
    double nan = std::numeric_limits<double>::quiet_NaN();
    double posMinDenorm = std::numeric_limits<float>::denorm_min();
    double negMinDenorm = -std::numeric_limits<float>::denorm_min();
    auto cst = stablehlo::Constant(
        fb, makeConstant(ArrayRef<double>({0.0, -0.0, 1.0, 0.125, 0.1,
                                           3.14159274, posInf, negInf, nan,
                                           posMinDenorm, negMinDenorm}),
                         type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantF64Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<11xf64> {
    %cst = stablehlo.constant dense<[0.000000e+00, -0.000000e+00, 1.000000e+00, 1.250000e-01, 1.000000e-01, 3.1415926535897931, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000000, 4.940660e-324, -4.940660e-324]> : tensor<11xf64>
    return %cst : tensor<11xf64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {11}, ElementType::F64);
    double posInf = std::numeric_limits<double>::infinity();
    double negInf = -std::numeric_limits<double>::infinity();
    double nan = std::numeric_limits<double>::quiet_NaN();
    double posMinDenorm = std::numeric_limits<double>::denorm_min();
    double negMinDenorm = -std::numeric_limits<double>::denorm_min();
    auto cst = stablehlo::Constant(
        fb, makeConstant(ArrayRef<long double>(
                             {0.0, -0.0, 1.0, 0.125, 0.1, 3.1415926535897931,
                              posInf, negInf, nan, posMinDenorm, negMinDenorm}),
                         type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantComplexF32Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<2xcomplex<f32>> {
    %cst = stablehlo.constant dense<[(1.500000e+00,2.500000e+00), (3.500000e+00,4.500000e+00)]> : tensor<2xcomplex<f32>>
    return %cst : tensor<2xcomplex<f32>>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {2}, ElementType::COMPLEXF32);
    auto cst = stablehlo::Constant(
        fb,
        makeConstant(ArrayRef<std::complex<double>>({{1.5, 2.5}, {3.5, 4.5}}),
                     type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantComplexF64Array) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<2xcomplex<f64>> {
    %cst = stablehlo.constant dense<[(1.500000e+00,2.500000e+00), (3.500000e+00,4.500000e+00)]> : tensor<2xcomplex<f64>>
    return %cst : tensor<2xcomplex<f64>>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {2}, ElementType::COMPLEXF64);
    auto cst = stablehlo::Constant(
        fb,
        makeConstant(ArrayRef<std::complex<double>>({{1.5, 2.5}, {3.5, 4.5}}),
                     type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConvertElementTypeF32ToI32) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<2xi32> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<2xf32>
    %0 = stablehlo.convert %cst : (tensor<2xf32>) -> tensor<2xi32>
    return %0 : tensor<2xi32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto& ctx = fb.getContext();
    auto type = makeTensorType(ctx, {2}, ElementType::F32);
    auto cst = stablehlo::Constant(fb, makeConstant(1.0, type));
    auto converted = stablehlo::ConvertElementType(cst, ElementType::I32);
    func::Return(fb, converted);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConvertElementTypeComplexToReal) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<2xf32> {
    %cst = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<2xcomplex<f32>>
    %0 = stablehlo.real %cst : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
    %1 = stablehlo.convert %0 : tensor<2xf32>
    return %1 : tensor<2xf32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto& ctx = fb.getContext();
    auto type = makeTensorType(ctx, {2}, ElementType::COMPLEXF32);
    auto cst = stablehlo::Constant(fb, makeConstant(1.0, type));
    auto converted = stablehlo::ConvertElementType(cst, ElementType::F32);
    func::Return(fb, converted);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantI64SmallVector) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<8xi64> {
    %c = stablehlo.constant dense<[0, 1, 2, 3, 4, 5, 6, 7]> : tensor<8xi64>
    return %c : tensor<8xi64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {8}, ElementType::I64);
    auto cst = stablehlo::Constant(
        fb, makeConstant(SmallVector<int64_t>{0, 1, 2, 3, 4, 5, 6, 7}, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstantI64Vector) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<8xi64> {
    %c = stablehlo.constant dense<[0, 1, 2, 3, 4, 5, 6, 7]> : tensor<8xi64>
    return %c : tensor<8xi64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {8}, ElementType::I64);
    auto cst = stablehlo::Constant(
        fb, makeConstant(std::vector<int64_t>{0, 1, 2, 3, 4, 5, 6, 7}, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, EmptyConstantI64) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<0xi64> {
    %c = stablehlo.constant dense<> : tensor<0xi64>
    return %c : tensor<0xi64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {0}, ElementType::I64);
    auto cst = stablehlo::Constant(fb, makeConstant(ArrayRef<int64_t>{}, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, EmptyConstantMismatchedTypeI64) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<0xi64> {
    %c = stablehlo.constant dense<> : tensor<0xi64>
    return %c : tensor<0xi64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {0}, ElementType::I64);
    // Pass double data with i64 type.
    auto cst = stablehlo::Constant(fb, makeConstant(ArrayRef<double>{}, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, EmptyConstantMismatchedTypeAPIntF64) {
  std::string expected = R"mlir(module {
  func.func @main() -> tensor<0xf64> {
    %cst = stablehlo.constant dense<> : tensor<0xf64>
    return %cst : tensor<0xf64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {0}, ElementType::F64);
    // Pass double data with i64 type.
    auto cst = stablehlo::Constant(fb, makeConstant(ArrayRef<int64_t>{}, type));
    func::Return(fb, {cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, VariadicResult) {
  std::string expected = R"mlir(module {
  func.func @main() -> (tensor<f64>, tensor<f64>) {
    %0:2 = stablehlo.custom_call @two_outs() : () -> (tensor<f64>, tensor<f64>)
    return %0#0, %0#1 : tensor<f64>, tensor<f64>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {}, ElementType::F64);
    SmallVector<Type> resultTypes = {type, type};
    // Pass double data with i64 type.
    auto cc = stablehlo::CustomCall(fb, resultTypes, {}, "two_outs");
    func::Return(fb, {cc});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

////////
// Custom Attribute Tests
////////

TEST(MlirBuilderTest, ResultAccuracyAttrDefault) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.exponential %arg0 : tensor<2xf32>
    return %0 : tensor<2xf32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {2}, ElementType::F32);
    auto arg0 = func::Argument(fb, type);
    auto exp = Exp(arg0);
    func::Return(fb, {exp});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ResultAccuracyAttrHighest) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.exponential %arg0 {result_accuracy = #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>} : tensor<2xf32>
    return %0 : tensor<2xf32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {2}, ElementType::F32);
    auto arg0 = func::Argument(fb, type);
    auto resultAccuracy =
        ResultAccuracyAttr::get(&fb.getContext(), ResultAccuracyMode::HIGHEST);
    auto exp = Exp(arg0, resultAccuracy);
    func::Return(fb, {exp});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ResultAccuracyAttrTolerance) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.exponential %arg0 {result_accuracy = #stablehlo.result_accuracy<atol = 1.000000e-05, ulps = 5, mode = #stablehlo.result_accuracy_mode<TOLERANCE>>} : tensor<2xf32>
    return %0 : tensor<2xf32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {2}, ElementType::F32);
    auto arg0 = func::Argument(fb, type);
    auto resultAccuracy =
        ResultAccuracyAttr::get(&fb.getContext(), /*atol=*/APFloat(1e-5),
                                /*rtol=*/APFloat(0.0), /*ulps=*/5);
    auto exp = Exp(arg0, resultAccuracy);
    func::Return(fb, {exp});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, FrontendAttributesAppend) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.exponential %arg0 {mhlo.frontend_attributes = {bar = "hello", foo = 123 : i32}} : tensor<2xf32>
    return %0 : tensor<2xf32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {2}, ElementType::F32);
    auto arg0 = func::Argument(fb, type);
    auto exp = Exp(arg0);
    stablehlo::AttachFrontendAttribute(
        fb, exp, "foo", fb.getOpBuilder().getI32IntegerAttr(123));
    stablehlo::AttachFrontendAttribute(
        fb, exp, "bar", fb.getOpBuilder().getStringAttr("hello"));
    func::Return(fb, {exp});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, FrontendAttributesOverwrite) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.exponential %arg0 {mhlo.frontend_attributes = {foo = 456 : i32}} : tensor<2xf32>
    return %0 : tensor<2xf32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type = makeTensorType(fb.getContext(), {2}, ElementType::F32);
    auto arg0 = func::Argument(fb, type);
    auto exp = Exp(arg0);
    stablehlo::AttachFrontendAttribute(
        fb, exp, "foo", fb.getOpBuilder().getI32IntegerAttr(123));
    stablehlo::AttachFrontendAttribute(
        fb, exp, "foo", fb.getOpBuilder().getI32IntegerAttr(456));
    func::Return(fb, {exp});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

template <typename T, typename TypeArg, typename = void>
struct HasTypedScalarConstant : std::false_type {};
template <typename T, typename TypeArg>
struct HasTypedScalarConstant<
    T, TypeArg,
    std::void_t<decltype(Constant(std::declval<MlirBuilder&>(),
                                  std::declval<T>(), std::declval<TypeArg>()))>>
    : std::true_type {};

static_assert(HasTypedScalarConstant<int32_t, Type>::value);
static_assert(HasTypedScalarConstant<float, Type>::value);
static_assert(HasTypedScalarConstant<bool, Type>::value);
static_assert(HasTypedScalarConstant<std::complex<double>, Type>::value);
static_assert(HasTypedScalarConstant<int32_t, ElementType>::value);
static_assert(HasTypedScalarConstant<float, ElementType>::value);
static_assert(HasTypedScalarConstant<bool, ElementType>::value);
static_assert(HasTypedScalarConstant<std::complex<double>, ElementType>::value);
static_assert(!HasTypedScalarConstant<std::complex<int>, Type>::value);
static_assert(!HasTypedScalarConstant<std::complex<int>, ElementType>::value);
static_assert(!HasTypedScalarConstant<std::vector<int64_t>, Type>::value);
static_assert(!HasTypedScalarConstant<SmallVector<int64_t>, Type>::value);
static_assert(!HasTypedScalarConstant<ArrayRef<int64_t>, Type>::value);
static_assert(
    !HasTypedScalarConstant<std::vector<int64_t>, ElementType>::value);
static_assert(
    !HasTypedScalarConstant<SmallVector<int64_t>, ElementType>::value);
static_assert(!HasTypedScalarConstant<ArrayRef<int64_t>, ElementType>::value);

TEST(MlirBuilderTest, ConstantTypedScalar) {
  std::string expected = R"mlir(module {
  func.func @main() -> (tensor<i64>, tensor<i32>, tensor<f32>, tensor<i1>, tensor<bf16>) {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %c_0 = stablehlo.constant dense<7> : tensor<i32>
    %cst = stablehlo.constant dense<5.000000e-01> : tensor<f32>
    %c_1 = stablehlo.constant dense<true> : tensor<i1>
    %cst_2 = stablehlo.constant dense<1.500000e+00> : tensor<bf16>
    return %c, %c_0, %cst, %c_1, %cst_2 : tensor<i64>, tensor<i32>, tensor<f32>, tensor<i1>, tensor<bf16>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    func::FunctionBuilder fb(mb.get(), "main");
    auto cI64 = Constant(fb, 1);
    auto cI32 = Constant(fb, 7, ElementType::I32);
    auto cF32 = Constant(fb, 0.5f, ElementType::F32);
    auto cPred = Constant(fb, true, ElementType::PRED);
    auto cBf16 = Constant(fb, 1.5, fb.getOpBuilder().getBF16Type());
    func::Return(fb, {cI64, cI32, cF32, cPred, cBf16});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, BroadcastInDimTargetShape) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>) {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %1 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<3xf32>) -> tensor<2x3xf32>
    return %0, %1 : tensor<2x3xf32>, tensor<2x3xf32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    func::FunctionBuilder fb(mb.get(), "main");
    auto arg0 = func::Argument(
        fb, makeTensorType(fb.getContext(), {3}, ElementType::F32));
    auto zero = Constant(fb, 0.0f, ElementType::F32);
    auto splat = BroadcastInDim(zero, {2, 3});
    auto bcast = BroadcastInDim(arg0, {2, 3}, {1});
    func::Return(fb, {splat, bcast});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, SliceUnitStride) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<4x6xf32>) -> tensor<2x3xf32> {
    %0 = stablehlo.slice %arg0 [1:3, 2:5] : (tensor<4x6xf32>) -> tensor<2x3xf32>
    return %0 : tensor<2x3xf32>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    func::FunctionBuilder fb(mb.get(), "main");
    auto arg0 = func::Argument(
        fb, makeTensorType(fb.getContext(), {4, 6}, ElementType::F32));
    auto sliced = Slice(arg0, {1, 2}, {3, 5});
    func::Return(fb, sliced);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, DotAndDotGeneralPreferredMlirType) {
  std::string expected = R"mlir(module {
  func.func @main(%arg0: tensor<2x3xbf16>, %arg1: tensor<3x4xbf16>) -> (tensor<2x4xf32>, tensor<2x4xbf16>, tensor<2x4xf32>, tensor<2x4xbf16>, tensor<2x4xbf16>, tensor<2x4xf32>, tensor<2x4xbf16>) {
    %0 = stablehlo.dot %arg0, %arg1, precision = [DEFAULT, DEFAULT] : (tensor<2x3xbf16>, tensor<3x4xbf16>) -> tensor<2x4xf32>
    %1 = stablehlo.dot %arg0, %arg1, precision = [DEFAULT, DEFAULT] : (tensor<2x3xbf16>, tensor<3x4xbf16>) -> tensor<2x4xbf16>
    %2 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<2x3xbf16>, tensor<3x4xbf16>) -> tensor<2x4xf32>
    %3 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x3xbf16>, tensor<3x4xbf16>) -> tensor<2x4xbf16>
    %4 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<2x3xbf16>, tensor<3x4xbf16>) -> tensor<2x4xbf16>
    %5 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<2x3xbf16>, tensor<3x4xbf16>) -> tensor<2x4xf32>
    %6 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<2x3xbf16>, tensor<3x4xbf16>) -> tensor<2x4xbf16>
    return %0, %1, %2, %3, %4, %5, %6 : tensor<2x4xf32>, tensor<2x4xbf16>, tensor<2x4xf32>, tensor<2x4xbf16>, tensor<2x4xbf16>, tensor<2x4xf32>, tensor<2x4xbf16>
  }
})mlir";

  StablehloModuleBuilder mb;
  {
    func::FunctionBuilder fb(mb.get(), "main");
    auto& ctx = fb.getContext();
    auto bf16 = fb.getOpBuilder().getBF16Type();
    auto f32 = fb.getOpBuilder().getF32Type();
    auto arg0 = func::Argument(fb, makeTensorType(ctx, {2, 3}, bf16));
    auto arg1 = func::Argument(fb, makeTensorType(ctx, {3, 4}, bf16));
    auto defaultPrec = PrecisionConfigAttr::get(
        &ctx, {Precision::DEFAULT, Precision::DEFAULT});
    auto highestPrec = PrecisionConfigAttr::get(
        &ctx, {Precision::HIGHEST, Precision::HIGHEST});
    auto dotDimsAttr = DotDimensionNumbersAttr::get(
        &ctx, /*lhsBatchingDimensions=*/{}, /*rhsBatchingDimensions=*/{},
        /*lhsContractingDimensions=*/{1}, /*rhsContractingDimensions=*/{0});
    auto algo = DotAlgorithmAttr::get(&ctx, bf16, bf16, f32, 1, 1, 1, false);

    auto dotF32 = Dot(arg0, arg1, defaultPrec, f32);
    auto dotDefaultElem = Dot(arg0, arg1, defaultPrec, {});
    auto dotGenF32 = DotGeneral(arg0, arg1, dotDimsAttr, highestPrec, f32);
    auto dotGenNullType =
        DotGeneral(arg0, arg1, dotDimsAttr, ArrayAttr(), Type());
    auto dotGenDefaultElem =
        DotGeneral(arg0, arg1, dotDimsAttr, defaultPrec, {});
    auto dotGenAlgo =
        DotGeneral(arg0, arg1, dotDimsAttr, defaultPrec, f32, algo);
    auto dotGenAlgoDefaultElem =
        DotGeneral(arg0, arg1, dotDimsAttr, defaultPrec, {}, algo);
    func::Return(fb, {dotF32, dotDefaultElem, dotGenF32, dotGenNullType,
                      dotGenDefaultElem, dotGenAlgo, dotGenAlgoDefaultElem});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

}  // namespace stablehlo
}  // namespace mlir
