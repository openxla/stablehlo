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
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/ChloBuilder.h"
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
      : context_(), module_builder_(context_, UnknownLoc::get(&context_)) {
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

}  // namespace

TEST(MlirBuilderTest, SimpleAdd) {
  std::string expected = R"(module {
  func.func @main(%arg0: tensor<2xi64>) -> tensor<2xi64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i64>) -> tensor<2xi64>
    %1 = stablehlo.add %arg0, %0 : tensor<2xi64>
    return %1 : tensor<2xi64>
  }
})";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type2xi64 = RankedTensorType::get({2}, fb.getOpBuilder().getI64Type());
    auto arg0 = func::Argument(fb, type2xi64);
    auto cst = stablehlo::Constant(fb, 1);
    auto broadcast = stablehlo::BroadcastInDim(type2xi64, cst, {});
    auto add = stablehlo::Add(arg0, broadcast);
    func::Return(fb, {add});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, MultipleReturn) {
  std::string expected = R"(module {
  func.func @main(%arg0: tensor<2xi64>) -> (tensor<2xi64>, tensor<2xi64>) {
    %c = stablehlo.constant dense<1> : tensor<2xi64>
    return %arg0, %c : tensor<2xi64>, tensor<2xi64>
  }
})";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    auto type2xi64 = makeTensorType(fb.getContext(), {2}, ElementType::I64);
    auto arg0 = func::Argument(fb, type2xi64);
    auto cst = stablehlo::Constant(fb, mlir::makeConstant(1L, type2xi64));
    func::Return(fb, {arg0, cst});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, NoReturn) {
  std::string expected = R"(module {
  func.func @main() {
    return
  }
})";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    Location funcLoc = fileLineColLoc(mb->getContext(), "main.mlir", 1, 1);
    func::FunctionBuilder fb(mb.get(), "main", funcLoc);
    func::Return(fb, {});
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, MixedDialectProgram) {
  std::string expected = R"(module {
  func.func @main(%arg0: tensor<4xi64>) -> tensor<2xi64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %0 = chlo.broadcast_add %arg0, %c : (tensor<4xi64>, tensor<i64>) -> tensor<4xi64>
    %values, %indices = chlo.top_k(%0, k = 2) : tensor<4xi64> -> (tensor<2xi64>, tensor<2xi32>)
    %1 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i64>) -> tensor<2xi64>
    return %1 : tensor<2xi64>
  }
})";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    func::FunctionBuilder fb(mb.get(), "main");
    auto type4xi64 = makeTensorType(fb.getContext(), {4}, ElementType::I64);
    auto arg0 = func::Argument(fb, type4xi64);
    auto cst = stablehlo::Constant(fb, 1);
    auto add = chlo::BroadcastAdd(arg0, cst);
    auto topkAndIndices = chlo::TopK(add, 2);
    auto broadcast =
        stablehlo::BroadcastInDim(topkAndIndices[0].getType(), cst, {});
    func::Return(fb, broadcast);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, TestSourceLocation) {
  std::string expected = R"(#loc1 = loc("main.mlir":1:1)
module {
  func.func @main(%arg0: tensor<i64> loc("main.mlir":1:1)) -> tensor<i64> {
    %c = stablehlo.constant dense<1> : tensor<i64> loc(#loc2)
    return %c : tensor<i64> loc(#loc1)
  } loc(#loc1)
} loc(#loc)
#loc = loc(unknown)
#loc2 = loc("constant.mlir":10:20)
)";

  StablehloModuleBuilder mb;
  {  // Build Main Func
    ScopedBuilderLocation loc(
        mb.get(), fileLineColLoc(mb->getContext(), "main.mlir", 1, 1));
    func::FunctionBuilder fb(mb.get(), "main");
    auto type2xi64 = makeTensorType(fb.getContext(), {}, ElementType::I64);
    auto arg0 = func::Argument(fb, type2xi64);
    static_cast<void>(arg0);  // unused

    // This would typically be a library call, emulate with a lambda.
    auto buildCst = [type2xi64](MlirBuilder& b) {
      ScopedBuilderLocation loc(
          b, fileLineColLoc(b.getContext(), "constant.mlir", 10, 20));
      return stablehlo::Constant(b, mlir::makeConstant(1L, type2xi64));
    };

    func::Return(fb, buildCst(fb));
  }

  OwningOpRef<ModuleOp> module = mb->build();
  std::string moduleString;
  llvm::raw_string_ostream os(moduleString);
  module->print(os, OpPrintingFlags().enableDebugInfo());
  EXPECT_EQ(expected, moduleString);
}

////////
// Region Tests
////////

TEST(MlirBuilderTest, TestOpWithMultipleRegions) {
  std::string expected = R"(module {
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
})";

  StablehloModuleBuilder mb;
  func::FunctionBuilder fb(mb.get(), "main");
  auto arg0Type = makeTensorType(fb.getContext(), {}, ElementType::I64);
  auto arg0 = func::Argument(fb, arg0Type);

  auto cst = stablehlo::Constant(fb, mlir::makeConstant(1L, arg0Type));

  auto loop = stablehlo::While(
      fb, {arg0},
      [&cst](RegionBuilder& cond) {
        auto loopArg0 = Argument(cond, cst.getType());
        auto cmp = stablehlo::Compare(loopArg0, cst,
                                      stablehlo::ComparisonDirection::LT);
        stablehlo::Return(cond, cmp);
      },
      [&cst](RegionBuilder& body) {
        auto loopArg0 = Argument(body, cst.getType());
        auto add = stablehlo::Subtract(loopArg0, cst);
        stablehlo::Return(body, add);
      });
  func::Return(fb, loop);

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(module.get())));
  EXPECT_EQ(expected, debugString(*module));
}

////////
// Func Dialect Tests
////////

TEST(FuncBuilderTest, TestFuncCallbackApi) {
  std::string expected = R"(module {
  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<i64>
    return %0 : tensor<i64>
  }
})";

  StablehloModuleBuilder mb;
  func::Func(mb.get(), "main", [](RegionBuilder& rb) {
    auto type = makeTensorType(rb.getContext(), {}, ElementType::I64);
    auto regArg0 = Argument(rb, type);
    auto regArg1 = Argument(rb, type);
    auto add = Add(regArg0, regArg1);
    func::Return(rb, add);
  });

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(FuncBuilderTest, TestCallOp) {
  std::string expected = R"(module {
  func.func @callee(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<i64>
    return %0 : tensor<i64>
  }
  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
    %0 = call @callee(%arg0, %arg1) : (tensor<i64>, tensor<i64>) -> tensor<i64>
    return %0 : tensor<i64>
  }
})";

  StablehloModuleBuilder mb;

  // Build subfunction
  func::FuncOp callee;
  auto type = makeTensorType(mb->getContext(), {}, ElementType::I64);
  {
    func::FunctionBuilder fb(mb.get(), "callee");
    auto regArg0 = func::Argument(fb, type);
    auto regArg1 = func::Argument(fb, type);
    auto add = Add(regArg0, regArg1);
    func::Return(fb, add);
    callee = fb.build();
  }

  // Build main function
  {
    func::FunctionBuilder fb(mb.get(), "main");
    auto arg0 = func::Argument(fb, type);
    auto arg1 = func::Argument(fb, type);
    auto call = func::Call(fb, callee, {arg0, arg1});
    func::Return(fb, call);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ConstOperandsAndExpressionChaining) {
  std::string expected = R"(module {
  func.func @main(%arg0: tensor<2xi64>, %arg1: tensor<2xi64>) -> tensor<2xi64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %0 = stablehlo.negate %c : tensor<i64>
    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<i64>) -> tensor<2xi64>
    %2 = stablehlo.multiply %arg0, %1 : tensor<2xi64>
    %3 = stablehlo.add %2, %arg1 : tensor<2xi64>
    return %3 : tensor<2xi64>
  }
  func.func @return_const(%arg0: tensor<2xi64>) -> tensor<2xi64> {
    %0 = stablehlo.abs %arg0 : tensor<2xi64>
    return %0 : tensor<2xi64>
  }
})";

  StablehloModuleBuilder mb;
  auto type2xi64 = makeTensorType(mb->getContext(), {2}, ElementType::I64);
  {
    func::FunctionBuilder fb(mb.get(), "main");
    const func::FunctionBuilder& constFb = fb;
    static_cast<void>(constFb.getContext());
    static_cast<void>(constFb.getLoc());

    const MlirOp arg0 = func::Argument(fb, type2xi64);
    const MlirOp arg1 = func::Argument(fb, type2xi64);
    static_cast<void>(arg0.getBuilder());
    static_cast<void>(arg0.getContext());

    const MlirOp swapped = swap(fb, arg0);
    const MlirOp broadcast = stablehlo::BroadcastInDim(
        type2xi64, stablehlo::Neg(stablehlo::Constant(fb, 1)), {});
    func::Return(fb, stablehlo::Add(stablehlo::Mul(swapped, broadcast), arg1));
  }
  {
    func::FunctionBuilder fb(mb.get(), "return_const");
    const MlirOp arg0 = func::Argument(fb, type2xi64);
    const MlirOp abs = stablehlo::Abs(arg0);
    func::Return(fb, abs);
  }

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ScopedRegionOuterCaptureAndNesting) {
  std::string expected = R"(module {
  func.func @main(%arg0: tensor<i64>) -> tensor<i64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %0 = stablehlo.while(%iterArg = %arg0) : tensor<i64>
    cond {
      %2 = stablehlo.compare LT, %c, %iterArg : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
    } do {
      %2 = stablehlo.compare EQ, %c, %iterArg : (tensor<i64>, tensor<i64>) -> tensor<i1>
      %3 = "stablehlo.if"(%2) ({
        %5 = stablehlo.add %c, %iterArg : tensor<i64>
        stablehlo.return %5 : tensor<i64>
      }, {
        %5 = stablehlo.subtract %iterArg, %c : tensor<i64>
        stablehlo.return %5 : tensor<i64>
      }) : (tensor<i1>) -> tensor<i64>
      %4 = stablehlo.add %3, %c : tensor<i64>
      stablehlo.return %4 : tensor<i64>
    }
    %1 = stablehlo.add %0, %c : tensor<i64>
    return %1 : tensor<i64>
  }
})";

  StablehloModuleBuilder mb;
  func::FunctionBuilder fb(mb.get(), "main");
  auto arg0Type = makeTensorType(fb.getContext(), {}, ElementType::I64);
  MlirOp arg0 = func::Argument(fb, arg0Type);
  MlirOp cst = stablehlo::Constant(fb, 1);

  auto whileOp = fb.createUnwrapped<stablehlo::WhileOp>(
      TypeRange{arg0Type}, ValueRange{unwrap(arg0)});
  {
    ScopedRegion cond(fb, whileOp.getCond());
    MlirOp iterArg = cond.addArgument(arg0Type);
    MlirOp cmp =
        stablehlo::Compare(cst, iterArg, stablehlo::ComparisonDirection::LT);
    fb.create0<stablehlo::ReturnOp>(unwrap(cmp));
  }
  {
    ScopedRegion body(fb, whileOp.getBody());
    MlirOp iterArg = body.addArgument(arg0Type);
    MlirOp eq =
        stablehlo::Compare(cst, iterArg, stablehlo::ComparisonDirection::EQ);
    auto ifOp =
        fb.createUnwrapped<stablehlo::IfOp>(TypeRange{arg0Type}, unwrap(eq));
    {
      ScopedRegion trueRegion(fb, ifOp.getTrueBranch());
      MlirOp add = stablehlo::Add(cst, iterArg);
      fb.create0<stablehlo::ReturnOp>(unwrap(add));
    }
    {
      ScopedRegion falseRegion(fb, ifOp.getFalseBranch());
      MlirOp sub = stablehlo::Subtract(iterArg, cst);
      fb.create0<stablehlo::ReturnOp>(unwrap(sub));
    }
    MlirOp res = stablehlo::Add(MlirOp(fb, ifOp.getResult(0)), cst);
    fb.create0<stablehlo::ReturnOp>(unwrap(res));
  }

  MlirOp finalVal = stablehlo::Add(MlirOp(fb, whileOp.getResult(0)), cst);
  func::Return(fb, finalVal);

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ScopedRegionExistingBlockAndArguments) {
  std::string expected = R"(module {
  func.func @main(%arg0: tensor<i64>) -> tensor<i64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %0 = stablehlo.while(%iterArg = %arg0) : tensor<i64>
    cond {
      %1 = stablehlo.negate %iterArg : tensor<i64>
      %2 = stablehlo.compare LT, %1, %c : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
    } do {
      %1 = stablehlo.add %iterArg, %c : tensor<i64>
      stablehlo.return %1 : tensor<i64>
    }
    return %0 : tensor<i64>
  }
})";

  StablehloModuleBuilder mb;
  func::FunctionBuilder fb(mb.get(), "main");
  auto arg0Type = makeTensorType(fb.getContext(), {}, ElementType::I64);
  MlirOp arg0 = func::Argument(fb, arg0Type);
  MlirOp cst = stablehlo::Constant(fb, 1);

  auto whileOp = fb.createUnwrapped<stablehlo::WhileOp>(
      TypeRange{arg0Type}, ValueRange{unwrap(arg0)});
  MlirOp negIterArg;
  {
    ScopedRegion cond(fb, whileOp.getCond());
    SmallVector<MlirOp> args = cond.addArguments({arg0Type});
    EXPECT_EQ(args.size(), 1u);
    negIterArg = stablehlo::Neg(args[0]);
  }
  {
    ScopedRegion cond(fb, whileOp.getCond());
    const ScopedRegion& constCond = cond;
    EXPECT_EQ(constCond.getRegion().getBlocks().size(), 1u);
    EXPECT_EQ(constCond.getArguments().size(), 1u);
    EXPECT_EQ(constCond.getOp<stablehlo::WhileOp>(), whileOp);
    MlirOp cmp =
        stablehlo::Compare(negIterArg, cst, stablehlo::ComparisonDirection::LT);
    fb.create0<stablehlo::ReturnOp>(unwrap(cmp));
  }
  {
    Block& bodyBlock = whileOp.getBody().emplaceBlock();
    ScopedRegion body(fb, bodyBlock);
    const ScopedRegion& constBody = body;
    EXPECT_EQ(&constBody.getBlock(), &bodyBlock);
    EXPECT_EQ(&constBody.getRegion(), &whileOp.getBody());
    EXPECT_EQ(&constBody.getBuilder(), &fb);
    MlirOp iterArg = mlir::Argument(body, arg0Type);
    MlirOp next = stablehlo::Add(iterArg, cst);
    fb.create0<stablehlo::ReturnOp>(unwrap(next));
  }

  func::Return(fb, MlirOp(fb, whileOp.getResult(0)));

  OwningOpRef<ModuleOp> module = mb->build();
  EXPECT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ(expected, debugString(*module));
}

TEST(MlirBuilderTest, ScopedRegionBlockAndInsertionRestorationEdgeCases) {
  StablehloModuleBuilder mb;
  MLIRContext& ctx = mb->getContext();

  // Detached region: getOp<OpTy>() returns null rather than asserting.
  Region detachedRegion;
  {
    MlirBuilder bareBuilder(ctx, UnknownLoc::get(&ctx));
    EXPECT_EQ(bareBuilder.getOpBuilder().getInsertionBlock(), nullptr);
    {
      ScopedRegion sr(bareBuilder, detachedRegion);
      EXPECT_FALSE(sr.getOp<func::FuncOp>());
      EXPECT_TRUE(sr.addArguments({}).empty());
    }
    // Unset insertion point is restored on scope exit.
    EXPECT_EQ(bareBuilder.getOpBuilder().getInsertionBlock(), nullptr);
  }

  // Non-entry block, populated block re-entry, addArguments/getArguments,
  // ancestor vs missing getOp<OpTy>(), and mid-block restoration.
  func::FunctionBuilder fb(mb.get(), "main");
  Operation* expectedFuncOp =
      fb.getOpBuilder().getInsertionBlock()->getParentOp();
  Type i64Type = makeTensorType(ctx, {}, ElementType::I64);
  Type i1Type = makeTensorType(ctx, {}, ElementType::PRED);
  MlirOp arg0 = func::Argument(fb, i64Type);
  MlirOp cst1 = stablehlo::Constant(fb, 1);
  MlirOp sumAtEnd = stablehlo::Add(arg0, cst1);

  auto whileOp = fb.createUnwrapped<stablehlo::WhileOp>(
      TypeRange{i64Type}, ValueRange{unwrap(arg0)});
  // Pre-populate an entry block and target a distinct second block.
  whileOp.getBody().emplaceBlock();
  Block& targetBlock = whileOp.getBody().emplaceBlock();
  {
    ScopedRegion body(fb, targetBlock);
    SmallVector<MlirOp> firstArgs = body.addArguments({i64Type});
    EXPECT_EQ(firstArgs.size(), 1u);
    EXPECT_EQ(firstArgs[0].getType(), i64Type);
    EXPECT_EQ(&firstArgs[0].getBuilder(), &fb);

    SmallVector<MlirOp> appendedArgs = body.addArguments({i64Type, i1Type});
    EXPECT_EQ(appendedArgs.size(), 2u);
    EXPECT_EQ(appendedArgs[0].getType(), i64Type);
    EXPECT_EQ(appendedArgs[1].getType(), i1Type);

    SmallVector<MlirOp> allArgs = body.getArguments();
    ASSERT_EQ(allArgs.size(), 3u);
    EXPECT_EQ(unwrap(allArgs[0]), unwrap(firstArgs[0]));
    EXPECT_EQ(unwrap(allArgs[1]), unwrap(appendedArgs[0]));
    EXPECT_EQ(unwrap(allArgs[2]), unwrap(appendedArgs[1]));
    for (const MlirOp& arg : allArgs) {
      EXPECT_EQ(&arg.getBuilder(), &fb);
    }

    EXPECT_EQ(body.getOp<func::FuncOp>().getOperation(), expectedFuncOp);
    EXPECT_FALSE(body.getOp<stablehlo::IfOp>());

    (void)stablehlo::Add(allArgs[0], cst1);
  }
  // Re-enter populated non-entry block and confirm append ordering.
  {
    ScopedRegion body(fb, targetBlock);
    MlirOp prod = stablehlo::Mul(body.getArguments()[1], cst1);
    fb.create0<stablehlo::ReturnOp>(unwrap(prod));
    EXPECT_EQ(targetBlock.getOperations().size(), 3u);
  }

  // Restore mid-block insertion point placed before `sumAtEnd`.
  Operation* sumOp = unwrap(sumAtEnd).getDefiningOp();
  fb.getOpBuilder().setInsertionPoint(sumOp);
  {
    ScopedRegion cond(fb, whileOp.getCond());
    MlirOp iterArg = cond.addArgument(i64Type);
    MlirOp cmp =
        stablehlo::Compare(iterArg, cst1, stablehlo::ComparisonDirection::LT);
    fb.create0<stablehlo::ReturnOp>(unwrap(cmp));
  }
  EXPECT_EQ(&*fb.getOpBuilder().getInsertionPoint(), sumOp);
}

TEST(MlirBuilderTest, ScopedRegionDetachedBlockDies) {
  StablehloModuleBuilder mb;
  func::FunctionBuilder fb(mb.get(), "main");
  Block detachedBlock;
  EXPECT_DEATH_IF_SUPPORTED((void)ScopedRegion(fb, detachedBlock),
                            "ScopedRegion requires block to be attached");
}

}  // namespace stablehlo
}  // namespace mlir
