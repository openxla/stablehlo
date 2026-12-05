/* Copyright 2023 The IREE Authors
   Copyright 2023 OpenXLA Authors. All Rights Reserved.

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

// Implements logic for lowering StableHLO random number generation to Linalg
// dialect.

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <utility>

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/conversions/linalg/transforms/LegalizeToLinalgUtils.h"
#include "stablehlo/conversions/linalg/transforms/Rewriters.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::stablehlo {
namespace {
class ArithOpBuilder {
 public:
  ArithOpBuilder(OpBuilder b, Location l, Value v)
      : builder(b), loc(l), value(v) {}

  explicit operator Value() { return value; }
  Value val() { return value; }

  ArithOpBuilder constantI(int64_t value, int64_t bits) {
    Value val = arith::ConstantOp::create(
        builder, loc,
        builder.getIntegerAttr(builder.getIntegerType(bits), value));
    return ArithOpBuilder(builder, loc, val);
  }

  ArithOpBuilder extendUI(int32_t bits) {
    Value ext = arith::ExtUIOp::create(builder, loc,
                                       builder.getIntegerType(bits), value);
    return ArithOpBuilder(builder, loc, ext);
  }

  ArithOpBuilder truncI(int64_t bits) {
    if (value.getType().getIntOrFloatBitWidth() == bits) return *this;
    Value trunc = arith::TruncIOp::create(builder, loc,
                                          builder.getIntegerType(bits), value);
    return ArithOpBuilder(builder, loc, trunc);
  }

  ArithOpBuilder linalgIndex(int32_t index) {
    Value val = linalg::IndexOp::create(builder, loc, index);
    return ArithOpBuilder(builder, loc, val);
  }

  ArithOpBuilder indexCast(int32_t bitwidth) {
    if (isa<IntegerType>(value.getType())) {
      Value cast = arith::IndexCastOp::create(builder, loc,
                                              builder.getIndexType(), value);
      return ArithOpBuilder(builder, loc, cast);
    }

    Value cast = arith::IndexCastOp::create(
        builder, loc, builder.getIntegerType(bitwidth), value);
    return ArithOpBuilder(builder, loc, cast);
  }

  ArithOpBuilder rotateLeft(int32_t rotation) {
    int32_t bits = value.getType().getIntOrFloatBitWidth();
    ArithOpBuilder cLeft = constantI(rotation, bits);
    ArithOpBuilder cRight = constantI(bits - rotation, bits);
    ArithOpBuilder rLeft = (*this << cLeft);
    ArithOpBuilder rRight = (*this >> cRight);
    return rLeft | rRight;
  }

  ArithOpBuilder operator+(ArithOpBuilder& rhs) {
    Value res = arith::AddIOp::create(builder, loc, value, rhs.value);
    return ArithOpBuilder(builder, loc, res);
  }

  ArithOpBuilder operator*(ArithOpBuilder& rhs) {
    Value res = arith::MulIOp::create(builder, loc, value, rhs.value);
    return ArithOpBuilder(builder, loc, res);
  }

  ArithOpBuilder operator|(ArithOpBuilder& rhs) {
    Value res = arith::OrIOp::create(builder, loc, value, rhs.value);
    return ArithOpBuilder(builder, loc, res);
  }

  ArithOpBuilder operator^(ArithOpBuilder& rhs) {
    Value res = arith::XOrIOp::create(builder, loc, value, rhs.value);
    return ArithOpBuilder(builder, loc, res);
  }

  ArithOpBuilder operator<<(ArithOpBuilder& rhs) {
    Value shl = arith::ShLIOp::create(builder, loc, value, rhs.value);
    return ArithOpBuilder(builder, loc, shl);
  }

  ArithOpBuilder operator>>(ArithOpBuilder& rhs) {
    Value shr = arith::ShRUIOp::create(builder, loc, value, rhs.value);
    return ArithOpBuilder(builder, loc, shr);
  }

 private:
  OpBuilder builder;
  Location loc;
  Value value;
};

std::pair<ArithOpBuilder, ArithOpBuilder> splitI64(ArithOpBuilder i64) {
  auto low = i64.truncI(32);
  auto c32 = i64.constantI(/*value=*/32, /*bits=*/64);
  auto high = (i64 >> c32).truncI(32);
  return {low, high};
}

ArithOpBuilder fuseI32s(ArithOpBuilder low, ArithOpBuilder high) {
  auto c32 = high.constantI(/*value=*/32, /*bits=*/64);
  high = high.extendUI(64) << c32;
  low = low.extendUI(64);
  return low | high;
}

// Implements the ThreeFry counter-based PRNG algorithm.
// Salmon et al. SC 2011. Parallel random numbers: as easy as 1, 2, 3.
// http://www.thesalmons.org/john/random123/papers/random123sc11.pdf
std::pair<ArithOpBuilder, ArithOpBuilder> runThreeFry2xi32(
    ArithOpBuilder key0, ArithOpBuilder key1, ArithOpBuilder initialState) {
  ArithOpBuilder index = initialState.linalgIndex(0);
  index = index.indexCast(64);
  index = index + initialState;

  // Split into the 2xi32 used for threefry.
  std::pair<ArithOpBuilder, ArithOpBuilder> input = splitI64(index);
  ArithOpBuilder input0 = input.first;
  ArithOpBuilder input1 = input.second;

  // Magic number and rotation distances specified by the Threefry2x32
  // algorithm.
  llvm::SmallVector<int32_t, 8> rotations = {13, 15, 26, 6, 17, 29, 16, 24};
  ArithOpBuilder magic = key0.constantI(/*value=*/0x1bd11bda, /*bits=*/32);

  ArithOpBuilder key2 = magic ^ key0 ^ key1;
  std::array<ArithOpBuilder, 3> ks{key0, key1, key2};
  std::array<ArithOpBuilder, 2> x{input0 + key0, input1 + key1};

  // Performs a single round of the Threefry2x32 algorithm, with a rotation
  // amount 'rotation'.
  for (int i = 0; i < 5; ++i) {
    int32_t rot = (4 * i) % rotations.size();
    int32_t k1 = (i + 1) % ks.size();
    int32_t k2 = (i + 2) % ks.size();

    for (int j = 0; j < 4; ++j) {
      x[0] = x[0] + x[1];
      x[1] = x[1].rotateLeft(rotations[rot + j]);
      x[1] = x[0] ^ x[1];
    }

    ArithOpBuilder c = x[0].constantI(/*value=*/i + 1, /*bits=*/32);
    x[0] = x[0] + ks[k1];
    x[1] = x[1] + ks[k2];
    x[1] = x[1] + c;
  }

  return std::pair<ArithOpBuilder, ArithOpBuilder>(x[0], x[1]);
}

std::optional<int64_t> checkedNumElements(ShapedType ty) {
  auto rTy = dyn_cast_or_null<RankedTensorType>(ty);
  if (!rTy || !rTy.hasStaticShape()) return std::nullopt;
  int64_t p = 1;
  for (int64_t d : rTy.getShape())
    if (d < 0 || llvm::MulOverflow(p, d, p)) return std::nullopt;
  return p;
}
int64_t validStateLen(Type ty, bool isPhilox) {
  auto st = dyn_cast<RankedTensorType>(ty);
  if (!st || !st.hasStaticShape() || st.getRank() != 1) return 0;
  int64_t n = st.getDimSize(0), m = isPhilox ? 3 : 2;
  Type e = st.getElementType();
  return (e.isSignlessInteger(64) && (n == 2 || n == m)) ||
                 (e.isSignlessInteger(32) && (n == 4 || n == 2 * m))
             ? n
             : 0;
}
Value getW(OpBuilder& b, Location l, Value s, int64_t i) {
  return tensor::ExtractOp::create(
      b, l, s, ValueRange{arith::ConstantIndexOp::create(b, l, i)});
}
Value setW(OpBuilder& b, Location l, Value s, int64_t i, Value v) {
  return tensor::InsertOp::create(
      b, l, v, s, ValueRange{arith::ConstantIndexOp::create(b, l, i)});
}
Value setW2(OpBuilder& b, Location l, Value s, int64_t i, Value v64) {
  auto [lo, hi] = splitI64({b, l, v64});
  return setW(b, l, setW(b, l, s, i, lo.val()), i + 1, hi.val());
}
Value getW2(OpBuilder& b, Location l, Value s, int64_t i) {  // low, then high
  return fuseI32s({b, l, getW(b, l, s, i)}, {b, l, getW(b, l, s, i + 1)}).val();
}
Value addCarry(OpBuilder& b, Location l, Value hi, Value newLo, Value lo) {
  Value c = arith::CmpIOp::create(b, l, arith::CmpIPredicate::ult, newLo, lo);
  return arith::AddIOp::create(b, l, hi,
                               arith::ExtUIOp::create(b, l, b.getI64Type(), c));
}
Value castOut(OpBuilder& b, Location l, Value v, Type eTy) {
  return isa<FloatType>(eTy) ? Value(arith::BitcastOp::create(b, l, eTy, v))
                             : v;
}
std::pair<Value, Value> extractKey32(OpBuilder& b, Location l, Value s) {
  int64_t n = validStateLen(s.getType(), false);
  if (n == 4) return {getW(b, l, s, 0), getW(b, l, s, 1)};
  if (n != 2) return {nullptr, nullptr};
  auto [k0, k1] = splitI64(ArithOpBuilder(b, l, getW(b, l, s, 0)));
  return {k0.val(), k1.val()};
}
Value extractState64(OpBuilder& b, Location l, Value s) {
  int64_t n = validStateLen(s.getType(), false);
  return n == 2 ? getW(b, l, s, 1) : (n == 4 ? getW2(b, l, s, 2) : Value());
}
Value setState64(OpBuilder& b, Location l, Value s, Value v) {
  int64_t n = validStateLen(s.getType(), false);
  return n == 2 ? setW(b, l, s, 1, v)
                : (n == 4 ? setW2(b, l, s, 2, v) : Value());
}

Value reshapeToTarget(OpBuilder& builder, Location loc, ShapedType destTy,
                      Value src) {
  auto srcTy = cast<ShapedType>(src.getType());
  // Expand out to the target shape.

  auto reassociationIndices =
      getReassociationIndicesForCollapse(destTy.getShape(), srcTy.getShape());
  if (reassociationIndices.has_value()) {
    if (srcTy.getRank() == 0) reassociationIndices->clear();
    src = tensor::ExpandShapeOp::create(builder, loc, destTy, src,
                                        reassociationIndices.value());
  }

  // It is also possible our target is Rank-0, then we would
  // need to collapse.
  reassociationIndices =
      getReassociationIndicesForCollapse(srcTy.getShape(), destTy.getShape());
  if (reassociationIndices.has_value()) {
    if (destTy.getRank() == 0) reassociationIndices->clear();
    src = tensor::CollapseShapeOp::create(builder, loc, destTy, src,
                                          reassociationIndices.value());
  }

  return src;
}

// Compute the shape for computing three fry.
std::pair<ShapedType, int64_t> threeFry32Shape(ShapedType resultTy) {
  if (resultTy.getRank() == 0) {
    return {resultTy, 0};
  }

  ArrayRef<int64_t> shape = resultTy.getShape();
  uint64_t halfDim =
      std::max_element(shape.begin(), shape.end()) - shape.begin();

  for (int i = 0, s = shape.size(); i < s; i++) {
    if (shape[i] & 0x1) continue;
    halfDim = i;
    break;
  }

  llvm::SmallVector<int64_t> newShape(shape);
  newShape[halfDim] = (newShape[halfDim] - 1) / 2 + 1;
  if (halfDim == (newShape.size() - 1)) {
    newShape.push_back(1);
  }

  return {RankedTensorType::get(newShape, resultTy.getElementType()), halfDim};
}

/// This implementation generates a 32-bit tensor of ThreeFry random numbers.
/// It matches the XLA implementation bit-exact and includes an inefficient
/// method of concatenating / slicing the pairs of generated numbers.
///
/// We should consider dropping the complex slicing and simply generating
/// 2x the values, then downcast to a 32-bit. It substantially simplifies
/// the computation and avoids the concat / slice behavior.
LogicalResult generateLinalgThreeFry32(OpBuilder& builder, Location loc,
                                       ShapedType resultTy, Value& store,
                                       Value& result) {
  Type resultETy = resultTy.getElementType();
  auto [intermediateType, halfDim] = threeFry32Shape(resultTy);
  auto countOpt = checkedNumElements(intermediateType);
  int64_t numElements = resultTy.getNumElements(), total = 0, padded = 0;
  if (!countOpt ||
      (numElements > 1 &&
       (llvm::AddOverflow(resultTy.getDimSize(halfDim),
                          resultTy.getDimSize(halfDim) & 1, padded) ||
        llvm::MulOverflow(*countOpt, int64_t{2}, total))))
    return failure();
  int64_t count = *countOpt;

  // Extract the stateful values as an i64 and increment the state ahead.
  Value initialState = extractState64(builder, loc, store);
  if (!initialState) return failure();

  std::pair<Value, Value> keys = extractKey32(builder, loc, store);
  if (!keys.first || !keys.second) return failure();

  ArithOpBuilder key0(builder, loc, keys.first);
  ArithOpBuilder key1(builder, loc, keys.second);

  // Compute the number of random i64s generated and increment state.
  Value countVal =
      arith::ConstantOp::create(builder, loc, builder.getI64IntegerAttr(count));
  Value newState = arith::AddIOp::create(builder, loc, initialState, countVal);

  // Generate a 1D tensor with for the random values.
  Value destLeft = tensor::EmptyOp::create(
      builder, loc, ArrayRef<int64_t>({count}), resultETy);
  Value destRight = tensor::EmptyOp::create(
      builder, loc, ArrayRef<int64_t>({count}), resultETy);

  ShapedType destTy = llvm::cast<ShapedType>(destLeft.getType());

  SmallVector<AffineMap> indexingMaps(2, builder.getMultiDimIdentityMap(1));
  SmallVector<utils::IteratorType> iterators(1, utils::IteratorType::parallel);

  linalg::GenericOp generic = linalg::GenericOp::create(
      builder, loc, TypeRange{destTy, destTy},
      /*inputs=*/ValueRange(),
      /*outputs=*/ValueRange{destLeft, destRight},
      /*indexingMaps=*/indexingMaps, iterators,
      [&](OpBuilder& b, Location nestedLoc, ValueRange) {
        // Grab three fry results and write to each array.
        auto split = runThreeFry2xi32(
            key0, key1, ArithOpBuilder(b, nestedLoc, initialState));
        unsigned bw = resultETy.getIntOrFloatBitWidth();
        Value r0 =
            castOut(b, nestedLoc, split.first.truncI(bw).val(), resultETy);
        Value r1 =
            castOut(b, nestedLoc, split.second.truncI(bw).val(), resultETy);
        linalg::YieldOp::create(b, nestedLoc, ValueRange{r0, r1});
      });

  if (numElements == 1) {
    result = reshapeToTarget(builder, loc, resultTy, generic.getResult(0));
    store = setState64(builder, loc, store, newState);
    return success();
  }

  // Reshape to the target size and concatenate on the dimension following the
  // half dimension.
  Value random0 =
      reshapeToTarget(builder, loc, intermediateType, generic.getResult(0));
  Value random1 =
      reshapeToTarget(builder, loc, intermediateType, generic.getResult(1));
  Value concatenate = mlir::stablehlo::ConcatenateOp::create(
      builder, loc, ValueRange{random0, random1},
      builder.getI64IntegerAttr(halfDim + 1));

  // Collapse the concat dimension back into the parent.
  llvm::SmallVector<int64_t> collapseShape(resultTy.getShape());
  collapseShape[halfDim] = padded;
  Value reshape = mlir::stablehlo::ReshapeOp::create(
      builder, loc, resultTy.clone(collapseShape), concatenate);

  // Slice to only the required results.
  llvm::SmallVector<int64_t> offset(resultTy.getRank(), 0);
  llvm::SmallVector<int64_t> stride(resultTy.getRank(), 1);
  Value slice = mlir::stablehlo::SliceOp::create(
      builder, loc, resultTy, reshape, offset, resultTy.getShape(), stride);

  // Set the new tensor values.
  store = setState64(builder, loc, store, newState);
  result = slice;

  return success();
}

LogicalResult generateLinalgThreeFry64(OpBuilder& builder, Location loc,
                                       ShapedType resultTy, Value& store,
                                       Value& result) {
  Type resultETy = resultTy.getElementType();
  int64_t count = resultTy.getNumElements();

  // Extract the stateful values as an i64 and increment the state ahead.
  Value initialState = extractState64(builder, loc, store);
  if (!initialState) return failure();

  std::pair<Value, Value> keys = extractKey32(builder, loc, store);
  if (!keys.first || !keys.second) return failure();

  ArithOpBuilder key0(builder, loc, keys.first);
  ArithOpBuilder key1(builder, loc, keys.second);

  // Compute the number of random i64s generated and increment state.
  Value countVal =
      arith::ConstantOp::create(builder, loc, builder.getI64IntegerAttr(count));
  Value newState = arith::AddIOp::create(builder, loc, initialState, countVal);

  // Generate a 1D tensor with for the random values.
  Value dest = tensor::EmptyOp::create(builder, loc, ArrayRef<int64_t>({count}),
                                       resultETy);
  ShapedType destTy = llvm::cast<ShapedType>(dest.getType());

  SmallVector<AffineMap> indexingMaps(1, builder.getMultiDimIdentityMap(1));
  SmallVector<utils::IteratorType> iterators(1, utils::IteratorType::parallel);

  auto random = linalg::GenericOp::create(
      builder, loc, destTy, /*inputs=*/ValueRange(),
      /*outputs=*/ValueRange{dest},
      /*indexingMaps=*/indexingMaps, iterators,
      [&](OpBuilder& b, Location nestedLoc, ValueRange) {
        // Generate three fry results, fuse, and return an
        // i64.
        auto split = runThreeFry2xi32(
            key0, key1, ArithOpBuilder(b, nestedLoc, initialState));
        Value res = castOut(
            b, nestedLoc, fuseI32s(split.first, split.second).val(), resultETy);
        linalg::YieldOp::create(b, nestedLoc, ValueRange{res});
      });

  store = setState64(builder, loc, store, newState);
  result = reshapeToTarget(builder, loc, resultTy, random.getResult(0));
  return success();
}

using PhiloxKey = std::pair<ArithOpBuilder, ArithOpBuilder>;
using PhiloxState = std::array<ArithOpBuilder, 4>;

// Computes high and low words from multiplying 32 bit integers.
// Per the paper, mulhi and mullo of the same arguments can be computed
// Simultaneously in a single instruction on x86 architectures.
std::pair<ArithOpBuilder, ArithOpBuilder> multiplyHilo(ArithOpBuilder counter,
                                                       ArithOpBuilder key) {
  counter = counter.extendUI(64);
  key = key.extendUI(64);
  ArithOpBuilder product = counter * key;
  ArithOpBuilder ci64 = counter.constantI(/*value=*/32, /*bits=*/64);
  ArithOpBuilder hi = product >> ci64;
  hi = hi.truncI(32);
  product = product.truncI(32);
  return std::pair<ArithOpBuilder, ArithOpBuilder>{hi, product};
}

PhiloxState philoxRound(PhiloxState x, PhiloxKey key) {
  // These are philox specific constants.
  ArithOpBuilder m0 = x[0].constantI(0xD2511F53, 32);
  ArithOpBuilder m1 = x[2].constantI(0xCD9E8D57, 32);
  std::pair<ArithOpBuilder, ArithOpBuilder> p0 = multiplyHilo(x[0], m0);
  std::pair<ArithOpBuilder, ArithOpBuilder> p1 = multiplyHilo(x[2], m1);

  PhiloxState state = {p1.first ^ x[1] ^ key.first, p1.second,
                       p0.first ^ x[3] ^ key.second, p0.second};
  return state;
}

PhiloxKey raiseKey(PhiloxKey key) {
  // These are philox specific constants.
  ArithOpBuilder w0 = key.first.constantI(0x9E3779B9, 32);
  ArithOpBuilder w1 = key.first.constantI(0xBB67AE85, 32);
  return PhiloxKey{key.first + w0, key.second + w1};
}

// Implements the Philox 4x32 counter-based PRNG algorithm.
// The Philox PRNG has been proposed in:
// Salmon et al. SC 2011. Parallel random numbers: as easy as 1, 2, 3.
// http://www.thesalmons.org/john/random123/papers/random123sc11.pdf
PhiloxState runPhilox4x32(OpBuilder& b, Location l, PhiloxKey key, Value sLo,
                          Value sHi) {
  Value idx = arith::IndexCastOp::create(b, l, b.getI64Type(),
                                         linalg::IndexOp::create(b, l, 0));
  Value cLo = arith::AddIOp::create(b, l, sLo, idx);
  auto [i0, i1] = splitI64({b, l, cLo});
  auto [i2, i3] = splitI64({b, l, addCarry(b, l, sHi, cLo, sLo)});
  PhiloxState state4 = {i0, i1, i2, i3};

  // We perform 10 rounds to match the XLA implementation.
  constexpr int kNumRounds = 10;
  for (int round = 0; round < kNumRounds; ++round, key = raiseKey(key)) {
    state4 = philoxRound(state4, key);
  }
  return state4;
}

LogicalResult generateLinalgPhilox(OpBuilder& b, Location loc, ShapedType resTy,
                                   Value& store, Value& result) {
  int64_t n = validStateLen(store.getType(), true),
          numElems = resTy.getNumElements();
  Type eTy = resTy.getElementType();
  unsigned bw = eTy.getIntOrFloatBitWidth();
  int64_t lanes = bw == 64 ? 2 : 4, count = (numElems - 1) / lanes + 1, tot = 0;
  if (!n || (numElems > 1 && llvm::MulOverflow(count, lanes, tot)))
    return failure();
  // Match XLA RngBitGeneratorExpander: 2x64/4x32 set stateHi to key word.
  Value sLo = n <= 3 ? getW(b, loc, store, 1) : getW2(b, loc, store, 2);
  Value w0 = n <= 3 ? getW(b, loc, store, 0) : getW2(b, loc, store, 0);
  auto kp = splitI64({b, loc, w0});
  Value sHi =
      n == 3 ? getW(b, loc, store, 2) : (n == 6 ? getW2(b, loc, store, 4) : w0);
  Value newLo = arith::AddIOp::create(
      b, loc, sLo,
      arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(count)));
  SmallVector<Value, 4> outs;
  for (int64_t i = 0; i < lanes; ++i)
    outs.push_back(tensor::EmptyOp::create(b, loc, ArrayRef{count}, eTy));
  auto gen = linalg::GenericOp::create(
      b, loc, SmallVector<Type, 4>(lanes, outs[0].getType()), ValueRange(),
      outs, SmallVector<AffineMap, 4>(lanes, b.getMultiDimIdentityMap(1)),
      ArrayRef{utils::IteratorType::parallel},
      [&](OpBuilder& nb, Location nl, ValueRange) {
        auto o = runPhilox4x32(
            nb, nl, {{nb, nl, kp.first.val()}, {nb, nl, kp.second.val()}}, sLo,
            sHi);
        SmallVector<Value, 4> y;
        for (int64_t i = 0; i < lanes; ++i)
          y.push_back(castOut(nb, nl,
                              bw == 64 ? fuseI32s(o[2 * i], o[2 * i + 1]).val()
                                       : o[i].truncI(bw).val(),
                              eTy));
        linalg::YieldOp::create(nb, nl, ValueRange(y));
      });
  if (numElems == 1) {
    result = reshapeToTarget(b, loc, resTy, gen.getResult(0));
  } else {
    auto midTy = RankedTensorType::get({count, 1}, eTy);
    SmallVector<Value, 4> rs;
    for (int64_t i = 0; i < lanes; ++i)
      rs.push_back(reshapeToTarget(b, loc, midTy, gen.getResult(i)));
    int64_t f[2] = {tot, 1}, lim[2] = {numElems, 1}, z[2] = {0, 0},
            u[2] = {1, 1};
    Value cat = stablehlo::ConcatenateOp::create(b, loc, rs, 1);
    Value flat = stablehlo::ReshapeOp::create(b, loc, resTy.clone(f), cat);
    Value sl =
        stablehlo::SliceOp::create(b, loc, midTy.clone(lim), flat, z, lim, u);
    result = stablehlo::ReshapeOp::create(b, loc, resTy, sl);
  }
  auto put = [&](int64_t i, Value v) {
    return n <= 3 ? setW(b, loc, store, i, v) : setW2(b, loc, store, 2 * i, v);
  };
  store = put(1, newLo);
  if (n % 3 == 0) store = put(2, addCarry(b, loc, sHi, newLo, sLo));
  return success();
}

struct RngBitGeneratorConverter final
    : OpConversionPattern<mlir::stablehlo::RngBitGeneratorOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      mlir::stablehlo::RngBitGeneratorOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Location loc = op.getLoc();
    Value state = adaptor.getInitialState(), random;
    RngAlgorithm alg = op.getRngAlgorithm();
    bool isPhilox = alg == RngAlgorithm::PHILOX || alg == RngAlgorithm::DEFAULT;
    auto* tc = getTypeConverter();
    auto outStTy =
        dyn_cast_or_null<RankedTensorType>(tc->convertType(op.getType(0)));
    auto resTy =
        dyn_cast_or_null<RankedTensorType>(tc->convertType(op.getType(1)));
    auto n = checkedNumElements(resTy);
    Type eTy = n ? resTy.getElementType() : Type();
    unsigned bw =
        eTy && eTy.isSignlessIntOrFloat() ? eTy.getIntOrFloatBitWidth() : 0;
    if ((!isPhilox && alg != RngAlgorithm::THREE_FRY) ||
        !validStateLen(state.getType(), isPhilox) || !outStTy ||
        (bw != 8 && bw != 16 && bw != 32 && bw != 64) ||
        (state.getType() != outStTy &&
         !tensor::CastOp::areCastCompatible(state.getType(), outStTy)) ||
        (*n && failed((isPhilox ? generateLinalgPhilox
                                : (bw == 64 ? generateLinalgThreeFry64
                                            : generateLinalgThreeFry32))(
                   rewriter, loc, resTy, state, random))))
      return failure();
    if (!*n) random = getEmptyTensor(rewriter, loc, resTy, {});
    if (state.getType() != outStTy)
      state = tensor::CastOp::create(rewriter, loc, outStTy, state);
    rewriter.replaceOp(op, {state, random});
    return success();
  }
};

struct RngUniformConversion final
    : OpConversionPattern<mlir::stablehlo::RngOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      mlir::stablehlo::RngOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    // We only handle uniform distributions.
    if (op.getRngDistribution() != mlir::stablehlo::RngDistribution::UNIFORM) {
      return failure();
    }
    // TODO(raikonenfnu): Handle other element types as well.
    auto minTy = dyn_cast<RankedTensorType>(adaptor.getA().getType());
    auto maxTy = dyn_cast<RankedTensorType>(adaptor.getB().getType());
    auto shapeTy = dyn_cast<RankedTensorType>(adaptor.getShape().getType());
    auto targetTy = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getType()));
    auto targetETy =
        targetTy ? dyn_cast<FloatType>(targetTy.getElementType()) : FloatType();
    if (!minTy || !maxTy || !shapeTy || !targetETy || minTy.getRank() != 0 ||
        maxTy.getRank() != 0 || shapeTy.getRank() != 1 ||
        (!shapeTy.isDynamicDim(0) &&
         shapeTy.getDimSize(0) != targetTy.getRank()) ||
        minTy.getElementType() != targetETy ||
        maxTy.getElementType() != targetETy ||
        isa<Float8E8M0FNUType, FloatTF32Type>(targetETy))
      return failure();
    auto loc = op.getLoc();
    Value emptyTensor =
        getEmptyTensorFor(rewriter, loc, targetTy, op, adaptor.getOperands());
    // Creates index map using target matrix's rank.
    auto targetRank = targetTy.getRank();
    SmallVector<AffineMap, 3> indexingMaps(
        2, AffineMap::get(targetRank, /*symbolCount=*/0,
                          SmallVector<AffineExpr>({}), rewriter.getContext()));
    indexingMaps.push_back(rewriter.getMultiDimIdentityMap(targetRank));
    const int kInitialSeed = 0;

    // Generic region with LCG Algorithm that make use of element index from:
    // https://reviews.llvm.org/D101364
    auto linalgOp = linalg::GenericOp::create(
        rewriter, loc, /*resultTensors=*/targetTy,
        /*inputs=*/
        ValueRange{adaptor.getOperands()[0], adaptor.getOperands()[1]},
        /*outputs=*/emptyTensor, indexingMaps,
        getParallelAndReductionIterators(/*nLoops=*/targetRank,
                                         /*nReduction=*/0),
        [&](OpBuilder& b, Location loc, ValueRange args) {
          llvm::SmallVector<Value> updateVec = {arith::ConstantOp::create(
              b, loc, b.getI32IntegerAttr(kInitialSeed))};
          Value multiplier = arith::ConstantOp::create(
              b, loc, b.getI32IntegerAttr(1103515245));
          Value incrementStep =
              arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(12345));
          // For output matrix with rank N:
          // temp1 = (cast(I32, index(D.0)) + seed) * mult + incr
          // ...
          // tempN = (cast(I32, index(D.(N))) + tempN_1) * mult + incr
          for (int i = 0; i < targetRank; i++) {
            Value update = updateVec.back();
            Value ind = linalg::IndexOp::create(b, loc, i);
            Value castInd =
                arith::IndexCastOp::create(b, loc, b.getI32Type(), ind);
            Value addRes = arith::AddIOp::create(b, loc, castInd, update);
            Value multRes = arith::MulIOp::create(b, loc, addRes, multiplier);
            Value incRes =
                arith::AddIOp::create(b, loc, multRes, incrementStep);
            updateVec.push_back(incRes);
          }
          // Promote sub-f32 floats to f32 so 2^-32 and uitofp stay finite.
          bool wide = targetETy.getWidth() < 32;
          Type calcTy = wide ? Type(b.getF32Type()) : Type(targetETy);
          auto ext = [&](Value x) -> Value {
            return wide ? arith::ExtFOp::create(b, loc, calcTy, x,
                                                arith::ExtFOp::Properties{}, {})
                        : x;
          };
          Value lo = ext(args[0]), hi = ext(args[1]);
          Value eps = arith::ConstantOp::create(
              b, loc, b.getFloatAttr(calcTy, 2.3283064E-10));
          Value scale = arith::MulFOp::create(
              b, loc, arith::SubFOp::create(b, loc, hi, lo), eps);
          Value rnd = arith::UIToFPOp::create(b, loc, calcTy, updateVec.back());
          Value res = arith::AddFOp::create(
              b, loc, arith::MulFOp::create(b, loc, rnd, scale), lo);
          if (wide) res = arith::TruncFOp::create(b, loc, targetETy, res);
          linalg::YieldOp::create(b, loc, res);
        },
        linalg::getPrunedAttributeList(op));
    rewriter.replaceOp(op, linalgOp.getResults());
    return success();
  }
};
}  // namespace

namespace detail {
void populateStablehloRandomToLinalgConversionPatterns(
    MLIRContext* context, TypeConverter& typeConverter,
    RewritePatternSet* patterns) {
  patterns->add<RngBitGeneratorConverter, RngUniformConversion>(typeConverter,
                                                                context);
}
}  // namespace detail
}  // namespace mlir::stablehlo
