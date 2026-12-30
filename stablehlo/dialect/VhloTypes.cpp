/* Copyright 2023 The StableHLO Authors.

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

#include "stablehlo/dialect/VhloTypes.h"

#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/Dialect/Shape/IR/Shape.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/TypeSupport.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "stablehlo/dialect/AssemblyFormat.h"

namespace mlir {
namespace vhlo {
namespace {
Type convertBuiltinIntegerType(IntegerType type) {
  if (!type.isSignless() && !type.isUnsigned()) return {};

  if (type.getWidth() == 1 && type.isSignless()) {  // Predicate
    return BooleanV1Type::get(type.getContext());
  }

  // Has valid signedness, check for valid widths
  // NOTE: Signless builtin types correspond to signed VHLO types.
  bool isSignless = type.isSignless();
  auto ctx = type.getContext();
  switch (type.getWidth()) {
    case 2:
      return isSignless ? cast<Type>(IntegerSI2V1Type::get(ctx))
                        : cast<Type>(IntegerUI2V1Type::get(ctx));
    case 4:
      return isSignless ? cast<Type>(IntegerSI4V1Type::get(ctx))
                        : cast<Type>(IntegerUI4V1Type::get(ctx));
    case 8:
      return isSignless ? cast<Type>(IntegerSI8V1Type::get(ctx))
                        : cast<Type>(IntegerUI8V1Type::get(ctx));
    case 16:
      return isSignless ? cast<Type>(IntegerSI16V1Type::get(ctx))
                        : cast<Type>(IntegerUI16V1Type::get(ctx));
    case 32:
      return isSignless ? cast<Type>(IntegerSI32V1Type::get(ctx))
                        : cast<Type>(IntegerUI32V1Type::get(ctx));
    case 64:
      return isSignless ? cast<Type>(IntegerSI64V1Type::get(ctx))
                        : cast<Type>(IntegerUI64V1Type::get(ctx));
  }
  return {};
}
LogicalResult convertTypeRange(TypeRange types,
                               llvm::function_ref<Type(Type)> convertOne,
                               SmallVectorImpl<Type>& results) {
  results.reserve(results.size() + types.size());
  for (Type type : types) {
    Type converted = convertOne(type);
    if (!converted) return failure();
    results.push_back(converted);
  }
  return success();
}

// Converts a Builtin type to its VHLO equivalent.
// Returns std::nullopt when `type` is not handled here (allowing fallback
// conversions in a TypeConverter to run), an engaged null Type on conversion
// failure, or the converted VHLO type on success.
std::optional<Type> convertBuiltinToVhloTypeImpl(
    Type type, llvm::function_ref<Type(Type)> convertChild,
    llvm::function_ref<LogicalResult(TypeRange, SmallVectorImpl<Type>&)>
        convertChildren,
    llvm::function_ref<Attribute(Attribute)> convertEncoding) {
  if (!type) return Type{};
  MLIRContext* ctx = type.getContext();
  return llvm::TypeSwitch<Type, std::optional<Type>>(type)
      .Case<BFloat16Type>(
          [ctx](BFloat16Type) { return FloatBF16V1Type::get(ctx); })
      .Case<ComplexType>([&](ComplexType t) -> Type {
        Type elem = convertChild(t.getElementType());
        if (!elem) return {};
        return ComplexV1Type::get(ctx, elem);
      })
      .Case<Float16Type>(
          [ctx](Float16Type) { return FloatF16V1Type::get(ctx); })
      .Case<Float32Type>(
          [ctx](Float32Type) { return FloatF32V1Type::get(ctx); })
      .Case<Float64Type>(
          [ctx](Float64Type) { return FloatF64V1Type::get(ctx); })
      .Case<Float4E2M1FNType>(
          [ctx](Float4E2M1FNType) { return FloatF4E2M1FNV1Type::get(ctx); })
      .Case<Float6E2M3FNType>(
          [ctx](Float6E2M3FNType) { return FloatF6E2M3FNV1Type::get(ctx); })
      .Case<Float6E3M2FNType>(
          [ctx](Float6E3M2FNType) { return FloatF6E3M2FNV1Type::get(ctx); })
      .Case<Float8E3M4Type>(
          [ctx](Float8E3M4Type) { return FloatF8E3M4V1Type::get(ctx); })
      .Case<Float8E4M3Type>(
          [ctx](Float8E4M3Type) { return FloatF8E4M3V1Type::get(ctx); })
      .Case<Float8E4M3FNType>(
          [ctx](Float8E4M3FNType) { return FloatF8E4M3FNV1Type::get(ctx); })
      .Case<Float8E5M2Type>(
          [ctx](Float8E5M2Type) { return FloatF8E5M2V1Type::get(ctx); })
      .Case<Float8E4M3FNUZType>(
          [ctx](Float8E4M3FNUZType) { return FloatF8E4M3FNUZV1Type::get(ctx); })
      .Case<Float8E4M3B11FNUZType>([ctx](Float8E4M3B11FNUZType) {
        return FloatF8E4M3B11FNUZV1Type::get(ctx);
      })
      .Case<Float8E5M2FNUZType>(
          [ctx](Float8E5M2FNUZType) { return FloatF8E5M2FNUZV1Type::get(ctx); })
      .Case<Float8E5M3FNUType>(
          [ctx](Float8E5M3FNUType) { return FloatF8E5M3FNUV1Type::get(ctx); })
      .Case<Float8E8M0FNUType>(
          [ctx](Float8E8M0FNUType) { return FloatF8E8M0FNUV1Type::get(ctx); })
      .Case<FloatTF32Type>(
          [ctx](FloatTF32Type) { return FloatTF32V1Type::get(ctx); })
      .Case<FunctionType>([&](FunctionType t) -> Type {
        SmallVector<Type> inputs;
        SmallVector<Type> results;
        if (failed(convertChildren(t.getInputs(), inputs)) ||
            failed(convertChildren(t.getResults(), results)))
          return {};
        return FunctionV1Type::get(ctx, inputs, results);
      })
      .Case<IndexType>([ctx](IndexType) { return IndexV1Type::get(ctx); })
      .Case<IntegerType>(
          [](IntegerType t) { return convertBuiltinIntegerType(t); })
      .Case<NoneType>([ctx](NoneType) { return NoneV1Type::get(ctx); })
      .Case<RankedTensorType>([&](RankedTensorType t) -> Type {
        Attribute encoding = t.getEncoding();
        Attribute convertedEncoding =
            encoding ? convertEncoding(encoding) : encoding;
        Type elem = convertChild(t.getElementType());
        if ((encoding && !convertedEncoding) || !elem) return {};
        return RankedTensorV1Type::get(ctx, t.getShape(), elem,
                                       convertedEncoding);
      })
      .Case<TupleType>([&](TupleType t) -> Type {
        SmallVector<Type> elems;
        if (failed(convertChildren(t.getTypes(), elems))) return {};
        return TupleV1Type::get(ctx, elems);
      })
      .Case<quant::UniformQuantizedType>(
          [&](quant::UniformQuantizedType t) -> Type {
            Type storage = convertChild(t.getStorageType());
            Type expressed = convertChild(t.getExpressedType());
            if (!storage || !expressed) return {};
            return UniformQuantizedV1Type::get(
                ctx, t.getFlags(), storage, expressed, APFloat(t.getScale()),
                t.getZeroPoint(), t.getStorageTypeMin(), t.getStorageTypeMax());
          })
      .Case<quant::UniformQuantizedPerAxisType>(
          [&](quant::UniformQuantizedPerAxisType t) -> Type {
            Type storage = convertChild(t.getStorageType());
            Type expressed = convertChild(t.getExpressedType());
            if (!storage || !expressed) return {};
            auto scales = llvm::map_to_vector(
                t.getScales(), [](double scale) { return APFloat(scale); });
            return UniformQuantizedPerAxisV1Type::get(
                ctx, t.getFlags(), storage, expressed,
                t.getQuantizedDimension(), scales, t.getZeroPoints(),
                t.getStorageTypeMin(), t.getStorageTypeMax());
          })
      .Case<UnrankedTensorType>([&](UnrankedTensorType t) -> Type {
        Type elem = convertChild(t.getElementType());
        if (!elem) return {};
        return UnrankedTensorV1Type::get(ctx, elem);
      })
      .Case<shape::WitnessType>(
          [ctx](shape::WitnessType) { return WitnessV1Type::get(ctx); })
      .Case<MemRefType>([&](MemRefType t) -> Type {
        Type elem = convertChild(t.getElementType());
        if (!elem) return {};
        return RankedBufferV1Type::get(ctx, t.getShape(), elem);
      })
      .Default([](Type) -> std::optional<Type> { return std::nullopt; });
}

// Converts a VHLO type to its Builtin equivalent.
// Returns std::nullopt when `type` is not handled here (allowing fallback
// conversions in a TypeConverter to run), an engaged null Type on conversion
// failure, or the converted Builtin type on success.
std::optional<Type> convertVhloToBuiltinTypeImpl(
    Type type, llvm::function_ref<Type(Type)> convertChild,
    llvm::function_ref<LogicalResult(TypeRange, SmallVectorImpl<Type>&)>
        convertChildren,
    llvm::function_ref<Attribute(Attribute)> convertEncoding) {
  if (!type) return Type{};
  MLIRContext* ctx = type.getContext();
  auto getCheckedType = [ctx](auto typeTag, auto&&... args) {
    using TypeT = std::decay_t<decltype(typeTag)>;
    return TypeT::getChecked(Location(UnknownLoc::get(ctx)),
                             std::forward<decltype(args)>(args)...);
  };
  return llvm::TypeSwitch<Type, std::optional<Type>>(type)
      .Case<BooleanV1Type>(
          [ctx](BooleanV1Type) { return IntegerType::get(ctx, 1); })
      .Case<ComplexV1Type>([&](ComplexV1Type t) -> Type {
        Type elem = convertChild(t.getElementType());
        if (!elem) return {};
        return getCheckedType(ComplexType(), elem);
      })
      .Case<FloatBF16V1Type>(
          [ctx](FloatBF16V1Type) { return BFloat16Type::get(ctx); })
      .Case<FloatF16V1Type>(
          [ctx](FloatF16V1Type) { return Float16Type::get(ctx); })
      .Case<FloatF32V1Type>(
          [ctx](FloatF32V1Type) { return Float32Type::get(ctx); })
      .Case<FloatF64V1Type>(
          [ctx](FloatF64V1Type) { return Float64Type::get(ctx); })
      .Case<FloatF4E2M1FNV1Type>(
          [ctx](FloatF4E2M1FNV1Type) { return Float4E2M1FNType::get(ctx); })
      .Case<FloatF6E2M3FNV1Type>(
          [ctx](FloatF6E2M3FNV1Type) { return Float6E2M3FNType::get(ctx); })
      .Case<FloatF6E3M2FNV1Type>(
          [ctx](FloatF6E3M2FNV1Type) { return Float6E3M2FNType::get(ctx); })
      .Case<FloatF8E3M4V1Type>(
          [ctx](FloatF8E3M4V1Type) { return Float8E3M4Type::get(ctx); })
      .Case<FloatF8E4M3V1Type>(
          [ctx](FloatF8E4M3V1Type) { return Float8E4M3Type::get(ctx); })
      .Case<FloatF8E4M3FNV1Type>(
          [ctx](FloatF8E4M3FNV1Type) { return Float8E4M3FNType::get(ctx); })
      .Case<FloatF8E5M2V1Type>(
          [ctx](FloatF8E5M2V1Type) { return Float8E5M2Type::get(ctx); })
      .Case<FloatF8E4M3FNUZV1Type>(
          [ctx](FloatF8E4M3FNUZV1Type) { return Float8E4M3FNUZType::get(ctx); })
      .Case<FloatF8E4M3B11FNUZV1Type>([ctx](FloatF8E4M3B11FNUZV1Type) {
        return Float8E4M3B11FNUZType::get(ctx);
      })
      .Case<FloatF8E5M2FNUZV1Type>(
          [ctx](FloatF8E5M2FNUZV1Type) { return Float8E5M2FNUZType::get(ctx); })
      .Case<FloatF8E5M3FNUV1Type>(
          [ctx](FloatF8E5M3FNUV1Type) { return Float8E5M3FNUType::get(ctx); })
      .Case<FloatF8E8M0FNUV1Type>(
          [ctx](FloatF8E8M0FNUV1Type) { return Float8E8M0FNUType::get(ctx); })
      .Case<FloatTF32V1Type>(
          [ctx](FloatTF32V1Type) { return FloatTF32Type::get(ctx); })
      .Case<FunctionV1Type>([&](FunctionV1Type t) -> Type {
        SmallVector<Type> inputs;
        SmallVector<Type> outputs;
        if (failed(convertChildren(t.getInputs(), inputs)) ||
            failed(convertChildren(t.getOutputs(), outputs)))
          return {};
        return FunctionType::get(ctx, inputs, outputs);
      })
      .Case<IndexV1Type>([ctx](IndexV1Type) { return IndexType::get(ctx); })
      .Case<IntegerSI2V1Type>(
          [ctx](IntegerSI2V1Type) { return IntegerType::get(ctx, 2); })
      .Case<IntegerSI4V1Type>(
          [ctx](IntegerSI4V1Type) { return IntegerType::get(ctx, 4); })
      .Case<IntegerSI8V1Type>(
          [ctx](IntegerSI8V1Type) { return IntegerType::get(ctx, 8); })
      .Case<IntegerSI16V1Type>(
          [ctx](IntegerSI16V1Type) { return IntegerType::get(ctx, 16); })
      .Case<IntegerSI32V1Type>(
          [ctx](IntegerSI32V1Type) { return IntegerType::get(ctx, 32); })
      .Case<IntegerSI64V1Type>(
          [ctx](IntegerSI64V1Type) { return IntegerType::get(ctx, 64); })
      .Case<IntegerUI2V1Type>([ctx](IntegerUI2V1Type) {
        return IntegerType::get(ctx, 2, IntegerType::Unsigned);
      })
      .Case<IntegerUI4V1Type>([ctx](IntegerUI4V1Type) {
        return IntegerType::get(ctx, 4, IntegerType::Unsigned);
      })
      .Case<IntegerUI8V1Type>([ctx](IntegerUI8V1Type) {
        return IntegerType::get(ctx, 8, IntegerType::Unsigned);
      })
      .Case<IntegerUI16V1Type>([ctx](IntegerUI16V1Type) {
        return IntegerType::get(ctx, 16, IntegerType::Unsigned);
      })
      .Case<IntegerUI32V1Type>([ctx](IntegerUI32V1Type) {
        return IntegerType::get(ctx, 32, IntegerType::Unsigned);
      })
      .Case<IntegerUI64V1Type>([ctx](IntegerUI64V1Type) {
        return IntegerType::get(ctx, 64, IntegerType::Unsigned);
      })
      .Case<NoneV1Type>([ctx](NoneV1Type) { return NoneType::get(ctx); })
      .Case<RankedTensorV1Type>([&](RankedTensorV1Type t) -> Type {
        Attribute encoding = t.getEncoding();
        Attribute convertedEncoding =
            encoding ? convertEncoding(encoding) : encoding;
        Type elem = convertChild(t.getElementType());
        if ((encoding && !convertedEncoding) || !elem) return {};
        return getCheckedType(RankedTensorType(), t.getShape(), elem,
                              convertedEncoding);
      })
      .Case<TupleV1Type>([&](TupleV1Type t) -> Type {
        SmallVector<Type> elems;
        if (failed(convertChildren(t.getTypes(), elems))) return {};
        return TupleType::get(ctx, elems);
      })
      .Case<UniformQuantizedV1Type>([&](UniformQuantizedV1Type t) -> Type {
        if (!ctx->getLoadedDialect<quant::QuantDialect>()) return {};
        Type storage = convertChild(t.getStorageType());
        Type expressed = convertChild(t.getExpressedType());
        if (!storage || !expressed) return {};
        return getCheckedType(quant::UniformQuantizedType(), t.getFlags(),
                              storage, expressed,
                              t.getScale().convertToDouble(), t.getZeroPoint(),
                              t.getStorageTypeMin(), t.getStorageTypeMax());
      })
      .Case<UniformQuantizedPerAxisV1Type>(
          [&](UniformQuantizedPerAxisV1Type t) -> Type {
            if (!ctx->getLoadedDialect<quant::QuantDialect>()) return {};
            Type storage = convertChild(t.getStorageType());
            Type expressed = convertChild(t.getExpressedType());
            if (!storage || !expressed) return {};
            auto scales = llvm::map_to_vector(
                t.getScales(),
                [](const APFloat& scale) { return scale.convertToDouble(); });
            return getCheckedType(quant::UniformQuantizedPerAxisType(),
                                  t.getFlags(), storage, expressed, scales,
                                  t.getZeroPoints(), t.getQuantizedDimension(),
                                  t.getStorageTypeMin(), t.getStorageTypeMax());
          })
      .Case<UnrankedTensorV1Type>([&](UnrankedTensorV1Type t) -> Type {
        Type elem = convertChild(t.getElementType());
        if (!elem) return {};
        return getCheckedType(UnrankedTensorType(), elem);
      })
      .Case<WitnessV1Type>([ctx](WitnessV1Type) -> Type {
        if (!ctx->getLoadedDialect<shape::ShapeDialect>()) return {};
        return shape::WitnessType::get(ctx);
      })
      .Case<RankedBufferV1Type>([&](RankedBufferV1Type t) -> Type {
        Type elem = convertChild(t.getElementType());
        if (!elem) return {};
        return getCheckedType(MemRefType(), t.getShape(), elem);
      })
      .Default([](Type) -> std::optional<Type> { return std::nullopt; });
}

Value materializeIllegalCast(OpBuilder& builder, Type type, ValueRange inputs,
                             Location loc) {
  return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
      ->getResult(0);
}
}  // namespace

void VhloTypeConverter::addBuiltinToVhloConversions() {
  addConversion([this](Type type) -> std::optional<Type> {
    return convertBuiltinToVhloTypeImpl(
        type, [this](Type t) { return convertType(t); },
        [this](TypeRange types, SmallVectorImpl<Type>& results) {
          return convertTypes(types, results);
        },
        [this](Attribute attr) { return convertEncoding(attr); });
  });
}

void VhloTypeConverter::addVhloToBuiltinConversions() {
  addConversion([this](Type type) -> std::optional<Type> {
    return convertVhloToBuiltinTypeImpl(
        type, [this](Type t) { return convertType(t); },
        [this](TypeRange types, SmallVectorImpl<Type>& results) {
          return convertTypes(types, results);
        },
        [this](Attribute attr) { return convertEncoding(attr); });
  });
}

void VhloTypeConverter::addUnrealizedMaterializations() {
  addTargetMaterialization(materializeIllegalCast);
  addSourceMaterialization(materializeIllegalCast);
}

Type convertBuiltinToVhloType(Type type) {
  if (!type) return {};
  return convertBuiltinToVhloTypeImpl(
             type, convertBuiltinToVhloType,
             [](TypeRange types, SmallVectorImpl<Type>& results) {
               return convertTypeRange(types, convertBuiltinToVhloType,
                                       results);
             },
             [](Attribute attr) { return attr; })
      .value_or(Type{});
}

Type convertVhloToBuiltinType(Type type) {
  if (!type) return {};
  return convertVhloToBuiltinTypeImpl(
             type, convertVhloToBuiltinType,
             [](TypeRange types, SmallVectorImpl<Type>& results) {
               return convertTypeRange(types, convertVhloToBuiltinType,
                                       results);
             },
             [](Attribute attr) { return attr; })
      .value_or(Type{});
}

namespace {
// Helper functions for VHLO verifiers
template <typename TypeOrAttr>
bool isFromVhlo(TypeOrAttr t) {
  // Requires string comparison to avoid cyclic dependency with VhloOps.h.
  return t.getDialect().getNamespace() == "vhlo";
}

template <typename TypeOrAttr>
bool allFromVhlo(ArrayRef<TypeOrAttr> range) {
  return llvm::all_of(range, isFromVhlo<TypeOrAttr>);
}
}  // namespace

// Helper functions for VHLO type printers and parsers.
void printEncoding(AsmPrinter& os, Attribute encoding) {
  if (!encoding) return;
  os << ", " << encoding;
}

ParseResult parseEncoding(AsmParser& parser, Attribute& encoding) {
  if (failed(parser.parseOptionalComma())) {
    return success();
  }
  if (failed(parser.parseAttribute(encoding))) return failure();
  return success();
}

void printShape(AsmPrinter& os, ArrayRef<int64_t> dimSizes) {
  if (dimSizes.empty()) return;
  for (int64_t dimSize : dimSizes) {
    os << hlo::dimSizeToString(dimSize) << 'x';
  }
}

ParseResult parseShape(AsmParser& parser, SmallVector<int64_t>& dimSizes) {
  if (failed(parser.parseDimensionList(dimSizes))) {
    return failure();
  }
  return success();
}

// Print types in parentheses: (!vhlo.type, !vhlo.type)
static void printTypeArray(AsmPrinter& os, ArrayRef<Type> typeArray) {
  if (typeArray.empty()) os << "()";
  os << typeArray;
}

// Parse types in parentheses: (!vhlo.type, !vhlo.type)
ParseResult parseTypeArray(AsmParser& parser, SmallVector<Type>& typeArray) {
  if (succeeded(parser.parseOptionalLParen()) &&
      succeeded(parser.parseOptionalRParen())) {
    return success();
  }

  auto parseEle = [&]() { return parser.parseType(typeArray.emplace_back()); };
  if (failed(parser.parseCommaSeparatedList(parseEle))) {
    return failure();
  }
  return success();
}

// RankedTensorV1Type implement ShapedTypeInterface
mlir::ShapedType RankedTensorV1Type::cloneWith(
    std::optional<llvm::ArrayRef<int64_t>> values, Type elementType) const {
  ArrayRef<int64_t> shape = values.value_or(getShape());
  return RankedTensorV1Type::get(getContext(), shape, elementType,
                                 getEncoding());
}

bool RankedTensorV1Type::hasRank() const { return true; }

}  // namespace vhlo
}  // namespace mlir

// Include order matters
#include "stablehlo/dialect/VhloTypeInterfaces.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "stablehlo/dialect/VhloTypeDefs.cpp.inc"

namespace mlir {
namespace vhlo {

LogicalResult printVhloType(Type type, AsmPrinter& printer) {
  return generatedTypePrinter(type, printer);
}

OptionalParseResult parseVhloType(mlir::AsmParser& parser,
                                  llvm::StringRef* mnemonic, mlir::Type& type) {
  return generatedTypeParser(parser, mnemonic, type);
}

namespace {
template <typename... Types>
void registerVhloTypes(MLIRContext* context) {
  (mlir::detail::TypeUniquer::registerType<Types>(context), ...);
}
}  // namespace

void registerVhloTypes(MLIRContext* context) {
  registerVhloTypes<
#define GET_TYPEDEF_LIST
#include "stablehlo/dialect/VhloTypeDefs.cpp.inc"
      >(context);
}

}  // namespace vhlo
}  // namespace mlir
