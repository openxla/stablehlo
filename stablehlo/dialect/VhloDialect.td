/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.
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

#ifndef STABLEHLO_DIALECT_VHLO_DIALECT
#define STABLEHLO_DIALECT_VHLO_DIALECT

def VHLO_Dialect : Dialect {
  let name = "vhlo";
  let cppNamespace = "::mlir::vhlo";

  let description = [{
    A "shallow" versioned copy of the StableHLO dialect that has been simplified
    down to a bare minimum which is used for upgrades, downgrades, and
    serialization/deserialization.

    Version log:
      0.9.0: Initial stability guarantees.
      0.10.0: Introduce `f8E4M3FNUZ` and `f8E5M2FNUZ` types.
      0.11.0: Introduce `f8E4M3B11FNUZ` type.
      0.12.0: MLIR bytecode version 1 => 3.
      0.14.0: MLIR bytecode version 3 => 5 (revised to 4 in #1827).
      0.15.0: MLIR bytecode version 5 => 6, use properties in VHLO.
      0.16.0: Introduce `collective_broadcast` operation.
      0.17.0: Allow reduce operations to promote to higher bitwidth.
      0.18.0: Introduce `UniformQuantizedPerAxisType` type.
      0.19.0: Introduce `composite` operation.
      0.20.0: Remove `padding` attribute from `dynamic_conv`.
      1.0.0: Increase compatibility guarantees to 5 years backward, 2 years forward (no functional changes relative to 0.20.0).
      1.1.0: Add gather/scatter batching dimensions.
      1.2.0: Introduce `si2` and `ui2` types.
      1.3.0: Extend `custom_call` op `backend_config` to support `DictionaryAttr`.
      1.4.0: Add `tan` op to StableHLO opset.
      1.5.0: Make collective ops (`all_reduce`, `all_gather`, `all_to_all`) variadic.
      1.6.0: Add DotAlgorithm specificaiton to `dot_general`.
      1.7.0: Introduce `f8E4M3` and `f8E3M4` types.
      1.8.0: Introduce `f4E2M1FN`, `f6E2M3FN`, `f6E3M2FN` and `f8E8M0FNU` types.
      1.9.0: Add `ResultAccuracy` attribute to `exp` op.
      1.10.0: Add `ResultAccuracy` attribute to `cbrt`, `cosine`, `exponential`, `exponential_minus_one`, `log`, `log_plus_one`, `logistic`, `rsqrt`, `sine`, `sqrt`, `tan` and `tanh` ops.
      1.11.0: Allow (de)serializing VHLO programs mixed with potentially unstable dialects.
      1.12.0: Add `source_target_pairs` attribute to `send` and `recv` ops.
      1.13.0: Extend `custom_call` op to support `buffer` types.
      1.14.0: Introduce `composite` op with regions.
      1.15.0: Introduce `async_start` and `async_done` ops and `future` types.
      1.16.0: Add mesh based replica groups to collective ops.
      1.17.0: Add `future` type support to `custom_call` op.
      1.18.0: Add `result_tilings` attribute to `custom_call` op.
      1.19.0: Add CollectiveReduceOp.
      1.20.0: Add has_dynamic_root to collective_broadcast op. Allow mixed fp8 operands in `convolution` and `dynamic_conv` ops.
      1.21.0: Add F8E4M3FN_F8E4M3FN_F32_X3 and F8E4M3FN_F8E4M3FN_F32_X4 dot algorithms.
      1.22.0: Add WEAKORDER comparison type to compare op.
      1.23.0: Add `exp2` and `log2` ops.
      1.24.0: Add `fma` op.
      1.25.0: Introduce `f8E5M3FNU` type.
      1.26.0: Add `ext_operands`, `block_scaling_config`, and `sparsity_config` to `dot_general` op.
      1.27.0: Support f16 and bf16 element types in complex types.
      1.28.0: Support `future` type in while and return ops.
  }];

  let useDefaultAttributePrinterParser = 0;
  let useDefaultTypePrinterParser = 0;
  let useStrictPropertiesInAssemblyFormat = 0;
}

#endif  // STABLEHLO_DIALECT_VHLO_DIALECT
