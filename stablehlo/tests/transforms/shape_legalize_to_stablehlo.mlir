// RUN: stablehlo-opt --shape-legalize-to-stablehlo --split-input-file --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @num_elements_tensor_to_index
func.func @num_elements_tensor_to_index(%arg0: tensor<2xindex>) -> index {
  %0 = shape.num_elements %arg0 : tensor<2xindex> -> index
  func.return %0 : index
  //      CHECK: %[[ARG0_I32:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2xindex> to tensor<2xi32>
  // CHECK-NEXT: %[[TMP0:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // CHECK-NEXT: %[[SIZE0x1:.*]] = stablehlo.slice %[[ARG0_I32]] [0:1] : (tensor<2xi32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[SIZE0:.*]] = stablehlo.reshape %[[SIZE0x1]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[TMP1:.*]] = stablehlo.multiply %[[TMP0]], %[[SIZE0]] : tensor<i32>
  // CHECK-NEXT: %[[SIZE1x1:.*]] = stablehlo.slice %[[ARG0_I32]] [1:2] : (tensor<2xi32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[SIZE1:.*]] = stablehlo.reshape %[[SIZE1x1]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[RESULT_I32:.*]] = stablehlo.multiply %[[TMP1]], %[[SIZE1]] : tensor<i32>
  // CHECK-NEXT: %[[RESULT_INDEX:.*]] = builtin.unrealized_conversion_cast %[[RESULT_I32]] : tensor<i32> to index
  // CHECK-NEXT: return %[[RESULT_INDEX]] : index
}

// -----

func.func @num_elements_shape_to_xxx(%arg0: !shape.shape) -> !shape.size {
  // expected-error@+1 {{failed to legalize operation 'shape.num_elements' that was explicitly marked illegal}}
  %0 = shape.num_elements %arg0 : !shape.shape -> !shape.size
  func.return %0 : !shape.size
}

// -----

func.func @num_elements_xxx_to_size(%arg0: tensor<2xindex>) -> !shape.size {
  // expected-error@+1 {{failed to legalize operation 'shape.num_elements' that was explicitly marked illegal}}
  %0 = shape.num_elements %arg0 : tensor<2xindex> -> !shape.size
  func.return %0 : !shape.size
}

// -----

// CHECK-LABEL: func.func @shape_of_ranked
func.func @shape_of_ranked_to_index(%arg0: tensor<?x1xf32>) -> tensor<2xindex> {
  %0 = shape.shape_of %arg0 : tensor<?x1xf32> -> tensor<2xindex>
  func.return %0 : tensor<2xindex>
  //      CHECK: %[[SIZE0x1:.*]] = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?x1xf32>) -> tensor<i32>
  // CHECK-NEXT: %[[SIZE0:.*]] = stablehlo.reshape %[[SIZE0x1]] : (tensor<i32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[SIZE1x1:.*]] = stablehlo.get_dimension_size %arg0, dim = 1 : (tensor<?x1xf32>) -> tensor<i32>
  // CHECK-NEXT: %[[SIZE1:.*]] = stablehlo.reshape %[[SIZE1x1]] : (tensor<i32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[RESULT_I32:.*]] = stablehlo.concatenate %[[SIZE0]], %[[SIZE1]], dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
  // CHECK-NEXT: %[[RESULT_INDEX:.*]] = builtin.unrealized_conversion_cast %[[RESULT_I32]] : tensor<2xi32> to tensor<2xindex>
  // CHECK-NEXT: return %[[RESULT_INDEX]] : tensor<2xindex>
}

// -----

func.func @shape_of_unranked_to_xxx(%arg0: tensor<*xf32>) -> tensor<?xindex> {
  // expected-error@+1 {{failed to legalize operation 'shape.shape_of' that was explicitly marked illegal}}
  %0 = shape.shape_of %arg0 : tensor<*xf32> -> tensor<?xindex>
  func.return %0 : tensor<?xindex>
}

// -----

func.func @shape_of_ranked_to_shape(%arg0: tensor<?x1xf32>) -> !shape.shape {
  // expected-error@+1 {{failed to legalize operation 'shape.shape_of' that was explicitly marked illegal}}
  %0 = shape.shape_of %arg0 : tensor<?x1xf32> -> !shape.shape
  func.return %0 : !shape.shape
}

// -----

// CHECK-LABEL: func.func @tensor_dim
func.func @tensor_dim(%arg0: tensor<?x?xf32>) -> index {
  %c0 = arith.constant 0 : index
  %dim = tensor.dim %arg0, %c0 : tensor<?x?xf32>
  func.return %dim : index
  //      CHECK: %[[DIM_SIZE:.*]] = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?x?xf32>) -> tensor<i32>
  // CHECK-NEXT: %[[DIM_SIZE_INDEX:.*]] = builtin.unrealized_conversion_cast %[[DIM_SIZE]] : tensor<i32> to index
  // CHECK-NEXT: return %[[DIM_SIZE_INDEX]] : index
}

// -----

func.func @tensor_dim_dynamic(%arg0: tensor<?x?xf32>, %arg1: index) -> index {
  // expected-error@+1 {{failed to legalize operation 'tensor.dim' that was explicitly marked illegal}}
  %dim = tensor.dim %arg0, %arg1 : tensor<?x?xf32>
  func.return %dim : index
}

// -----

// CHECK-LABEL: func.func @tensor_from_elements
func.func @tensor_from_elements(%arg0: index) -> tensor<2xindex> {
  %c0 = arith.constant 0 : index
  %0 = tensor.from_elements %arg0, %c0 : tensor<2xindex>
  func.return %0 : tensor<2xindex>
  //      CHECK: %[[ELEMENT1_SCALAR:.*]] = builtin.unrealized_conversion_cast %arg0 : index to tensor<i32>
  // CHECK-NEXT: %[[ELEMENT1:.*]] = stablehlo.reshape %[[ELEMENT1_SCALAR]] : (tensor<i32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[ELEMENT2:.*]] = stablehlo.constant dense<0> : tensor<1xi32>
  // CHECK-NEXT: %[[CONCAT:.*]] = stablehlo.concatenate %[[ELEMENT1]], %[[ELEMENT2]], dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
  // CHECK-NEXT: %[[CONCAT_INDEX:.*]] = builtin.unrealized_conversion_cast %[[CONCAT]] : tensor<2xi32> to tensor<2xindex>
  // CHECK-NEXT: return %[[CONCAT_INDEX]] : tensor<2xindex>
}

// -----

func.func @tensor_from_elements_i8(%arg0: i8) -> tensor<2xi8> {
  %c0 = arith.constant 0 : i8
  // expected-error@+1 {{failed to legalize operation 'tensor.from_elements' that was explicitly marked illegal}}
  %0 = tensor.from_elements %arg0, %c0 : tensor<2xi8>
  func.return %0 : tensor<2xi8>
}

// -----

// CHECK-LABEL: func.func @tensor_from_elements_scalar
func.func @tensor_from_elements_scalar(%arg0: i64) -> tensor<i64> {
  %0 = tensor.from_elements %arg0 : tensor<i64>
  func.return %0 : tensor<i64>
  //      CHECK: %[[RESULT:.*]] = builtin.unrealized_conversion_cast %arg0 : i64 to tensor<i64>
  // CHECK-NEXT: return %[[RESULT]] : tensor<i64>
}

// -----

func.func @tensor_from_elements_rank2(%arg0: index) -> tensor<2x1xindex> {
  %c0 = arith.constant 0 : index
  // expected-error@+1 {{failed to legalize operation 'tensor.from_elements' that was explicitly marked illegal}}
  %0 = tensor.from_elements %arg0, %c0 : tensor<2x1xindex>
  func.return %0 : tensor<2x1xindex>
}

// -----

// CHECK-LABEL: func.func @shape_broadcast
func.func @shape_broadcast(%arg0: tensor<4xindex>, %arg1: tensor<4xindex>) -> tensor<4xindex> {
  %0 = shape.broadcast %arg0, %arg1 : tensor<4xindex>, tensor<4xindex> -> tensor<4xindex>
  func.return %0 : tensor<4xindex>
  //      CHECK: %[[LHS:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<4xindex> to tensor<4xi32>
  // CHECK-NEXT: %[[RHS:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<4xindex> to tensor<4xi32>
  // CHECK-NEXT: %[[ONES:.*]] = stablehlo.constant dense<1> : tensor<4xi32>
  // CHECK-NEXT: %[[LHS_IS_ONE:.*]] = stablehlo.compare EQ, %[[LHS]], %[[ONES]] : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
  // CHECK-NEXT: %[[BROADCAST:.*]] = stablehlo.select %[[LHS_IS_ONE]], %[[RHS]], %[[LHS]] : tensor<4xi1>, tensor<4xi32>
  // CHECK-NEXT: %[[BROADCAST_INDEX:.*]] = builtin.unrealized_conversion_cast %[[BROADCAST]] : tensor<4xi32> to tensor<4xindex>
  // CHECK-NEXT: return %[[BROADCAST_INDEX]] : tensor<4xindex>
}

// -----

func.func @shape_broadcast_different_dims(%arg0: tensor<4xindex>, %arg1: tensor<6xindex>) -> tensor<6xindex> {
  %0 = shape.broadcast %arg0, %arg1 : tensor<4xindex>, tensor<6xindex> -> tensor<6xindex>
  func.return %0 : tensor<6xindex>
  //      CHECK: %[[LHS:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<4xindex> to tensor<4xi32>
  // CHECK-NEXT: %[[RHS:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<6xindex> to tensor<6xi32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.constant dense<1> : tensor<2xi32>
  // CHECK-NEXT: %[[LHS_PAD:.*]] = stablehlo.concatenate %[[PAD]], %[[LHS]], dim = 0 : (tensor<2xi32>, tensor<4xi32>) -> tensor<6xi32>
  // CHECK-NEXT: %[[ONES:.*]] = stablehlo.constant dense<1> : tensor<6xi32>
  // CHECK-NEXT: %[[LHS_IS_ONE:.*]] = stablehlo.compare EQ, %[[LHS_PAD]], %[[ONES]] : (tensor<6xi32>, tensor<6xi32>) -> tensor<6xi1>
  // CHECK-NEXT: %[[BROADCAST:.*]] = stablehlo.select %[[LHS_IS_ONE]], %[[RHS]], %[[LHS_PAD]] : tensor<6xi1>, tensor<6xi32>
  // CHECK-NEXT: %[[BROADCAST_INDEX:.*]] = builtin.unrealized_conversion_cast %[[BROADCAST]] : tensor<6xi32> to tensor<6xindex>
  // CHECK-NEXT: return %[[BROADCAST_INDEX]] : tensor<6xindex>
}

// -----

func.func @shape_broadcast_result_shape(%arg0: tensor<4xindex>, %arg1: tensor<4xindex>) -> !shape.shape {
  // expected-error@+1 {{failed to legalize operation 'shape.broadcast' that was explicitly marked illegal}}
  %0 = shape.broadcast %arg0, %arg1 : tensor<4xindex>, tensor<4xindex> -> !shape.shape
  func.return %0 : !shape.shape
}

// -----

func.func @shape_broadcast_input_shape(%arg0: !shape.shape, %arg1: !shape.shape) -> !shape.shape {
  // expected-error@+1 {{failed to legalize operation 'shape.broadcast' that was explicitly marked illegal}}
  %0 = shape.broadcast %arg0, %arg1 : !shape.shape, !shape.shape -> !shape.shape
  func.return %0 : !shape.shape
}

// -----

func.func @shape_broadcast_too_many_operands(%arg0: tensor<4xindex>, %arg1: tensor<4xindex>, %arg2: tensor<4xindex>) -> tensor<4xindex> {
  // expected-error@+1 {{failed to legalize operation 'shape.broadcast' that was explicitly marked illegal}}
  %0 = shape.broadcast %arg0, %arg1, %arg2 : tensor<4xindex>, tensor<4xindex>, tensor<4xindex> -> tensor<4xindex>
  func.return %0 : tensor<4xindex>
}

// -----

func.func @shape_cstr_broadcastable(%arg0: tensor<2xindex>, %arg1: tensor<2xindex>) -> !shape.witness {
  // expected-error@+1 {{failed to legalize operation 'shape.cstr_broadcastable' that was explicitly marked illegal}}
  %0 = shape.cstr_broadcastable %arg0, %arg1 : tensor<2xindex>, tensor<2xindex>
  func.return %0 : !shape.witness
}

// -----

// CHECK-LABEL: func @const_shape
func.func @const_shape() -> tensor<2xindex> {
  %0 = shape.const_shape [6, 4] : tensor<2xindex>
  return %0 : tensor<2xindex>
  //      CHECK: %[[CST:.*]] = stablehlo.constant dense<[6, 4]> : tensor<2xi32>
  // CHECK-NEXT: %[[CST_INDEX:.*]] = builtin.unrealized_conversion_cast %[[CST]] : tensor<2xi32> to tensor<2xindex>
  // CHECK-NEXT: return %[[CST_INDEX]] : tensor<2xindex>
}

// -----

// CHECK-LABEL: func @index_cast_index_to_i32
func.func @index_cast_index_to_i32(%arg0: tensor<2xindex>) -> tensor<2xi32> {
  %0 = arith.index_cast %arg0 : tensor<2xindex> to tensor<2xi32>
  return %0 : tensor<2xi32>
  // CHECK-NEXT: %[[CST_I32:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2xindex> to tensor<2xi32>
  // CHECK-NEXT: return %[[CST_I32]] : tensor<2xi32>
}

// -----

// CHECK-LABEL: func @index_cast_i32_to_index
func.func @index_cast_i32_to_index(%arg0: tensor<2xi32>) -> tensor<2xindex> {
  %0 = arith.index_cast %arg0 : tensor<2xi32> to tensor<2xindex>
  return %0 : tensor<2xindex>
  // CHECK-NEXT: %[[CST_INDEX:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2xi32> to tensor<2xindex>
  // CHECK-NEXT: return %[[CST_INDEX]] : tensor<2xindex>
}

// -----

// CHECK-LABEL: func @index_cast_scalar_index_to_i32
func.func @index_cast_scalar_index_to_i32(%arg0: index) -> i32 {
  //      CHECK: %[[CAST_I32:.*]] = builtin.unrealized_conversion_cast %arg0 : index to tensor<i32>
  // CHECK-NEXT: %[[CAST_INDEX:.*]] = builtin.unrealized_conversion_cast %[[CAST_I32]] : tensor<i32> to i32
  // CHECK-NEXT: return %[[CAST_INDEX]] : i32
  %0 = arith.index_cast %arg0 : index to i32
  return %0 : i32
}

// -----

// CHECK-LABEL: func @index_cast_scalar_index_to_i64
func.func @index_cast_scalar_index_to_i64(%arg0: index) -> i64 {
  //      CHECK: %[[CAST_I32:.*]] = builtin.unrealized_conversion_cast %arg0 : index to tensor<i32>
  // CHECK-NEXT: %[[CONVERT:.*]] = stablehlo.convert %[[CAST_I32]] : (tensor<i32>) -> tensor<i64>
  // CHECK-NEXT: %[[CAST_INDEX:.*]] = builtin.unrealized_conversion_cast %[[CONVERT]] : tensor<i64> to i64
  // CHECK-NEXT: return %[[CAST_INDEX]] : i64
  %0 = arith.index_cast %arg0 : index to i64
  return %0 : i64
}

// -----

func.func @index_cast_scalar_i32_to_index(%arg0: i32) -> index {
  //      CHECK: %[[CAST_I32:.*]] = builtin.unrealized_conversion_cast %arg0 : i32 to tensor<i32>
  // CHECK-NEXT: %[[CAST_INDEX:.*]] = builtin.unrealized_conversion_cast %[[CAST_I32]] : tensor<i32> to index
  // CHECK-NEXT: return %[[CAST_INDEX]] : index
  %0 = arith.index_cast %arg0 : i32 to index
  return %0 : index
}

// -----

func.func @index_cast_index_to_i8(%arg0: tensor<2xindex>) -> tensor<2xi8> {
  // expected-error@+1 {{failed to legalize operation 'arith.index_cast' that was explicitly marked illegal}}
  %0 = arith.index_cast %arg0 : tensor<2xindex> to tensor<2xi8>
  return %0 : tensor<2xi8>
}

// -----

func.func @index_cast_i8_to_index(%arg0: tensor<2xi8>) -> tensor<2xindex> {
  // expected-error@+1 {{failed to legalize operation 'arith.index_cast' that was explicitly marked illegal}}
  %0 = arith.index_cast %arg0 : tensor<2xi8> to tensor<2xindex>
  return %0 : tensor<2xindex>
}

// -----

// CHECK-LABEL: func @muli
func.func @muli(%arg0: index, %arg1: index) -> index {
  %0 = arith.muli %arg0, %arg1 : index
  return %0 : index
  //      CHECK: %[[LHS:.*]] = builtin.unrealized_conversion_cast %arg0 : index to tensor<i32>
  // CHECK-NEXT: %[[RHS:.*]] = builtin.unrealized_conversion_cast %arg1 : index to tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.multiply %[[LHS]], %[[RHS]] : tensor<i32>
  // CHECK-NEXT: %[[RES_INDEX:.*]] = builtin.unrealized_conversion_cast %[[RES]] : tensor<i32> to index
  // CHECK-NEXT: return %[[RES_INDEX]] : index
}

// -----

// CHECK-LABEL: func @muli_const
func.func @muli_const() -> index {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %0 = arith.muli %c1, %c2 : index
  return %0 : index
  //      CHECK: %[[LHS:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // CHECK-NEXT: %[[RHS:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.multiply %[[LHS]], %[[RHS]] : tensor<i32>
  // CHECK-NEXT: %[[RES_INDEX:.*]] = builtin.unrealized_conversion_cast %[[RES]] : tensor<i32> to index
  // CHECK-NEXT: return %[[RES_INDEX]] : index
}

// -----

func.func @muli_i32(%arg0: i32, %arg1: i32) -> i32 {
  // expected-error@+1 {{failed to legalize operation 'arith.muli' that was explicitly marked illegal}}
  %0 = arith.muli %arg0, %arg1 : i32
  return %0 : i32
}

// -----

// CHECK-LABEL: func @tensor_extract
func.func @tensor_extract(%arg0: tensor<3x3xindex>) -> index {
  %c1 = arith.constant 0 : index
  %c2 = arith.constant 1 : index
  %0 = tensor.extract %arg0[%c1, %c2] : tensor<3x3xindex>
  return %0 : index
  //      CHECK: %[[CAST:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<3x3xindex> to tensor<3x3xi32>
  //      CHECK: %[[SLICE:.*]] = stablehlo.slice %[[CAST]] [0:1, 1:2] : (tensor<3x3xi32>) -> tensor<1x1xi32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[SLICE]] : (tensor<1x1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[RES_INDEX:.*]] = builtin.unrealized_conversion_cast %[[RESHAPE]] : tensor<i32> to index
  // CHECK-NEXT: return %[[RES_INDEX]] : index
}

// -----

// CHECK-LABEL: func @tensor_extract_i32
func.func @tensor_extract_i32(%arg0: tensor<3x3xi32>) -> i32 {
  %c1 = arith.constant 0 : index
  %c2 = arith.constant 1 : index
  %0 = tensor.extract %arg0[%c1, %c2] : tensor<3x3xi32>
  return %0 : i32
  //      CHECK: %[[SLICE:.*]] = stablehlo.slice %arg0 [0:1, 1:2] : (tensor<3x3xi32>) -> tensor<1x1xi32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[SLICE]] : (tensor<1x1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[RES_I32:.*]] = builtin.unrealized_conversion_cast %[[RESHAPE]] : tensor<i32> to i32
  // CHECK-NEXT: return %[[RES_I32]] : i32
}

// -----

func.func @tensor_extract_out_of_range(%arg0: tensor<3x3xindex>) -> index {
  %c1 = arith.constant 4 : index
  %c2 = arith.constant 4 : index
  // expected-error@+1 {{failed to legalize operation 'tensor.extract' that was explicitly marked illegal}}
  %0 = tensor.extract %arg0[%c1, %c2] : tensor<3x3xindex>
  return %0 : index
}

// -----

func.func @tensor_extract_dynamic(%arg0: tensor<?x3xindex>) -> index {
  %c1 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  // expected-error@+1 {{failed to legalize operation 'tensor.extract' that was explicitly marked illegal}}
  %0 = tensor.extract %arg0[%c1, %c2] : tensor<?x3xindex>
  return %0 : index
}

// -----

// CHECK-LABEL: func @shape_of_zero_ranked_tensor
func.func @shape_of_zero_ranked_tensor(%arg0: tensor<?x3xindex>) -> tensor<0xindex> {
  //      CHECK: %[[CONST:.*]] = stablehlo.constant dense<> : tensor<0xi32>
  // CHECK-NEXT: %[[RES_DIM0_INDEX:.*]] = builtin.unrealized_conversion_cast %[[CONST]] : tensor<0xi32> to tensor<0xindex>
  // CHECK-NEXT: return %[[RES_DIM0_INDEX]] : tensor<0xindex>
  %0 = arith.constant dense<0> : tensor<i32>
  %1 = shape.shape_of %0 : tensor<i32> -> tensor<0xindex>
  func.return %1 : tensor<0xindex>
}

// -----

// CHECK-LABEL: func @shape_broadcast_zero_extent
func.func @shape_broadcast_zero_extent(%arg0: tensor<1xindex>) -> tensor<2xindex> {
  %s04 = shape.const_shape [0, 4] : tensor<2xindex>
  %0 = shape.broadcast %arg0, %s04 : tensor<1xindex>, tensor<2xindex> -> tensor<2xindex>
  func.return %0 : tensor<2xindex>
  //      CHECK: %[[S04:.*]] = stablehlo.constant dense<[0, 4]> : tensor<2xi32>
  // CHECK-NEXT: %[[S04_IDX:.*]] = builtin.unrealized_conversion_cast %[[S04]] : tensor<2xi32> to tensor<2xindex>
  // CHECK-NEXT: %[[LHS:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<1xindex> to tensor<1xi32>
  // CHECK-NEXT: %[[RHS:.*]] = builtin.unrealized_conversion_cast %[[S04_IDX]] : tensor<2xindex> to tensor<2xi32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.constant dense<1> : tensor<1xi32>
  // CHECK-NEXT: %[[LHS_PAD:.*]] = stablehlo.concatenate %[[PAD]], %[[LHS]], dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
  // CHECK-NEXT: %[[ONES:.*]] = stablehlo.constant dense<1> : tensor<2xi32>
  // CHECK-NEXT: %[[EQ:.*]] = stablehlo.compare EQ, %[[LHS_PAD]], %[[ONES]] : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi1>
  // CHECK-NEXT: %[[SEL:.*]] = stablehlo.select %[[EQ]], %[[RHS]], %[[LHS_PAD]] : tensor<2xi1>, tensor<2xi32>
  // CHECK-NEXT: %[[OUT:.*]] = builtin.unrealized_conversion_cast %[[SEL]] : tensor<2xi32> to tensor<2xindex>
  // CHECK-NEXT: return %[[OUT]] : tensor<2xindex>
}

// -----

// CHECK-LABEL: func @shape_broadcast_rank0
func.func @shape_broadcast_rank0(%arg0: tensor<0xindex>, %arg1: tensor<0xindex>) -> tensor<0xindex> {
  %0 = shape.broadcast %arg0, %arg1 : tensor<0xindex>, tensor<0xindex> -> tensor<0xindex>
  func.return %0 : tensor<0xindex>
  //      CHECK: %[[LHS:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<0xindex> to tensor<0xi32>
  // CHECK-NEXT: %{{.*}} = builtin.unrealized_conversion_cast %arg1 : tensor<0xindex> to tensor<0xi32>
  // CHECK-NEXT: %[[OUT:.*]] = builtin.unrealized_conversion_cast %[[LHS]] : tensor<0xi32> to tensor<0xindex>
  // CHECK-NEXT: return %[[OUT]] : tensor<0xindex>
}

// -----

func.func @const_shape_overflow() -> tensor<2xindex> {
  // expected-error@+1 {{failed to legalize operation 'shape.const_shape' that was explicitly marked illegal}}
  %0 = shape.const_shape [2147483648, 4] : tensor<2xindex>
  return %0 : tensor<2xindex>
}

// -----

func.func @muli_const_overflow(%arg0: index) -> index {
  %c = arith.constant 4294967297 : index
  // expected-error@+1 {{failed to legalize operation 'arith.muli' that was explicitly marked illegal}}
  %0 = arith.muli %arg0, %c : index
  return %0 : index
}

// -----

func.func @tensor_from_elements_const_overflow() -> tensor<1xindex> {
  %c = arith.constant 2147483648 : index
  // expected-error@+1 {{failed to legalize operation 'tensor.from_elements' that was explicitly marked illegal}}
  %0 = tensor.from_elements %c : tensor<1xindex>
  return %0 : tensor<1xindex>
}

// -----

func.func @shape_of_dim_overflow(%arg0: tensor<2147483648x1xf32>) -> tensor<2xindex> {
  // expected-error@+1 {{failed to legalize operation 'shape.shape_of' that was explicitly marked illegal}}
  %0 = shape.shape_of %arg0 : tensor<2147483648x1xf32> -> tensor<2xindex>
  return %0 : tensor<2xindex>
}

// -----

func.func @tensor_dim_overflow(%arg0: tensor<2147483648xf32>) -> index {
  %c0 = arith.constant 0 : index
  // expected-error@+1 {{failed to legalize operation 'tensor.dim' that was explicitly marked illegal}}
  %0 = tensor.dim %arg0, %c0 : tensor<2147483648xf32>
  return %0 : index
}

// -----

// CHECK-LABEL: func @index_cast_scalar_index_to_i1
func.func @index_cast_scalar_index_to_i1(%arg0: index) -> i1 {
  %0 = arith.index_cast %arg0 : index to i1
  return %0 : i1
  //      CHECK: %[[CAST:.*]] = builtin.unrealized_conversion_cast %arg0 : index to tensor<i32>
  // CHECK-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // CHECK-NEXT: %[[LOW:.*]] = stablehlo.and %[[CAST]], %[[ONE]] : tensor<i32>
  // CHECK-NEXT: %[[BOOL:.*]] = stablehlo.convert %[[LOW]] : (tensor<i32>) -> tensor<i1>
  // CHECK-NEXT: %[[OUT:.*]] = builtin.unrealized_conversion_cast %[[BOOL]] : tensor<i1> to i1
  // CHECK-NEXT: return %[[OUT]] : i1
}

// -----

// CHECK-LABEL: func @index_cast_scalar_i1_to_index
func.func @index_cast_scalar_i1_to_index(%arg0: i1) -> index {
  %0 = arith.index_cast %arg0 : i1 to index
  return %0 : index
  //      CHECK: %[[CAST:.*]] = builtin.unrealized_conversion_cast %arg0 : i1 to tensor<i1>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convert %[[CAST]] : (tensor<i1>) -> tensor<i32>
  // CHECK-NEXT: %[[NEG:.*]] = stablehlo.negate %[[CONV]] : tensor<i32>
  // CHECK-NEXT: %[[OUT:.*]] = builtin.unrealized_conversion_cast %[[NEG]] : tensor<i32> to index
  // CHECK-NEXT: return %[[OUT]] : index
}

// -----

// CHECK-LABEL: func @index_cast_scalar_i8_and_i64_to_index
func.func @index_cast_scalar_i8_and_i64_to_index(%arg0: i8, %arg1: i64) -> (index, index) {
  %0 = arith.index_cast %arg0 : i8 to index
  %1 = arith.index_cast %arg1 : i64 to index
  return %0, %1 : index, index
  //      CHECK: %[[I8:.*]] = builtin.unrealized_conversion_cast %arg0 : i8 to tensor<i8>
  // CHECK-NEXT: %[[I8_32:.*]] = stablehlo.convert %[[I8]] : (tensor<i8>) -> tensor<i32>
  // CHECK-NEXT: %[[OUT0:.*]] = builtin.unrealized_conversion_cast %[[I8_32]] : tensor<i32> to index
  // CHECK-NEXT: %[[I64:.*]] = builtin.unrealized_conversion_cast %arg1 : i64 to tensor<i64>
  // CHECK-NEXT: %[[I64_32:.*]] = stablehlo.convert %[[I64]] : (tensor<i64>) -> tensor<i32>
  // CHECK-NEXT: %[[OUT1:.*]] = builtin.unrealized_conversion_cast %[[I64_32]] : tensor<i32> to index
  // CHECK-NEXT: return %[[OUT0]], %[[OUT1]] : index, index
}

// -----

func.func @index_cast_scalar_i64_const_overflow() -> index {
  %c = arith.constant 2147483648 : i64
  // expected-error@+1 {{failed to legalize operation 'arith.index_cast' that was explicitly marked illegal}}
  %0 = arith.index_cast %c : i64 to index
  return %0 : index
}

// -----

func.func @index_cast_scalar_index_const_overflow() -> i64 {
  %c = arith.constant -2147483649 : index
  // expected-error@+1 {{failed to legalize operation 'arith.index_cast' that was explicitly marked illegal}}
  %0 = arith.index_cast %c : index to i64
  return %0 : i64
}

// -----

func.func @index_cast_scalar_i7_unsupported(%arg0: index) -> i7 {
  // expected-error@+1 {{failed to legalize operation 'arith.index_cast' that was explicitly marked illegal}}
  %0 = arith.index_cast %arg0 : index to i7
  return %0 : i7
}

// -----

func.func @index_cast_scalar_i128_to_index_unsupported() -> index {
  %c = arith.constant 0 : i128
  // expected-error@+1 {{failed to legalize operation 'arith.index_cast' that was explicitly marked illegal}}
  %0 = arith.index_cast %c : i128 to index
  return %0 : index
}

// -----

// CHECK-LABEL: func @index_cast_and_muli_rank0_tensor
func.func @index_cast_and_muli_rank0_tensor(%arg0: tensor<i32>, %arg1: tensor<index>) -> tensor<i32> {
  %0 = arith.index_cast %arg0 : tensor<i32> to tensor<index>
  %1 = arith.muli %0, %arg1 : tensor<index>
  %2 = arith.index_cast %1 : tensor<index> to tensor<i32>
  return %2 : tensor<i32>
  //      CHECK: %[[IDX:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<i32> to tensor<index>
  // CHECK-NEXT: %[[LHS:.*]] = builtin.unrealized_conversion_cast %[[IDX]] : tensor<index> to tensor<i32>
  // CHECK-NEXT: %[[RHS:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<index> to tensor<i32>
  // CHECK-NEXT: %[[MUL:.*]] = stablehlo.multiply %[[LHS]], %[[RHS]] : tensor<i32>
  // CHECK-NEXT: %[[MUL_IDX:.*]] = builtin.unrealized_conversion_cast %[[MUL]] : tensor<i32> to tensor<index>
  // CHECK-NEXT: %[[OUT:.*]] = builtin.unrealized_conversion_cast %[[MUL_IDX]] : tensor<index> to tensor<i32>
  // CHECK-NEXT: return %[[OUT]] : tensor<i32>
}

// -----

func.func @index_cast_dynamic_tensor(%arg0: tensor<?xindex>) -> tensor<?xi32> {
  // expected-error@+1 {{failed to legalize operation 'arith.index_cast' that was explicitly marked illegal}}
  %0 = arith.index_cast %arg0 : tensor<?xindex> to tensor<?xi32>
  return %0 : tensor<?xi32>
}

// -----

func.func @muli_dynamic_tensor(%arg0: tensor<?xindex>, %arg1: tensor<?xindex>) -> tensor<?xindex> {
  // expected-error@+1 {{failed to legalize operation 'arith.muli' that was explicitly marked illegal}}
  %0 = arith.muli %arg0, %arg1 : tensor<?xindex>
  return %0 : tensor<?xindex>
}

// -----

func.func @index_cast_vector(%arg0: vector<2xindex>) -> vector<2xi32> {
  // expected-error@+1 {{failed to legalize operation 'arith.index_cast' that was explicitly marked illegal}}
  %0 = arith.index_cast %arg0 : vector<2xindex> to vector<2xi32>
  return %0 : vector<2xi32>
}

// -----

func.func @muli_vector(%arg0: vector<2xindex>, %arg1: vector<2xindex>) -> vector<2xindex> {
  // expected-error@+1 {{failed to legalize operation 'arith.muli' that was explicitly marked illegal}}
  %0 = arith.muli %arg0, %arg1 : vector<2xindex>
  return %0 : vector<2xindex>
}

// -----

func.func @index_cast_encoded_tensor(%arg0: tensor<2xindex, "enc">) -> tensor<2xi32, "enc"> {
  // expected-error@+1 {{failed to legalize operation 'arith.index_cast' that was explicitly marked illegal}}
  %0 = arith.index_cast %arg0 : tensor<2xindex, "enc"> to tensor<2xi32, "enc">
  return %0 : tensor<2xi32, "enc">
}

// -----

func.func @index_cast_encoded_i32_to_index(%arg0: tensor<2xi32, "enc">) -> tensor<2xindex, "enc"> {
  // expected-error@+1 {{failed to legalize operation 'arith.index_cast' that was explicitly marked illegal}}
  %0 = arith.index_cast %arg0 : tensor<2xi32, "enc"> to tensor<2xindex, "enc">
  return %0 : tensor<2xindex, "enc">
}

// -----

func.func @tensor_extract_ui32(%arg0: tensor<3xui32>) -> ui32 {
  %c0 = arith.constant 0 : index
  // expected-error@+1 {{failed to legalize operation 'tensor.extract' that was explicitly marked illegal}}
  %0 = tensor.extract %arg0[%c0] : tensor<3xui32>
  return %0 : ui32
}

// -----

func.func @tensor_extract_f32(%arg0: tensor<3xf32>) -> f32 {
  %c0 = arith.constant 0 : index
  // expected-error@+1 {{failed to legalize operation 'tensor.extract' that was explicitly marked illegal}}
  %0 = tensor.extract %arg0[%c0] : tensor<3xf32>
  return %0 : f32
}

// -----

func.func @tensor_extract_negative_index(%arg0: tensor<3xindex>) -> index {
  %cm1 = arith.constant -1 : index
  // expected-error@+1 {{failed to legalize operation 'tensor.extract' that was explicitly marked illegal}}
  %0 = tensor.extract %arg0[%cm1] : tensor<3xindex>
  return %0 : index
}

// -----

func.func @tensor_dim_unranked(%arg0: tensor<*xf32>) -> index {
  %c0 = arith.constant 0 : index
  // expected-error@+1 {{failed to legalize operation 'tensor.dim' that was explicitly marked illegal}}
  %0 = tensor.dim %arg0, %c0 : tensor<*xf32>
  return %0 : index
}

// -----

func.func @tensor_dim_out_of_bounds(%arg0: tensor<2x3xf32>) -> index {
  %c2 = arith.constant 2 : index
  // expected-error@+1 {{failed to legalize operation 'tensor.dim' that was explicitly marked illegal}}
  %0 = tensor.dim %arg0, %c2 : tensor<2x3xf32>
  return %0 : index
}

// -----

func.func @tensor_dim_negative(%arg0: tensor<2x3xf32>) -> index {
  %cm1 = arith.constant -1 : index
  // expected-error@+1 {{failed to legalize operation 'tensor.dim' that was explicitly marked illegal}}
  %0 = tensor.dim %arg0, %cm1 : tensor<2x3xf32>
  return %0 : index
}

// -----

// CHECK-LABEL: func @tensor_from_elements_empty
func.func @tensor_from_elements_empty() -> tensor<0xindex> {
  %0 = tensor.from_elements : tensor<0xindex>
  return %0 : tensor<0xindex>
  //      CHECK: %[[EMPTY:.*]] = stablehlo.constant dense<> : tensor<0xi32>
  // CHECK-NEXT: %[[OUT:.*]] = builtin.unrealized_conversion_cast %[[EMPTY]] : tensor<0xi32> to tensor<0xindex>
  // CHECK-NEXT: return %[[OUT]] : tensor<0xindex>
}

// -----

// CHECK-LABEL: func @dynamic_broadcast_and_reshape_preserve_attrs
func.func @dynamic_broadcast_and_reshape_preserve_attrs(%arg0: tensor<4xf32>, %arg1: tensor<2xindex>) -> tensor<?x4xf32> {
  %0 = stablehlo.dynamic_broadcast_in_dim %arg0, %arg1, dims = [1] {some.attr = "kept"} : (tensor<4xf32>, tensor<2xindex>) -> tensor<?x4xf32>
  %1 = stablehlo.dynamic_reshape %0, %arg1 {other.attr = 7 : i64} : (tensor<?x4xf32>, tensor<2xindex>) -> tensor<?x4xf32>
  return %1 : tensor<?x4xf32>
  //      CHECK: %[[SHAPE0:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<2xindex> to tensor<2xi32>
  // CHECK-NEXT: %[[BCAST:.*]] = stablehlo.dynamic_broadcast_in_dim %arg0, %[[SHAPE0]], dims = [1] {some.attr = "kept"} : (tensor<4xf32>, tensor<2xi32>) -> tensor<?x4xf32>
  // CHECK-NEXT: %[[SHAPE1:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<2xindex> to tensor<2xi32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.dynamic_reshape %[[BCAST]], %[[SHAPE1]] {other.attr = 7 : i64} : (tensor<?x4xf32>, tensor<2xi32>) -> tensor<?x4xf32>
  // CHECK-NEXT: return %[[RESHAPE]] : tensor<?x4xf32>
}
