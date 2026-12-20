// RUN: stablehlo-opt %s --stablehlo-refine-shapes --split-input-file --verify-diagnostics | FileCheck %s
// RUN: stablehlo-opt %s --stablehlo-refine-shapes --stablehlo-refine-shapes --split-input-file --verify-diagnostics | FileCheck %s

// CHECK-LABEL: module @operand_types
module @operand_types {
  // CHECK: func.func @main(%[[ARG:.*]]: tensor<4xf32>) -> tensor<4xf32>
  func.func @main(%arg0: tensor<4xf32>) -> tensor<?xf32> {
    %0 = stablehlo.bitcast_convert %arg0 : (tensor<4xf32>) -> tensor<?xf32>
    // CHECK: %[[BC:.*]] = stablehlo.bitcast_convert %[[ARG]] : (tensor<4xf32>) -> tensor<4xf32>
    // CHECK: stablehlo.composite "test.identity" %[[BC]] {composite_attributes = {tag = "keep"}, decomposition = @identity, version = 7 : i32} : (tensor<4xf32>) -> tensor<4xf32>
    %1 = stablehlo.composite "test.identity" %0 {composite_attributes = {tag = "keep"}, decomposition = @identity, version = 7 : i32} : (tensor<?xf32>) -> tensor<?xf32>
    return %1 : tensor<?xf32>
  }
  // CHECK: func.func private @identity(%[[ARG:.*]]: tensor<4xf32>) -> tensor<4xf32>
  // CHECK: return %[[ARG]] : tensor<4xf32>
  func.func private @identity(%arg0: tensor<?xf32>) -> tensor<?xf32> {
    return %arg0 : tensor<?xf32>
  }
}

// -----

// CHECK-LABEL: module @shared_decomposition
module @shared_decomposition {
  // CHECK: func.func @main() -> (tensor<4xi32>, tensor<8xi32>, tensor<4xi32>)
  func.func @main() -> (tensor<?xi32>, tensor<?xi32>, tensor<?xi32>) {
    %c4 = stablehlo.constant dense<4> : tensor<i32>
    %c8 = stablehlo.constant dense<8> : tensor<i32>
    // CHECK: stablehlo.composite "test.iota" {{.*}} {decomposition = @[[FOUR:[a-zA-Z0-9_.]+]]} : (tensor<i32>) -> tensor<4xi32>
    %0 = stablehlo.composite "test.iota" %c4 {decomposition = @iota} : (tensor<i32>) -> tensor<?xi32>
    // CHECK: stablehlo.composite "test.iota" {{.*}} {decomposition = @[[EIGHT:[a-zA-Z0-9_.]+]]} : (tensor<i32>) -> tensor<8xi32>
    %1 = stablehlo.composite "test.iota" %c8 {decomposition = @iota} : (tensor<i32>) -> tensor<?xi32>
    // Reuse the specialization for the same shape constant.
    // CHECK: stablehlo.composite "test.iota" {{.*}} {decomposition = @[[FOUR]]} : (tensor<i32>) -> tensor<4xi32>
    %2 = stablehlo.composite "test.iota" %c4 {decomposition = @iota} : (tensor<i32>) -> tensor<?xi32>
    return %0, %1, %2 : tensor<?xi32>, tensor<?xi32>, tensor<?xi32>
  }
  func.func private @iota(%arg0: tensor<i32>) -> tensor<?xi32> {
    %shape = stablehlo.reshape %arg0 : (tensor<i32>) -> tensor<1xi32>
    %0 = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xi32>
    return %0 : tensor<?xi32>
  }
  // CHECK-DAG: func.func private @[[FOUR]](%{{.*}}: tensor<i32>) -> tensor<4xi32>
  // CHECK-DAG: func.func private @[[EIGHT]](%{{.*}}: tensor<i32>) -> tensor<8xi32>
}

// -----

// CHECK-LABEL: module @shared_operand_types
module @shared_operand_types {
  // CHECK: func.func @main({{.*}}) -> (tensor<4xf32>, tensor<8xf32>)
  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<8xf32>) -> (tensor<?xf32>, tensor<?xf32>) {
    %0 = stablehlo.bitcast_convert %arg0 : (tensor<4xf32>) -> tensor<?xf32>
    %1 = stablehlo.bitcast_convert %arg1 : (tensor<8xf32>) -> tensor<?xf32>
    // CHECK: stablehlo.composite "test.identity" {{.*}} {decomposition = @[[FOUR:[a-zA-Z0-9_.]+]]} : (tensor<4xf32>) -> tensor<4xf32>
    %2 = stablehlo.composite "test.identity" %0 {decomposition = @identity} : (tensor<?xf32>) -> tensor<?xf32>
    // CHECK: stablehlo.composite "test.identity" {{.*}} {decomposition = @[[EIGHT:[a-zA-Z0-9_.]+]]} : (tensor<8xf32>) -> tensor<8xf32>
    %3 = stablehlo.composite "test.identity" %1 {decomposition = @identity} : (tensor<?xf32>) -> tensor<?xf32>
    return %2, %3 : tensor<?xf32>, tensor<?xf32>
  }
  // CHECK-DAG: func.func private @[[FOUR]](%{{.*}}: tensor<4xf32>) -> tensor<4xf32>
  // CHECK-DAG: func.func private @[[EIGHT]](%{{.*}}: tensor<8xf32>) -> tensor<8xf32>
  func.func private @identity(%arg0: tensor<?xf32>) -> tensor<?xf32> {
    return %arg0 : tensor<?xf32>
  }
}

// -----

// CHECK-LABEL: module @shared_with_call
module @shared_with_call {
  // CHECK: func.func @main() -> (tensor<4xi32>, tensor<8xi32>)
  func.func @main() -> (tensor<?xi32>, tensor<?xi32>) {
    %c4 = stablehlo.constant dense<4> : tensor<i32>
    %c8 = stablehlo.constant dense<8> : tensor<i32>
    // CHECK: stablehlo.composite "test.iota" {{.*}} {decomposition = @[[IMPL:[a-zA-Z0-9_.]+]]} : (tensor<i32>) -> tensor<4xi32>
    %0 = stablehlo.composite "test.iota" %c4 {decomposition = @iota} : (tensor<i32>) -> tensor<?xi32>
    // CHECK: call @iota() : () -> tensor<8xi32>
    %1 = call @iota(%c8) : (tensor<i32>) -> tensor<?xi32>
    return %0, %1 : tensor<?xi32>, tensor<?xi32>
  }
  // CHECK: func.func private @iota() -> tensor<8xi32>
  func.func private @iota(%arg0: tensor<i32>) -> tensor<?xi32> {
    %shape = stablehlo.reshape %arg0 : (tensor<i32>) -> tensor<1xi32>
    %0 = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xi32>
    return %0 : tensor<?xi32>
  }
  // CHECK: func.func private @[[IMPL]](%{{.*}}: tensor<i32>) -> tensor<4xi32>
}

// -----

// CHECK-LABEL: module @call_before_composite
module @call_before_composite {
  // CHECK: func.func @main() -> (tensor<8xi32>, tensor<4xi32>)
  func.func @main() -> (tensor<?xi32>, tensor<?xi32>) {
    %c4 = stablehlo.constant dense<4> : tensor<i32>
    %c8 = stablehlo.constant dense<8> : tensor<i32>
    // CHECK: call @iota() : () -> tensor<8xi32>
    %0 = call @iota(%c8) : (tensor<i32>) -> tensor<?xi32>
    // CHECK: stablehlo.composite "test.iota" {{.*}} {decomposition = @[[IMPL:[a-zA-Z0-9_.]+]]} : (tensor<i32>) -> tensor<4xi32>
    %1 = stablehlo.composite "test.iota" %c4 {decomposition = @iota} : (tensor<i32>) -> tensor<?xi32>
    return %0, %1 : tensor<?xi32>, tensor<?xi32>
  }
  // CHECK: func.func private @iota() -> tensor<8xi32>
  func.func private @iota(%arg0: tensor<i32>) -> tensor<?xi32> {
    %shape = stablehlo.reshape %arg0 : (tensor<i32>) -> tensor<1xi32>
    %0 = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xi32>
    return %0 : tensor<?xi32>
  }
  // CHECK: func.func private @[[IMPL]](%{{.*}}: tensor<i32>) -> tensor<4xi32>
}

// -----

// Folding the call removes its symbol use and drops the argument from
// @identity. The composite still needs the original one-argument body.
// CHECK-LABEL: module @folded_call_before_composite
module @folded_call_before_composite {
  func.func @main() -> (tensor<i32>, tensor<i32>) {
    %c8 = stablehlo.constant dense<8> : tensor<i32>
    %c4 = stablehlo.constant dense<4> : tensor<i32>
    // CHECK-NOT: call @identity
    %0 = call @identity(%c8) : (tensor<i32>) -> tensor<i32>
    // CHECK: stablehlo.composite "test.identity" {{.*}} {decomposition = @[[IMPL:[a-zA-Z0-9_.]+]]} : (tensor<i32>) -> tensor<i32>
    %1 = stablehlo.composite "test.identity" %c4 {decomposition = @identity} : (tensor<i32>) -> tensor<i32>
    return %0, %1 : tensor<i32>, tensor<i32>
  }
  // CHECK: func.func private @identity() -> tensor<i32>
  // CHECK: stablehlo.constant dense<8> : tensor<i32>
  func.func private @identity(%dim: tensor<i32>) -> tensor<i32> {
    return %dim : tensor<i32>
  }
  // CHECK: func.func private @[[IMPL]](%{{.*}}: tensor<i32>) -> tensor<i32>
  // CHECK: %[[FOUR:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // CHECK: return %[[FOUR]] : tensor<i32>
}

// -----

// CHECK-LABEL: module @nested_multiple_results
module @nested_multiple_results {
  // CHECK: func.func @main(%{{.*}}: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
  func.func @main(%arg0: tensor<4xf32>) -> (tensor<?xf32>, tensor<?xf32>) {
    %0 = stablehlo.bitcast_convert %arg0 : (tensor<4xf32>) -> tensor<?xf32>
    // CHECK: stablehlo.composite "test.outer" {{.*}} : (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
    %1:2 = stablehlo.composite "test.outer" %0 {decomposition = @outer} : (tensor<?xf32>) -> (tensor<?xf32>, tensor<?xf32>)
    return %1#0, %1#1 : tensor<?xf32>, tensor<?xf32>
  }
  // CHECK: func.func private @outer(%{{.*}}: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
  func.func private @outer(%arg0: tensor<?xf32>) -> (tensor<?xf32>, tensor<?xf32>) {
    // CHECK: call @inner({{.*}}) : (tensor<4xf32>) -> tensor<4xf32>
    %0 = call @inner(%arg0) : (tensor<?xf32>) -> tensor<?xf32>
    // CHECK: stablehlo.composite "test.inner" {{.*}} : (tensor<4xf32>) -> tensor<4xf32>
    %1 = stablehlo.composite "test.inner" %arg0 {decomposition = @identity} : (tensor<?xf32>) -> tensor<?xf32>
    return %0, %1 : tensor<?xf32>, tensor<?xf32>
  }
  func.func private @inner(%arg0: tensor<?xf32>) -> tensor<?xf32> {
    return %arg0 : tensor<?xf32>
  }
  func.func private @identity(%arg0: tensor<?xf32>) -> tensor<?xf32> {
    return %arg0 : tensor<?xf32>
  }
}

// -----

// CHECK-LABEL: module @token_and_dimension
module @token_and_dimension {
  // CHECK: func.func @main() -> (!stablehlo.token, tensor<4xf32>)
  func.func @main() -> (!stablehlo.token, tensor<?xf32>) {
    %token = stablehlo.create_token : !stablehlo.token
    %dim = stablehlo.constant dense<4> : tensor<i32>
    // CHECK: stablehlo.composite "test.token_iota" {{.*}} : (!stablehlo.token, tensor<i32>) -> (!stablehlo.token, tensor<4xf32>)
    %0:2 = stablehlo.composite "test.token_iota" %token, %dim {decomposition = @iota} : (!stablehlo.token, tensor<i32>) -> (!stablehlo.token, tensor<?xf32>)
    return %0#0, %0#1 : !stablehlo.token, tensor<?xf32>
  }
  // CHECK: func.func private @iota(%{{.*}}: !stablehlo.token, %{{.*}}: tensor<i32>) -> (!stablehlo.token, tensor<4xf32>)
  func.func private @iota(%arg0: !stablehlo.token, %arg1: tensor<i32>) -> (!stablehlo.token, tensor<?xf32>) {
    %shape = stablehlo.reshape %arg1 : (tensor<i32>) -> tensor<1xi32>
    %0 = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
    return %arg0, %0 : !stablehlo.token, tensor<?xf32>
  }
}

// -----

// CHECK-LABEL: module @runtime_dimension
module @runtime_dimension {
  // CHECK: func.func @main(%[[DIM:.*]]: tensor<i32>) -> tensor<?xf32>
  func.func @main(%arg0: tensor<i32>) -> tensor<?xf32> {
    // CHECK: stablehlo.composite "test.iota" %[[DIM]] {decomposition = @iota} : (tensor<i32>) -> tensor<?xf32>
    %0 = stablehlo.composite "test.iota" %arg0 {decomposition = @iota} : (tensor<i32>) -> tensor<?xf32>
    return %0 : tensor<?xf32>
  }
  // CHECK: func.func private @iota(%{{.*}}: tensor<i32>) -> tensor<?xf32>
  func.func private @iota(%arg0: tensor<i32>) -> tensor<?xf32> {
    %shape = stablehlo.reshape %arg0 : (tensor<i32>) -> tensor<1xi32>
    %0 = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
    return %0 : tensor<?xf32>
  }
}

// -----

// Both dimensions stay dynamic. Neither pass should clone @iota.
// CHECK-LABEL: module @shared_runtime_dimension
module @shared_runtime_dimension {
  func.func @main(%a: tensor<i32>, %b: tensor<i32>) -> (tensor<?xf32>, tensor<?xf32>) {
    // CHECK-COUNT-2: stablehlo.composite "test.iota" {{.*}} {decomposition = @iota} : (tensor<i32>) -> tensor<?xf32>
    %0 = stablehlo.composite "test.iota" %a {decomposition = @iota} : (tensor<i32>) -> tensor<?xf32>
    %1 = stablehlo.composite "test.iota" %b {decomposition = @iota} : (tensor<i32>) -> tensor<?xf32>
    return %0, %1 : tensor<?xf32>, tensor<?xf32>
  }
  func.func private @iota(%dim: tensor<i32>) -> tensor<?xf32> {
    %shape = stablehlo.reshape %dim : (tensor<i32>) -> tensor<1xi32>
    %0 = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
    return %0 : tensor<?xf32>
  }
  // CHECK-NOT: @iota.refined
}

// -----

// CHECK-LABEL: module @static_result
module @static_result {
  func.func @main() -> tensor<f32> {
    %dim = stablehlo.constant dense<4> : tensor<i32>
    %0 = stablehlo.composite "test.sum" %dim {decomposition = @sum} : (tensor<i32>) -> tensor<f32>
    return %0 : tensor<f32>
  }
  // CHECK: func.func private @sum(
  // CHECK: stablehlo.reduce{{.*}} (tensor<4xf32>, tensor<f32>) -> tensor<f32>
  func.func private @sum(%dim: tensor<i32>) -> tensor<f32> {
    %shape = stablehlo.reshape %dim : (tensor<i32>) -> tensor<1xi32>
    %0 = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %1 = stablehlo.reduce(%0 init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<?xf32>, tensor<f32>) -> tensor<f32>
    return %1 : tensor<f32>
  }
}

// -----

// CHECK-LABEL: module @static_result_shared_with_call
module @static_result_shared_with_call {
  func.func @main(%arg: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
    %dim = stablehlo.constant dense<4> : tensor<i32>
    // CHECK: stablehlo.composite "test.identity" {{.*}} {decomposition = @[[IMPL:[a-zA-Z0-9_.]+]]} : (tensor<i32>, tensor<f32>) -> tensor<f32>
    %0 = stablehlo.composite "test.identity" %dim, %arg {decomposition = @identity} : (tensor<i32>, tensor<f32>) -> tensor<f32>
    // CHECK: call @identity({{.*}}) : (tensor<f32>) -> tensor<f32>
    %1 = call @identity(%dim, %arg) : (tensor<i32>, tensor<f32>) -> tensor<f32>
    return %0, %1 : tensor<f32>, tensor<f32>
  }
  func.func private @identity(%dim: tensor<i32>, %arg: tensor<f32>) -> tensor<f32> {
    return %arg : tensor<f32>
  }
  // CHECK: func.func private @[[IMPL]](%{{.*}}: tensor<i32>, %{{.*}}: tensor<f32>) -> tensor<f32>
}

// -----

// Each inner decomposition starts with a single use. Specializing the outer
// composite visits it first with a dynamic type, then with a tighter type
// and a newly folded dimension constant.
// CHECK-LABEL: module @progressive_refinement
// CHECK: func.func @main({{.*}}) -> (tensor<?xf32>, tensor<?xi32>, tensor<4xf32>, tensor<4xi32>)
module @progressive_refinement {
  func.func @main(%dynamic: tensor<?xf32>, %static: tensor<4xf32>) -> (tensor<?xf32>, tensor<?xi32>, tensor<?xf32>, tensor<?xi32>) {
    %0 = stablehlo.bitcast_convert %static : (tensor<4xf32>) -> tensor<?xf32>
    %1:2 = stablehlo.composite "test.outer" %dynamic {decomposition = @outer} : (tensor<?xf32>) -> (tensor<?xf32>, tensor<?xi32>)
    %2:2 = stablehlo.composite "test.outer" %0 {decomposition = @outer} : (tensor<?xf32>) -> (tensor<?xf32>, tensor<?xi32>)
    return %1#0, %1#1, %2#0, %2#1 : tensor<?xf32>, tensor<?xi32>, tensor<?xf32>, tensor<?xi32>
  }
  func.func private @outer(%arg: tensor<?xf32>) -> (tensor<?xf32>, tensor<?xi32>) {
    %1 = stablehlo.composite "test.identity" %arg {decomposition = @identity} : (tensor<?xf32>) -> tensor<?xf32>
    %dim = stablehlo.get_dimension_size %arg, dim = 0 : (tensor<?xf32>) -> tensor<i32>
    %2 = stablehlo.composite "test.iota" %dim {decomposition = @iota} : (tensor<i32>) -> tensor<?xi32>
    return %1, %2 : tensor<?xf32>, tensor<?xi32>
  }
  func.func private @identity(%arg: tensor<?xf32>) -> tensor<?xf32> {
    return %arg : tensor<?xf32>
  }
  func.func private @iota(%dim: tensor<i32>) -> tensor<?xi32> {
    %shape = stablehlo.reshape %dim : (tensor<i32>) -> tensor<1xi32>
    %0 = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xi32>
    return %0 : tensor<?xi32>
  }
}

// -----

// CHECK-LABEL: module @unsupported_user
module @unsupported_user {
  func.func @main() -> index {
    %dim = stablehlo.constant dense<4> : tensor<i32>
    // CHECK: stablehlo.composite "test.iota" {{.*}} {decomposition = @iota} : (tensor<i32>) -> tensor<?xi32>
    %0 = stablehlo.composite "test.iota" %dim {decomposition = @iota} : (tensor<i32>) -> tensor<?xi32>
    %c0 = arith.constant 0 : index
    %1 = tensor.dim %0, %c0 : tensor<?xi32>
    return %1 : index
  }
  // CHECK: func.func private @iota(%{{.*}}: tensor<i32>) -> tensor<?xi32>
  func.func private @iota(%dim: tensor<i32>) -> tensor<?xi32> {
    %shape = stablehlo.reshape %dim : (tensor<i32>) -> tensor<1xi32>
    %0 = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xi32>
    return %0 : tensor<?xi32>
  }
  // CHECK-NOT: @iota.refined
}

// -----

// The unsupported cast consumes a tuple with a dynamic tensor nested inside.
// CHECK-LABEL: module @unsupported_tuple_user
module @unsupported_tuple_user {
  func.func @main() -> index {
    %dim = stablehlo.constant dense<4> : tensor<i32>
    // CHECK: stablehlo.composite "test.nested" {{.*}} {decomposition = @nested} : (tensor<i32>) -> tuple<tuple<tensor<?xi32>>>
    %0 = stablehlo.composite "test.nested" %dim {decomposition = @nested} : (tensor<i32>) -> tuple<tuple<tensor<?xi32>>>
    %1 = builtin.unrealized_conversion_cast %0 : tuple<tuple<tensor<?xi32>>> to tensor<?xi32>
    %c0 = arith.constant 0 : index
    %2 = tensor.dim %1, %c0 : tensor<?xi32>
    return %2 : index
  }
  // CHECK: func.func private @nested(%[[DIM:.*]]: tensor<i32>) -> tuple<tuple<tensor<?xi32>>>
  // CHECK: stablehlo.reshape %[[DIM]]
  func.func private @nested(%dim: tensor<i32>) -> tuple<tuple<tensor<?xi32>>> {
    %shape = stablehlo.reshape %dim : (tensor<i32>) -> tensor<1xi32>
    %0 = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xi32>
    %1 = stablehlo.tuple %0 : tuple<tensor<?xi32>>
    %2 = stablehlo.tuple %1 : tuple<tuple<tensor<?xi32>>>
    return %2 : tuple<tuple<tensor<?xi32>>>
  }
  // CHECK-NOT: @nested.refined
}
