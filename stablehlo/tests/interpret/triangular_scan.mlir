// RUN: stablehlo-translate --interpret %s
// RUN: stablehlo-opt --stablehlo-legalize-composite-to-call %s | stablehlo-translate --interpret

// Prototype a lower-triangular scan with addition as the scan body. The output
// records the carry after each row. The inner loop visits only columns 0..row
// and the loop-carried tensors keep fixed shapes.
func.func private @lower_triangular_sum.impl(%matrix: tensor<3x3xi32>, %init: tensor<i32>) -> tensor<3xi32> {
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %one = stablehlo.constant dense<1> : tensor<i32>
  %rows = stablehlo.constant dense<3> : tensor<i32>
  %init_outputs = stablehlo.constant dense<0> : tensor<3xi32>
  %final_row, %final_carry, %outputs = stablehlo.while(%row = %zero, %carry = %init, %out = %init_outputs) : tensor<i32>, tensor<i32>, tensor<3xi32>
  cond {
    %more_rows = stablehlo.compare LT, %row, %rows : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %more_rows : tensor<i1>
  } do {
    %final_column, %row_carry = stablehlo.while(%column = %zero, %sum = %carry) : tensor<i32>, tensor<i32>
    cond {
      %in_triangle = stablehlo.compare LE, %column, %row : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %in_triangle : tensor<i1>
    } do {
      %slice = stablehlo.dynamic_slice %matrix, %row, %column, sizes = [1, 1] : (tensor<3x3xi32>, tensor<i32>, tensor<i32>) -> tensor<1x1xi32>
      %element = stablehlo.reshape %slice : (tensor<1x1xi32>) -> tensor<i32>
      %next_sum = stablehlo.add %sum, %element : tensor<i32>
      %next_column = stablehlo.add %column, %one : tensor<i32>
      stablehlo.return %next_column, %next_sum : tensor<i32>, tensor<i32>
    }
    %update = stablehlo.reshape %row_carry : (tensor<i32>) -> tensor<1xi32>
    %next_out = stablehlo.dynamic_update_slice %out, %update, %row : (tensor<3xi32>, tensor<1xi32>, tensor<i32>) -> tensor<3xi32>
    %next_row = stablehlo.add %row, %one : tensor<i32>
    stablehlo.return %next_row, %row_carry, %next_out : tensor<i32>, tensor<i32>, tensor<3xi32>
  }
  func.return %outputs : tensor<3xi32>
}

func.func @main() {
  %matrix = stablehlo.constant dense<[[1, 100, 100], [2, 3, 100], [4, 5, 6]]> : tensor<3x3xi32>
  %init = stablehlo.constant dense<7> : tensor<i32>
  %out = stablehlo.composite "stablehlo.lower_triangular_sum" %matrix, %init {
    decomposition = @lower_triangular_sum.impl
  } : (tensor<3x3xi32>, tensor<i32>) -> tensor<3xi32>
  check.expect_eq_const %out, dense<[8, 13, 28]> : tensor<3xi32>
  func.return
}
