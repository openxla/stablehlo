// RUN: stablehlo-translate --interpret -split-input-file %s

func.func @dynamic_slice() {
  %operand = stablehlo.constant dense<[[1, 1, 1],
                                       [1, 1, 1],
                                       [1, 1, 1]]> : tensor<3x3xi64>
  %start_indices0 = stablehlo.constant dense<3> : tensor<i64>
  %start_indices1 = stablehlo.constant dense<3> : tensor<i64>
  %result = "stablehlo.dynamic_slice"(%operand, %start_indices0, %start_indices1) {
    slice_sizes = array<i64: 3, 3>
  } : (tensor<3x3xi64>, tensor<i64>, tensor<i64>) -> tensor<3x3xi64>
  check.expect_eq_const %result, dense<[[1, 1, 1], [1, 1, 1], [1, 1, 1]]> : tensor<3x3xi64>
  func.return
}

// -----

func.func @dynamic_slice_unsigned_start_indices() {
  %operand = stablehlo.constant dense<[0, 1, 2, 3, 4, 5, 6, 7]> : tensor<8xi32>
  %high = stablehlo.constant dense<200> : tensor<ui8>
  %low = stablehlo.constant dense<2> : tensor<ui8>
  %wide = stablehlo.constant dense<9223372036854775808> : tensor<ui64>
  %negative = stablehlo.constant dense<-1> : tensor<i64>
  %0 = stablehlo.dynamic_slice %operand, %high, sizes = [3] : (tensor<8xi32>, tensor<ui8>) -> tensor<3xi32>
  %1 = stablehlo.dynamic_slice %operand, %low, sizes = [3] : (tensor<8xi32>, tensor<ui8>) -> tensor<3xi32>
  %2 = stablehlo.dynamic_slice %operand, %wide, sizes = [3] : (tensor<8xi32>, tensor<ui64>) -> tensor<3xi32>
  %3 = stablehlo.dynamic_slice %operand, %negative, sizes = [3] : (tensor<8xi32>, tensor<i64>) -> tensor<3xi32>
  check.expect_eq_const %0, dense<[5, 6, 7]> : tensor<3xi32>
  check.expect_eq_const %1, dense<[2, 3, 4]> : tensor<3xi32>
  check.expect_eq_const %2, dense<[5, 6, 7]> : tensor<3xi32>
  check.expect_eq_const %3, dense<[0, 1, 2]> : tensor<3xi32>
  func.return
}

// -----

func.func @dynamic_slice_unsigned_start_index_in_bounds() {
  %operand = stablehlo.iota dim = 0 : tensor<256xi32>
  %start = stablehlo.constant dense<200> : tensor<ui8>
  %result = stablehlo.dynamic_slice %operand, %start, sizes = [3] : (tensor<256xi32>, tensor<ui8>) -> tensor<3xi32>
  check.expect_eq_const %result, dense<[200, 201, 202]> : tensor<3xi32>
  func.return
}
