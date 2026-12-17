// RUN: stablehlo-translate --interpret -split-input-file %s

func.func @uniform_quantize() {
  %operand = stablehlo.constant dense<[4.0, 15.0]> : tensor<2xf32>
  %result = "stablehlo.uniform_quantize"(%operand) : (tensor<2xf32>) -> tensor<2x!quant.uniform<i8:f32:0, {0.1:-30,0.5:-20}>>
  %bitcast_result = "stablehlo.bitcast_convert"(%result) : (tensor<2x!quant.uniform<i8:f32:0, {0.1:-30,0.5:-20}>>) ->  tensor<2xi8>
  check.expect_eq_const %bitcast_result, dense<[10, 10]> : tensor<2xi8>
  func.return
}

// -----

func.func @uniform_quantize() {
  %operand = stablehlo.constant dense<[10, 10]> : tensor<2xi8>
  %bitcast_operand = "stablehlo.bitcast_convert"(%operand) : (tensor<2xi8>) ->  tensor<2x!quant.uniform<i8:f32:0, {0.1:-30,0.5:-20}>>
  %result = "stablehlo.uniform_quantize"(%bitcast_operand) : (tensor<2x!quant.uniform<i8:f32:0, {0.1:-30,0.5:-20}>>) -> tensor<2x!quant.uniform<i8:f32:0, {0.1:-20,0.2:-30}>>
  %bitcast_result = "stablehlo.bitcast_convert"(%result) : (tensor<2x!quant.uniform<i8:f32:0, {0.1:-20,0.2:-30}>>) ->  tensor<2xi8>
  check.expect_eq_const %bitcast_result, dense<[20, 45]> : tensor<2xi8>
  func.return
}

// -----

func.func @uniform_dequantize() {
  %operand = stablehlo.constant dense<[10, 10]> : tensor<2xi8>
  %bitcast_operand = "stablehlo.bitcast_convert"(%operand) : (tensor<2xi8>) ->  tensor<2x!quant.uniform<i8:f32:0, {0.1:-30,0.5:-20}>>
  %result = "stablehlo.uniform_dequantize"(%bitcast_operand) : (tensor<2x!quant.uniform<i8:f32:0, {0.1:-30,0.5:-20}>>) -> tensor<2xf32>
  check.expect_almost_eq_const %result, dense<[4.0, 15.0]> : tensor<2xf32>
  func.return
}

// -----

func.func @uniform_dequantize_f16() {
  %storage = stablehlo.constant dense<2> : tensor<i8>
  %operand = stablehlo.bitcast_convert %storage : (tensor<i8>) -> tensor<!quant.uniform<i8:f16, 0.5:0>>
  %result = stablehlo.uniform_dequantize %operand : (tensor<!quant.uniform<i8:f16, 0.5:0>>) -> tensor<f16>
  check.expect_eq_const %result, dense<1.0> : tensor<f16>
  func.return
}

// -----

func.func @uniform_dequantize_bf16() {
  %storage = stablehlo.constant dense<2> : tensor<i8>
  %operand = stablehlo.bitcast_convert %storage : (tensor<i8>) -> tensor<!quant.uniform<i8:bf16, 0.5:0>>
  %result = stablehlo.uniform_dequantize %operand : (tensor<!quant.uniform<i8:bf16, 0.5:0>>) -> tensor<bf16>
  check.expect_eq_const %result, dense<1.0> : tensor<bf16>
  func.return
}

// -----

func.func @uniform_dequantize_f64() {
  %storage = stablehlo.constant dense<1> : tensor<i8>
  %operand = stablehlo.bitcast_convert %storage : (tensor<i8>) -> tensor<!quant.uniform<i8:f64, 1.0000000000000002:0>>
  %result = stablehlo.uniform_dequantize %operand : (tensor<!quant.uniform<i8:f64, 1.0000000000000002:0>>) -> tensor<f64>
  check.expect_eq_const %result, dense<1.0000000000000002> : tensor<f64>
  func.return
}

// -----

func.func @uniform_dequantize_per_axis_f16() {
  %storage = stablehlo.constant dense<[[3, 3], [5, 7]]> : tensor<2x2xi8>
  %operand = stablehlo.bitcast_convert %storage : (tensor<2x2xi8>) -> tensor<2x2x!quant.uniform<i8:f16:1, {0.5:1, 0.25:-1}>>
  %result = stablehlo.uniform_dequantize %operand : (tensor<2x2x!quant.uniform<i8:f16:1, {0.5:1, 0.25:-1}>>) -> tensor<2x2xf16>
  check.expect_eq_const %result, dense<[[1.0, 1.0], [2.0, 2.0]]> : tensor<2x2xf16>
  func.return
}

// -----

func.func @uniform_dequantize_per_axis_bf16() {
  %storage = stablehlo.constant dense<[[3, 3], [5, 7]]> : tensor<2x2xi8>
  %operand = stablehlo.bitcast_convert %storage : (tensor<2x2xi8>) -> tensor<2x2x!quant.uniform<i8:bf16:1, {0.5:1, 0.25:-1}>>
  %result = stablehlo.uniform_dequantize %operand : (tensor<2x2x!quant.uniform<i8:bf16:1, {0.5:1, 0.25:-1}>>) -> tensor<2x2xbf16>
  check.expect_eq_const %result, dense<[[1.0, 1.0], [2.0, 2.0]]> : tensor<2x2xbf16>
  func.return
}

// -----

func.func @uniform_dequantize_per_axis_f64() {
  %storage = stablehlo.constant dense<[[3, 3], [5, 7]]> : tensor<2x2xi8>
  %operand = stablehlo.bitcast_convert %storage : (tensor<2x2xi8>) -> tensor<2x2x!quant.uniform<i8:f64:1, {0.5000000000000001:1, 0.25:-1}>>
  %result = stablehlo.uniform_dequantize %operand : (tensor<2x2x!quant.uniform<i8:f64:1, {0.5000000000000001:1, 0.25:-1}>>) -> tensor<2x2xf64>
  check.expect_eq_const %result, dense<[[1.0000000000000002, 1.0], [2.0000000000000004, 2.0]]> : tensor<2x2xf64>
  func.return
}


// -----

func.func @uniform_qdq() {
  %operand = stablehlo.constant dense<[4.0, 15.0]> : tensor<2xf32>
  %quantize = "stablehlo.uniform_quantize"(%operand) : (tensor<2xf32>) -> tensor<2x!quant.uniform<i8:f32:0, {0.1:-30,0.5:-20}>>
  %result = "stablehlo.uniform_dequantize"(%quantize) : (tensor<2x!quant.uniform<i8:f32:0, {0.1:-30,0.5:-20}>>) -> tensor<2xf32>
  check.expect_almost_eq_const %result, dense<[4.0, 15.0]> : tensor<2xf32>
  func.return
}

// -----

func.func @quantized_add() {
  %operand1 = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
  %operand2 = stablehlo.constant dense<[3.0, 4.0]> : tensor<2xf32>
  %q_operand1 = "stablehlo.uniform_quantize"(%operand1) : (tensor<2xf32>) -> tensor<2x!quant.uniform<i8:f32, 0.1:-30>>
  %q_operand2 = "stablehlo.uniform_quantize"(%operand2) : (tensor<2xf32>) -> tensor<2x!quant.uniform<i8:f32, 0.5:-20>>
  %result = "stablehlo.add"(%q_operand1, %q_operand2) : (tensor<2x!quant.uniform<i8:f32, 0.1:-30>>, tensor<2x!quant.uniform<i8:f32, 0.5:-20>>) -> tensor<2x!quant.uniform<i8:f32, 0.5:-20>>
  %bitcast_result = "stablehlo.bitcast_convert"(%result) : (tensor<2x!quant.uniform<i8:f32, 0.5:-20>>) ->  tensor<2xi8>
  check.expect_eq_const %bitcast_result, dense<[-12, -8]> : tensor<2xi8>
  func.return
}

// -----

func.func @unsigned_u8_u4_quantize_dequantize_max_and_dot() {
  %in = stablehlo.constant dense<[100.0, -200.0]> : tensor<2xf32>
  %q = stablehlo.uniform_quantize %in : (tensor<2xf32>) -> tensor<2x!quant.uniform<u8:f32, 1.0:128>>
  %q_bits = stablehlo.bitcast_convert %q : (tensor<2x!quant.uniform<u8:f32, 1.0:128>>) -> tensor<2xui8>
  check.expect_eq_const %q_bits, dense<[228, 0]> : tensor<2xui8>

  %s200 = stablehlo.constant dense<[200]> : tensor<1xui8>
  %s100 = stablehlo.constant dense<[100]> : tensor<1xui8>
  %q200 = stablehlo.bitcast_convert %s200 : (tensor<1xui8>) -> tensor<1x!quant.uniform<u8:f32, 1.0:128>>
  %q100 = stablehlo.bitcast_convert %s100 : (tensor<1xui8>) -> tensor<1x!quant.uniform<u8:f32, 1.0:128>>
  %dq = stablehlo.uniform_dequantize %q200 : (tensor<1x!quant.uniform<u8:f32, 1.0:128>>) -> tensor<1xf32>
  check.expect_eq_const %dq, dense<[72.0]> : tensor<1xf32>

  %mx = stablehlo.maximum %q100, %q200 : tensor<1x!quant.uniform<u8:f32, 1.0:128>>
  %mx_bits = stablehlo.bitcast_convert %mx : (tensor<1x!quant.uniform<u8:f32, 1.0:128>>) -> tensor<1xui8>
  check.expect_eq_const %mx_bits, dense<[200]> : tensor<1xui8>

  %u4_raw = stablehlo.constant dense<[12]> : tensor<1xui4>
  %u4_q = stablehlo.bitcast_convert %u4_raw : (tensor<1xui4>) -> tensor<1x!quant.uniform<u4:f32, 0.5:8>>
  %u4_dq = stablehlo.uniform_dequantize %u4_q : (tensor<1x!quant.uniform<u4:f32, 0.5:8>>) -> tensor<1xf32>
  check.expect_eq_const %u4_dq, dense<[2.0]> : tensor<1xf32>

  %m = stablehlo.constant dense<[[200]]> : tensor<1x1xui8>
  %qm = stablehlo.bitcast_convert %m : (tensor<1x1xui8>) -> tensor<1x1x!quant.uniform<u8:f32, 1.0:0>>
  %dg = stablehlo.dot_general %qm, %qm, contracting_dims = [1] x [0]
      : (tensor<1x1x!quant.uniform<u8:f32, 1.0:0>>, tensor<1x1x!quant.uniform<u8:f32, 1.0:0>>)
      -> tensor<1x1x!quant.uniform<i32:f32, 1.0:0>>
  %dg_bits = stablehlo.bitcast_convert %dg : (tensor<1x1x!quant.uniform<i32:f32, 1.0:0>>) -> tensor<1x1xi32>
  check.expect_eq_const %dg_bits, dense<[[40000]]> : tensor<1x1xi32>
  func.return
}

// -----

func.func @unsigned_u32_and_subrange_i32() {
  %raw = stablehlo.constant dense<[3000000000, 100]> : tensor<2xui32>
  %q = stablehlo.bitcast_convert %raw : (tensor<2xui32>) -> tensor<2x!quant.uniform<u32:f64, 0.5:2500000000>>
  %dq = stablehlo.uniform_dequantize %q : (tensor<2x!quant.uniform<u32:f64, 0.5:2500000000>>) -> tensor<2xf64>
  check.expect_eq_const %dq, dense<[250000000.0, -1249999950.0]> : tensor<2xf64>

  %a_raw = stablehlo.constant dense<[2000000000, 3000000000]> : tensor<2xui32>
  %b_raw = stablehlo.constant dense<[2000000000, 2000000000]> : tensor<2xui32>
  %qa = stablehlo.bitcast_convert %a_raw : (tensor<2xui32>) -> tensor<2x!quant.uniform<u32:f32, 1.0:0>>
  %qb = stablehlo.bitcast_convert %b_raw : (tensor<2xui32>) -> tensor<2x!quant.uniform<u32:f32, 1.0:0>>
  %qsum = stablehlo.add %qa, %qb : tensor<2x!quant.uniform<u32:f32, 1.0:0>>
  %sum_bits = stablehlo.bitcast_convert %qsum : (tensor<2x!quant.uniform<u32:f32, 1.0:0>>) -> tensor<2xui32>
  check.expect_eq_const %sum_bits, dense<[4000000000, 4294967295]> : tensor<2xui32>

  %sa = stablehlo.constant dense<[80, 75]> : tensor<2xi32>
  %sb = stablehlo.constant dense<[70, -80]> : tensor<2xi32>
  %qsa = stablehlo.bitcast_convert %sa : (tensor<2xi32>) -> tensor<2x!quant.uniform<i32<-100:100>:f32, 2.0:0>>
  %qsb = stablehlo.bitcast_convert %sb : (tensor<2xi32>) -> tensor<2x!quant.uniform<i32<-100:100>:f32, 1.0:0>>
  %sadd = stablehlo.add %qsa, %qsb
      : (tensor<2x!quant.uniform<i32<-100:100>:f32, 2.0:0>>, tensor<2x!quant.uniform<i32<-100:100>:f32, 1.0:0>>)
      -> tensor<2x!quant.uniform<i32<-100:100>:f32, 1.0:0>>
  %sadd_bits = stablehlo.bitcast_convert %sadd : (tensor<2x!quant.uniform<i32<-100:100>:f32, 1.0:0>>) -> tensor<2xi32>
  check.expect_eq_const %sadd_bits, dense<[100, 70]> : tensor<2xi32>

  %sreq = stablehlo.uniform_quantize %qsa
      : (tensor<2x!quant.uniform<i32<-100:100>:f32, 2.0:0>>)
      -> tensor<2x!quant.uniform<i32<-100:100>:f32, 1.0:0>>
  %sreq_bits = stablehlo.bitcast_convert %sreq : (tensor<2x!quant.uniform<i32<-100:100>:f32, 1.0:0>>) -> tensor<2xi32>
  check.expect_eq_const %sreq_bits, dense<[100, 100]> : tensor<2xi32>
  func.return
}

// -----

func.func @non_f32_uniform_quantize_and_hybrid() {
  %f16_in = stablehlo.constant dense<[1000.0]> : tensor<1xf16>
  %qf16 = stablehlo.uniform_quantize %f16_in : (tensor<1xf16>) -> tensor<1x!quant.uniform<u16:f16, 0.02:10000>>
  %qf16_bits = stablehlo.bitcast_convert %qf16 : (tensor<1x!quant.uniform<u16:f16, 0.02:10000>>) -> tensor<1xui16>
  check.expect_eq_const %qf16_bits, dense<[60000]> : tensor<1xui16>

  %bf16_in = stablehlo.constant dense<[1.5, -1.0]> : tensor<2xbf16>
  %qbf16 = stablehlo.uniform_quantize %bf16_in : (tensor<2xbf16>) -> tensor<2x!quant.uniform<i8:bf16, 0.5:2>>
  %qbf16_bits = stablehlo.bitcast_convert %qbf16 : (tensor<2x!quant.uniform<i8:bf16, 0.5:2>>) -> tensor<2xi8>
  check.expect_eq_const %qbf16_bits, dense<[5, 0]> : tensor<2xi8>

  %f64_in = stablehlo.constant dense<[100000001.0]> : tensor<1xf64>
  %qf64 = stablehlo.uniform_quantize %f64_in : (tensor<1xf64>) -> tensor<1x!quant.uniform<i32:f64, 1.0:0>>
  %qf64_bits = stablehlo.bitcast_convert %qf64 : (tensor<1x!quant.uniform<i32:f64, 1.0:0>>) -> tensor<1xi32>
  check.expect_eq_const %qf64_bits, dense<[100000001]> : tensor<1xi32>

  // Asymmetric i16:bf16 (257 - 256 = 1), i16:f16 (2049 - 2048 = 1), i32:f16 (zp=70000 > f16 max), and i32:f64 (1 + 2^-52).
  %lhs_bf16 = stablehlo.constant dense<1.0> : tensor<1x1x1x1xbf16>
  %w_bf16_raw = stablehlo.constant dense<257> : tensor<1x1x1x1xi16>
  %w_bf16 = stablehlo.bitcast_convert %w_bf16_raw : (tensor<1x1x1x1xi16>) -> tensor<1x1x1x1x!quant.uniform<i16:bf16, 0.5:256>>
  %out_bf16 = stablehlo.convolution(%lhs_bf16, %w_bf16) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
      window = {stride = [1, 1], pad = [[0, 0], [0, 0]]}
      {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
      : (tensor<1x1x1x1xbf16>, tensor<1x1x1x1x!quant.uniform<i16:bf16, 0.5:256>>) -> tensor<1x1x1x1xbf16>
  check.expect_eq_const %out_bf16, dense<0.5> : tensor<1x1x1x1xbf16>

  %lhs_f16 = stablehlo.constant dense<1.0> : tensor<1x1x1x1xf16>
  %w_f16_raw = stablehlo.constant dense<2049> : tensor<1x1x1x1xi16>
  %w_f16 = stablehlo.bitcast_convert %w_f16_raw : (tensor<1x1x1x1xi16>) -> tensor<1x1x1x1x!quant.uniform<i16:f16, 0.5:2048>>
  %out_f16 = stablehlo.convolution(%lhs_f16, %w_f16) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
      window = {stride = [1, 1], pad = [[0, 0], [0, 0]]}
      {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
      : (tensor<1x1x1x1xf16>, tensor<1x1x1x1x!quant.uniform<i16:f16, 0.5:2048>>) -> tensor<1x1x1x1xf16>
  check.expect_eq_const %out_f16, dense<0.5> : tensor<1x1x1x1xf16>

  %w_hi_raw = stablehlo.constant dense<70002> : tensor<1x1x1x1xi32>
  %w_hi = stablehlo.bitcast_convert %w_hi_raw : (tensor<1x1x1x1xi32>) -> tensor<1x1x1x1x!quant.uniform<i32:f16, 0.5:70000>>
  %out_hi = stablehlo.convolution(%lhs_f16, %w_hi) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
      window = {stride = [1, 1], pad = [[0, 0], [0, 0]]}
      {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
      : (tensor<1x1x1x1xf16>, tensor<1x1x1x1x!quant.uniform<i32:f16, 0.5:70000>>) -> tensor<1x1x1x1xf16>
  check.expect_eq_const %out_hi, dense<1.0> : tensor<1x1x1x1xf16>

  %lhs_f64 = stablehlo.constant dense<1.0> : tensor<1x1x1x1xf64>
  %w_f64_raw = stablehlo.constant dense<100000001> : tensor<1x1x1x1xi32>
  %w_f64 = stablehlo.bitcast_convert %w_f64_raw : (tensor<1x1x1x1xi32>) -> tensor<1x1x1x1x!quant.uniform<i32:f64, 1.0000000000000002:100000000>>
  %out_f64 = stablehlo.convolution(%lhs_f64, %w_f64) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
      window = {stride = [1, 1], pad = [[0, 0], [0, 0]]}
      {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
      : (tensor<1x1x1x1xf64>, tensor<1x1x1x1x!quant.uniform<i32:f64, 1.0000000000000002:100000000>>) -> tensor<1x1x1x1xf64>
  check.expect_eq_const %out_f64, dense<1.0000000000000002> : tensor<1x1x1x1xf64>
  func.return
}

// -----

func.func @conv3d_ncdhw_swapped_io_padded_and_mixed_sign() {
  %l_raw = stablehlo.constant dense<[[[[[5]]], [[[7]]]]]> : tensor<1x2x1x1x1xi8>
  %l_q = stablehlo.bitcast_convert %l_raw : (tensor<1x2x1x1x1xi8>) -> tensor<1x2x1x1x1x!quant.uniform<i8:f32, 1.0:4>>

  // Genuine NCDHW [o, i, 0, 1, 2]: (5-4)*1 + (7-4)*2 = 7; (5-4)*10 + (7-4)*20 = 70.
  %w_oi_raw = stablehlo.constant dense<[[[[[1]]], [[[2]]]], [[[[10]]], [[[20]]]]]> : tensor<2x2x1x1x1xi8>
  %w_oi = stablehlo.bitcast_convert %w_oi_raw : (tensor<2x2x1x1x1xi8>) -> tensor<2x2x1x1x1x!quant.uniform<i8:f32:0, {1.0:0, 2.0:0}>>
  %c_oi = stablehlo.convolution(%l_q, %w_oi) dim_numbers = [b, f, 0, 1, 2]x[o, i, 0, 1, 2]->[b, f, 0, 1, 2],
      window = {stride = [1, 1, 1], pad = [[0, 0], [0, 0], [0, 0]]}
      {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
      : (tensor<1x2x1x1x1x!quant.uniform<i8:f32, 1.0:4>>, tensor<2x2x1x1x1x!quant.uniform<i8:f32:0, {1.0:0, 2.0:0}>>)
      -> tensor<1x2x1x1x1x!quant.uniform<i32:f32:1, {1.0:0, 2.0:0}>>
  %c_oi_bits = stablehlo.bitcast_convert %c_oi : (tensor<1x2x1x1x1x!quant.uniform<i32:f32:1, {1.0:0, 2.0:0}>>) -> tensor<1x2x1x1x1xi32>
  check.expect_eq_const %c_oi_bits, dense<[[[[[7]]], [[[70]]]]]> : tensor<1x2x1x1x1xi32>

  // Non-NCDHW [i, o, 0, 1, 2] kernel must not reuse NCDHW reduction dims.
  %w_io_raw = stablehlo.constant dense<[[[[[1]]], [[[10]]]], [[[[2]]], [[[20]]]]]> : tensor<2x2x1x1x1xi8>
  %w_io = stablehlo.bitcast_convert %w_io_raw : (tensor<2x2x1x1x1xi8>) -> tensor<2x2x1x1x1x!quant.uniform<i8:f32, 1.0:0>>
  %c_io = stablehlo.convolution(%l_q, %w_io) dim_numbers = [b, f, 0, 1, 2]x[i, o, 0, 1, 2]->[b, f, 0, 1, 2],
      window = {stride = [1, 1, 1], pad = [[0, 0], [0, 0], [0, 0]]}
      {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
      : (tensor<1x2x1x1x1x!quant.uniform<i8:f32, 1.0:4>>, tensor<2x2x1x1x1x!quant.uniform<i8:f32, 1.0:0>>)
      -> tensor<1x2x1x1x1x!quant.uniform<i32:f32, 1.0:0>>
  %c_io_bits = stablehlo.bitcast_convert %c_io : (tensor<1x2x1x1x1x!quant.uniform<i32:f32, 1.0:0>>) -> tensor<1x2x1x1x1xi32>
  check.expect_eq_const %c_io_bits, dense<[[[[[7]]], [[[70]]]]]> : tensor<1x2x1x1x1xi32>

  // Padded i16 convolution and mixed i8 x u8 convolution.
  %p_l_raw = stablehlo.constant dense<[[[[1005]]]]> : tensor<1x1x1x1xi16>
  %p_w_raw = stablehlo.constant dense<[[[[1]], [[2]]]]> : tensor<1x2x1x1xi16>
  %p_l = stablehlo.bitcast_convert %p_l_raw : (tensor<1x1x1x1xi16>) -> tensor<1x1x1x1x!quant.uniform<i16:f32, 1.0:1000>>
  %p_w = stablehlo.bitcast_convert %p_w_raw : (tensor<1x2x1x1xi16>) -> tensor<1x2x1x1x!quant.uniform<i16:f32, 1.0:0>>
  %p_out = stablehlo.convolution(%p_l, %p_w) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
      window = {stride = [1, 1], pad = [[0, 0], [1, 0]]}
      {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
      : (tensor<1x1x1x1x!quant.uniform<i16:f32, 1.0:1000>>, tensor<1x2x1x1x!quant.uniform<i16:f32, 1.0:0>>)
      -> tensor<1x1x1x1x!quant.uniform<i32:f32, 1.0:0>>
  %p_bits = stablehlo.bitcast_convert %p_out : (tensor<1x1x1x1x!quant.uniform<i32:f32, 1.0:0>>) -> tensor<1x1x1x1xi32>
  check.expect_eq_const %p_bits, dense<[[[[10]]]]> : tensor<1x1x1x1xi32>

  %ms_l_raw = stablehlo.constant dense<[[[[-3]]]]> : tensor<1x1x1x1xi8>
  %ms_w_raw = stablehlo.constant dense<[[[[200]]]]> : tensor<1x1x1x1xui8>
  %ms_l = stablehlo.bitcast_convert %ms_l_raw : (tensor<1x1x1x1xi8>) -> tensor<1x1x1x1x!quant.uniform<i8:f32, 1.0:0>>
  %ms_w = stablehlo.bitcast_convert %ms_w_raw : (tensor<1x1x1x1xui8>) -> tensor<1x1x1x1x!quant.uniform<u8:f32, 1.0:100>>
  %ms_out = stablehlo.convolution(%ms_l, %ms_w) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
      window = {stride = [1, 1], pad = [[0, 0], [0, 0]]}
      {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
      : (tensor<1x1x1x1x!quant.uniform<i8:f32, 1.0:0>>, tensor<1x1x1x1x!quant.uniform<u8:f32, 1.0:100>>)
      -> tensor<1x1x1x1x!quant.uniform<i32:f32, 1.0:0>>
  %ms_bits = stablehlo.bitcast_convert %ms_out : (tensor<1x1x1x1x!quant.uniform<i32:f32, 1.0:0>>) -> tensor<1x1x1x1xi32>
  check.expect_eq_const %ms_bits, dense<[[[[-300]]]]> : tensor<1x1x1x1xi32>
  func.return
}

// -----

func.func @per_axis_dot_general_dot_rank1_and_mismatched_select() {
  // Non-proportional scales and non-zero result zero points on per-axis dot_general.
  %dl_raw = stablehlo.constant dense<[[40]]> : tensor<1x1xi8>
  %dr_raw = stablehlo.constant dense<[[1, 1]]> : tensor<1x2xi8>
  %dl = stablehlo.bitcast_convert %dl_raw : (tensor<1x1xi8>) -> tensor<1x1x!quant.uniform<i8:f32, 1.0:0>>
  %dr = stablehlo.bitcast_convert %dr_raw : (tensor<1x2xi8>) -> tensor<1x2x!quant.uniform<i8:f32:1, {1.0:0, 5.0:0}>>
  %dnp = stablehlo.dot_general %dl, %dr, contracting_dims = [1] x [0]
      : (tensor<1x1x!quant.uniform<i8:f32, 1.0:0>>, tensor<1x2x!quant.uniform<i8:f32:1, {1.0:0, 5.0:0}>>)
      -> tensor<1x2x!quant.uniform<i32:f32:1, {2.0:0, 2.0:0}>>
  %dnp_bits = stablehlo.bitcast_convert %dnp : (tensor<1x2x!quant.uniform<i32:f32:1, {2.0:0, 2.0:0}>>) -> tensor<1x2xi32>
  check.expect_eq_const %dnp_bits, dense<[[20, 100]]> : tensor<1x2xi32>

  %dzp = stablehlo.dot_general %dl, %dr, contracting_dims = [1] x [0]
      : (tensor<1x1x!quant.uniform<i8:f32, 1.0:0>>, tensor<1x2x!quant.uniform<i8:f32:1, {1.0:0, 5.0:0}>>)
      -> tensor<1x2x!quant.uniform<i32:f32:1, {1.0:-30, 5.0:-20}>>
  %dzp_bits = stablehlo.bitcast_convert %dzp : (tensor<1x2x!quant.uniform<i32:f32:1, {1.0:-30, 5.0:-20}>>) -> tensor<1x2xi32>
  check.expect_eq_const %dzp_bits, dense<[[10, 20]]> : tensor<1x2xi32>

  // Rank-1 x Rank-1 and Rank-1 x Rank-2 DotOp.
  %v_raw = stablehlo.constant dense<[4, 5]> : tensor<2xi8>
  %v = stablehlo.bitcast_convert %v_raw : (tensor<2xi8>) -> tensor<2x!quant.uniform<i8:f32, 1.0:2>>
  %vv = stablehlo.dot %v, %v
      : (tensor<2x!quant.uniform<i8:f32, 1.0:2>>, tensor<2x!quant.uniform<i8:f32, 1.0:2>>)
      -> tensor<!quant.uniform<i32:f32, 1.0:0>>
  %vv_bits = stablehlo.bitcast_convert %vv : (tensor<!quant.uniform<i32:f32, 1.0:0>>) -> tensor<i32>
  check.expect_eq_const %vv_bits, dense<13> : tensor<i32>

  %vm_r_raw = stablehlo.constant dense<[[1, 2], [3, 4]]> : tensor<2x2xi8>
  %vm_r = stablehlo.bitcast_convert %vm_r_raw : (tensor<2x2xi8>) -> tensor<2x2x!quant.uniform<i8:f32, 1.0:0>>
  %vm = stablehlo.dot %v, %vm_r
      : (tensor<2x!quant.uniform<i8:f32, 1.0:2>>, tensor<2x2x!quant.uniform<i8:f32, 1.0:0>>)
      -> tensor<2x!quant.uniform<i32:f32, 1.0:0>>
  %vm_bits = stablehlo.bitcast_convert %vm : (tensor<2x!quant.uniform<i32:f32, 1.0:0>>) -> tensor<2xi32>
  check.expect_eq_const %vm_bits, dense<[11, 16]> : tensor<2xi32>

  %mv = stablehlo.dot %vm_r, %v
      : (tensor<2x2x!quant.uniform<i8:f32, 1.0:0>>, tensor<2x!quant.uniform<i8:f32, 1.0:2>>)
      -> tensor<2x!quant.uniform<i32:f32, 1.0:0>>
  %mv_bits = stablehlo.bitcast_convert %mv : (tensor<2x!quant.uniform<i32:f32, 1.0:0>>) -> tensor<2xi32>
  check.expect_eq_const %mv_bits, dense<[8, 18]> : tensor<2xi32>

  %mm = stablehlo.dot %vm_r, %vm_r
      : (tensor<2x2x!quant.uniform<i8:f32, 1.0:0>>, tensor<2x2x!quant.uniform<i8:f32, 1.0:0>>)
      -> tensor<2x2x!quant.uniform<i32:f32, 1.0:0>>
  %mm_bits = stablehlo.bitcast_convert %mm : (tensor<2x2x!quant.uniform<i32:f32, 1.0:0>>) -> tensor<2x2xi32>
  check.expect_eq_const %mm_bits, dense<[[7, 10], [15, 22]]> : tensor<2x2xi32>

  // Mismatched-result SelectOp lowers via QDQ: [10, 20] * 1.0 / 0.5 = [20, 40].
  %pred = stablehlo.constant dense<[true, false]> : tensor<2xi1>
  %st_raw = stablehlo.constant dense<[10, 10]> : tensor<2xi8>
  %sf_raw = stablehlo.constant dense<[20, 20]> : tensor<2xi8>
  %st = stablehlo.bitcast_convert %st_raw : (tensor<2xi8>) -> tensor<2x!quant.uniform<i8:f32, 1.0:0>>
  %sf = stablehlo.bitcast_convert %sf_raw : (tensor<2xi8>) -> tensor<2x!quant.uniform<i8:f32, 1.0:0>>
  %sel = "stablehlo.select"(%pred, %st, %sf)
      : (tensor<2xi1>, tensor<2x!quant.uniform<i8:f32, 1.0:0>>, tensor<2x!quant.uniform<i8:f32, 1.0:0>>)
      -> tensor<2x!quant.uniform<i8:f32, 0.5:0>>
  %sel_bits = stablehlo.bitcast_convert %sel : (tensor<2x!quant.uniform<i8:f32, 0.5:0>>) -> tensor<2xi8>
  check.expect_eq_const %sel_bits, dense<[20, 40]> : tensor<2xi8>
  func.return
}
